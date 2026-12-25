// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "kernels/ggml/lower.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "base/check.h"
#include "base/json_stream.h"
#include "components/step.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ggml.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/collective.h"
#include "kernels/ggml/conv2d_tiled.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/fattn_owner.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/graph_read_index.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/qhead.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/sinkhorn.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/topk_moe_fusion.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"
#include "kernels/ggml/weighted_reduce.h"
#include "planner/placement.h"
#include "planner/plan.h"
#include "planner/select.h"
#include "providers/collective_schedule.h"

namespace llmp::kernels::ggml {

static_assert(kGdnOwnersMax == static_cast<int>(ir::kGdnOwnersMax));
static_assert(kGdnOwnersCommitStepMax == static_cast<int>(ir::kGdnOwnersCommitStepMax));

std::vector<execution::Choice> GraphPlan::Choices() const {
  std::vector<execution::Choice> choices;
  choices.reserve(steps.size());
  for (const PlanStep& step : steps) {
    choices.push_back(
        {.operation = step.operation, .implementation = std::string(step.implementation)});
  }
  return choices;
}

bool LaunchesNothing(const ggml_tensor* node) {
  return ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
         node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE;
}

void BindViews(std::span<ggml_tensor* const> nodes) {
  for (ggml_tensor* node : nodes) {
    if (node->view_src != nullptr) {
      TensorArena::Bind(node,
                        reinterpret_cast<std::uintptr_t>(node->view_src->data) + node->view_offs);
    }
  }
}

void AssignLanes(GraphPlan& plan, const LaneTags& tags,
                 const std::function<bool(std::string_view)>& on_stream) {
  plan.regions.clear();
  if (tags.empty()) {
    return;
  }
  const auto stays = [&](std::string_view implementation) {
    if (IsCollective(implementation)) return true;
    return on_stream
               ? on_stream(implementation)
               : implementation == kMulMatCublas || implementation == kMulMatCublasQ ||
                     implementation == kMulMatCublasBiasName ||
                     implementation == kMulMatTransposedWName ||
                     implementation == kQkvCublasF16Name ||
                     implementation == kBiasGeluMulMatBiasName ||
                     implementation == kMlpGeluF16Name || implementation == kGemmBf16Name ||
                     implementation == kGemmBf16QuantName || implementation == kGemmBf16LtName;
  };
  std::unordered_map<const ggml_tensor*, LaneTag> tag;
  tag.reserve(tags.size());
  for (const auto& [tensor, t] : tags) {
    tag.emplace(tensor, t);
  }
  // Grouping never joins separately scheduled regions/lanes. Split those
  // groups before deriving region indices, retaining the original stores.
  const auto tag_of = [&](const ggml_tensor* node) {
    const auto found = tag.find(node);
    return found == tag.end() ? LaneTag{} : found->second;
  };
  const auto split_group = [&](const PlanStep& step) {
    if ((step.implementation != kSetRowsGroupedName &&
         step.implementation != kSetRowsQuantGroupName) ||
        step.nodes.empty())
      return false;
    const auto first = tag_of(step.nodes.front());
    return std::ranges::any_of(step.nodes, [&](const auto* node) {
      const auto next = tag_of(node);
      return next.lane != first.lane || next.region != first.region;
    });
  };
  if (std::ranges::any_of(plan.steps, split_group)) {
    std::vector<PlanStep> separated;
    separated.reserve(plan.steps.size());
    for (auto& step : plan.steps) {
      if (split_group(step)) {
        const bool quantized = step.implementation == kSetRowsQuantGroupName;
        const std::string_view grouped = quantized ? kSetRowsQuantGroupName : kSetRowsGroupedName;
        for (std::size_t first = 0; first < step.nodes.size();) {
          const auto lane = tag_of(step.nodes[first]);
          auto end = first + 1;
          while (end < step.nodes.size()) {
            const auto next = tag_of(step.nodes[end]);
            if (next.lane != lane.lane || next.region != lane.region) break;
            ++end;
          }
          const bool f16_i64_f32 = step.nodes[first]->type == GGML_TYPE_F16 &&
                                   step.nodes[first]->src[0]->type == GGML_TYPE_F32 &&
                                   step.nodes[first]->src[1]->type == GGML_TYPE_I64;
          const std::string_view single =
              quantized ? kSetRowsQuantName : (f16_i64_f32 ? kSetRowsName : kSetRowsExtName);
          separated.push_back({.operation = llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
                               .implementation = end - first > 1 ? grouped : single,
                               .nodes = {step.nodes.begin() + static_cast<std::ptrdiff_t>(first),
                                         step.nodes.begin() + static_cast<std::ptrdiff_t>(end)},
                               .lane = 0});
          first = end;
        }
      } else {
        separated.push_back(std::move(step));
      }
    }
    plan.steps = std::move(separated);
  }
  std::map<std::uint32_t, GraphPlan::Region> spans;
  for (std::size_t s = 0; s < plan.steps.size(); ++s) {
    PlanStep& step = plan.steps[s];
    step.lane = 0;
    for (const ggml_tensor* node : step.nodes) {
      const auto found = tag.find(node);
      if (found == tag.end() || found->second.region == 0) {
        continue;
      }
      const LaneTag& t = found->second;
      const auto at = static_cast<std::uint32_t>(s);
      const auto [it, added] = spans.try_emplace(t.region, GraphPlan::Region{at, at});
      if (!added) {
        it->second.first = std::min(it->second.first, at);
        it->second.last = std::max(it->second.last, at);
      }
      if (t.lane <= kMaxLanes && !stays(step.implementation)) {
        step.lane = t.lane;
      }
      break;
    }
  }
  std::vector<GraphPlan::Region> ordered;
  ordered.reserve(spans.size());
  for (const auto& [region, span] : spans) {
    ordered.push_back(span);
  }
  std::ranges::sort(ordered, {}, &GraphPlan::Region::first);
  for (const GraphPlan::Region& span : ordered) {
    if (!plan.regions.empty() && span.first <= plan.regions.back().last) {
      plan.regions.back().last = std::max(plan.regions.back().last, span.last);
    } else {
      plan.regions.push_back(span);
    }
  }
  // A lane step outside every region would have no fork or join.
  std::size_t r = 0;
  for (std::size_t s = 0; s < plan.steps.size(); ++s) {
    while (r < plan.regions.size() && plan.regions[r].last < s) {
      ++r;
    }
    if (r == plan.regions.size() || s < plan.regions[r].first) {
      plan.steps[s].lane = 0;
    }
  }
}

std::vector<std::uint8_t> LaneOrder::Before(std::uint8_t lane,
                                            std::span<const ggml_tensor* const> reads,
                                            std::span<const ggml_tensor* const> writes) const {
  std::array<bool, kLanes> need{};
  const auto after = [&](std::uint8_t other, std::uint64_t at) {
    if (other != lane && at != 0 && seen_[lane][other] < at) {
      need[other] = true;
    }
  };
  for (const ggml_tensor* t : reads) {
    if (const auto found = access_.find(t); found != access_.end()) {
      after(found->second.writer, found->second.written);
    }
  }
  for (const ggml_tensor* t : writes) {
    if (const auto found = access_.find(t); found != access_.end()) {
      after(found->second.writer, found->second.written);
      for (std::size_t other = 0; other < kLanes; ++other) {
        after(static_cast<std::uint8_t>(other), found->second.read[other]);
      }
    }
  }
  std::vector<std::uint8_t> out;
  for (std::size_t other = 0; other < kLanes; ++other) {
    if (need[other]) {
      out.push_back(static_cast<std::uint8_t>(other));
    }
  }
  return out;
}

void LaneOrder::Waited(std::uint8_t waiter, std::uint8_t on) { seen_[waiter][on] = queued_[on]; }

void LaneOrder::Queued(std::uint8_t lane, std::span<const ggml_tensor* const> reads,
                       std::span<const ggml_tensor* const> writes) {
  const std::uint64_t at = ++queued_[lane];
  for (const ggml_tensor* t : reads) {
    access_[t].read[lane] = at;
  }
  // A write waited for every earlier reader and writer on other lanes, and
  // follows its own lane's in order: only it is outstanding now.
  for (const ggml_tensor* t : writes) {
    Access& a = access_[t];
    a = Access{};
    a.writer = lane;
    a.written = at;
  }
}

void LaneOrder::Reset() { access_.clear(); }
namespace {

namespace co = llmp::components;

// Upstream's product routing groups (capabilities.cc): an IR selection in
// one resolves only its concrete recipe in EmitSchedule.
inline constexpr std::string_view kMulMatGroupName = "ggml.mul_mat";
inline constexpr std::string_view kMulMatIdGroupName = "ggml.mul_mat_id";
using format::Encoding;
using ir::FusedKind;
using ir::NodeId;
using ir::Op;
using ir::TensorId;

std::unexpected<KernelFailure> Refused(std::string detail) {
  return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                       .detail = "lowering onto GGML: " + std::move(detail)});
}

// A stride only addresses another location when its axis has several storage
// units. Quantized axis zero counts blocks rather than individual elements.
// Multipart formats do not admit these views; retain their exact comparison.
bool ObservableStride(const ir::TensorDesc& tensor, std::size_t axis) {
  const auto unit_elements = axis == 0 ? ir::UnitElements(tensor.format) : 1;
  return unit_elements == 0 || tensor.ne(axis) != unit_elements;
}

// Preserve representable padding, including a single token's route-ID pitch.
// Only inactive strides may change: axis zero must use GGML's storage unit,
// and the others must not introduce a false stride-order permutation. F16
// query views also need inactive strides representable in native bytes.
auto NativeViewStrides(const ir::TensorDesc& tensor, std::uint64_t scale) {
  auto strides = tensor.nb;
  const auto natural = ir::NaturalStrides(tensor.format);
  for (std::size_t axis = 0; axis < strides.size(); ++axis)
    if (!ObservableStride(tensor, axis) && (axis == 0 || strides[axis] % scale != 0))
      strides[axis] = natural[axis];
  for (std::size_t axis = 1; axis < strides.size(); ++axis)
    if (!ObservableStride(tensor, axis)) strides[axis] = std::max(strides[axis], strides[axis - 1]);
  for (std::size_t axis = strides.size() - 1; axis-- > 1;)
    if (!ObservableStride(tensor, axis)) strides[axis] = std::min(strides[axis], strides[axis + 1]);
  return strides;
}

ggml_tensor* TypedView(ggml_context* c, ggml_tensor* blob, ggml_type type, std::int64_t ne0,
                       std::int64_t ne1, std::size_t offset);
ggml_tensor* TypedView3D(ggml_context* c, ggml_tensor* blob, ggml_type type, std::int64_t ne0,
                         std::int64_t ne1, std::int64_t ne2, std::size_t offset);

// The native fused writer implements these exact formulas; unsupported GLUs
// must keep their primitive fallback rather than silently becoming SwiGLU.
std::optional<VecQGlu> VecQGluKind(ir::GluKind kind) {
  switch (kind) {
    case ir::GluKind::kSwiGlu:
      return VecQGlu::kSwiglu;
    case ir::GluKind::kSwiGluClamp:
      return VecQGlu::kSwigluClamp;
    case ir::GluKind::kGeGluTanh:
      return VecQGlu::kGeGlu;
    case ir::GluKind::kSwiGluOai:
      return VecQGlu::kSwiGluOai;
    case ir::GluKind::kGeGluErf:
    case ir::GluKind::kSwiGluSoftcap:
    case ir::GluKind::kSigmoidMul:
    case ir::GluKind::kRelu2:
      return std::nullopt;
  }
  return std::nullopt;
}

// A finite native output layout, checked even when callers ask allocation
// helpers about a directly emitted, unsupported Route. No unchecked product.
std::uint64_t SelectedRoutePlane(const ir::Graph& graph, const ir::Node& node) {
  if (node.key != ir::Primitive(Op::kRoute) || node.nout != 2 || !node.src[0].valid()) return 0;
  const auto p = node.Params<ir::RouteParams>();
  const bool sigmoid = p.kind == ir::RouteKind::kSigmoidTopK;
  const bool biased = p.kind == ir::RouteKind::kSqrtSoftplusBias;
  if ((!sigmoid && !biased && p.kind != ir::RouteKind::kHash) ||
      (p.experts < 1 || p.experts > 1024) || p.used < 1 || p.used > std::min(32U, p.experts) ||
      !std::isfinite(p.scale) || ((biased || sigmoid) && p.scale <= 0.0F))
    return 0;
  if (sigmoid) {
    if (node.nsrc < 1 || node.nsrc > 2 || (node.nsrc == 2 && !node.src[1].valid())) return 0;
  } else if (biased ? (node.nsrc != 2 || !node.src[1].valid())
                    : (node.nsrc != 3 || node.src[1].valid() || !node.src[2].valid())) {
    return 0;
  }
  const auto rows = graph.tensor(node.src[0]).ne(1);
  if (rows < 1 || rows > (biased ? static_cast<std::uint64_t>(kVecQMaxTokens) : 65535U)) return 0;
  const auto packed = [&](TensorId id, Encoding encoding, std::uint64_t width,
                          std::uint64_t count) {
    if (!id.valid()) return false;
    const auto& t = graph.tensor(id);
    return t.format.encoding == encoding && t.format.layout == format::Layout::kDense &&
           t.ne(0) == width && t.ne(1) == count && t.ne(2) == 1 && t.ne(3) == 1 &&
           t.view_offset == 0 && ir::IsContiguous(t);
  };
  if (!packed(node.src[0], Encoding::kF32, p.experts, rows) ||
      !packed(node.out[0], Encoding::kI32, p.used, rows) ||
      !packed(node.out[1], Encoding::kF32, p.used, rows))
    return 0;
  if (sigmoid) {
    if (node.nsrc == 2 && !packed(node.src[1], Encoding::kF32, p.experts, 1U) &&
        !packed(node.src[1], Encoding::kF32, p.experts, rows))
      return 0;
  } else if (!packed(node.src[biased ? 1 : 2], biased ? Encoding::kF32 : Encoding::kI32,
                     biased ? p.experts : p.used, biased ? 1U : rows)) {
    return 0;
  }
  return static_cast<std::uint64_t>(p.used) * rows * sizeof(float);
}

// A commit's input of a verify's save: its saver's layer.
std::uint32_t SavedLayer(const co::StepInput& input) { return input.layer; }

// Placeholder addresses, as a measuring plan's first pass gives them:
// activations of a measurement from kDistinct, leaves without an address
// (a test's) from kLeaves, each its own range.
constexpr std::uint64_t kDistinct = std::uint64_t{1} << 46U;
constexpr std::uint64_t kLeaves = kDistinct - (std::uint64_t{1} << 40U);

std::uint64_t Round(std::uint64_t bytes, std::uint64_t alignment) {
  return (bytes + alignment - 1) / alignment * alignment;
}

// The columns a convolution's input is padded with (RE-032): past 32
// tokens, to whole 32-token windows.
std::int64_t SsmConvPad(const ir::Graph& graph, const ir::Node& n) {
  const auto nt = static_cast<std::int64_t>(graph.tensor(n.out[0]).ne(1));
  return nt > 32 && nt % 32 != 0 ? 32 - (nt % 32) : 0;
}

bool PackedProductPair(const ir::Graph& graph, const ir::Node& n) {
  if (n.key != ir::Fused(FusedKind::kPreparedProducts) || n.nsrc != 3 || n.nout != 2) return false;
  const auto& a = graph.tensor(n.out[0]);
  const auto& b = graph.tensor(n.out[1]);
  return graph.tensor(n.src[0]).format.encoding == Encoding::kExl3Trellis &&
         graph.tensor(n.src[1]).format.encoding == Encoding::kExl3Trellis &&
         a.format.encoding == Encoding::kF32 && a.format == b.format && a.ne(2) == 1 &&
         a.ne(3) == 1 && ir::IsContiguous(a) && ir::IsContiguous(b);
}

bool SeparatePreparedProducts(const ir::Graph& graph, const ir::Node& n) {
  if (n.key != ir::Fused(FusedKind::kPreparedProducts) || n.nout < 2 || n.nout > 4 ||
      n.nsrc != n.nout + 1)
    return false;
  for (std::size_t i = 0; i < n.nout; ++i) {
    const auto& w = graph.tensor(n.src[i]);
    const auto& out = graph.tensor(n.out[i]);
    if (w.format.encoding != Encoding::kAffine || out.format.encoding != Encoding::kF32 ||
        out.format.layout != format::Layout::kDense || !ir::IsContiguous(out))
      return false;
  }
  return true;
}

bool DirectHcPreCarries(const ir::Graph& graph, const ir::Node& n) {
  if (n.key != ir::Fused(FusedKind::kSinkhornHcPre) || n.nsrc < 1 || n.nout != 3) {
    return false;
  }
  for (const ir::TensorId out : {n.out[1], n.out[2]}) {
    if (std::ranges::contains(graph.outputs(), out) || std::ranges::contains(graph.keep(), out)) {
      return false;
    }
    for (const ir::Node& reader : graph.nodes()) {
      for (const ir::TensorId src : reader.sources()) {
        if (src == out && reader.key != ir::Primitive(Op::kHcPost)) return false;
      }
    }
  }
  return true;
}

std::optional<ggml_type> TypeOf(Encoding e) {
  switch (e) {
    case Encoding::kF32:
      return GGML_TYPE_F32;
    case Encoding::kF16:
      return GGML_TYPE_F16;
    case Encoding::kBF16:
      return GGML_TYPE_BF16;
    case Encoding::kF64:
      return GGML_TYPE_F64;
    case Encoding::kU8:  // Opaque byte payloads have no signed arithmetic in GGML.
    case Encoding::kI8:
    case Encoding::kF8E4M3:
      return GGML_TYPE_I8;
    case Encoding::kI16:
      return GGML_TYPE_I16;
    case Encoding::kI32:
      return GGML_TYPE_I32;
    case Encoding::kI64:
      return GGML_TYPE_I64;
    default:
      break;
  }
  const format::EncodingInfo& info = format::Info(e);
  if (!info.quantized || !info.ggml.has_value()) {
    return std::nullopt;
  }
  return static_cast<ggml_type>(info.ggml->type);
}

// The planned graph's tensors as GGML tensors, and what each step stands
// for (see the header).
class Lowering {
 public:
  Lowering(const LowerInput& in, const execution::Registry& registry, DeviceChoices device,
           const LowerOptions& options)
      : in_(in),
        plan_(in.plan),
        p_(in.plan.graph),
        g_(in.io.graph),
        registry_(registry),
        device_(std::move(device)),
        options_(options) {
    // A D-092 row-invariant plan (an exact verify's StepShape::row_invariant,
    // or a policy's row_invariant: StepPlan::row_invariant, what selection
    // required): its products take the one-column launch's arithmetic for
    // every column.
    if (plan_.row_invariant || (in.token && in.token->shape.row_invariant &&
                                in.token->shape.phase == planner::Phase::kVerify))
      device_.row_invariant = true;
  }

  std::expected<LoweredStep, KernelFailure> Run();

 private:
  // A source of a node being lowered: a GGML tensor already made.
  using Resolve = std::function<ggml_tensor*(TensorId)>;

  std::expected<void, KernelFailure> Index();
  std::expected<void, KernelFailure> MakeNode(NodeId id);
  std::expected<void, KernelFailure> MakeSelected(NodeId id, const ir::Node& n);
  std::expected<void, KernelFailure> MakeFused(NodeId id, const ir::Node& n);
  std::expected<void, KernelFailure> MakeOwners(NodeId id, const ir::Node& n);
  // The composite ops an implementation of their own runs (pattern.h
  // route_reduce): GGML's Gemma routing and scaled reduce over the node
  // sequences their fusion gates take (gemma_moe_fusion.h).
  std::expected<void, KernelFailure> MakeRoute(NodeId id, const ir::Node& n);
  std::expected<void, KernelFailure> MakeReduce(NodeId id, const ir::Node& n);
  // The replaced primitive nodes of later fused nodes that come before
  // primitive node `limit`, made now where their sources are (see Run).
  std::expected<void, KernelFailure> Flush(NodeId limit);
  std::expected<void, KernelFailure> MakeReplaced(std::size_t entry);
  ggml_tensor* ResolveReplaced(TensorId t) const;
  std::expected<ggml_tensor*, KernelFailure> MakeLeaf(const ir::Node& n);
  // A weight of several parts (MXFP8's codes and scales, an NVFP4 table's
  // rows and scale, the CUTLASS experts' slab): a GGML tensor a part, the
  // first its stand-in.
  // Whether a fused block-scaled grouped GEMM (moe_experts) reads the
  // weight: its scale-atom tables then take the GEMM's slab form.
  bool BlockScaledGemm(TensorId weight) const;
  std::optional<TensorId> WholeWeightReshape(TensorId tensor) const;
  std::expected<ggml_tensor*, KernelFailure> MakeParts(TensorId out, const ir::TensorDesc& d,
                                                       const co::StepWeight& w);
  // GGML's builder call for primitive node `n` of `graph` over its
  // resolved sources (null for what it makes no tensor of: a mask's view).
  std::expected<ggml_tensor*, KernelFailure> Make(const ir::Graph& graph, const ir::Node& n,
                                                  const Resolve& resolve);
  std::expected<ggml_tensor*, KernelFailure> Mask(const ir::Graph& graph, const ir::Node& n,
                                                  const Resolve& resolve);
  // Whether `mask` is proved by its kMaskBuild producer to be a causal (or
  // causal-window) mask over non-wrapped linear cells with no bidirectional
  // spans, so GGML patch 0026 may safely assume the causal upper-right
  // triangle is masked out.
  bool IsCausalMask(const ir::Graph& graph, TensorId mask) const;
  std::expected<void, KernelFailure> Matches(const ir::TensorDesc& want, const ggml_tensor* got,
                                             std::string_view what) const;
  // `provisional`: the descriptor-only binding before EmitSchedule, which
  // places activations from kDistinct as a measurement does (see Bind).
  std::expected<void, KernelFailure> Bind(bool provisional);
  std::expected<void, KernelFailure> MakeRouting();
  std::expected<void, KernelFailure> EmitSchedule();
  std::expected<void, KernelFailure> CheckSelectedHc();
  std::expected<void, KernelFailure> BindSelectedHc();
  std::expected<void, KernelFailure> CheckSelectedHcRecipe(const GraphPlan& graph) const;
  std::expected<void, KernelFailure> CheckOwnerProducts();
  std::expected<void, KernelFailure> BindOwnerProducts();
  std::expected<void, KernelFailure> CheckOwnerRecipes(const GraphPlan& plan) const;
  std::expected<void, KernelFailure> Slots();
  std::expected<void, KernelFailure> RecordRebinding();
  // `t` in the graph, standing for planned node `planned`; a computed node
  // among those it launches, and with `step` any node (a fused window's
  // views and reshapes, which lowered step lists too).
  void Node(ggml_tensor* t, NodeId planned, bool step = false);

  // Whether every reader of planned tensor `t` is a mask the lowering makes
  // without it (the producer reads the whole positions input; a host mask
  // reads nothing on the device).
  bool MaskOnly(TensorId t) const;

  // The fast forms (slice G3b): a fused node llmpalooza's kernels run over
  // GGML tensors (one or several custom nodes, not the primitive nodes its
  // rewrite replaced), the products, conversions and lookups of the
  // fast forms' formats, a verify's saves, and the nodes made at all.
  static constexpr std::size_t kNoImplementation = ~std::size_t{0};
  std::string_view Selected(NodeId id) const;
  bool Direct(NodeId id) const;
  std::expected<void, KernelFailure> MakeDirect(NodeId id, const ir::Node& n);
  std::expected<void, KernelFailure> MakeSpecial(NodeId id, const ir::Node& n, bool& made);
  std::expected<void, KernelFailure> MakeSaves();
  // The specialized QSA kernels derive position tables rather than
  // reading every IR operand. Prove those values from the typed staging
  // interface and graph structure before eliding their operands.
  std::expected<void, KernelFailure> CheckQsaInputs();
  void Needed();
  std::expected<void, KernelFailure> PlacePhysical();
  // WithinRoot and WrittenBytes of a planned root, each computed once: both
  // physical placements, both binds and the report ask again (F16).
  TensorId Within(TensorId root);
  std::uint64_t Written(TensorId root);
  std::uint8_t& Known(TensorId root);
  bool IsDraftGreedyProb(TensorId planned_tensor) const {
    if (!in_.token || in_.token->shape.phase != planner::Phase::kDraft ||
        in_.token->step.confidence.valid() || !in_.token->step.greedy.valid() ||
        !planned_tensor.valid() || plan_.tensors.at(in_.token->step.greedy.v) != planned_tensor) {
      return false;
    }
    const NodeId prod = p_.producer(planned_tensor);
    return prod.valid() && p_.node(prod).key == ir::Primitive(Op::kArgmax);
  }
  ggml_tensor* Part(TensorId planned, format::PartRole role) const;
  ggml_tensor* StoredInto(const ggml_tensor* leaf) const;
  void Inside(ggml_tensor* t, TensorId root, std::uint64_t offset);
  ggml_tensor* SegmentPositions(const ir::Node& n, std::size_t i, NodeId id);
  void OwnersAlone(ggml_tensor* vecq) const;
  // The alias's lossy FP4-activation mode (planner::ProductPolicy
  // fp4_activations, D-130): an explicit Q4 source request on a product of
  // FP4 weights, which GGML's tile kernel then packs to FP4 on Blackwell.
  // Its MXFP8 mode (mxfp8_activations, G6a): an explicit F8 request on a
  // product of MXFP4 weights, packed to MXFP8 for the E2M1 x E4M3
  // block-scaled MMA (patch 0015). Without either the request stays
  // undefined and the patched GGML keeps Q8_1.
  void RequestFp4Activations(ggml_tensor* product) const {
    const ggml_type type = product->src[0]->type;
    if (plan_.products.fp4_activations && (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4))
      ggml_prec_set_src(product, GGML_PREC_Q4, 1);
    else if (plan_.products.mxfp8_activations && type == GGML_TYPE_MXFP4)
      ggml_prec_set_src(product, GGML_PREC_F8, 1);
  }

  const LowerInput& in_;
  const planner::StepPlan& plan_;
  const ir::Graph& p_;  // the planned graph
  const ir::Graph& g_;  // the primitive graph
  const execution::Registry& registry_;
  DeviceChoices device_;  // a copy: an exact verify sets row_invariant
  const LowerOptions& options_;
  ggml_context* c_ = nullptr;

  // Temporary build-time audit tables, bounded by the graph's products and
  // owners. They never enter the returned program or capture lifetime.
  struct OwnerProduct {
    const planner::OwnerProduct* original = nullptr;
    const planner::OwnerColumns* owner = nullptr;
    TensorId result{};
  };
  planner::OwnerProducts owner_proof_;
  std::vector<OwnerProduct> owner_products_;
  std::map<const ggml_tensor*, std::string_view> owner_recipes_;

  struct SelectedHc {
    TensorId rows{}, norm{}, down{}, up{};
    NodeId low{}, high{};
  };
  static_assert(sizeof(SelectedHc) <= 24);
  static_assert(sizeof(std::optional<SelectedHc>) <= 32);
  std::optional<SelectedHc> selected_hc_;

  LoweredStep out_;
  planner::Placement placement_;
  std::vector<planner::Selected> physical_steps_;
  std::vector<planner::Region> physical_regions_;
  std::vector<bool> physical_no_launch_;
  bool scheduled_ = false;
  // PlacePhysical's storage contract, made by its first run; the second
  // drops the reads of what the schedule does not launch.
  planner::PhysicalStorage physical_;
  std::vector<TensorId> within_;              // by planned tensor, where known_ says
  std::vector<std::uint64_t> written_;        // by planned tensor, where known_ says
  std::vector<std::uint8_t> known_;           // bit 0: within_, bit 1: written_
  std::vector<ggml_tensor*> made_;            // by planned tensor
  std::vector<TensorId> primitive_;           // by planned tensor: the primitive's, where it is one
  std::vector<std::vector<NodeId>> readers_;  // by planned tensor (roots and views alike)
  std::vector<std::vector<ggml_tensor*>> launched_;       // by planned node: the nodes it launches
  std::map<std::uint32_t, const co::StepInput*> inputs_;  // by primitive tensor
  std::map<std::uint32_t, const co::StepWeight*> weights_;
  std::map<std::uint32_t, const co::StepState*> state_;
  std::map<std::uint32_t, std::size_t> applied_;  // planned fused node -> Applied
  // Every fused node's replaced primitive nodes, in primitive order, and
  // what each made (by primitive tensor).
  struct Replaced {
    NodeId primitive{};
    NodeId fused{};  // the planned node
    bool made = false;
  };
  std::vector<Replaced> replaced_;
  std::size_t cursor_ = 0;
  std::map<std::uint32_t, ggml_tensor*> replaced_out_;
  std::map<std::uint32_t, std::vector<std::pair<ggml_tensor*, TensorId>>> fused_made_;
  // Leaves with their binding: weights and state by reference.
  std::vector<std::pair<ggml_tensor*, const co::StepWeight*>> weight_leaves_;
  std::vector<std::pair<ggml_tensor*, const co::StepState*>> state_leaves_;
  struct StateBank {
    ggml_tensor* tensor = nullptr;
    std::array<ir::StateRef, 2> refs{};
    std::array<ggml_tensor*, 2> roots{};
    std::array<planner::StateCellSlice, 2> slices{};
    planner::StateSpanFact fact{};
    std::uint64_t raw_bytes = 0;
  };
  std::vector<StateBank> state_banks_;
  std::set<const ggml_tensor*> bank_attentions_;
  // Host masks and staged inputs: the slot each takes.
  std::vector<std::pair<ggml_tensor*, InputSlot>> input_leaves_;
  // kBlockPositions leaves scoped to their step's O(chunk) block window
  // [first_block, first_block + step_blocks) for fused kMeanPoolNormRopeStore.
  std::set<std::uint32_t> step_window_block_positions_;
  // A fused implementation's intermediates, which it never writes, and the
  // result whose place they take.
  struct Elided {
    ggml_tensor* tensor;
    ggml_tensor* result;
    // Only RopeStore: the fused launcher never accesses the RoPE output.
    bool read_only_operand = false;
  };
  static_assert(sizeof(Elided) <= 32);
  std::vector<Elided> elided_;
  // A planned tensor bound through another GGML tensor: a view's root (the
  // fused routing's ids, a view of its whole sort).
  std::map<std::uint32_t, ggml_tensor*> placed_root_;
  std::set<const ggml_tensor*> state_tensors_, weight_tensors_;

  std::vector<std::size_t> impl_of_;  // by planned node: its step's implementation
  std::vector<bool> needed_;          // by planned node: made
  std::vector<bool> quiet_;           // by planned node: launches nothing of its own
  // The queries DeepSeek's query head writes as F16 where the IR records
  // F32 (MakeDirect's kDsv4QHead), and their views, reshapes,
  // permutations and contiguous copies: the only tensors Matches takes in
  // another type than the IR's.
  std::set<const ggml_tensor*> f16_queries_;
  // Qualified internal Sinkhorn HC residual nodes compacted to BF16 in the
  // physical buffer (D-126 kBf16ResidualCarry), while the IR stays F32.
  std::set<std::uint32_t> sinkhorn_bf16_h_out_;
  std::set<const ggml_tensor*> bf16_hc_residuals_;
  std::set<const ggml_tensor*> decision_elided_masks_;
  std::vector<bool> decision_elided_tensors_;
  // Pre-quantized MXFP8 producer elisions: kNormGate nodes writing MXFP8
  // RowsLayout directly (GGML_TYPE_I8), SinkhornCorridor nodes writing
  // MXFP8-only (1U) or Dual F32+MXFP8 (2U), and the Dual-mode MXFP8 view by
  // planned TensorId.v.
  std::set<std::uint32_t> norm_gate_mxfp8_;
  std::set<std::uint32_t> mxfp8_passthrough_reshapes_;
  std::map<std::uint32_t, TensorId> mxfp8_elided_prepares_;
  std::map<std::uint32_t, std::uint32_t> sinkhorn_mxfp8_normed_;
  std::map<std::uint32_t, ggml_tensor*> mxfp8_view_;
  bool IsDirectMxfp8XInput(const ir::Node& n, std::string_view impl, std::size_t src_idx) const {
    if (options_.selected_source && options_.selected_source->Owns(impl)) {
      if (n.key == ir::Primitive(Op::kMatMul)) {
        return impl.contains(".linear.mxfp8") && n.nsrc == 2U && src_idx == 1U;
      }
      if (n.key == ir::Fused(FusedKind::kPreparedProducts)) {
        return impl.contains(".sibling") && impl.ends_with(".mxfp8") && n.nsrc == n.nout + 1U &&
               src_idx == n.nout;
      }
      return false;
    }
    if (n.key == ir::Primitive(Op::kPrepare) && impl == kMxfp8QuantizeName && n.nsrc == 1U &&
        n.nout == 1U && src_idx == 0U && ir::PreparedRows(p_.tensor(n.out[0]).format) &&
        !std::ranges::contains(p_.outputs(), n.out[0]) &&
        !std::ranges::contains(p_.keep(), n.out[0])) {
      return true;
    }
    return false;
  }
  bool IsDirectMxfp8Consumer(NodeId r, TensorId t) const {
    if (!r.valid() || r.v >= p_.nodes().size() || !needed_[r.v]) return false;
    const ir::Node& rn = p_.node(r);
    const std::string_view impl = Selected(r);
    std::size_t x_idx;
    if (rn.key == ir::Primitive(Op::kMatMul)) {
      x_idx = 1U;
    } else if (rn.key == ir::Fused(FusedKind::kPreparedProducts)) {
      x_idx = rn.nout;
    } else if (rn.key == ir::Primitive(Op::kPrepare)) {
      if (folded_.contains(r.v)) return false;
      x_idx = 0U;
    } else {
      return false;
    }
    if (!IsDirectMxfp8XInput(rn, impl, x_idx) || rn.src[x_idx] != t) return false;
    for (std::size_t j = 0; j < rn.nsrc; ++j) {
      if (j != x_idx && rn.src[j] == t) return false;
    }
    return true;
  }
  // A multi-part weight's parts' tensors, by planned tensor.
  std::map<std::uint32_t, std::map<format::PartRole, ggml_tensor*>> parts_;
  std::map<std::uint32_t, std::map<format::PartRole, std::vector<SelectedExpertSlice>>>
      part_slices_;
  std::map<const ggml_tensor*, std::pair<std::vector<std::uint64_t>, std::vector<std::uint8_t>>>
      heterogeneous_parts_;
  std::vector<std::tuple<ggml_tensor*, const co::StepWeight*, format::PartRole>> part_leaves_;
  std::map<const ggml_tensor*, ggml_tensor*> stores_;  // a cache leaf: its latest store
  std::map<const ggml_tensor*, ggml_tensor*> pools_;   // block keys: llmp.qsa.pool's node
  struct InsideRoot {
    ggml_tensor* t = nullptr;
    TensorId root{};
    std::uint64_t offset = 0;
  };
  std::vector<InsideRoot> inside_;          // intermediates in a result's place
  std::map<std::uint32_t, NodeId> folded_;  // a preparation: the node whose kernel writes it
  std::set<const ggml_tensor*> extra_;      // the lowering's own nodes (a verify's saves)
  std::vector<std::pair<ggml_tensor*, const co::CommitSave*>> save_leaves_;
  std::uint64_t save_aux_extent_ = 0;  // end of the freshly laid-out save-copy tail
  std::vector<std::pair<ggml_tensor*, const co::StepInput*>> external_;  // a commit's saved rows
  // CUTLASS expert slabs by (stage, layer): one GGML tensor for a layer's
  // gate-and-up and down arrays.
  std::map<std::pair<std::uint16_t, std::uint32_t>, ggml_tensor*> slabs_;
  // Exact masks may reuse replicated positions only after proving that
  // their first section equals the mask's original plain position input.
  std::map<std::uint32_t, TensorId> exact_mask_positions_;
};

std::expected<void, KernelFailure> Lowering::CheckQsaInputs() {
  if (!in_.token) return {};
  // Inferred tables must retain their staged/MaskBuild values. A name or
  // declaration is not a proof once another node overwrites its bytes.
  std::set<TensorId> overwritten;
  for (const ir::Node& n : p_.nodes()) {
    ir::ForEachWrite(p_, n, [&](TensorId r) { overwritten.insert(r); });
  }
  const auto input = [&](TensorId t) -> const co::StepInput* {
    if (!t.valid()) return nullptr;
    const TensorId root = p_.root(t);
    if (p_.node(p_.producer(root)).key != ir::Primitive(Op::kInput) || overwritten.contains(root)) {
      return nullptr;
    }
    const TensorId original = primitive_.at(root.v);
    const auto at = inputs_.find(original.v);
    return at == inputs_.end() ? nullptr : at->second;
  };
  const auto plain_cells = [](const co::CellKey& c, std::uint64_t capacity, std::uint32_t block) {
    if (block == 0) {
      return c == co::CellKey{.capacity = capacity, .read_block = c.read_block};
    }
    const std::uint32_t cell_pad = std::max<std::uint32_t>(256U, std::bit_ceil(block));
    return c == co::CellKey{.capacity = capacity, .block = block, .cell_pad = cell_pad};
  };
  // InputKind, not a tensor's name, is what ModelRunner stages using
  // InputValues: every row's position in each of four sections, in section
  // order (a row's cell in each, but under a rotary map: media grids).
  const auto positions = [&](TensorId t, std::uint8_t segment, bool whole) {
    const co::StepInput* in = input(t);
    if (in == nullptr || in->kind != co::InputKind::kPositions || in->sections != 4 ||
        in->segment != ir::kJoinedSegment)
      return false;
    const ir::TensorDesc& td = p_.tensor(t);
    const ir::TensorDesc& root = p_.tensor(p_.root(t));
    if (root.shape().ne != ir::ShapeOf({4ULL * in_.token->shape.rows()}).ne ||
        root.format.encoding != Encoding::kI32 || !ir::IsContiguous(root) || td.nb[0] != 4) {
      return false;
    }
    if (whole) return !td.is_view() && t == p_.root(t);
    if (segment >= in_.token->shape.segments.size()) return false;
    const std::uint64_t rows = in_.token->shape.segments[segment].rows;
    std::uint64_t first = 0;
    for (std::size_t s = 0; s < segment; ++s) first += in_.token->shape.segments[s].rows;
    return td.view_offset == 4 * first && td.ne(0) == (td.is_view() ? rows : 4 * rows) &&
           td.ne(1) == 1 && td.ne(2) == 1 && td.ne(3) == 1 &&
           (td.is_view() || in_.token->shape.segments.size() == 1);
  };
  const auto plain_positions = [&](TensorId t, std::uint8_t segment) {
    const co::StepInput* in = input(t);
    if (in == nullptr || in->kind != co::InputKind::kPositions || in->sections != 1 ||
        in->segment != ir::kJoinedSegment || segment >= in_.token->shape.segments.size())
      return false;
    const ir::TensorDesc& td = p_.tensor(t);
    const ir::TensorDesc& root = p_.tensor(p_.root(t));
    std::uint64_t first = 0;
    for (std::size_t s = 0; s < segment; ++s) first += in_.token->shape.segments[s].rows;
    return td.shape().ne == ir::ShapeOf({in_.token->shape.segments[segment].rows}).ne &&
           root.shape().ne == ir::ShapeOf({in_.token->shape.rows()}).ne &&
           td.view_offset == first * 4 && td.nb[0] == 4 && root.format.encoding == Encoding::kI32 &&
           ir::IsContiguous(root);
  };
  // The latest write to a root, including writes through aliases. This
  // prevents a different in-place operation from being mistaken for the
  // store or pool whose values the custom kernel consumes.
  const auto last_write = [&](TensorId root, NodeId before) -> const ir::Node* {
    const ir::Node* found = nullptr;
    for (std::uint32_t k = 0; k < before.v; ++k) {
      const ir::Node& n = p_.node(NodeId{k});
      ir::ForEachWrite(p_, n, [&](TensorId r) {
        if (r == root) found = &n;
      });
    }
    return found;
  };
  const auto stored = [&](TensorId t, std::uint8_t segment, NodeId before) {
    const TensorId root = p_.root(t);
    const ir::TensorDesc& rd = p_.tensor(root);
    const TensorId original = primitive_.at(root.v);
    const auto state = state_.find(original.v);
    const ir::Node* write = last_write(root, before);
    if (state == state_.end() || state->second->borrowed || state->second->ref.segment != segment ||
        write == nullptr || write->key != ir::Primitive(Op::kCacheStore) || write->src[0] != root ||
        rd.ne(2) != 1 || rd.ne(3) != 1)
      return false;
    const co::StepInput* cells = input(write->src[2]);
    return cells != nullptr && cells->kind == co::InputKind::kStoreCells &&
           cells->segment == segment && plain_cells(cells->cells, rd.ne(1), 0) &&
           write->src[2] == p_.root(write->src[2]) &&
           p_.tensor(write->src[2]).format.encoding == Encoding::kI64 &&
           p_.tensor(write->src[2]).shape().ne ==
               ir::ShapeOf({in_.token->shape.segments[segment].rows}).ne &&
           p_.tensor(write->src[1]).ne(1) == in_.token->shape.segments[segment].rows;
  };
  const auto mask = [&](TensorId t, std::uint8_t segment, std::uint64_t count,
                        std::uint64_t capacity, std::uint32_t block, Encoding encoding) {
    const ir::Node& m = p_.node(p_.producer(t));
    if (m.key != ir::Primitive(Op::kMaskBuild) || m.source(2).valid() ||
        overwritten.contains(p_.root(t)))
      return false;
    const auto mp = m.Params<ir::MaskParams>();
    const co::StepInput* held = input(m.src[1]);
    const ir::TensorDesc& td = p_.tensor(t);
    return mp.kind == ir::MaskKind::kCausal && mp.window == 0 && mp.block == 0 && held != nullptr &&
           held->kind == co::InputKind::kCellPositions && held->segment == segment &&
           held->read == count && plain_cells(held->cells, capacity, block) &&
           m.src[1] == p_.root(m.src[1]) &&
           p_.tensor(m.src[1]).shape().ne == ir::ShapeOf({count}).ne &&
           plain_positions(m.src[0], segment) && td.format.encoding == encoding &&
           td.ne(0) == count && td.ne(1) >= in_.token->shape.segments[segment].rows;
  };
  for (std::uint32_t k = 0; k < p_.nodes().size(); ++k) {
    const NodeId id{k};
    const ir::Node& n = p_.node(id);
    if (n.key == ir::Primitive(Op::kMaskBuild)) {
      const auto mp = n.Params<ir::MaskParams>();
      const co::StepInput* held = input(n.src[1]);
      if (mp.kind == ir::MaskKind::kAhead || (held != nullptr && held->cells.positions)) {
        const auto& out = p_.tensor(n.out[0]);
        const bool block = held != nullptr && held->cells.positions;
        if (held == nullptr || held->kind != co::InputKind::kCellPositions ||
            n.src[1] != p_.root(n.src[1]) || held->read != out.ne(0) ||
            held->read > held->cells.capacity || held->cells.capacity == 0 ||
            held->cells.capacity >
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
            held->cells.fixed || held->cells.per_row || held->cells.first_row != 0 ||
            held->cells.frozen || ((held->cells.block == 0) == block) ||
            (block && (held->cells.ring || held->cells.recent || mp.kind != ir::MaskKind::kCausal ||
                       mp.window != 0)) ||
            (!block && !held->cells.ring && mp.window != 0) || mp.block != 0 || mp.exact_rows ||
            mp.window > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
            p_.tensor(n.src[1]).format.encoding != Encoding::kI32 ||
            p_.tensor(n.src[1]).shape().ne != ir::ShapeOf({out.ne(0)}).ne ||
            !plain_positions(n.src[0], held->segment) || overwritten.contains(p_.root(n.out[0])) ||
            out.format.encoding != Encoding::kF16) {
          return Refused("a compressed or ahead mask requires its typed owner positions and cells");
        }
        const auto& segment = in_.token->shape.segments[held->segment];
        if (std::uint64_t{segment.past} + segment.rows >
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
            out.shape().ne != ir::ShapeOf({held->read, Round(segment.rows, 32)}).ne) {
          return Refused("a compressed or ahead mask exceeds its bounded rows");
        }
      }
    }
    if (options_.device_masks && n.key == ir::Primitive(Op::kMaskBuild) &&
        n.Params<ir::MaskParams>().exact_rows &&
        n.Params<ir::MaskParams>().kind != ir::MaskKind::kBidirectional &&
        n.Params<ir::MaskParams>().kind != ir::MaskKind::kDecision && !n.source(2).valid()) {
      const auto mp = n.Params<ir::MaskParams>();
      const co::StepInput* held = input(n.src[1]);
      const ir::TensorDesc& out = p_.tensor(n.out[0]);
      if ((mp.kind != ir::MaskKind::kCausal && mp.kind != ir::MaskKind::kWindow) || mp.block != 0 ||
          mp.window > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
          overwritten.contains(p_.root(n.out[0])) || held == nullptr ||
          held->kind != co::InputKind::kCellPositions || n.src[1] != p_.root(n.src[1]) ||
          held->read != out.ne(0) || held->cells.capacity == 0 ||
          held->cells.capacity >
              static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
          held->read > held->cells.capacity ||
          held->cells != co::CellKey{.capacity = held->cells.capacity,
                                     .frozen = held->cells.frozen,
                                     .read_block = held->cells.read_block} ||
          p_.tensor(n.src[1]).format.encoding != Encoding::kI32 ||
          p_.tensor(n.src[1]).shape().ne != ir::ShapeOf({out.ne(0)}).ne ||
          !ir::IsContiguous(p_.tensor(n.src[1])) || !plain_positions(n.src[0], held->segment) ||
          std::uint64_t{in_.token->shape.segments[held->segment].past} +
                  in_.token->shape.segments[held->segment].rows >
              held->cells.capacity ||
          out.shape().ne !=
              ir::ShapeOf({out.ne(0), in_.token->shape.segments[held->segment].rows}).ne ||
          out.format.encoding != Encoding::kF16) {
        return Refused("an exact device mask requires typed joined positions for its owner");
      }
      // Exact device masks always read the step's 1-section logical cache
      // positions (never a 4-section rotary input, which holds media M-RoPE
      // coordinates that diverge from logical cache offsets).
      exact_mask_positions_[n.out[0].v] = p_.root(n.src[0]);
    }
    if (n.key == ir::Fused(FusedKind::kSoftmaxPoolCompress)) {
      const auto p = n.Params<ir::CompressorParams>();
      const auto* reads = input(n.src[4]);
      const auto owner = p_.tensor(n.out[0]).segment;
      if (reads == nullptr || reads->kind != co::InputKind::kHostComputed ||
          reads->host.def != &co::CompressorPoolReadsInput() || reads->segment != owner ||
          owner >= in_.token->shape.segments.size() || reads->ratio != p.ratio ||
          reads->overlap != p.overlap || n.src[4] != p_.root(n.src[4]) ||
          reads->ring != p_.tensor(n.src[0]).ne(1) ||
          p_.tensor(n.src[2]).ne(1) != in_.token->shape.segments[owner].rows) {
        return Refused("a compressor requires its owner's typed bounded pool reads");
      }
    }
    if (n.key == ir::Fused(FusedKind::kRmsNormMulRope) &&
        (Selected(id) == kQsaPrepName || Selected(id) == kQsaPrepStreamingName)) {
      if (!positions(n.src[2], ir::kJoinedSegment, true) ||
          p_.tensor(n.src[0]).ne(2) != in_.token->shape.rows()) {
        return Refused("QSA prep requires the step's typed four-section positions for its rows");
      }
    }
    if (n.key != ir::Fused(FusedKind::kMeanPoolNormRopeStore) &&
        n.key != ir::Fused(FusedKind::kBlockSparseAttention))
      continue;
    const std::uint8_t segment = p_.tensor(n.out[0]).segment;
    if (segment >= in_.token->shape.segments.size())
      return Refused("QSA requires one declared owner");
    if (n.key == ir::Fused(FusedKind::kMeanPoolNormRopeStore)) {
      const auto pp = n.Params<ir::BlockPoolParams>();
      const ir::TensorDesc& raw = p_.tensor(n.src[0]);
      const ir::TensorDesc& blocks = p_.tensor(n.src[1]);
      const co::StepInput* starts = input(n.src[3]);
      const co::StepInput* cells = input(n.src[4]);
      const std::uint64_t count = p_.tensor(n.src[3]).ne(0) / 4;
      const auto block_input = [&](const co::StepInput* in, co::InputKind kind) {
        return in != nullptr && in->kind == kind && in->segment == segment && in->read == count &&
               plain_cells(in->cells, blocks.ne(1), pp.ratio);
      };
      const TensorId block_root = p_.root(n.src[1]);
      const auto block_state = state_.find(primitive_.at(block_root.v).v);
      if (!plain_positions(n.source(5), segment) ||
          !block_input(starts, co::InputKind::kBlockPositions) || starts->sections != 4 ||
          !block_input(cells, co::InputKind::kStoreCells) || n.src[3] != p_.root(n.src[3]) ||
          n.src[4] != p_.root(n.src[4]) || p_.tensor(n.src[4]).format.encoding != Encoding::kI64 ||
          block_state == state_.end() || block_state->second->borrowed ||
          block_state->second->ref.segment != segment || n.src[1] != block_root ||
          !stored(n.src[0], segment, id) || raw.view_offset != 0 || raw.ne(1) != count * pp.ratio ||
          raw.nb[0] != 4 || raw.nb[1] != raw.ne(0) * 4 || raw.ne(2) != 1 || raw.ne(3) != 1) {
        return Refused(
            "QSA pool requires typed block positions/cells and canonical stored raw rows");
      }
      continue;
    }
    const auto ap = n.Params<ir::BlockSparseAttnParams>();
    const ir::TensorDesc& keys = p_.tensor(n.src[1]);
    const ir::TensorDesc& values = p_.tensor(n.src[2]);
    const ir::TensorDesc& blocks = p_.tensor(n.src[4]);
    const std::uint64_t cells = keys.ne(1);
    const TensorId block_root = p_.root(n.src[4]);
    const ir::Node* pool = last_write(block_root, id);
    const auto canonical_cache = [&](TensorId t) {
      const ir::TensorDesc& td = p_.tensor(t);
      const ir::TensorDesc& root = p_.tensor(p_.root(t));
      const bool q8 =
          td.format.encoding == Encoding::kQ8_0 && root.format.encoding == Encoding::kQ8_0;
      const bool fp8 =
          td.format.encoding == Encoding::kF8E4M3 && root.format.encoding == Encoding::kF8E4M3;
      const std::uint64_t unit = q8 ? 34 : (fp8 ? 1 : 2);
      const std::uint64_t head_bytes = q8 ? (td.ne(0) / 32) * 34 : (fp8 ? td.ne(0) : td.ne(0) * 2);
      return stored(t, segment, id) && td.view_offset == 0 && td.ne(3) == 1 &&
             root.ne(0) == td.ne(0) * td.ne(2) && std::cmp_equal(td.nb[0], unit) &&
             td.nb[1] == root.nb[1] && td.nb[2] == head_bytes;
    };
    // Selection consumes the current block state, regardless of how its values
    // were computed. Its ordering source is either the native pool or the
    // latest canonical indexed store, never an arbitrary alias/write.
    const bool native_pool =
        pool != nullptr && pool->key == ir::Fused(FusedKind::kMeanPoolNormRopeStore) &&
        pool->Params<ir::BlockPoolParams>().ratio == ap.ratio &&
        p_.tensor(pool->out[0]).segment == segment && p_.root(pool->src[5]) == p_.root(n.src[8]) &&
        p_.tensor(pool->src[5]).view_offset == p_.tensor(n.src[8]).view_offset &&
        p_.tensor(pool->src[5]).shape().ne == p_.tensor(n.src[8]).shape().ne &&
        p_.tensor(pool->src[3]).ne(0) == 4 * blocks.ne(1);
    const auto indexed_blocks = [&] {
      if (pool == nullptr || pool->key != ir::Primitive(Op::kCacheStore) ||
          pool->src[0] != block_root || p_.tensor(pool->out[0]).segment != segment)
        return false;
      const auto state = state_.find(primitive_.at(block_root.v).v);
      const auto* indices = input(pool->src[2]);
      const auto& root = p_.tensor(block_root);
      const auto& rows = p_.tensor(pool->src[1]);
      return state != state_.end() && !state->second->borrowed &&
             state->second->ref.segment == segment && root.format.encoding == Encoding::kBF16 &&
             root.ne(2) == 1 && root.ne(3) == 1 && indices != nullptr &&
             indices->kind == co::InputKind::kStoreCells && indices->segment == segment &&
             indices->read == blocks.ne(1) && plain_cells(indices->cells, root.ne(1), ap.ratio) &&
             pool->src[2] == p_.root(pool->src[2]) &&
             p_.tensor(pool->src[2]).format.encoding == Encoding::kI64 &&
             p_.tensor(pool->src[2]).shape().ne == ir::ShapeOf({blocks.ne(1)}).ne &&
             rows.shape().ne == ir::ShapeOf({root.ne(0), blocks.ne(1)}).ne &&
             rows.format.encoding == Encoding::kBF16;
    };
    if (!plain_positions(n.source(8), segment) || (!native_pool && !indexed_blocks()) ||
        blocks.view_offset != 0 || blocks.nb[0] != 2 || blocks.nb[1] != blocks.ne(0) * 2 ||
        blocks.ne(2) != 1 || blocks.ne(3) != 1 || cells != blocks.ne(1) * ap.ratio ||
        !canonical_cache(n.src[1]) || !canonical_cache(n.src[2]) ||
        keys.format.encoding != values.format.encoding ||
        p_.tensor(p_.root(n.src[1])).ne(1) != p_.tensor(p_.root(n.src[2])).ne(1) ||
        values.shape().ne != keys.shape().ne ||
        !mask(n.src[5], segment, cells, p_.tensor(p_.root(n.src[1])).ne(1), 0, Encoding::kF32) ||
        !mask(n.src[6], segment, blocks.ne(1), p_.tensor(block_root).ne(1), ap.ratio,
              Encoding::kF32) ||
        !mask(n.src[7], segment, cells, p_.tensor(p_.root(n.src[1])).ne(1), 0, Encoding::kF16)) {
      return Refused(
          "QSA selection requires its typed pool, stored caches and canonical causal masks");
    }
  }
  return {};
}

// Several owners' rows joined in a llmp.vecq product (the plan's
// owner_row_invariant), or a D-092 exact verify's rows: each token's
// reduction takes its one-token product's configuration, keeping each row's
// results its lone step's.
void Lowering::OwnersAlone(ggml_tensor* vecq) const {
  if (plan_.owner_row_invariant || device_.row_invariant) SetVecQOneToken(vecq);
}

// The logical cache positions a QSA kernel reads (I32 [t]): the step's
// 1-section positions root, or the IR's contiguous [rows] view for one owner.
ggml_tensor* Lowering::SegmentPositions(const ir::Node& n, std::size_t i, NodeId /*id*/) {
  return made_.at(n.src.at(i).v);
}

void Lowering::Node(ggml_tensor* t, NodeId planned, bool step) {
  out_.nodes.push_back(t);
  if (step || (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE &&
               t->op != GGML_OP_TRANSPOSE && t->op != GGML_OP_NONE)) {
    launched_.at(planned.v).push_back(t);
  }
}

std::expected<void, KernelFailure> Lowering::Index() {
  made_.assign(p_.tensor_count(), nullptr);
  primitive_.assign(p_.tensor_count(), TensorId{});
  for (std::uint32_t t = 0; t < plan_.tensors.size(); ++t) {
    const TensorId planned = plan_.tensors[t];
    if (planned.valid()) {
      if (planned.v >= primitive_.size()) return Refused("the plan maps a tensor past its graph");
      // A decomposition can return an existing leaf unchanged (hash Route's
      // selected IDs). Its later output is another forward alias, not the
      // input/weight/state identity used by the step's binding interface.
      const auto planned_key = p_.node(p_.producer(planned)).key;
      const bool leaf = planned_key == ir::Primitive(Op::kInput) ||
                        planned_key == ir::Primitive(Op::kWeight) ||
                        planned_key == ir::Primitive(Op::kState);
      if (!leaf || g_.node(g_.producer(TensorId{t})).key == planned_key)
        primitive_[planned.v] = TensorId{t};
    }
  }
  readers_.assign(p_.tensor_count(), {});
  for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
    for (const TensorId s : p_.nodes()[i].sources()) {
      if (s.valid()) readers_.at(s.v).push_back(NodeId{i});
    }
  }
  launched_.assign(p_.nodes().size(), {});
  quiet_.assign(p_.nodes().size(), false);
  impl_of_.assign(p_.nodes().size(), kNoImplementation);
  for (const planner::Selected& s : plan_.steps) {
    if (s.implementation >= registry_.size() || s.nodes.empty())
      return Refused("a selected step has no implementation or nodes");
    const auto& capability = registry_.at(s.implementation).capability;
    if (!capability || capability->group != s.group)
      return Refused("a selected step differs from its declared capability/group");
    for (const NodeId id : s.nodes) {
      if (!id.valid() || id.v >= p_.nodes().size() || impl_of_[id.v] != kNoImplementation)
        return Refused("a selected node is absent or computed twice");
      const auto key = p_.node(id).key;
      const bool batch = capability->op == ir::Fused(FusedKind::kGroupedStores) &&
                         key == ir::Primitive(Op::kCacheStore) && !s.batch.empty();
      if (capability->op != key && !batch)
        return Refused("a selected implementation computes another typed IR operation");
      impl_of_[id.v] = s.implementation;
    }
  }
  if (in_.token)
    for (const co::StepInput& input : in_.token->step.inputs) {
      if (!input.tensor.valid() || input.tensor.v >= g_.tensor_count() ||
          g_.node(g_.producer(input.tensor)).key != ir::Primitive(Op::kInput) ||
          g_.tensor(input.tensor).is_view() || !inputs_.emplace(input.tensor.v, &input).second) {
        return Refused("the staging interface requires unique input leaves");
      }
    }
  for (const co::StepWeight& w : in_.io.weights) weights_[w.tensor.v] = &w;
  if (in_.token)
    for (const co::StepState& s : in_.token->step.state) state_[s.tensor.v] = &s;
  for (std::size_t a = 0; a < plan_.applied.size(); ++a) {
    for (const NodeId made : plan_.applied[a].made) applied_[made.v] = a;
  }
  // The GGML nodes a fused node runs over, in the primitive graph's order
  // (Run): a fused kind GGML implements over its primitive nodes, from a
  // rewrite that made only it.
  for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
    const ir::Node& n = p_.nodes()[i];
    if (n.key.op != Op::kFused || n.key.fused == FusedKind::kOwnerAttention || Direct(NodeId{i}))
      continue;
    const auto at = applied_.find(i);
    if (at == applied_.end())
      return Refused(std::format("{} no rewrite made", ir::OpKeyName(n.key)));
    const planner::Applied& a = plan_.applied[at->second];
    if (a.made.size() != 1) return Refused("a fused node of a rewrite that made several");
    for (const NodeId r : a.replaced)
      replaced_.push_back({.primitive = r, .fused = NodeId{i}, .made = false});
  }
  std::ranges::sort(replaced_, {}, &Replaced::primitive);
  // A preparation into MXFP8 rows of a gated norm's result (through its
  // reshape): llmp.gdn.norm_gate writes the rows itself.
  for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
    const ir::Node& n = p_.nodes()[i];
    if (n.key != ir::Primitive(Op::kPrepare) || !ir::PreparedRows(p_.tensor(n.out[0]).format))
      continue;
    const auto alone_read = [&](TensorId t) {
      return readers_.at(t.v).size() == 1 && !std::ranges::contains(p_.outputs(), t) &&
             !std::ranges::contains(p_.keep(), t);
    };
    TensorId t = n.src[0];
    bool alone = true;
    while (alone && p_.node(p_.producer(t)).key == ir::Primitive(Op::kReshape)) {
      alone = alone_read(t);
      t = p_.node(p_.producer(t)).src[0];
    }
    const NodeId from = p_.producer(t);
    if (alone && alone_read(t) && p_.node(from).key == ir::Fused(FusedKind::kNormGate) &&
        Direct(from)) {
      folded_[i] = from;
    }
  }
  return {};
}

bool Lowering::MaskOnly(TensorId t) const {
  const auto& readers = readers_.at(t.v);
  return !readers.empty() && std::ranges::all_of(readers, [&](NodeId r) {
    return p_.node(r).key == ir::Primitive(Op::kMaskBuild);
  });
}

std::expected<void, KernelFailure> Lowering::Matches(const ir::TensorDesc& want,
                                                     const ggml_tensor* got,
                                                     std::string_view what) const {
  const auto type = TypeOf(want.format.encoding);
  // Cross-layer contract: 2-source FusedKind::kRmsNormMulRope keeps
  // DataType::kF32 in the IR so the CPU reference executor uses F32, while the
  // GGML lowering allocates and writes GGML_TYPE_F16 in the physical buffer for
  // the downstream flash-attention consumer (MakeDirect's kDsv4QHead). That
  // tensor, its views, reshapes, permutations, and contiguous copies are the
  // only tensors Matches takes in a type differing from the IR's.
  const bool f16_q = want.format.encoding == Encoding::kF32 && got->type == GGML_TYPE_F16 &&
                     f16_queries_.contains(got);
  const bool bf16_hc = want.format.encoding == Encoding::kF32 && got->type == GGML_TYPE_BF16 &&
                       bf16_hc_residuals_.contains(got);
  const bool q16_0 = want.format.encoding == Encoding::kQ16_0 && got->type == GGML_TYPE_I16 &&
                     want.ne(0) % 128 == 0;
  const std::uint64_t scale = (f16_q || bf16_hc) ? 2 : 1;
  bool same = (type.has_value() && got->type == *type) || f16_q || bf16_hc || q16_0;
  for (std::size_t d = 0; d < 4 && same; ++d) {
    const std::uint64_t want_ne =
        (q16_0 && d == 0) ? (want.ne(0) / static_cast<std::uint64_t>(kQ16_0BlockElements)) *
                                static_cast<std::uint64_t>(kQ16_0BlockI16)
                          : want.ne(d);
    same = static_cast<std::uint64_t>(got->ne[d]) == want_ne;
    // Singleton storage-unit strides have no observable displacement. GGML
    // fixes nb[0] to its type size and uses canonical inactive view strides.
    // Every live-axis stride remains exact, including the F16 query scale.
    if (same && want.nb.at(0) != 0 && ObservableStride(want, d) && !(q16_0 && d == 0))
      same = want.nb.at(d) % scale == 0 &&
             static_cast<std::uint64_t>(got->nb[d]) == want.nb.at(d) / scale;
  }
  if (!same) {
    return Refused(std::format("{} made {} [{}, {}, {}, {}] nb [{}, {}, {}, {}], not the IR's {}",
                               what, ggml_type_name(got->type), got->ne[0], got->ne[1], got->ne[2],
                               got->ne[3], got->nb[0], got->nb[1], got->nb[2], got->nb[3],
                               format::Info(want.format.encoding).name));
  }
  return {};
}

std::expected<ggml_tensor*, KernelFailure> Lowering::MakeLeaf(const ir::Node& n) {
  const TensorId out = n.out[0];
  const ir::TensorDesc& d = p_.tensor(out);
  const TensorId prim = primitive_.at(out.v);
  if (n.key.op == Op::kWeight && prim.valid()) {
    // A weight of several parts (or one in an encoding GGML has no type
    // for): a leaf a part.
    const auto at = weights_.find(prim.v);
    if (at == weights_.end()) return Refused("a weight the step does not list");
    if (at->second->parts.size() != 1 || d.format.encoding == Encoding::kMxfp8 ||
        d.format.encoding == Encoding::kFp8Scaled || d.format.encoding == Encoding::kPq2_0 ||
        d.format.encoding == Encoding::kExl3Trellis ||
        (d.format.encoding == Encoding::kNvfp4 &&
         d.format.layout != format::Layout::kGgmlNvfp4Blocks)) {
      return MakeParts(out, d, *at->second);
    }
  }
  const bool q16_0_state =
      n.key.op == Op::kState && d.format.encoding == Encoding::kQ16_0 && d.ne(0) % 128 == 0;
  const auto type =
      q16_0_state ? std::optional<ggml_type>{GGML_TYPE_I16} : TypeOf(d.format.encoding);
  if (!prim.valid() || !type) return Refused("a leaf of no primitive tensor or GGML type");
  const bool blocks = d.format.layout == format::Layout::kGgmlBlocks ||
                      d.format.layout == format::Layout::kGgmlNvfp4Blocks;
  if (d.format.layout != format::Layout::kDense && !blocks) {
    return Refused(std::format("a leaf in layout {}", format::Info(d.format.layout).name));
  }
  std::array<std::int64_t, 4> ne{};
  for (std::size_t i = 0; i < 4; ++i) ne.at(i) = static_cast<std::int64_t>(d.ne(i));
  if (q16_0_state) {
    ne.at(0) =
        static_cast<std::int64_t>((d.ne(0) / static_cast<std::uint64_t>(kQ16_0BlockElements)) *
                                  static_cast<std::uint64_t>(kQ16_0BlockI16));
  }
  const int rank = std::max<int>(1, d.shape().rank);
  if (n.key.op == Op::kInput) {
    if (!in_.token) {
      if (!std::ranges::contains(in_.io.inputs, prim) || d.is_view() ||
          d.segment == ir::kJoinedSegment)
        return Refused("a spatial input is not an exact owned graph port");
      ggml_tensor* t = ggml_new_tensor(c_, *type, rank, ne.data());
      input_leaves_.emplace_back(
          t, InputSlot{.tensor = prim,
                       .segment = d.segment,
                       .kind = InputKind::kStepBytes,
                       .invariant = std::ranges::contains(plan_.invariant, prim)});
      out_.leaves.push_back({.tensor = t, .primitive = prim});
      return t;
    }
    if (in_.collective && d.role == ir::Role::kConstant && !inputs_.contains(prim.v)) {
      auto* t = ggml_new_tensor(c_, *type, rank, ne.data());
      input_leaves_.emplace_back(
          t, InputSlot{.tensor = prim,
                       .kind = InputKind::kStepBytes,
                       .invariant = std::ranges::contains(plan_.invariant, prim),
                       .partition_constant = true});
      out_.leaves.push_back({.tensor = t, .primitive = prim});
      return t;
    }
    const auto at = inputs_.find(prim.v);
    if (at == inputs_.end()) return Refused("an input the step does not list");
    const co::StepInput& input = *at->second;
    InputSlot slot{.tensor = prim, .segment = input.segment};
    switch (input.kind) {
      case co::InputKind::kTokens:
        slot.kind = InputKind::kTokens;
        break;
      case co::InputKind::kPositions:
        slot.kind = InputKind::kPositions;
        slot.sections = std::max<std::uint32_t>(input.sections, 1);
        break;
      case co::InputKind::kOutputRows:
        slot.kind = InputKind::kOutputRows;
        break;
      case co::InputKind::kSampleRows:
        slot.kind = InputKind::kSampleRows;
        break;
      case co::InputKind::kStoreCells:
        slot.kind = InputKind::kStoreCells;
        slot.cells = {.capacity = input.cells.capacity,
                      .ring = input.cells.ring,
                      .fixed = input.cells.fixed,
                      .block = input.cells.block,
                      .per_row = input.cells.per_row,
                      .first_row = input.cells.first_row};
        slot.read = input.read;
        break;
      case co::InputKind::kCellPositions:
        if (input.values) {
          // Staged values (StepContext::CellPositionValues) any node reads.
          slot.kind = InputKind::kCellPositions;
          slot.cells = {.capacity = input.cells.capacity,
                        .ring = input.cells.ring,
                        .frozen = input.cells.frozen,
                        .fixed = input.cells.fixed,
                        .block = input.cells.block,
                        .per_row = input.cells.per_row,
                        .first_row = input.cells.first_row,
                        .positions = input.cells.positions,
                        .recent = input.cells.recent,
                        .chunk = input.cells.chunk};
          slot.read = input.read;
          slot.first = input.first;
          slot.sub_first = input.sub_first;
          slot.sub_rows = input.sub_rows;
          break;
        }
        // Read only by masks, which derive (device) or fold in (host) them.
        if (!MaskOnly(out)) return Refused("cells' positions read by more than a mask");
        return nullptr;
      case co::InputKind::kStream:
      case co::InputKind::kResidual:
      case co::InputKind::kCarry:
      case co::InputKind::kSide:
        return Refused("a lone component's input");
      case co::InputKind::kSideRows:
        slot.kind = InputKind::kSideRows;
        slot.count = input.read;
        slot.component = input.component;
        break;
      case co::InputKind::kBlockPositions: {
        slot.kind = InputKind::kBlockPositions;
        slot.cells = {.capacity = input.cells.capacity, .block = input.cells.block};
        slot.read = input.read;
        slot.sections = std::max<std::uint32_t>(input.sections, 1);
        // When every needed consumer is a fused block pool (llmp.qsa.pool /
        // llmp.qsa.pool.streaming), scope the staged tensor to the step's
        // O(chunk) block window [first_block, first_block + step_blocks)
        // instead of O(context) total_blocks.
        const auto& readers = readers_.at(out.v);
        bool fused_pool_only = !readers.empty() && input.cells.block != 0 &&
                               input.segment < in_.token->shape.segments.size();
        for (const NodeId reader : readers) {
          if (!needed_.at(reader.v)) continue;
          const ir::Node& rn = p_.node(reader);
          if (rn.key != ir::Fused(FusedKind::kMeanPoolNormRopeStore) || rn.nsrc <= 3 ||
              rn.src[3] != out) {
            fused_pool_only = false;
            break;
          }
        }
        if (fused_pool_only) {
          const std::uint64_t rows = in_.token->shape.segments[input.segment].rows;
          const std::uint64_t ratio = input.cells.block;
          const std::uint64_t step_blocks = (rows + ratio - 1) / ratio;
          if (step_blocks >= 1 && step_blocks <= input.read) {
            slot.read = step_blocks;
            slot.step_window = true;
            ne[0] = static_cast<std::int64_t>(std::uint64_t{slot.sections} * step_blocks);
            step_window_block_positions_.insert(out.v);
          }
        }
        break;
      }
      case co::InputKind::kCommitRows: {
        // A verify's save, which the caller keeps: bound at its address,
        // never staged.
        ggml_tensor* t = ggml_new_tensor(c_, *type, rank, ne.data());
        external_.emplace_back(t, &input);
        out_.leaves.push_back({.tensor = t, .primitive = prim});
        return t;
      }
      case co::InputKind::kVisibleCells: {
        if (input.segment >= in_.token->shape.segments.size() || d.segment != input.segment ||
            d.format.encoding != Encoding::kI32 ||
            d.shape().ne != ir::ShapeOf({in_.token->shape.segments[input.segment].rows}).ne)
          return Refused("visible counts disagree with their owner rows");
        const auto values = co::InputValues(input, in_.token->shape, {});
        if (!values) return Refused(values.error());
        slot.kind = InputKind::kVisibleCells;
        slot.cells = {
            .capacity = input.cells.capacity, .block = input.cells.block, .positions = true};
        slot.read = input.read;
        slot.visible_capacity = input.visible_capacity;
        break;
      }
      case co::InputKind::kHostComputed: {
        // These are computed inputs, never caller-supplied byte buffers.
        // Validate both their geometry and their complete value count before
        // exposing a slot the runner will stage.
        const co::HostInputDef* def = input.host.def;
        if (def == nullptr || def->count == nullptr || def->emit == nullptr || input.read != 0 ||
            input.sections != 1 ||
            (def->joined ? input.segment != ir::kJoinedSegment
                         : input.segment >= in_.token->shape.segments.size())) {
          return Refused("a host-computed input has invalid typed metadata");
        }
        if (def->validate != nullptr) {
          if (auto ok = def->validate(input, in_.token->shape); !ok) {
            return Refused(ok.error());
          }
        }
        std::vector<co::SegmentRows> segments;
        segments.reserve(in_.token->shape.segments.size());
        std::uint32_t first_row = 0;
        for (const auto& s : in_.token->shape.segments) {
          segments.push_back({.first_row = first_row,
                              .rows = s.rows,
                              .past = s.past,
                              .read_cells = s.read_cells,
                              .outputs = s.outputs});
          first_row += s.rows;
        }
        const co::HostInputSpec spec{.def = def, .ratio = input.ratio, .overlap = input.overlap};
        // Check the count before computing values, so malformed metadata cannot
        // request an allocation larger than the tensor the planner placed.
        const std::uint64_t count = def->count(spec, segments, input.segment, input.cells);
        if (d.shape().ne != ir::ShapeOf({count}).ne)
          return Refused("a host-computed input disagrees with its typed geometry");
        const auto values = co::InputValues(input, in_.token->shape, {});
        if (!values || d.shape().ne != ir::ShapeOf({values ? values->size() : 0}).ne ||
            d.format.encoding != def->encoding) {
          return Refused("a host-computed input disagrees with its typed geometry");
        }
        slot.kind = InputKind::kHostComputed;
        slot.host = def;
        slot.cells = {.capacity = input.cells.capacity,
                      .ring = input.cells.ring,
                      .frozen = input.cells.frozen,
                      .fixed = input.cells.fixed,
                      .block = input.cells.block,
                      .per_row = input.cells.per_row,
                      .first_row = input.cells.first_row,
                      .positions = input.cells.positions,
                      .recent = input.cells.recent};
        slot.ratio = input.ratio;
        slot.overlap = input.overlap;
        slot.ring = input.ring;
        break;
      }
      case co::InputKind::kHadamard:
        if (input.read == 0 || (input.read & (input.read - 1)) != 0 ||
            d.format.encoding != Encoding::kF32 ||
            d.shape().ne != ir::ShapeOf({input.read, input.read}).ne ||
            d.role != ir::Role::kConstant) {
          return Refused("a Hadamard constant disagrees with its order");
        }
        slot.kind = InputKind::kHadamard;
        slot.read = input.read;
        break;
      case co::InputKind::kHadamardSigns:
        if (input.read == 0 || d.format.encoding != Encoding::kF32 ||
            d.shape().ne != ir::ShapeOf({input.read}).ne || d.role != ir::Role::kConstant ||
            input.sign_bits.size() != (input.read + 7U) / 8U) {
          return Refused("a Hadamard sign constant disagrees with its width");
        }
        slot.kind = InputKind::kHadamardSigns;
        slot.read = input.read;
        slot.sign_bits = input.sign_bits;
        break;
      case co::InputKind::kFeatures:
        // A drafter's rows' features: copied in on the device by the
        // engine, from where the step's work names them.
        slot.kind = InputKind::kFeatures;
        break;
      case co::InputKind::kEmbeds:
      case co::InputKind::kEmbedRows:
      case co::InputKind::kSpanEnds:
      case co::InputKind::kLayerEmbeds: {
        // Injected rows and their spans: staged from the segment's work.
        const bool joined =
            input.kind == co::InputKind::kEmbedRows || input.kind == co::InputKind::kLayerEmbeds;
        const auto rows = [&]() -> std::uint32_t {
          if (joined) return in_.token->shape.rows();
          if (input.segment < in_.token->shape.segments.size()) {
            return in_.token->shape.segments[input.segment].rows;
          }
          return 0U;
        }();
        const bool values =
            input.kind == co::InputKind::kEmbeds || input.kind == co::InputKind::kLayerEmbeds;
        if ((joined != (input.segment == ir::kJoinedSegment)) || rows == 0 ||
            d.format.encoding != (values ? Encoding::kF32 : Encoding::kI32) ||
            d.shape().ne != (values ? ir::ShapeOf({d.ne(0), rows}) : ir::ShapeOf({rows})).ne)
          return Refused("an injected rows input disagrees with its segment's rows");
        if (input.kind == co::InputKind::kLayerEmbeds) {
          slot.kind = InputKind::kLayerEmbeds;
          slot.component = input.component;
        } else if (values) {
          slot.kind = InputKind::kEmbeds;
        } else if (joined) {
          slot.kind = InputKind::kEmbedRows;
        } else {
          slot.kind = InputKind::kSpanEnds;
        }
        break;
      }
      case co::InputKind::kSequenceBounds: {
        const auto rows = in_.token->shape.rows();
        if (input.segment != ir::kJoinedSegment || rows == 0 ||
            d.format.encoding != Encoding::kI32 || d.shape().ne != ir::ShapeOf({2, rows}).ne) {
          return Refused("sequence bounds disagree with the step's rows");
        }
        slot.kind = InputKind::kSequenceBounds;
        break;
      }
      case co::InputKind::kQueryTags:
      case co::InputKind::kCellTags: {
        const bool is_query = input.kind == co::InputKind::kQueryTags;
        if (input.segment == ir::kJoinedSegment ||
            input.segment >= in_.token->shape.segments.size() ||
            d.format.encoding != Encoding::kI32 || d.ne(0) != 2 || d.ne(2) != 1 || d.ne(3) != 1) {
          return Refused("decision tags disagree with their segment");
        }
        const std::uint64_t want =
            is_query ? in_.token->shape.segments[input.segment].rows : input.read;
        if (want == 0 || d.ne(1) != want) {
          return Refused("decision tags length disagrees with segment rows or read cells");
        }
        slot.kind = is_query ? InputKind::kQueryTags : InputKind::kCellTags;
        slot.read = is_query ? 0 : input.read;
        break;
      }
      case co::InputKind::kLabelIds: {
        if (input.segment == ir::kJoinedSegment ||
            input.segment >= in_.token->shape.segments.size() ||
            d.format.encoding != Encoding::kI32 || d.ne(1) != 1 || d.ne(2) != 1 || d.ne(3) != 1) {
          return Refused("decision label ids disagree with their segment");
        }
        const std::uint64_t want = in_.token->shape.segments[input.segment].label_count;
        if (want == 0 || d.ne(0) != want) {
          return Refused("decision label ids length disagrees with segment label_count");
        }
        slot.kind = InputKind::kLabelIds;
        slot.read = want;
        break;
      }
      case co::InputKind::kOutputCells: {
        // A target's tap rows' cells: its segment's last rows' store cells.
        const auto outputs = static_cast<std::uint32_t>(d.ne(0));
        if (input.cells.fixed || input.cells.block != 0) {
          return Refused("a tap's cells of fixed or block state");
        }
        if (input.segment >= in_.token->shape.segments.size() || outputs == 0 ||
            outputs != in_.token->shape.segments[input.segment].outputs) {
          return Refused("a tap's cells of no segment's outputs");
        }
        slot.kind = InputKind::kStoreCells;
        slot.cells = {.capacity = input.cells.capacity,
                      .ring = input.cells.ring,
                      .per_row = input.cells.per_row,
                      .first_row = input.cells.first_row};
        slot.outputs = outputs;
        break;
      }
    }
    ggml_tensor* t = ggml_new_tensor(c_, *type, rank, ne.data());
    input_leaves_.emplace_back(t, slot);
    out_.leaves.push_back({.tensor = t, .primitive = prim});
    return t;
  }
  if (n.key.op == Op::kWeight && in_.addresses.weight_rows) {
    const auto at = weights_.find(prim.v);
    const auto rows = in_.addresses.weight_rows(at->second->ref);
    if (rows != 0) {
      if (rank != 2 || std::cmp_greater(rows, ne[1])) {
        return Refused("a row-paged weight is not a bounded table");
      }
      ne[1] = static_cast<std::int64_t>(rows);
    }
  }
  ggml_tensor* t = ggml_new_tensor(c_, *type, rank, ne.data());
  if (n.key.op == Op::kWeight) {
    const auto at = weights_.find(prim.v);
    format::TensorFormat expected_format = d.format;
    expected_format.shape.ne[1] = static_cast<std::uint64_t>(ne[1]);
    const auto extents = format::PartsOf(expected_format);
    if (!extents || extents->size() != 1 || (*extents)[0].role != format::PartRole::kData ||
        ggml_nbytes(t) != (*extents)[0].bytes || ggml_nbytes(t) > (*extents)[0].readable) {
      return Refused("a weight leaf's GGML byte size disagrees with its format extent");
    }
    // As the builders bind a block-quantized weight whose rows are not
    // whole padded steps: the artifact's readable range covers the read
    // past each row (artifact/representation.h kGgmlRowPadding).
    if (blocks && format::Info(d.format.encoding).block_elements > 1 &&
        d.ne(0) % format::kGgmlRowPadding != 0) {
      MarkRowPaddingReadable(t);
    }
    if (at->second->ref.expert_array) {
      // Its experts at the runner's pitch (a slab's), as the builders
      // stride a prepared expert array.
      const std::uint64_t stride =
          options_.expert_stride ? options_.expert_stride(at->second->ref) : 0;
      if (stride != 0) {
        if (stride == std::numeric_limits<std::uint64_t>::max())
          return Refused(
              "heterogeneous variable-stride expert arrays are not yet supported in "
              "uniform GGML lowering");
        if (stride < t->nb[2]) return Refused("an expert array's pitch below an expert's bytes");
        t->nb[2] = stride;
        t->nb[3] = stride * static_cast<std::uint64_t>(t->ne[2]);
      }
    }
    weight_leaves_.emplace_back(t, at->second);
    weight_tensors_.insert(t);
  } else if (n.key.op == Op::kState) {
    const auto at = state_.find(prim.v);
    if (at == state_.end()) return Refused("a state tensor the step does not list");
    state_leaves_.emplace_back(t, at->second);
    state_tensors_.insert(t);
  } else {
    return Refused(std::format("a leaf of role {}", ir::RoleName(d.role)));
  }
  out_.leaves.push_back({.tensor = t, .primitive = prim});
  return t;
}

bool Lowering::BlockScaledGemm(TensorId weight) const {
  if (p_.tensor(weight).format.encoding != Encoding::kNvfp4) return false;
  return std::ranges::any_of(p_.nodes(), [&](const ir::Node& n) {
    return n.key == ir::Fused(FusedKind::kMoeExperts) && std::ranges::contains(n.sources(), weight);
  });
}

std::expected<ggml_tensor*, KernelFailure> Lowering::MakeParts(TensorId out,
                                                               const ir::TensorDesc& d,
                                                               const co::StepWeight& w) {
  const auto bytes = [&](std::int64_t ne0, std::int64_t ne1, std::int64_t ne2) {
    std::array<std::int64_t, 4> ne{ne0, ne1, ne2, 1};
    return ggml_new_tensor(c_, GGML_TYPE_I8, ne2 > 1 ? 3 : 2, ne.data());
  };
  const auto k = static_cast<std::int64_t>(d.ne(0));
  const std::uint64_t slots = in_.addresses.weight_rows ? in_.addresses.weight_rows(w.ref) : 0;
  if (slots > d.ne(1)) return Refused("a row-paged weight exceeds its table");
  const auto rows = static_cast<std::int64_t>(slots != 0 ? slots : d.ne(1));
  const auto matrices = static_cast<std::int64_t>(d.ne(2) * d.ne(3));
  auto& parts = parts_[out.v];
  ggml_tensor* first = nullptr;
  const auto part = [&](format::PartRole role, ggml_tensor* t) {
    parts[role] = t;
    part_leaves_.emplace_back(t, &w, role);
    weight_tensors_.insert(t);
    out_.leaves.push_back({.tensor = t, .primitive = primitive_.at(out.v), .part = role});
    if (first == nullptr) first = t;
  };
  if (options_.selected_source != nullptr &&
      ((d.format.encoding == Encoding::kExl3Trellis &&
        d.format.layout == format::Layout::kExl3Tiles) ||
       (d.format.encoding == Encoding::kTfq6 && d.format.layout == format::Layout::kTfq6Tiles)) &&
      matrices >= 1 && slots == 0 && (!w.ref.expert_array || !in_.addresses.expert_part)) {
    if (w.ref.expert_array && options_.expert_stride &&
        options_.expert_stride(w.ref) == std::numeric_limits<std::uint64_t>::max()) {
      return Refused(
          "heterogeneous variable-stride EXL3 expert arrays cannot use the uniform tiles "
          "fallback");
    }
    auto one = d.format;
    one.shape.rank = 2;
    one.shape.ne[2] = one.shape.ne[3] = 1;
    const auto extents = format::PartsOf(one);
    if (!extents || extents->size() != w.parts.size())
      return Refused("invalid selected weight parts");
    for (const auto& extent : extents->parts()) {
      const auto count = std::ranges::count_if(
          w.parts, [&](const auto& entry) { return entry.second == extent.role; });
      if (count != 1 || extent.readable > static_cast<std::uint64_t>(INT64_MAX))
        return Refused("missing, duplicate or oversized selected weight part");
      part(extent.role, bytes(static_cast<std::int64_t>(extent.readable), matrices, 1));
    }
  } else if (options_.selected_source != nullptr && w.ref.expert_array && !BlockScaledGemm(out)) {
    // The selected decoder owns the format; every physical part is carried
    // at its checked expert pitch, including native blocks with a separate
    // tensor scale and row-interleaved/scale-atom expert arrays.
    if (!in_.addresses.expert_part) return Refused("split expert parts have no source binding");
    auto one = d.format;
    one.shape.rank = 2;
    one.shape.ne[2] = one.shape.ne[3] = 1;
    const auto extents = format::PartsOf(one);
    if (!extents || extents->size() != w.parts.size() || matrices <= 0)
      return Refused("split expert parts are incomplete");
    for (const auto& e : extents->parts()) {
      const auto named = std::ranges::find(w.parts, e.role, [](const auto& p) { return p.second; });
      if (named == w.parts.end() ||
          std::ranges::count_if(w.parts, [&](const auto& p) { return p.second == e.role; }) != 1)
        return Refused("split expert part is missing or duplicated");
      const auto binding = in_.addresses.expert_part(w.ref.stage, named->first);
      if (binding && binding->is_heterogeneous()) {
        const bool is_fitq = d.format.encoding == Encoding::kFitqTrellis &&
                             d.format.layout == format::Layout::kFitqTiles;
        const bool is_exl3 = d.format.encoding == Encoding::kExl3Trellis &&
                             d.format.layout == format::Layout::kExl3Tiles;
        const bool is_tfq6 =
            d.format.encoding == Encoding::kTfq6 && d.format.layout == format::Layout::kTfq6Tiles;
        if (is_fitq) {
          if (binding->role != e.role ||
              binding->slices.size() != static_cast<std::size_t>(matrices) ||
              binding->address == 0 || binding->bytes == 0 || binding->bytes > INT64_MAX)
            return Refused("heterogeneous expert source binding is incomplete or oversized");
          std::vector<SelectedExpertSlice> rel_slices;
          rel_slices.reserve(binding->slices.size());
          for (const auto& s : binding->slices) {
            if (s.format.encoding != one.encoding || s.format.layout != one.layout ||
                s.format.shape != one.shape || s.address < binding->address)
              return Refused("heterogeneous expert slice format or span is inconsistent");
            const std::uint64_t rel_off = s.address - binding->address;
            if (rel_off > binding->bytes || s.readable == 0 ||
                s.readable > binding->bytes - rel_off)
              return Refused("heterogeneous expert slice format or span is inconsistent");
            const auto e_extents = format::PartsOf(s.format);
            const auto e_part =
                e_extents ? e_extents->Find(e.role) : std::optional<format::PartExtent>{};
            if (!e_part || e_part->bytes != s.bytes || s.readable < e_part->bytes)
              return Refused("heterogeneous expert slice extent differs from its format");
            rel_slices.push_back(SelectedExpertSlice{
                .offset = rel_off, .bytes = s.bytes, .readable = s.readable, .format = s.format});
          }
          auto* t = ggml_new_tensor_1d(c_, GGML_TYPE_I8, static_cast<std::int64_t>(binding->bytes));
          if (!t) return Refused("empty heterogeneous split expert part");
          part_slices_[out.v][e.role] = std::move(rel_slices);
          part(e.role, t);
          continue;
        }
        if (is_exl3 || is_tfq6) {
          if (binding->role != e.role || binding->format.encoding != one.encoding ||
              binding->format.layout != one.layout || binding->format.shape != one.shape ||
              binding->slices.size() != static_cast<std::size_t>(matrices) ||
              e.readable > INT64_MAX || e.readable == 0) {
            return Refused("heterogeneous split expert part is invalid or incomplete");
          }
          std::vector<std::uint64_t> slice_addresses;
          std::vector<std::uint8_t> slice_k2;
          slice_addresses.reserve(binding->slices.size());
          slice_k2.reserve(binding->slices.size());
          for (const auto& s : binding->slices) {
            if (s.address == 0) {
              return Refused("heterogeneous expert slice has a zero address");
            }
            const auto& sf = s.format;
            if (sf.encoding != one.encoding || sf.layout != one.layout || sf.shape != one.shape) {
              return Refused("heterogeneous expert slice shape, layout, or address mismatch");
            }
            if (is_exl3 && sf.params.codebook != one.params.codebook) {
              return Refused("heterogeneous EXL3 expert slices mix codebooks");
            }
            if (is_tfq6 && sf.params.tfq6_a8 != one.params.tfq6_a8) {
              return Refused("heterogeneous TFQ6 expert slices mix A8 eligibility");
            }
            const int k2 =
                is_tfq6 ? static_cast<int>(sf.params.tfq6_rate_x2)
                        : (2 * static_cast<int>(sf.params.k_bits)) + (sf.params.half_bit ? 1 : 0);
            slice_addresses.push_back(s.address);
            slice_k2.push_back(static_cast<std::uint8_t>(k2));
          }
          auto* t =
              ggml_new_tensor_2d(c_, GGML_TYPE_I8, static_cast<std::int64_t>(e.readable), matrices);
          if (!t) return Refused("empty heterogeneous split expert part");
          t->nb[1] = e.readable;
          t->nb[2] = t->nb[3] = static_cast<std::uint64_t>(matrices) * e.readable;
          heterogeneous_parts_[t] = {std::move(slice_addresses), std::move(slice_k2)};
          part(e.role, t);
          continue;
        }
        return Refused(
            "heterogeneous variable-stride expert arrays are not supported for this encoding");
      }
      std::uint64_t part_bytes = 0;
      if (!binding || binding->is_heterogeneous() ||
          binding->pitch == std::numeric_limits<std::uint64_t>::max() || binding->format != one ||
          binding->role != e.role || binding->pitch < e.readable || binding->pitch > INT64_MAX ||
          __builtin_mul_overflow(static_cast<std::uint64_t>(matrices - 1), binding->pitch,
                                 &part_bytes) ||
          __builtin_add_overflow(part_bytes, e.readable, &part_bytes) ||
          part_bytes != binding->bytes || part_bytes > INT64_MAX || e.readable > INT64_MAX)
        return Refused("split expert source format, pitch or complete extent differs");
      auto* t = part_bytes == 0
                    ? nullptr
                    : ggml_new_tensor_2d(c_, GGML_TYPE_I8, static_cast<std::int64_t>(e.readable),
                                         matrices);
      if (!t) return Refused("empty split expert part");
      t->nb[1] = binding->pitch;
      t->nb[2] = t->nb[3] = part_bytes;
      part(e.role, t);
    }
  } else if (options_.selected_source != nullptr && d.format.encoding == Encoding::kFitqTrellis &&
             ((d.format.layout == format::Layout::kFitqTiles && matrices >= 1) ||
              (d.format.layout == format::Layout::kSplit && matrices == 1)) &&
             !w.ref.expert_array && d.format.stacked == 1) {
    auto one = d.format;
    if (matrices > 1) {
      one.shape.rank = 2;
      one.shape.ne[2] = one.shape.ne[3] = 1;
    }
    const auto extents = format::PartsOf(one);
    if (!extents || extents->size() != w.parts.size())
      return Refused("invalid FITQ weight format or parts");
    for (const auto& extent : extents->parts()) {
      const auto count = std::ranges::count_if(
          w.parts, [&](const auto& entry) { return entry.second == extent.role; });
      if (count != 1 || extent.bytes == 0 || extent.bytes > static_cast<std::uint64_t>(INT64_MAX))
        return Refused("missing, duplicate or oversized FITQ weight part");
      if (d.format.layout == format::Layout::kSplit) {
        const auto rb = format::RowBytes(d.format, extent.role);
        if (!rb) return Refused("invalid FITQ packedrow row bytes");
        part(extent.role, bytes(static_cast<std::int64_t>(*rb), rows, 1));
      } else {
        part(extent.role, bytes(static_cast<std::int64_t>(extent.bytes), matrices, 1));
      }
    }
  } else if (options_.selected_source != nullptr &&
             (d.format.encoding == Encoding::kNvfp4 || d.format.encoding == Encoding::kAffine ||
              d.format.encoding == Encoding::kExl3Trellis ||
              (d.format.encoding == Encoding::kFp8Scaled &&
               (d.format.params.block_rows == 1 ||
                (d.format.params.block_rows == d.format.shape.ne[1] &&
                 d.format.params.block_cols >= d.format.shape.ne[0])))) &&
             (d.format.layout == format::Layout::kSplit ||
              (d.format.layout == format::Layout::kPermutedSplit &&
               d.format.encoding == Encoding::kAffine && slots == 0)) &&
             matrices == 1 && !w.ref.expert_array && d.format.stacked == 1) {
    const auto extents = format::PartsOf(d.format);
    if (!extents) return Refused("invalid split weight format");
    const bool fp8_scalar = d.format.encoding == Encoding::kFp8Scaled &&
                            d.format.params.block_rows == d.format.shape.ne[1] &&
                            d.format.params.block_cols >= d.format.shape.ne[0];
    for (const auto& extent : extents->parts()) {
      if (extent.role == format::PartRole::kTensorScale) {
        part(extent.role, ggml_new_tensor_1d(c_, GGML_TYPE_F32, 1));
      } else if (fp8_scalar && extent.role == format::PartRole::kBlockScales) {
        part(extent.role, bytes(4, 1, 1));
      } else if (extent.role == format::PartRole::kInputOrder ||
                 extent.role == format::PartRole::kInputSigns) {
        // The act-order input order (K U32, D-133) or EXL3 ring input signs
        // (K F16): one vector for the matrix.
        if (extent.bytes > static_cast<std::uint64_t>(INT64_MAX))
          return Refused("invalid input vector bytes");
        part(extent.role, bytes(static_cast<std::int64_t>(extent.bytes), 1, 1));
      } else {
        const auto rb = format::RowBytes(d.format, extent.role);
        if (!rb) return Refused("invalid split weight part row bytes");
        part(extent.role, bytes(static_cast<std::int64_t>(*rb), rows, 1));
      }
    }
  } else if (d.format.encoding == Encoding::kMxfp8 &&
             (d.format.layout == format::Layout::kSplit ||
              d.format.layout == format::Layout::kScaleAtoms) &&
             (d.format.layout == format::Layout::kSplit || slots == 0) && matrices == 1) {
    // E4M3 codes [k, n] and E8M0 scales [k / 32, n], each a byte.
    part(format::PartRole::kCodes, bytes(k, rows, 1));
    part(format::PartRole::kBlockScales,
         d.format.layout == format::Layout::kScaleAtoms
             ? bytes(static_cast<std::int64_t>(mxfp8::SwizzledScaleBytes(
                         static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(k))),
                     1, 1)
             : bytes(k / 32, rows, 1));
  } else if (d.format.encoding == Encoding::kNvfp4 &&
             d.format.layout == format::Layout::kRowInterleaved && matrices == 1) {
    // Keep the native gather's row-shaped data while deriving optional
    // tensor scales and their complete stacked extent from the format.
    const auto extents = format::PartsOf(d.format);
    if (!extents || extents->size() != w.parts.size())
      return Refused("incomplete row-interleaved decoder weight");
    for (const auto& e : extents->parts()) {
      if (std::ranges::count_if(w.parts,
                                [&](const auto& entry) { return entry.second == e.role; }) != 1)
        return Refused("row-interleaved decoder weight part coverage differs");
      if (e.role == format::PartRole::kData) {
        const auto row_bytes = format::RowBytes(d.format, e.role);
        if (!row_bytes || *row_bytes > INT64_MAX)
          return Refused("invalid row-interleaved decoder row bytes");
        part(e.role, bytes(static_cast<std::int64_t>(*row_bytes), rows, 1));
      } else if (e.role == format::PartRole::kTensorScale && e.bytes % sizeof(float) == 0 &&
                 e.bytes / sizeof(float) <= INT64_MAX) {
        part(e.role, ggml_new_tensor_1d(c_, GGML_TYPE_F32,
                                        static_cast<std::int64_t>(e.bytes / sizeof(float))));
      } else {
        return Refused("unsupported row-interleaved decoder part");
      }
    }
  } else if (d.format.encoding == Encoding::kNvfp4 && w.ref.expert_array &&
             (d.format.layout == format::Layout::kScaleAtoms ||
              (d.format.layout == format::Layout::kSplit &&
               std::ranges::any_of(p_.nodes(), [&](const ir::Node& n) {
                 return n.key == ir::Fused(FusedKind::kMoeExperts) &&
                        n.Params<ir::MoeExpertsParams>().ungated_relu2 &&
                        (n.src[0] == out || n.src[1] == out);
               })))) {
    const std::uint64_t stride = options_.expert_stride ? options_.expert_stride(w.ref) : 0;
    if (stride == 0) return Refused("a CUTLASS expert slab without its stride");
    if (stride == std::numeric_limits<std::uint64_t>::max())
      return Refused(
          "heterogeneous variable-stride expert arrays are not yet supported in "
          "uniform GGML lowering");
    const bool ungated_moe = std::ranges::any_of(p_.nodes(), [&](const ir::Node& n) {
      return n.key == ir::Fused(FusedKind::kMoeExperts) &&
             n.Params<ir::MoeExpertsParams>().ungated_relu2 && (n.src[0] == out || n.src[1] == out);
    });
    if (ungated_moe) {
      // Ungated NVFP4 experts: bind each weight's codes and scale parts
      // separately at the layer's expert stride (independent of slab order).
      const std::int64_t codes_bytes = rows * (k / 2);
      const std::int64_t scale_rows =
          d.format.layout == format::Layout::kSplit
              ? rows
              : static_cast<std::int64_t>((static_cast<std::uint64_t>(rows) + moe::kScaleRows - 1) /
                                          moe::kScaleRows * moe::kScaleRows);
      const std::int64_t scales_bytes = scale_rows * (k / 16);
      if (std::cmp_less(stride, codes_bytes) || std::cmp_less(stride, scales_bytes)) {
        return Refused("expert stride smaller than codes or scale atoms");
      }
      const auto make_strided = [&](format::PartRole role, std::int64_t per_expert_bytes) {
        ggml_tensor* t = bytes(per_expert_bytes, matrices, 1);
        t->nb[1] = stride;
        t->nb[2] = stride * static_cast<std::uint64_t>(matrices);
        t->nb[3] = t->nb[2];
        part(role, t);
      };
      make_strided(format::PartRole::kCodes, codes_bytes);
      make_strided(format::PartRole::kBlockScales, scales_bytes);
    } else {
      // The CUTLASS layout's slab (moe_layout.h): a layer's gate-and-up and
      // down arrays at their offsets in each expert's slot, one tensor
      // [stride, experts] at the gate-and-up codes.
      const auto key = std::pair{w.ref.stage, w.ref.layer};
      auto [at, fresh] = slabs_.try_emplace(key, nullptr);
      if (fresh) {
        at->second = bytes(static_cast<std::int64_t>(stride), matrices, 1);
        part_leaves_.emplace_back(at->second, &w, format::PartRole::kCodes);
        weight_tensors_.insert(at->second);
        out_.leaves.push_back({.tensor = at->second,
                               .primitive = primitive_.at(out.v),
                               .part = format::PartRole::kCodes});
      }
      parts[format::PartRole::kCodes] = at->second;
      first = at->second;
    }
  } else if (options_.selected_source != nullptr && slots == 0 && !w.ref.expert_array &&
             (d.format.encoding == Encoding::kNvfp4 || d.format.encoding == Encoding::kAffine ||
              d.format.encoding == Encoding::kMxfp4 || d.format.encoding == Encoding::kMxfp8 ||
              d.format.encoding == Encoding::kFp8Scaled || d.format.encoding == Encoding::kPq2_0)) {
    // Generic resident multipart weights, including stacked and batched
    // matrices. The format owns the byte geometry (atoms include padding).
    const auto extents = format::PartsOf(d.format);
    if (!extents || extents->size() != w.parts.size()) return Refused("incomplete decoder weight");
    for (const auto& e : extents->parts()) {
      if (e.readable > INT64_MAX || std::ranges::count_if(w.parts, [&](const auto& entry) {
                                      return entry.second == e.role;
                                    }) != 1)
        return Refused("decoder weight part coverage or extent differs");
      part(e.role, bytes(static_cast<std::int64_t>(e.readable), 1, 1));
    }
  } else {
    return Refused(std::format("a weight of {} in {} parts", format::Info(d.format.encoding).name,
                               w.parts.size()));
  }
  return first;
}

bool Lowering::IsCausalMask(const ir::Graph& graph, TensorId mask) const {
  if (!mask.valid()) return false;
  const NodeId prod = graph.producer(mask);
  if (!prod.valid()) return false;
  const ir::Node& m = graph.node(prod);
  if (m.key != ir::Primitive(Op::kMaskBuild) || m.source(2).valid()) return false;
  const auto mp = m.Params<ir::MaskParams>();
  if ((mp.kind != ir::MaskKind::kCausal && mp.kind != ir::MaskKind::kWindow) || mp.chunked) {
    return false;
  }
  const TensorId cells_tensor = &graph == &p_ ? primitive_.at(m.src[1].v) : m.src[1];
  const auto held = inputs_.find(cells_tensor.v);
  if (held == inputs_.end() || held->second->kind != co::InputKind::kCellPositions) {
    return false;
  }
  const co::StepInput& cells = *held->second;
  if (cells.cells.frozen || cells.cells.positions || cells.cells.block != 0 || cells.cells.fixed ||
      cells.cells.per_row || cells.first != 0) {
    return false;
  }
  if (cells.cells.ring) {
    if (!in_.token || cells.segment >= in_.token->shape.segments.size()) return false;
    const auto& seg = in_.token->shape.segments[cells.segment];
    const std::uint64_t end = cells.sub_rows != 0
                                  ? std::uint64_t{seg.past} + cells.sub_first + cells.sub_rows
                                  : std::uint64_t{seg.past} + seg.rows;
    if (end > cells.cells.capacity) return false;
  }
  return true;
}

std::expected<ggml_tensor*, KernelFailure> Lowering::Mask(const ir::Graph& graph, const ir::Node& n,
                                                          const Resolve& resolve) {
  const auto p = n.Params<ir::MaskParams>();
  if (p.kind != ir::MaskKind::kCausal && p.kind != ir::MaskKind::kWindow &&
      p.kind != ir::MaskKind::kAhead && p.kind != ir::MaskKind::kBidirectional &&
      p.kind != ir::MaskKind::kDecision)
    return Refused("a block mask");
  const ir::TensorDesc& out = graph.tensor(n.out[0]);
  const ir::TensorDesc& rows = graph.tensor(n.src[0]);
  if (out.format.encoding != Encoding::kF16 && out.format.encoding != Encoding::kF32)
    return Refused("a mask not in F16 or F32");
  const bool f32 = out.format.encoding == Encoding::kF32;
  const ggml_type mask_type = f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
  if (p.kind == ir::MaskKind::kDecision) {
    ggml_tensor* q_tags = resolve(n.src[0]);
    ggml_tensor* c_tags = resolve(n.src[1]);
    if (q_tags == nullptr || c_tags == nullptr) {
      return Refused("a decision mask's tag inputs were not made");
    }
    return DecisionMask(c_, q_tags, c_tags, static_cast<std::int64_t>(out.ne(1)),
                        static_cast<std::int64_t>(out.ne(0)), mask_type);
  }
  // A stateless bidirectional mask (e.g., an embedding encoder's self-attention)
  // reads the segment's own positions directly, with no KV cache cell input.
  if (p.kind == ir::MaskKind::kBidirectional) {
    if (out.segment == ir::kJoinedSegment) {
      return Refused("a bidirectional mask names no segment owner");
    }
    std::array<std::int64_t, 4> ne{static_cast<std::int64_t>(out.ne(0)),
                                   static_cast<std::int64_t>(out.ne(1)), 1, 1};
    ggml_tensor* t = ggml_new_tensor(c_, mask_type, 2, ne.data());
    const InputSlot slot{.tensor = &graph == &p_ ? primitive_.at(n.out[0].v) : n.out[0],
                         .segment = out.segment,
                         .kind = f32 ? InputKind::kMaskF32 : InputKind::kMask,
                         .read = out.ne(0),
                         .window = p.window,
                         .mask_rows = static_cast<std::uint32_t>(out.ne(1)),
                         .bidirectional = true};
    input_leaves_.emplace_back(t, slot);
    out_.leaves.push_back({.tensor = t, .primitive = slot.tensor});
    return t;
  }
  // The cells' positions input names the segment and its cells.
  const TensorId cells_tensor = &graph == &p_ ? primitive_.at(n.src[1].v) : n.src[1];
  const auto held = inputs_.find(cells_tensor.v);
  if (held == inputs_.end() || held->second->kind != co::InputKind::kCellPositions) {
    return Refused("a mask over no cells' positions input");
  }
  const co::StepInput& cells = *held->second;
  // A frozen read's cells hold the positions before the segment's (a
  // drafter over its target's borrowed state): the producer's frozen
  // policy, or the host mask's slot says so.
  const bool frozen = cells.cells.frozen;
  const bool ahead = p.kind == ir::MaskKind::kAhead;
  const std::uint32_t window = p.kind == ir::MaskKind::kWindow || ahead ? p.window : 0U;
  // A mask with its rows' last seen positions (an injected span's
  // bidirectional rows): a host mask the engine stages from the segment's
  // spans.
  const bool spans = n.source(2).valid();
  if (spans && (frozen || ahead || cells.cells.block != 0))
    return Refused("bidirectional spans in a frozen, ahead or block mask");
  // A window ring's sub-segment (RingW, sub_rows) takes the device producer
  // over its rows' view: a causal window mask reads only each row's own
  // position, and the ring holds every row's window beside the sub-segment's
  // later rows (model::RingSubRows) or has not wrapped (one part).
  if (!options_.device_masks || cells.cells.block != 0 || p.chunked || spans || cells.first != 0 ||
      (cells.sub_rows != 0 && (frozen || ahead))) {
    if (frozen && !options_.frozen_host_masks) {
      return Refused("a frozen read's host mask without a stager that builds it");
    }
    std::array<std::int64_t, 4> ne{static_cast<std::int64_t>(out.ne(0)),
                                   static_cast<std::int64_t>(out.ne(1)), 1, 1};
    ggml_tensor* t = ggml_new_tensor(c_, mask_type, 2, ne.data());
    const InputSlot slot{.tensor = &graph == &p_ ? primitive_.at(n.out[0].v) : n.out[0],
                         .segment = cells.segment,
                         .kind = f32 ? InputKind::kMaskF32 : InputKind::kMask,
                         .cells = {.capacity = cells.cells.capacity,
                                   .ring = cells.cells.ring,
                                   .frozen = frozen,
                                   .block = cells.cells.block,
                                   .positions = cells.cells.positions,
                                   .recent = cells.cells.recent,
                                   .chunk = cells.cells.chunk},
                         .read = out.ne(0),
                         .first = cells.first,
                         .sub_first = cells.sub_first,
                         .sub_rows = cells.sub_rows,
                         .window = window,
                         .mask_rows = static_cast<std::uint32_t>(out.ne(1)),
                         .ahead = ahead,
                         .chunked = p.chunked,
                         .spans = spans};
    input_leaves_.emplace_back(t, slot);
    out_.leaves.push_back({.tensor = t, .primitive = slot.tensor});
    return t;
  }
  // exact_rows constrains the IR request; when false, the request may still
  // have exactly the query rows. Preserve that declared shape rather than
  // introducing padding merely because the flag permits it.
  CausalMaskRows row_layout = CausalMaskRows::kExact;
  if (out.ne(1) != rows.ne(0)) {
    if (rows.ne(0) > INT32_MAX - 31 || out.ne(1) != Round(rows.ne(0), 32))
      return Refused("a device mask requires exact rows or its declared 32-row padding");
    row_layout = CausalMaskRows::kPad32;
  }
  // The producer reads the whole positions input from the segment's first
  // row (the IR's mask reads a view of it).
  if (!rows.is_view() || rows.ne(1) != 1 || rows.view_offset % sizeof(std::int32_t) != 0) {
    return Refused("a mask's rows are not a view of the positions");
  }
  const auto to_int = [](std::uint64_t v) { return static_cast<std::int32_t>(v); };
  if (p.exact_rows && &graph == &p_) {
    // The proved position root is either the original plain input or a
    // replicated input's equivalent first section. The cells' capacity
    // bounds this exact mask's context.
    const auto proved = exact_mask_positions_.find(n.out[0].v);
    if (proved == exact_mask_positions_.end()) return Refused("an unproved exact device mask");
    const TensorId source = proved->second;
    if (made_.at(source.v) == nullptr) {
      if (auto made = MakeNode(p_.producer(source)); !made) {
        return std::unexpected(made.error());
      }
    }
    ggml_tensor* positions = made_.at(source.v);
    return CausalRingMask(c_, positions, static_cast<std::int64_t>(out.ne(0)),
                          to_int(rows.view_offset / sizeof(std::int32_t)), to_int(rows.ne(0)),
                          to_int(cells.cells.capacity), to_int(window),
                          to_int(cells.cells.capacity), row_layout, mask_type,
                          frozen ? MaskPolicy::kFrozen : MaskPolicy::kCausal);
  }
  ggml_tensor* positions = resolve(rows.view_of);
  if (positions == nullptr) return Refused("a mask's positions were not made");
  if (!in_.token) return Refused("a ring mask requires token state");
  if (frozen || ahead) {
    if (frozen && ahead) return Refused("an ahead mask over frozen state");
    ggml_tensor* mask =
        CausalRingMask(c_, positions, static_cast<std::int64_t>(out.ne(0)),
                       to_int(rows.view_offset / sizeof(std::int32_t)), to_int(rows.ne(0)),
                       to_int(cells.cells.capacity), to_int(window), to_int(in_.token->context),
                       row_layout, mask_type, ahead ? MaskPolicy::kBlock : MaskPolicy::kFrozen);
    if (ahead && !CausalMaskFits(mask))
      return Refused("an ahead mask exceeds the device block mask's geometry");
    return mask;
  }
  // A ring's sub-segment of more rows than its window leaves room for is a
  // segment attended as one part because its reads do not wrap (attention
  // Emit): its positions are below the capacity, the producer's bound.
  const std::uint64_t limit =
      cells.sub_rows != 0 && std::uint64_t{window} + cells.sub_rows > cells.cells.capacity
          ? std::min<std::uint64_t>(cells.cells.capacity, in_.token->context)
          : in_.token->context;
  return CausalRingMask(c_, positions, static_cast<std::int64_t>(out.ne(0)),
                        to_int(rows.view_offset / sizeof(std::int32_t)), to_int(rows.ne(0)),
                        to_int(cells.cells.capacity), to_int(window), to_int(limit), row_layout,
                        mask_type);
}

std::expected<ggml_tensor*, KernelFailure> Lowering::Make(const ir::Graph& graph, const ir::Node& n,
                                                          const Resolve& resolve) {
  const ir::TensorDesc& out = graph.tensor(n.out[0]);
  std::array<ggml_tensor*, ir::kMaxSources> s{};
  for (std::size_t i = 0; i < n.nsrc; ++i) {
    if (!n.src.at(i).valid()) continue;
    if (n.key == ir::Primitive(Op::kMaskBuild)) break;  // its own sources (Mask)
    s.at(i) = resolve(n.src.at(i));
    if (s.at(i) == nullptr) {
      return Refused(std::format("{}'s source {} was not made", ir::OpKeyName(n.key), i));
    }
  }
  const auto ne = [&](std::size_t d) { return static_cast<std::int64_t>(out.ne(d)); };
  switch (n.key.op) {
    case Op::kBitCast: {
      auto* view = ggml_view_4d(c_, s[0], ne(0), ne(1), ne(2), ne(3), s[0]->nb[1], s[0]->nb[2],
                                s[0]->nb[3], 0);
      view->nb[0] = s[0]->nb[0];
      view->type = out.format.encoding == Encoding::kI32 ? GGML_TYPE_I32 : GGML_TYPE_F32;
      return view;
    }
    case Op::kView: {
      // The IR's offset is from the root; GGML's from the viewed tensor.
      const ir::TensorDesc& a = graph.tensor(n.src[0]);
      const std::uint64_t base = a.is_view() ? a.view_offset : 0;
      if (out.view_offset < base) return Refused("a view before its source's bytes");
      // A view of the F16 queries the IR records as F32 (Matches): its
      // strides and offset in F16 elements.
      const bool f16_q = f16_queries_.contains(s[0]) && s[0]->type == GGML_TYPE_F16 &&
                         out.format.encoding == Encoding::kF32;
      const std::uint64_t scale = f16_q ? 2 : 1;
      const auto strides = NativeViewStrides(out, scale);
      if (f16_q && ((out.view_offset - base) % scale != 0 || strides.at(1) % scale != 0 ||
                    strides.at(2) % scale != 0 || strides.at(3) % scale != 0))
        return Refused("a view of F16 queries off their elements");
      ggml_tensor* view = ggml_view_4d(c_, s[0], ne(0), ne(1), ne(2), ne(3), strides.at(1) / scale,
                                       strides.at(2) / scale, strides.at(3) / scale,
                                       (out.view_offset - base) / scale);
      if (f16_q) f16_queries_.insert(view);
      return view;
    }
    case Op::kReshape: {
      const std::int64_t r0 = out.format.encoding == Encoding::kQ16_0
                                  ? (ne(0) / kQ16_0BlockElements) * kQ16_0BlockI16
                                  : ne(0);
      ggml_tensor* reshaped = ggml_reshape_4d(c_, s[0], r0, ne(1), ne(2), ne(3));
      if (f16_queries_.contains(s[0])) f16_queries_.insert(reshaped);
      return reshaped;
    }
    case Op::kPermute: {
      const auto p = n.Params<ir::PermuteParams>();
      ggml_tensor* permuted = ggml_permute(c_, s[0], p.axes[0], p.axes[1], p.axes[2], p.axes[3]);
      const bool f16_q = f16_queries_.contains(s[0]);
      const auto strides = NativeViewStrides(out, f16_q ? 2 : 1);
      for (std::size_t axis = 0; axis < strides.size(); ++axis)
        if (!ObservableStride(out, axis)) permuted->nb[axis] = strides[axis] / (f16_q ? 2 : 1);
      if (f16_q) f16_queries_.insert(permuted);
      return permuted;
    }
    case Op::kCont: {
      ggml_tensor* copied = ggml_cont_4d(c_, s[0], ne(0), ne(1), ne(2), ne(3));
      if (f16_queries_.contains(s[0])) f16_queries_.insert(copied);
      return copied;
    }
    case Op::kConcat:
      return ggml_concat(c_, s[0], s[1], n.Params<ir::ConcatParams>().dim);
    case Op::kHcPost:
      if (n.nsrc != 4 || s[3] == nullptr || n.Params<ir::HcParams>().streams == 0)
        return Refused("native HC post requires positive streams and a combination matrix");
      return ggml_dsv4_hc_post(c_, s[0], s[1], s[2], s[3]);
    case Op::kSsmConv:
      return ggml_ssm_conv(c_, s[0], s[1]);
    case Op::kRepeat:
      return ggml_repeat_4d(c_, s[0], ne(0), ne(1), ne(2), ne(3));
    case Op::kGetRows:
      return ggml_get_rows(c_, s[0], s[1]);
    case Op::kMatMul: {
      const auto p = n.Params<ir::ProductParams>();
      const ir::TensorDesc& x = graph.tensor(n.src[1]);
      if (x.format.encoding == Encoding::kQ8_1) {
        // A prepared input (planner prepared_inputs): the prepared product
        // reads both forms (shared_q8.h). It sums in F32, so an F32
        // accumulation (router_f32) is its own; a hint is not.
        const ir::Node& prep = graph.node(graph.producer(graph.root(n.src[1])));
        if (prep.key != ir::Primitive(Op::kPrepare) || p.hint != ir::ProductHint::kNone) {
          return Refused("a Q8_1 product input that is no preparation");
        }
        ggml_tensor* raw = resolve(prep.src[0]);
        if (raw == nullptr) return Refused("a prepared input's source was not made");
        return MmvqPrepared(c_, s[0], s[1], raw);
      }
      ggml_tensor* t = ggml_mul_mat(c_, s[0], s[1]);
      if (out.format.encoding == Encoding::kF16) {
        t->type = GGML_TYPE_F16;
        t->nb[0] = sizeof(ggml_fp16_t);
        t->nb[1] = t->nb[0] * static_cast<std::size_t>(t->ne[0]);
        t->nb[2] = t->nb[1] * static_cast<std::size_t>(t->ne[1]);
        t->nb[3] = t->nb[2] * static_cast<std::size_t>(t->ne[2]);
      }
      if (p.accumulate == ir::Accumulate::kF32) ggml_prec_set_acc(t, GGML_PREC_F32);
      // G5: TF32 multiplicands in the F32 compute type, which F16/BF16
      // weights reach only under F32 accumulation (mul_mat_cublas.cu).
      if (p.arithmetic == ir::ProductArithmetic::kTf32F32) {
        if (p.hint != ir::ProductHint::kNone) return Refused("a TF32 product with a hint");
        ggml_prec_set_acc(t, GGML_PREC_F32);
        t->op_params[kTf32OpParam] = 1;
      }
      if (p.hint == ir::ProductHint::kHadamard)
        ggml_mul_mat_set_hint(t, GGML_HINT_SRC0_IS_HADAMARD);
      RequestFp4Activations(t);
      return t;
    }
    case Op::kMatMulId: {
      const auto p = n.Params<ir::ProductParams>();
      if (p.accumulate != ir::Accumulate::kDefault || p.hint != ir::ProductHint::kNone) {
        return Refused("an expert product with an accumulation or hint");
      }
      ggml_tensor* t = ggml_mul_mat_id(c_, s[0], s[1], s[2]);
      if (out.format.encoding == Encoding::kBF16) {
        t->type = GGML_TYPE_BF16;
        t->nb[0] = sizeof(ggml_bf16_t);
        t->nb[1] = t->nb[0] * static_cast<std::size_t>(t->ne[0]);
        t->nb[2] = t->nb[1] * static_cast<std::size_t>(t->ne[1]);
        t->nb[3] = t->nb[2] * static_cast<std::size_t>(t->ne[2]);
      }
      RequestFp4Activations(t);
      return t;
    }
    case Op::kPrepare:
      if (out.format.encoding != Encoding::kQ8_1) return Refused("a preparation not into Q8_1");
      return QuantizeQ8(c_, s[0]);
    case Op::kPad: {
      const auto p = n.Params<ir::PadParams>();
      if (s[0] == nullptr || s[0]->type != GGML_TYPE_F32 ||
          std::ranges::any_of(p.lo, [](auto v) { return v > INT32_MAX; }) ||
          std::ranges::any_of(p.hi, [](auto v) { return v > INT32_MAX; }))
        return Refused("padding needs an F32 source and int sides");
      const auto side = [](std::uint32_t v) { return static_cast<int>(v); };
      if (p.mode == ir::PadMode::kReflect) {
        // ggml_pad_reflect_1d asserts a contiguous source and reflects
        // axis 0 only.
        if (!ggml_is_contiguous(s[0]) || p.lo[1] != 0 || p.hi[1] != 0 || p.lo[2] != 0 ||
            p.hi[2] != 0 || p.lo[3] != 0 || p.hi[3] != 0 ||
            std::cmp_greater_equal(p.lo[0], s[0]->ne[0]) ||
            std::cmp_greater_equal(p.hi[0], s[0]->ne[0]))
          return Refused("a reflection needs a contiguous source and axis 0 only");
        return ggml_pad_reflect_1d(c_, s[0], side(p.lo[0]), side(p.hi[0]));
      }
      if (std::bit_cast<std::uint32_t>(p.value) != 0)
        return Refused("GGML's padding writes +0 only");
      return ggml_pad_ext(c_, s[0], side(p.lo[0]), side(p.hi[0]), side(p.lo[1]), side(p.hi[1]),
                          side(p.lo[2]), side(p.hi[2]), side(p.lo[3]), side(p.hi[3]));
    }
    case Op::kUpsample:
      if (n.Params<ir::UpsampleParams>().factor != 2 || s[0] == nullptr ||
          s[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(s[0]))
        return Refused("spatial upsampling needs contiguous F32 nearest2 input");
      return ggml_upscale(c_, s[0], 2, GGML_SCALE_MODE_NEAREST);
    case Op::kLayerNorm:
      return ggml_norm(c_, s[0], n.Params<ir::NormParams>().eps);
    case Op::kL2Norm:
      return ggml_l2_norm(c_, s[0], n.Params<ir::NormParams>().eps);
    case Op::kHcMix: {
      const auto p = n.Params<ir::HcParams>();
      if (p.mix != ir::HcMixKind::kSinkhorn || p.streams != 4 || p.iterations < 1 ||
          p.iterations > INT32_MAX || (p.mix_offset != 0 && p.mix_offset != 8) ||
          (p.scale_index != 0 && p.scale_index != 2))
        return Refused("native HC combination requires four-stream Sinkhorn");
      return ggml_dsv4_hc_comb(c_, s[0], s[1], s[2], p.eps,
                               static_cast<std::int32_t>(p.iterations));
    }
    case Op::kHcPre: {
      const auto p = n.Params<ir::HcParams>();
      if (p.fold != ir::HcFold::kWeights || p.streams == 0 || p.scale != 1.0F)
        return Refused("native HC pre requires positive weighted streams");
      return ggml_dsv4_hc_pre(c_, s[0], s[1]);
    }
    case Op::kRmsNorm:
      return ggml_rms_norm(c_, s[0], n.Params<ir::NormParams>().eps);
    case Op::kAdd:
      return ggml_add(c_, s[0], s[1]);
    case Op::kSub:
      return ggml_sub(c_, s[0], s[1]);
    case Op::kMul:
      return ggml_mul(c_, s[0], s[1]);
    case Op::kSelect:
      return Select(c_, s[0], s[1], s[2]);
    case Op::kDiv:
      return ggml_div(c_, s[0], s[1]);
    case Op::kScale: {
      const auto p = n.Params<ir::ScaleParams>();
      return p.bias == 0.0F ? ggml_scale(c_, s[0], p.scale)
                            : ggml_scale_bias(c_, s[0], p.scale, p.bias);
    }
    case Op::kClamp: {
      const auto p = n.Params<ir::ClampParams>();
      return ggml_clamp(c_, s[0], p.min, p.max);
    }
    case Op::kUnary:
      switch (n.Params<ir::UnaryParams>().fn) {
        case ir::UnaryFn::kSilu:
          return ggml_silu(c_, s[0]);
        case ir::UnaryFn::kGeluErf:
          return ggml_gelu_erf(c_, s[0]);
        case ir::UnaryFn::kGeluTanh:
          return ggml_gelu(c_, s[0]);
        case ir::UnaryFn::kSigmoid:
          return ggml_sigmoid(c_, s[0]);
        case ir::UnaryFn::kTanh:
          return ggml_tanh(c_, s[0]);
        case ir::UnaryFn::kRelu:
          return ggml_relu(c_, s[0]);
        case ir::UnaryFn::kExp:
          return ggml_exp(c_, s[0]);
        case ir::UnaryFn::kSoftplus:
          return ggml_softplus(c_, s[0]);
        case ir::UnaryFn::kSqrt:
          return ggml_sqrt(c_, s[0]);
        case ir::UnaryFn::kSqr:
          return ggml_sqr(c_, s[0]);
        case ir::UnaryFn::kNeg:
          return ggml_neg(c_, s[0]);
        case ir::UnaryFn::kAbs:
          return ggml_abs(c_, s[0]);
        case ir::UnaryFn::kSgn:
          return ggml_sgn(c_, s[0]);
        case ir::UnaryFn::kSin:
          return ggml_sin(c_, s[0]);
        case ir::UnaryFn::kCos:
          return ggml_cos(c_, s[0]);
        case ir::UnaryFn::kLog:
          return ggml_log(c_, s[0]);
      }
      return Refused("an unknown unary function");
    case Op::kFill: {
      std::array<std::int64_t, 4> dims{ne(0), ne(1), ne(2), ne(3)};
      const auto type = TypeOf(out.format.encoding);
      if (!type) return Refused("a fill of no GGML type");
      // A fill reads no source. Construct its sole output directly rather
      // than retaining ggml_fill's unused shape-template descriptor.
      ggml_tensor* t = ggml_new_tensor(c_, *type, 4, dims.data());
      t->op = GGML_OP_FILL;
      const float value = n.Params<ir::FillParams>().value;
      std::memcpy(t->op_params, &value, sizeof(value));
      return t;
    }
    case Op::kGlu: {
      const auto p = n.Params<ir::GluParams>();
      if (s[1] == nullptr || p.swapped) return Refused("a GLU of one source");
      // Recorded in BF16: the plan's selected llmp.image.swiglu_bf16 or
      // llmp.geglu_bf16 (D-053).
      if (out.format.encoding == Encoding::kBF16) {
        const auto selected =
            &graph == &p_ ? Selected(NodeId{static_cast<std::uint32_t>(&n - p_.nodes().data())})
                          : std::string_view{};
        if (p.kind == ir::GluKind::kSwiGlu) {
          if (selected != kSwiGluBf16Name)
            return Refused("a BF16 SwiGLU needs its selected llmp.image.swiglu_bf16");
          return SwiGluBf16(c_, s[0], s[1]);
        }
        if (p.kind == ir::GluKind::kGeGluTanh) {
          if (selected != kGeGluBf16Name)
            return Refused("a BF16 GeGLU needs its selected llmp.geglu_bf16");
          return GeGluBf16(c_, s[0], s[1]);
        }
        return Refused("a BF16 GLU other than SwiGLU or GeGLU-tanh");
      }
      // Recorded in F16: the plan's selected llmp.swiglu_f16 or llmp.geglu_f16 (D-053).
      if (out.format.encoding == Encoding::kF16) {
        const auto selected =
            &graph == &p_ ? Selected(NodeId{static_cast<std::uint32_t>(&n - p_.nodes().data())})
                          : std::string_view{};
        if (p.kind == ir::GluKind::kSwiGlu) {
          if (selected != kSwiGluF16Name)
            return Refused("an F16 SwiGLU needs its selected llmp.swiglu_f16");
          return SwiGluF16(c_, s[0], s[1]);
        }
        if (p.kind == ir::GluKind::kGeGluTanh) {
          if (selected != kGeGluF16Name)
            return Refused("an F16 GeGLU needs its selected llmp.geglu_f16");
          return GeGluF16(c_, s[0], s[1]);
        }
        return Refused("an F16 GLU other than SwiGLU or GeGLU-tanh");
      }
      switch (p.kind) {
        case ir::GluKind::kGeGluTanh:
          return ggml_geglu_split(c_, s[0], s[1]);
        case ir::GluKind::kSwiGlu:
          return ggml_swiglu_split(c_, s[0], s[1]);
        case ir::GluKind::kSwiGluClamp:
          return ggml_swiglu_clamp(c_, s[0], s[1], p.limit);
        case ir::GluKind::kSwiGluOai:
          return ggml_swiglu_oai(c_, s[0], s[1], ir::kSwiGluOaiAlpha, p.limit);
        case ir::GluKind::kSwiGluSoftcap:
          return SwiGluSoftcap(c_, s[0], s[1], p.limit, p.up_limit);
        case ir::GluKind::kGeGluErf:
          return ggml_glu_split(c_, s[0], s[1], GGML_GLU_OP_GEGLU_ERF);
        case ir::GluKind::kSigmoidMul:
          return Refused("sigmoid_mul is only valid on fused glu_mul_mat");
        case ir::GluKind::kRelu2:
          return Relu2(c_, s[1]);
      }
      return Refused("an unknown GLU");
    }
    case Op::kRope: {
      const auto p = n.Params<ir::RopeParams>();
      if (!p.table && p.mode == ir::RopeMode::kVideoMulti) {
        if (p.inverse || p.rotated_dims != UINT32_MAX || p.offset != 0 || s[2] != nullptr)
          return Refused("video_rope requires forward complete rotation without offset or freqs");
        return VideoRope(c_, s[0], s[1], static_cast<std::int64_t>(p.dims),
                         static_cast<std::int64_t>(p.sections[0]),
                         static_cast<std::int64_t>(p.sections[1]),
                         static_cast<std::int64_t>(p.sections[2]), p.base, p.scale);
      }
      if (!p.table && (p.mode == ir::RopeMode::kInterleavedMulti ||
                       p.mode == ir::RopeMode::kMulti || p.mode == ir::RopeMode::kVision)) {
        if (p.inverse || p.rotated_dims != UINT32_MAX)
          return Refused("multi-section RoPE requires its forward complete rotation");
        std::array<int, GGML_MROPE_SECTIONS> sections{};
        for (std::size_t i = 0; i < sections.size(); ++i) {
          if (p.sections[i] > INT32_MAX) return Refused("rotation section exceeds native indexing");
          sections[i] = static_cast<int>(p.sections[i]);
        }
        const bool vision = p.mode == ir::RopeMode::kVision;
        const int mode =
            p.mode == ir::RopeMode::kMulti ? GGML_ROPE_TYPE_MROPE : GGML_ROPE_TYPE_IMROPE;
        ggml_tensor* multi = ggml_rope_multi(
            c_, s[0], s[1], s[2], static_cast<int>(p.dims), sections.data(),
            vision ? GGML_ROPE_TYPE_VISION : mode, static_cast<int>(p.original_context), p.base,
            p.scale, p.llama3 ? -1.0F : p.ext_factor, p.attn_factor, p.beta_fast, p.beta_slow);
        // The vision rotation has no offset (the IR refuses one; GGML's
        // ggml_rope_set_offset asserts against the mode).
        if (vision) {
          if (p.offset != 0) return Refused("a vision rotation with an offset");
          return multi;
        }
        return ggml_rope_set_offset(multi, static_cast<int>(p.offset));
      }
      if (p.table || (p.mode != ir::RopeMode::kNeox && p.mode != ir::RopeMode::kNormal)) {
        return Refused("a rotation other than NORMAL or NEOX over positions");
      }
      const auto rope = p.inverse ? ggml_rope_ext_back : ggml_rope_ext;
      auto* result = ggml_rope_set_offset(
          rope(c_, s[0], s[1], s[2], static_cast<int>(p.dims),
               p.mode == ir::RopeMode::kNeox ? GGML_ROPE_TYPE_NEOX : 0,
               static_cast<int>(p.original_context), p.base, p.scale,
               p.llama3 ? -1.0F : p.ext_factor, p.attn_factor, p.beta_fast, p.beta_slow),
          static_cast<int>(p.offset));
      // Words 11..14 are sections only for multi-axis modes. In the owned
      // one-dimensional launcher, word 11 holds active dimensions + 1;
      // zero keeps upstream's full rotation and one represents identity.
      if (p.rotated_dims != UINT32_MAX)
        result->op_params[11] = static_cast<int>(p.rotated_dims) + 1;
      // Word 12, likewise unused by the one-dimensional modes: 1 when
      // YaRN's correction range is unrounded (the owned launcher's,
      // rope_scaled.cuh; upstream's rounds it).
      if (p.yarn_unrounded) result->op_params[12] = 1;
      // Words 13 and 14, likewise unused by the one-dimensional modes:
      // Llama4 / Ministral3 query scaling (beta as float bits, orig_ctx as int32).
      if (p.llama4_scaling_beta > 0.0F && p.llama4_scaling_orig_ctx > 0U) {
        std::memcpy(&result->op_params[13], &p.llama4_scaling_beta, sizeof(float));
        result->op_params[14] = static_cast<int>(p.llama4_scaling_orig_ctx);
      }
      return result;
    }
    case Op::kCacheStore:
      if (graph.tensor(n.src[0]).format.encoding == Encoding::kQ16_0) {
        return Q16_0Store(c_, s[0], s[1], s[2]);
      }
      // GGML lists the rows, the indices, then the cache.
      return ggml_set_rows(c_, s[0], s[1], s[2]);
    case Op::kAttention: {
      const auto p = n.Params<ir::AttnParams>();
      if (p.n_kv_max > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
        return Refused("an attention sparse bound beyond int32");
      // The owned F32 implementation retains the original mask descriptor and
      // privately converts it. GGML's public builder accepts only F16 masks.
      const bool packed_f32 = s[3] != nullptr && s[3]->type == GGML_TYPE_F32;
      ggml_tensor* t = ggml_flash_attn_ext(c_, s[0], s[1], s[2], packed_f32 ? nullptr : s[3],
                                           p.scale, p.max_bias, p.softcap);
      if (out.format.encoding == Encoding::kF16) {
        t->type = GGML_TYPE_F16;
        t->nb[0] = sizeof(ggml_fp16_t);
        t->nb[1] = t->nb[0] * static_cast<std::size_t>(t->ne[0]);
        t->nb[2] = t->nb[1] * static_cast<std::size_t>(t->ne[1]);
        t->nb[3] = t->nb[2] * static_cast<std::size_t>(t->ne[2]);
      }
      if (packed_f32) t->src[3] = s[3];
      if (p.accumulate == ir::Accumulate::kF32) ggml_prec_set_acc(t, GGML_PREC_F32);
      if (s[4] != nullptr) ggml_flash_attn_ext_set_sinks(t, s[4]);
      if (p.n_kv_max != 0)
        ggml_flash_attn_ext_set_n_kv_max(t, static_cast<std::int32_t>(p.n_kv_max));
      if (p.sparse_any) SetFlashAttnSparseAny(t);
      if (!packed_f32 && n.source(3).valid() && IsCausalMask(graph, n.source(3))) {
        SetFlashAttnCausalMask(t);
      }
      if (graph.tensor(n.src[1]).format.params.mla_fp8_split &&
          graph.tensor(n.src[2]).format.params.mla_fp8_split) {
        SetMlaFp8Split(t);
      }
      return t;
    }
    case Op::kMaskBuild:
      return Mask(graph, n, resolve);
    case Op::kSoftMax: {
      const auto p = n.Params<ir::SoftMaxParams>();
      ggml_tensor* t = ggml_soft_max_ext(c_, s[0], s[1], p.scale, p.max_bias);
      if (s[2] != nullptr) ggml_soft_max_add_sinks(t, s[2]);
      return t;
    }
    case Op::kSumRows:
      return ggml_sum_rows(c_, s[0]);
    case Op::kArgmax: {
      const bool prob = (&graph == &p_) && IsDraftGreedyProb(n.out[0]);
      return Argmax(c_, s[0], prob,
                    n.Params<ir::ArgmaxParams>().nan == ir::ArgmaxNan::kFirstColumn
                        ? ArgmaxFlavor::kHostGreedy
                        : ArgmaxFlavor::kNative);
    }
    case Op::kArgsort:
      return ggml_argsort(
          c_, s[0],
          n.Params<ir::ArgsortParams>().descending ? GGML_SORT_ORDER_DESC : GGML_SORT_ORDER_ASC);
    case Op::kIndexScore:
      if (n.Params<ir::RoundedIndexScoreParams>().query == ir::QueryRounding::kFp4)
        return Fp4IndexScore(c_, s[0], s[1], s[2], s[3]);
      return ggml_lightning_indexer(c_, s[0], s[1], s[2], s[3]);
    case Op::kVisibleTopK:
      return VisibleTopK(c_, s[0], s[1], n.Params<ir::TopKParams>().k);
    case Op::kRoundedIndexScore:
      if (n.Params<ir::RoundedIndexScoreParams>().query == ir::QueryRounding::kFp4)
        return Fp4IndexScore(c_, s[0], s[1], s[2], s[3]);
      return RoundedIndexScore(c_, s[0], s[1], s[2], s[3]);
    case Op::kPrefixOverwrite:
      return PrefixOverwrite(c_, s[0], s[1], n.Params<ir::PrefixOverwriteParams>().fill_bits);
    case Op::kRelativeBias:
      return RelativeBias(c_, s[0], s[1], s[2]);
    case Op::kFwht: {
      const auto p = n.Params<ir::FwhtParams>();
      return Fwht(c_, s[0], n.nsrc > 1 ? s[1] : nullptr, p.block_size, p.signs_after);
    }
    case Op::kSelectedMask: {
      const auto p = n.Params<ir::SelectedMaskParams>();
      return SelectedMask(c_, s[0], s[1], p.raw_cells, p.cells);
    }
    case Op::kTopK:
      return ggml_top_k(c_, s[0], static_cast<int>(n.Params<ir::TopKParams>().k));
    case Op::kSample:
      // Only the rows kind runs on the device (llmp.sample); the others are
      // the reference executor's.
      if (n.Params<ir::SampleParams>().kind == ir::SampleKind::kRows) {
        return SampleRows(c_, s[0], s[1]);
      }
      break;
    case Op::kFused:
      if (n.key.fused == FusedKind::kBiasedAttention) {
        const auto p = n.Params<ir::BiasedAttnParams>();
        auto opt = [&](std::size_t i) -> ggml_tensor* {
          return i < n.nsrc && n.src[i].valid() ? s[i] : nullptr;
        };
        return BiasedAttn(c_, s[0], s[1], s[2], s[3], opt(4), opt(5), opt(6), opt(7), p.scale,
                          opt(8));
      }
      break;
    default:
      break;
  }
  return Refused(std::format("no GGML lowering of {}", ir::OpKeyName(n.key)));
}

ggml_tensor* Lowering::ResolveReplaced(TensorId t) const {
  if (const auto it = replaced_out_.find(t.v); it != replaced_out_.end()) return it->second;
  const TensorId planned = t.v < plan_.tensors.size() ? plan_.tensors[t.v] : TensorId{};
  return planned.valid() ? made_.at(planned.v) : nullptr;
}

std::expected<void, KernelFailure> Lowering::MakeReplaced(std::size_t entry) {
  Replaced& e = replaced_.at(entry);
  const ir::Node& prim = g_.node(e.primitive);
  if (prim.nout != 1) return Refused("a replaced node of several outputs");
  auto t = Make(g_, prim, [&](TensorId s) { return ResolveReplaced(s); });
  if (!t) return std::unexpected(t.error());
  if (*t == nullptr) return Refused("a replaced node made nothing");
  if (auto m = Matches(g_.tensor(prim.out[0]), *t, ir::OpKeyName(prim.key)); !m) {
    return std::unexpected(m.error());
  }
  replaced_out_[prim.out[0].v] = *t;
  fused_made_[e.fused.v].emplace_back(*t, prim.out[0]);
  Node(*t, e.fused);
  e.made = true;
  return {};
}

std::expected<void, KernelFailure> Lowering::Flush(NodeId limit) {
  while (cursor_ < replaced_.size() && replaced_[cursor_].primitive < limit) {
    if (!replaced_[cursor_].made) {
      const ir::Node& prim = g_.node(replaced_[cursor_].primitive);
      const ir::Node& fused = p_.node(replaced_[cursor_].fused);
      // A primitive's input can be ready before another input of its
      // selected fusion (for example a converted norm scale). Expanding it
      // then would put the norm before that conversion, splitting the
      // selected norm/mul sequence and changing the plan's operation order.
      const bool ready =
          std::ranges::all_of(fused.sources(),
                              [&](TensorId s) { return !s.valid() || made_.at(s.v) != nullptr; }) &&
          std::ranges::all_of(prim.sources(), [&](TensorId s) {
            return !s.valid() || ResolveReplaced(s) != nullptr;
          });
      // Its fused node makes it, at its place, once its sources are made.
      if (!ready) return {};
      if (auto made = MakeReplaced(cursor_); !made) return made;
    }
    ++cursor_;
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::MakeFused(NodeId id, const ir::Node& n) {
  if (n.key.fused == FusedKind::kOwnerAttention) return MakeOwners(id, n);
  // The primitive nodes it replaced not made yet (Flush), in their order:
  // the GGML nodes its implementation runs over.
  for (std::size_t e = 0; e < replaced_.size(); ++e) {
    if (replaced_[e].fused == id && !replaced_[e].made) {
      if (auto made = MakeReplaced(e); !made) return made;
    }
  }
  const auto& made = fused_made_[id.v];
  if (made.empty()) return Refused(std::format("{} replaced nothing", ir::OpKeyName(n.key)));
  // Its results are the replaced nodes' that the plan keeps; the others are
  // intermediates it never writes, at its first result's place.
  // A replaced node's output the planned graph keeps must be one of the
  // fused node's: anything else would be an intermediate another node
  // reads, which the fused implementation never writes.
  ggml_tensor* result = nullptr;
  for (const auto& [t, prim] : made) {
    const TensorId planned = plan_.tensors.at(prim.v);
    if (planned.valid()) {
      if (!std::ranges::contains(n.outputs(), planned)) {
        return Refused(
            std::format("{} keeps an intermediate it never writes", ir::OpKeyName(n.key)));
      }
      made_.at(planned.v) = t;
      if (result == nullptr) result = t;
    }
  }
  for (std::size_t k = 0; k < n.nout; ++k) {
    if (made_.at(n.out.at(k).v) == nullptr) return Refused("a fused node's result was not made");
  }
  if (result == nullptr) return Refused("a fused node with no result");
  if (n.key.fused == FusedKind::kRopeStore) {
    // The IR matcher permits reshape/view chains. The existing launcher names
    // exactly ROPE, VIEW, SET_ROWS; collapse only this closed, unwritten chain.
    auto* view = result->src[0];
    if (result->op != GGML_OP_SET_ROWS || view == nullptr || view->view_src == nullptr ||
        view->view_src->op != GGML_OP_ROPE || view->view_offs != 0 || !ggml_is_contiguous(view))
      return Refused("a fused rope-store lacks its whole flattened rotation view");
    auto* rotation = view->view_src;
    for (const auto& [tensor, prim] : made) {
      if (tensor == result || tensor == rotation || tensor == view) continue;
      if (plan_.tensors.at(prim.v).valid() || tensor->view_src != rotation ||
          tensor->view_offs != 0 || (tensor->op != GGML_OP_RESHAPE && tensor->op != GGML_OP_VIEW))
        return Refused("a fused rope-store has a retained or non-view intermediate");
    }
    view->op = GGML_OP_VIEW;
    view->src[0] = rotation;
    std::erase_if(out_.nodes, [&](const ggml_tensor* tensor) {
      return tensor != result && tensor != rotation && tensor != view &&
             std::ranges::any_of(made, [&](const auto& entry) { return entry.first == tensor; });
    });
  }
  for (const auto& [t, prim] : made) {
    if (!plan_.tensors.at(prim.v).valid() && t->view_src == nullptr) {
      if (n.key.fused == FusedKind::kRopeStore) {
        if (t->op != GGML_OP_ROPE || t->src[0] != made_.at(n.src[0].v))
          return Refused("a fused rope-store has an unexpected unwritten intermediate");
        // Both rope-store launchers read src[0] and write the cache directly.
        // The eliminated F32 output has no activation placement, and must not
        // masquerade as an F32 allocation over the retained F16/quantized cache.
        elided_.emplace_back(t, t->src[0], true);
      } else {
        elided_.emplace_back(t, result);
      }
    }
  }
  return {};
}

// fused.owner_attention as GGML's owner-root node (fattn_owner.h): its
// queries, mask and each owner's K and V views as the node's sources, the
// cohort's partition (an offset for a partial cohort's groups only, as
// the builders give it), the original F32 softcap,
// bounded roots where a cache is narrower than the mask, and the layer's
// sinks where the attention has them (its last source; F4a).
std::expected<void, KernelFailure> Lowering::MakeOwners(NodeId id, const ir::Node& n) {
  const auto p = n.Params<ir::OwnerAttnParams>();
  const std::uint32_t owners = p.owners;
  const std::uint32_t cohort = p.cohort == 0 ? owners : p.cohort;
  const std::uint32_t sinks = p.attn.sinks ? 1 : 0;
  if (owners < 1 || owners > 4 || n.nsrc != 2 + (2 * owners) + sinks || n.nout != 1) {
    return Refused("an owner attention of other than one to four owners");
  }
  if (sinks != 0 && Selected(id) != kFlashAttnOwnersCommonName) {
    return Refused("owner attention sinks need the common owner recipe");
  }
  if (p.attn.max_bias != 0.0F || p.attn.sparse_any || p.attn.n_kv_max != 0 ||
      !std::isfinite(p.attn.softcap) || p.attn.softcap < 0.0F) {
    return Refused("an owner attention the owner-root kernel does not take");
  }
  // A score scale other than 1 (the dense layers' scale_scores): the common
  // and MLA owner recipes only, without a softcap (CheckOwnerCommonShape).
  if (p.attn.scale != 1.0F &&
      ((Selected(id) != kFlashAttnOwnersCommonName && Selected(id) != kFlashAttnOwnersMlaName) ||
       !std::isfinite(p.attn.scale) || p.attn.scale <= 0.0F || p.attn.softcap != 0.0F)) {
    return Refused("an owner attention scale the selected owner recipe does not take");
  }
  const auto source = [&](std::size_t i) { return made_.at(n.src.at(i).v); };
  ggml_tensor* q = source(0);
  ggml_tensor* mask = source(1);
  std::array<ggml_tensor*, 4> k{};
  std::array<ggml_tensor*, 4> v{};
  bool bounded = false;
  for (std::uint32_t o = 0; o < owners; ++o) {
    k.at(o) = source(2 + o);
    v.at(o) = source(2 + owners + o);
    if (k.at(o) == nullptr || v.at(o) == nullptr) return Refused("an owner's cache was not made");
  }
  if (q == nullptr || mask == nullptr) return Refused("an owner attention's sources were not made");
  ggml_tensor* sink = sinks != 0 ? source(2 + (2 * owners)) : nullptr;
  if (sinks != 0 && sink == nullptr) return Refused("an owner attention's sinks were not made");
  for (std::uint32_t o = 0; o < owners; ++o) bounded = bounded || k.at(o)->ne[1] != mask->ne[0];
  const std::uint32_t node_offset =
      (Selected(id) == kFlashAttnOwnersName && !detail::PartialOwnerCohort(cohort)) ? 0U : p.offset;
  ggml_tensor* t = FlashAttnOwnersNode(c_, q, mask, k, v, cohort, owners, node_offset,
                                       p.attn.softcap, bounded, sink, p.attn.scale);
  if (auto m = Matches(p_.tensor(n.out[0]), t, "owner attention"); !m) {
    return std::unexpected(m.error());
  }
  made_.at(n.out[0].v) = t;
  Node(t, id);
  return {};
}

// kRoute as GGML's fused Gemma routing runs it: llama.cpp's build_moe_ffn
// softmax top-k, normalized (soft_max, the probabilities' rows, the sort,
// its first `used`, their rows, the sum, its clamp, the division and the
// weights' rows [1, used, T]), the ten nodes GemmaRoutingFusionAt takes.
// The kernel writes the ids (the first `used` of each row of the whole
// sort, which it backs: WrittenBytes) and the weights; the probabilities,
// the selected rows and the sums are never written and take the ids' and
// the weights' places.
std::expected<void, KernelFailure> Lowering::MakeRoute(NodeId id, const ir::Node& n) {
  const std::string_view selected = Selected(id);
  const auto p = n.Params<ir::RouteParams>();
  if (selected == kDsv4RouteName) {
    if (p.kind != ir::RouteKind::kHash && p.kind != ir::RouteKind::kSqrtSoftplusBias &&
        p.kind != ir::RouteKind::kSigmoidTopK) {
      return Refused("a selected-ID routing of an unsupported route kind");
    }
    const auto plane = SelectedRoutePlane(p_, n);
    if (plane == 0) return Refused("unsupported selected-ID route layout");
    auto* logits = made_.at(n.src[0].v);
    if (!logits) return Refused("selected-ID route logits were not made");
    ggml_tensor* route = nullptr;
    if (p.kind == ir::RouteKind::kSigmoidTopK) {
      auto* bias = n.nsrc == 2 && n.src[1].valid() ? made_.at(n.src[1].v) : nullptr;
      if (n.nsrc == 2 && !bias) return Refused("sigmoid route bias was not made");
      route =
          RouteSigmoidTopK(c_, logits, bias, p.used, p.normalize, p.scale, p.n_group, p.topk_group);
    } else {
      const bool biased = p.kind == ir::RouteKind::kSqrtSoftplusBias;
      auto* selected_op = made_.at(n.src[biased ? 1 : 2].v);
      if (!selected_op) return Refused("selected-ID route operands were not made");
      route = biased ? RouteBiasedTopK(c_, logits, selected_op, p.used, p.normalize, p.scale)
                     : RouteSelectedIds(c_, logits, selected_op, p.used, p.normalize, 0x1p-14F,
                                        p.scale);
    }
    const auto rows = static_cast<std::int64_t>(p_.tensor(n.src[0]).ne(1));
    auto* ids = TypedView(c_, route, GGML_TYPE_I32, p.used, rows, 0);
    auto* weights =
        TypedView(c_, route, GGML_TYPE_F32, p.used, rows, static_cast<std::size_t>(plane));
    for (auto* node : {route, ids, weights}) Node(node, id);
    made_.at(n.out[0].v) = ids;
    made_.at(n.out[1].v) = weights;
    placed_root_[n.out[0].v] = route;
    return {};
  }
  if (selected == kGemmaRouteName) {
    if (p.kind != ir::RouteKind::kSoftmaxTopK || !p.normalize || p.scale != 1.0F || n.nsrc != 1 ||
        n.nout != 2) {
      return Refused("a routing other than a normalized softmax top-k");
    }
    ggml_tensor* logits = made_.at(n.src[0].v);
    if (logits == nullptr) return Refused("a routing's logits were not made");
    const auto e = static_cast<std::int64_t>(p.experts);
    const auto u = static_cast<std::int64_t>(p.used);
    const std::int64_t t = logits->ne[1];
    ggml_tensor* probs = ggml_soft_max(c_, logits);
    ggml_tensor* rows = ggml_reshape_3d(c_, probs, 1, e, t);
    ggml_tensor* order = ggml_argsort(c_, probs, GGML_SORT_ORDER_DESC);
    ggml_tensor* ids = ggml_view_4d(c_, order, u, order->ne[1], order->ne[2], order->ne[3],
                                    order->nb[1], order->nb[2], order->nb[3], 0);
    ggml_tensor* selected_node = ggml_get_rows(c_, rows, ids);
    ggml_tensor* flat = ggml_reshape_2d(c_, selected_node, u, t);
    ggml_tensor* sum = ggml_sum_rows(c_, flat);
    ggml_tensor* clamped = ggml_clamp(c_, sum, 0x1p-14F, std::numeric_limits<float>::infinity());
    ggml_tensor* weights = ggml_div(c_, flat, clamped);
    ggml_tensor* joined = ggml_reshape_3d(c_, weights, 1, u, t);
    for (ggml_tensor* node :
         {probs, rows, order, ids, selected_node, flat, sum, clamped, weights, joined}) {
      Node(node, id, true);
    }
    const ir::TensorDesc& want_ids = p_.tensor(n.out[0]);
    if (ids->type != GGML_TYPE_I32 || static_cast<std::uint64_t>(ids->ne[0]) != want_ids.ne(0) ||
        static_cast<std::uint64_t>(ids->ne[1]) != want_ids.ne(1)) {
      return Refused("a routing's ids are not the IR's");
    }
    if (auto m = Matches(p_.tensor(n.out[1]), weights, "a routing's weights"); !m) {
      return std::unexpected(m.error());
    }
    made_.at(n.out[0].v) = ids;
    made_.at(n.out[1].v) = weights;
    placed_root_[n.out[0].v] = order;
    elided_.emplace_back(probs, order);
    for (ggml_tensor* x : {selected_node, sum, clamped}) elided_.emplace_back(x, weights);
    return {};
  }
  return Refused(std::format("unsupported route implementation {}", selected));
}

// kExpertReduce (with each slot's scale gathered) as GGML's fused Gemma
// scaled reduce runs it: the experts' outputs times their scales, times
// their weights ([1, used, T], the weights' rows), each slot's view, then
// the slots added in order, as GemmaReductionFusionAt takes. It writes only the sum; the products
// and partial sums take its place (WrittenBytes holds the products').
std::expected<void, KernelFailure> Lowering::MakeReduce(NodeId id, const ir::Node& n) {
  const std::string_view selected = Selected(id);
  if (selected == kDsv4WeightedReduceName) {
    if (n.nsrc < 2 || n.nsrc > 3 || n.nout != 1)
      return Refused("an ordered reduce takes unscaled expert outputs and weights");
    ggml_tensor* x = made_.at(n.src[0].v);
    ggml_tensor* w = made_.at(n.src[1].v);
    if (x == nullptr || w == nullptr) return Refused("a reduce's sources were not made");
    ggml_tensor* weights = ggml_reshape_3d(c_, w, 1, x->ne[1], x->ne[2]);
    Node(weights, id);
    ggml_tensor* out = Dsv4OrderedReduce(c_, x, weights);
    if (out == nullptr) return Refused("ordered reduce operands do not fit Dsv4WeightedReduce");
    if (auto m = Matches(p_.tensor(n.out[0]), out, "an ordered reduce"); !m)
      return std::unexpected(m.error());
    Node(out, id);
    made_.at(n.out[0].v) = out;
    return {};
  }
  if (n.nsrc != 4 || n.nout != 1) return Refused("a reduce without its slots' scales");
  ggml_tensor* x = made_.at(n.src[0].v);
  ggml_tensor* w = made_.at(n.src[1].v);
  ggml_tensor* scale = made_.at(n.src[3].v);
  if (x == nullptr || w == nullptr || scale == nullptr) {
    return Refused("a reduce's sources were not made");
  }
  const std::int64_t width = x->ne[0];
  const std::int64_t u = x->ne[1];
  const std::int64_t t = x->ne[2];
  if (u < 2 || scale->ne[0] != 1 || scale->ne[1] != u || scale->ne[2] != t) {
    return Refused("a reduce of one slot, or of a scale per expert");
  }
  ggml_tensor* weights = ggml_reshape_3d(c_, w, 1, u, t);
  Node(weights, id);
  ggml_tensor* scaled = ggml_mul(c_, x, scale);
  ggml_tensor* weighted = ggml_mul(c_, scaled, weights);
  Node(scaled, id, true);
  Node(weighted, id, true);
  std::vector<ggml_tensor*> slots;
  for (std::int64_t i = 0; i < u; ++i) {
    slots.push_back(ggml_view_2d(c_, weighted, width, t, weighted->nb[2],
                                 static_cast<std::size_t>(i) * weighted->nb[1]));
    Node(slots.back(), id, true);
  }
  ggml_tensor* sum = slots.front();
  std::vector<ggml_tensor*> partial;
  for (std::int64_t i = 1; i < u; ++i) {
    sum = ggml_add(c_, sum, slots[static_cast<std::size_t>(i)]);
    Node(sum, id, true);
    partial.push_back(sum);
  }
  if (auto m = Matches(p_.tensor(n.out[0]), sum, "a reduce"); !m) return std::unexpected(m.error());
  made_.at(n.out[0].v) = sum;
  elided_.emplace_back(scaled, sum);
  elided_.emplace_back(weighted, sum);
  for (std::size_t i = 0; i + 1 < partial.size(); ++i) elided_.emplace_back(partial[i], sum);
  return {};
}

std::optional<TensorId> Lowering::WholeWeightReshape(TensorId tensor) const {
  if (!tensor.valid() || tensor.v >= p_.tensor_count()) return std::nullopt;
  const ir::Node& reshape = p_.node(p_.producer(tensor));
  if (reshape.key != ir::Primitive(Op::kReshape) || reshape.nsrc != 1 || !reshape.src[0].valid())
    return std::nullopt;
  const TensorId whole = reshape.src[0];
  if (!whole.valid() || whole.v >= p_.tensor_count()) return std::nullopt;
  const ir::Node& leaf = p_.node(p_.producer(whole));
  const ir::TensorDesc& whole_desc = p_.tensor(whole);
  const ir::TensorDesc& reshaped_desc = p_.tensor(tensor);
  if (leaf.key != ir::Primitive(Op::kWeight) || whole_desc.is_view() || p_.root(whole) != whole ||
      p_.root(tensor) != whole || reshaped_desc.view_offset != 0)
    return std::nullopt;
  const TensorId orig = primitive_.at(whole.v);
  const auto at = orig.valid() ? weights_.find(orig.v) : weights_.end();
  if (at == weights_.end() || at->second->ref.expert_array ||
      (in_.addresses.weight_rows && in_.addresses.weight_rows(at->second->ref) != 0))
    return std::nullopt;
  for (const auto& node : p_.nodes()) {
    bool written = false;
    ir::ForEachWrite(p_, node, [&](TensorId r) {
      if (r == whole || r == tensor) written = true;
    });
    if (written) return std::nullopt;
  }
  if ((!ir::RowAddressable(whole_desc.format) &&
       !ir::Fp8BlockRegroupable(whole_desc.format, reshaped_desc.shape())) ||
      reshaped_desc.ne(0) != whole_desc.ne(0) || reshaped_desc.ne(1) == 0 ||
      ir::Elements(reshaped_desc.shape()) != ir::Elements(whole_desc.shape()) ||
      reshaped_desc.ne(1) * format::Matrices(reshaped_desc.format) != whole_desc.ne(1))
    return std::nullopt;
  return whole;
}

std::expected<void, KernelFailure> Lowering::MakeSelected(NodeId id, const ir::Node& n) {
  const auto& implementation = registry_.at(impl_of_.at(id.v));
  const bool paired = PackedProductPair(p_, n);
  const bool separate_products = !paired && (SeparatePreparedProducts(p_, n) ||
                                             (n.key == ir::Fused(FusedKind::kPreparedProducts) &&
                                              implementation.name.contains(".sibling")));
  const bool dual_norm = (n.key == ir::Fused(FusedKind::kRmsNormPrepareFp8) ||
                          n.key == ir::Fused(FusedKind::kRmsNormPrepareFp4)) &&
                         (n.nout == 2 || n.nout == 3);
  const bool multi_separate = dual_norm || separate_products;
  if ((!paired && !multi_separate && n.nout != 1) || n.nsrc > GGML_MAX_SRC)
    return Refused("unsupported selected-source output count");
  std::vector<SelectedOperand> inputs;
  std::vector<ggml_tensor*> dependencies;
  std::vector<const ggml_tensor*> leaf_parts;  // parts no node produces
  for (std::size_t i = 0; i < n.nsrc; ++i) {
    const auto tensor = n.src[i];
    if (!tensor.valid()) {
      inputs.push_back(SelectedOperand{.id = tensor, .desc = {}, .tensor = {}, .parts = {}});
      continue;
    }
    ggml_tensor* made = made_.at(tensor.v);
    if (IsDirectMxfp8XInput(n, implementation.name, i)) {
      if (const auto mv = mxfp8_view_.find(tensor.v); mv != mxfp8_view_.end()) {
        made = mv->second;
      }
    }
    SelectedOperand operand{
        .id = tensor, .desc = p_.tensor(tensor), .tensor = Ref(made), .parts = {}};
    if (made == nullptr) return Refused("a selected-source input was not made");
    if ((((n.key == ir::Primitive(Op::kMatMul) ||
           n.key == ir::Fused(FusedKind::kPreparedI16Product) ||
           n.key == ir::Fused(FusedKind::kPreparedFp8Product) ||
           n.key == ir::Fused(FusedKind::kPreparedFp4Product) ||
           n.key == ir::Fused(FusedKind::kPreparedQ8Product) ||
           n.key == ir::Fused(FusedKind::kMatMulAdd) ||
           n.key == ir::Fused(FusedKind::kGluMatMul)) &&
          i == 0) ||
         ((n.key == ir::Fused(FusedKind::kMatMulGlu) ||
           n.key == ir::Fused(FusedKind::kPreparedI16ProductGlu)) &&
          i < 2))) {
      if (const auto whole = WholeWeightReshape(tensor)) {
        ggml_tensor* whole_made = made_.at(whole->v);
        if (whole_made == nullptr) return Refused("a regrouped weight's leaf was not made");
        SelectedWeightRegroup regroup{.stored_format = p_.tensor(*whole).format,
                                      .stored_tensor = Ref(whole_made),
                                      .logical_matrices = {}};
        const std::uint64_t matrices = format::Matrices(operand.desc.format);
        for (std::uint64_t m = 0; m < matrices; ++m) {
          regroup.logical_matrices.push_back(SelectedRowRange{
              .matrix = 0, .first = m * operand.desc.ne(1), .rows = operand.desc.ne(1)});
        }
        operand.regrouped_weight = std::move(regroup);
        const auto parts = parts_.find(whole->v);
        if (parts != parts_.end()) {
          for (const auto& [role, part] : parts->second) {
            operand.parts.push_back({role, Ref(part)});
            dependencies.push_back(part);
          }
        } else {
          dependencies.push_back(made);
        }
        inputs.push_back(std::move(operand));
        continue;
      }
    }
    if ((n.key == ir::Primitive(Op::kMatMulId) && i == 2) ||
        (n.key == ir::Fused(FusedKind::kMatMulIdAdd) && i == 2) ||
        (n.key == ir::Fused(FusedKind::kMatMulIdCombine) && i == 2) ||
        (n.key == ir::Fused(FusedKind::kMatMulIdGlu) && i == 3) ||
        (n.key == ir::Fused(FusedKind::kRoutedExperts) && i == 4)) {
      const auto producer = p_.producer(tensor);
      const auto& route = p_.node(producer);
      // Only our selected Route owns this layout change (its capability
      // declares the pitch). External IDs and byte views keep their exact
      // declared strides at the source boundary.
      const auto pitched = [&] {
        const auto& routing = registry_.at(impl_of_.at(producer.v)).capability;
        return routing && routing->pitched_output;
      };
      if (route.key == ir::Primitive(Op::kRoute) && route.out[0] == tensor && pitched()) {
        const auto params = route.Params<ir::RouteParams>();
        const auto root = placed_root_.find(tensor.v);
        const auto* ids = made;
        const auto pitch = std::uint64_t{params.experts} * sizeof(std::int32_t);
        const auto bytes = pitch * operand.desc.ne(1);
        if (p_.root(tensor) != tensor || operand.desc.is_view() || root == placed_root_.end() ||
            ids->view_src != root->second || ids->view_offs != 0 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(std::int32_t) || ids->nb[1] != pitch || ids->nb[2] != bytes ||
            ids->nb[3] != bytes || ggml_nbytes(root->second) != bytes ||
            WrittenBytes(p_, tensor) != bytes)
          return Refused("a selected routing's owned sort layout changed");
        for (std::size_t d = 0; d < 4; ++d) operand.desc.nb[d] = ids->nb[d];
      }
    }
    if (n.key == ir::Primitive(Op::kGetRows)) {
      const auto& producer = p_.node(p_.producer(tensor));
      bool unchanged = p_.root(tensor) == tensor;
      for (const auto& node : p_.nodes()) {
        ir::ForEachWrite(p_, node, [&](TensorId r) { unchanged = unchanged && r != tensor; });
      }
      if (unchanged) {
        const auto original = primitive_.at(tensor.v);
        if (producer.key == ir::Primitive(Op::kInput)) {
          const auto at = inputs_.find(original.v);
          if (at != inputs_.end() && at->second->kind == co::InputKind::kSideRows &&
              at->second->segment == ir::kJoinedSegment)
            operand.side_rows_component = at->second->component;
        } else if (producer.key == ir::Primitive(Op::kWeight) && in_.token &&
                   in_.addresses.weight_rows) {
          const auto at = weights_.find(original.v);
          if (at != weights_.end() && at->second->ref.stage == in_.token->shape.stage &&
              in_.addresses.weight_rows(at->second->ref) != 0)
            operand.paged_weight = at->second->ref;
        }
      }
    }
    if (((n.key == ir::Primitive(Op::kMatMulId) && i == 0) ||
         (n.key == ir::Fused(FusedKind::kMatMulIdAdd) && i == 0) ||
         (n.key == ir::Fused(FusedKind::kMatMulIdCombine) && i == 0) ||
         (n.key == ir::Fused(FusedKind::kMatMulIdGlu) && i < 2) ||
         (n.key == ir::Fused(FusedKind::kRoutedExperts) && i < 3)) &&
        p_.node(p_.producer(tensor)).key == ir::Primitive(Op::kWeight) &&
        p_.root(tensor) == tensor) {
      const auto at = weights_.find(primitive_.at(tensor.v).v);
      if (at != weights_.end() && at->second->ref.expert_array)
        operand.expert_weight = at->second->ref;
    }
    const auto parts = parts_.find(tensor.v);
    if (parts != parts_.end()) {
      const auto slices_it = part_slices_.find(tensor.v);
      for (const auto& [role, part] : parts->second) {
        SelectedPart sp{.role = role, .tensor = Ref(part)};
        if (slices_it != part_slices_.end()) {
          if (const auto rs = slices_it->second.find(role); rs != slices_it->second.end()) {
            sp.expert_slices = rs->second;
          }
        }
        if (const auto hit = heterogeneous_parts_.find(part); hit != heterogeneous_parts_.end()) {
          sp.slice_addresses = hit->second.first;
          sp.slice_k2 = hit->second.second;
        }
        operand.parts.push_back(std::move(sp));
        dependencies.push_back(part);
        if (part->op == GGML_OP_NONE && part->view_src == nullptr) leaf_parts.push_back(part);
      }
    } else {
      dependencies.push_back(made);
    }
    inputs.push_back(std::move(operand));
  }
  // A node over several multi-part weights (fused.routed_experts: three
  // routed weights of four parts each, D2f-2) can name more parts than a
  // GGML node has sources. A part with no producer is a leaf the step never
  // writes (a bound weight's), which orders nothing and has no lifetime in
  // the graph: the call still reads it through its operand's parts, and it
  // leaves the dependencies only when they would not fit.
  if (dependencies.size() > GGML_MAX_SRC)
    std::erase_if(dependencies,
                  [&](const ggml_tensor* d) { return std::ranges::contains(leaf_parts, d); });
  const auto& desc = p_.tensor(n.out[0]);
  const auto type = TypeOf(desc.format.encoding);
  if (!type || desc.format.layout != format::Layout::kDense || !ir::IsContiguous(desc) ||
      dependencies.size() > GGML_MAX_SRC)
    return Refused("unsupported selected-source output or too many physical dependencies");
  if (paired && !PackedProductPair(p_, n))
    return Refused("a paired selected product lacks its shared placement contract");
  std::array<std::int64_t, 4> ne{};
  for (std::size_t d = 0; d < 4; ++d) ne[d] = static_cast<std::int64_t>(desc.ne(d));
  ggml_tensor* marker = nullptr;
  if (paired) {
    marker = ggml_new_tensor_1d(c_, *type, ne[0] * ne[1] * 2);
  } else if (desc.is_view()) {
    ggml_tensor* base = desc.view_of.valid() ? made_.at(desc.view_of.v) : nullptr;
    if (base == nullptr) return Refused("a selected-source aliased output base was not made");
    marker = ggml_view_4d(c_, base, ne[0], ne[1], ne[2], ne[3], desc.nb[1], desc.nb[2], desc.nb[3],
                          desc.view_offset);
    for (std::size_t i = 0; i < GGML_MAX_SRC; ++i) marker->src[i] = nullptr;
  } else {
    marker = ggml_new_tensor(c_, *type, std::max<int>(1, desc.shape().rank), ne.data());
  }
  marker->op = GGML_OP_CUSTOM;
  for (std::size_t i = 0; i < dependencies.size(); ++i) marker->src[i] = dependencies[i];
  std::vector<SelectedOperand> outputs;
  for (std::size_t i = 0; i < n.nout; ++i) {
    ggml_tensor* tensor = marker;
    if (paired) {
      tensor = ggml_view_2d(c_, marker, ne[0], ne[1], desc.nb[1], i * desc.nb[2]);
    } else if (multi_separate && i >= 1) {
      const auto& di = p_.tensor(n.out[i]);
      const auto ti = TypeOf(di.format.encoding);
      if (!ti || di.format.layout != format::Layout::kDense || !ir::IsContiguous(di))
        return Refused("unsupported selected-source extra output");
      std::array<std::int64_t, 4> nei{};
      for (std::size_t d = 0; d < 4; ++d) nei[d] = static_cast<std::int64_t>(di.ne(d));
      tensor = ggml_new_tensor(c_, *ti, std::max<int>(1, di.shape().rank), nei.data());
    }
    const TensorId out_id = n.out[i];
    const bool sole_consumer = out_id.valid() && readers_.at(out_id.v).size() == 1U &&
                               !std::ranges::contains(p_.outputs(), out_id) &&
                               !std::ranges::contains(p_.keep(), out_id);
    outputs.push_back({.id = out_id,
                       .desc = p_.tensor(out_id),
                       .tensor = Ref(tensor),
                       .parts = {},
                       .sole_consumer = sole_consumer});
  }
  auto call = options_.selected_source->Lower(implementation, n, inputs, outputs);
  if (!call) return std::unexpected(call.error());
  if (!*call || (*call)->owner() != options_.selected_source)
    return Refused("a selected-source operation returned another source's call");
  Node(marker, id);
  std::vector<const ggml_tensor*> extra_outputs;
  for (const auto& output : outputs) {
    ggml_tensor* tensor = TensorOf(output.tensor);
    made_.at(output.id.v) = tensor;
    if (tensor != marker) {
      Node(tensor, id);
      if (tensor->view_src == nullptr) extra_outputs.push_back(tensor);
    }
  }
  if (paired) placed_root_[n.out[0].v] = marker;
  out_.selected.push_back({marker, &implementation, std::move(*call), std::move(extra_outputs)});
  return {};
}

std::expected<void, KernelFailure> Lowering::MakeNode(NodeId id) {
  const ir::Node& n = p_.node(id);
  // What nothing made reads (a fused selection's masks, a preparation
  // another kernel writes) launches nothing; made already (a leaf a mask
  // needed first), nothing more.
  if (!needed_.at(id.v)) {
    quiet_.at(id.v) = true;
    return {};
  }
  if (n.nout > 0 && made_.at(n.out[0].v) != nullptr && !folded_.contains(id.v)) return {};
  if (options_.selected_source && options_.selected_source->Owns(Selected(id)))
    return MakeSelected(id, n);
  switch (n.key.op) {
    case Op::kSend:
    case Op::kRecv:
    case Op::kAllReduce:
    case Op::kAllGather: {
      if (!in_.collective) return Refused("missing collective provider");
      const auto facts = in_.collective->Facts();
      const auto params = n.Params<ir::CollectiveParams>();
      const auto group =
          std::ranges::find(in_.groups, params.group, &planner::CollectiveGroup::group);
      if (group == in_.groups.end() ||
          std::ranges::count(in_.groups, params.group, &planner::CollectiveGroup::group) != 1 ||
          group->devices.size() != facts.world_size || facts.rank >= facts.world_size ||
          facts.limits.world_size != facts.world_size)
        return Refused("invalid collective group");
      for (std::size_t rank = 0; rank < group->devices.size(); ++rank)
        if (group->devices[rank] != rank)
          return Refused("collective group differs from provider rank order");
      const bool send = n.key.op == Op::kSend, recv = n.key.op == Op::kRecv;
      const auto& t = p_.tensor(recv ? n.out[0] : n.src[0]);
      const auto& result = send ? t : p_.tensor(n.out[0]);
      const auto type = TypeOf(t.format.encoding);
      if (!type || !ir::IsContiguous(t) || !ir::IsContiguous(result))
        return Refused("collective requires dense buffers");
      using El = providers::CollectiveElement;
      using Wire = providers::CollectiveOp;
      providers::CollectiveCall call{
          .op = Wire::kAllReduceSum, .element = El::kF32, .count = ir::Elements(t.shape())};
      switch (t.format.encoding) {
        case Encoding::kF32:
          break;
        case Encoding::kI32:
          call.element = El::kI32;
          break;
        case Encoding::kBF16:
          call.element = El::kBf16;
          break;
        case Encoding::kF16:
          call.element = El::kF16;
          break;
        default:
          return Refused("unsupported collective encoding");
      }
      std::uint64_t row = 0;
      if (send || recv) {
        if (facts.world_size != 2 || params.peer != 1 - facts.rank)
          return Refused("invalid point transfer peer");
        call.op = Wire::kBroadcast;
        call.root = static_cast<std::uint8_t>(send ? facts.rank : params.peer);
      } else if (n.key.op == Op::kAllGather) {
        call.op = Wire::kAllGather;
        if (params.dim >= 4 || result.ne(params.dim) / facts.world_size != t.ne(params.dim) ||
            result.ne(params.dim) % facts.world_size)
          return Refused("invalid gather dimension");
        row = ir::UnitBytes(t.format);
        for (unsigned d = 0; d <= params.dim; ++d) row *= t.ne(d);
        if (row == call.count * ir::UnitBytes(t.format)) row = 0;
      }
      const auto wires = providers::WireOpsFor(call, facts.limits);
      if (!wires || wires > UINT32_MAX - out_.wires) return Refused("invalid collective schedule");
      auto* x = recv ? nullptr : made_.at(n.src[0].v);
      if (!recv && (!x || x->type != *type || !ggml_is_contiguous(x)))
        return Refused("invalid collective source");
      auto* marker = send ? ggml_view_tensor(c_, x)
                          : ggml_new_tensor_4d(c_, *type, static_cast<std::int64_t>(result.ne(0)),
                                               static_cast<std::int64_t>(result.ne(1)),
                                               static_cast<std::int64_t>(result.ne(2)),
                                               static_cast<std::int64_t>(result.ne(3)));
      marker->src[0] = x;
      SetCollective(marker, {in_.collective, 0, 0, row, static_cast<std::uint32_t>(out_.wires),
                             facts.world_size, call.op, call.element, call.root});
      out_.collective = in_.collective;
      out_.wires += wires;
      Node(marker, id);
      if (!send) made_.at(n.out[0].v) = marker;
      return {};
    }
    case Op::kReshape: {
      if (mxfp8_passthrough_reshapes_.contains(id.v)) {
        ggml_tensor* src = made_.at(n.src[0].v);
        if (src == nullptr) return Refused("an MXFP8 passthrough reshape source was not made");
        made_.at(n.out[0].v) = src;
        quiet_.at(id.v) = true;
        return {};
      }
      if (n.nsrc == 1 && n.nout == 1 &&
          (parts_.contains(n.src[0].v) || ir::UnitBytes(p_.tensor(n.out[0]).format) == 0)) {
        const auto whole = WholeWeightReshape(n.out[0]);
        if (!whole || made_.at(whole->v) == nullptr ||
            std::ranges::contains(p_.outputs(), n.out[0]) ||
            std::ranges::contains(p_.keep(), n.out[0])) {
          return Refused(
              "a multipart reshape is only valid as a selected product's whole-weight regrouping");
        }
        for (const NodeId r : readers_.at(n.out[0].v)) {
          const auto& reader = p_.node(r);
          const bool ok = options_.selected_source && options_.selected_source->Owns(Selected(r)) &&
                          (((reader.key == ir::Primitive(Op::kMatMul) ||
                             reader.key == ir::Fused(FusedKind::kMatMulAdd) ||
                             reader.key == ir::Fused(FusedKind::kGluMatMul) ||
                             reader.key == ir::Fused(FusedKind::kPreparedFp8Product) ||
                             reader.key == ir::Fused(FusedKind::kPreparedFp4Product) ||
                             reader.key == ir::Fused(FusedKind::kPreparedQ8Product)) &&
                            reader.src[0] == n.out[0]) ||
                           (reader.key == ir::Fused(FusedKind::kMatMulGlu) &&
                            (reader.src[0] == n.out[0] || reader.src[1] == n.out[0])));
          if (!ok) {
            return Refused(
                "a multipart reshape is only valid as a selected product's whole-weight "
                "regrouping");
          }
        }
        made_.at(n.out[0].v) = made_.at(whole->v);
        return {};
      }
      break;
    }
    case Op::kInput:
    case Op::kWeight:
    case Op::kState: {
      auto t = MakeLeaf(n);
      if (!t) return std::unexpected(t.error());
      made_.at(n.out[0].v) = *t;
      return {};
    }
    case Op::kFused:
      if (Direct(id)) return MakeDirect(id, n);
      return MakeFused(id, n);
    case Op::kMatMul:
    case Op::kMatMulId:
    case Op::kConvert:
    case Op::kPrepare:
    case Op::kGetRows:
    case Op::kSsmConv:
    case Op::kGatedDeltaNet: {
      bool special = false;
      if (auto made = MakeSpecial(id, n, special); !made || special) return made;
      break;
    }
    case Op::kConv2d: {
      if (n.nsrc != 3 || n.nout != 1 ||
          (Selected(id) != "ggml.conv2d.f32" && Selected(id) != kConv2dTiledF32 &&
           Selected(id) != kConv1x1Name && Selected(id) != kConv2dStridedName))
        return Refused("spatial convolution needs its selected F32 implementation");
      auto* kernel = made_.at(n.src[0].v);
      auto* input = made_.at(n.src[1].v);
      auto* bias = made_.at(n.src[2].v);
      if (kernel == nullptr || input == nullptr || bias == nullptr)
        return Refused("spatial convolution operands were not made");
      const auto params = n.Params<ir::Conv2dParams>();
      if (Selected(id) == kConv2dStridedName) {
        ggml_tensor* t =
            Conv2dStrided(c_, kernel, input, bias, params.stride, params.padding, params.dilation);
        if (auto valid = Matches(p_.tensor(n.out[0]), t, "strided spatial convolution"); !valid)
          return valid;
        Node(t, id);
        made_.at(n.out[0].v) = t;
        return {};
      }
      const bool tiled_bf16 = (Selected(id) == kConv2dTiledF32 || Selected(id) == kConv1x1Name) &&
                              (kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_BF16) &&
                              (bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_BF16);
      if ((!tiled_bf16 && (kernel->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32)) ||
          input->type != GGML_TYPE_F32 || !ggml_is_contiguous(kernel) ||
          !ggml_is_contiguous(input) || !ggml_is_contiguous(bias) ||
          kernel->ne[2] != input->ne[2] || ggml_nelements(bias) != kernel->ne[3] ||
          params.stride != 1 || params.dilation != 1 || params.padding > 1 ||
          (kernel->ne[0] != 1 && kernel->ne[0] != 3) || kernel->ne[1] != kernel->ne[0] ||
          input->ne[0] + (2 * static_cast<std::int64_t>(params.padding)) < kernel->ne[0] ||
          input->ne[1] + (2 * static_cast<std::int64_t>(params.padding)) < kernel->ne[1])
        return Refused("spatial convolution cannot build these physical operands");
      if (Selected(id) == kConv1x1Name) {
        ggml_tensor* t = Conv1x1(c_, kernel, input, bias);
        if (auto valid = Matches(p_.tensor(n.out[0]), t, "1x1 convolution"); !valid) return valid;
        Node(t, id);
        made_.at(n.out[0].v) = t;
        return {};
      }
      auto* conv = ggml_conv_2d_direct(c_, kernel, input, 1, 1, static_cast<int>(params.padding),
                                       static_cast<int>(params.padding), 1, 1);
      if (Selected(id) == kConv2dTiledF32) {
        // The tiled convolution adds its bias itself: a third source
        // (conv2d_tiled.h Conv2dTiledF32).
        conv->src[2] = bias;
        if (auto valid = Matches(p_.tensor(n.out[0]), conv, "spatial convolution"); !valid)
          return valid;
        Node(conv, id);
        made_.at(n.out[0].v) = conv;
        return {};
      }
      auto* broadcast = ggml_reshape_4d(c_, bias, 1, 1, kernel->ne[3], 1);
      auto* result = ggml_add(c_, conv, broadcast);
      if (auto valid = Matches(p_.tensor(n.out[0]), result, "spatial convolution"); !valid)
        return valid;
      Node(conv, id);
      Node(broadcast, id);
      Node(result, id);
      made_.at(n.out[0].v) = result;
      // The bias add reads/writes the same per-element activation. This is
      // ordinary checked Add in-place storage, not an elided convolution.
      elided_.emplace_back(conv, result);
      return {};
    }
    case Op::kConv1d:
    case Op::kConvTranspose1d: {
      // The selected direct kernels (media_ops.cu); otherwise the planner
      // decomposed the node.
      const bool transposed = n.key.op == Op::kConvTranspose1d;
      const std::string_view chosen = Selected(id);
      const bool gemm = chosen == (transposed ? kConvTranspose1dGemmName : kConv1dGemmName);
      if ((!gemm && chosen != (transposed ? kConvTranspose1dName : kConv1dDirectName)) ||
          n.nsrc < 2 || n.nout != 1)
        return Refused("a 1-D convolution needs its selected direct or GEMM kernel");
      auto* kernel = made_.at(n.src[0].v);
      auto* input = made_.at(n.src[1].v);
      auto* bias = n.nsrc > 2 && n.src[2].valid() ? made_.at(n.src[2].v) : nullptr;
      if (kernel == nullptr || input == nullptr || (n.nsrc > 2 && n.src[2].valid() && !bias))
        return Refused("a 1-D convolution's operands were not made");
      ggml_tensor* t = nullptr;
      if (transposed) {
        const auto p = n.Params<ir::ConvTranspose1dParams>();
        t = ConvTranspose1dDirect(c_, kernel, input, bias, p.stride, p.padding, p.output_padding,
                                  p.dilation, p.groups, gemm);
      } else {
        const auto p = n.Params<ir::Conv1dParams>();
        t = Conv1dDirect(c_, kernel, input, bias, p.stride, p.padding, p.dilation, p.groups, gemm);
      }
      if (t == nullptr) return Refused("a 1-D convolution's geometry");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "1-D convolution"); !valid) return valid;
      Node(t, id);
      made_.at(n.out[0].v) = t;
      return {};
    }
    case Op::kHcMix:
      if (Selected(id) == kSinkhornName) {
        const auto p = n.Params<ir::HcParams>();
        auto* node = Sinkhorn(c_, made_.at(n.src[0].v), made_.at(n.src[1].v), made_.at(n.src[2].v),
                              {.streams = p.streams,
                               .iterations = p.iterations,
                               .mix_offset = p.mix_offset,
                               .scale_index = p.scale_index,
                               .eps = p.eps});
        if (node == nullptr) return Refused("selected Sinkhorn geometry differs");
        if (auto valid = Matches(p_.tensor(n.out[0]), node, "Sinkhorn"); !valid) return valid;
        made_.at(n.out[0].v) = node;
        Node(node, id);
        return {};
      }
      break;
    case Op::kRoute:
      return MakeRoute(id, n);
    case Op::kExpertReduce:
      return MakeReduce(id, n);
    case Op::kView:
      if (MaskOnly(n.out[0])) return {};  // the producer reads the positions themselves
      break;
    default:
      break;
  }
  if (n.nout != 1) return Refused(std::format("{} has several outputs", ir::OpKeyName(n.key)));
  const Resolve resolve = [&](TensorId t) { return made_.at(t.v); };
  auto t = Make(p_, n, resolve);
  if (!t) return std::unexpected(t.error());
  if (*t == nullptr) return Refused(std::format("{} made nothing", ir::OpKeyName(n.key)));
  // A prepared input is QuantizeQ8's padded bytes (WrittenBytes), which
  // its place holds (Bind); everything else the IR's tensor exactly.
  if (n.key != ir::Primitive(Op::kPrepare)) {
    if (IsDraftGreedyProb(n.out[0])) {
      const ir::TensorDesc& desc = p_.tensor(n.out[0]);
      if ((*t)->type != GGML_TYPE_I32 || std::cmp_not_equal((*t)->ne[0], 2 * desc.ne(0)) ||
          ggml_nrows(*t) != 1) {
        return Refused("the draft argmax probability tensor does not match its outputs");
      }
    } else if (auto m = Matches(p_.tensor(n.out[0]), *t, ir::OpKeyName(n.key)); !m) {
      return std::unexpected(m.error());
    }
  }
  made_.at(n.out[0].v) = *t;
  if ((*t)->op != GGML_OP_NONE) Node(*t, id);
  if (n.key == ir::Primitive(Op::kCacheStore)) {
    // The cache's latest store, which a kernel reading the stored cache
    // takes as its source (llmp.qsa.pool, llmp.qsa.attn).
    ggml_tensor* cache = made_.at(p_.root(n.src[0]).v);
    if (cache != nullptr) {
      stores_[cache] = *t;
      pools_.erase(cache);
    }
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::Bind(bool provisional) {
  const Addresses& addresses = in_.addresses;
  // The provisional binding only makes recipes checkable for EmitSchedule;
  // nothing runs on it. It binds the logical placement, which may exceed the
  // physical one the measurement reports and the caller funds, so it takes
  // the measurement's placeholders: the schedule a binding emits is then the
  // one its measurement emitted and funded. The finalized binding alone
  // binds, and checks, the real region.
  const bool stand_in = addresses.measuring() || provisional;
  const std::uint64_t base = stand_in ? kDistinct : addresses.activations;
  if (!stand_in && placement_.extent > addresses.activation_bytes) {
    return Refused(std::format("the activations ({} bytes) exceed their region ({} bytes)",
                               placement_.extent, addresses.activation_bytes));
  }
  for (const auto& [t, offset] : placement_.offsets) {
    const auto root = placed_root_.find(t.v);
    ggml_tensor* g = root != placed_root_.end() ? root->second : made_.at(t.v);
    // What nothing made reads keeps its place unused (Needed).
    if (g == nullptr && !needed_.at(p_.producer(t).v)) continue;
    if (g == nullptr) {
      return Refused(std::format("a placed tensor the lowering did not make ({}, {})", p_.name(t),
                                 ir::OpKeyName(p_.node(p_.producer(t)).key)));
    }
    if (g->view_src != nullptr) return Refused("a placed tensor is a view");
    // What the placement made room for: the tensor's own bytes, or what the
    // module writes (WrittenBytes), which the plan was made with.
    const auto own = planner::RootBytes(p_.tensor(t));
    if (!own || ggml_nbytes(g) > std::max(*own, Written(t))) {
      return Refused(std::format(
          "{} ({}, {}) writes {} bytes, more than its place holds ({}: {} bytes, {} written)",
          ggml_op_desc(g), g->op == GGML_OP_CUSTOM ? static_cast<int>(LlmpOpOf(g)) : -1,
          ggml_type_name(g->type), ggml_nbytes(g), ir::OpKeyName(p_.node(p_.producer(t)).key),
          own ? *own : 0, Written(t)));
    }
    TensorArena::Bind(g, base + offset);
  }
  std::uint64_t leaf = kLeaves;
  const auto placeholder = [&](ggml_tensor* t) {
    const std::uint64_t at = leaf;
    leaf += Round(ggml_nbytes(t), 256) + 256;
    return at;
  };
  // Span-bearing owners use their actual layout offsets even in the
  // measurement pass. Independent per-leaf placeholders cannot prove a bank.
  using Owner = std::pair<std::uint16_t, std::uint8_t>;
  std::map<Owner, std::pair<std::uint64_t, std::uint64_t>> state_regions;
  for (const auto& bank : state_banks_) {
    const Owner owner{bank.refs[0].stage, bank.refs[0].segment};
    const auto found = state_regions.find(owner);
    if (found != state_regions.end()) {
      if (found->second.second != bank.fact.region_bytes)
        return Refused("state-bank facts disagree about their owner region");
      continue;
    }
    std::uint64_t next = 0;
    if (__builtin_add_overflow(leaf, bank.fact.region_bytes, &next) ||
        __builtin_add_overflow(next, std::uint64_t{511}, &next) || next >= kDistinct)
      return Refused("a state-bank measurement region overflows its placeholder range");
    state_regions.emplace(owner, std::pair{leaf, bank.fact.region_bytes});
    leaf = next / 256 * 256;
  }
  // A measurement binds placeholders where it has no address; a program
  // that runs is refused one (a weight or state the caller does not bind).
  for (const auto& [t, w] : weight_leaves_) {
    if (!w->tensor.valid() || w->tensor.v >= g_.tensor_count() || w->parts.size() != 1 ||
        w->parts.front().second != format::PartRole::kData)
      return Refused("a weight leaf lacks its single-part primitive binding");
    format::TensorFormat expected_format = g_.tensor(w->tensor).format;
    expected_format.shape.ne[1] = static_cast<std::uint64_t>(t->ne[1]);
    const auto extents = format::PartsOf(expected_format);
    if (!extents || extents->size() != 1 || (*extents)[0].role != format::PartRole::kData)
      return Refused("a weight leaf's format extent is invalid at bind");
    const std::uint64_t stride =
        (w->ref.expert_array && options_.expert_stride) ? options_.expert_stride(w->ref) : 0;
    if (stride == 0) {
      if (ggml_nbytes(t) != (*extents)[0].bytes || ggml_nbytes(t) > (*extents)[0].readable)
        return Refused("a weight leaf's bound GGML byte size disagrees with its readable extent");
    } else {
      const auto experts = static_cast<std::uint64_t>(t->ne[2]);
      const std::uint64_t one_bytes = experts != 0 ? (*extents)[0].bytes / experts : 0;
      const std::uint64_t expected_nbytes = experts != 0 ? ((experts - 1) * stride) + one_bytes : 0;
      if (one_bytes > stride || ggml_nbytes(t) != expected_nbytes)
        return Refused("an expert weight leaf's bound GGML byte size disagrees with its pitch");
    }
    if (w->ref.expert_array && addresses.expert_part) {
      if (const auto binding = addresses.expert_part(w->ref.stage, w->parts.front().first)) {
        if (binding->bytes < ggml_nbytes(t))
          return Refused("an expert weight's bound bytes are smaller than ggml_nbytes");
        const auto experts = static_cast<std::uint64_t>(t->ne[2]);
        const std::uint64_t one_bytes = experts != 0 ? (*extents)[0].bytes / experts : 0;
        if (stride == 0 && experts > 1 && binding->pitch != 0 &&
            binding->pitch != std::numeric_limits<std::uint64_t>::max() &&
            binding->pitch > one_bytes) {
          return Refused("a slabbed expert array bound with zero expert_stride");
        }
      }
    }
    const std::uint64_t address =
        addresses.weight ? addresses.weight(w->ref, w->parts.front().second) : 0;
    if (address == 0 && !addresses.measuring())
      return Refused(std::format("a weight has no address (stage {}, {})", w->ref.stage,
                                 w->parts.front().first));
    TensorArena::Bind(t, address != 0 ? address : placeholder(t));
  }
  for (const auto& [t, s] : state_leaves_) {
    const std::uint64_t address = addresses.state ? addresses.state(s->ref) : 0;
    if (address == 0 && !addresses.measuring()) return Refused("a state tensor has no address");
    std::uint64_t bound = address;
    if (bound == 0) {
      const auto region = state_regions.find(Owner{s->ref.stage, s->ref.segment});
      if (region != state_regions.end() && !s->borrowed && !s->tap) {
        if (!in_.token) return Refused("a state leaf lacks token context");
        const std::array query{
            planner::StateCellSlice{.ref = s->ref, .cells = static_cast<std::uint64_t>(t->ne[1])}};
        const auto fact = in_.token->state_spans(query);
        if (!fact || fact->region_bytes != region->second.second ||
            fact->bank.range.bytes != ggml_nbytes(t) ||
            fact->bank.range.offset > fact->region_bytes ||
            fact->bank.range.bytes > fact->region_bytes - fact->bank.range.offset)
          return Refused("a state leaf lacks its measurement layout interval");
        bound = region->second.first + fact->bank.range.offset;
      } else {
        bound = placeholder(t);
      }
    }
    TensorArena::Bind(t, bound);
  }
  for (const auto& bank : state_banks_) {
    if (!in_.token) return Refused("a state bank lacks token context");
    const auto again = in_.token->state_spans(bank.slices);
    if (!again || again->region_bytes != bank.fact.region_bytes ||
        again->bank.range.offset != bank.fact.bank.range.offset ||
        again->bank.range.bytes != bank.fact.bank.range.bytes ||
        again->bank.encoding != bank.fact.bank.encoding ||
        again->bank.cell_bytes != bank.fact.bank.cell_bytes)
      return Refused("a state-bank fact changed during binding");
    const auto raw =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(bank.roots[0]->data));
    const auto compressed =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(bank.roots[1]->data));
    std::uint64_t expected = 0;
    std::uint64_t end = 0;
    if (raw == 0 || raw < bank.fact.bank.range.offset ||
        __builtin_add_overflow(raw, bank.raw_bytes, &expected) || expected != compressed ||
        __builtin_add_overflow(raw - bank.fact.bank.range.offset, bank.fact.region_bytes, &end))
      return Refused("bound state-bank pointers do not share the declared base and offsets");
    TensorArena::Bind(bank.tensor, raw);
  }
  for (const auto& [t, w, role] : part_leaves_) {
    std::uint64_t address = addresses.weight ? addresses.weight(w->ref, role) : 0;
    if (w->ref.expert_array && addresses.expert_part) {
      const auto named = std::ranges::find(w->parts, role, [](const auto& p) { return p.second; });
      if (named != w->parts.end()) {
        const auto binding = addresses.expert_part(w->ref.stage, named->first);
        if (binding && (((binding->format.encoding == Encoding::kNvfp4 ||
                          binding->format.encoding == Encoding::kAffine ||
                          binding->format.encoding == Encoding::kFp8Scaled) &&
                         binding->format.layout == format::Layout::kSplit) ||
                        (binding->format.encoding == Encoding::kAffine &&
                         binding->format.layout == format::Layout::kPermutedSplit) ||
                        (binding->format.encoding == Encoding::kExl3Trellis &&
                         binding->format.layout == format::Layout::kExl3Tiles) ||
                        (binding->format.encoding == Encoding::kFitqTrellis &&
                         (binding->format.layout == format::Layout::kFitqTiles ||
                          binding->format.layout == format::Layout::kSplit)) ||
                        (binding->format.encoding == Encoding::kTfq6 &&
                         binding->format.layout == format::Layout::kTfq6Tiles))) {
          if (address != 0 && address != binding->address && !heterogeneous_parts_.contains(t))
            return Refused("split source binding differs from the ordinary weight address");
          address = binding->address;
        }
      }
    }
    if (address == 0 && !addresses.measuring())
      return Refused(std::format("a weight's part has no address (stage {}, {})", w->ref.stage,
                                 w->parts.front().first));
    TensorArena::Bind(t, address != 0 ? address : placeholder(t));
  }
  // A verify's saves and a commit's rows of them: the caller's buffers.
  const auto save_at = [&](std::uint32_t layer, std::uint16_t component, std::string_view what,
                           std::uint8_t segment) -> std::uint64_t {
    return addresses.save ? addresses.save(layer, component, what, segment) : 0;
  };
  for (const auto& [t, s] : save_leaves_) {
    state_tensors_.insert(t);
    const std::uint64_t address = save_at(s->layer, s->component, s->what, s->segment);
    if (address == 0 && !addresses.measuring()) return Refused("a verify's save has no buffer");
    TensorArena::Bind(t, address != 0 ? address : placeholder(t));
  }
  for (const auto& [t, input] : external_) {
    state_tensors_.insert(t);
    // The layer is the saver's: a commit's input names its component, whose
    // instance's layer the input's name carries (components/step.h Saved).
    const std::uint64_t address =
        save_at(SavedLayer(*input), input->component, input->what, input->segment);
    if (address == 0 && !addresses.measuring()) return Refused("a commit's saved rows' buffer");
    TensorArena::Bind(t, address != 0 ? address : placeholder(t));
  }
  for (const auto& [t, slot] : input_leaves_) {
    if (t->data == nullptr) return Refused("an input the plan did not place");
  }
  for (const InsideRoot& in : inside_) {
    const auto root = placed_root_.find(in.root.v);
    const ggml_tensor* r = root != placed_root_.end() ? root->second : made_.at(in.root.v);
    if (r == nullptr || r->data == nullptr)
      return Refused("an intermediate's result is not placed");
    in.t->data = static_cast<char*>(r->data) + in.offset;
  }
  for (const auto& [t, result, read_only_operand] : elided_) {
    if (read_only_operand) {
      // Sources may be views, whose data is refreshed by BindViews only below.
      // Resolve their actual bound root without inventing a new allocation.
      const ggml_tensor* root = result;
      std::uint64_t offset = 0;
      while (root->view_src != nullptr) {
        if (__builtin_add_overflow(offset, static_cast<std::uint64_t>(root->view_offs), &offset))
          return Refused("a fused rope-store operand offset overflows");
        root = root->view_src;
      }
      const auto operand_base =
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(root->data));
      std::uint64_t address = 0;
      if (t->op != GGML_OP_ROPE || t->src[0] != result || operand_base == 0 ||
          offset > ggml_nbytes(root) || ggml_nbytes(result) > ggml_nbytes(root) - offset ||
          ggml_nbytes(t) > ggml_nbytes(result) ||
          __builtin_add_overflow(operand_base, offset, &address))
        return Refused("a fused rope-store operand has no bounded source address");
      TensorArena::Bind(t, address);
      continue;
    }
    const ggml_tensor* root = result;
    while (root->view_src != nullptr) root = root->view_src;
    if (state_tensors_.contains(root) || weight_tensors_.contains(root) || root->data == nullptr) {
      return Refused("a fused node's intermediates have no activation to stand in");
    }
    t->data = result->data;
  }
  // CommitSave may need a contiguous copy of a strided source. The planner
  // does not own this synthetic GGML descriptor, so place each exact CONT
  // result in a checked tail after the current activation placement. Bind is
  // called for provisional and finalized layouts; always rebuild from the
  // fresh extent instead of accumulating offsets.
  std::uint64_t save_cursor = placement_.extent;
  const auto align_save = [](std::uint64_t value) -> std::optional<std::uint64_t> {
    if (value > UINT64_MAX - 255) return {};
    return (value + 255) & ~std::uint64_t{255};
  };
  for (auto& save : out_.saves) {
    save.scratch_offset = 0;
    save.scratch_bytes = 0;
    if (!save.source.valid() || save.source.v >= made_.size() || !save.packed)
      return Refused("a saved source lost its actual packed descriptor");
    const auto* source = made_.at(save.source.v);
    if (!source) return Refused("a saved source descriptor was not made");
    if (save.packed == source) continue;
    if (save.packed->op != GGML_OP_CONT || save.packed->src[0] != source ||
        save.packed->view_src != nullptr)
      return Refused("a saved nonpacked source changed its exact CONT copy");
    const auto offset = align_save(save_cursor);
    const auto size = static_cast<std::uint64_t>(ggml_nbytes(save.packed));
    const auto allocation = align_save(size);
    std::uint64_t end = 0;
    std::uint64_t address = 0;
    if (!offset || !allocation || *allocation == 0 ||
        __builtin_add_overflow(*offset, *allocation, &end) ||
        __builtin_add_overflow(base, *offset, &address) ||
        __builtin_add_overflow(address, size, &address))
      return Refused("a saved CONT activation-tail extent overflows");
    if (!stand_in && end > addresses.activation_bytes)
      return Refused("a saved CONT copy exceeds the paid activation region");
    TensorArena::Bind(save.packed, base + *offset);
    save.scratch_offset = *offset;
    save.scratch_bytes = size;
    save_cursor = end;
  }
  save_aux_extent_ = save_cursor;
  BindViews(out_.nodes);
  if (!stand_in) {
    // What the caller binds (weights and their parts, state, saves) never
    // shares the activations this binding writes. EmitSchedule chose its
    // recipes and fusions on the provisional binding, whose activations sit
    // at kDistinct, apart from every caller address: those aliasing
    // decisions hold physically only while the two stay disjoint here.
    const std::uint64_t begin = addresses.activations;
    std::uint64_t end = 0;
    if (__builtin_add_overflow(begin, save_aux_extent_, &end))
      return Refused("the activation region overflows");
    const auto apart = [&](const ggml_tensor* t) {
      const auto at = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
      std::uint64_t last = 0;
      return !__builtin_add_overflow(at, static_cast<std::uint64_t>(ggml_nbytes(t)), &last) &&
             (last <= begin || at >= end);
    };
    for (const auto& [t, w] : weight_leaves_)
      if (!apart(t)) return Refused("a weight overlapping the activation region");
    for (const auto& [t, w, role] : part_leaves_)
      if (!apart(t)) return Refused("a weight's part overlapping the activation region");
    for (const auto& [t, s] : state_leaves_)
      if (!apart(t)) return Refused("a state tensor overlapping the activation region");
    for (const auto& [t, s] : save_leaves_)
      if (!apart(t)) return Refused("a verify's save overlapping the activation region");
    for (const auto& [t, input] : external_)
      if (!apart(t)) return Refused("a commit's saved rows overlapping the activation region");
    for (const auto& fact : plan_.root_alignments) {
      if (!fact.root.valid() || fact.root.v >= made_.size() || fact.alignment == 0 ||
          (fact.alignment & (fact.alignment - 1)) != 0)
        return Refused("a planned root alignment is malformed");
      const auto* tensor = made_.at(fact.root.v);
      if (tensor == nullptr && !needed_.at(p_.producer(fact.root).v)) continue;
      if (tensor != nullptr && tensor->data == nullptr &&
          LlmpOpOf(tensor) == LlmpOp::kDecisionMask &&
          (decision_elided_masks_.contains(tensor) || (provisional && [&] {
             for (std::size_t tid = 0; tid < decision_elided_tensors_.size() && tid < made_.size();
                  ++tid) {
               if (decision_elided_tensors_[tid] && made_[tid] == tensor) return true;
             }
             return false;
           }()))) {
        continue;
      }
      if (tensor == nullptr || tensor->data == nullptr ||
          reinterpret_cast<std::uintptr_t>(tensor->data) % fact.alignment != 0)
        return Refused(std::format(
            "a bound root breaks its physical alignment promise (root={}, op={}, data={}, "
            "align={})",
            fact.root.v, tensor ? ggml_op_desc(tensor) : "null",
            tensor ? reinterpret_cast<std::uintptr_t>(tensor->data) : 0, fact.alignment));
    }
  }
  const auto is_elided_decision = [&](const ggml_tensor* t) {
    if (t == nullptr || t->data != nullptr || LlmpOpOf(t) != LlmpOp::kDecisionMask) return false;
    if (decision_elided_masks_.contains(t)) return true;
    if (provisional) {
      for (std::size_t tid = 0; tid < decision_elided_tensors_.size() && tid < made_.size();
           ++tid) {
        if (decision_elided_tensors_[tid] && made_[tid] == t) return true;
      }
    }
    return false;
  };
  for (const ggml_tensor* t : out_.nodes) {
    if (t->data == nullptr) {
      if (is_elided_decision(t)) {
        continue;
      }
      return Refused(std::format("{} {} ({}) [{}, {}, {}, {}] is not bound", ggml_op_desc(t),
                                 ggml_get_name(t),
                                 t->op == GGML_OP_CUSTOM ? static_cast<int>(LlmpOpOf(t)) : -1,
                                 t->ne[0], t->ne[1], t->ne[2], t->ne[3]));
    }
  }
  return {};
}

// Scope validation happens before descriptors or plans are made. The proof
// covers the original graph; an arbitrary StepPlan is not itself a proof.
// The selected rows' basis is a computed input contract, not a dimension
// heuristic. Only a final, unprepared HC corridor with one selected row per
// owner may inherit scalar-column arithmetic when the input wave is multirow.
std::expected<void, KernelFailure> Lowering::CheckSelectedHc() {
  if (!in_.token) return {};
  if (!plan_.owner_rows_policy_enabled || plan_.owner_row_invariant ||
      in_.token->shape.segments.size() < 2)
    return {};
  struct GraphCheck {
    const ir::Graph& graph;
    std::vector<std::uint8_t> written;
    explicit GraphCheck(const ir::Graph& g) : graph(g), written(g.tensor_count(), 0) {
      for (const auto& n : g.nodes()) {
        ir::ForEachWrite(g, n, [&](TensorId r) { written[r.v] = 1; });
      }
    }
    bool Clean(TensorId t) const {
      return t.valid() && t.v < graph.tensor_count() && written[graph.root(t).v] == 0;
    }
    const ir::Node* At(TensorId t, ir::OpKey key, std::size_t sources) const {
      if (!Clean(t)) return nullptr;
      const auto& n = graph.node(graph.producer(t));
      if (n.key != key || n.nsrc != sources || n.nout != 1 || n.out[0] != t) return nullptr;
      for (std::size_t i = 0; i < sources; ++i)
        if (!Clean(n.src[i])) return nullptr;
      return &n;
    }
    const ir::Node* Prim(TensorId t, Op op, std::size_t sources) const {
      return At(t, ir::Primitive(op), sources);
    }
    bool Dense(TensorId t, Encoding encoding, format::Shape shape) const {
      return Clean(t) && graph.tensor(t).format.encoding == encoding &&
             graph.tensor(t).format.layout == format::Layout::kDense &&
             graph.tensor(t).shape().ne == shape.ne && ir::IsContiguous(graph.tensor(t));
    }
    const ir::Node* WholeReshape(TensorId t) const {
      const auto* n = Prim(t, Op::kReshape, 1);
      if (!n) return nullptr;
      const auto& x = graph.tensor(n->src[0]);
      const auto& y = graph.tensor(t);
      return x.format.encoding == y.format.encoding && ir::IsContiguous(x) && ir::IsContiguous(y) &&
                     graph.root(n->src[0]) == graph.root(t) && x.view_offset == y.view_offset
                 ? n
                 : nullptr;
    }
  };
  static_assert(sizeof(GraphCheck) <= 40);
  const GraphCheck original(g_);
  const GraphCheck planned(p_);
  const auto mapped = [&](TensorId t) -> TensorId {
    return t.valid() && t.v < plan_.tensors.size() ? plan_.tensors[t.v] : TensorId{};
  };
  const auto same_leaf = [&](TensorId a, TensorId b, Op op) {
    if (mapped(a) != b || !original.Prim(a, op, 0) || !planned.Prim(b, op, 0)) return false;
    const auto& x = g_.tensor(a);
    const auto& y = p_.tensor(b);
    return !x.is_view() && !y.is_view() && x.format == y.format && x.nb == y.nb &&
           x.binding == y.binding && x.segment == y.segment;
  };
  const auto weight = [&](TensorId a, TensorId b) {
    if (!same_leaf(a, b, Op::kWeight)) return false;
    const auto* ref = std::get_if<ir::WeightRef>(&g_.tensor(a).binding);
    if (!ref) return false;
    const co::StepWeight* found = nullptr;
    for (const auto& w : in_.io.weights) {
      if (w.tensor != a) continue;
      if (found || w.ref != *ref || w.parts.size() != 1 ||
          w.parts[0].second != format::PartRole::kData)
        return false;
      found = &w;
    }
    return found != nullptr;
  };
  // A norm weight the component derived from its weight alone (components/
  // defs.h F32Parameters: an F32 conversion, a zero-centered norm's 1 + w)
  // is the same derived tensor in both graphs; its weight, the bound leaf
  // the proof keeps, is the original's.
  const auto parameter_root = [&](TensorId a, TensorId b) -> std::optional<TensorId> {
    if (weight(a, b)) return a;
    if (mapped(a) != b) return std::nullopt;
    TensorId leaf = a;
    for (int depth = 0; depth < 4 && original.Prim(leaf, Op::kWeight, 0) == nullptr; ++depth) {
      const auto& n = g_.node(g_.producer(leaf));
      if (n.nsrc != 1 || n.nout != 1 ||
          (n.key != ir::Primitive(Op::kConvert) && n.key != ir::Primitive(Op::kScale) &&
           n.key != ir::Primitive(Op::kUnary)) ||
          !original.Clean(n.src[0]))
        return std::nullopt;
      leaf = n.src[0];
    }
    return weight(leaf, mapped(leaf)) ? std::optional(leaf) : std::nullopt;
  };
  // At most one selected final corridor. This bound avoids unbounded walks
  // through overlapping fold chains in caller-rebuilt valid IR.
  const ir::Node* fold = nullptr;
  const ir::Node* prep = nullptr;
  const ir::Node* selected = nullptr;
  const ir::Node* gather = nullptr;
  for (const auto& n : p_.nodes()) {
    if (n.key != ir::Fused(FusedKind::kHcFold) || n.nsrc != 2 || n.nout != 1) continue;
    const auto& candidate_prep = p_.node(p_.producer(n.src[0]));
    if (candidate_prep.key != ir::Fused(FusedKind::kHcPrep) || candidate_prep.nsrc != 5 ||
        candidate_prep.nout != 1)
      continue;
    const auto& reshape = p_.node(p_.producer(candidate_prep.src[0]));
    if (reshape.key != ir::Primitive(Op::kReshape) || reshape.nsrc != 1) continue;
    const auto& rows = p_.node(p_.producer(reshape.src[0]));
    if (rows.key != ir::Primitive(Op::kGetRows) || rows.nsrc != 2) continue;
    if (fold) return Refused("selected HC: multiple selected corridors");
    fold = &n;
    prep = &candidate_prep;
    selected = &reshape;
    gather = &rows;
  }
  if (!fold) return {};
  const auto count = in_.token->shape.segments.size();
  std::uint64_t rows = 0;
  std::uint64_t outputs = 0;
  bool one_per_owner = true;
  std::array<bool, 256> slots{};
  for (const auto& s : in_.token->shape.segments) {
    if (s.rows == 0 || s.outputs > s.rows || slots[s.slot])
      return Refused("selected HC: invalid or duplicate selected owner");
    slots[s.slot] = true;
    if (__builtin_add_overflow(rows, s.rows, &rows) ||
        __builtin_add_overflow(outputs, s.outputs, &outputs))
      return Refused("selected HC: selected row count overflow");
    one_per_owner = one_per_owner && s.outputs == 1;
  }
  const auto hp = prep->Params<ir::HcNormPostParams>();
  const auto fp = fold->Params<ir::HcFoldParams>();
  const auto& streams = p_.tensor(selected->out[0]);
  const auto width = streams.ne(0);
  const auto hc = streams.ne(1);
  std::uint64_t hw = 0;
  if (__builtin_mul_overflow(width, hc, &hw)) return Refused("selected HC: stream width overflow");
  if (prep->src[2].valid() || prep->src[3].valid() || prep->src[4].valid() ||
      !planned.WholeReshape(selected->out[0]) || !planned.Prim(gather->out[0], Op::kGetRows, 2) ||
      !planned.Clean(prep->src[1]) || hc < 2 || hp.streams != hc || fp.streams != hc ||
      fp.prepared || fp.rounded ||
      fold->params != ir::ToBytes(ir::HcFoldParams{.streams = fp.streams}) ||
      !planned.Clean(fold->out[0]) ||
      !planned.Dense(selected->out[0], Encoding::kF32, ir::ShapeOf({width, hc, outputs})) ||
      !planned.Dense(gather->src[0], Encoding::kF32, ir::ShapeOf({hw, rows})) ||
      !planned.Dense(gather->out[0], Encoding::kF32, ir::ShapeOf({hw, outputs})) ||
      !planned.Dense(gather->src[1], Encoding::kI32, ir::ShapeOf({outputs})) ||
      (!planned.Dense(prep->out[0], Encoding::kBF16, ir::ShapeOf({hw, outputs})) &&
       !planned.Dense(prep->out[0], Encoding::kF16, ir::ShapeOf({hw, outputs}))))
    return Refused("selected HC: selected layout or preparation differs");
  const co::StepInput* indices = nullptr;
  for (const auto& input : in_.token->step.inputs) {
    if (input.kind != co::InputKind::kOutputRows) continue;
    if (indices || mapped(input.tensor) != gather->src[1] ||
        !same_leaf(input.tensor, gather->src[1], Op::kInput) ||
        input.segment != ir::kJoinedSegment || input.cells != co::CellKey{} || input.read != 0 ||
        input.sections != 1 || input.component != 0 || input.layer != 0 || input.ratio != 0 ||
        input.overlap || input.ring != 0 || input.visible_capacity != 0)
      return Refused("selected HC: noncanonical output-row staging");
    indices = &input;
  }
  if (!indices) return Refused("selected HC: missing typed output-row authority");
  if (std::ranges::count(in_.token->step.inputs, indices->tensor, &co::StepInput::tensor) != 1)
    return Refused("selected HC: ambiguous typed input binding");
  // Authenticate the original gather as well as the rewritten descriptors
  // before classifying a valid multi-output wave as an ordinary HC recipe.
  const ir::Node* original_gather = nullptr;
  const ir::Node* original_selected = nullptr;
  for (const auto& n : g_.nodes()) {
    if (n.key == ir::Primitive(Op::kGetRows) && n.nout == 1 && mapped(n.out[0]) == gather->out[0]) {
      if (original_gather) return Refused("selected HC: ambiguous original gather");
      original_gather = original.Prim(n.out[0], Op::kGetRows, 2);
      if (!original_gather) return Refused("selected HC: changed original gather");
    }
    if (n.key == ir::Primitive(Op::kReshape) && n.nout == 1 &&
        mapped(n.out[0]) == selected->out[0]) {
      if (original_selected) return Refused("selected HC: ambiguous original selection");
      original_selected = original.WholeReshape(n.out[0]);
      if (!original_selected) return Refused("selected HC: changed original selection");
    }
  }
  if (!original_gather || !original_selected ||
      original_selected->src[0] != original_gather->out[0] ||
      original_gather->src[1] != indices->tensor ||
      mapped(original_gather->src[0]) != gather->src[0] ||
      original_gather->params != gather->params ||
      !original.Dense(original_gather->src[0], Encoding::kF32, ir::ShapeOf({hw, rows})) ||
      !original.Dense(original_gather->out[0], Encoding::kF32, ir::ShapeOf({hw, outputs})) ||
      !original.Dense(original_selected->out[0], Encoding::kF32, ir::ShapeOf({width, hc, outputs})))
    return Refused("selected HC: original selected layout differs");
  // A valid verify wave may request several output rows per owner. It keeps
  // the existing ordinary recipe; it cannot acquire the protected pair proof.
  if (!one_per_owner) return {};
  if (count > static_cast<std::size_t>(kGemvBf16Columns))
    return Refused("selected HC: selected owners exceed vector columns");
  // Reconstruct the planned pair only through actual dependency edges.
  const auto* high = planned.Prim(fold->src[1], Op::kMatMul, 2);
  const auto* activation =
      high ? planned.At(high->src[1], ir::Fused(FusedKind::kScaledUnary), 1) : nullptr;
  const auto* low = activation ? planned.Prim(activation->src[0], Op::kMatMul, 2) : nullptr;
  if (!low || low->src[1] != prep->out[0] || low->params != ir::ToBytes(ir::ProductParams{}) ||
      high->params != low->params ||
      activation->params !=
          ir::ToBytes(ir::ScaledUnaryParams{.scale = 1.0F / static_cast<float>(hc)}))
    return Refused("selected HC: changed planned product corridor");
  const auto rank = p_.tensor(low->out[0]).ne(0);
  const Encoding hc_enc = p_.tensor(low->src[0]).format.encoding;
  if ((hc_enc != Encoding::kBF16 && hc_enc != Encoding::kF16) ||
      p_.tensor(prep->out[0]).format.encoding != hc_enc ||
      !planned.Dense(low->src[0], hc_enc, ir::ShapeOf({hw, rank})) ||
      !planned.Dense(low->out[0], Encoding::kF32, ir::ShapeOf({rank, count})) ||
      !planned.Dense(activation->out[0], hc_enc, ir::ShapeOf({rank, count})) ||
      !planned.Dense(high->src[0], hc_enc, ir::ShapeOf({rank, hw})) ||
      !planned.Dense(high->out[0], hc_enc, ir::ShapeOf({hw, count})) || hw % 8 != 0 ||
      !GemvBf16VectorExtents(hw, count) || !GemvBf16VectorExtents(rank, count))
    return Refused("selected HC: protected vector geometry is unsupported");
  // The rewrite elides original low/high results. Pair by the surviving
  // terminal output, never by Plan.from (all fused nodes may share an anchor).
  TensorId terminal{};
  for (std::uint32_t i = 0; i < g_.tensor_count(); ++i) {
    if (mapped(TensorId{i}) != fold->out[0]) continue;
    if (terminal.valid()) return Refused("selected HC: ambiguous original terminal");
    terminal = TensorId{i};
  }
  const auto* scale = original.Prim(terminal, Op::kScale, 1);
  if (!scale ||
      scale->params != ir::ToBytes(ir::ScaleParams{.scale = 1.0F / static_cast<float>(hc)}))
    return Refused("selected HC: original terminal differs");
  TensorId acc = scale->src[0];
  TensorId gated{};
  for (std::uint64_t h = hc; h-- > 0;) {
    const auto* combine = original.Prim(acc, h == 0 ? Op::kCont : Op::kAdd, h == 0 ? 1 : 2);
    const auto* view =
        combine ? original.Prim(combine->src[h == 0 ? 0 : 1], Op::kView, 1) : nullptr;
    if (!view || (gated.valid() && gated != view->src[0]))
      return Refused("selected HC: original ordered fold differs");
    gated = view->src[0];
    const auto& vd = g_.tensor(view->out[0]);
    const auto& gd = g_.tensor(gated);
    if (vd.shape().ne != ir::ShapeOf({width, count}).ne ||
        vd.view_offset != gd.view_offset + (h * gd.nb[1]) || vd.nb[0] != gd.nb[0] ||
        vd.nb[1] != gd.nb[2])
      return Refused("selected HC: original fold view differs");
    acc = combine->src[0];
  }
  const auto* shaped = original.WholeReshape(gated);
  const auto* mul = shaped ? original.Prim(shaped->src[0], Op::kMul, 2) : nullptr;
  const auto* sigmoid = mul ? original.Prim(mul->src[1], Op::kUnary, 1) : nullptr;
  const auto* old_high = sigmoid ? original.Prim(sigmoid->src[0], Op::kMatMul, 2) : nullptr;
  const auto* silu = old_high ? original.Prim(old_high->src[1], Op::kUnary, 1) : nullptr;
  const auto* downscale = silu ? original.Prim(silu->src[0], Op::kScale, 1) : nullptr;
  const auto* old_low = downscale ? original.Prim(downscale->src[0], Op::kMatMul, 2) : nullptr;
  const auto* normmul = old_low ? original.Prim(old_low->src[1], Op::kMul, 2) : nullptr;
  const auto* flat = normmul ? original.WholeReshape(normmul->src[0]) : nullptr;
  const auto* norm = flat ? original.Prim(flat->src[0], Op::kRmsNorm, 1) : nullptr;
  const auto* old_selected = norm ? original.WholeReshape(norm->src[0]) : nullptr;
  const auto* old_gather =
      old_selected ? original.Prim(old_selected->src[0], Op::kGetRows, 2) : nullptr;
  if (!old_gather || mapped(norm->src[0]) != selected->out[0] ||
      old_gather->src[1] != indices->tensor || mapped(old_gather->src[0]) != gather->src[0] ||
      old_gather->params != gather->params ||
      !original.Dense(norm->src[0], Encoding::kF32, ir::ShapeOf({width, hc, count})) ||
      !original.Dense(gated, Encoding::kF32, ir::ShapeOf({width, hc, count})) ||
      !original.Dense(normmul->out[0], Encoding::kF32, ir::ShapeOf({hw, count})) ||
      !original.Dense(flat->out[0], Encoding::kF32, ir::ShapeOf({hw, count})) ||
      mul->src[0] != normmul->out[0] || old_low->params != low->params ||
      old_high->params != high->params ||
      norm->params != ir::ToBytes(ir::NormParams{.eps = hp.eps}) ||
      downscale->params != scale->params ||
      silu->params != ir::ToBytes(ir::UnaryParams{.fn = ir::UnaryFn::kSilu}) ||
      sigmoid->params != ir::ToBytes(ir::UnaryParams{.fn = ir::UnaryFn::kSigmoid}))
    return Refused("selected HC: original corridor or resource mapping differs");
  const auto norm_root = parameter_root(normmul->src[1], prep->src[1]);
  if (!norm_root || !weight(old_low->src[0], low->src[0]) ||
      !weight(old_high->src[0], high->src[0]))
    return Refused("selected HC: original corridor or resource mapping differs");
  selected_hc_ = SelectedHc{.rows = indices->tensor,
                            .norm = *norm_root,
                            .down = old_low->src[0],
                            .up = old_high->src[0],
                            .low = p_.producer(low->out[0]),
                            .high = p_.producer(high->out[0])};
  return {};
}

std::expected<void, KernelFailure> Lowering::BindSelectedHc() {
  if (!selected_hc_) return {};
  const auto& proof = *selected_hc_;
  const auto mapped_tensor = [&](TensorId t) { return made_.at(plan_.tensors.at(t.v).v); };
  const auto* rows = mapped_tensor(proof.rows);
  std::size_t matched = 0;
  for (const auto& [tensor, slot] : input_leaves_) {
    if (tensor != rows) continue;
    ++matched;
    if (slot.tensor != proof.rows || slot.kind != InputKind::kOutputRows ||
        slot.segment != ir::kJoinedSegment)
      return Refused("selected HC: actual output-row input slot differs");
  }
  if (matched != 1 || rows->op != GGML_OP_NONE || rows->view_src != nullptr)
    return Refused("selected HC: actual computed input is missing");
  for (const TensorId t : {proof.norm, proof.down, proof.up}) {
    const auto* bound = mapped_tensor(t);
    std::size_t bindings = 0;
    for (const auto& [leaf, weight] : weight_leaves_) {
      if (leaf != bound) continue;
      ++bindings;
      if (weight->tensor != t || weight->ref != std::get<ir::WeightRef>(g_.tensor(t).binding))
        return Refused("selected HC: actual original weight binding differs");
    }
    if (bindings != 1 || bound->op != GGML_OP_NONE || bound->view_src != nullptr)
      return Refused("selected HC: original weight is not a bound leaf");
    if (auto matches = Matches(g_.tensor(t), bound, "selected HC original weight"); !matches)
      return matches;
  }
  for (const NodeId id : {proof.low, proof.high}) {
    const auto& n = p_.node(id);
    const auto* bound = made_.at(n.out[0].v);
    if (bound == nullptr || bound->src[0] != made_.at(n.src[0].v) ||
        bound->src[1] != made_.at(n.src[1].v) || !GemvBf16Wide(bound) || !UsesGemvBf16Vector(bound))
      return Refused("selected HC: bound protected product lost its vector recipe");
    if (auto checked = CheckGemmBf16(bound); !checked) return checked;
    for (const TensorId t : {n.src[0], n.src[1], n.out[0]})
      if (auto match = Matches(p_.tensor(t), made_.at(t.v), "selected HC operand"); !match)
        return match;
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::CheckSelectedHcRecipe(const GraphPlan& graph) const {
  if (!selected_hc_) return {};
  for (const NodeId id : {selected_hc_->low, selected_hc_->high}) {
    const auto* node = made_.at(p_.node(id).out[0].v);
    std::size_t seen = 0;
    for (const auto& step : graph.steps) {
      if (!std::ranges::contains(step.nodes, node)) continue;
      if (++seen != 1 || step.nodes.size() != 1 ||
          (step.implementation != kGemmBf16Name && step.implementation != kGemvBf16InvariantName) ||
          step.operation != llmp::ir::Primitive(llmp::ir::Op::kMatMul) || !GemvBf16Wide(node) ||
          !UsesGemvBf16Vector(node))
        return Refused("selected HC: actual protected recipe differs");
    }
    if (seen != 1) return Refused("selected HC: actual plan omits a protected product");
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::CheckOwnerProducts() {
  if (!in_.token) {
    if (!plan_.owner_products.empty() || plan_.owner_digest != base::Sha256Digest{})
      return Refused("owner-product proof requires token metadata");
    return {};
  }
  const auto& requests = in_.token->step.owner_products;
  if (requests.empty()) {
    if (!plan_.owner_products.empty() || plan_.owner_digest != base::Sha256Digest{})
      return Refused("owner products: scopes without a proof");
    return {};
  }
  if (plan_.tensors.size() != g_.tensor_count() || in_.token->shape.segments.empty() ||
      in_.token->shape.segments.size() > co::kMaxSegments)
    return Refused("owner products: proof, shape or original graph differs");
  const auto mapped = [&](TensorId t) {
    return t.valid() && t.v < plan_.tensors.size() ? plan_.tensors[t.v] : TensorId{};
  };
  const auto valid = [&](TensorId t) { return t.valid() && t.v < p_.tensor_count(); };
  std::vector<co::SegmentRows> segments;
  std::uint64_t first = 0;
  for (const auto& s : in_.token->shape.segments) {
    if (first > std::numeric_limits<std::uint32_t>::max())
      return Refused("owner products: row partition overflow");
    segments.push_back({.slot = s.slot,
                        .first_row = static_cast<std::uint32_t>(first),
                        .rows = s.rows,
                        .outputs = s.outputs});
    first += s.rows;
  }
  auto repeated = planner::ProveOwnerProducts(g_, in_.token->step.inputs, segments, requests);
  if (!repeated || repeated->digest() != plan_.owner_digest ||
      repeated->graph_digest() != planner::OwnerGraphIdentity(g_))
    return Refused("owner products: typed inputs or owner partition differ");
  owner_proof_ = std::move(*repeated);
  const auto products = owner_proof_.products();

  using OwnerKey = std::pair<std::uint32_t, std::uint8_t>;
  std::map<OwnerKey, const planner::OwnerProductScope*> scopes;
  std::set<TensorId> results;
  for (const auto& scope : plan_.owner_products) {
    if (!valid(scope.result) || !results.insert(scope.result).second ||
        !scopes.emplace(OwnerKey{scope.primitive.v, scope.segment}, &scope).second)
      return Refused("owner products: duplicate or invalid scope");
  }
  std::vector<bool> dependency(g_.tensor_count(), false);
  std::vector<const co::StepWeight*> weights(g_.tensor_count());
  std::vector<bool> duplicate_weights(g_.tensor_count(), false);
  for (const auto& w : in_.io.weights) {
    if (!w.tensor.valid() || w.tensor.v >= weights.size()) continue;
    if (weights[w.tensor.v] != nullptr) duplicate_weights[w.tensor.v] = true;
    weights[w.tensor.v] = &w;
  }
  std::size_t covered = 0;
  for (const auto& product : products) {
    dependency[product.input.v] = true;
    dependency[product.weight.v] = true;
    if (!valid(mapped(product.input)) || !valid(mapped(product.weight)) ||
        !valid(mapped(product.output)))
      return Refused("owner products: an original operand is unmapped");
    const auto& original = g_.node(product.node);
    const auto pp = original.Params<ir::ProductParams>();
    if (pp.reserved != std::array<std::uint8_t, 2>{})
      return Refused("owner products: unsupported product parameters");
    std::vector<TensorId> ordered;
    for (const auto& owner : product.owners) {
      const auto at = scopes.find({product.node.v, owner.segment});
      if (at == scopes.end()) return Refused("owner products: missing owner scope");
      const auto& scope = *at->second;
      if (scope.slot != owner.slot || scope.columns != owner.columns || owner.columns > 16 ||
          owner.columns == 0)
        return Refused("owner products: scope differs from the proved owner");
      const auto& n = p_.node(p_.producer(scope.result));
      if (n.key != ir::Primitive(Op::kMatMul) || n.nout != 1 || n.nsrc != 2 ||
          n.params != original.params || n.src[0] != mapped(product.weight))
        return Refused("owner products: product or original weight changed");
      const auto& input = p_.tensor(n.src[1]);
      const auto& original_input = g_.tensor(product.input);
      auto shape = original_input.shape();
      shape.ne[1] = owner.columns;
      if (input.format.encoding != Encoding::kF32 || input.shape().ne != shape.ne ||
          input.nb != original_input.nb)
        return Refused("owner products: owner operand shape, encoding or strides changed");
      if (product.owners.size() == 1) {
        if (n.src[1] != mapped(product.input))
          return Refused("owner products: singleton input changed");
      } else {
        const auto& view = p_.node(p_.producer(n.src[1]));
        const auto& source = p_.tensor(mapped(product.input));
        if (view.key != ir::Primitive(Op::kView) || view.src[0] != mapped(product.input) ||
            input.view_of != p_.root(mapped(product.input)) ||
            input.view_offset != source.view_offset + owner.byte_offset)
          return Refused("owner products: owner view does not select original columns");
      }
      const auto& output = p_.tensor(scope.result);
      auto output_shape = g_.tensor(product.output).shape();
      output_shape.ne[1] = owner.columns;
      if (output.format.encoding != Encoding::kF32 || output.shape().ne != output_shape.ne ||
          output.is_view() || !ir::IsContiguous(output) ||
          output.segment !=
              (product.owners.size() == 1 ? g_.tensor(product.output).segment : owner.segment) ||
          n.batch != (product.owners.size() == 1 ? original.batch : ir::Batch::kPerOwner))
        return Refused("owner products: product output changed");
      owner_products_.push_back({.original = &product, .owner = &owner, .result = scope.result});
      ordered.push_back(scope.result);
      ++covered;
    }
    auto result = mapped(product.output);
    for (std::size_t i = ordered.size(); i > 1; --i) {
      const auto& concat = p_.node(p_.producer(result));
      if (concat.key != ir::Primitive(Op::kConcat) || concat.Params<ir::ConcatParams>().dim != 1 ||
          concat.src[1] != ordered[i - 1])
        return Refused("owner products: output owner order changed");
      results.insert(result);
      result = concat.src[0];
    }
    if (result != ordered.front()) return Refused("owner products: output owner coverage changed");
  }
  if (covered != scopes.size()) return Refused("owner products: an unrequested scope");

  // This first bounded audit accepts unchanged primitive preparation only.
  // It does not infer arithmetic equivalence for a rewritten/fused norm.
  // Mark dependencies backwards and check forwards: no recursive walk.
  for (std::size_t i = g_.nodes().size(); i > 0; --i) {
    const auto& n = g_.nodes()[i - 1];
    if (!std::ranges::any_of(n.outputs(), [&](TensorId t) { return dependency[t.v]; })) continue;
    for (auto t : n.sources())
      if (t.valid()) dependency[t.v] = true;
  }
  std::vector<bool> written(p_.tensor_count(), false);
  for (const auto& n : p_.nodes()) {
    if (n.key == ir::Primitive(Op::kView) || n.key == ir::Primitive(Op::kReshape) ||
        n.key == ir::Primitive(Op::kPermute))
      continue;
    for (auto t : n.outputs())
      if (p_.tensor(t).is_view()) written[p_.root(t).v] = true;
  }
  // The authenticated product must remain the value its consumer sees.
  // A store through any alias can otherwise alter a product (including a
  // singleton) or an intermediate/final concat without changing its edges.
  for (auto t : results)
    if (written[p_.root(t).v])
      return Refused("owner products: overwritten product or concat output");
  for (std::uint32_t i = 0; i < g_.tensor_count(); ++i) {
    if (!dependency[i]) continue;
    const TensorId t{i};
    const TensorId m = mapped(t);
    if (!valid(m) || written[p_.root(m).v])
      return Refused("owner products: unmapped or overwritten preparation");
    const auto& a = g_.tensor(t);
    const auto& b = p_.tensor(m);
    const auto& n = g_.node(g_.producer(t));
    const auto& next = p_.node(p_.producer(m));
    if (a.format != b.format || a.nb != b.nb || a.binding != b.binding || a.role != b.role ||
        a.segment != b.segment || a.view_offset != b.view_offset ||
        (a.is_view() ? mapped(a.view_of) != b.view_of : b.is_view()) || n.key != next.key ||
        n.params != next.params || n.nsrc != next.nsrc || n.nout != 1 || next.nout != 1)
      return Refused("owner products: original preparation or binding changed");
    for (std::size_t s = 0; s < n.nsrc; ++s)
      if (mapped(n.src[s]) != next.src[s])
        return Refused("owner products: original preparation edge changed");
    if (n.key == ir::Primitive(Op::kWeight)) {
      const auto* ref = std::get_if<ir::WeightRef>(&a.binding);
      const auto* w = weights[t.v];
      if (ref == nullptr || w == nullptr || duplicate_weights[t.v] || w->ref != *ref ||
          w->parts.size() != 1 || w->parts[0].second != format::PartRole::kData)
        return Refused("owner products: original weight resource binding changed");
    }
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::BindOwnerProducts() {
  for (const auto& product : owner_products_) {
    const auto& original = *product.original;
    const auto& owner = *product.owner;
    auto* node = made_.at(product.result.v);
    auto* weight = made_.at(plan_.tensors[original.weight.v].v);
    auto* source = made_.at(plan_.tensors[original.input.v].v);
    const auto& n = p_.node(p_.producer(product.result));
    auto* input = made_.at(n.src[1].v);
    if (node == nullptr || weight == nullptr || source == nullptr || input == nullptr ||
        node->op != GGML_OP_MUL_MAT || node->src[0] != weight || node->src[1] != input ||
        weight->op != GGML_OP_NONE || weight->view_src != nullptr || node->view_src != nullptr ||
        input->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        !std::ranges::all_of(node->op_params, [](auto p) { return p == 0; }))
      return Refused("owner products: bound operation/preparation differs");
    if (auto match = Matches(g_.tensor(original.weight), weight, "owner weight"); !match)
      return match;
    if (auto match = Matches(p_.tensor(n.src[1]), input, "owner input"); !match) return match;
    if (auto match = Matches(p_.tensor(product.result), node, "owner output"); !match) return match;
    std::uintptr_t address = 0;
    if (__builtin_add_overflow(reinterpret_cast<std::uintptr_t>(source->data),
                               static_cast<std::uintptr_t>(owner.byte_offset), &address) ||
        reinterpret_cast<std::uintptr_t>(input->data) != address ||
        (original.owners.size() > 1 && input->op != GGML_OP_VIEW))
      return Refused("owner products: bound owner address differs");
    if (auto valid = CheckMulMat(node); !valid) return valid;

    // Descriptor-only expected product, from the authenticated original
    // F32 owner operand, before any joined precision/preparation decision.
    ggml_tensor expected = *node;
    ggml_tensor expected_input = *input;
    ggml_tensor expected_weight = *weight;
    const auto& wd = g_.tensor(original.weight);
    const auto& xd = g_.tensor(original.input);
    for (std::size_t d = 0; d < 4; ++d) {
      expected_weight.ne[d] = static_cast<std::int64_t>(wd.ne(d));
      expected_weight.nb[d] = wd.nb[d];
      expected_input.ne[d] = static_cast<std::int64_t>(d == 1 ? owner.columns : xd.ne(d));
      expected_input.nb[d] = xd.nb[d];
    }
    expected_input.type = GGML_TYPE_F32;
    expected.src[0] = &expected_weight;
    expected.src[1] = &expected_input;
    std::string_view implementation;
    // Preserve explicit policy, including predicates keyed by the real
    // node identity. Only the derived owner override is absent here.
    const bool vector =
        device_.vector_floats || (device_.vector_float_node && device_.vector_float_node(node));
    constexpr std::int64_t kOrdinaryFloatVectorMaxColumns = 8;
    if (device_.row_invariant || (vector && owner.columns <= kOrdinaryFloatVectorMaxColumns &&
                                  CheckMulMatVecFRows(&expected))) {
      if (owner.columns > kRowInvariantColumns)
        return Refused("owner products: explicit row-invariant width unsupported");
      implementation = kMulMatVecFRows;
    } else {
      if (!device_.mul_mat) return Refused("owner products: missing actual device selector");
      const auto path = device_.mul_mat(&expected);
      if (!path) return std::unexpected(path.error());
      switch (*path) {
        case MulMatPath::kVector:
          implementation = kMulMatVector;
          break;
        case MulMatPath::kTensorCore:
          if (auto valid = CheckMulMatF(node); !valid) return valid;
          implementation = kMulMatTensorCore;
          break;
        default:
          return Refused("owner products: unresolved or unsupported concrete recipe");
      }
    }
    if (!owner_recipes_.emplace(node, implementation).second)
      return Refused("owner products: duplicate bound product");
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::CheckOwnerRecipes(const GraphPlan& plan) const {
  std::map<const ggml_tensor*, std::size_t> seen;
  for (const auto& step : plan.steps) {
    for (const auto* node : step.nodes) {
      const auto found = owner_recipes_.find(node);
      if (found == owner_recipes_.end()) continue;
      if (++seen[node] != 1 || step.nodes.size() != 1 ||
          step.operation != llmp::ir::Primitive(llmp::ir::Op::kMatMul) ||
          step.implementation != found->second)
        return Refused(
            "owner products: actual concrete recipe differs from "
            "original owner");
    }
  }
  if (seen.size() != owner_recipes_.size())
    return Refused("owner products: actual plan omits a protected product");
  return {};
}

// NOLINTNEXTLINE(readability-function-size): lowers and fuses planned steps in one pass
std::expected<void, KernelFailure> Lowering::EmitSchedule() {
  // The IR selected the implementation or an explicitly declared group.
  // Resolve only that group's recipe; never scan the graph for another fusion.
  for (const auto t : p_.outputs()) out_.keep.push_back(made_.at(t.v));
  for (const auto t : p_.keep()) out_.keep.push_back(made_.at(t.v));
  if (std::ranges::contains(out_.keep, nullptr)) return Refused("an output was not made");
  const auto& products = plan_.products;
  std::optional<detail::GraphReadIndex> reads;
  if (products.compact_experts && products.pair_glu) {
    const auto index_bytes = detail::GraphReadIndex::ScratchBytes(out_.nodes, out_.keep);
    if (!index_bytes || *index_bytes > options_.index_scratch_limit)
      return Refused("selected recipe reader index exceeds its funded allowance");
    reads.emplace(out_.nodes, out_.keep);
  }
  GraphPlan gp;
  std::vector<std::vector<ggml_tensor*>> wanted(plan_.steps.size());
  for (std::size_t i = 0; i < plan_.steps.size(); ++i)
    for (const auto id : plan_.steps[i].nodes) {
      const auto& nodes = launched_.at(id.v);
      wanted[i].insert(wanted[i].end(), nodes.begin(), nodes.end());
    }
  std::vector<std::size_t> step_gp_first(plan_.steps.size(), 0);
  std::vector<std::size_t> step_gp_last(plan_.steps.size(), 0);
  std::vector<bool> consumed(plan_.steps.size(), false);
  std::vector<bool> launches_nothing(plan_.steps.size(), false);
  physical_no_launch_.assign(p_.nodes().size(), false);
  for (std::size_t i = 0; i < wanted.size(); ++i) {
    if (!wanted[i].empty()) continue;
    physical_steps_.push_back(plan_.steps[i]);
    for (const auto id : plan_.steps[i].nodes) physical_no_launch_[id.v] = true;
  }
  const auto physical_prefix = physical_steps_.size();
  const auto storage = [](const ggml_tensor* t) {
    while (t && t->view_src) t = t->view_src;
    return t;
  };
  struct DenseIndex {
    std::unordered_map<const ggml_tensor*, std::size_t> position;
    std::unordered_map<const ggml_tensor*, std::vector<std::size_t>> single;
  };
  std::optional<DenseIndex> dense_index;
  const auto same_group = [&](std::size_t i, std::string_view group, std::uint8_t lane) {
    return i < plan_.steps.size() && !consumed[i] && plan_.steps[i].group == group &&
           plan_.steps[i].lane == lane && wanted[i].size() == 1;
  };
  const auto emit =
      [&](std::string_view name, std::vector<ggml_tensor*> nodes,
          std::span<const std::size_t> origins) -> std::expected<void, KernelFailure> {
    const auto at = registry_.Find(name);
    if (!at) return Refused(std::format("selected recipe names absent implementation {}", name));
    const auto recipes = RecipeDeclarations();
    const auto recipe = std::ranges::find(recipes, name, &RecipeDeclaration::name);
    if (recipe == recipes.end()) {
      // A selected source owns its declaration, physical operands and bound
      // call. Authenticate the exact call already lowered by that source;
      // never infer permission from a name or fabricate a GGML declaration.
      const auto selected = nodes.size() == 1
                                ? std::ranges::find(out_.selected, nodes[0], &SelectedNode::tensor)
                                : out_.selected.end();
      if (!options_.selected_source || selected == out_.selected.end() ||
          selected->implementation != &registry_.at(*at) || !selected->call ||
          selected->call->owner() != options_.selected_source ||
          !options_.selected_source->Owns(name))
        return Refused(
            std::format("selected recipe {} has no owned concrete launch declaration", name));
    } else {
      const auto* capability = CapabilityOf(name);
      if (registry_.at(*at).operation != (capability ? capability->op : recipe->operation) ||
          (recipe->arity != 0 && recipe->arity != nodes.size()))
        return Refused(
            std::format("selected recipe {} violates its key or ordered node arity", name));
    }
    const auto lane = origins.empty() ? std::uint8_t{0} : plan_.steps[origins.front()].lane;
    const auto index = gp.steps.size();
    for (const auto i : origins) {
      if (plan_.steps[i].lane != lane) return Refused("one recipe crosses immutable lanes");
      if (!consumed[i]) step_gp_first[i] = index;
      consumed[i] = true;
      step_gp_last[i] = index;
    }
    gp.steps.push_back({.operation = registry_.at(*at).operation,
                        .implementation = registry_.at(*at).name,
                        .nodes = std::move(nodes),
                        .lane = lane});
    planner::Selected placed{.lane = lane};
    for (const auto i : origins)
      placed.nodes.insert(placed.nodes.end(), plan_.steps[i].nodes.begin(),
                          plan_.steps[i].nodes.end());
    physical_steps_.push_back(std::move(placed));
    return {};
  };
  const auto product = [&](ggml_tensor* node) -> std::expected<std::string_view, KernelFailure> {
    if (const auto own = owner_recipes_.find(node); own != owner_recipes_.end()) return own->second;
    if (node->op == GGML_OP_MUL_MAT && node->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD)
      return kMulMatHadamard;
    if (device_.row_invariant || plan_.owner_row_invariant) {
      if (node->op == GGML_OP_MUL_MAT_ID) {
        if (device_.row_invariant && node->ne[2] > kRowInvariantColumns)
          return Refused("a row-invariant plan takes expert products of at most 32 tokens");
        return kMulMatIdVecQRows;
      }
      if (device_.row_invariant &&
          (node->src[1] == nullptr || node->src[1]->ne[1] > kRowInvariantColumns))
        return Refused("a row-invariant plan takes products of at most 32 columns");
      return IsQuantizedWeightType(node->src[0]->type) ? kMulMatVecQRows : kMulMatVecFRows;
    }
    if (IsQuantizedWeightType(node->src[0]->type)) {
      if (!device_.quant) return Refused("a selected product group lacks device routing");
      const auto path = device_.quant(node);
      if (!path) return std::unexpected(path.error());
      if (node->op == GGML_OP_MUL_MAT) {
        if (*path == QuantMulMatPath::kVector) {
          const bool footprint_ok = device_.mmvq_row_footprint_ok
                                        ? device_.mmvq_row_footprint_ok(node)
                                        : (node->src[1] == nullptr || node->src[1]->ne[1] <= 1 ||
                                           (node->src[0]->ne[1] % 2 == 0));
          if (!footprint_ok && node->src[1] != nullptr &&
              node->src[1]->ne[1] <= kRowInvariantColumns) {
            return kMulMatVecQRows;
          }
          return kMulMatVecQ;
        }
        return kMulMatQ;
      }
      if (*path == QuantMulMatPath::kVector) {
        const bool footprint_ok = device_.mmvq_row_footprint_ok
                                      ? device_.mmvq_row_footprint_ok(node)
                                      : (node->ne[2] <= 1 || (node->src[0]->ne[1] % 2 == 0));
        if (!footprint_ok && node->ne[2] <= kRowInvariantColumns) {
          return kMulMatIdVecQRows;
        }
        return kMulMatIdVecQ;
      }
      if (products.d2r_experts && device_.q2_d2r_fits && device_.q2_d2r_fits(node))
        return kMulMatIdQ2D2r;
      return products.compact_experts && CheckMulMatIdQCompact(node) ? kMulMatIdQCompact
                                                                     : kMulMatIdQ;
    }
    constexpr std::int64_t kOrdinaryFloatVectorMaxColumns = 8;
    const bool explicit_vector_float =
        products.vector_floats || device_.vector_floats ||
        (device_.vector_float_node && device_.vector_float_node(node));
    if (node->type == GGML_TYPE_F16 && CheckMulMatCublasOperands(node)) return kMulMatCublas;
    // Strided-batched F16 products (e.g. MLA W_kb/W_vb [512, 128, 64]) at
    // M >= 2 bypass mul_mat_f<__half2> / mul_mat_vec_f to cuBLAS
    // strided-batched F16 Tensor-Core GEMM, except F32 activations where
    // the device selects MMF (up to its 16 columns): there MMF measured as
    // fast as cuBLAS plus its activations' F16 conversion, up to 3.9x faster
    // on MLA shapes, on GB10 (RE-100; 3a below takes cuBLAS back where its
    // folded Permute+Cont wins).
    if (!explicit_vector_float && StridedBatchedF16Gemm(node) && CheckMulMatCublasOperands(node)) {
      if (node->src[1]->type == GGML_TYPE_F32 && device_.mul_mat) {
        const auto path = device_.mul_mat(node);
        if (!path) return std::unexpected(path.error());
        if (*path == MulMatPath::kTensorCore && CheckMulMatF(node)) return kMulMatTensorCore;
      }
      return kMulMatCublas;
    }
    if ((explicit_vector_float ||
         (node->src[0]->type == GGML_TYPE_F16 && node->src[1] && node->src[1]->ne[1] >= 2)) &&
        node->src[1] && node->src[1]->ne[1] <= kOrdinaryFloatVectorMaxColumns &&
        CheckMulMatVecFRows(node))
      return kMulMatVecFRows;
    // D-126 TF32 products (F32 or F16/BF16 under GGML_PREC_F32) at M >= 17
    // (above MMF's 16-column cap) route to cuBLAS rather than MMF (validate.cc
    // restricts TF32 to cuBLAS).
    if (Tf32Product(node) && node->src[1] && node->src[1]->ne[1] >= 17 &&
        CheckMulMatCublasOperands(node))
      return kMulMatCublas;
    if (!device_.mul_mat) return Refused("a selected float product group lacks device routing");
    const auto path = device_.mul_mat(node);
    if (!path) return std::unexpected(path.error());
    switch (*path) {
      case MulMatPath::kVector:
        return kMulMatVector;
      case MulMatPath::kTensorCore:
        return kMulMatTensorCore;
      case MulMatPath::kCublas:
        return kMulMatCublas;
    }
    return Refused("unknown concrete product member");
  };
  const auto attention =
      [&](ggml_tensor* node,
          const planner::Selected& selected) -> std::expected<std::string_view, KernelFailure> {
    if (!node->src[0] || !node->src[1] || !node->src[2]) return Refused("attention lacks inputs");
    if (KvAttnQuantType(node->src[1]->type) || KvAttnQuantType(node->src[2]->type)) {
      auto name = FlashAttnVecQuantName(node->src[1]->type);
      if (name.empty()) return Refused("quantized V needs matching K encoding");
      return name;
    }
    const auto head = node->src[0]->ne[0];
    const auto selected_name = registry_.at(selected.implementation).name;
    if (selected_name == kFlashAttnFa2Name) {
      if (auto checked = CheckFlashAttnFa2(node); !checked) return std::unexpected(checked.error());
      return kFlashAttnFa2Name;
    }
    if (selected_name == kAttentionTf32) return kAttentionTf32;
    if (head == 128 && node->src[1]->type == GGML_TYPE_F32) return kAttentionF32;
    if (selected_name == kAttentionF32D64) return kAttentionF32D64;
    if (selected_name == kAttentionF16KvD64) return kAttentionF16KvD64;
    // XM2: a prompt's plain attention takes the FA2-class prefill where its
    // measured band (or the diagnostic arm) selects it on this device.
    if ((selected_name == "ggml.flash_attn_ext.vec" ||
         selected_name == "ggml.flash_attn_ext.mma_common" ||
         selected_name == "ggml.flash_attn_ext.vec_common" ||
         selected_name == "ggml.flash_attn_ext.vec_d256" ||
         selected_name == kFlashAttnMmaGqa2Name || selected_name == kFlashAttnMmaName) &&
        device_.flash_attn_fa2 && device_.flash_attn_fa2(node))
      return kFlashAttnFa2Name;
    if (head == 64 && node->src[1]->ne[1] % 256 == 0 &&
        selected_name != "ggml.flash_attn_ext.mma_common" &&
        selected_name != "ggml.flash_attn_ext.vec_common")
      return "ggml.flash_attn_ext.vec";
    if (head == 64 || head == 72 || head == 80 || head == 96 || head == 112 || head == 128 ||
        head == 192)
      return selected_name != "ggml.flash_attn_ext.mma_common" && node->src[0]->ne[1] == 1 &&
                     CheckFlashAttnVecCommon(node)
                 ? "ggml.flash_attn_ext.vec_common"
                 : "ggml.flash_attn_ext.mma_common";
    if ((head == 576 || head == 320 || head == 512) && CheckFlashAttnMmaMla(node))
      return "ggml.flash_attn_ext.mma_mla";
    // D256 at one query head a KV head: the group-one MMA for prompt rows
    // (MLA-MHA: the expanded MLA prompt form). One row keeps the vector
    // kernel the plan selected (vec_d256 takes a group of 1 too), as the
    // other common heads do above, so decode plans do not change.
    if (head == 256 && node->src[0]->ne[2] == node->src[1]->ne[2] &&
        (selected_name == "ggml.flash_attn_ext.mma_common" || node->src[0]->ne[1] != 1 ||
         !CheckFlashAttnVec256(node)) &&
        CheckFlashAttnMmaCommon(node))
      return "ggml.flash_attn_ext.mma_common";
    if (head != 256 && head != 512) return Refused("unsupported attention group head");
    if (head == 256 && node->src[1]->ne[2] > 0 && node->src[0]->ne[2] == 2 * node->src[1]->ne[2])
      return device_.flash_attn_vec256 && device_.flash_attn_vec256(node) ? kFlashAttnVec256Name
                                                                          : kFlashAttnMmaGqa2Name;
    // D256 at 1, 3 or 4 query heads a KV head. A group of 3 or 4 (Qwen3.5-9B
    // and Clef-Flash at 16 over 4, Gemma 4 E4B at 8 over 2; I2D256, K2)
    // takes the MMA kernel's 4-head tiles, but the vector kernel where the
    // device prefers it (one row; upstream's choice, fattn.cu
    // get_best_fattn_kernel); a group of 1, and whatever the MMA check
    // refuses, the vector kernel, which takes any group.
    if (head == 256 && node->src[1]->ne[2] > 0 && node->src[0]->ne[2] % node->src[1]->ne[2] == 0 &&
        node->src[0]->ne[2] / node->src[1]->ne[2] <= 4) {
      const auto ratio = node->src[0]->ne[2] / node->src[1]->ne[2];
      if (ratio > 2 && !(device_.flash_attn_vec256 && device_.flash_attn_vec256(node)) &&
          CheckFlashAttnMma(node))
        return kFlashAttnMmaName;
      if (CheckFlashAttnVec256(node)) return kFlashAttnVec256Name;
    }
    if (device_.ds4_hca && device_.ds4_hca_fits && device_.ds4_hca_fits(node))
      return kDsv4HcaTokentileName;
    const auto name = registry_.at(selected.implementation).name;
    const auto& n = p_.node(selected.nodes.front());
    const bool sparse = n.Params<ir::AttnParams>().sparse_any;
    const bool wide = name == kFlashAttnMmaWideName || (name == kFlashAttnMmaName && sparse) ||
                      (name == "ggml.state_bank_attention" && sparse &&
                       (!n.source(3).valid() ||
                        p_.node(p_.producer(n.src[3])).key != ir::Primitive(Op::kConcat) ||
                        p_.tensor(n.src[0]).ne(1) > 16));
    const bool requested =
        wide || device_.wide_sparse_attention ||
        (device_.wide_sparse_attention_node && device_.wide_sparse_attention_node(node));
    return requested && (LlmpOpOf(node->src[3]) != LlmpOp::kDsv4SparseMask ||
                         LlmpOpInt(node->src[3], 1) != 1)
               ? kFlashAttnMmaWideName
               : kFlashAttnMmaName;
  };
  const auto auxiliary = [&](ggml_tensor* node) -> std::expected<std::string_view, KernelFailure> {
    if (node->op == GGML_OP_CONT) return kContName;
    if (node->op == GGML_OP_CONCAT) return kConcatName;
    if (node->op == GGML_OP_SSM_CONV) return kSsmConvName;
    if (node->op == GGML_OP_CONV_2D) return "ggml.conv2d.f32";
    if (node->op == GGML_OP_ADD) return kAddName;
    if (node->op == GGML_OP_MUL_MAT_ID) return product(node);
    if (node->op == GGML_OP_SET_ROWS) {
      if (KvStoreQuantType(node->type)) return kSetRowsQuantName;
      if (node->type == GGML_TYPE_I8 && node->src[0] && node->src[0]->type == GGML_TYPE_F32) {
        return kSetRowsFp8Name;
      }
      return node->type == GGML_TYPE_F16 && node->src[0] && node->src[0]->type == GGML_TYPE_F32 &&
                     node->src[1] && node->src[1]->type == GGML_TYPE_I64
                 ? kSetRowsName
                 : kSetRowsExtName;
    }
    if (node->op != GGML_OP_CUSTOM) return Refused("unknown selected auxiliary operation");
    switch (LlmpOpOf(node)) {
      case LlmpOp::kMxfp8Swizzle:
        return kMxfp8SwizzleName;
      case LlmpOp::kMxfp8Gemm:
        return kMxfp8GemmName;
      case LlmpOp::kMxfp8GemmAdd:
        return kMxfp8GemmAddName;
      case LlmpOp::kMxfp8MoeQuantize:
        return kMxfp8MoeQuantizeName;
      case LlmpOp::kMxfp8MoeSwizzle:
        return kMxfp8MoeSwizzleName;
      case LlmpOp::kMxfp8MoeGemm:
        return kMxfp8MoeGemmName;
      case LlmpOp::kMxfp8MoeUnsort:
        return kMxfp8MoeUnsortName;
      case LlmpOp::kMxfp8MoeGluQuantize:
        return kMxfp8MoeGluQuantizeName;
      case LlmpOp::kMxfp8MoeCombineSorted:
        return kMxfp8MoeCombineSortedName;
      case LlmpOp::kMxfp8MoeGemv:
        return kMxfp8MoeGemvName;
      case LlmpOp::kNvfp4Gemm:
        return kNvfp4GemmName;
      case LlmpOp::kQsaTopK:
        return kQsaTopKName;
      case LlmpOp::kQsaAttn:
        return kQsaAttnName;
      case LlmpOp::kMoeGemv:
        return kMoeGemvName;
      case LlmpOp::kMoeCombine:
        return kMoeCombineName;
      case LlmpOp::kMoeRoute:
        return kMoeRouteName;
      case LlmpOp::kMoeQuantize:
        return kMoeQuantizeName;
      case LlmpOp::kMoeGemm:
        return kMoeGemmName;
      case LlmpOp::kMoeGluQuantize:
        return kMoeGluQuantizeName;
      case LlmpOp::kMoeCombineSorted:
        return kMoeCombineSortedName;
      case LlmpOp::kMmvqMoe:
        return kMmvqMoeName;
      case LlmpOp::kVecQ:
        return kVecQName;
      case LlmpOp::kQuantizeQ8:
        return kQuantizeQ8Name;
      case LlmpOp::kDsv4LidTopK:
        return kDsv4LidTopKName;
      case LlmpOp::kDsv4SparseMask:
        return kDsv4SparseMaskName;
      case LlmpOp::kDsv4HcMix:
        return kDsv4HcMixName;
      case LlmpOp::kDsv4HcPre:
        return kDsv4HcPreName;
      default:
        return Refused("unknown selected auxiliary custom operation");
    }
  };
  // Host masks are fully prepared input leaves, even when their IR nodes
  // occur after device work. Authenticate their original typed generators.
  std::set<TensorId> host_overwritten;
  for (const auto& node : p_.nodes())
    ir::ForEachWrite(p_, node, [&](TensorId root) { host_overwritten.insert(root); });
  const auto host_mask = [&](NodeId id) {
    const auto& node = p_.node(id);
    if (!in_.token || node.key != ir::Primitive(Op::kMaskBuild) || node.nout != 1 ||
        (node.nsrc != 2 && node.nsrc != 3) || !launched_[id.v].empty())
      return false;
    const auto original = primitive_.at(node.out[0].v);
    if (!original.valid() || original.v >= g_.tensor_count() ||
        g_.node(g_.producer(original)).key != ir::Primitive(Op::kMaskBuild))
      return false;
    const auto position_root = p_.root(node.src[0]);
    const auto cell_root = p_.root(node.src[1]);
    const auto typed = [&](TensorId root, co::InputKind kind) -> const co::StepInput* {
      if (p_.node(p_.producer(root)).key != ir::Primitive(Op::kInput) ||
          host_overwritten.contains(root))
        return nullptr;
      const auto source = primitive_.at(root.v);
      const auto found = inputs_.find(source.v);
      return found != inputs_.end() && found->second->kind == kind ? found->second : nullptr;
    };
    const auto* positions = typed(position_root, co::InputKind::kPositions);
    const auto mp = node.Params<ir::MaskParams>();
    std::uint8_t segment = ir::kJoinedSegment;
    std::uint64_t mask_rows = 0;
    std::uint64_t first = 0;
    if (mp.kind == ir::MaskKind::kDecision) {
      return false;
    }
    if (mp.kind == ir::MaskKind::kBidirectional) {
      if (!positions || positions->segment != ir::kJoinedSegment || node.nsrc != 2 ||
          cell_root != position_root)
        return false;
      segment = p_.tensor(node.out[0]).segment;
      if (segment >= in_.token->shape.segments.size()) return false;
      mask_rows = in_.token->shape.segments[segment].rows;
    } else {
      const auto* cells = typed(cell_root, co::InputKind::kCellPositions);
      if (!positions || !cells || positions->segment != ir::kJoinedSegment ||
          cells->segment >= in_.token->shape.segments.size())
        return false;
      segment = cells->segment;
      // A spans mask's last seen positions: its segment's typed input.
      // A sub-segment's mask (RingW: StepContext::SubMask) reads its rows'
      // positions, and span ends, from its first row.
      const std::uint32_t seg_rows = in_.token->shape.segments[segment].rows;
      if (cells->sub_rows != 0 &&
          (cells->sub_first >= seg_rows || cells->sub_rows > seg_rows - cells->sub_first))
        return false;
      mask_rows = cells->sub_rows != 0 ? cells->sub_rows : seg_rows;
      if (node.nsrc == 3) {
        const auto ends_root = p_.root(node.src[2]);
        const auto* ends = typed(ends_root, co::InputKind::kSpanEnds);
        if (!ends || ends->segment != segment) return false;
        const auto& e = p_.tensor(node.src[2]);
        if (cells->sub_rows == 0 ? node.src[2] != ends_root
                                 : (e.shape().ne != ir::ShapeOf({mask_rows}).ne ||
                                    e.view_offset != std::uint64_t{cells->sub_first} * 4))
          return false;
      }
      first = cells->sub_first;
    }
    for (std::size_t k = 0; k < segment; ++k) first += in_.token->shape.segments[k].rows;
    const auto& rows = p_.tensor(node.src[0]);
    const std::uint64_t joined_rows = in_.token->shape.rows();
    std::uint64_t total_rows = 0;
    std::uint64_t section_bytes = 0;
    std::uint64_t root_bytes = 0;
    std::uint64_t view_end = 0;
    std::uint64_t row_bytes = 0;
    if (joined_rows == 0 ||
        __builtin_mul_overflow(joined_rows,
                               std::uint64_t{std::max<std::uint32_t>(positions->sections, 1)},
                               &total_rows) ||
        __builtin_mul_overflow(joined_rows, std::uint64_t{4}, &section_bytes) ||
        __builtin_mul_overflow(total_rows, std::uint64_t{4}, &root_bytes) ||
        __builtin_mul_overflow(rows.ne(0), std::uint64_t{4}, &row_bytes) ||
        __builtin_add_overflow(rows.view_offset, row_bytes, &view_end) || view_end > root_bytes ||
        row_bytes > section_bytes - (rows.view_offset % section_bytes))
      return false;
    if (rows.format.encoding != Encoding::kI32 || rows.nb[0] != 4 ||
        rows.shape().ne != ir::ShapeOf({mask_rows}).ne ||
        rows.view_offset % section_bytes != first * 4 ||
        p_.tensor(position_root).shape().ne != ir::ShapeOf({total_rows}).ne)
      return false;
    return std::ranges::count_if(input_leaves_, [&](const auto& leaf) {
             return leaf.first == made_.at(node.out[0].v) && leaf.second.tensor == original &&
                    leaf.second.segment == segment &&
                    (leaf.second.kind == InputKind::kMask ||
                     leaf.second.kind == InputKind::kMaskF32);
           }) == 1;
  };
  std::vector<std::optional<std::size_t>> deferred_kda_decay(plan_.steps.size());
  std::vector<std::optional<std::size_t>> deferred_kda_conv(plan_.steps.size());
  std::vector<std::optional<std::size_t>> deferred_kda_conv_store(plan_.steps.size());
  std::vector<std::optional<std::size_t>> deferred_kda_beta_sig(plan_.steps.size());
  for (std::size_t i = 0; i < plan_.steps.size(); ++i) {
    if (consumed[i]) continue;
    const auto& s = plan_.steps[i];
    const auto& impl = registry_.at(s.implementation);
    auto want = wanted[i];
    if (want.empty()) {
      const bool quiet = std::ranges::all_of(s.nodes, [&](NodeId id) { return quiet_[id.v]; });
      if (!quiet && !std::ranges::all_of(s.nodes, host_mask))
        return Refused("unrecognized selected work has no actual launch or typed host mask");
      launches_nothing[i] = true;
      step_gp_first[i] = step_gp_last[i] = gp.steps.size();
      continue;
    }
    const std::array one{i};
    // A fused norm whose F32 rows the next step converts to F16 (a trellis
    // product's input staging, planner trellis_products): one launch writes
    // both results with each recipe's bits (llmp.rms_norm_mul_f16). Never
    // across the prologue's edge, which a joined step would be refused for,
    // nor a lane region's: joined into a region, the norm would run beside
    // other lanes' steps that read its product or rewrite its input.
    const auto region_of = [&](std::size_t k) {
      return std::ranges::find_if(
          plan_.regions, [k](const planner::Region& r) { return r.first <= k && k <= r.last; });
    };
    const auto same_context = [&](std::size_t a, std::size_t b) {
      return plan_.steps[a].lane == plan_.steps[b].lane &&
             std::ranges::contains(plan_.prologue, a) == std::ranges::contains(plan_.prologue, b) &&
             region_of(a) == region_of(b);
    };
    const auto only_read_by = [&](const ggml_tensor* t, const ggml_tensor* consumer) {
      if (t == nullptr || t->view_src != nullptr) return false;
      for (const ggml_tensor* k : out_.keep) {
        if (storage(k) == t) return false;
      }
      for (const auto& step_nodes : wanted) {
        for (const ggml_tensor* n : step_nodes) {
          if (n == nullptr || n == consumer) continue;
          for (const auto* s_node : n->src) {
            if (storage(s_node) == t) return false;
          }
          if (storage(n->view_src) == t) return false;
        }
      }
      return true;
    };
    const auto root_of =
        [&](const ggml_tensor* t) -> std::optional<std::pair<std::size_t, std::size_t>> {
      if (t == nullptr) return std::nullopt;
      const ggml_tensor* r = storage(t);
      auto it = std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
      if (it == made_.end()) return std::nullopt;
      const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
      const auto off = std::ranges::find_if(plan_.placement.offsets,
                                            [tid](const auto& p) { return p.first == tid; });
      if (off == plan_.placement.offsets.end()) return std::nullopt;
      return std::pair<std::size_t, std::size_t>{off->second, ggml_nbytes(r)};
    };
    const auto overlaps = [&](const ggml_tensor* x, const ggml_tensor* y, bool allow_same) {
      const auto rx = root_of(x);
      const auto ry = root_of(y);
      if (!rx || !ry) {
        if (storage(x) != storage(y)) return false;
        if (allow_same && x->nb[1] == y->nb[1] && x->view_offs == y->view_offs) return false;
        return true;
      }
      if (rx->first >= ry->first + ry->second || ry->first >= rx->first + rx->second) return false;
      if (allow_same && rx->first == ry->first && x->nb[1] == y->nb[1] &&
          x->view_offs == y->view_offs)
        return false;
      return true;
    };
    // Helper: advance past empty structural or already-consumed steps in the same context.
    const auto next_real = [&](std::size_t from) -> std::optional<std::size_t> {
      for (std::size_t k = from + 1; k < plan_.steps.size(); ++k) {
        if (!same_context(from, k)) return std::nullopt;
        if (consumed[k] || wanted[k].empty()) continue;
        return k;
      }
      return std::nullopt;
    };
    const auto dead_tensor = [&](const ggml_tensor* t, const ggml_tensor* consumer) {
      if (!only_read_by(t, consumer)) return false;
      for (const TensorId o : p_.outputs())
        if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == storage(t)) return false;
      return std::ranges::all_of(p_.keep(), [&](const TensorId k) {
        return made_.at(k.v) == nullptr || storage(made_.at(k.v)) != storage(t);
      });
    };
    // Fuse decode K/V llmp.short_conv (1 or 2 sides, n <= 32, no addend) +
    // optional per-head llmp.l2_clip / ggml.rms_norm + per-owner set_rows
    // cache stores into one ShortConvKvPrepKernel launch with PDL.
    if (impl.name == kShortConvName && want.size() == 1 && LlmpOpInt(want[0], 4) == 0 &&
        (want[0]->ne[1] / std::max(1, LlmpOpInt(want[0], 1))) <= 32) {
      const auto dead_outside = [&](const ggml_tensor* t,
                                    const std::vector<ggml_tensor*>& internal) {
        if (t == nullptr || t->view_src != nullptr) return false;
        for (const ggml_tensor* k : out_.keep) {
          if (storage(k) == t) return false;
        }
        for (const TensorId o : p_.outputs()) {
          if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == storage(t)) return false;
        }
        for (const TensorId k : p_.keep()) {
          if (made_.at(k.v) != nullptr && storage(made_.at(k.v)) == storage(t)) return false;
        }
        for (const auto& step_nodes : wanted) {
          for (const ggml_tensor* n : step_nodes) {
            if (n == nullptr || std::ranges::contains(internal, n)) continue;
            for (const auto* s_node : n->src) {
              if (storage(s_node) == t) return false;
            }
            if (storage(n->view_src) == t) return false;
          }
        }
        return true;
      };
      const auto second_conv = [&]() -> std::optional<std::size_t> {
        const auto nxt = next_real(i);
        if (!nxt || wanted[*nxt].size() != 1) return std::nullopt;
        if (registry_.at(plan_.steps[*nxt].implementation).name != kShortConvName) {
          return std::nullopt;
        }
        const ggml_tensor* c2 = wanted[*nxt][0];
        if (LlmpOpInt(c2, 4) != 0 || (c2->ne[1] / std::max(1, LlmpOpInt(c2, 1))) > 32) {
          return std::nullopt;
        }
        return nxt;
      }();
      bool emitted_sconv_prep = false;
      const int max_try = second_conv ? 2 : 1;
      for (int try_sides = max_try; try_sides >= 1 && !emitted_sconv_prep; --try_sides) {
        std::vector<ggml_tensor*> chain{want[0]};
        std::vector<std::size_t> origins{i};
        std::size_t cur = i;
        int expected_stores = LlmpOpInt(want[0], 1);
        if (try_sides == 2) {
          chain.push_back(wanted[*second_conv][0]);
          origins.push_back(*second_conv);
          cur = *second_conv;
          expected_stores += LlmpOpInt(wanted[*second_conv][0], 1);
        }
        for (int p_idx = 0; p_idx < try_sides; ++p_idx) {
          const auto nxt = next_real(cur);
          if (!nxt || wanted[*nxt].size() != 1) break;
          const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
          if (nxt_name != kL2ClipName && nxt_name != kRmsNormName) break;
          ggml_tensor* cand = wanted[*nxt][0];
          const ggml_tensor* src_root = storage(cand->src[0]);
          const bool consumes_ours =
              src_root == chain[0] || (try_sides == 2 && src_root == chain[1]);
          if (!consumes_ours) break;
          chain.push_back(cand);
          origins.push_back(*nxt);
          cur = *nxt;
        }
        int collected_stores = 0;
        while (collected_stores < expected_stores) {
          const auto nxt = next_real(cur);
          if (!nxt || wanted[*nxt].empty()) break;
          const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
          if (nxt_name != kSetRowsGroupedName && nxt_name != kSetRowsName &&
              nxt_name != kSetRowsExtName) {
            break;
          }
          if (collected_stores + static_cast<int>(wanted[*nxt].size()) > expected_stores) break;
          for (ggml_tensor* sr : wanted[*nxt]) {
            chain.push_back(sr);
            ++collected_stores;
          }
          origins.push_back(*nxt);
          cur = *nxt;
        }
        if (collected_stores != expected_stores) continue;
        std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
        auto parsed = ParseShortConvKvPrep(cnodes);
        if (!parsed) continue;
        const ShortConvKvPrepSpec& spec = *parsed;
        bool ok = true;
        std::vector<const ggml_tensor*> in_ts;
        std::vector<const ggml_tensor*> out_ts;
        for (int s_idx = 0; s_idx < spec.sides && ok; ++s_idx) {
          const ShortConvKvPrepSide& side = spec.side[static_cast<std::size_t>(s_idx)];
          if (!dead_outside(side.conv, chain)) ok = false;
          if (side.post != nullptr && !dead_outside(side.post, chain)) ok = false;
          in_ts.push_back(side.x);
          in_ts.push_back(side.taps);
          if (side.coeffs != nullptr) in_ts.push_back(side.coeffs);
          for (int o = 0; o < side.owners; ++o) {
            in_ts.push_back(side.ids[static_cast<std::size_t>(o)]);
            out_ts.push_back(side.hists[static_cast<std::size_t>(o)]);
            out_ts.push_back(side.caches[static_cast<std::size_t>(o)]);
          }
        }
        for (std::size_t a = 0; a < out_ts.size() && ok; ++a) {
          for (std::size_t b_idx = a + 1; b_idx < out_ts.size() && ok; ++b_idx) {
            if (overlaps(out_ts[a], out_ts[b_idx], false)) ok = false;
          }
          for (const ggml_tensor* in_t : in_ts) {
            if (overlaps(out_ts[a], in_t, false)) {
              ok = false;
              break;
            }
          }
        }
        if (!ok) continue;
        if (auto e = emit(kShortConvKvPrepName, std::move(chain), origins); !e) return e;
        emitted_sconv_prep = true;
      }
      if (emitted_sconv_prep) continue;
    }
    // Fuse batched 1-row QSA raw-key cache stores (llmp.set_rows.grouped) with
    // their immediately following N consecutive llmp.qsa.pool steps into one
    // llmp.qsa.owners_pool_store PDL launch (1 warp per owner).
    if (impl.name == kSetRowsGroupedName && want.size() >= 2 &&
        want.size() <= kQsaOwnersPoolStoreMax) {
      const std::size_t n = want.size();
      std::vector<ggml_tensor*> chain(want.begin(), want.end());
      std::vector<std::size_t> origins{i};
      std::size_t cur = i;
      bool matched = true;
      for (std::size_t k = 0; k < n; ++k) {
        const auto nxt = next_real(cur);
        if (!nxt || wanted[*nxt].size() != 1 ||
            registry_.at(plan_.steps[*nxt].implementation).name != kQsaPoolName) {
          matched = false;
          break;
        }
        chain.push_back(wanted[*nxt][0]);
        origins.push_back(*nxt);
        cur = *nxt;
      }
      if (matched) {
        const auto storage_offset = [](const ggml_tensor* t) {
          std::size_t off = 0;
          while (t && t->view_src) {
            off += t->view_offs;
            t = t->view_src;
          }
          return off;
        };
        const ggml_tensor* pool0 = chain[n];
        const int d = LlmpOpInt(pool0, 0);
        const int ratio = LlmpOpInt(pool0, 1);
        const float eps = LlmpOpFloat(pool0, 3);
        const float theta_scale = LlmpOpFloat(pool0, 4);
        const int sections = LlmpOpInt(pool0, 5);
        const ggml_tensor* weight0 = pool0->src[2];
        const ggml_tensor* weight0_root = storage(weight0);
        const std::size_t weight0_off = storage_offset(weight0);
        bool ok = d >= 64 && d <= 512 && (d % 32 == 0) && ratio >= 1 && ratio <= 32 &&
                  std::isfinite(eps) && eps >= 0.0F && std::isfinite(theta_scale) &&
                  weight0 != nullptr;
        for (std::size_t k = 0; k < n && ok; ++k) {
          const ggml_tensor* st = chain[k];
          const ggml_tensor* pl = chain[n + k];
          const int t =
              (pl->op == GGML_OP_CUSTOM && LlmpOpOf(pl) == LlmpOp::kQsaPool) ? LlmpOpInt(pl, 2) : 0;
          const std::size_t id_bytes = (st->src[1] != nullptr && st->src[1]->type == GGML_TYPE_I32)
                                           ? sizeof(std::int32_t)
                                           : sizeof(std::int64_t);
          if (st->op != GGML_OP_SET_ROWS || st->type != GGML_TYPE_F32 || st->src[0] == nullptr ||
              st->src[1] == nullptr || st->src[0]->type != GGML_TYPE_F32 || t < 1 || t > ratio ||
              st->src[0]->ne[0] != d || st->src[0]->ne[1] != t || st->src[0]->ne[2] != 1 ||
              st->src[0]->ne[3] != 1 || st->src[0]->nb[0] != sizeof(float) ||
              (st->src[0]->nb[1] % sizeof(float)) != 0 || st->src[1]->ne[0] != t ||
              st->src[1]->ne[1] != 1 || st->src[1]->ne[2] != 1 || st->src[1]->ne[3] != 1 ||
              (st->src[1]->type != GGML_TYPE_I64 && st->src[1]->type != GGML_TYPE_I32) ||
              st->src[1]->nb[0] != id_bytes || pl->op != GGML_OP_CUSTOM ||
              LlmpOpOf(pl) != LlmpOp::kQsaPool || LlmpOpInt(pl, 0) != d ||
              LlmpOpInt(pl, 1) != ratio || LlmpOpFloat(pl, 3) != eps ||
              LlmpOpFloat(pl, 4) != theta_scale || LlmpOpInt(pl, 5) != sections ||
              pl->src[0] == nullptr || pl->src[1] == nullptr || pl->src[2] == nullptr ||
              pl->src[3] == nullptr || pl->src[4] == nullptr ||
              storage(pl->src[0]) != storage(st) ||
              storage_offset(pl->src[0]) != storage_offset(st) || pl->src[0]->nb[1] != st->nb[1] ||
              storage(pl->src[2]) != weight0_root || storage_offset(pl->src[2]) != weight0_off) {
            ok = false;
          }
        }
        for (std::size_t a = 0; a < n && ok; ++a) {
          const ggml_tensor* out_raw_a = chain[a];
          const ggml_tensor* out_blk_a = chain[n + a]->src[1];
          const ggml_tensor* out_mrk_a = chain[n + a];
          for (std::size_t b = a + 1; b < n && ok; ++b) {
            if (overlaps(out_raw_a, chain[b], false) ||
                overlaps(out_blk_a, chain[n + b]->src[1], false) ||
                overlaps(out_blk_a, chain[b], false) ||
                overlaps(out_raw_a, chain[n + b]->src[1], false) ||
                overlaps(out_mrk_a, chain[n + b], false) ||
                overlaps(out_mrk_a, chain[n + b]->src[1], false) ||
                overlaps(out_mrk_a, chain[b], false) || overlaps(out_blk_a, chain[n + b], false) ||
                overlaps(out_raw_a, chain[n + b], false)) {
              ok = false;
            }
          }
          for (std::size_t b = 0; b < n && ok; ++b) {
            for (const ggml_tensor* in_t :
                 {chain[b]->src[0], chain[b]->src[1], chain[n + b]->src[2], chain[n + b]->src[3],
                  chain[n + b]->src[4]}) {
              if (overlaps(out_raw_a, in_t, false) || overlaps(out_blk_a, in_t, false) ||
                  overlaps(out_mrk_a, in_t, false)) {
                ok = false;
                break;
              }
            }
          }
        }
        if (ok) {
          if (auto e = emit(kQsaOwnersPoolStoreName, std::move(chain), origins); !e) return e;
          continue;
        }
      }
    }
    // Fuse [ggml.rms_norm] -> [ggml.mul(head_weight)] -> llmp.l2_clip ->
    // [ggml.scale(post_scale)] -> [ggml.mul(row_scale)] into one L2ClipKernel pass.
    if (want.size() == 1 &&
        (impl.name == kRmsNormName || impl.name == kMulName || impl.name == kL2ClipName)) {
      std::vector<ggml_tensor*> chain{want[0]};
      std::vector<std::size_t> origins{i};
      std::size_t cur = i;
      bool seen_clip = (impl.name == kL2ClipName);
      if (!seen_clip) {
        if (const auto nxt = next_real(cur);
            nxt && wanted[*nxt].size() == 1 && dead_tensor(chain.back(), wanted[*nxt][0])) {
          const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
          if (impl.name == kRmsNormName && nxt_name == kMulName) {
            chain.push_back(wanted[*nxt][0]);
            origins.push_back(*nxt);
            cur = *nxt;
            if (const auto nxt2 = next_real(cur);
                nxt2 && wanted[*nxt2].size() == 1 &&
                registry_.at(plan_.steps[*nxt2].implementation).name == kL2ClipName &&
                dead_tensor(chain.back(), wanted[*nxt2][0])) {
              chain.push_back(wanted[*nxt2][0]);
              origins.push_back(*nxt2);
              cur = *nxt2;
              seen_clip = true;
            }
          } else if (nxt_name == kL2ClipName) {
            chain.push_back(wanted[*nxt][0]);
            origins.push_back(*nxt);
            cur = *nxt;
            seen_clip = true;
          }
        }
      }
      if (seen_clip) {
        if (const auto nxt = next_real(cur);
            nxt && wanted[*nxt].size() == 1 &&
            registry_.at(plan_.steps[*nxt].implementation).name == kScaleName &&
            dead_tensor(chain.back(), wanted[*nxt][0])) {
          std::vector<const ggml_tensor*> probe(chain.begin(), chain.end());
          probe.push_back(wanted[*nxt][0]);
          if (ParseFusedL2Clip(probe).has_value()) {
            chain.push_back(wanted[*nxt][0]);
            origins.push_back(*nxt);
            cur = *nxt;
          }
        }
        if (const auto nxt = next_real(cur);
            nxt && wanted[*nxt].size() == 1 &&
            registry_.at(plan_.steps[*nxt].implementation).name == kMulName &&
            dead_tensor(chain.back(), wanted[*nxt][0])) {
          std::vector<const ggml_tensor*> probe(chain.begin(), chain.end());
          probe.push_back(wanted[*nxt][0]);
          if (ParseFusedL2Clip(probe).has_value()) {
            chain.push_back(wanted[*nxt][0]);
            origins.push_back(*nxt);
            cur = *nxt;
          }
        }
        if (chain.size() >= 2) {
          std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
          if (auto spec = ParseFusedL2Clip(cnodes);
              spec && !overlaps(spec->out, spec->x, true) &&
              (spec->head_weight == nullptr || !overlaps(spec->out, spec->head_weight, false)) &&
              (spec->row_scale == nullptr || !overlaps(spec->out, spec->row_scale, false))) {
            if (auto e = emit(kFusedL2ClipName, std::move(chain), origins); !e) return e;
            continue;
          }
        }
      }
    }
    // A primitive norm/mul pair is an ordered two-launch recipe, not a new fusion.
    if (impl.name == kRmsNormName && want.size() == 1 && i + 1 < plan_.steps.size() &&
        registry_.at(plan_.steps[i + 1].implementation).name == kMulName &&
        plan_.steps[i + 1].lane == s.lane && wanted[i + 1].size() == 1 &&
        wanted[i + 1][0]->src[0] == want[0]) {
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kRmsNormMulUnfused, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == "ggml.convert" && want.size() == 1 && BatchBf16ToF32Entry(want[0])) {
      std::vector<ggml_tensor*> chain{want[0]};
      std::vector<std::size_t> origins{i};
      while (chain.size() < kBatchBf16ToF32Max && i + chain.size() < plan_.steps.size()) {
        const std::size_t next_idx = i + chain.size();
        if (consumed[next_idx] ||
            registry_.at(plan_.steps[next_idx].implementation).name != "ggml.convert" ||
            !same_context(i, next_idx) || wanted[next_idx].size() != 1 ||
            !BatchBf16ToF32Entry(wanted[next_idx][0]))
          break;
        ggml_tensor* next_t = wanted[next_idx][0];
        const bool aliased = std::ranges::any_of(chain, [&](const ggml_tensor* prev_t) {
          return overlaps(next_t->src[1], prev_t->src[0], false) ||
                 overlaps(next_t->src[1], prev_t->src[1], false) ||
                 overlaps(prev_t->src[1], next_t->src[0], false);
        });
        if (aliased) break;
        chain.push_back(next_t);
        origins.push_back(next_idx);
      }
      if (chain.size() >= 2) {
        if (auto e = emit(kBatchBf16ToF32Name, std::move(chain), origins); !e) return e;
        continue;
      }
    }
    const auto mul_dead = [&](std::size_t norm_step, const ggml_tensor* mul_t,
                              const ggml_tensor* consumer_t) {
      const auto& nodes = plan_.steps[norm_step].nodes;
      if (nodes.empty()) return false;
      const TensorId out = p_.node(nodes.back()).out[0];
      return out.valid() && readers_.at(out.v).size() == 1 &&
             !std::ranges::contains(p_.outputs(), out) && !std::ranges::contains(p_.keep(), out) &&
             only_read_by(mul_t, consumer_t);
    };
    // Generic F32/F16 transformer post-plan fusions:
    // 1. ggml.norm + ggml.mul(w) + ggml.add(b) -> llmp.layer_norm_affine.
    if (impl.name == "ggml.norm" && want.size() == 1 && i + 2 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kMulName &&
        registry_.at(plan_.steps[i + 2].implementation).name == kAddName &&
        same_context(i, i + 1) && same_context(i, i + 2) && wanted[i + 1].size() == 1 &&
        wanted[i + 2].size() == 1 && mul_dead(i, want[0], wanted[i + 1][0]) &&
        mul_dead(i + 1, wanted[i + 1][0], wanted[i + 2][0]) &&
        LayerNormAffinePairs(want[0], wanted[i + 1][0], wanted[i + 2][0])) {
      const std::array origins{i, i + 1, i + 2};
      if (auto e =
              emit(kLayerNormAffineName, {want[0], wanted[i + 1][0], wanted[i + 2][0]}, origins);
          !e)
        return e;
      continue;
    }
    const auto is_cublas_mm = [&](std::size_t idx) -> bool {
      if (wanted[idx].size() != 1) return false;
      const auto& st = plan_.steps[idx];
      const auto is_half_gemm = [](std::string_view name) {
        return name == kMulMatCublas || name == kGemmBf16Name || name == kGemmBf16LtName;
      };
      if (is_half_gemm(registry_.at(st.implementation).name)) return true;
      if (st.group == kMulMatGroupName) {
        const auto resolved = product(wanted[idx][0]);
        return resolved.has_value() && is_half_gemm(*resolved);
      }
      return false;
    };
    const auto touches_storage = [&](std::size_t idx, const ggml_tensor* root) -> bool {
      for (const ggml_tensor* n : wanted[idx]) {
        if (n == nullptr) continue;
        if (storage(n) == root) return true;
        if (std::ranges::any_of(
                n->src, [&](const ggml_tensor* s_node) { return storage(s_node) == root; })) {
          return true;
        }
        if (storage(n->view_src) == root) return true;
      }
      return false;
    };
    // 2. ggml.add(1D bias) + ggml.unary(gelu_erf) [+ ggml.mul_mat.cublas(F16) + ggml.add(1D bias)]
    //    -> llmp.bias_gelu_mul_mat_bias or llmp.add_bias_gelu_erf.
    if (impl.name == kAddName && want.size() == 1) {
      if (const auto g_idx = next_real(i);
          g_idx && registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.unary" &&
          wanted[*g_idx].size() == 1 && dead_tensor(want[0], wanted[*g_idx][0]) &&
          AddBiasGeluErfPairs(want[0], wanted[*g_idx][0])) {
        // Optional llmp.bf16 conversion and/or independent 1D bias widening (ggml.convert)
        // between gelu and fc2 mul_mat.
        std::optional<std::size_t> gelu_bf16;
        std::optional<std::size_t> bias_conv;
        auto m_idx = next_real(*g_idx);
        if (m_idx && registry_.at(plan_.steps[*m_idx].implementation).name == kBf16Name &&
            wanted[*m_idx].size() == 1 && wanted[*m_idx][0]->src[0] != nullptr) {
          const ggml_tensor* b_in = wanted[*m_idx][0]->src[0];
          while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
            b_in = b_in->view_src;
          if (b_in == wanted[*g_idx][0] && dead_tensor(wanted[*g_idx][0], wanted[*m_idx][0])) {
            gelu_bf16 = m_idx;
            m_idx = next_real(*gelu_bf16);
          }
        }
        if (m_idx && registry_.at(plan_.steps[*m_idx].implementation).name == "ggml.convert" &&
            wanted[*m_idx].size() == 1 && wanted[*m_idx][0]->op == GGML_OP_CPY &&
            wanted[*m_idx][0]->src[0] != nullptr) {
          const ggml_tensor* c_src = storage(wanted[*m_idx][0]->src[0]);
          const ggml_tensor* c_dst = storage(wanted[*m_idx][0]);
          const ggml_tensor* x_s = storage(want[0]->src[0]);
          const ggml_tensor* b1_s = storage(want[0]->src[1]);
          const ggml_tensor* gb_s = gelu_bf16 ? storage(wanted[*gelu_bf16][0]) : nullptr;
          if (c_src != storage(want[0]) && c_src != storage(wanted[*g_idx][0]) && c_src != gb_s &&
              c_dst != x_s && c_dst != b1_s && c_dst != storage(want[0]) &&
              c_dst != storage(wanted[*g_idx][0]) && c_dst != gb_s) {
            bias_conv = m_idx;
            m_idx = next_real(*bias_conv);
          }
        }
        if (m_idx && is_cublas_mm(*m_idx)) {
          if (const auto a2_idx = next_real(*m_idx);
              a2_idx && registry_.at(plan_.steps[*a2_idx].implementation).name == kAddName &&
              wanted[*a2_idx].size() == 1 &&
              (gelu_bf16 ? dead_tensor(wanted[*gelu_bf16][0], wanted[*m_idx][0])
                         : dead_tensor(wanted[*g_idx][0], wanted[*m_idx][0])) &&
              dead_tensor(wanted[*m_idx][0], wanted[*a2_idx][0]) &&
              BiasGeluMulMatBiasPairs(want[0], wanted[*g_idx][0], wanted[*m_idx][0],
                                      wanted[*a2_idx][0])) {
            if (bias_conv) {
              const std::array c_one{*bias_conv};
              if (auto e = emit("ggml.convert", wanted[*bias_conv], c_one); !e) return e;
            }
            if (gelu_bf16) {
              const std::array origins{i, *g_idx, *gelu_bf16, *m_idx, *a2_idx};
              if (auto e = emit(kBiasGeluMulMatBiasName,
                                {want[0], wanted[*g_idx][0], wanted[*m_idx][0], wanted[*a2_idx][0]},
                                origins);
                  !e)
                return e;
            } else {
              const std::array origins{i, *g_idx, *m_idx, *a2_idx};
              if (auto e = emit(kBiasGeluMulMatBiasName,
                                {want[0], wanted[*g_idx][0], wanted[*m_idx][0], wanted[*a2_idx][0]},
                                origins);
                  !e)
                return e;
            }
            continue;
          }
        }
        const std::array origins{i, *g_idx};
        if (auto e = emit(kAddBiasGeluErfName, {want[0], wanted[*g_idx][0]}, origins); !e) return e;
        continue;
      }
      // 2a. Biased Q/K [-> F16->F32 convert] -> RoPE (+ optional V 1D bias add)
      //     -> llmp.qkv_bias_rope (collapses up to 7 launches per attention layer into 1).
      {
        auto unwrap_reshape = [](const ggml_tensor* t) {
          while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 &&
                 t->src[0] != nullptr)
            t = t->src[0];
          return t;
        };
        auto dead_except = [&](const ggml_tensor* root, const ggml_tensor* prod,
                               const ggml_tensor* cons) -> bool {
          if (root == nullptr) return false;
          for (const ggml_tensor* k : out_.keep) {
            if (storage(k) == root) return false;
          }
          for (const TensorId o : p_.outputs()) {
            if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == root) return false;
          }
          for (const TensorId k : p_.keep()) {
            if (made_.at(k.v) != nullptr && storage(made_.at(k.v)) == root) return false;
          }
          for (const auto& step_nodes : wanted) {
            for (const ggml_tensor* n : step_nodes) {
              if (n == nullptr || n == prod || n == cons) continue;
              for (const auto* s_node : n->src) {
                if (storage(s_node) == root) return false;
              }
              if (storage(n->view_src) == root) return false;
            }
          }
          return true;
        };
        const std::size_t scan_lim = std::min(plan_.steps.size(), i + 24);
        auto find_bias_rope_chain = [&](std::size_t add_idx, std::optional<std::size_t>& conv_out,
                                        std::optional<std::size_t>& rope_out) -> bool {
          const ggml_tensor* add_t = wanted[add_idx][0];
          const ggml_tensor* cur = add_t;
          std::size_t cur_idx = add_idx;
          for (std::size_t k = cur_idx + 1; k < scan_lim; ++k) {
            if (!same_context(i, k)) break;
            if (consumed[k] || wanted[k].size() != 1) continue;
            const auto kn = registry_.at(plan_.steps[k].implementation).name;
            if (!conv_out && kn == "ggml.convert" && wanted[k][0]->op == GGML_OP_CPY &&
                unwrap_reshape(wanted[k][0]->src[0]) == add_t && dead_tensor(add_t, wanted[k][0])) {
              conv_out = k;
              cur = wanted[k][0];
              cur_idx = k;
              continue;
            }
            if ((kn == kRopeName || kn == kRopeExtName) &&
                unwrap_reshape(wanted[k][0]->src[0]) == cur) {
              const bool inter_dead = conv_out ? dead_except(storage(cur), cur, wanted[k][0])
                                               : dead_tensor(add_t, wanted[k][0]);
              if (inter_dead) {
                rope_out = k;
                return true;
              }
            }
          }
          return false;
        };
        std::optional<std::size_t> q_conv;
        std::optional<std::size_t> q_rope;
        if (find_bias_rope_chain(i, q_conv, q_rope)) {
          std::vector<std::size_t> origins{i};
          if (q_conv) origins.push_back(*q_conv);
          origins.push_back(*q_rope);
          // Search for a paired K bias+rope (or plain K rope) and optional V bias add.
          std::optional<std::size_t> k_add;
          std::optional<std::size_t> k_conv;
          std::optional<std::size_t> k_rope;
          std::optional<std::size_t> v_add;
          for (std::size_t k = i + 1; k < scan_lim; ++k) {
            if (!same_context(i, k)) break;
            if (consumed[k] || wanted[k].size() != 1) continue;
            if (k == *q_rope || (q_conv && k == *q_conv)) continue;
            const auto kn = registry_.at(plan_.steps[k].implementation).name;
            if (kn == kAddName) {
              std::optional<std::size_t> cand_conv;
              std::optional<std::size_t> cand_rope;
              if (!k_rope && find_bias_rope_chain(k, cand_conv, cand_rope) &&
                  *cand_rope != *q_rope) {
                k_add = k;
                k_conv = cand_conv;
                k_rope = cand_rope;
              } else if (!v_add && (!k_add || k != *k_add)) {
                v_add = k;
              }
            } else if (!k_rope && (kn == kRopeName || kn == kRopeExtName)) {
              k_rope = k;
            }
          }
          auto try_candidate = [&](bool with_k, bool with_v) -> bool {
            std::vector<std::size_t> cand_origins{i};
            if (q_conv) cand_origins.push_back(*q_conv);
            cand_origins.push_back(*q_rope);
            if (with_k && k_rope) {
              if (k_add) cand_origins.push_back(*k_add);
              if (k_conv) cand_origins.push_back(*k_conv);
              cand_origins.push_back(*k_rope);
            }
            if (with_v && v_add) cand_origins.push_back(*v_add);
            std::ranges::sort(cand_origins);
            std::vector<const ggml_tensor*> cnodes;
            cnodes.reserve(cand_origins.size());
            for (const std::size_t idx : cand_origins) cnodes.push_back(wanted[idx][0]);
            if (!QkvBiasRopePairs(cnodes)) return false;
            const auto parsed = ParseQkvBiasRope(cnodes);
            if (!parsed) return false;
            // Check structural aliasing only (same storage root or WithinRoot
            // holder). Do not query overlaps() against the pre-fusion
            // plan_.placement.offsets: in the logical schedule q_in/k_in/v_in
            // die at their bias adds, so later outputs (v_add, k_rope, q_rope)
            // reuse their scratch slots; PlacePhysical() re-places the merged
            // physical step so all live inputs and outputs get disjoint ranges,
            // and CheckQkvBiasRope verifies the final bound addresses.
            auto same_storage = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
              if (a == nullptr || b == nullptr) return false;
              const ggml_tensor* sa = storage(a);
              const ggml_tensor* sb = storage(b);
              if (sa == sb) return true;
              auto holder_of = [&](const ggml_tensor* r) -> TensorId {
                const auto it =
                    std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
                if (it == made_.end()) return {};
                const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
                const TensorId h = Within(tid);
                return h.valid() ? h : tid;
              };
              const TensorId ha = holder_of(sa);
              const TensorId hb = holder_of(sb);
              return ha.valid() && ha == hb;
            };
            const ggml_tensor* q_out = parsed->q_rope;
            const ggml_tensor* k_out = parsed->k_rope;
            const ggml_tensor* v_out = parsed->v_add;
            if (k_out != nullptr && same_storage(q_out, k_out)) return false;
            if (v_out != nullptr && same_storage(q_out, v_out)) return false;
            if (k_out != nullptr && v_out != nullptr && same_storage(k_out, v_out)) return false;
            const std::array<const ggml_tensor*, 3> outs{q_out, k_out, v_out};
            const std::array<const ggml_tensor*, 5> shared_in{
                parsed->q_rope->src[1], parsed->q_rope->src[2], parsed->q_bias, parsed->k_bias,
                parsed->v_bias};
            for (const ggml_tensor* out : outs) {
              if (out == nullptr) continue;
              for (const ggml_tensor* s_in : shared_in) {
                if (s_in != nullptr && same_storage(out, s_in)) return false;
              }
            }
            auto branch_alias_ok = [&](const ggml_tensor* out, const ggml_tensor* own_in,
                                       bool allow_inplace, const ggml_tensor* other1,
                                       const ggml_tensor* other2) -> bool {
              if (out == nullptr) return true;
              if (own_in != nullptr && same_storage(out, own_in) &&
                  (!allow_inplace || storage(out) != storage(own_in) ||
                   out->view_offs != own_in->view_offs))
                return false;
              if (other1 != nullptr && same_storage(out, other1)) return false;
              if (other2 != nullptr && same_storage(out, other2)) return false;
              return true;
            };
            if (!branch_alias_ok(q_out, parsed->q_in, parsed->q_conv == nullptr, parsed->k_in,
                                 parsed->v_in) ||
                !branch_alias_ok(k_out, parsed->k_in, parsed->k_conv == nullptr, parsed->q_in,
                                 parsed->v_in) ||
                !branch_alias_ok(v_out, parsed->v_in, true, parsed->q_in, parsed->k_in))
              return false;
            // Verify no intervening non-matched step hazards with our reads or writes.
            const std::size_t max_idx = cand_origins.back();
            std::array<const ggml_tensor*, 8> read_roots{};
            std::size_t n_reads = 0;
            auto add_read = [&](const ggml_tensor* t) {
              if (t != nullptr && n_reads < read_roots.size()) read_roots[n_reads++] = storage(t);
            };
            add_read(parsed->q_in);
            add_read(parsed->q_bias);
            add_read(parsed->q_rope->src[1]);
            add_read(parsed->q_rope->src[2]);
            if (parsed->k_rope != nullptr) {
              add_read(parsed->k_in);
              add_read(parsed->k_bias);
            }
            if (parsed->v_add != nullptr) {
              add_read(parsed->v_in);
              add_read(parsed->v_bias);
            }
            std::array<const ggml_tensor*, 7> write_roots{};
            std::size_t n_writes = 0;
            for (const ggml_tensor* cn : cnodes) write_roots[n_writes++] = storage(cn);
            for (std::size_t m = i + 1; m < max_idx; ++m) {
              if (consumed[m] || wanted[m].empty() || std::ranges::contains(cand_origins, m))
                continue;
              for (const ggml_tensor* wt : wanted[m]) {
                for (std::size_t r = 0; r < n_reads; ++r) {
                  if (same_storage(wt, read_roots[r])) return false;
                }
                for (std::size_t w = 0; w < n_writes; ++w) {
                  if (same_storage(wt, write_roots[w])) return false;
                }
                for (int s_i = 0; s_i < GGML_MAX_SRC; ++s_i) {
                  if (wt->src[s_i] == nullptr) continue;
                  for (std::size_t w = 0; w < n_writes; ++w) {
                    if (same_storage(wt->src[s_i], write_roots[w])) return false;
                  }
                }
              }
            }
            origins = std::move(cand_origins);
            return true;
          };
          const bool matched = (k_rope && v_add && try_candidate(true, true)) ||
                               (k_rope && try_candidate(true, false)) ||
                               (v_add && try_candidate(false, true)) || try_candidate(false, false);
          if (matched) {
            std::vector<ggml_tensor*> emit_nodes;
            emit_nodes.reserve(origins.size());
            for (const std::size_t idx : origins) emit_nodes.push_back(wanted[idx][0]);
            if (auto e = emit(kQkvBiasRopeName, std::move(emit_nodes), origins); !e) return e;
            continue;
          }
        }
      }
    }
    // 2b. ggml.cont (3D dim0-contiguous F32) + ggml.convert (F16) -> llmp.copy3d_f16.
    //     K and V Cont/Convert steps may be interleaved (Cont(K), Cont(V), Convert(K), Convert(V)),
    //     so search up to 4 real steps ahead for the sole reader ggml.convert of want[0],
    //     verifying no intervening step aliases cont or cpy storage.
    if (impl.name == "ggml.cont" && want.size() == 1) {
      std::optional<std::size_t> c_match;
      for (std::size_t probe = i, hops = 0; hops < 4; ++hops) {
        const auto nxt = next_real(probe);
        if (!nxt) break;
        probe = *nxt;
        if (registry_.at(plan_.steps[probe].implementation).name == "ggml.convert" &&
            wanted[probe].size() == 1 && dead_tensor(want[0], wanted[probe][0]) &&
            Copy3dF16Pairs(want[0], wanted[probe][0])) {
          const ggml_tensor* cpy_dst = storage(wanted[probe][0]);
          const ggml_tensor* cont_src = storage(want[0]->src[0]);
          bool safe_hoist = cpy_dst != cont_src;
          for (std::size_t mid = i + 1; safe_hoist && mid < probe; ++mid) {
            if (consumed[mid] || wanted[mid].empty()) continue;
            if (touches_storage(mid, cpy_dst) || touches_storage(mid, storage(want[0])))
              safe_hoist = false;
          }
          if (safe_hoist) {
            c_match = probe;
            break;
          }
        }
      }
      if (c_match) {
        const std::array origins{i, *c_match};
        if (auto e = emit(kCopy3dF16Name, {want[0], wanted[*c_match][0]}, origins); !e) return e;
        continue;
      }
      // 2b2. ggml.cont (transposed-01 dense F16/BF16/F32 weight view) +
      //      ggml.mul_mat -> llmp.mul_mat_transposed_w (reads weight directly
      //      with CUBLAS_OP_N, eliding the per-step transpose copy). Keep
      //      row-invariant verify plans on row-by-row MMVF (D-092), and keep
      //      cuBLAS on lane 0.
      if (!device_.row_invariant && !plan_.owner_row_invariant && plan_.steps[i].lane == 0) {
        if (const auto m_idx = next_real(i); m_idx && wanted[*m_idx].size() == 1 &&
                                             wanted[*m_idx][0]->op == GGML_OP_MUL_MAT &&
                                             dead_tensor(want[0], wanted[*m_idx][0]) &&
                                             MulMatTransposedWPairs(want[0], wanted[*m_idx][0])) {
          const std::array origins{i, *m_idx};
          if (auto e = emit(kMulMatTransposedWName, {want[0], wanted[*m_idx][0]}, origins); !e)
            return e;
          continue;
        }
      }
      // 2c. ggml.cont (2D transpose) + ggml.add (residual) + ggml.cont (2D transpose)
      //     -> llmp.transpose_add_transpose (keeps residual add live, elides first transpose).
      if (const auto a_idx = next_real(i);
          a_idx && registry_.at(plan_.steps[*a_idx].implementation).name == kAddName &&
          wanted[*a_idx].size() == 1 && dead_tensor(want[0], wanted[*a_idx][0])) {
        if (const auto t2_idx = next_real(*a_idx);
            t2_idx && registry_.at(plan_.steps[*t2_idx].implementation).name == "ggml.cont" &&
            wanted[*t2_idx].size() == 1 &&
            TransposeAddTransposePairs(want[0], wanted[*a_idx][0], wanted[*t2_idx][0])) {
          const std::array origins{i, *a_idx, *t2_idx};
          if (auto e = emit(kTransposeAddTransposeName,
                            {want[0], wanted[*a_idx][0], wanted[*t2_idx][0]}, origins);
              !e)
            return e;
          continue;
        }
      }
      // 2d. ggml.cont (4D dim0-contiguous F32) [+ independent converts] +
      //     ggml.mul_mat.cublas(F16 W, F32 X) + ggml.add(1D bias) -> 3-node
      //     llmp.mul_mat_cublas_bias (copies strided F32 directly to F16 scratch, eliding
      //     intermediate F32 cont + F32ToF16).
      if (want[0]->op == GGML_OP_CONT && want[0]->src[0] != nullptr &&
          want[0]->type == GGML_TYPE_F32 && want[0]->src[0]->type == GGML_TYPE_F32 &&
          want[0]->src[0]->ne[0] > 0 && (want[0]->src[0]->ne[0] & 3) == 0 &&
          want[0]->src[0]->nb[0] == sizeof(float) && (want[0]->src[0]->nb[1] % 16) == 0 &&
          (want[0]->src[0]->nb[2] % 16) == 0 && (want[0]->src[0]->nb[3] % 16) == 0 &&
          want[0]->src[0]->ne[0] == want[0]->ne[0] && want[0]->src[0]->ne[1] == want[0]->ne[1] &&
          want[0]->src[0]->ne[2] == want[0]->ne[2] && want[0]->src[0]->ne[3] == want[0]->ne[3] &&
          ggml_is_contiguous(want[0])) {
        std::vector<std::size_t> cont_convs;
        auto m_idx = next_real(i);
        while (m_idx && cont_convs.size() < 2 &&
               registry_.at(plan_.steps[*m_idx].implementation).name == "ggml.convert" &&
               wanted[*m_idx].size() == 1 && wanted[*m_idx][0]->op == GGML_OP_CPY &&
               wanted[*m_idx][0]->src[0] != nullptr) {
          const ggml_tensor* c_src = storage(wanted[*m_idx][0]->src[0]);
          const ggml_tensor* c_dst = storage(wanted[*m_idx][0]);
          if (c_src == storage(want[0]) || c_dst == storage(want[0]) ||
              c_dst == storage(want[0]->src[0]))
            break;
          cont_convs.push_back(*m_idx);
          m_idx = next_real(*m_idx);
        }
        if (m_idx && is_cublas_mm(*m_idx) && wanted[*m_idx][0]->src[0]->type == GGML_TYPE_F16 &&
            wanted[*m_idx][0]->src[1]->type == GGML_TYPE_F32 &&
            storage(wanted[*m_idx][0]->src[1]) == storage(want[0]) &&
            ggml_nelements(wanted[*m_idx][0]->src[1]) == ggml_nelements(want[0]) &&
            dead_tensor(want[0], wanted[*m_idx][0])) {
          if (const auto a_idx = next_real(*m_idx);
              a_idx && registry_.at(plan_.steps[*a_idx].implementation).name == kAddName &&
              wanted[*a_idx].size() == 1 && dead_tensor(wanted[*m_idx][0], wanted[*a_idx][0]) &&
              MulMatCublasBiasPairs(wanted[*m_idx][0], wanted[*a_idx][0])) {
            const auto g_idx = next_real(*a_idx);
            const bool is_gelu_next =
                g_idx && registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.unary" &&
                wanted[*g_idx].size() == 1 && dead_tensor(wanted[*a_idx][0], wanted[*g_idx][0]) &&
                (AddBiasGeluErfPairs(wanted[*a_idx][0], wanted[*g_idx][0]) ||
                 (wanted[*g_idx][0]->op == GGML_OP_UNARY &&
                  ggml_get_unary_op(wanted[*g_idx][0]) == GGML_UNARY_OP_GELU));
            if (!is_gelu_next) {
              for (const std::size_t ci : cont_convs) {
                const std::array c_one{ci};
                if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
              }
              const std::array origins{i, *m_idx, *a_idx};
              if (auto e = emit(kMulMatCublasBiasName,
                                {wanted[*m_idx][0], wanted[*a_idx][0], want[0]}, origins);
                  !e)
                return e;
              continue;
            }
          }
        }
      }
    }
    // 3. ggml.mul_mat.cublas(F16 W, F32 X) + ggml.add(1D bias)
    //    [+ ggml.unary(gelu_tanh) + ggml.mul_mat.cublas(F16 W2) + ggml.add(1D bias)
    //      -> llmp.mlp_gelu_f16]
    //    or -> llmp.mul_mat_cublas_bias (leaving add+gelu_erf for exact-erf fusions).
    // 3a'. A strided-batched F16 product with F32 activations planned on
    //     MMF takes cuBLAS back for the fold past 8 columns at batches of
    //     at most 16: there cuBLAS with the fold measured 1.0-1.35x MMF
    //     plus the copy, MMF's lead growing with the batch (a tie at 64,
    //     MMF ahead at 128) and holding at every batch up to 8 columns
    //     (RE-100).
    const auto folds_past_mmf = [&](const ggml_tensor* mm) {
      const bool mmf = plan_.steps[i].group == kMulMatGroupName
                           ? product(want[0]) == kMulMatTensorCore
                           : impl.name == kMulMatTensorCore;
      return mmf && StridedBatchedF16Gemm(mm) && mm->src[1]->type == GGML_TYPE_F32 &&
             mm->src[1]->ne[1] > 8 && mm->ne[2] <= 16 && CheckMulMatCublasOperands(mm);
    };
    const bool mmf_fold = want.size() == 1 && want[0] != nullptr && folds_past_mmf(want[0]);
    const bool cublas_mm = is_cublas_mm(i);
    if (cublas_mm || mmf_fold) {
      if (const auto a_idx = next_real(i);
          cublas_mm && a_idx && registry_.at(plan_.steps[*a_idx].implementation).name == kAddName &&
          wanted[*a_idx].size() == 1 && dead_tensor(want[0], wanted[*a_idx][0]) &&
          MulMatCublasBiasPairs(want[0], wanted[*a_idx][0])) {
        bool followed_by_gelu_erf = false;
        if (const auto g_idx = next_real(*a_idx);
            g_idx && registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.unary" &&
            wanted[*g_idx].size() == 1 && dead_tensor(wanted[*a_idx][0], wanted[*g_idx][0])) {
          const bool is_gelu_tanh = wanted[*g_idx][0]->op == GGML_OP_UNARY &&
                                    ggml_get_unary_op(wanted[*g_idx][0]) == GGML_UNARY_OP_GELU;
          const bool is_bf16_gelu_erf =
              want[0]->src[0]->type == GGML_TYPE_BF16 && wanted[*g_idx][0]->op == GGML_OP_UNARY &&
              ggml_get_unary_op(wanted[*g_idx][0]) == GGML_UNARY_OP_GELU_ERF;
          if (is_gelu_tanh || is_bf16_gelu_erf) {
            std::optional<std::size_t> bias2_conv;
            std::optional<std::size_t> gelu_bf16;
            auto m2_idx = next_real(*g_idx);
            if (m2_idx && registry_.at(plan_.steps[*m2_idx].implementation).name == kBf16Name &&
                wanted[*m2_idx].size() == 1 && wanted[*m2_idx][0]->src[0] != nullptr) {
              const ggml_tensor* b_in = wanted[*m2_idx][0]->src[0];
              while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
                b_in = b_in->view_src;
              if (b_in == wanted[*g_idx][0] && dead_tensor(wanted[*g_idx][0], wanted[*m2_idx][0])) {
                gelu_bf16 = m2_idx;
                m2_idx = next_real(*gelu_bf16);
              }
            }
            if (m2_idx &&
                registry_.at(plan_.steps[*m2_idx].implementation).name == "ggml.convert" &&
                wanted[*m2_idx].size() == 1 && wanted[*m2_idx][0]->op == GGML_OP_CPY &&
                wanted[*m2_idx][0]->src[0] != nullptr) {
              const ggml_tensor* c_src = storage(wanted[*m2_idx][0]->src[0]);
              const ggml_tensor* c_dst = storage(wanted[*m2_idx][0]);
              const ggml_tensor* x_s = storage(want[0]->src[1]);
              const ggml_tensor* w1_s = storage(want[0]->src[0]);
              const ggml_tensor* b1_s = storage(wanted[*a_idx][0]->src[1]);
              if (c_src != storage(want[0]) && c_src != storage(wanted[*a_idx][0]) &&
                  c_src != storage(wanted[*g_idx][0]) && c_dst != x_s && c_dst != w1_s &&
                  c_dst != b1_s && c_dst != storage(want[0]) &&
                  c_dst != storage(wanted[*a_idx][0]) && c_dst != storage(wanted[*g_idx][0])) {
                bias2_conv = m2_idx;
                m2_idx = next_real(*bias2_conv);
              }
            }
            if (m2_idx && is_cublas_mm(*m2_idx)) {
              if (const auto a2_idx = next_real(*m2_idx);
                  a2_idx && registry_.at(plan_.steps[*a2_idx].implementation).name == kAddName &&
                  wanted[*a2_idx].size() == 1 &&
                  (gelu_bf16 ? dead_tensor(wanted[*gelu_bf16][0], wanted[*m2_idx][0])
                             : dead_tensor(wanted[*g_idx][0], wanted[*m2_idx][0])) &&
                  dead_tensor(wanted[*m2_idx][0], wanted[*a2_idx][0]) &&
                  MlpGeluF16Pairs(want[0], wanted[*a_idx][0], wanted[*g_idx][0], wanted[*m2_idx][0],
                                  wanted[*a2_idx][0])) {
                if (bias2_conv) {
                  const std::array c_one{*bias2_conv};
                  if (auto e = emit("ggml.convert", wanted[*bias2_conv], c_one); !e) return e;
                }
                std::vector<std::size_t> origins{i, *a_idx, *g_idx, *m2_idx, *a2_idx};
                if (gelu_bf16) origins.push_back(*gelu_bf16);
                if (auto e = emit(kMlpGeluF16Name,
                                  {want[0], wanted[*a_idx][0], wanted[*g_idx][0],
                                   wanted[*m2_idx][0], wanted[*a2_idx][0]},
                                  origins);
                    !e)
                  return e;
                continue;
              }
            }
          }
          if (AddBiasGeluErfPairs(wanted[*a_idx][0], wanted[*g_idx][0])) {
            followed_by_gelu_erf = true;
          }
        }
        if (!followed_by_gelu_erf) {
          // 3a. Shared-input Q(+bias), K, V(+bias) -> llmp.qkv_cublas_f16 (converts X once).
          std::vector<std::size_t> qkv_convs;
          const auto skip_convs = [&](std::size_t from) -> std::optional<std::size_t> {
            auto p = next_real(from);
            while (p && qkv_convs.size() < 4 &&
                   registry_.at(plan_.steps[*p].implementation).name == "ggml.convert" &&
                   wanted[*p].size() == 1 && wanted[*p][0]->op == GGML_OP_CPY &&
                   wanted[*p][0]->src[0] != nullptr) {
              const ggml_tensor* c_src = storage(wanted[*p][0]->src[0]);
              const ggml_tensor* c_dst = storage(wanted[*p][0]);
              if (c_src == storage(want[0]) || c_src == storage(wanted[*a_idx][0]) ||
                  c_dst == storage(want[0]) || c_dst == storage(wanted[*a_idx][0]) ||
                  c_dst == storage(want[0]->src[0]) || c_dst == storage(want[0]->src[1]))
                break;
              qkv_convs.push_back(*p);
              p = next_real(*p);
            }
            return p;
          };
          const auto k_idx = skip_convs(*a_idx);
          const auto v_idx = (k_idx && is_cublas_mm(*k_idx)) ? skip_convs(*k_idx) : std::nullopt;
          const auto va_idx = (v_idx && is_cublas_mm(*v_idx)) ? skip_convs(*v_idx) : std::nullopt;
          if (k_idx && v_idx && va_idx &&
              registry_.at(plan_.steps[*va_idx].implementation).name == kAddName &&
              wanted[*va_idx].size() == 1 && dead_tensor(wanted[*v_idx][0], wanted[*va_idx][0]) &&
              QkvCublasF16Pairs(want[0], wanted[*a_idx][0], wanted[*k_idx][0], wanted[*v_idx][0],
                                wanted[*va_idx][0])) {
            bool safe_convs = true;
            for (const std::size_t ci : qkv_convs) {
              const ggml_tensor* c_src = storage(wanted[ci][0]->src[0]);
              const ggml_tensor* c_dst = storage(wanted[ci][0]);
              if (c_src == storage(wanted[*k_idx][0]) || c_src == storage(wanted[*v_idx][0]) ||
                  c_src == storage(wanted[*va_idx][0]) || c_dst == storage(wanted[*k_idx][0]) ||
                  c_dst == storage(wanted[*v_idx][0]) || c_dst == storage(wanted[*va_idx][0])) {
                safe_convs = false;
                break;
              }
            }
            if (safe_convs) {
              for (const std::size_t ci : qkv_convs) {
                const std::array c_one{ci};
                if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
              }
              // Optionally absorb immediately-following F32->F16 converts of K and V
              // so cuBLASLt writes F16 K/V directly without F32 round-trip.
              const auto c1 = next_real(*va_idx);
              const auto c2 = c1 ? next_real(*c1) : std::nullopt;
              if (c1 && c2 &&
                  registry_.at(plan_.steps[*c1].implementation).name == "ggml.convert" &&
                  registry_.at(plan_.steps[*c2].implementation).name == "ggml.convert" &&
                  wanted[*c1].size() == 1 && wanted[*c2].size() == 1 &&
                  wanted[*c1][0]->op == GGML_OP_CPY && wanted[*c2][0]->op == GGML_OP_CPY &&
                  wanted[*c1][0]->type == GGML_TYPE_F16 && wanted[*c2][0]->type == GGML_TYPE_F16 &&
                  wanted[*c1][0]->src[0] != nullptr && wanted[*c2][0]->src[0] != nullptr &&
                  ggml_is_contiguous(wanted[*c1][0]) && ggml_is_contiguous(wanted[*c2][0]) &&
                  ggml_is_contiguous(wanted[*c1][0]->src[0]) &&
                  ggml_is_contiguous(wanted[*c2][0]->src[0])) {
                std::size_t kc_idx = 0;
                std::size_t vc_idx = 0;
                bool matched_kv = false;
                if (storage(wanted[*c1][0]->src[0]) == storage(wanted[*k_idx][0]) &&
                    storage(wanted[*c2][0]->src[0]) == storage(wanted[*va_idx][0])) {
                  kc_idx = *c1;
                  vc_idx = *c2;
                  matched_kv = true;
                } else if (storage(wanted[*c2][0]->src[0]) == storage(wanted[*k_idx][0]) &&
                           storage(wanted[*c1][0]->src[0]) == storage(wanted[*va_idx][0])) {
                  kc_idx = *c2;
                  vc_idx = *c1;
                  matched_kv = true;
                }
                if (matched_kv && dead_tensor(wanted[*k_idx][0], wanted[kc_idx][0]) &&
                    dead_tensor(wanted[*va_idx][0], wanted[vc_idx][0]) &&
                    ggml_nelements(wanted[kc_idx][0]) == ggml_nelements(wanted[*k_idx][0]) &&
                    ggml_nelements(wanted[vc_idx][0]) == ggml_nelements(wanted[*va_idx][0])) {
                  const std::array origins{i, *a_idx, *k_idx, *v_idx, *va_idx, kc_idx, vc_idx};
                  if (auto e =
                          emit(kQkvCublasF16Name,
                               {want[0], wanted[*a_idx][0], wanted[*k_idx][0], wanted[*v_idx][0],
                                wanted[*va_idx][0], wanted[kc_idx][0], wanted[vc_idx][0]},
                               origins);
                      !e)
                    return e;
                  continue;
                }
              }
              const std::array origins{i, *a_idx, *k_idx, *v_idx, *va_idx};
              if (auto e = emit(kQkvCublasF16Name,
                                {want[0], wanted[*a_idx][0], wanted[*k_idx][0], wanted[*v_idx][0],
                                 wanted[*va_idx][0]},
                                origins);
                  !e)
                return e;
              continue;
            }
          }
          const std::array origins{i, *a_idx};
          if (auto e = emit(kMulMatCublasBiasName, {want[0], wanted[*a_idx][0]}, origins); !e)
            return e;
          continue;
        }
      }
      // 3a. Strided-batched ggml.mul_mat.cublas + Permute({0, 2, 1, 3}) + Cont ->
      //     single strided ggml.mul_mat.cublas writing directly into Cont's
      //     [m, heads, n, 1] buffer (ldc = m * heads, strideC = m; zero-copy,
      //     bit-exact, eliminates Copy4dContigDim0Vec4Kernel).
      const bool exact_cublas_mm =
          impl.name == kMulMatCublas ||
          (plan_.steps[i].group == kMulMatGroupName && product(want[0]) == kMulMatCublas) ||
          mmf_fold;
      if (exact_cublas_mm) {
        ggml_tensor* mm = want[0];
        if (mm != nullptr && mm->op == GGML_OP_MUL_MAT && mm->ne[2] > 1 && mm->ne[3] == 1 &&
            ggml_is_contiguous(mm) && mm->src[0] != nullptr && mm->src[1] != nullptr &&
            mm->src[0]->ne[2] == mm->src[1]->ne[2] && mm->src[0]->ne[3] == 1 &&
            mm->src[1]->ne[3] == 1 && ggml_is_contiguous_2(mm->src[0]) &&
            ggml_is_contiguous_2(mm->src[1])) {
          if (const auto c_idx = next_real(i);
              c_idx && registry_.at(plan_.steps[*c_idx].implementation).name == kContName &&
              wanted[*c_idx].size() == 1) {
            ggml_tensor* cont = wanted[*c_idx][0];
            const ggml_tensor* perm = cont != nullptr ? cont->src[0] : nullptr;
            const std::size_t el = ggml_type_size(mm->type);
            const bool saved_mm = std::ranges::any_of(out_.saves, [&](const auto& s) {
              return s.source.valid() && made_.at(s.source.v) != nullptr &&
                     storage(made_.at(s.source.v)) == mm;
            });
            if (cont != nullptr && cont->op == GGML_OP_CONT && cont->view_src == nullptr &&
                cont->type == mm->type && ggml_is_contiguous(cont) && perm != nullptr &&
                perm->op == GGML_OP_PERMUTE && perm->view_src == mm && perm->src[0] == mm &&
                perm->view_offs == 0 && perm->ne[0] == mm->ne[0] && perm->ne[1] == mm->ne[2] &&
                perm->ne[2] == mm->ne[1] && perm->ne[3] == 1 && perm->nb[0] == mm->nb[0] &&
                perm->nb[1] == mm->nb[2] && perm->nb[2] == mm->nb[1] && perm->nb[3] == mm->nb[3] &&
                ggml_are_same_shape(cont, perm) && !saved_mm && dead_tensor(mm, cont) &&
                !overlaps(cont, mm->src[0], false) && !overlaps(cont, mm->src[1], false) &&
                el != 0 &&
                cont->nb[2] / el <=
                    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
              mm->nb[1] = cont->nb[2];
              mm->nb[2] = cont->nb[1];
              mm->nb[3] = cont->nb[3];
              elided_.emplace_back(mm, cont);
              const std::array origins{i, *c_idx};
              if (auto e = emit(kMulMatCublas, {mm}, origins); !e) return e;
              continue;
            }
          }
        }
      }
    }
    // 3b. llmp.mul_mat.mmvf_rows (F16, N in 1..8) [+ independent bias convert] + ggml.add (1D bias)
    //     -> llmp.mul_mat_f16_vec_bias.
    if ((impl.name == kMulMatVecFRows || plan_.steps[i].group == kMulMatGroupName) &&
        want.size() == 1) {
      bool is_mmvf_rows = impl.name == kMulMatVecFRows;
      if (!is_mmvf_rows) {
        const auto resolved = product(want[0]);
        is_mmvf_rows = resolved.has_value() && *resolved == kMulMatVecFRows;
      }
      if (is_mmvf_rows) {
        std::optional<std::size_t> bias_conv;
        auto a_idx = next_real(i);
        if (a_idx && registry_.at(plan_.steps[*a_idx].implementation).name == "ggml.convert" &&
            wanted[*a_idx].size() == 1 && wanted[*a_idx][0]->op == GGML_OP_CPY &&
            wanted[*a_idx][0]->src[0] != nullptr) {
          const ggml_tensor* c_src = storage(wanted[*a_idx][0]->src[0]);
          const ggml_tensor* c_dst = storage(wanted[*a_idx][0]);
          if (c_src != storage(want[0]) && c_dst != storage(want[0]) &&
              c_dst != storage(want[0]->src[0]) && c_dst != storage(want[0]->src[1])) {
            bias_conv = a_idx;
            a_idx = next_real(*bias_conv);
          }
        }
        if (a_idx && registry_.at(plan_.steps[*a_idx].implementation).name == kAddName &&
            wanted[*a_idx].size() == 1 && dead_tensor(want[0], wanted[*a_idx][0]) &&
            MulMatF16VecBiasPairs(want[0], wanted[*a_idx][0])) {
          if (bias_conv) {
            const std::array c_one{*bias_conv};
            if (auto e = emit("ggml.convert", wanted[*bias_conv], c_one); !e) return e;
          }
          const std::array origins{i, *a_idx};
          if (auto e = emit(kMulMatF16VecBiasName, {want[0], wanted[*a_idx][0]}, origins); !e)
            return e;
          continue;
        }
      }
    }
    // 4. Packed same-shape F32 ggml.add [+ independent converts] + ggml.norm + ggml.mul + ggml.add
    //    -> llmp.add_layer_norm_affine (keeps residual add live), else -> llmp.add_vec4.
    if (impl.name == kAddName && want.size() == 1 && AddVec4Pairs(want[0])) {
      std::vector<std::size_t> hoisted_convs;
      auto probe = next_real(i);
      while (probe && hoisted_convs.size() < 2 &&
             registry_.at(plan_.steps[*probe].implementation).name == "ggml.convert" &&
             wanted[*probe].size() == 1 && wanted[*probe][0]->op == GGML_OP_CPY &&
             wanted[*probe][0]->src[0] != nullptr) {
        const ggml_tensor* c_src = storage(wanted[*probe][0]->src[0]);
        const ggml_tensor* c_dst = storage(wanted[*probe][0]);
        if (c_src == storage(want[0]) || c_dst == storage(want[0]) ||
            c_dst == storage(want[0]->src[0]) || c_dst == storage(want[0]->src[1])) {
          break;
        }
        hoisted_convs.push_back(*probe);
        probe = next_real(*probe);
      }
      if (probe && registry_.at(plan_.steps[*probe].implementation).name == "ggml.norm" &&
          wanted[*probe].size() == 1) {
        const auto m_idx = next_real(*probe);
        const auto a_idx = m_idx ? next_real(*m_idx) : std::nullopt;
        if (m_idx && a_idx && registry_.at(plan_.steps[*m_idx].implementation).name == kMulName &&
            registry_.at(plan_.steps[*a_idx].implementation).name == kAddName &&
            wanted[*m_idx].size() == 1 && wanted[*a_idx].size() == 1 &&
            mul_dead(*probe, wanted[*probe][0], wanted[*m_idx][0]) &&
            mul_dead(*m_idx, wanted[*m_idx][0], wanted[*a_idx][0]) &&
            AddLayerNormAffinePairs(want[0], wanted[*probe][0], wanted[*m_idx][0],
                                    wanted[*a_idx][0])) {
          for (const std::size_t ci : hoisted_convs) {
            const std::array c_one{ci};
            if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
          }
          ggml_tensor* ln_res = want[0];
          ggml_tensor* ln_norm = wanted[*probe][0];
          ggml_tensor* ln_mul = wanted[*m_idx][0];
          ggml_tensor* ln_add = wanted[*a_idx][0];
          const ggml_tensor* ln_add_s = storage(ln_add);
          const ggml_tensor* ln_res_s = storage(ln_res);
          const ggml_tensor* ln_w_s =
              storage(ln_mul->src[0] == ln_norm ? ln_mul->src[1] : ln_mul->src[0]);
          const ggml_tensor* ln_b_s =
              storage(ln_add->src[0] == ln_mul ? ln_add->src[1] : ln_add->src[0]);
          std::vector<std::size_t> post_ln_convs;
          auto after_ln = next_real(*a_idx);
          while (after_ln && post_ln_convs.size() < 4 &&
                 registry_.at(plan_.steps[*after_ln].implementation).name == "ggml.convert" &&
                 wanted[*after_ln].size() == 1 && wanted[*after_ln][0]->op == GGML_OP_CPY &&
                 wanted[*after_ln][0]->src[0] != nullptr) {
            const ggml_tensor* c_src = storage(wanted[*after_ln][0]->src[0]);
            const ggml_tensor* c_dst = storage(wanted[*after_ln][0]);
            if (c_src == ln_add_s || c_src == ln_res_s || c_dst == ln_add_s || c_dst == ln_res_s ||
                c_dst == storage(ln_res->src[0]) || c_dst == storage(ln_res->src[1]) ||
                c_dst == ln_w_s || c_dst == ln_b_s)
              break;
            post_ln_convs.push_back(*after_ln);
            after_ln = next_real(*after_ln);
          }
          const auto ln_dead_for = [&](std::initializer_list<const ggml_tensor*> consumers) {
            for (const TensorId o : p_.outputs())
              if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == ln_add_s) return false;
            for (const TensorId k : p_.keep())
              if (made_.at(k.v) != nullptr && storage(made_.at(k.v)) == ln_add_s) return false;
            for (const auto& step_nodes : wanted) {
              for (const ggml_tensor* n : step_nodes) {
                if (n == nullptr) continue;
                bool is_consumer = false;
                for (const ggml_tensor* c : consumers) {
                  if (n == c) {
                    is_consumer = true;
                    break;
                  }
                }
                if (is_consumer) continue;
                for (const auto* s_node : n->src) {
                  if (storage(s_node) == ln_add_s) return false;
                }
                if (storage(n->view_src) == ln_add_s) return false;
              }
            }
            return true;
          };
          if (after_ln && is_cublas_mm(*after_ln) &&
              storage(wanted[*after_ln][0]->src[1]) == ln_add_s &&
              ggml_nelements(wanted[*after_ln][0]->src[1]) == ggml_nelements(ln_add)) {
            const std::size_t mm_i = *after_ln;
            if (const auto mm_a = next_real(mm_i);
                mm_a && registry_.at(plan_.steps[*mm_a].implementation).name == kAddName &&
                wanted[*mm_a].size() == 1 && dead_tensor(wanted[mm_i][0], wanted[*mm_a][0]) &&
                MulMatCublasBiasPairs(wanted[mm_i][0], wanted[*mm_a][0])) {
              // 1. AddLayerNormAffine + MlpGeluF16 -> 9-node llmp.mlp_gelu_f16.
              if (const auto g_idx = next_real(*mm_a);
                  g_idx && registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.unary" &&
                  wanted[*g_idx].size() == 1 && wanted[*g_idx][0]->op == GGML_OP_UNARY &&
                  ggml_get_unary_op(wanted[*g_idx][0]) == GGML_UNARY_OP_GELU &&
                  dead_tensor(wanted[*mm_a][0], wanted[*g_idx][0]) &&
                  ln_dead_for({wanted[mm_i][0]})) {
                auto m2_idx = next_real(*g_idx);
                std::optional<std::size_t> bias2_conv;
                if (m2_idx &&
                    registry_.at(plan_.steps[*m2_idx].implementation).name == "ggml.convert" &&
                    wanted[*m2_idx].size() == 1 && wanted[*m2_idx][0]->op == GGML_OP_CPY &&
                    wanted[*m2_idx][0]->src[0] != nullptr) {
                  const ggml_tensor* c_src = storage(wanted[*m2_idx][0]->src[0]);
                  const ggml_tensor* c_dst = storage(wanted[*m2_idx][0]);
                  if (c_src != ln_add_s && c_src != ln_res_s && c_src != storage(wanted[mm_i][0]) &&
                      c_src != storage(wanted[*mm_a][0]) && c_src != storage(wanted[*g_idx][0]) &&
                      c_dst != ln_add_s && c_dst != ln_res_s && c_dst != storage(ln_res->src[0]) &&
                      c_dst != storage(ln_res->src[1]) && c_dst != ln_w_s && c_dst != ln_b_s &&
                      c_dst != storage(wanted[mm_i][0]) && c_dst != storage(wanted[*mm_a][0]) &&
                      c_dst != storage(wanted[*g_idx][0]) &&
                      c_dst != storage(wanted[mm_i][0]->src[0]) &&
                      c_dst != storage(wanted[*mm_a][0]->src[1])) {
                    bias2_conv = m2_idx;
                    m2_idx = next_real(*bias2_conv);
                  }
                }
                if (m2_idx && is_cublas_mm(*m2_idx)) {
                  if (const auto a2_idx = next_real(*m2_idx);
                      a2_idx &&
                      registry_.at(plan_.steps[*a2_idx].implementation).name == kAddName &&
                      wanted[*a2_idx].size() == 1 &&
                      dead_tensor(wanted[*g_idx][0], wanted[*m2_idx][0]) &&
                      dead_tensor(wanted[*m2_idx][0], wanted[*a2_idx][0]) &&
                      wanted[mm_i][0]->src[0]->type == GGML_TYPE_F16 &&
                      wanted[mm_i][0]->src[1]->type == GGML_TYPE_F32 &&
                      MlpGeluF16Pairs(wanted[mm_i][0], wanted[*mm_a][0], wanted[*g_idx][0],
                                      wanted[*m2_idx][0], wanted[*a2_idx][0])) {
                    for (const std::size_t ci : post_ln_convs) {
                      const std::array c_one{ci};
                      if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
                    }
                    if (bias2_conv) {
                      const std::array c_one{*bias2_conv};
                      if (auto e = emit("ggml.convert", wanted[*bias2_conv], c_one); !e) return e;
                    }
                    const std::array origins{i,     *probe, *m_idx,  *a_idx, mm_i,
                                             *mm_a, *g_idx, *m2_idx, *a2_idx};
                    if (auto e = emit(kMlpGeluF16Name,
                                      {wanted[mm_i][0], wanted[*mm_a][0], wanted[*g_idx][0],
                                       wanted[*m2_idx][0], wanted[*a2_idx][0], ln_res, ln_norm,
                                       ln_mul, ln_add},
                                      origins);
                        !e)
                      return e;
                    continue;
                  }
                }
              }
              // 2. AddLayerNormAffine + QkvCublasF16 -> 9- or 11-node llmp.qkv_cublas_f16.
              std::vector<std::size_t> qkv_convs;
              const auto skip_qkv_convs = [&](std::size_t from) -> std::optional<std::size_t> {
                auto p = next_real(from);
                while (p && qkv_convs.size() < 4 &&
                       registry_.at(plan_.steps[*p].implementation).name == "ggml.convert" &&
                       wanted[*p].size() == 1 && wanted[*p][0]->op == GGML_OP_CPY &&
                       wanted[*p][0]->src[0] != nullptr) {
                  const ggml_tensor* c_src = storage(wanted[*p][0]->src[0]);
                  const ggml_tensor* c_dst = storage(wanted[*p][0]);
                  const ggml_tensor* q_bias_s = storage(wanted[*mm_a][0]->src[0] == wanted[mm_i][0]
                                                            ? wanted[*mm_a][0]->src[1]
                                                            : wanted[*mm_a][0]->src[0]);
                  if (c_src == ln_add_s || c_src == ln_res_s || c_src == storage(wanted[mm_i][0]) ||
                      c_src == storage(wanted[*mm_a][0]) || c_dst == ln_add_s ||
                      c_dst == ln_res_s || c_dst == storage(ln_res->src[0]) ||
                      c_dst == storage(ln_res->src[1]) || c_dst == ln_w_s || c_dst == ln_b_s ||
                      c_dst == storage(wanted[mm_i][0]) || c_dst == storage(wanted[*mm_a][0]) ||
                      c_dst == storage(wanted[mm_i][0]->src[0]) || c_dst == q_bias_s)
                    break;
                  qkv_convs.push_back(*p);
                  p = next_real(*p);
                }
                return p;
              };
              const auto k_idx = skip_qkv_convs(*mm_a);
              const auto v_idx =
                  (k_idx && is_cublas_mm(*k_idx)) ? skip_qkv_convs(*k_idx) : std::nullopt;
              const auto va_idx =
                  (v_idx && is_cublas_mm(*v_idx)) ? skip_qkv_convs(*v_idx) : std::nullopt;
              if (k_idx && v_idx && va_idx &&
                  registry_.at(plan_.steps[*va_idx].implementation).name == kAddName &&
                  wanted[*va_idx].size() == 1 &&
                  dead_tensor(wanted[*v_idx][0], wanted[*va_idx][0]) &&
                  QkvCublasF16Pairs(wanted[mm_i][0], wanted[*mm_a][0], wanted[*k_idx][0],
                                    wanted[*v_idx][0], wanted[*va_idx][0]) &&
                  ln_dead_for({wanted[mm_i][0], wanted[*k_idx][0], wanted[*v_idx][0]})) {
                bool safe_convs = true;
                for (const std::size_t ci : qkv_convs) {
                  const ggml_tensor* c_src = storage(wanted[ci][0]->src[0]);
                  const ggml_tensor* c_dst = storage(wanted[ci][0]);
                  if (c_src == storage(wanted[*k_idx][0]) || c_src == storage(wanted[*v_idx][0]) ||
                      c_src == storage(wanted[*va_idx][0]) || c_dst == storage(wanted[*k_idx][0]) ||
                      c_dst == storage(wanted[*v_idx][0]) || c_dst == storage(wanted[*va_idx][0])) {
                    safe_convs = false;
                    break;
                  }
                }
                if (safe_convs) {
                  for (const std::size_t ci : post_ln_convs) {
                    const std::array c_one{ci};
                    if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
                  }
                  for (const std::size_t ci : qkv_convs) {
                    const std::array c_one{ci};
                    if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
                  }
                  const auto c1 = next_real(*va_idx);
                  const auto c2 = c1 ? next_real(*c1) : std::nullopt;
                  if (c1 && c2 &&
                      registry_.at(plan_.steps[*c1].implementation).name == "ggml.convert" &&
                      registry_.at(plan_.steps[*c2].implementation).name == "ggml.convert" &&
                      wanted[*c1].size() == 1 && wanted[*c2].size() == 1 &&
                      wanted[*c1][0]->op == GGML_OP_CPY && wanted[*c2][0]->op == GGML_OP_CPY &&
                      wanted[*c1][0]->type == GGML_TYPE_F16 &&
                      wanted[*c2][0]->type == GGML_TYPE_F16 && wanted[*c1][0]->src[0] != nullptr &&
                      wanted[*c2][0]->src[0] != nullptr && ggml_is_contiguous(wanted[*c1][0]) &&
                      ggml_is_contiguous(wanted[*c2][0]) &&
                      ggml_is_contiguous(wanted[*c1][0]->src[0]) &&
                      ggml_is_contiguous(wanted[*c2][0]->src[0])) {
                    std::size_t kc_idx = 0;
                    std::size_t vc_idx = 0;
                    bool matched_kv = false;
                    if (storage(wanted[*c1][0]->src[0]) == storage(wanted[*k_idx][0]) &&
                        storage(wanted[*c2][0]->src[0]) == storage(wanted[*va_idx][0])) {
                      kc_idx = *c1;
                      vc_idx = *c2;
                      matched_kv = true;
                    } else if (storage(wanted[*c2][0]->src[0]) == storage(wanted[*k_idx][0]) &&
                               storage(wanted[*c1][0]->src[0]) == storage(wanted[*va_idx][0])) {
                      kc_idx = *c2;
                      vc_idx = *c1;
                      matched_kv = true;
                    }
                    if (matched_kv && dead_tensor(wanted[*k_idx][0], wanted[kc_idx][0]) &&
                        dead_tensor(wanted[*va_idx][0], wanted[vc_idx][0]) &&
                        ggml_nelements(wanted[kc_idx][0]) == ggml_nelements(wanted[*k_idx][0]) &&
                        ggml_nelements(wanted[vc_idx][0]) == ggml_nelements(wanted[*va_idx][0])) {
                      const std::array origins{i,      *probe, *m_idx,  *a_idx, mm_i,  *mm_a,
                                               *k_idx, *v_idx, *va_idx, kc_idx, vc_idx};
                      if (auto e = emit(kQkvCublasF16Name,
                                        {wanted[mm_i][0], wanted[*mm_a][0], wanted[*k_idx][0],
                                         wanted[*v_idx][0], wanted[*va_idx][0], wanted[kc_idx][0],
                                         wanted[vc_idx][0], ln_res, ln_norm, ln_mul, ln_add},
                                        origins);
                          !e)
                        return e;
                      continue;
                    }
                  }
                  const std::array origins{i,     *probe, *m_idx, *a_idx, mm_i,
                                           *mm_a, *k_idx, *v_idx, *va_idx};
                  if (auto e = emit(
                          kQkvCublasF16Name,
                          {wanted[mm_i][0], wanted[*mm_a][0], wanted[*k_idx][0], wanted[*v_idx][0],
                           wanted[*va_idx][0], ln_res, ln_norm, ln_mul, ln_add},
                          origins);
                      !e)
                    return e;
                  continue;
                }
              }
            }
          }
          if (after_ln && registry_.at(plan_.steps[*after_ln].implementation).name == kBf16Name &&
              wanted[*after_ln].size() == 1 && ln_dead_for({wanted[*after_ln][0]}) &&
              AddLayerNormAffinePairs(ln_res, ln_norm, ln_mul, ln_add, nullptr,
                                      wanted[*after_ln][0])) {
            for (const std::size_t ci : post_ln_convs) {
              const std::array c_one{ci};
              if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
            }
            const std::array origins{i, *probe, *m_idx, *a_idx, *after_ln};
            if (auto e = emit(kAddLayerNormAffineName,
                              {ln_res, ln_norm, ln_mul, ln_add, wanted[*after_ln][0]}, origins);
                !e)
              return e;
            continue;
          }
          const std::array origins{i, *probe, *m_idx, *a_idx};
          if (auto e = emit(kAddLayerNormAffineName, {ln_res, ln_norm, ln_mul, ln_add}, origins);
              !e)
            return e;
          continue;
        }
      }
      const auto nr = next_real(i);
      if (nr && registry_.at(plan_.steps[*nr].implementation).name == kBf16Name &&
          wanted[*nr].size() == 1 && dead_tensor(want[0], wanted[*nr][0]) &&
          AddBf16Pairs(want[0], wanted[*nr][0])) {
        const std::array origins{i, *nr};
        if (auto e = emit(kAddBf16Name, {want[0], wanted[*nr][0]}, origins); !e) return e;
        continue;
      }
      const bool paired_ahead =
          nr && (registry_.at(plan_.steps[*nr].implementation).name == kRmsNormMulFused ||
                 registry_.at(plan_.steps[*nr].implementation).name == kRmsNormName);
      if (!paired_ahead) {
        if (auto e = emit(kAddVec4Name, std::move(want), one); !e) return e;
        continue;
      }
    }
    // 5. Contiguous F32 ggml.clamp fusions:
    //    - clamp -> llmp.bf16 -> llmp.clamp_bf16
    //    - clamp -> rms_norm [-> mul] -> llmp.clamp_rms_norm
    //    - clamp + clamp -> glu -> clamp -> llmp.bf16 -> llmp.glu_clamp_bf16
    if (impl.name == kClampName && want.size() == 1) {
      if (const auto b_idx = next_real(i); b_idx) {
        const auto& b_name = registry_.at(plan_.steps[*b_idx].implementation).name;
        if (b_name == kBf16Name && wanted[*b_idx].size() == 1 &&
            dead_tensor(want[0], wanted[*b_idx][0]) && ClampBf16Pairs(want[0], wanted[*b_idx][0])) {
          const std::array origins{i, *b_idx};
          if (auto e = emit(kClampBf16Name, {want[0], wanted[*b_idx][0]}, origins); !e) return e;
          continue;
        }
        if (b_name == kRmsNormMulFused && wanted[*b_idx].size() == 2 &&
            dead_tensor(want[0], wanted[*b_idx][0]) &&
            ClampRmsNormPairs(want[0], wanted[*b_idx][0], wanted[*b_idx][1])) {
          const std::array origins{i, *b_idx};
          if (auto e =
                  emit(kClampRmsNormName, {want[0], wanted[*b_idx][0], wanted[*b_idx][1]}, origins);
              !e)
            return e;
          continue;
        }
        if (b_name == kRmsNormName && wanted[*b_idx].size() == 1 &&
            dead_tensor(want[0], wanted[*b_idx][0]) &&
            ClampRmsNormPairs(want[0], wanted[*b_idx][0], nullptr)) {
          const std::array origins{i, *b_idx};
          if (auto e = emit(kClampRmsNormName, {want[0], wanted[*b_idx][0]}, origins); !e) return e;
          continue;
        }
        if (b_name == kClampName && wanted[*b_idx].size() == 1) {
          const auto g_idx = next_real(*b_idx);
          const auto oc_idx = g_idx ? next_real(*g_idx) : std::nullopt;
          const auto bf_idx = oc_idx ? next_real(*oc_idx) : std::nullopt;
          if (g_idx && oc_idx && bf_idx &&
              (registry_.at(plan_.steps[*g_idx].implementation).name == kGeGluName ||
               registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.swiglu") &&
              registry_.at(plan_.steps[*oc_idx].implementation).name == kClampName &&
              registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
              wanted[*g_idx].size() == 1 && wanted[*oc_idx].size() == 1 &&
              wanted[*bf_idx].size() == 1 && dead_tensor(want[0], wanted[*g_idx][0]) &&
              dead_tensor(wanted[*b_idx][0], wanted[*g_idx][0]) &&
              dead_tensor(wanted[*g_idx][0], wanted[*oc_idx][0]) &&
              dead_tensor(wanted[*oc_idx][0], wanted[*bf_idx][0]) &&
              GluClampBf16Pairs(want[0], wanted[*b_idx][0], wanted[*g_idx][0], wanted[*oc_idx][0],
                                wanted[*bf_idx][0])) {
            const std::array origins{i, *b_idx, *g_idx, *oc_idx, *bf_idx};
            if (auto e = emit(kGluClampBf16Name,
                              {want[0], wanted[*b_idx][0], wanted[*g_idx][0], wanted[*oc_idx][0],
                               wanted[*bf_idx][0]},
                              origins);
                !e)
              return e;
            continue;
          }
        }
        // Also handle gate_clamp -> independent_gemm -> up_clamp -> glu -> out_clamp -> bf16.
        if (wanted[*b_idx].size() == 1 &&
            (b_name == kGemmBf16Name || b_name == kGemmBf16LtName || b_name == kMulMatCublas)) {
          ggml_tensor* mm = wanted[*b_idx][0];
          const auto c_idx = next_real(*b_idx);
          const auto g_idx = c_idx ? next_real(*c_idx) : std::nullopt;
          const auto oc_idx = g_idx ? next_real(*g_idx) : std::nullopt;
          const auto bf_idx = oc_idx ? next_real(*oc_idx) : std::nullopt;
          if (c_idx && g_idx && oc_idx && bf_idx &&
              registry_.at(plan_.steps[*c_idx].implementation).name == kClampName &&
              (registry_.at(plan_.steps[*g_idx].implementation).name == kGeGluName ||
               registry_.at(plan_.steps[*g_idx].implementation).name == "ggml.swiglu") &&
              registry_.at(plan_.steps[*oc_idx].implementation).name == kClampName &&
              registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
              wanted[*c_idx].size() == 1 && wanted[*g_idx].size() == 1 &&
              wanted[*oc_idx].size() == 1 && wanted[*bf_idx].size() == 1 && mm->src[0] != nullptr &&
              mm->src[1] != nullptr && !overlaps(mm->src[0], want[0], false) &&
              !overlaps(mm->src[1], want[0], false) && !overlaps(mm, want[0]->src[0], false) &&
              !overlaps(mm, want[0], false) && dead_tensor(want[0], wanted[*g_idx][0]) &&
              dead_tensor(wanted[*c_idx][0], wanted[*g_idx][0]) &&
              dead_tensor(wanted[*g_idx][0], wanted[*oc_idx][0]) &&
              dead_tensor(wanted[*oc_idx][0], wanted[*bf_idx][0]) &&
              GluClampBf16Pairs(want[0], wanted[*c_idx][0], wanted[*g_idx][0], wanted[*oc_idx][0],
                                wanted[*bf_idx][0])) {
            const std::array mm_origin{*b_idx};
            if (auto e = emit(b_name, {mm}, mm_origin); !e) return e;
            const std::array origins{i, *c_idx, *g_idx, *oc_idx, *bf_idx};
            if (auto e = emit(kGluClampBf16Name,
                              {want[0], wanted[*c_idx][0], wanted[*g_idx][0], wanted[*oc_idx][0],
                               wanted[*bf_idx][0]},
                              origins);
                !e)
              return e;
            continue;
          }
        }
      }
    }
    // 5b. Un-clamped GLU -> ggml.clamp -> llmp.bf16 -> llmp.glu_clamp_bf16.
    if ((impl.name == kGeGluName || impl.name == "ggml.swiglu") && want.size() == 1) {
      const auto oc_idx = next_real(i);
      const auto bf_idx = oc_idx ? next_real(*oc_idx) : std::nullopt;
      if (oc_idx && bf_idx &&
          registry_.at(plan_.steps[*oc_idx].implementation).name == kClampName &&
          registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
          wanted[*oc_idx].size() == 1 && wanted[*bf_idx].size() == 1 &&
          dead_tensor(want[0], wanted[*oc_idx][0]) &&
          dead_tensor(wanted[*oc_idx][0], wanted[*bf_idx][0]) &&
          GluClampBf16Pairs(nullptr, nullptr, want[0], wanted[*oc_idx][0], wanted[*bf_idx][0])) {
        const std::array origins{i, *oc_idx, *bf_idx};
        if (auto e =
                emit(kGluClampBf16Name, {want[0], wanted[*oc_idx][0], wanted[*bf_idx][0]}, origins);
            !e)
          return e;
        continue;
      }
      if (impl.name == "ggml.swiglu" && oc_idx && bf_idx &&
          registry_.at(plan_.steps[*oc_idx].implementation).name == kConcatName &&
          registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
          wanted[*oc_idx].size() == 1 && wanted[*bf_idx].size() == 1 &&
          dead_tensor(want[0], wanted[*oc_idx][0]) &&
          dead_tensor(wanted[*oc_idx][0], wanted[*bf_idx][0]) &&
          ConcatSwiGluBf16Pairs(want[0], wanted[*oc_idx][0], wanted[*bf_idx][0])) {
        const std::array origins{i, *oc_idx, *bf_idx};
        if (auto e = emit(kConcatSwiGluBf16Name, {want[0], wanted[*oc_idx][0], wanted[*bf_idx][0]},
                          origins);
            !e)
          return e;
        continue;
      }
    }
    // 5b8. Elide F32 Cont(row-contiguous strided view) feeding RmsNorm / RmsNormMul
    // or Unary(sigmoid) + Mul [+ Bf16] directly (t2bk: eliminates 32 x 100 MB
    // cudaMemcpy2DAsync copies in Qwen3.8-27B full-attention layers).
    if (impl.name == kContName && want.size() == 1 && want[0]->op == GGML_OP_CONT &&
        want[0]->type == GGML_TYPE_F32 && want[0]->src[0] != nullptr &&
        want[0]->src[0]->type == GGML_TYPE_F32 && !ggml_is_contiguous(want[0]->src[0])) {
      ggml_tensor* lead = want[0];
      ggml_tensor* lsrc = lead->src[0];
      if (i + 1 < plan_.steps.size() && !consumed[i + 1] && same_context(i, i + 1) &&
          ggml_are_same_shape(lead, lsrc) && ggml_is_contiguous_rows(lsrc) &&
          lsrc->nb[0] == sizeof(float) && (lsrc->nb[1] & 3U) == 0 && (lsrc->nb[2] & 3U) == 0 &&
          (lsrc->nb[3] & 3U) == 0) {
        const auto next_name = registry_.at(plan_.steps[i + 1].implementation).name;
        if (next_name == kRmsNormMulFused && wanted[i + 1].size() == 2 &&
            wanted[i + 1][0]->src[0] == lead && dead_tensor(lead, wanted[i + 1][0]) &&
            !overlaps(wanted[i + 1][1], lsrc, false)) {
          wanted[i + 1][0]->src[0] = lsrc;
          if (i + 2 < plan_.steps.size() && !consumed[i + 2] && same_context(i, i + 2) &&
              (registry_.at(plan_.steps[i + 2].implementation).name == kRopeName ||
               registry_.at(plan_.steps[i + 2].implementation).name == kRopeExtName) &&
              wanted[i + 2].size() == 1 && mul_dead(i + 1, wanted[i + 1][1], wanted[i + 2][0]) &&
              RmsNormMulRopeScaledPairs(wanted[i + 1][0], wanted[i + 1][1], wanted[i + 2][0]) &&
              !overlaps(wanted[i + 2][0], lsrc, false)) {
            const std::array origins{i, i + 1, i + 2};
            std::vector<ggml_tensor*> nodes{wanted[i + 1][0], wanted[i + 1][1], wanted[i + 2][0]};
            if (auto e = emit(kRmsNormMulRopeScaledName, std::move(nodes), origins); !e) return e;
            continue;
          }
          const std::array origins{i, i + 1};
          std::vector<ggml_tensor*> nodes{wanted[i + 1][0], wanted[i + 1][1]};
          const ggml_tensor* weight =
              nodes[1]->src[0] == nodes[0] ? nodes[1]->src[1] : nodes[1]->src[0];
          const std::string_view recipe = RmsNormMulVec256Pairs(nodes[0], nodes[1]) &&
                                                  !overlaps(nodes[1], weight, false) &&
                                                  !overlaps(nodes[1], lsrc, true)
                                              ? kRmsNormMulVec256Name
                                              : kRmsNormMulFused;
          if (auto e = emit(recipe, std::move(nodes), origins); !e) return e;
          continue;
        }
        if (next_name == kRmsNormName && wanted[i + 1].size() == 1 &&
            wanted[i + 1][0]->src[0] == lead && dead_tensor(lead, wanted[i + 1][0]) &&
            !overlaps(wanted[i + 1][0], lsrc, false)) {
          wanted[i + 1][0]->src[0] = lsrc;
          const std::array origins{i, i + 1};
          std::vector<ggml_tensor*> nodes{wanted[i + 1][0]};
          const std::string_view recipe =
              RmsNormVec256Pairs(nodes[0]) && !overlaps(nodes[0], lsrc, true) ? kRmsNormVec256Name
                                                                              : kRmsNormName;
          if (auto e = emit(recipe, std::move(nodes), origins); !e) return e;
          continue;
        }
      }
      if (const auto sig_idx = next_real(i), mul_idx = sig_idx ? next_real(*sig_idx) : std::nullopt;
          sig_idx && mul_idx &&
          registry_.at(plan_.steps[*sig_idx].implementation).name == kUnaryName &&
          registry_.at(plan_.steps[*mul_idx].implementation).name == kMulName &&
          wanted[*sig_idx].size() == 1 && wanted[*mul_idx].size() == 1 &&
          wanted[*sig_idx][0]->src[0] == lead && dead_tensor(lead, wanted[*sig_idx][0]) &&
          mul_dead(*sig_idx, wanted[*sig_idx][0], wanted[*mul_idx][0]) &&
          (CollapseStrided2dF32(lsrc).has_value() || MatchStrided3dF32(lsrc).has_value())) {
        // Check structural aliasing only (same storage root or WithinRoot
        // holder), not pre-fusion plan_.placement.offsets: in the logical
        // schedule lsrc's root (e.g. interleaved q_full) dies at Cont, so
        // later outputs (mul, bf16) reuse its scratch slot. PlacePhysical()
        // re-places the merged physical step so lsrc, x, and the output get
        // disjoint ranges, and CheckSigmoidMul[Bf16] verifies bound addresses.
        auto same_storage = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
          if (a == nullptr || b == nullptr) return false;
          const ggml_tensor* sa = storage(a);
          const ggml_tensor* sb = storage(b);
          if (sa == sb) return true;
          auto holder_of = [&](const ggml_tensor* r) -> TensorId {
            const auto it =
                std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
            if (it == made_.end()) return {};
            const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
            const TensorId h = Within(tid);
            return h.valid() ? h : tid;
          };
          const TensorId ha = holder_of(sa);
          const TensorId hb = holder_of(sb);
          return ha.valid() && ha == hb;
        };
        ggml_tensor* sig = wanted[*sig_idx][0];
        ggml_tensor* mul = wanted[*mul_idx][0];
        sig->src[0] = lsrc;
        if (SigmoidMulPairs(sig, mul)) {
          const ggml_tensor* x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
          if (!same_storage(mul, lsrc) && !same_storage(mul, x)) {
            if (const auto bf_idx = next_real(*mul_idx);
                bf_idx && registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
                wanted[*bf_idx].size() == 1 && mul_dead(*mul_idx, mul, wanted[*bf_idx][0]) &&
                SigmoidMulBf16Pairs(sig, mul, wanted[*bf_idx][0]) &&
                !same_storage(wanted[*bf_idx][0], lsrc) && !same_storage(wanted[*bf_idx][0], x)) {
              const std::array origins{i, *sig_idx, *mul_idx, *bf_idx};
              std::vector<ggml_tensor*> nodes{sig, mul, wanted[*bf_idx][0]};
              if (auto e = emit(kSigmoidMulBf16Name, std::move(nodes), origins); !e) return e;
              continue;
            }
            const std::array origins{i, *sig_idx, *mul_idx};
            std::vector<ggml_tensor*> nodes{sig, mul};
            if (auto e = emit(kSigmoidMulName, std::move(nodes), origins); !e) return e;
            continue;
          }
        }
        sig->src[0] = lead;
      }
    }
    // 5c0. Leading 2D transpose Cont -> 2..4-axis RoPE [-> Permute+Cont | F16 Cpy] -> llmp.rope_2d.
    if (impl.name == kContName && want.size() == 1 && want[0]->op == GGML_OP_CONT &&
        want[0]->type == GGML_TYPE_F32 && want[0]->src[0] != nullptr) {
      ggml_tensor* lead = want[0];
      const ggml_tensor* lsrc = lead->src[0];
      const ggml_tensor* lead_st = storage(lead);
      const ggml_tensor* lsrc_st = storage(lsrc);
      std::optional<std::size_t> r0_idx;
      for (std::size_t k = i + 1, lim = std::min(plan_.steps.size(), i + 33); k < lim; ++k) {
        if (!same_context(i, k)) break;
        if (consumed[k] || wanted[k].empty()) continue;
        const auto kn = registry_.at(plan_.steps[k].implementation).name;
        if ((kn == kRopeName || kn == kRopeExtName) && wanted[k].size() == 1 &&
            wanted[k][0]->src[0] == lead && dead_tensor(lead, wanted[k][0])) {
          r0_idx = k;
          break;
        }
      }
      if (r0_idx) {
        std::vector<std::size_t> chain_idx{*r0_idx};
        std::vector<const ggml_tensor*> chain_nodes{wanted[*r0_idx][0]};
        std::size_t cur = *r0_idx;
        while (chain_idx.size() < 4) {
          const auto nxt = next_real(cur);
          if (!nxt) break;
          const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
          if ((nxt_name != kRopeName && nxt_name != kRopeExtName) || wanted[*nxt].size() != 1 ||
              !dead_tensor(chain_nodes.back(), wanted[*nxt][0]) ||
              wanted[*nxt][0]->src[0] != chain_nodes.back())
            break;
          chain_idx.push_back(*nxt);
          chain_nodes.push_back(wanted[*nxt][0]);
          cur = *nxt;
        }
        if (chain_idx.size() >= 2 && RopeNdPairs(chain_nodes, nullptr, lead)) {
          const std::size_t last_idx = chain_idx.back();
          const ggml_tensor* last_r = chain_nodes.back();
          std::optional<std::size_t> matched_c;
          for (std::size_t k = last_idx + 1, lim = std::min(plan_.steps.size(), last_idx + 33);
               k < lim; ++k) {
            if (!same_context(i, k)) break;
            if (consumed[k] || wanted[k].empty()) continue;
            if ((registry_.at(plan_.steps[k].implementation).name == kContName ||
                 wanted[k][0]->op == GGML_OP_CPY) &&
                wanted[k].size() == 1 && dead_tensor(last_r, wanted[k][0]) &&
                RopeNdPairs(chain_nodes, wanted[k][0], lead)) {
              matched_c = k;
              break;
            }
          }
          const ggml_tensor* out_t = matched_c ? wanted[*matched_c][0] : last_r;
          const ggml_tensor* out_st = storage(out_t);
          const std::size_t max_idx = matched_c ? *matched_c : last_idx;
          auto in_chain = [&](std::size_t idx) {
            return idx == i || std::ranges::contains(chain_idx, idx) ||
                   (matched_c && idx == *matched_c);
          };
          bool safe = out_st != lsrc_st && !overlaps(out_t, lsrc, false);
          for (const ggml_tensor* rn : chain_nodes) {
            if (!safe) break;
            if (out_st == storage(rn->src[1]) || overlaps(out_t, rn->src[1], false)) {
              safe = false;
            }
          }
          for (std::size_t m = i + 1; m < max_idx && safe; ++m) {
            if (consumed[m] || in_chain(m)) continue;
            for (const ggml_tensor* wt : wanted[m]) {
              const ggml_tensor* wst = storage(wt);
              if (wst == lead_st || wst == lsrc_st || wst == out_st || overlaps(wt, lsrc, false) ||
                  overlaps(wt, out_t, false)) {
                safe = false;
                break;
              }
              for (const ggml_tensor* rn : chain_nodes) {
                if (wst == storage(rn) || wst == storage(rn->src[1]) ||
                    overlaps(wt, rn->src[1], false)) {
                  safe = false;
                  break;
                }
              }
              for (int s_i = 0; s_i < GGML_MAX_SRC && safe; ++s_i) {
                if (wt->src[s_i] == nullptr) continue;
                const ggml_tensor* sst = storage(wt->src[s_i]);
                if (sst == lead_st || sst == out_st || overlaps(wt->src[s_i], out_t, false)) {
                  safe = false;
                  break;
                }
                for (const ggml_tensor* rn : chain_nodes) {
                  if (sst == storage(rn)) {
                    safe = false;
                    break;
                  }
                }
              }
            }
          }
          if (safe) {
            std::vector<std::size_t> origins;
            origins.reserve(1U + chain_idx.size() + (matched_c ? 1U : 0U));
            origins.push_back(i);
            for (const std::size_t idx : chain_idx) origins.push_back(idx);
            if (matched_c) origins.push_back(*matched_c);
            std::vector<ggml_tensor*> emit_nodes;
            emit_nodes.reserve(origins.size());
            emit_nodes.push_back(lead);
            for (const std::size_t idx : chain_idx) emit_nodes.push_back(wanted[idx][0]);
            if (matched_c) emit_nodes.push_back(wanted[*matched_c][0]);
            if (auto e = emit(kRope2dName, emit_nodes, origins); !e) return e;
            continue;
          }
        }
      }
    }
    // 5c. Back-to-back multi-axis (2..4) RoPE [-> Permute({0,2,1,3}) + Cont] -> llmp.rope_2d.
    if ((impl.name == kRopeName || impl.name == kRopeExtName) && want.size() == 1) {
      std::vector<std::size_t> chain_idx{i};
      std::vector<const ggml_tensor*> chain_nodes{want[0]};
      std::size_t cur = i;
      while (chain_idx.size() < 4) {
        const auto nxt = next_real(cur);
        if (!nxt) break;
        const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
        if ((nxt_name != kRopeName && nxt_name != kRopeExtName) || wanted[*nxt].size() != 1 ||
            !dead_tensor(chain_nodes.back(), wanted[*nxt][0]) ||
            wanted[*nxt][0]->src[0] != chain_nodes.back())
          break;
        chain_idx.push_back(*nxt);
        chain_nodes.push_back(wanted[*nxt][0]);
        cur = *nxt;
      }
      if (chain_idx.size() >= 2 && RopeNdPairs(chain_nodes, nullptr)) {
        const std::size_t last_idx = chain_idx.back();
        const ggml_tensor* last_r = chain_nodes.back();
        std::optional<std::size_t> matched_c;
        const ggml_tensor* r_st = storage(last_r);
        for (std::size_t k = last_idx + 1, lim = std::min(plan_.steps.size(), last_idx + 33);
             k < lim; ++k) {
          if (!same_context(i, k)) break;
          if (consumed[k] || wanted[k].empty()) continue;
          if ((registry_.at(plan_.steps[k].implementation).name == kContName ||
               wanted[k][0]->op == GGML_OP_CPY) &&
              wanted[k].size() == 1 && dead_tensor(last_r, wanted[k][0]) &&
              RopeNdPairs(chain_nodes, wanted[k][0])) {
            const ggml_tensor* c_dst = wanted[k][0];
            const ggml_tensor* c_st = storage(c_dst);
            bool safe = true;
            for (std::size_t m = last_idx + 1; m < k && safe; ++m) {
              if (consumed[m]) continue;
              for (const ggml_tensor* wt : wanted[m]) {
                if (storage(wt) == r_st || storage(wt) == c_st || overlaps(wt, c_dst, false))
                  safe = false;
                for (int s_i = 0; s_i < GGML_MAX_SRC; ++s_i) {
                  if (wt->src[s_i] != nullptr &&
                      (storage(wt->src[s_i]) == r_st || storage(wt->src[s_i]) == c_st ||
                       overlaps(wt->src[s_i], c_dst, false)))
                    safe = false;
                }
              }
            }
            if (safe) matched_c = k;
            break;
          }
        }
        std::vector<ggml_tensor*> emit_nodes;
        emit_nodes.reserve(chain_idx.size() + (matched_c ? 1U : 0U));
        for (const std::size_t idx : chain_idx) emit_nodes.push_back(wanted[idx][0]);
        if (matched_c) {
          chain_idx.push_back(*matched_c);
          emit_nodes.push_back(wanted[*matched_c][0]);
        }
        if (auto e = emit(kRope2dName, emit_nodes, chain_idx); !e) return e;
        continue;
      }
      // 5c1. Unbiased Q+K single-axis RoPE pair -> llmp.qkv_bias_rope (2 launches -> 1).
      {
        const ggml_tensor* qr = want[0];
        const std::size_t scan_lim = std::min(plan_.steps.size(), i + 16);
        bool fused_qk_rope = false;
        for (std::size_t k = i + 1; k < scan_lim; ++k) {
          if (!same_context(i, k)) break;
          if (consumed[k] || wanted[k].size() != 1) continue;
          const auto kn = registry_.at(plan_.steps[k].implementation).name;
          if (kn != kRopeName && kn != kRopeExtName) continue;
          const ggml_tensor* kr = wanted[k][0];
          const std::array<const ggml_tensor*, 2> pair{qr, kr};
          if (!QkvBiasRopePairs(pair)) continue;
          const ggml_tensor* qr_st = storage(qr);
          const ggml_tensor* kr_st = storage(kr);
          const ggml_tensor* qi_st = storage(qr->src[0]);
          const ggml_tensor* ki_st = storage(kr->src[0]);
          const ggml_tensor* pos_st = storage(kr->src[1]);
          const ggml_tensor* freq_st = kr->src[2] != nullptr ? storage(kr->src[2]) : nullptr;
          bool safe = qr_st != ki_st && !overlaps(qr, kr->src[0], false) && kr_st != qi_st &&
                      !overlaps(kr, qr->src[0], false) && qr_st != kr_st &&
                      !overlaps(qr, kr, false) && !overlaps(qr, kr->src[1], false) &&
                      !overlaps(kr, kr->src[1], false) &&
                      (kr->src[2] == nullptr ||
                       (!overlaps(qr, kr->src[2], false) && !overlaps(kr, kr->src[2], false)));
          for (std::size_t m = i + 1; m < k && safe; ++m) {
            if (consumed[m] || wanted[m].empty()) continue;
            for (const ggml_tensor* wt : wanted[m]) {
              const ggml_tensor* wst = storage(wt);
              if (wst == qr_st || wst == kr_st || wst == ki_st || wst == pos_st ||
                  (freq_st != nullptr && wst == freq_st) || overlaps(wt, kr->src[0], false) ||
                  overlaps(wt, kr->src[1], false) ||
                  (kr->src[2] != nullptr && overlaps(wt, kr->src[2], false)) ||
                  overlaps(wt, kr, false) || overlaps(wt, qr, false)) {
                safe = false;
                break;
              }
              for (int s_i = 0; s_i < GGML_MAX_SRC; ++s_i) {
                if (wt->src[s_i] == nullptr) continue;
                const ggml_tensor* sst = storage(wt->src[s_i]);
                if (sst == qr_st || sst == kr_st || overlaps(wt->src[s_i], qr, false) ||
                    overlaps(wt->src[s_i], kr, false)) {
                  safe = false;
                  break;
                }
              }
            }
          }
          if (safe) {
            const std::array origins{i, k};
            if (auto e = emit(kQkvBiasRopeName, {want[0], wanted[k][0]}, origins); !e) return e;
            fused_qk_rope = true;
            break;
          }
        }
        if (fused_qk_rope) continue;
      }
    }
    // 5d. Contiguous equal-shape F32 ggml.mul -> ggml.add [-> ln_mod -> shift -> bf16].
    auto can_hoist_repeat = [&](std::size_t rep_idx,
                                std::initializer_list<const ggml_tensor*> before_nodes) -> bool {
      if (wanted[rep_idx].size() != 1) return false;
      const ggml_tensor* rep = wanted[rep_idx][0];
      if (rep->op != GGML_OP_REPEAT || rep->src[0] == nullptr) return false;
      const ggml_tensor* r_st = storage(rep);
      const ggml_tensor* rs_st = storage(rep->src[0]);
      for (const ggml_tensor* b : before_nodes) {
        if (b == nullptr) continue;
        if (storage(b) == r_st || storage(b) == rs_st || overlaps(b, rep, false) ||
            overlaps(b, rep->src[0], false))
          return false;
        for (int s_i = 0; s_i < GGML_MAX_SRC; ++s_i) {
          if (b->src[s_i] != nullptr &&
              (storage(b->src[s_i]) == r_st || overlaps(b->src[s_i], rep, false)))
            return false;
        }
      }
      return true;
    };
    // Fuse TF32 flash attention + llmp.bf16 output into a single 2-node llmp.flash_attn.tf32 step.
    if (impl.name == kAttentionTf32 && want.size() == 1) {
      if (const auto bf_idx = next_real(i);
          bf_idx && registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
          wanted[*bf_idx].size() == 1 && dead_tensor(want[0], wanted[*bf_idx][0]) &&
          wanted[*bf_idx][0]->type == GGML_TYPE_BF16 && ggml_is_contiguous(wanted[*bf_idx][0]) &&
          ggml_nelements(wanted[*bf_idx][0]) == ggml_nelements(want[0])) {
        const ggml_tensor* b_in = wanted[*bf_idx][0]->src[0];
        while (b_in != nullptr && b_in->op == GGML_OP_RESHAPE && b_in->view_src != nullptr)
          b_in = b_in->view_src;
        if (b_in == want[0]) {
          const std::array origins{i, *bf_idx};
          if (auto e = emit(kAttentionTf32, {want[0], wanted[*bf_idx][0]}, origins); !e) return e;
          continue;
        }
      }
    }
    if (impl.name == kMulName && want.size() == 1) {
      if (const auto a_idx = next_real(i); a_idx) {
        const auto& a_name = registry_.at(plan_.steps[*a_idx].implementation).name;
        if ((a_name == kAddName || a_name == kAddVec4Name) && wanted[*a_idx].size() == 1 &&
            dead_tensor(want[0], wanted[*a_idx][0])) {
          // 1D channel-scale ggml.mul (LayerScale) + residual add + LayerNormAffine [+ llmp.bf16]
          // -> 5- or 6-node llmp.add_layer_norm_affine.
          if (AddVec4Pairs(wanted[*a_idx][0])) {
            std::vector<std::size_t> hoisted_convs;
            auto probe = next_real(*a_idx);
            while (probe && hoisted_convs.size() < 2 &&
                   registry_.at(plan_.steps[*probe].implementation).name == "ggml.convert" &&
                   wanted[*probe].size() == 1 && wanted[*probe][0]->op == GGML_OP_CPY &&
                   wanted[*probe][0]->src[0] != nullptr) {
              const ggml_tensor* c_src = storage(wanted[*probe][0]->src[0]);
              const ggml_tensor* c_dst = storage(wanted[*probe][0]);
              if (c_src == storage(want[0]) || c_src == storage(wanted[*a_idx][0]) ||
                  c_dst == storage(want[0]) || c_dst == storage(want[0]->src[0]) ||
                  c_dst == storage(want[0]->src[1]) || c_dst == storage(wanted[*a_idx][0]) ||
                  c_dst == storage(wanted[*a_idx][0]->src[0]) ||
                  c_dst == storage(wanted[*a_idx][0]->src[1]))
                break;
              hoisted_convs.push_back(*probe);
              probe = next_real(*probe);
            }
            if (probe && registry_.at(plan_.steps[*probe].implementation).name == "ggml.norm" &&
                wanted[*probe].size() == 1) {
              const auto lm_idx = next_real(*probe);
              const auto la_idx = lm_idx ? next_real(*lm_idx) : std::nullopt;
              if (lm_idx && la_idx &&
                  registry_.at(plan_.steps[*lm_idx].implementation).name == kMulName &&
                  registry_.at(plan_.steps[*la_idx].implementation).name == kAddName &&
                  wanted[*lm_idx].size() == 1 && wanted[*la_idx].size() == 1 &&
                  dead_tensor(wanted[*probe][0], wanted[*lm_idx][0]) &&
                  dead_tensor(wanted[*lm_idx][0], wanted[*la_idx][0]) &&
                  AddLayerNormAffinePairs(wanted[*a_idx][0], wanted[*probe][0], wanted[*lm_idx][0],
                                          wanted[*la_idx][0], want[0], nullptr)) {
                for (const std::size_t ci : hoisted_convs) {
                  const std::array c_one{ci};
                  if (auto e = emit("ggml.convert", wanted[ci], c_one); !e) return e;
                }
                const auto bf_idx = next_real(*la_idx);
                if (bf_idx && registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
                    wanted[*bf_idx].size() == 1 &&
                    dead_tensor(wanted[*la_idx][0], wanted[*bf_idx][0]) &&
                    AddLayerNormAffinePairs(wanted[*a_idx][0], wanted[*probe][0],
                                            wanted[*lm_idx][0], wanted[*la_idx][0], want[0],
                                            wanted[*bf_idx][0])) {
                  const std::array origins{i, *a_idx, *probe, *lm_idx, *la_idx, *bf_idx};
                  if (auto e = emit(kAddLayerNormAffineName,
                                    {want[0], wanted[*a_idx][0], wanted[*probe][0],
                                     wanted[*lm_idx][0], wanted[*la_idx][0], wanted[*bf_idx][0]},
                                    origins);
                      !e)
                    return e;
                  continue;
                }
                const std::array origins{i, *a_idx, *probe, *lm_idx, *la_idx};
                if (auto e = emit(kAddLayerNormAffineName,
                                  {want[0], wanted[*a_idx][0], wanted[*probe][0],
                                   wanted[*lm_idx][0], wanted[*la_idx][0]},
                                  origins);
                    !e)
                  return e;
                continue;
              }
            }
          }
          if (MulAddPairs(want[0], wanted[*a_idx][0])) {
            if (const auto ln_idx = next_real(*a_idx);
                ln_idx &&
                registry_.at(plan_.steps[*ln_idx].implementation).name ==
                    kLayerNormModulateSplitName &&
                wanted[*ln_idx].size() == 1) {
              std::optional<std::size_t> hoist_rep;
              std::optional<std::size_t> sh_idx = next_real(*ln_idx);
              if (sh_idx &&
                  can_hoist_repeat(*sh_idx, {want[0], wanted[*a_idx][0], wanted[*ln_idx][0]})) {
                hoist_rep = sh_idx;
                sh_idx = next_real(*hoist_rep);
              }
              if (sh_idx &&
                  (registry_.at(plan_.steps[*sh_idx].implementation).name == kAddName ||
                   registry_.at(plan_.steps[*sh_idx].implementation).name == kAddVec4Name) &&
                  wanted[*sh_idx].size() == 1 &&
                  dead_tensor(wanted[*ln_idx][0], wanted[*sh_idx][0])) {
                auto emit_hoist = [&]() -> std::expected<void, KernelFailure> {
                  if (!hoist_rep) return {};
                  const std::array rep_orig{*hoist_rep};
                  return emit(registry_.at(plan_.steps[*hoist_rep].implementation).name,
                              wanted[*hoist_rep], rep_orig);
                };
                if (const auto bf_idx = next_real(*sh_idx);
                    bf_idx && registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
                    wanted[*bf_idx].size() == 1 &&
                    dead_tensor(wanted[*sh_idx][0], wanted[*bf_idx][0]) &&
                    MulAddLnModShiftPairs(want[0], wanted[*a_idx][0], wanted[*ln_idx][0],
                                          wanted[*sh_idx][0], wanted[*bf_idx][0])) {
                  if (auto e = emit_hoist(); !e) return e;
                  const std::array origins{i, *a_idx, *ln_idx, *sh_idx, *bf_idx};
                  if (auto e = emit(kMulAddLnModShiftName,
                                    {want[0], wanted[*a_idx][0], wanted[*ln_idx][0],
                                     wanted[*sh_idx][0], wanted[*bf_idx][0]},
                                    origins);
                      !e)
                    return e;
                  continue;
                }
                if (MulAddLnModShiftPairs(want[0], wanted[*a_idx][0], wanted[*ln_idx][0],
                                          wanted[*sh_idx][0], nullptr)) {
                  if (auto e = emit_hoist(); !e) return e;
                  const std::array origins{i, *a_idx, *ln_idx, *sh_idx};
                  if (auto e =
                          emit(kMulAddLnModShiftName,
                               {want[0], wanted[*a_idx][0], wanted[*ln_idx][0], wanted[*sh_idx][0]},
                               origins);
                      !e)
                    return e;
                  continue;
                }
              }
            }
            const std::array origins{i, *a_idx};
            if (auto e = emit(kMulAddName, {want[0], wanted[*a_idx][0]}, origins); !e) return e;
            continue;
          }
        }
      }
    }
    // 5d2. LayerNormModulateSplit -> Add(shift) [-> llmp.bf16] -> llmp.ln_mod_shift.
    if (impl.name == kLayerNormModulateSplitName && want.size() == 1) {
      std::optional<std::size_t> hoist_rep;
      std::optional<std::size_t> sh_idx = next_real(i);
      if (sh_idx && can_hoist_repeat(*sh_idx, {want[0]})) {
        hoist_rep = sh_idx;
        sh_idx = next_real(*hoist_rep);
      }
      if (sh_idx &&
          (registry_.at(plan_.steps[*sh_idx].implementation).name == kAddName ||
           registry_.at(plan_.steps[*sh_idx].implementation).name == kAddVec4Name) &&
          wanted[*sh_idx].size() == 1 && dead_tensor(want[0], wanted[*sh_idx][0])) {
        auto emit_hoist = [&]() -> std::expected<void, KernelFailure> {
          if (!hoist_rep) return {};
          const std::array rep_orig{*hoist_rep};
          return emit(registry_.at(plan_.steps[*hoist_rep].implementation).name, wanted[*hoist_rep],
                      rep_orig);
        };
        if (const auto bf_idx = next_real(*sh_idx);
            bf_idx && registry_.at(plan_.steps[*bf_idx].implementation).name == kBf16Name &&
            wanted[*bf_idx].size() == 1 && dead_tensor(wanted[*sh_idx][0], wanted[*bf_idx][0]) &&
            LnModShiftPairs(want[0], wanted[*sh_idx][0], wanted[*bf_idx][0])) {
          if (auto e = emit_hoist(); !e) return e;
          const std::array origins{i, *sh_idx, *bf_idx};
          if (auto e =
                  emit(kLnModShiftName, {want[0], wanted[*sh_idx][0], wanted[*bf_idx][0]}, origins);
              !e)
            return e;
          continue;
        }
        if (LnModShiftPairs(want[0], wanted[*sh_idx][0], nullptr)) {
          if (auto e = emit_hoist(); !e) return e;
          const std::array origins{i, *sh_idx};
          if (auto e = emit(kLnModShiftName, {want[0], wanted[*sh_idx][0]}, origins); !e) return e;
          continue;
        }
      }
    }
    // 5e. Contiguous equal-shape F32 ggml.add -> llmp.bf16 -> llmp.add_bf16.
    if ((impl.name == kAddName || impl.name == kAddVec4Name) && want.size() == 1) {
      if (const auto b_idx = next_real(i); b_idx) {
        const auto& b_name = registry_.at(plan_.steps[*b_idx].implementation).name;
        if (b_name == kBf16Name && wanted[*b_idx].size() == 1 &&
            dead_tensor(want[0], wanted[*b_idx][0]) && AddBf16Pairs(want[0], wanted[*b_idx][0])) {
          const std::array origins{i, *b_idx};
          if (auto e = emit(kAddBf16Name, {want[0], wanted[*b_idx][0]}, origins); !e) return e;
          continue;
        }
      }
    }
    if (impl.name == kRmsNormMulFused && want.size() == 2 && i + 2 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kGemmaNormAddName &&
        registry_.at(plan_.steps[i + 2].implementation).name == kGemmaNormAddName &&
        same_context(i, i + 1) && same_context(i, i + 2) && wanted[i + 1].size() == 3 &&
        wanted[i + 2].size() == 3 && mul_dead(i, want[1], wanted[i + 1][2]) &&
        mul_dead(i + 1, wanted[i + 1][2], wanted[i + 2][0])) {
      std::vector<ggml_tensor*> chain{want[0],          want[1],          wanted[i + 1][0],
                                      wanted[i + 1][1], wanted[i + 1][2], wanted[i + 2][0],
                                      wanted[i + 2][1], wanted[i + 2][2]};
      std::vector<std::size_t> origins{i, i + 1, i + 2};
      if (i + 3 < plan_.steps.size() && !consumed[i + 3] &&
          registry_.at(plan_.steps[i + 3].implementation).name == kMulName &&
          same_context(i, i + 3) && wanted[i + 3].size() == 1 &&
          mul_dead(i + 2, wanted[i + 2][2], wanted[i + 3][0])) {
        chain.push_back(wanted[i + 3][0]);
        origins.push_back(i + 3);
        if (i + 5 < plan_.steps.size() && !consumed[i + 4] && !consumed[i + 5] &&
            registry_.at(plan_.steps[i + 4].implementation).name == kRmsNormMulFused &&
            registry_.at(plan_.steps[i + 5].implementation).name == kBf16Name &&
            same_context(i, i + 4) && same_context(i, i + 5) && wanted[i + 4].size() == 2 &&
            wanted[i + 5].size() == 1 && mul_dead(i + 4, wanted[i + 4][1], wanted[i + 5][0])) {
          chain.push_back(wanted[i + 4][0]);
          chain.push_back(wanted[i + 4][1]);
          chain.push_back(wanted[i + 5][0]);
          origins.push_back(i + 4);
          origins.push_back(i + 5);
        }
      }
      std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
      if (ParallelPostNormPairs(cnodes) && (want[0]->ne[0] & 3) == 0 && want[0]->ne[0] <= 16384) {
        if (auto e = emit(kParallelPostNormName, std::move(chain), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kRmsNormMulFused && want.size() == 2 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && same_context(i, i + 1)) {
      const auto& next_impl = registry_.at(plan_.steps[i + 1].implementation);
      if (next_impl.capability && !next_impl.capability->launches.empty() &&
          wanted[i + 1].size() >= 2 && LlmpOpOf(wanted[i + 1][0]) == LlmpOp::kMoeRoute &&
          LlmpOpOf(wanted[i + 1][1]) == LlmpOp::kMoeQuantize &&
          mul_dead(i, want[1], wanted[i + 1][1]) &&
          RmsNormMulMoeQuantizePairs(want[0], want[1], wanted[i + 1][1])) {
        const std::array next_one{i + 1};
        const std::array both{i, i + 1};
        if (auto e = emit(kMoeRouteName, {wanted[i + 1][0]}, next_one); !e) return e;
        if (auto e = emit(kRmsNormMulMoeQuantizeName, {want[0], want[1], wanted[i + 1][1]}, both);
            !e)
          return e;
        for (std::size_t k = 2; k < wanted[i + 1].size(); ++k) {
          auto* node = wanted[i + 1][k];
          auto name = auxiliary(node);
          if (!name) return std::unexpected(name.error());
          if (!std::ranges::contains(next_impl.capability->launches, *name))
            return Refused(std::format("{} does not declare auxiliary {}", next_impl.name, *name));
          if (auto e = emit(*name, {node}, next_one); !e) return e;
        }
        continue;
      }
    }
    if (impl.name == kRmsNormMulFused && want.size() == 2 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && same_context(i, i + 1) &&
        (registry_.at(plan_.steps[i + 1].implementation).name == kRopeName ||
         registry_.at(plan_.steps[i + 1].implementation).name == kRopeExtName) &&
        wanted[i + 1].size() == 1 && mul_dead(i, want[1], wanted[i + 1][0]) &&
        RmsNormMulRopeScaledPairs(want[0], want[1], wanted[i + 1][0])) {
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kRmsNormMulRopeScaledName, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kGemmaNormAddName && want.size() == 3 && i + 5 < plan_.steps.size() &&
        !consumed[i + 1] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kRmsNormMulFused &&
        same_context(i, i + 1) && wanted[i + 1].size() == 2) {
      std::size_t r_base = 0;
      std::size_t dense_bf16_step = 0;
      if (i + 6 < plan_.steps.size() && !consumed[i + 2] &&
          registry_.at(plan_.steps[i + 2].implementation).name == kBf16Name &&
          same_context(i, i + 2) && wanted[i + 2].size() == 1 &&
          mul_dead(i + 1, wanted[i + 1][1], wanted[i + 2][0])) {
        dense_bf16_step = i + 2;
        r_base = i + 3;
      } else if (region_of(i) == plan_.regions.end()) {
        r_base = i + 2;
        const std::size_t scan_end = std::min(plan_.steps.size(), i + 64);
        for (std::size_t j = i + 6; j < scan_end; ++j) {
          if (consumed[j] || registry_.at(plan_.steps[j].implementation).name != kBf16Name ||
              !same_context(i, j) || region_of(j) != plan_.regions.end() || wanted[j].size() != 1)
            continue;
          if (wanted[j][0]->src[0] == wanted[i + 1][1] &&
              mul_dead(i + 1, wanted[i + 1][1], wanted[j][0])) {
            dense_bf16_step = j;
            break;
          }
        }
      }
      if (dense_bf16_step != 0 && r_base + 3 < plan_.steps.size() && !consumed[r_base] &&
          !consumed[r_base + 1] && !consumed[r_base + 2] && !consumed[r_base + 3] &&
          registry_.at(plan_.steps[r_base].implementation).name == kRmsNormName &&
          registry_.at(plan_.steps[r_base + 1].implementation).name == "ggml.scale" &&
          registry_.at(plan_.steps[r_base + 2].implementation).name == kMulName &&
          registry_.at(plan_.steps[r_base + 3].implementation).name == kBf16Name &&
          same_context(i, r_base) && same_context(i, r_base + 1) && same_context(i, r_base + 2) &&
          same_context(i, r_base + 3) && wanted[r_base].size() == 1 &&
          wanted[r_base + 1].size() == 1 && wanted[r_base + 2].size() == 1 &&
          wanted[r_base + 3].size() == 1 &&
          only_read_by(wanted[r_base][0], wanted[r_base + 1][0]) &&
          only_read_by(wanted[r_base + 1][0], wanted[r_base + 2][0]) &&
          only_read_by(wanted[r_base + 2][0], wanted[r_base + 3][0])) {
        std::vector<ggml_tensor*> chain{
            want[0],
            want[1],
            want[2],
            wanted[i + 1][0],
            wanted[i + 1][1],
            wanted[dense_bf16_step][0],
            wanted[r_base][0],
            wanted[r_base + 1][0],
            wanted[r_base + 2][0],
            wanted[r_base + 3][0],
        };
        std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
        if (NormAddDualNormBf16Pairs(cnodes) && (want[0]->ne[0] & 3) == 0 &&
            want[0]->ne[0] <= 16384) {
          const std::array origins{i,          i + 1,      dense_bf16_step, r_base,
                                   r_base + 1, r_base + 2, r_base + 3};
          if (auto e = emit(kNormAddDualNormBf16Name, std::move(chain), origins); !e) return e;
          continue;
        }
      }
    }
    if (impl.name == kGemmaNormAddName && want.size() == 3 && i + 4 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] && !consumed[i + 3] && !consumed[i + 4] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kRmsNormName &&
        registry_.at(plan_.steps[i + 2].implementation).name == "ggml.scale" &&
        registry_.at(plan_.steps[i + 3].implementation).name == kMulName &&
        registry_.at(plan_.steps[i + 4].implementation).name == kBf16Name &&
        same_context(i, i + 1) && same_context(i, i + 2) && same_context(i, i + 3) &&
        same_context(i, i + 4) && wanted[i + 1].size() == 1 && wanted[i + 2].size() == 1 &&
        wanted[i + 3].size() == 1 && wanted[i + 4].size() == 1 &&
        only_read_by(wanted[i + 1][0], wanted[i + 2][0]) &&
        only_read_by(wanted[i + 2][0], wanted[i + 3][0]) &&
        only_read_by(wanted[i + 3][0], wanted[i + 4][0]) &&
        NormAddNormScaleBf16Pairs(want[0], want[1], want[2], wanted[i + 1][0], wanted[i + 2][0],
                                  wanted[i + 3][0], wanted[i + 4][0])) {
      const std::array origins{i, i + 1, i + 2, i + 3, i + 4};
      want.push_back(wanted[i + 1][0]);
      want.push_back(wanted[i + 2][0]);
      want.push_back(wanted[i + 3][0]);
      want.push_back(wanted[i + 4][0]);
      if (auto e = emit(kNormAddNormScaleBf16Name, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kScaleName && want.size() == 1 && i + 2 < plan_.steps.size()) {
      const std::size_t count =
          registry_.at(plan_.steps[i + 1].implementation).name == kScaleName ? 4U : 3U;
      std::vector<ggml_tensor*> chain{want[0]};
      std::vector<std::size_t> origins{i};
      for (std::size_t k = i + 1; k < i + count && k < plan_.steps.size(); ++k) {
        const auto expected = k + 2 == i + count ? kUnaryName : kScaleName;
        if (consumed[k] || !same_context(i, k) || wanted[k].size() != 1 ||
            registry_.at(plan_.steps[k].implementation).name != expected ||
            wanted[k][0]->src[0] != chain.back() || !only_read_by(chain.back(), wanted[k][0]))
          break;
        chain.push_back(wanted[k][0]);
        origins.push_back(k);
      }
      if (chain.size() == count && SoftcapPairs(chain) &&
          !overlaps(chain.back(), want[0]->src[0], true)) {
        if (auto e = emit(kSoftcapName, std::move(chain), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kRmsNormName && want.size() == 1 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && same_context(i, i + 1) && wanted[i + 1].size() == 1 &&
        registry_.at(plan_.steps[i + 1].implementation).name == "ggml.rope.neox" &&
        NormRopePairs(want[0], wanted[i + 1][0], nullptr) &&
        only_read_by(want[0], wanted[i + 1][0])) {
      auto* rope = wanted[i + 1][0];
      auto clear = [&](const ggml_tensor* dst) {
        return !overlaps(dst, want[0]->src[0], false) && !overlaps(dst, rope->src[1], false);
      };
      if (i + 2 < plan_.steps.size() && !consumed[i + 2] && same_context(i, i + 2) &&
          wanted[i + 2].size() == 1 &&
          registry_.at(plan_.steps[i + 2].implementation).name == "ggml.scale" &&
          NormRopePairs(want[0], rope, wanted[i + 2][0]) && only_read_by(rope, wanted[i + 2][0]) &&
          clear(wanted[i + 2][0])) {
        const std::array origins{i, i + 1, i + 2};
        if (auto e = emit(kNormRopeScaleName, {want[0], rope, wanted[i + 2][0]}, origins); !e)
          return e;
        continue;
      }
      if (clear(rope)) {
        const std::array origins{i, i + 1};
        if (auto e = emit(kNormRopeName, {want[0], rope}, origins); !e) return e;
        continue;
      }
    }
    // A row-invariant plan's rows each take the one-token norm/RoPE launch.
    if (impl.name == kGemmaNormRopeName && want.size() == 3 &&
        (device_.row_invariant || plan_.owner_row_invariant))
      SetNormRopeOneToken(want[0]);
    if (impl.name == kGemmaNormRopeName && want.size() == 3 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && same_context(i, i + 1) &&
        registry_.at(plan_.steps[i + 1].implementation).name == "ggml.scale" &&
        wanted[i + 1].size() == 1 && only_read_by(want[2], wanted[i + 1][0]) &&
        GemmaNormRopeScalePairs(want[0], want[1], want[2], wanted[i + 1][0])) {
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kGemmaNormRopeScaleName, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kGemmaNormAddName && want.size() == 3 && i + 2 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kRmsNormMulFused &&
        registry_.at(plan_.steps[i + 2].implementation).name == kBf16Name &&
        same_context(i, i + 1) && same_context(i, i + 2) && wanted[i + 1].size() == 2 &&
        wanted[i + 2].size() == 1 && mul_dead(i + 1, wanted[i + 1][1], wanted[i + 2][0]) &&
        NormAddNormBf16Pairs(want[0], want[1], want[2], wanted[i + 1][0], wanted[i + 1][1],
                             wanted[i + 2][0])) {
      const std::array origins{i, i + 1, i + 2};
      want.push_back(wanted[i + 1][0]);
      want.push_back(wanted[i + 1][1]);
      want.push_back(wanted[i + 2][0]);
      if (auto e = emit(kNormAddNormBf16Name, std::move(want), origins); !e) return e;
      continue;
    }
    const auto norm_add_norm_f16_safe = [&](const std::vector<ggml_tensor*>& c,
                                            const ggml_tensor* copy, bool scaled) {
      const ggml_tensor* norm1 = c[0];
      const ggml_tensor* mul1 = c[1];
      const ggml_tensor* add1 = c[2];
      const ggml_tensor* scale_mul = scaled ? c[3] : nullptr;
      const ggml_tensor* norm2 = c[scaled ? 4 : 3];
      const ggml_tensor* mul2 = c[scaled ? 5 : 4];
      const ggml_tensor* out1 = scaled ? scale_mul : add1;
      const ggml_tensor* sc = nullptr;
      if (scaled) sc = scale_mul->src[0] == add1 ? scale_mul->src[1] : scale_mul->src[0];
      const ggml_tensor* x1 = norm1->src[0];
      const ggml_tensor* w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
      const ggml_tensor* res = add1->src[0] == mul1 ? add1->src[1] : add1->src[0];
      const ggml_tensor* w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
      const ggml_tensor* half = copy->src[1];
      return !overlaps(half, x1, false) && !overlaps(half, w1, false) &&
             !overlaps(half, res, false) && !overlaps(half, w2, false) &&
             (sc == nullptr || !overlaps(half, sc, false)) && !overlaps(half, out1, false) &&
             !overlaps(half, mul2, false);
    };
    if (impl.name == kGemmaNormAddName && want.size() == 3 && i + 2 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kMulName &&
        registry_.at(plan_.steps[i + 2].implementation).name == kRmsNormMulFused &&
        same_context(i, i + 1) && same_context(i, i + 2) && wanted[i + 1].size() == 1 &&
        wanted[i + 2].size() == 2 && mul_dead(i, want[2], wanted[i + 1][0])) {
      std::vector<ggml_tensor*> chain{want[0],          want[1],          want[2],
                                      wanted[i + 1][0], wanted[i + 2][0], wanted[i + 2][1]};
      std::vector<std::size_t> origins{i, i + 1, i + 2};
      if (i + 3 < plan_.steps.size() && !consumed[i + 3] &&
          registry_.at(plan_.steps[i + 3].implementation).name == "ggml.convert" &&
          same_context(i, i + 3) && wanted[i + 3].size() == 1) {
        std::vector<const ggml_tensor*> try_f16(chain.begin(), chain.end());
        try_f16.push_back(wanted[i + 3][0]);
        if (NormAddNormF32Pairs(try_f16) && norm_add_norm_f16_safe(chain, wanted[i + 3][0], true)) {
          chain.push_back(wanted[i + 3][0]);
          origins.push_back(i + 3);
        }
      }
      std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
      if (NormAddNormF32Pairs(cnodes)) {
        if (auto e = emit(kNormAddNormF32Name, std::move(chain), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kGemmaNormAddName && want.size() == 3 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kRmsNormMulFused &&
        same_context(i, i + 1) && wanted[i + 1].size() == 2) {
      std::vector<ggml_tensor*> chain{want[0], want[1], want[2], wanted[i + 1][0],
                                      wanted[i + 1][1]};
      std::vector<std::size_t> origins{i, i + 1};
      if (i + 2 < plan_.steps.size() && !consumed[i + 2] &&
          registry_.at(plan_.steps[i + 2].implementation).name == "ggml.convert" &&
          same_context(i, i + 2) && wanted[i + 2].size() == 1) {
        std::vector<const ggml_tensor*> try_f16(chain.begin(), chain.end());
        try_f16.push_back(wanted[i + 2][0]);
        if (NormAddNormF32Pairs(try_f16) &&
            norm_add_norm_f16_safe(chain, wanted[i + 2][0], false)) {
          chain.push_back(wanted[i + 2][0]);
          origins.push_back(i + 2);
        }
      }
      std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
      if (NormAddNormF32Pairs(cnodes)) {
        if (auto e = emit(kNormAddNormF32Name, std::move(chain), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kConcatName && want.size() == 1) {
      // Collect a chain of consecutive dim-1 F32 concats whose intermediates are dead,
      // plus an optional trailing llmp.bf16 whose F32 concat input is dead.
      std::vector<ggml_tensor*> chain{want[0]};
      std::vector<std::size_t> origins{i};
      while (chain.size() < 7 && i + chain.size() < plan_.steps.size()) {
        const std::size_t next_idx = i + chain.size();
        if (consumed[next_idx] ||
            registry_.at(plan_.steps[next_idx].implementation).name != kConcatName ||
            !same_context(i, next_idx) || wanted[next_idx].size() != 1)
          break;
        ggml_tensor* prev = chain.back();
        ggml_tensor* cur = wanted[next_idx][0];
        if (cur->src[0] != prev || !mul_dead(next_idx - 1, prev, cur)) break;
        chain.push_back(cur);
        origins.push_back(next_idx);
      }
      const std::size_t after = i + chain.size();
      if (after < plan_.steps.size() && !consumed[after] &&
          registry_.at(plan_.steps[after].implementation).name == kBf16Name &&
          same_context(i, after) && wanted[after].size() == 1 &&
          wanted[after][0]->src[0] == chain.back() &&
          mul_dead(after - 1, chain.back(), wanted[after][0])) {
        chain.push_back(wanted[after][0]);
        origins.push_back(after);
        std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
        if (ConcatRowsPairs(cnodes, true)) {
          if (auto e = emit(kConcatBf16Name, std::move(chain), origins); !e) return e;
          continue;
        }
        chain.pop_back();
        origins.pop_back();
      }
      if (chain.size() >= 2) {
        std::vector<const ggml_tensor*> cnodes(chain.begin(), chain.end());
        if (ConcatRowsPairs(cnodes, false)) {
          if (auto e = emit(kConcatRowsName, std::move(chain), origins); !e) return e;
          continue;
        }
      }
      if (ConcatVec4Eligible(want[0])) {
        if (auto e = emit(kConcatVec4Name, std::move(want), one); !e) return e;
        continue;
      }
    }
    if (impl.name == kAddName && want.size() == 1) {
      const auto n1 = next_real(i);
      const auto n2 = n1 ? next_real(*n1) : std::nullopt;
      if (n1 && registry_.at(plan_.steps[*n1].implementation).name == kRmsNormMulFused &&
          wanted[*n1].size() == 2) {
        const ggml_tensor* add = want[0];
        ggml_tensor* norm = wanted[*n1][0];
        ggml_tensor* mul = wanted[*n1][1];
        const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        const bool add_norm_ok =
            !overlaps(add, add->src[0], true) && !overlaps(add, add->src[1], true) &&
            !overlaps(add, weight, false) && !overlaps(add, mul, false) &&
            !overlaps(mul, weight, false) && !overlaps(mul, add->src[0], true) &&
            !overlaps(mul, add->src[1], true);
        if (add_norm_ok && n2 && wanted[*n2].size() == 1) {
          const auto n2_name = registry_.at(plan_.steps[*n2].implementation).name;
          if (n2_name == kBf16Name && AddRmsNormMulBf16Pairs(add, norm, mul, wanted[*n2][0])) {
            ggml_tensor* bf16 = wanted[*n2][0];
            if (!overlaps(bf16, add->src[0], false) && !overlaps(bf16, add->src[1], false) &&
                !overlaps(bf16, weight, false) && !overlaps(bf16, add, false) &&
                !overlaps(bf16, mul, false)) {
              const std::array origins{i, *n1, *n2};
              want.push_back(norm);
              want.push_back(mul);
              want.push_back(bf16);
              const std::string_view name =
                  mul_dead(*n1, mul, bf16) ? kAddRmsNormMulBf16ElideName : kAddRmsNormMulBf16Name;
              if (auto e = emit(name, std::move(want), origins); !e) return e;
              continue;
            }
          }
          if (n2_name == kQuantizeQ8Name && AddRmsNormMulQ8Pairs(add, norm, mul, wanted[*n2][0])) {
            ggml_tensor* q8 = wanted[*n2][0];
            if (!overlaps(q8, add->src[0], false) && !overlaps(q8, add->src[1], false) &&
                !overlaps(q8, weight, false) && !overlaps(q8, add, false) &&
                !overlaps(q8, mul, false)) {
              const std::array origins{i, *n1, *n2};
              want.push_back(norm);
              want.push_back(mul);
              want.push_back(q8);
              const std::string_view name =
                  mul_dead(*n1, mul, q8) ? kAddRmsNormMulQ8ElideName : kAddRmsNormMulQ8Name;
              if (auto e = emit(name, std::move(want), origins); !e) return e;
              continue;
            }
          }
          if (n2_name == "ggml.convert" && AddRmsNormMulF16Pairs(add, norm, mul, wanted[*n2][0])) {
            ggml_tensor* copy = wanted[*n2][0];
            const ggml_tensor* half = copy->src[1];
            if (!overlaps(half, add->src[0], false) && !overlaps(half, add->src[1], false) &&
                !overlaps(half, weight, false) && !overlaps(half, add, false) &&
                !overlaps(half, mul, false)) {
              const std::array origins{i, *n1, *n2};
              want.push_back(norm);
              want.push_back(mul);
              want.push_back(copy);
              const std::string_view name =
                  mul_dead(*n1, mul, copy) ? kAddRmsNormMulF16ElideName : kAddRmsNormMulF16Name;
              if (auto e = emit(name, std::move(want), origins); !e) return e;
              continue;
            }
          }
        }
        if (add_norm_ok && AddRmsNormMulPairs(add, norm, mul)) {
          const std::array origins{i, *n1};
          want.push_back(norm);
          want.push_back(mul);
          if (auto e = emit(kAddRmsNormMulName, std::move(want), origins); !e) return e;
          continue;
        }
      }
    }
    if (impl.name == kAddName && want.size() == 1 && AddVec4Pairs(want[0])) {
      if (auto e = emit(kAddVec4Name, std::move(want), one); !e) return e;
      continue;
    }
    if (impl.name == kRmsNormMulFused && want.size() == 2) {
      const auto root_range =
          [&](const ggml_tensor* t) -> std::optional<std::pair<std::size_t, std::size_t>> {
        if (t == nullptr) return std::nullopt;
        const ggml_tensor* r = storage(t);
        auto it = std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
        if (it == made_.end()) return std::nullopt;
        const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
        const auto off = std::ranges::find_if(plan_.placement.offsets,
                                              [tid](const auto& p) { return p.first == tid; });
        if (off == plan_.placement.offsets.end()) return std::nullopt;
        return std::pair<std::size_t, std::size_t>{off->second, ggml_nbytes(r)};
      };
      const auto ranges_overlap = [](std::pair<std::size_t, std::size_t> a,
                                     std::pair<std::size_t, std::size_t> b) {
        return a.first < b.first + b.second && b.first < a.first + a.second;
      };
      const TensorId mul_root =
          !plan_.steps[i].nodes.empty() && p_.node(plan_.steps[i].nodes.back()).out[0].valid()
              ? p_.root(p_.node(plan_.steps[i].nodes.back()).out[0])
              : TensorId{};
      const auto can_hoist = [&](std::size_t j, const ggml_tensor* dst) {
        if (j == i + 1) return true;
        const auto dst_range = root_range(dst);
        if (!dst_range) return false;
        for (std::size_t k = i + 1; k < j; ++k) {
          if (mul_root.valid()) {
            bool mul_written = false;
            for (const NodeId nid : plan_.steps[k].nodes) {
              ir::ForEachWrite(p_, p_.node(nid),
                               [&](TensorId r) { mul_written = mul_written || r == mul_root; });
            }
            if (mul_written) return false;
          }
          if (consumed[k]) continue;
          for (const ggml_tensor* n : wanted[k]) {
            if (n == nullptr) continue;
            if (const auto nr = root_range(n); nr && ranges_overlap(*dst_range, *nr)) return false;
            if (std::ranges::any_of(n->src, [&](const ggml_tensor* s_node) {
                  const auto sr = root_range(s_node);
                  return sr && ranges_overlap(*dst_range, *sr);
                })) {
              return false;
            }
          }
        }
        return true;
      };
      std::size_t bf16_idx = plan_.steps.size();
      for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
        if (consumed[j]) continue;
        if (registry_.at(plan_.steps[j].implementation).name == kBf16Name && same_context(i, j) &&
            wanted[j].size() == 1 && RmsNormMulBf16Pairs(want[0], want[1], wanted[j][0]) &&
            can_hoist(j, wanted[j][0])) {
          bf16_idx = j;
          break;
        }
      }
      if (bf16_idx < plan_.steps.size()) {
        const std::array origins{i, bf16_idx};
        want.push_back(wanted[bf16_idx][0]);
        const std::string_view name = mul_dead(i, want[1], wanted[bf16_idx][0])
                                          ? kRmsNormMulBf16ElideName
                                          : kRmsNormMulBf16Name;
        if (auto e = emit(name, std::move(want), origins); !e) return e;
        continue;
      }
      std::size_t q8_idx = plan_.steps.size();
      for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
        if (consumed[j]) continue;
        if (registry_.at(plan_.steps[j].implementation).name == kQuantizeQ8Name &&
            same_context(i, j) && wanted[j].size() == 1 &&
            RmsNormMulQ8Pairs(want[0], want[1], wanted[j][0]) && can_hoist(j, wanted[j][0])) {
          ggml_tensor* q8 = wanted[j][0];
          const ggml_tensor* weight =
              want[1]->src[0] == want[0] ? want[1]->src[1] : want[1]->src[0];
          if (!overlaps(q8, want[0]->src[0], false) && !overlaps(q8, weight, false) &&
              !overlaps(q8, want[1], false) && !overlaps(want[1], weight, false) &&
              !overlaps(want[1], want[0]->src[0], true)) {
            q8_idx = j;
            break;
          }
        }
      }
      if (q8_idx < plan_.steps.size()) {
        const std::array origins{i, q8_idx};
        want.push_back(wanted[q8_idx][0]);
        const std::string_view name =
            mul_dead(i, want[1], wanted[q8_idx][0]) ? kRmsNormMulQ8ElideName : kRmsNormMulQ8Name;
        if (auto e = emit(name, std::move(want), origins); !e) return e;
        continue;
      }
      std::size_t f16_idx = plan_.steps.size();
      for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
        if (consumed[j]) continue;
        if (registry_.at(plan_.steps[j].implementation).name == "ggml.convert" &&
            same_context(i, j) && wanted[j].size() == 1 &&
            RmsNormMulF16Pairs(want[0], want[1], wanted[j][0]) &&
            can_hoist(j, wanted[j][0]->src[1])) {
          const ggml_tensor* half = wanted[j][0]->src[1];
          const ggml_tensor* weight =
              want[1]->src[0] == want[0] ? want[1]->src[1] : want[1]->src[0];
          if (!overlaps(half, want[0]->src[0], false) && !overlaps(half, weight, false) &&
              !overlaps(half, want[1], false)) {
            f16_idx = j;
            break;
          }
        }
      }
      if (f16_idx < plan_.steps.size()) {
        const std::array origins{i, f16_idx};
        want.push_back(wanted[f16_idx][0]);
        const std::string_view name =
            mul_dead(i, want[1], wanted[f16_idx][0]) ? kRmsNormMulF16ElideName : kRmsNormMulF16Name;
        if (auto e = emit(name, std::move(want), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kRmsNormName && want.size() == 1 && i + 3 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] && !consumed[i + 3] &&
        registry_.at(plan_.steps[i + 1].implementation).name == "ggml.scale" &&
        registry_.at(plan_.steps[i + 2].implementation).name == kMulName &&
        registry_.at(plan_.steps[i + 3].implementation).name == kBf16Name &&
        same_context(i, i + 1) && same_context(i, i + 2) && same_context(i, i + 3) &&
        wanted[i + 1].size() == 1 && wanted[i + 2].size() == 1 && wanted[i + 3].size() == 1 &&
        RmsNormScaleMulBf16Pairs(want[0], wanted[i + 1][0], wanted[i + 2][0], wanted[i + 3][0]) &&
        only_read_by(want[0], wanted[i + 1][0]) &&
        only_read_by(wanted[i + 1][0], wanted[i + 2][0]) &&
        only_read_by(wanted[i + 2][0], wanted[i + 3][0])) {
      const std::array origins{i, i + 1, i + 2, i + 3};
      want.push_back(wanted[i + 1][0]);
      want.push_back(wanted[i + 2][0]);
      want.push_back(wanted[i + 3][0]);
      if (auto e = emit(kRmsNormScaleMulBf16Name, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kAddName && want.size() == 1 && i + 2 < plan_.steps.size() &&
        !consumed[i + 1] && !consumed[i + 2] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kUnaryName &&
        registry_.at(plan_.steps[i + 2].implementation).name == kMulName &&
        same_context(i, i + 1) && same_context(i, i + 2) && wanted[i + 1].size() == 1 &&
        wanted[i + 2].size() == 1 && only_read_by(want[0], wanted[i + 1][0]) &&
        only_read_by(wanted[i + 1][0], wanted[i + 2][0]) &&
        AddSoftplusMulPairs(want[0], wanted[i + 1][0], wanted[i + 2][0])) {
      const ggml_tensor* add = want[0];
      ggml_tensor* sp = wanted[i + 1][0];
      ggml_tensor* mul = wanted[i + 2][0];
      const ggml_tensor* c = mul->src[0] == sp ? mul->src[1] : mul->src[0];
      if (!overlaps(mul, add->src[1], false) && !overlaps(mul, c, false) &&
          !overlaps(mul, add->src[0], true)) {
        const std::array origins{i, i + 1, i + 2};
        want.push_back(sp);
        want.push_back(mul);
        if (auto e = emit(kAddSoftplusMulName, std::move(want), origins); !e) return e;
        continue;
      }
    }
    if (impl.name == kUnaryName && want.size() == 1 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && registry_.at(plan_.steps[i + 1].implementation).name == kMulName &&
        plan_.steps[i + 1].lane == s.lane && wanted[i + 1].size() == 1 &&
        std::ranges::contains(plan_.prologue, i) == std::ranges::contains(plan_.prologue, i + 1) &&
        region_of(i) == region_of(i + 1) && mul_dead(i, want[0], wanted[i + 1][0]) &&
        SigmoidMulPairs(want[0], wanted[i + 1][0])) {
      if (i + 2 < plan_.steps.size() && !consumed[i + 2] &&
          registry_.at(plan_.steps[i + 2].implementation).name == kBf16Name &&
          same_context(i, i + 2) && wanted[i + 2].size() == 1 &&
          mul_dead(i + 1, wanted[i + 1][0], wanted[i + 2][0]) &&
          SigmoidMulBf16Pairs(want[0], wanted[i + 1][0], wanted[i + 2][0])) {
        const std::array origins{i, i + 1, i + 2};
        want.push_back(wanted[i + 1][0]);
        want.push_back(wanted[i + 2][0]);
        if (auto e = emit(kSigmoidMulBf16Name, std::move(want), origins); !e) return e;
        continue;
      }
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kSigmoidMulName, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kDualRmsNormConcatName && want.size() == 1 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] && registry_.at(plan_.steps[i + 1].implementation).name == kBf16Name &&
        same_context(i, i + 1) && wanted[i + 1].size() == 1 &&
        mul_dead(i, want[0], wanted[i + 1][0]) &&
        DualRmsNormConcatBf16Pairs(want[0], wanted[i + 1][0]) &&
        !overlaps(wanted[i + 1][0], want[0]->src[0], false) &&
        !overlaps(wanted[i + 1][0], want[0]->src[1], false)) {
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kDualRmsNormConcatBf16Name, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kDsv4CombineName && want.size() == 2 && i + 1 < plan_.steps.size() &&
        registry_.at(plan_.steps[i + 1].implementation).name == kDsv4HcPostNormF16Name &&
        plan_.steps[i + 1].lane == s.lane && wanted[i + 1].size() == 2 &&
        Dsv4HcPostExpertsFits(want[0], want[1], wanted[i + 1][0], wanted[i + 1][1])) {
      want.insert(want.end(), wanted[i + 1].begin(), wanted[i + 1].end());
      const std::array origins{i, i + 1};
      if (auto e = emit(kDsv4HcPostExpertsNormF16Name, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kSsmOwnersConvName && want.size() == 1 && i + 1 < plan_.steps.size() &&
        !consumed[i + 1] &&
        registry_.at(plan_.steps[i + 1].implementation).name == kSsmOwnersScanName &&
        same_context(i, i + 1) && wanted[i + 1].size() == 1 &&
        mul_dead(i, want[0], wanted[i + 1][0]) &&
        SsmOwnersConvScanPairs(want[0], wanted[i + 1][0])) {
      const std::array origins{i, i + 1};
      want.push_back(wanted[i + 1][0]);
      if (auto e = emit(kSsmOwnersConvScanName, std::move(want), origins); !e) return e;
      continue;
    }
    if (impl.name == kGdnOwnersStepName && want.size() == 1) {
      if (const auto next = next_real(i);
          next && registry_.at(plan_.steps[*next].implementation).name == kGdnNormGateName &&
          wanted[*next].size() == 1 && dead_tensor(want[0], wanted[*next][0]) &&
          GdnOwnersStepNormGatePairs(want[0], wanted[*next][0])) {
        ggml_tensor* const st_step = want[0];
        ggml_tensor* const ng = wanted[*next][0];
        auto same_storage = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
          if (a == nullptr || b == nullptr) return false;
          const ggml_tensor* sa = storage(a);
          const ggml_tensor* sb = storage(b);
          if (sa == sb) return true;
          auto holder_of = [&](const ggml_tensor* r) -> TensorId {
            const auto it =
                std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
            if (it == made_.end()) return {};
            const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
            const TensorId h = Within(tid);
            return h.valid() ? h : tid;
          };
          const TensorId ha = holder_of(sa);
          const TensorId hb = holder_of(sb);
          return ha.valid() && ha == hb;
        };
        bool disjoint = !same_storage(ng, st_step->src[0]) && !same_storage(ng, st_step->src[1]) &&
                        !same_storage(ng, st_step->src[2]);
        const int owners = LlmpOpInt(st_step, 0);
        for (int o = 0; disjoint && o < owners; ++o) {
          const ggml_tensor* st = st_step->src[3 + o];
          disjoint = !same_storage(ng, st) && !same_storage(st, ng->src[1]) &&
                     !same_storage(st, ng->src[2]);
        }
        if (disjoint) {
          const std::array origins{i, *next};
          want.push_back(ng);
          if (auto e = emit(kGdnOwnersStepNormGateName, std::move(want), origins); !e) return e;
          continue;
        }
      }
    }
    if (impl.name == kGdnConvName && want.size() == 1 && want[0] != nullptr) {
      ggml_tensor* const conv = want[0];
      const ggml_tensor* x = conv->src[0];
      const ggml_tensor* hist = conv->src[1];
      const ggml_tensor* w = conv->src[2];
      const std::size_t elem_bytes = x != nullptr ? ggml_type_size(x->type) : 0;
      const std::size_t x_align = 4 * elem_bytes;
      const bool x_aligned =
          x != nullptr && x_align > 0 &&
          (x->data == nullptr || (reinterpret_cast<std::uintptr_t>(x->data) % x_align) == 0) &&
          (x->view_offs % x_align) == 0 && (x->nb[1] % x_align) == 0;
      if (x_aligned && hist != nullptr && w != nullptr) {
        std::optional<std::size_t> target_chunk;
        for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
          if (consumed[j] || !same_context(i, j) || wanted[j].size() != 1 ||
              wanted[j][0] == nullptr) {
            continue;
          }
          const std::string_view jname = registry_.at(plan_.steps[j].implementation).name;
          if ((jname == kKdaFusedChunkName || jname == kKdaChunkName) &&
              KdaConvChunkPairs(conv, wanted[j][0]) && dead_tensor(conv, wanted[j][0])) {
            target_chunk = j;
            break;
          }
        }
        if (target_chunk) {
          const ggml_tensor* chunk = wanted[*target_chunk][0];
          const ggml_tensor* st = chunk->src[5];
          const std::string_view jname =
              registry_.at(plan_.steps[*target_chunk].implementation).name;
          const ggml_tensor* write_out = chunk;
          if (jname == kKdaFusedChunkName) {
            if (const auto next = next_real(*target_chunk);
                next && registry_.at(plan_.steps[*next].implementation).name == kGdnNormGateName &&
                wanted[*next].size() == 1 && dead_tensor(chunk, wanted[*next][0]) &&
                KdaChunkNormGatePairs(chunk, wanted[*next][0])) {
              const ggml_tensor* ng = wanted[*next][0];
              if (!overlaps(ng, chunk->src[4], false) && !overlaps(ng, st, false) &&
                  !overlaps(st, ng->src[1], false) && !overlaps(st, ng->src[2], false) &&
                  !overlaps(ng, chunk->src[3], false)) {
                write_out = ng;
              }
            }
          }
          bool safe = true;
          for (const ggml_tensor* inp : {x, hist, w}) {
            if (overlaps(write_out, inp, false) || overlaps(st, inp, false)) {
              safe = false;
              break;
            }
          }
          std::optional<std::size_t> hist_store;
          auto step_writes_tensor = [&](std::size_t k, const ggml_tensor* target) {
            bool hit = false;
            for (const NodeId nid : plan_.steps[k].nodes) {
              ir::ForEachWrite(p_, p_.node(nid), [&](TensorId r) {
                const ggml_tensor* wt = r.valid() && r.v < made_.size() ? made_[r.v] : nullptr;
                if (wt != nullptr && overlaps(wt, target, false)) hit = true;
              });
            }
            for (const ggml_tensor* n : wanted[k]) {
              if (n != nullptr && overlaps(n, target, false)) hit = true;
            }
            return hit;
          };
          for (std::size_t k = i + 1; safe && k < *target_chunk; ++k) {
            if (step_writes_tensor(k, x) || step_writes_tensor(k, w)) {
              safe = false;
              break;
            }
            if (step_writes_tensor(k, hist)) {
              const bool is_set_rows =
                  !consumed[k] && !hist_store.has_value() && same_context(k, *target_chunk) &&
                  wanted[k].size() == 1 && wanted[k][0] != nullptr &&
                  wanted[k][0]->op == GGML_OP_SET_ROWS && wanted[k][0]->src[0] != nullptr &&
                  wanted[k][0]->src[1] != nullptr && wanted[k][0]->src[2] != nullptr &&
                  storage(wanted[k][0]->src[2]) == storage(hist);
              if (!is_set_rows) {
                safe = false;
                break;
              }
              const ggml_tensor* sr = wanted[k][0];
              if (overlaps(write_out, sr->src[0], false) ||
                  overlaps(write_out, sr->src[1], false) || overlaps(st, sr->src[0], false) ||
                  overlaps(st, sr->src[1], false)) {
                safe = false;
                break;
              }
              hist_store = k;
            }
          }
          if (safe && hist_store.has_value()) {
            const ggml_tensor* sr = wanted[*hist_store][0];
            for (std::size_t m = *hist_store + 1; safe && m < *target_chunk; ++m) {
              if (step_writes_tensor(m, sr->src[0]) || step_writes_tensor(m, sr->src[1])) {
                safe = false;
                break;
              }
              for (const ggml_tensor* n : wanted[m]) {
                if (n == nullptr) continue;
                for (const ggml_tensor* sn : n->src) {
                  if (sn != nullptr && overlaps(sn, sr->src[2], false)) safe = false;
                }
              }
            }
          }
          if (safe) {
            deferred_kda_conv[*target_chunk] = i;
            if (hist_store.has_value()) {
              deferred_kda_conv_store[*target_chunk] = *hist_store;
              consumed[*hist_store] = true;
            }
            continue;
          }
        }
      }
    }
    if (impl.name == kUnaryName && want.size() == 1 && want[0] != nullptr &&
        want[0]->op == GGML_OP_UNARY && ggml_get_unary_op(want[0]) == GGML_UNARY_OP_SIGMOID &&
        want[0]->src[0] != nullptr) {
      ggml_tensor* const beta_sig = want[0];
      const ggml_tensor* beta_raw = beta_sig->src[0];
      std::optional<std::size_t> target_step;
      for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
        if (consumed[j] || !same_context(i, j) || wanted[j].size() != 1 ||
            wanted[j][0] == nullptr) {
          continue;
        }
        if (registry_.at(plan_.steps[j].implementation).name == kKdaOwnersStepName &&
            KdaOwnersStepBetaSigmoidPairs(beta_sig, wanted[j][0]) &&
            dead_tensor(beta_sig, wanted[j][0])) {
          target_step = j;
          break;
        }
      }
      if (target_step) {
        const ggml_tensor* step = wanted[*target_step][0];
        const int owners = LlmpOpInt(step, 0);
        bool safe = !overlaps(step, beta_raw, false);
        for (int o = 0; safe && o < owners; ++o) {
          if (overlaps(step->src[3 + o], beta_raw, false)) safe = false;
        }
        for (std::size_t k = i + 1; safe && k < *target_step; ++k) {
          for (const NodeId nid : plan_.steps[k].nodes) {
            ir::ForEachWrite(p_, p_.node(nid), [&](TensorId r) {
              const ggml_tensor* w = r.valid() && r.v < made_.size() ? made_[r.v] : nullptr;
              if (w != nullptr && overlaps(w, beta_raw, false)) safe = false;
            });
          }
          for (const ggml_tensor* n : wanted[k]) {
            if (n != nullptr && overlaps(n, beta_raw, false)) safe = false;
          }
        }
        if (safe) {
          deferred_kda_beta_sig[*target_step] = i;
          continue;
        }
      }
    }
    if (impl.name == kKdaDecayGateName && want.size() == 1 && want[0] != nullptr) {
      ggml_tensor* const decay = want[0];
      const ggml_tensor* alpha = decay->src[0];
      const ggml_tensor* dt_b = decay->src[1];
      const ggml_tensor* a_in = decay->src[2];
      const auto aligned16_meta = [](const ggml_tensor* t) {
        return t != nullptr &&
               (t->data == nullptr || (reinterpret_cast<std::uintptr_t>(t->data) % 16) == 0) &&
               (t->view_offs % 16) == 0 && (t->nb[1] % 16) == 0 && (t->nb[2] % 16) == 0 &&
               (t->nb[3] % 16) == 0;
      };
      const bool chunk_aligned = aligned16_meta(alpha) && dt_b != nullptr &&
                                 (dt_b->ne[0] == 1 || aligned16_meta(dt_b)) && a_in != nullptr &&
                                 (a_in->ne[0] == 1 || aligned16_meta(a_in));
      std::optional<std::size_t> target_chunk;
      bool target_is_owners = false;
      for (std::size_t j = i + 1; j < plan_.steps.size(); ++j) {
        if (consumed[j] || !same_context(i, j) || wanted[j].size() != 1 ||
            wanted[j][0] == nullptr) {
          continue;
        }
        const std::string_view jname = registry_.at(plan_.steps[j].implementation).name;
        if (chunk_aligned && (jname == kKdaFusedChunkName || jname == kKdaChunkName) &&
            KdaDecayChunkPairs(decay, wanted[j][0]) && dead_tensor(decay, wanted[j][0])) {
          target_chunk = j;
          break;
        }
        if (jname == kKdaOwnersStepName && KdaOwnersStepDecayPairs(decay, wanted[j][0]) &&
            dead_tensor(decay, wanted[j][0])) {
          target_chunk = j;
          target_is_owners = true;
          break;
        }
      }
      if (target_chunk) {
        const ggml_tensor* target = wanted[*target_chunk][0];
        bool safe = true;
        if (target_is_owners) {
          const int owners = LlmpOpInt(target, 0);
          for (const ggml_tensor* inp : {alpha, dt_b, a_in}) {
            if (overlaps(target, inp, false)) {
              safe = false;
              break;
            }
            for (int o = 0; safe && o < owners; ++o) {
              if (overlaps(target->src[3 + o], inp, false)) safe = false;
            }
          }
        } else {
          const ggml_tensor* st = target->src[5];
          const ggml_tensor* paired_ng = nullptr;
          if (deferred_kda_conv[*target_chunk].has_value() &&
              registry_.at(plan_.steps[*target_chunk].implementation).name == kKdaFusedChunkName) {
            if (const auto next = next_real(*target_chunk);
                next && registry_.at(plan_.steps[*next].implementation).name == kGdnNormGateName &&
                wanted[*next].size() == 1 && dead_tensor(target, wanted[*next][0]) &&
                KdaChunkNormGatePairs(target, wanted[*next][0])) {
              paired_ng = wanted[*next][0];
            }
          }
          for (const ggml_tensor* inp : {alpha, dt_b, a_in}) {
            if (overlaps(target, inp, false) || overlaps(st, inp, false) ||
                (paired_ng != nullptr && overlaps(paired_ng, inp, false))) {
              safe = false;
              break;
            }
          }
        }
        for (std::size_t k = i + 1; safe && k < *target_chunk; ++k) {
          for (const NodeId nid : plan_.steps[k].nodes) {
            ir::ForEachWrite(p_, p_.node(nid), [&](TensorId r) {
              const ggml_tensor* w = r.valid() && r.v < made_.size() ? made_[r.v] : nullptr;
              if (w == nullptr) return;
              for (const ggml_tensor* inp : {alpha, dt_b, a_in}) {
                if (overlaps(w, inp, false)) safe = false;
              }
            });
          }
          for (const ggml_tensor* n : wanted[k]) {
            if (n == nullptr) continue;
            for (const ggml_tensor* inp : {alpha, dt_b, a_in}) {
              if (overlaps(n, inp, false)) safe = false;
            }
          }
        }
        if (safe) {
          deferred_kda_decay[*target_chunk] = i;
          continue;
        }
      }
    }
    if (impl.name == kKdaOwnersStepName && want.size() == 1 &&
        (deferred_kda_decay[i].has_value() || deferred_kda_beta_sig[i].has_value())) {
      std::vector<ggml_tensor*> nodes;
      std::vector<std::size_t> origins;
      if (deferred_kda_decay[i].has_value()) {
        nodes.push_back(wanted[*deferred_kda_decay[i]][0]);
        origins.push_back(*deferred_kda_decay[i]);
      }
      if (deferred_kda_beta_sig[i].has_value()) {
        nodes.push_back(wanted[*deferred_kda_beta_sig[i]][0]);
        origins.push_back(*deferred_kda_beta_sig[i]);
      }
      nodes.push_back(want[0]);
      origins.push_back(i);
      if (auto e = emit(kKdaOwnersStepFusedName, std::move(nodes), origins); !e) return e;
      continue;
    }
    if ((impl.name == kKdaFusedChunkName || impl.name == kKdaChunkName) && want.size() == 1 &&
        (deferred_kda_conv[i].has_value() || deferred_kda_decay[i].has_value())) {
      ggml_tensor* const conv =
          deferred_kda_conv[i].has_value() ? wanted[*deferred_kda_conv[i]][0] : nullptr;
      ggml_tensor* const decay =
          deferred_kda_decay[i].has_value() ? wanted[*deferred_kda_decay[i]][0] : nullptr;
      ggml_tensor* const chunk = want[0];
      auto emit_deferred_store = [&]() -> std::expected<void, KernelFailure> {
        if (!deferred_kda_conv_store[i].has_value()) return {};
        const std::size_t store_idx = *deferred_kda_conv_store[i];
        consumed[store_idx] = false;
        const std::array store_origin{store_idx};
        return emit(registry_.at(plan_.steps[store_idx].implementation).name, wanted[store_idx],
                    store_origin);
      };
      if (impl.name == kKdaFusedChunkName) {
        if (const auto next = next_real(i);
            next && registry_.at(plan_.steps[*next].implementation).name == kGdnNormGateName &&
            wanted[*next].size() == 1 && dead_tensor(chunk, wanted[*next][0]) &&
            KdaChunkNormGatePairs(chunk, wanted[*next][0])) {
          ggml_tensor* const ng = wanted[*next][0];
          const ggml_tensor* st = chunk->src[5];
          bool disjoint = !overlaps(ng, chunk->src[4], false) && !overlaps(ng, st, false) &&
                          !overlaps(st, ng->src[1], false) && !overlaps(st, ng->src[2], false);
          if (decay != nullptr) {
            disjoint = disjoint && !overlaps(ng, decay->src[0], false) &&
                       !overlaps(ng, decay->src[1], false) && !overlaps(ng, decay->src[2], false);
          } else {
            disjoint = disjoint && !overlaps(ng, chunk->src[3], false);
          }
          if (conv != nullptr) {
            disjoint = disjoint && !overlaps(ng, conv->src[0], false) &&
                       !overlaps(ng, conv->src[1], false) && !overlaps(ng, conv->src[2], false);
          } else {
            disjoint = disjoint && !overlaps(ng, chunk->src[0], false) &&
                       !overlaps(ng, chunk->src[1], false) && !overlaps(ng, chunk->src[2], false);
          }
          if (disjoint) {
            if (conv != nullptr) {
              std::vector<ggml_tensor*> nodes{conv};
              std::vector<std::size_t> origins{*deferred_kda_conv[i]};
              if (decay != nullptr) {
                nodes.push_back(decay);
                origins.push_back(*deferred_kda_decay[i]);
              }
              nodes.push_back(chunk);
              nodes.push_back(ng);
              origins.push_back(i);
              origins.push_back(*next);
              if (auto e = emit(kKdaConvDecayChunkNormGateName, std::move(nodes), origins); !e)
                return e;
              if (auto e = emit_deferred_store(); !e) return e;
              continue;
            }
            const std::array origins{*deferred_kda_decay[i], i, *next};
            if (auto e = emit(kKdaDecayChunkNormGateName, {decay, chunk, ng}, origins); !e)
              return e;
            continue;
          }
        }
      }
      if (conv != nullptr) {
        std::vector<ggml_tensor*> nodes{conv};
        std::vector<std::size_t> origins{*deferred_kda_conv[i]};
        if (decay != nullptr) {
          nodes.push_back(decay);
          origins.push_back(*deferred_kda_decay[i]);
        }
        nodes.push_back(chunk);
        origins.push_back(i);
        if (auto e = emit(kKdaConvDecayChunkName, std::move(nodes), origins); !e) return e;
        if (auto e = emit_deferred_store(); !e) return e;
        continue;
      }
      const std::array origins{*deferred_kda_decay[i], i};
      if (auto e = emit(kKdaDecayChunkName, {decay, chunk}, origins); !e) return e;
      continue;
    }
    const bool pair_gdn = impl.name == kGdnStepName;
    const bool pair_kda = impl.name == kKdaFusedChunkName;
    if ((pair_gdn || pair_kda) && want.size() == 1) {
      if (const auto next = next_real(i);
          next && registry_.at(plan_.steps[*next].implementation).name == kGdnNormGateName &&
          wanted[*next].size() == 1 && dead_tensor(want[0], wanted[*next][0]) &&
          (pair_gdn ? GdnStepNormGatePairs(want[0], wanted[*next][0])
                    : KdaChunkNormGatePairs(want[0], wanted[*next][0]))) {
        ggml_tensor* const st_step = want[0];
        ggml_tensor* const ng = wanted[*next][0];
        auto same_storage = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
          if (a == nullptr || b == nullptr) return false;
          const ggml_tensor* sa = storage(a);
          const ggml_tensor* sb = storage(b);
          if (sa == sb) return true;
          auto holder_of = [&](const ggml_tensor* r) -> TensorId {
            const auto it =
                std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
            if (it == made_.end()) return {};
            const TensorId tid{static_cast<std::uint32_t>(it - made_.begin())};
            const TensorId h = Within(tid);
            return h.valid() ? h : tid;
          };
          const TensorId ha = holder_of(sa);
          const TensorId hb = holder_of(sb);
          return ha.valid() && ha == hb;
        };
        const ggml_tensor* st = st_step->src[5];
        const bool disjoint =
            !same_storage(ng, st_step->src[0]) && !same_storage(ng, st_step->src[1]) &&
            !same_storage(ng, st_step->src[2]) && !same_storage(ng, st_step->src[3]) &&
            !same_storage(ng, st_step->src[4]) && !same_storage(ng, st) &&
            !same_storage(st, ng->src[1]) && !same_storage(st, ng->src[2]);
        if (disjoint) {
          const std::array origins{i, *next};
          want.push_back(ng);
          if (auto e = emit(pair_gdn ? kGdnStepNormGateName : kKdaChunkNormGateName,
                            std::move(want), origins);
              !e)
            return e;
          continue;
        }
      }
    }
    if (impl.name == kBlockMixName && want.size() == 1 && want[0] != nullptr &&
        want[0]->src[0] != nullptr && want[0]->src[1] != nullptr) {
      ggml_tensor* mix = want[0];
      const std::int64_t w = mix->ne[0];
      const int q = static_cast<int>(mix->src[1]->ne[1]);
      const std::int64_t rows = mix->ne[2];
      // Fuse BlockMix (q == 1) -> DualRmsNormConcat(x, mix) [-> llmp.bf16]
      // into one launch, avoiding re-reading `mix` from DRAM while still
      // materializing `mix` for downstream DualGateProjTanhMix.
      if (q == 1) {
        if (const auto dual_step = next_real(i);
            dual_step &&
            registry_.at(plan_.steps[*dual_step].implementation).name == kDualRmsNormConcatName &&
            wanted[*dual_step].size() == 1 && wanted[*dual_step][0] != nullptr) {
          ggml_tensor* dual = wanted[*dual_step][0];
          const ggml_tensor* x = dual->src[0];
          const ggml_tensor* m = dual->src[1];
          const bool m_is_mix =
              (m == mix) || (m != nullptr && m->view_src == mix && m->view_offs == 0);
          if (m_is_mix && x != nullptr && m->ne[0] == w && m->ne[1] == rows && x->ne[0] == w &&
              x->ne[1] == rows && !overlaps(mix, x, false)) {
            if (const auto bf16_step = next_real(*dual_step);
                bf16_step &&
                registry_.at(plan_.steps[*bf16_step].implementation).name == kBf16Name &&
                wanted[*bf16_step].size() == 1 && wanted[*bf16_step][0] != nullptr &&
                dead_tensor(dual, wanted[*bf16_step][0]) &&
                DualRmsNormConcatBf16Pairs(dual, wanted[*bf16_step][0])) {
              ggml_tensor* bf16 = wanted[*bf16_step][0];
              if (!overlaps(bf16, mix, false) && !overlaps(bf16, mix->src[0], false) &&
                  !overlaps(bf16, mix->src[1], false) &&
                  (mix->src[2] == nullptr || !overlaps(bf16, mix->src[2], false)) &&
                  !overlaps(bf16, x, false)) {
                const std::array origins{i, *dual_step, *bf16_step};
                want.push_back(dual);
                want.push_back(bf16);
                if (auto e = emit(kBlockMixDualRmsNormConcatBf16Name, std::move(want), origins); !e)
                  return e;
                continue;
              }
            }
            if (!overlaps(dual, mix, false) && !overlaps(dual, mix->src[0], false) &&
                !overlaps(dual, mix->src[1], false) &&
                (mix->src[2] == nullptr || !overlaps(dual, mix->src[2], false)) &&
                !overlaps(dual, x, false)) {
              const std::array origins{i, *dual_step};
              want.push_back(dual);
              if (auto e = emit(kBlockMixDualRmsNormConcatName, std::move(want), origins); !e)
                return e;
              continue;
            }
          }
        }
      }
      if (q >= 1 && q <= 4) {
        struct QGroup {
          std::optional<std::size_t> cont_step;
          ggml_tensor* cont = nullptr;
          std::optional<std::size_t> norm_step;
          ggml_tensor* norm = nullptr;
          ggml_tensor* mul = nullptr;
          const ggml_tensor* weight = nullptr;
          std::optional<std::size_t> bf16_step;
          ggml_tensor* bf16 = nullptr;
        };
        std::array<QGroup, 4> groups{};
        std::vector<std::size_t> origins{i};
        int matched_norms = 0;
        std::optional<std::size_t> cur = next_real(i);
        while (cur && matched_norms < q) {
          const std::string_view cname = registry_.at(plan_.steps[*cur].implementation).name;
          if (cname == kContName && wanted[*cur].size() == 1 && wanted[*cur][0] != nullptr &&
              wanted[*cur][0]->op == GGML_OP_CONT) {
            const auto qi = BlockMixQueryIndex(mix, wanted[*cur][0]);
            if (!qi || groups[static_cast<std::size_t>(*qi)].cont_step.has_value() ||
                groups[static_cast<std::size_t>(*qi)].norm_step.has_value()) {
              break;
            }
            groups[static_cast<std::size_t>(*qi)].cont_step = *cur;
            groups[static_cast<std::size_t>(*qi)].cont = wanted[*cur][0];
            origins.push_back(*cur);
            cur = next_real(*cur);
            continue;
          }
          if ((cname == kRmsNormMulFused && wanted[*cur].size() == 2) ||
              (cname == kRmsNormName && wanted[*cur].size() == 1)) {
            ggml_tensor* norm = wanted[*cur][0];
            ggml_tensor* mul = cname == kRmsNormMulFused ? wanted[*cur][1] : nullptr;
            if (norm == nullptr || norm->op != GGML_OP_RMS_NORM || norm->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(norm) || norm->ne[0] != w || norm->ne[1] != rows ||
                norm->ne[2] != 1 || norm->ne[3] != 1) {
              break;
            }
            const auto qi = BlockMixQueryIndex(mix, norm->src[0]);
            if (!qi || groups[static_cast<std::size_t>(*qi)].norm_step.has_value()) break;
            auto& g = groups[static_cast<std::size_t>(*qi)];
            if (g.cont != nullptr && (norm->src[0] != g.cont || !dead_tensor(g.cont, norm))) {
              break;
            }
            if (g.cont == nullptr && norm->src[0] != nullptr && norm->src[0]->op == GGML_OP_CONT) {
              break;
            }
            const ggml_tensor* weight = nullptr;
            if (mul != nullptr) {
              if (mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm)) break;
              weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
              if (weight == nullptr || weight->type != GGML_TYPE_F32 || weight->ne[0] != w ||
                  ggml_nelements(weight) != w || weight->nb[0] != sizeof(float) ||
                  mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
                  !ggml_are_same_shape(mul, norm)) {
                break;
              }
            }
            g.norm_step = *cur;
            g.norm = norm;
            g.mul = mul;
            g.weight = weight;
            origins.push_back(*cur);
            ++matched_norms;
            auto nxt = next_real(*cur);
            if (mul != nullptr && nxt &&
                registry_.at(plan_.steps[*nxt].implementation).name == kBf16Name &&
                wanted[*nxt].size() == 1 && RmsNormMulBf16Pairs(norm, mul, wanted[*nxt][0])) {
              g.bf16_step = *nxt;
              g.bf16 = wanted[*nxt][0];
              origins.push_back(*nxt);
              nxt = next_real(*nxt);
            }
            cur = nxt;
            continue;
          }
          break;
        }
        if (matched_norms == q) {
          bool mix_dead = true;
          for (const ggml_tensor* k : out_.keep) {
            if (storage(k) == mix) mix_dead = false;
          }
          for (const TensorId o : p_.outputs()) {
            if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == mix) mix_dead = false;
          }
          for (const TensorId k : p_.keep()) {
            if (made_.at(k.v) != nullptr && storage(made_.at(k.v)) == mix) mix_dead = false;
          }
          for (std::size_t si = 0; mix_dead && si < wanted.size(); ++si) {
            if (std::ranges::contains(origins, si)) continue;
            for (const ggml_tensor* n : wanted[si]) {
              if (n == nullptr) continue;
              for (const auto* s_node : n->src) {
                if (storage(s_node) == mix) mix_dead = false;
              }
              if (storage(n->view_src) == mix) mix_dead = false;
            }
          }
          const bool emit_mix = !mix_dead;
          bool any_bf16 = false;
          bool all_bf16_elide = true;
          for (int k = 0; k < q; ++k) {
            const auto& g = groups[static_cast<std::size_t>(k)];
            if (g.bf16 != nullptr) {
              any_bf16 = true;
              if (!mul_dead(*g.norm_step, g.mul, g.bf16)) all_bf16_elide = false;
            }
          }
          const bool emit_f32 = emit_mix || !any_bf16 || !all_bf16_elide;
          std::array<const ggml_tensor*, 7> inputs{};
          std::size_t n_inputs = 0;
          inputs[n_inputs++] = mix->src[0];
          inputs[n_inputs++] = mix->src[1];
          if (mix->src[2] != nullptr) inputs[n_inputs++] = mix->src[2];
          std::array<const ggml_tensor*, 9> outputs{};
          std::size_t n_outputs = 0;
          if (emit_mix) outputs[n_outputs++] = mix;
          for (int k = 0; k < q; ++k) {
            const auto& g = groups[static_cast<std::size_t>(k)];
            if (g.weight != nullptr) inputs[n_inputs++] = g.weight;
            const ggml_tensor* f32_out = g.mul != nullptr ? g.mul : g.norm;
            if (g.bf16 == nullptr || emit_f32) outputs[n_outputs++] = f32_out;
            if (g.bf16 != nullptr) outputs[n_outputs++] = g.bf16;
          }
          bool safe = true;
          for (std::size_t oi = 0; safe && oi < n_outputs; ++oi) {
            for (std::size_t ii = 0; safe && ii < n_inputs; ++ii) {
              const bool allow_same = mix->src[2] != nullptr && inputs[ii] == mix->src[2] &&
                                      outputs[oi] != mix && outputs[oi]->type == GGML_TYPE_F32;
              if (overlaps(outputs[oi], inputs[ii], allow_same)) safe = false;
            }
            for (std::size_t oj = oi + 1; safe && oj < n_outputs; ++oj) {
              if (overlaps(outputs[oi], outputs[oj], false)) safe = false;
            }
          }
          if (safe) {
            std::vector<ggml_tensor*> fused_nodes;
            fused_nodes.reserve(1 + static_cast<std::size_t>(q) * 3);
            fused_nodes.push_back(mix);
            for (int k = 0; k < q; ++k) {
              const auto& g = groups[static_cast<std::size_t>(k)];
              fused_nodes.push_back(g.norm);
              if (g.mul != nullptr) fused_nodes.push_back(g.mul);
              if (g.bf16 != nullptr) fused_nodes.push_back(g.bf16);
            }
            const std::string_view recipe =
                !emit_f32 ? kBlockMixRmsNormBf16ElideName
                          : (emit_mix ? kBlockMixRmsNormName : kBlockMixRmsNormElideName);
            if (auto e = emit(recipe, std::move(fused_nodes), origins); !e) return e;
            continue;
          }
        }
      }
    }
    if (impl.name == kRmsNormMulFused && want.size() == 2 &&
        RmsNormMulVec256Pairs(want[0], want[1])) {
      const ggml_tensor* weight = want[1]->src[0] == want[0] ? want[1]->src[1] : want[1]->src[0];
      if (!overlaps(want[1], weight, false) && !overlaps(want[1], want[0]->src[0], true)) {
        if (auto e = emit(kRmsNormMulVec256Name, std::move(want), one); !e) return e;
        continue;
      }
    }
    if (impl.name == kRmsNormName && want.size() == 1 && RmsNormVec256Pairs(want[0]) &&
        !overlaps(want[0], want[0]->src[0], true)) {
      if (auto e = emit(kRmsNormVec256Name, std::move(want), one); !e) return e;
      continue;
    }
    const auto combine_inputs_disjoint = [&](const ggml_tensor* combine,
                                             const ggml_tensor* dst) -> bool {
      for (const ggml_tensor* s_node : combine->src) {
        if (s_node != nullptr && overlaps(dst, s_node, false)) return false;
      }
      return true;
    };
    const auto try_combine_epilogue =
        [&](ggml_tensor* combine,
            std::size_t combine_step) -> std::optional<std::pair<std::string_view, std::size_t>> {
      const auto next = next_real(combine_step);
      if (!next || wanted[*next].size() != 1) return std::nullopt;
      const std::string_view next_name = registry_.at(plan_.steps[*next].implementation).name;
      ggml_tensor* consumer = wanted[*next][0];
      if (next_name == kAddName && dead_tensor(combine, consumer) &&
          MoeCombineAddPairs(combine, consumer)) {
        // If Add is immediately followed by RmsNormMul (which fuses Add+RmsNormMul
        // into one AddRmsNormMulVec256 launch with L2-resident combine output),
        // let AddRmsNormMul take Add so launch count is unchanged and Vec256 stays intact.
        const auto after_add = next_real(*next);
        const bool taken_by_add_norm =
            after_add &&
            registry_.at(plan_.steps[*after_add].implementation).name == kRmsNormMulFused;
        const ggml_tensor* residual =
            storage(consumer->src[0]) == combine ? consumer->src[1] : consumer->src[0];
        if (!taken_by_add_norm && combine_inputs_disjoint(combine, consumer) &&
            !overlaps(consumer, residual, true)) {
          return std::pair{kMoeCombineAddName, *next};
        }
      }
      if (next_name == kHcCombineName && dead_tensor(combine, consumer) &&
          MoeCombineHcPairs(combine, consumer)) {
        if (combine_inputs_disjoint(combine, consumer) &&
            !overlaps(consumer, consumer->src[0], true) &&
            !overlaps(consumer, consumer->src[2], false)) {
          return std::pair{kMoeCombineHcName, *next};
        }
      }
      if (next_name == kHcPrepName && dead_tensor(combine, consumer) &&
          MoeCombineHcPrepPairs(combine, consumer)) {
        if (combine_inputs_disjoint(combine, consumer)) {
          return std::pair{kMoeCombineHcPrepName, *next};
        }
      }
      return std::nullopt;
    };
    if (impl.name == kGemmBf16Name && want.size() == 1 && CompactSiblingsEligible(want[0])) {
      std::vector<ggml_tensor*> siblings{want[0]};
      std::vector<std::size_t> origins{i};
      for (std::size_t k = i + 1; k < plan_.steps.size() && siblings.size() < 4; ++k) {
        if (consumed[k] || !same_context(i, k) || wanted[k].size() != 1 ||
            registry_.at(plan_.steps[k].implementation).name != kGemmBf16Name)
          break;
        auto* n = wanted[k][0];
        if (!CompactSiblingsEligible(n) || n->src[1] != want[0]->src[1] ||
            n->type != want[0]->type || std::ranges::any_of(siblings, [&](const auto* p) {
              return overlaps(n, p, false) || overlaps(n, p->src[0], false) ||
                     overlaps(p, n->src[0], false);
            }))
          break;
        siblings.push_back(n);
        origins.push_back(k);
      }
      if (siblings.size() > 1) {
        if (auto e = emit(kGemmBf16SiblingsMmaName, std::move(siblings), origins); !e) return e;
        continue;
      }
    }
    // Fuse 2-3 sibling dense llmp.vecq projections sharing the same Q8_1 input
    // (e.g. Q+K+V, ssm_in siblings, drafter projections) into one
    // llmp.vecq.siblings launch with safe PDL.
    if (impl.name == "llmp.vecq.dense" && want.size() == 1 && VecQSiblingsEligible(want[0]) &&
        LlmpOpInt(want[0], 0) <= 8 && !overlaps(want[0], want[0]->src[1], false) &&
        !overlaps(want[0], want[0]->src[0], false)) {
      std::vector<ggml_tensor*> sib_nodes = {want[0]};
      std::vector<std::size_t> sib_origins = {i};
      const ggml_tensor* const q8 = want[0]->src[1];
      constexpr std::size_t kMaxLookahead = 12;
      std::size_t seen = 0;
      for (std::size_t k = i + 1;
           k < plan_.steps.size() && sib_nodes.size() < static_cast<std::size_t>(kVecQSiblingsMax);
           ++k) {
        if (!same_context(i, k)) break;
        if (consumed[k] || wanted[k].empty()) continue;
        if (++seen > kMaxLookahead) break;
        bool writes_q8 = false;
        for (const ggml_tensor* wt : wanted[k]) {
          if (overlaps(wt, q8, false)) {
            writes_q8 = true;
            break;
          }
        }
        if (writes_q8) break;
        if (registry_.at(plan_.steps[k].implementation).name == "llmp.vecq.dense" &&
            wanted[k].size() == 1 && VecQSiblingsCompatible(want[0], wanted[k][0])) {
          ggml_tensor* const cand = wanted[k][0];
          bool safe = !overlaps(cand, q8, false) && !overlaps(cand, cand->src[0], false);
          for (std::size_t si = 0; safe && si < sib_nodes.size(); ++si) {
            if (overlaps(cand, sib_nodes[si], false) ||
                overlaps(cand, sib_nodes[si]->src[0], false) ||
                overlaps(sib_nodes[si], cand->src[0], false)) {
              safe = false;
            }
          }
          for (std::size_t m = i + 1; safe && m < k; ++m) {
            if (consumed[m] || wanted[m].empty() || std::ranges::contains(sib_origins, m)) continue;
            for (const ggml_tensor* wt : wanted[m]) {
              if (overlaps(wt, cand, false) || overlaps(wt, cand->src[0], false)) {
                safe = false;
                break;
              }
              for (int s_i = 0; s_i < GGML_MAX_SRC; ++s_i) {
                if (wt->src[s_i] != nullptr && overlaps(wt->src[s_i], cand, false)) {
                  safe = false;
                  break;
                }
              }
              if (!safe) break;
            }
          }
          if (safe) {
            sib_nodes.push_back(cand);
            sib_origins.push_back(k);
          }
        }
      }
      if (sib_nodes.size() >= 2) {
        if (auto e = emit(kVecQSiblingsName, std::move(sib_nodes), sib_origins); !e) return e;
        continue;
      }
    }
    // Direct Q8_1 GLU epilogue requires 32 rows/CTA (4x fewer CTAs than VecQKernel's
    // 8 rows/CTA). On GB10, routed nrows < 4096 (e.g. GLM-4.7-Flash ffn=1536) loses
    // ~3% at C2/C4 from reduced CTA parallelism, so only auto-fuse when nrows >= 4096.
    // Keep dense multi-token K-quant GLU on VecQMmaKernel (variant 16, 1.6-1.8x faster
    // than VecQGluQ8Kernel on sm_86 and sm_121a) + standalone llmp.q8_1. A
    // one-token product's rows (SetVecQOneToken) take what one token takes.
    const bool dense_kquant_mma_glu =
        impl.name == "llmp.vecq.glu" && want.size() == 1 && LlmpOpInt(want[0], 0) >= 2 &&
        !VecQOneToken(want[0]) && want[0]->src[0] != nullptr &&
        (want[0]->src[0]->type == GGML_TYPE_Q4_K || want[0]->src[0]->type == GGML_TYPE_Q5_K ||
         want[0]->src[0]->type == GGML_TYPE_Q6_K);
    if ((impl.name == "llmp.vecq.glu" || impl.name == "llmp.vecq.experts_glu") &&
        !dense_kquant_mma_glu && want.size() == 1 && want[0]->ne[0] >= 4096) {
      if (const auto next = next_real(i);
          next && registry_.at(plan_.steps[*next].implementation).name == kQuantizeQ8Name &&
          wanted[*next].size() == 1 && dead_tensor(want[0], wanted[*next][0]) &&
          VecQGluQ8Pairs(want[0], wanted[*next][0])) {
        ggml_tensor* q8 = wanted[*next][0];
        bool disjoint = true;
        for (const ggml_tensor* s_node : want[0]->src) {
          if (s_node != nullptr && overlaps(q8, s_node, false)) disjoint = false;
        }
        if (disjoint) {
          const std::array origins{i, *next};
          want.push_back(q8);
          if (auto e = emit(kVecQGluQ8Name, std::move(want), origins); !e) return e;
          continue;
        }
      }
    }
    const bool protected_hc = selected_hc_ && want.size() == 1 &&
                              (want[0] == made_.at(p_.node(selected_hc_->low).out[0].v) ||
                               want[0] == made_.at(p_.node(selected_hc_->high).out[0].v));
    if (!protected_hc && (impl.name == kGemmBf16Name || impl.name == kGemvBf16InvariantName) &&
        want.size() == 1 && UsesGemvBf16Vector(want[0]) && want[0]->type == GGML_TYPE_F32) {
      if (const auto next = next_real(i);
          next && registry_.at(plan_.steps[*next].implementation).name == kHcLoName &&
          wanted[*next].size() == 1 && wanted[*next][0]->src[0] == want[0] &&
          dead_tensor(want[0], wanted[*next][0])) {
        ggml_tensor* hc_lo = wanted[*next][0];
        if (hc_lo->type == want[0]->src[0]->type && !overlaps(hc_lo, want[0]->src[0], false) &&
            !overlaps(hc_lo, want[0]->src[1], false)) {
          const std::array origins{i, *next};
          want.push_back(hc_lo);
          if (auto e = emit(kGemvBf16HcLoName, std::move(want), origins); !e) return e;
          continue;
        }
      }
    }
    if (((impl.name == kMoeCombineName && want.size() == 1) ||
         (impl.name == kMoeCombineSortedName && want.size() == 1) ||
         (impl.name == kMxfp8MoeCombineSortedName && want.size() == 1) ||
         (impl.name == kDsv4CombineName && want.size() == 1 && LlmpOpInt(want[0], 0) == 1) ||
         (impl.name == kDsv4WeightedReduceName && want.size() == 1))) {
      if (const auto fused = try_combine_epilogue(want[0], i)) {
        const std::array origins{i, fused->second};
        want.push_back(wanted[fused->second][0]);
        if (auto e = emit(fused->first, std::move(want), origins); !e) return e;
        continue;
      }
    }
    if (impl.capability && !impl.capability->launches.empty()) {
      std::optional<std::pair<std::string_view, std::size_t>> trailing_combine;
      if (!want.empty()) {
        const LlmpOp last_op = LlmpOpOf(want.back());
        if ((last_op == LlmpOp::kMoeCombine &&
             std::ranges::contains(impl.capability->launches, kMoeCombineName)) ||
            (last_op == LlmpOp::kMoeCombineSorted &&
             std::ranges::contains(impl.capability->launches, kMoeCombineSortedName)) ||
            (last_op == LlmpOp::kMxfp8MoeCombineSorted &&
             std::ranges::contains(impl.capability->launches, kMxfp8MoeCombineSortedName))) {
          trailing_combine = try_combine_epilogue(want.back(), i);
        }
      }
      const std::size_t plain_count = trailing_combine ? want.size() - 1 : want.size();
      for (std::size_t k = 0; k < plain_count; ++k) {
        auto* node = want[k];
        auto name = auxiliary(node);
        if (!name) return std::unexpected(name.error());
        if (!std::ranges::contains(impl.capability->launches, *name))
          return Refused(std::format("{} does not declare auxiliary {}", impl.name, *name));
        if (auto e = emit(*name, {node}, one); !e) return e;
      }
      if (trailing_combine) {
        const std::array origins{i, trailing_combine->second};
        if (auto e = emit(trailing_combine->first,
                          {want.back(), wanted[trailing_combine->second][0]}, origins);
            !e) {
          return e;
        }
      }
      continue;
    }
    if (s.group.empty()) {
      if (impl.name == kMulMatGluFused || impl.name == kMulMatGeGluFused ||
          impl.name == kMulMatAddFused) {
        if (device_.row_invariant || plan_.owner_row_invariant)
          return Refused("a row-invariant plan cannot launch selected float fusion");
        if (!device_.vector_fusible)
          return Refused("selected float fusion needs the device MMVF predicate");
        auto* product_node = want.size() > 1 ? want[1] : nullptr;
        if (impl.name == kMulMatAddFused) product_node = want.front();
        if (!product_node || !device_.vector_fusible(product_node))
          return Refused("selected float fusion left the device MMVF domain");
        if (impl.name == kMulMatGeGluFused &&
            (!device_.geglu_fusible || !device_.geglu_fusible(product_node)))
          return Refused("selected GeGLU fusion left the device numerical domain");
      }
      if (impl.name == kMulMatBf16Vec) {
        if (s.nodes.size() != 1 || want.size() != 1)
          return Refused("a selected BF16 vector product has several nodes");
        const auto& n = p_.node(s.nodes.front());
        const auto params = n.Params<ir::ProductParams>();
        auto* node = want[0];
        if (n.key != ir::Primitive(Op::kMatMul) ||
            (params.accumulate != ir::Accumulate::kDefault &&
             params.accumulate != ir::Accumulate::kF32) ||
            params.hint != ir::ProductHint::kNone || params.reserved[0] || params.reserved[1])
          return Refused("a selected BF16 128-bit vector product left its physical domain");
        if (auto checked = CheckMulMatBf16Vec(node); !checked)
          return std::unexpected(checked.error());
      }
      if (impl.name == kMulMatAddBf16Vec) {
        if (s.nodes.size() != 1 || want.size() != 2)
          return Refused("a selected BF16 vector product-add has unexpected node count");
        const auto& n = p_.node(s.nodes.front());
        const auto params = n.Params<ir::ProductParams>();
        if (n.key != ir::Fused(FusedKind::kMatMulAdd) ||
            (params.accumulate != ir::Accumulate::kDefault &&
             params.accumulate != ir::Accumulate::kF32) ||
            params.hint != ir::ProductHint::kNone || params.reserved[0] || params.reserved[1] ||
            !CheckMulMatAddBf16Vec(want[0], want[1]))
          return Refused("a selected BF16 128-bit vector product-add left its physical domain");
      }
      if (impl.name == kMulMatVecFRows) {
        if (s.nodes.size() != 1 || want.size() != 1)
          return Refused("a selected vector product has several nodes");
        const auto& n = p_.node(s.nodes.front());
        const auto params = n.Params<ir::ProductParams>();
        auto* node = want[0];
        const auto* weight = node->src[0];
        const auto* input = node->src[1];
        if (n.key != ir::Primitive(Op::kMatMul) || params.accumulate != ir::Accumulate::kDefault ||
            params.hint != ir::ProductHint::kNone || params.reserved[0] || params.reserved[1] ||
            !CheckMulMat(node) || weight->type != GGML_TYPE_BF16 || input->type != GGML_TYPE_F32 ||
            node->type != GGML_TYPE_F32 || input->ne[1] < 1 || input->ne[1] > 8 ||
            weight->ne[0] % 2 != 0 || node->ne[0] % 2 != 0 || weight->ne[2] != 1 ||
            weight->ne[3] != 1 || input->ne[2] != 1 || input->ne[3] != 1 ||
            !ggml_is_contiguous(weight) || !ggml_is_contiguous(input) || !ggml_is_contiguous(node))
          return Refused("a selected BF16 vector product left its physical parameter domain");
      }
      if ((impl.name == kMulMatGluMmqFused || impl.name == kMulMatGeGluMmqFused) &&
          want.size() == 3 && !device_.row_invariant && !plan_.owner_row_invariant) {
        const auto next = next_real(i);
        if (next && !consumed[*next] && plan_.steps[*next].lane == s.lane) {
          const auto& next_step = plan_.steps[*next];
          const auto& next_want = wanted[*next];
          ggml_tensor* down = nullptr;
          ggml_tensor* down_add = nullptr;
          if (next_step.group == kMulMatGroupName && next_want.size() == 1) {
            auto down_name = product(next_want[0]);
            if (down_name && *down_name == kMulMatQ) {
              down = next_want[0];
            }
          } else if (next_step.group.empty() && next_want.size() == 2 &&
                     registry_.at(next_step.implementation).name == kMulMatAddMmq) {
            down = next_want[0];
            down_add = next_want[1];
          }
          if (down != nullptr && MulMatQGluQ8Fits(want[0], want[1], want[2], down) &&
              CheckMulMatQPrequant(down, down_add)) {
            if (!reads) {
              const auto index_bytes = detail::GraphReadIndex::ScratchBytes(out_.nodes, out_.keep);
              if (index_bytes && *index_bytes <= options_.index_scratch_limit) {
                reads.emplace(out_.nodes, out_.keep);
              }
            }
          }
          if (down != nullptr && reads && reads->OnlyReader(want[2], down) &&
              MulMatQGluQ8Fits(want[0], want[1], want[2], down) &&
              CheckMulMatQPrequant(down, down_add)) {
            int layout = MulMatQGluQ8Layout(down);
            if (down->src[0]->type == GGML_TYPE_Q2_K && device_.q2k_prequant_d2s6_fits &&
                !device_.q2k_prequant_d2s6_fits(down)) {
              layout = 0;  // D4 for upstream Turing+ Q2_K MMQ
            }
            const std::string_view q8_recipe =
                layout == 2 ? kMulMatGluMmqFusedQ8D2s6
                            : (layout == 1 ? kMulMatGluMmqFusedQ8Ds4 : kMulMatGluMmqFusedQ8D4);
            if (auto e = emit(q8_recipe, std::move(want), one); !e) return e;
            const std::array next_origin{*next};
            if (down_add != nullptr) {
              if (auto e = emit(kMulMatAddMmqPrequant, {down, down_add}, next_origin); !e) return e;
            } else {
              if (auto e = emit(kMulMatQPrequant, {down}, next_origin); !e) return e;
            }
            continue;
          }
        }
      }
      if ((impl.name == kClampedRelu2Name || impl.name == kRelu2Name) && want.size() == 1) {
        if (const auto next = next_real(i);
            next && !consumed[*next] && plan_.steps[*next].lane == s.lane &&
            plan_.steps[*next].group.empty() && wanted[*next].size() == 1 &&
            registry_.at(plan_.steps[*next].implementation).name == kMxfp8QuantizeName &&
            Relu2Mxfp8QuantizeFits(want[0], wanted[*next][0])) {
          if (!reads) {
            const auto index_bytes = detail::GraphReadIndex::ScratchBytes(out_.nodes, out_.keep);
            if (index_bytes && *index_bytes <= options_.index_scratch_limit) {
              reads.emplace(out_.nodes, out_.keep);
            }
          }
          ggml_tensor* quant = wanted[*next][0];
          if (dead_tensor(want[0], quant) && !overlaps(quant, want[0]->src[0], false)) {
            const std::array origins{i, *next};
            want.push_back(quant);
            if (auto e = emit(kRelu2Mxfp8QuantizeName, std::move(want), origins); !e) return e;
            continue;
          }
        }
      }
      if (auto e = emit(impl.name, std::move(want), one); !e) return e;
      continue;
    }
    if (want.size() != 1) return Refused("a selected group has several physical nodes");
    auto* node = want[0];
    if (s.group == kMulMatGroupName || s.group == kMulMatIdGroupName) {
      auto name = product(node);
      if (!name) return std::unexpected(name.error());
      if (s.group == kMulMatIdGroupName && products.pair_experts &&
          (*name == kMulMatIdQ || *name == kMulMatIdQCompact) &&
          same_group(i + 1, kMulMatIdGroupName, s.lane)) {
        auto* second = wanted[i + 1][0];
        const auto second_name = product(second);
        if (second_name && (*second_name == kMulMatIdQ || *second_name == kMulMatIdQCompact) &&
            CheckMulMatIdQPair(node, second)) {
          auto* glu =
              i + 2 < wanted.size() && wanted[i + 2].size() == 1 ? wanted[i + 2][0] : nullptr;
          const bool glu_ok = products.pair_glu && products.compact_experts && glu &&
                              plan_.steps[i + 2].lane == s.lane && glu->src[0] == node &&
                              glu->src[1] == second && device_.pair_glu_fits &&
                              MulMatIdQPairGluFits(second, node, glu) &&
                              device_.pair_glu_fits(second, node) && reads->OnlyReader(node, glu) &&
                              reads->OnlyReader(second, glu);
          if (glu_ok) {
            auto* down =
                i + 3 < wanted.size() && wanted[i + 3].size() == 1 ? wanted[i + 3][0] : nullptr;
            const bool d2r = products.d2r_experts && device_.q2_d2r_fits && down &&
                             down->op == GGML_OP_MUL_MAT_ID && device_.q2_d2r_fits(down);
            const auto down_name =
                down && down->op == GGML_OP_MUL_MAT_ID
                    ? product(down)
                    : std::expected<std::string_view, KernelFailure>{kMulMatIdVecQ};
            const bool quantized = products.pair_glu_q8 && !d2r && down &&
                                   same_group(i + 3, kMulMatIdGroupName, s.lane) &&
                                   down->op == GGML_OP_MUL_MAT_ID && down_name &&
                                   (*down_name == kMulMatIdQ || *down_name == kMulMatIdQCompact) &&
                                   MulMatIdQCompactPrequantFits(down, glu) &&
                                   CheckMulMatIdQCompact(down) && reads->OnlyReader(glu, down);
            const std::array origins{i, i + 1, i + 2};
            std::string_view glu_step = kMulMatIdQPairGlu;
            if (quantized) {
              if (down->src[0]->type == GGML_TYPE_MXFP4 && down->op_params[3] == GGML_PREC_F8) {
                glu_step = kMulMatIdQPairGluQ8;
              } else {
                int layout = MulMatIdQCompactPrequantLayout(down->src[0]->type);
                if (down->src[0]->type == GGML_TYPE_Q2_K && device_.q2k_prequant_d2s6_fits &&
                    !device_.q2k_prequant_d2s6_fits(down)) {
                  layout = 1;  // D4 for upstream Turing+ Q2_K MMQ
                }
                glu_step = layout == 1   ? kMulMatIdQPairGluQ8D4
                           : layout == 2 ? kMulMatIdQPairGluQ8Ds4
                                         : kMulMatIdQPairGluQ8;
              }
            }
            if (auto e = emit(glu_step, {second, node, glu}, origins); !e) return e;
            if (quantized) {
              const std::array down_origin{i + 3};
              if (auto e = emit(kMulMatIdQCompactPrequant, {down}, down_origin); !e) return e;
            }
            continue;
          }
          const std::array origins{i, i + 1};
          if (auto e = emit(products.compact_experts ? kMulMatIdQPairCompact : kMulMatIdQPair,
                            {node, second}, origins);
              !e)
            return e;
          continue;
        }
      }
      const bool mxfp4_f8_relu2 = node->src[0] != nullptr &&
                                  node->src[0]->type == GGML_TYPE_MXFP4 &&
                                  node->op_params[3] == GGML_PREC_F8;
      if (s.group == kMulMatIdGroupName && (products.compact_experts || mxfp4_f8_relu2) &&
          products.pair_glu && products.pair_glu_q8 &&
          (*name == kMulMatIdQ || *name == kMulMatIdQCompact) && device_.compact_relu2_q8_fits &&
          device_.compact_relu2_q8_fits(node)) {
        auto* act = i + 1 < wanted.size() && wanted[i + 1].size() == 1 ? wanted[i + 1][0] : nullptr;
        auto* down =
            i + 2 < wanted.size() && wanted[i + 2].size() == 1 ? wanted[i + 2][0] : nullptr;
        const auto down_name = down && down->op == GGML_OP_MUL_MAT_ID
                                   ? product(down)
                                   : std::expected<std::string_view, KernelFailure>{kMulMatIdVecQ};
        if (act && !consumed[i + 1] && plan_.steps[i + 1].lane == s.lane &&
            MulMatIdQCompactRelu2Fits(node, act) && down &&
            same_group(i + 2, kMulMatIdGroupName, s.lane) && down->op == GGML_OP_MUL_MAT_ID &&
            down_name && (*down_name == kMulMatIdQ || *down_name == kMulMatIdQCompact) &&
            MulMatIdQCompactPrequantFits(down, act) && CheckMulMatIdQCompact(down)) {
          if (!reads) {
            const auto index_bytes = detail::GraphReadIndex::ScratchBytes(out_.nodes, out_.keep);
            if (index_bytes && *index_bytes <= options_.index_scratch_limit) {
              reads.emplace(out_.nodes, out_.keep);
            }
          }
          if (reads && reads->OnlyReader(node, act) && reads->OnlyReader(act, down)) {
            const std::array up_origins{i, i + 1};
            if (auto e = emit(kMulMatIdQCompactRelu2Q8, {node, act}, up_origins); !e) return e;
            const std::array down_origin{i + 2};
            if (auto e = emit(kMulMatIdQCompactPrequant, {down}, down_origin); !e) return e;
            continue;
          }
        }
      }
      if (s.group == kMulMatGroupName && products.dense_pair && *name == kMulMatQ) {
        // Indexed once per schedule (XM3b): a node's position in the launch
        // order and the steps that launch exactly one given node, so the
        // partner search below costs its window, not window x steps.
        if (!dense_index) {
          dense_index.emplace();
          dense_index->position.reserve(out_.nodes.size());
          for (std::size_t k = 0; k < out_.nodes.size(); ++k)
            dense_index->position.try_emplace(out_.nodes[k], k);
          for (std::size_t k = 0; k < wanted.size(); ++k)
            if (wanted[k].size() == 1) dense_index->single[wanted[k][0]].push_back(k);
        }
        // The first step after i that is still an unconsumed single-node
        // product of this lane and launches `other` (the plain scan's next).
        const auto next_launching = [&](const ggml_tensor* other) {
          const auto found = dense_index->single.find(other);
          if (found == dense_index->single.end()) return wanted.size();
          for (const std::size_t k : found->second)
            if (k > i && same_group(k, kMulMatGroupName, s.lane)) return k;
          return wanted.size();
        };
        const auto placed = dense_index->position.find(node);
        const auto at = placed == dense_index->position.end()
                            ? out_.nodes.end()
                            : out_.nodes.begin() + static_cast<std::ptrdiff_t>(placed->second);
        bool paired = false;
        for (auto pos = at == out_.nodes.end() ? at : at + 1;
             pos < out_.nodes.end() && pos - at < 512; ++pos) {
          auto* other = *pos;
          if (other->view_src && storage(other) == storage(node->src[1]) && !LaunchesNothing(other))
            break;
          const std::size_t next = next_launching(other);
          if (next == wanted.size() || !MulMatQPairDenseFits(node, other) ||
              storage(other->src[0])->op != GGML_OP_NONE)
            continue;
          auto other_name = product(other);
          if (!other_name || *other_name != kMulMatQ || !CheckMulMatQPairDense(node, other))
            continue;
          const std::array origins{i, next};
          if (auto e = emit(kMulMatQPairDense, {node, other}, origins); !e) return e;
          paired = true;
          break;
        }
        if (paired) continue;
      }
      if (auto e = emit(*name, {node}, one); !e) return e;
    } else if (s.group == "ggml.flash_attn_ext") {
      auto name = attention(node, s);
      if (!name) return std::unexpected(name.error());
      if (*name == kFlashAttnFa2Name && node->type == GGML_TYPE_F32) {
        if (const auto nxt = next_real(i); nxt && wanted[*nxt].size() == 1) {
          const auto nxt_name = registry_.at(plan_.steps[*nxt].implementation).name;
          ggml_tensor* conv = wanted[*nxt][0];
          const bool half_conv = (nxt_name == kBf16Name && LlmpOpOf(conv) == LlmpOp::kBf16 &&
                                  conv->type == GGML_TYPE_BF16) ||
                                 (nxt_name == "ggml.convert" && conv->op == GGML_OP_CPY &&
                                  (conv->type == GGML_TYPE_BF16 || conv->type == GGML_TYPE_F16));
          const auto view_offs_from_root = [](const ggml_tensor* t) {
            std::size_t off = 0;
            while (t != nullptr && t->view_src != nullptr) {
              off += t->view_offs;
              t = t->view_src;
            }
            return off;
          };
          if (half_conv && dead_tensor(node, conv) && conv->src[0] != nullptr &&
              storage(conv->src[0]) == node && view_offs_from_root(conv->src[0]) == 0 &&
              ggml_is_contiguous(conv->src[0]) && ggml_is_contiguous(conv) &&
              ggml_nelements(conv->src[0]) == ggml_nelements(node) &&
              ggml_nelements(conv) == ggml_nelements(node)) {
            bool disjoint_inputs = true;
            for (int si_in = 0; si_in < 5; ++si_in) {
              if (node->src[si_in] != nullptr && overlaps(conv, node->src[si_in], false)) {
                disjoint_inputs = false;
                break;
              }
            }
            if (disjoint_inputs) {
              const std::array origins{i, *nxt};
              if (auto e = emit(kFlashAttnFa2OutName, {node, conv}, origins); !e) return e;
              continue;
            }
          }
        }
      }
      if (auto e = emit(*name, {node}, one); !e) return e;
    } else {
      return Refused(std::format("unresolved selected group {}", s.group));
    }
  }
  const auto ir_end = gp.steps.size();
  const bool can_group_stores = registry_.Find(kSetRowsGroupedName).has_value();
  std::vector<ggml_tensor*> pending_stores;
  const auto flush_stores = [&]() -> std::expected<void, KernelFailure> {
    if (pending_stores.empty()) return {};
    if (pending_stores.size() >= 2) {
      if (auto e = emit(kSetRowsGroupedName, std::move(pending_stores), {}); !e) return e;
    } else {
      auto name = auxiliary(pending_stores.front());
      if (!name) return std::unexpected(name.error());
      if (auto e = emit(*name, std::move(pending_stores), {}); !e) return e;
    }
    pending_stores.clear();
    return {};
  };
  for (auto* node : out_.nodes) {
    if (!extra_.contains(node)) continue;
    const bool groupable_store =
        can_group_stores && node->op == GGML_OP_SET_ROWS && node->src[0] != nullptr &&
        node->src[1] != nullptr &&
        ((node->type == GGML_TYPE_F16 &&
          (node->src[0]->type == GGML_TYPE_F32 || node->src[0]->type == GGML_TYPE_F16)) ||
         (node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32)) &&
        (node->src[1]->type == GGML_TYPE_I64 || node->src[1]->type == GGML_TYPE_I32) &&
        !std::cmp_greater(ggml_nelements(node->src[0]), std::numeric_limits<std::uint32_t>::max());
    if (groupable_store) {
      pending_stores.push_back(node);
      if (pending_stores.size() == kSetRowsGroupMax) {
        if (auto e = flush_stores(); !e) return e;
      }
      continue;
    }
    if (auto e = flush_stores(); !e) return e;
    auto name = auxiliary(node);
    if (!name) return std::unexpected(name.error());
    if (auto e = emit(*name, {node}, {}); !e) return e;
  }
  if (auto e = flush_stores(); !e) return e;
  // Compact internal 4-stream HC residual buffers between HcPrep /
  // MoeCombineHcPrep / MoeCombineHc / HcCombine steps from F32 to BF16
  // (halving hc_state DRAM traffic while keeping all arithmetic F32 and
  // leaving graph outputs / external readers in F32), gated per site on
  // D-126 kBf16ResidualCarry qualification.
  std::set<const ggml_tensor*> qualified_hc_roots;
  for (const planner::Applied& a : plan_.applied) {
    if (a.pattern != "hc_bf16_residual" ||
        a.numerical_change != planner::NumericalChange::kBf16ResidualCarry) {
      continue;
    }
    for (const NodeId made : a.made) {
      if (!made.valid() || made.v >= p_.nodes().size()) continue;
      const ir::Node& n = p_.node(made);
      TensorId residual_tid{};
      if (n.key == ir::Fused(FusedKind::kHcPrep) && n.nout >= 3 && n.out[2].valid()) {
        residual_tid = n.out[2];
      } else if (n.key == ir::Fused(FusedKind::kHcNorm) && n.nsrc >= 1 && n.src[0].valid()) {
        residual_tid = n.src[0];
      }
      if (!residual_tid.valid() || residual_tid.v >= made_.size()) continue;
      if (const ggml_tensor* t = made_[residual_tid.v]; t != nullptr) {
        qualified_hc_roots.insert(storage(t));
      }
    }
  }
  if (!qualified_hc_roots.empty()) {
    const auto view_offset_from_root = [](const ggml_tensor* t) {
      std::size_t off = 0;
      while (t != nullptr && t->view_src != nullptr) {
        off += t->view_offs;
        t = t->view_src;
      }
      return off;
    };
    const auto hc_streams_end_offset = [](const ggml_tensor* prep) -> std::uint64_t {
      const HcPrepLayout l{.width = prep->src[0]->ne[0],
                           .hc = prep->src[0]->ne[1],
                           .t = prep->src[0]->ne[2],
                           .combine = true,
                           .inject = LlmpOpInt(prep, 4) == 1};
      return l.normed();
    };
    struct HcEdge {
      std::size_t producer_step = 0;
      std::uint64_t streams_end = 0;
      std::vector<std::size_t> consumer_steps;
      bool valid = true;
    };
    std::unordered_map<const ggml_tensor*, HcEdge> hc_edges;
    for (std::size_t si = 0; si < gp.steps.size(); ++si) {
      const auto& st = gp.steps[si];
      const ggml_tensor* prep = nullptr;
      if (st.implementation == kHcPrepName && st.nodes.size() == 1) {
        prep = st.nodes[0];
      } else if (st.implementation == kMoeCombineHcPrepName && st.nodes.size() == 2) {
        prep = st.nodes[1];
      }
      if (prep != nullptr && qualified_hc_roots.contains(prep) && LlmpOpInt(prep, 3) == 1 &&
          HcPrepFastEligible(prep)) {
        hc_edges.emplace(prep, HcEdge{.producer_step = si,
                                      .streams_end = hc_streams_end_offset(prep),
                                      .consumer_steps = {},
                                      .valid = true});
      } else {
        const ggml_tensor* hc_comb = nullptr;
        if (st.implementation == kHcCombineName && st.nodes.size() == 1) {
          hc_comb = st.nodes[0];
        } else if (st.implementation == kMoeCombineHcName && st.nodes.size() == 2) {
          hc_comb = st.nodes[1];
        }
        if (hc_comb != nullptr && qualified_hc_roots.contains(hc_comb) &&
            hc_comb->src[0] != nullptr && hc_comb->src[0]->ne[1] == 4 &&
            hc_comb->src[0]->ne[0] > 0 && hc_comb->src[0]->ne[0] <= 4096 &&
            (hc_comb->src[0]->ne[0] % 4) == 0 && hc_comb->src[0]->ne[2] <= 65535) {
          hc_edges.emplace(hc_comb, HcEdge{.producer_step = si,
                                           .streams_end = ggml_nbytes(hc_comb),
                                           .consumer_steps = {},
                                           .valid = true});
        }
      }
    }
    const auto disqualify_if_streams_kept = [&](const ggml_tensor* t) {
      if (t == nullptr) return;
      auto it = hc_edges.find(storage(t));
      if (it == hc_edges.end() || !it->second.valid) return;
      if (view_offset_from_root(t) < it->second.streams_end) {
        it->second.valid = false;
      }
    };
    if (!hc_edges.empty()) {
      for (const TensorId o : p_.outputs()) disqualify_if_streams_kept(made_.at(o.v));
      for (const TensorId k : p_.keep()) disqualify_if_streams_kept(made_.at(k.v));
      for (const ggml_tensor* t : out_.keep) disqualify_if_streams_kept(t);
      for (std::size_t si = 0; si < gp.steps.size(); ++si) {
        const auto& st = gp.steps[si];
        for (const ggml_tensor* node : st.nodes) {
          if (node == nullptr) continue;
          for (std::size_t k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor* s = node->src[k];
            if (s == nullptr) continue;
            const ggml_tensor* root = storage(s);
            auto it = hc_edges.find(root);
            if (it == hc_edges.end() || !it->second.valid) continue;
            // Normed and logits views start at or after streams_end; any view
            // starting before streams_end overlaps the residual streams region.
            const std::size_t off = view_offset_from_root(s);
            if (off >= it->second.streams_end) continue;
            const bool ok_consumer =
                off == 0 &&
                ((st.implementation == kHcPrepName && st.nodes.size() == 1 && node == st.nodes[0] &&
                  k == 0 && HcPrepFastEligible(node)) ||
                 (st.implementation == kMoeCombineHcPrepName && st.nodes.size() == 2 &&
                  node == st.nodes[1] && k == 0) ||
                 (st.implementation == kMoeCombineHcName && st.nodes.size() == 2 &&
                  node == st.nodes[1] && k == 0) ||
                 (st.implementation == kHcCombineName && st.nodes.size() == 1 &&
                  node == st.nodes[0] && k == 0) ||
                 ((st.implementation == "llmp.hc.norm" || st.implementation == "llmp.hc.mix") &&
                  st.nodes.size() == 1 && node == st.nodes[0] && k == 0 &&
                  node->src[0] != nullptr && node->src[0]->ne[1] == 4 && node->src[0]->ne[0] > 0 &&
                  node->src[0]->ne[0] <= 4096 && (node->src[0]->ne[0] % 4) == 0 &&
                  node->src[0]->ne[2] <= 65535));
            if (!ok_consumer) {
              it->second.valid = false;
            } else {
              it->second.consumer_steps.push_back(si);
            }
          }
        }
      }
      std::vector<bool> compact_in(gp.steps.size(), false);
      std::vector<bool> compact_out(gp.steps.size(), false);
      for (const auto& [root, edge] : hc_edges) {
        if (!edge.valid || edge.consumer_steps.empty()) continue;
        compact_out[edge.producer_step] = true;
        for (const std::size_t ci : edge.consumer_steps) {
          compact_in[ci] = true;
        }
      }
      for (std::size_t si = 0; si < gp.steps.size(); ++si) {
        if (!compact_in[si] && !compact_out[si]) continue;
        auto& impl_name = gp.steps[si].implementation;
        if (impl_name == kHcPrepName) {
          impl_name = compact_in[si] ? (compact_out[si] ? kHcPrepBf16Name : kHcPrepBf16InName)
                                     : kHcPrepBf16OutName;
        } else if (impl_name == kMoeCombineHcPrepName) {
          impl_name = compact_in[si] ? (compact_out[si] ? kMoeCombineHcPrepBf16Name
                                                        : kMoeCombineHcPrepBf16InName)
                                     : kMoeCombineHcPrepBf16OutName;
        } else if (impl_name == kMoeCombineHcName) {
          impl_name = compact_in[si]
                          ? (compact_out[si] ? kMoeCombineHcBf16Name : kMoeCombineHcBf16InName)
                          : kMoeCombineHcBf16OutName;
        } else if (impl_name == kHcCombineName) {
          impl_name = compact_in[si] ? (compact_out[si] ? kHcCombineBf16Name : kHcCombineBf16InName)
                                     : kHcCombineBf16OutName;
        } else if (impl_name == "llmp.hc.norm" && compact_in[si]) {
          impl_name = kHcNormBf16InName;
        } else if (impl_name == "llmp.hc.mix" && compact_in[si]) {
          impl_name = kHcMixBf16InName;
        }
      }
    }
  }
  // L2-resident sub-chunk strip-mining for the 4-op row-local HC corridor
  // ([MoeCombine+]HcPrep -> hc_down -> HcLo -> MatMulHcFold | hc_up + HcMixBf16):
  // reuses xn_tile [hw, B_T] in L2 across waves instead of spilling xn to DRAM.
  if (!device_.row_invariant && !plan_.owner_row_invariant && plan_.prologue.empty()) {
    const auto view_offset_from_root = [](const ggml_tensor* t) {
      std::size_t off = 0;
      while (t != nullptr && t->view_src != nullptr) {
        off += t->view_offs;
        t = t->view_src;
      }
      return off;
    };
    const auto range_in = [&](const ggml_tensor* t,
                              const std::vector<std::pair<TensorId, std::uint64_t>>& offsets)
        -> std::optional<std::pair<std::uint64_t, std::uint64_t>> {
      if (t == nullptr) return std::nullopt;
      const ggml_tensor* r = storage(t);
      std::uint64_t extra_off = view_offset_from_root(t);
      std::optional<TensorId> tid;
      if (auto it = std::ranges::find_if(made_, [r](const ggml_tensor* m) { return m == r; });
          it != made_.end()) {
        tid = TensorId{static_cast<std::uint32_t>(it - made_.begin())};
      } else if (auto pr = std::ranges::find_if(placed_root_,
                                                [r](const auto& kv) { return kv.second == r; });
                 pr != placed_root_.end()) {
        tid = TensorId{pr->first};
      } else if (auto in = std::ranges::find_if(inside_, [r](const auto& x) { return x.t == r; });
                 in != inside_.end()) {
        tid = in->root;
        extra_off += in->offset;
      }
      if (!tid) return std::nullopt;
      const auto off =
          std::ranges::find_if(offsets, [id = *tid](const auto& p) { return p.first == id; });
      if (off == offsets.end()) return std::nullopt;
      return std::pair<std::uint64_t, std::uint64_t>{off->second + extra_off, ggml_nbytes(t)};
    };
    const auto overlaps_planned = [&](const ggml_tensor* x, const ggml_tensor* y) -> bool {
      if (x == nullptr || y == nullptr) return false;
      const auto check = [&](const std::vector<std::pair<TensorId, std::uint64_t>>& offsets) {
        const auto rx = range_in(x, offsets);
        const auto ry = range_in(y, offsets);
        if (!rx || !ry) return storage(x) == storage(y);
        return rx->first < ry->first + ry->second && ry->first < rx->first + rx->second;
      };
      return check(plan_.placement.offsets) || check(placement_.offsets);
    };
    std::vector<bool> in_region(gp.steps.size(), false);
    for (const planner::Region& r : plan_.regions) {
      if (r.first > r.last || r.last >= plan_.steps.size()) continue;
      for (std::size_t k = r.first; k <= r.last; ++k) {
        if (launches_nothing[k]) continue;
        for (std::size_t g = step_gp_first[k]; g <= step_gp_last[k] && g < gp.steps.size(); ++g) {
          in_region[g] = true;
        }
      }
    }
    const ggml_tensor* sel_low =
        selected_hc_ ? made_.at(p_.node(selected_hc_->low).out[0].v) : nullptr;
    const ggml_tensor* sel_high =
        selected_hc_ ? made_.at(p_.node(selected_hc_->high).out[0].v) : nullptr;
    const auto extract_affine_meta = [&](const PlanStep& st,
                                         std::size_t gp_idx) -> std::optional<HcAffineWeightMeta> {
      if (!options_.selected_source || !options_.selected_source->Owns(st.implementation) ||
          st.nodes.size() != 1 || st.nodes[0] == nullptr || st.nodes[0]->op != GGML_OP_CUSTOM) {
        return std::nullopt;
      }
      const auto& pnodes = physical_steps_[physical_prefix + gp_idx].nodes;
      if (pnodes.size() != 1) return std::nullopt;
      const ir::Node& irn = p_.node(pnodes[0]);
      if (irn.key != ir::Primitive(Op::kMatMul) || irn.nsrc != 2 || irn.nout != 1) {
        return std::nullopt;
      }
      const TensorId w_id = irn.src[0];
      const TensorId x_id = irn.src[1];
      const ir::TensorDesc& wd = p_.tensor(w_id);
      const ir::TensorDesc& xd = p_.tensor(x_id);
      if (wd.format.encoding != Encoding::kAffine || wd.format.layout != format::Layout::kSplit ||
          wd.format.params.tensor_scale || wd.format.params.fractional_offset ||
          wd.format.params.signed_codes || wd.ne(2) != 1 || wd.ne(3) != 1 || xd.ne(2) != 1 ||
          xd.ne(3) != 1 || wd.ne(0) == 0 || (wd.ne(0) % 16U) != 0 || wd.ne(1) == 0 ||
          wd.ne(0) > UINT32_MAX || wd.ne(1) > UINT32_MAX || wd.format.params.group < 16U ||
          (wd.format.params.group % 16U) != 0 || (wd.ne(0) % wd.format.params.group) != 0) {
        return std::nullopt;
      }
      const std::uint8_t bits = wd.format.params.bits;
      if (bits != 2U && bits != 3U && bits != 4U && bits != 5U && bits != 6U && bits != 8U) {
        return std::nullopt;
      }
      std::uint8_t scale_elem = 0;
      if (wd.format.params.scale == format::AffineScale::kF16) {
        scale_elem = 1U;
      } else if (wd.format.params.scale == format::AffineScale::kBF16) {
        scale_elem = 2U;
      } else if (wd.format.params.scale == format::AffineScale::kF32) {
        scale_elem = 3U;
      } else {
        return std::nullopt;
      }
      auto pit = parts_.find(w_id.v);
      if (pit == parts_.end()) pit = parts_.find(p_.root(w_id).v);
      if (pit == parts_.end()) return std::nullopt;
      const ggml_tensor* codes_t = nullptr;
      const ggml_tensor* scales_t = nullptr;
      const ggml_tensor* bias_t = nullptr;
      const auto bias_role =
          wd.format.params.zero_point ? format::PartRole::kZeros : format::PartRole::kBiases;
      for (const auto& [role, part_t] : pit->second) {
        if (role == format::PartRole::kCodes) codes_t = part_t;
        if (role == format::PartRole::kBlockScales) scales_t = part_t;
        if (role == bias_role) bias_t = part_t;
      }
      const ggml_tensor* x_t = made_.at(x_id.v);
      if (codes_t == nullptr || scales_t == nullptr || x_t == nullptr) return std::nullopt;
      const ggml_tensor* marker = st.nodes[0];
      const auto find_src = [&](const ggml_tensor* target) -> std::optional<std::uint8_t> {
        for (int idx = 0; idx < GGML_MAX_SRC; ++idx) {
          if (marker->src[idx] == target) return static_cast<std::uint8_t>(idx);
        }
        return std::nullopt;
      };
      const auto codes_idx = find_src(codes_t);
      const auto scales_idx = find_src(scales_t);
      const auto x_idx = find_src(x_t);
      std::optional<std::uint8_t> bias_idx;
      if (bias_t != nullptr) {
        bias_idx = find_src(bias_t);
        if (!bias_idx) return std::nullopt;
      }
      if (!codes_idx || !scales_idx || !x_idx) return std::nullopt;
      const auto rb = format::RowBytes(wd.format, format::PartRole::kCodes);
      const auto srb = format::RowBytes(wd.format, format::PartRole::kBlockScales);
      if (!rb || !srb || *rb > UINT32_MAX || *srb > UINT32_MAX) return std::nullopt;
      std::uint32_t brb = 0;
      if (bias_t != nullptr) {
        const auto b = format::RowBytes(wd.format, bias_role);
        if (!b || *b > UINT32_MAX) return std::nullopt;
        brb = static_cast<std::uint32_t>(*b);
      }
      return HcAffineWeightMeta{
          .tag = kHcAffineWeightTag,
          .k = static_cast<std::uint32_t>(wd.ne(0)),
          .n = static_cast<std::uint32_t>(wd.ne(1)),
          .bits = bits,
          .scale_elem = scale_elem,
          .zero_point = static_cast<std::uint8_t>(wd.format.params.zero_point ? 1U : 0U),
          .has_bias = static_cast<std::uint8_t>(bias_t != nullptr ? 1U : 0U),
          .group = wd.format.params.group,
          .codes_src = *codes_idx,
          .scales_src = *scales_idx,
          .bias_src = bias_idx.value_or(0),
          .x_src = *x_idx,
          .row_bytes = static_cast<std::uint32_t>(*rb),
          .scale_row_bytes = static_cast<std::uint32_t>(*srb),
          .bias_row_bytes = brb,
      };
    };
    for (std::size_t si = 0; si + 3 < gp.steps.size(); ++si) {
      const auto& st0 = gp.steps[si];
      if (st0.lane != 0 || in_region[si]) continue;
      bool has_combine = false;
      bool bf16_in = false;
      bool bf16_out = false;
      if (st0.implementation == kHcPrepName && st0.nodes.size() == 1) {
        has_combine = false;
      } else if (st0.implementation == kHcPrepBf16OutName && st0.nodes.size() == 1) {
        bf16_out = true;
      } else if (st0.implementation == kHcPrepBf16Name && st0.nodes.size() == 1) {
        bf16_in = true;
        bf16_out = true;
      } else if (st0.implementation == kHcPrepBf16InName && st0.nodes.size() == 1) {
        bf16_in = true;
      } else if (st0.implementation == kMoeCombineHcPrepName && st0.nodes.size() == 2) {
        has_combine = true;
      } else if (st0.implementation == kMoeCombineHcPrepBf16OutName && st0.nodes.size() == 2) {
        has_combine = true;
        bf16_out = true;
      } else if (st0.implementation == kMoeCombineHcPrepBf16Name && st0.nodes.size() == 2) {
        has_combine = true;
        bf16_in = true;
        bf16_out = true;
      } else if (st0.implementation == kMoeCombineHcPrepBf16InName && st0.nodes.size() == 2) {
        has_combine = true;
        bf16_in = true;
      } else {
        continue;
      }
      const auto& st1 = gp.steps[si + 1];
      const auto& st2 = gp.steps[si + 2];
      const auto& st3 = gp.steps[si + 3];
      if (st1.lane != 0 || st2.lane != 0 || st3.lane != 0 || in_region[si + 1] ||
          in_region[si + 2] || in_region[si + 3] || st1.nodes.size() != 1 ||
          st2.implementation != kHcLoName || st2.nodes.size() != 1 || st3.nodes.size() != 1) {
        continue;
      }
      const bool st1_ggml =
          st1.implementation == kGemmBf16Name || st1.implementation == kGemmBf16QuantName;
      const auto meta_down = st1_ggml ? std::nullopt : extract_affine_meta(st1, si + 1);
      if (!st1_ggml && !meta_down) continue;
      ggml_tensor* mm_down = st1.nodes[0];
      ggml_tensor* hc_lo = st2.nodes[0];
      if (mm_down == sel_low || mm_down == sel_high || owner_recipes_.contains(mm_down)) continue;
      std::size_t tail_steps = 0;
      std::vector<ggml_tensor*> corridor_nodes;
      corridor_nodes.reserve(6);
      for (ggml_tensor* n : st0.nodes) corridor_nodes.push_back(n);
      corridor_nodes.push_back(mm_down);
      corridor_nodes.push_back(hc_lo);
      ggml_tensor* mm_up = nullptr;
      std::optional<HcAffineWeightMeta> meta_up;
      if (st3.implementation == kGemmBf16HcFoldName ||
          st3.implementation == kGemmBf16QuantHcFoldName) {
        if (owner_recipes_.contains(st3.nodes[0])) continue;
        corridor_nodes.push_back(st3.nodes[0]);
        tail_steps = 3;
      } else if (si + 4 < gp.steps.size() && gp.steps[si + 4].lane == 0 && !in_region[si + 4] &&
                 gp.steps[si + 4].implementation == kHcMixBf16Name &&
                 gp.steps[si + 4].nodes.size() == 1) {
        const bool st3_ggml =
            st3.implementation == kGemmBf16Name || st3.implementation == kGemmBf16QuantName;
        meta_up = st3_ggml ? std::nullopt : extract_affine_meta(st3, si + 3);
        if (!st3_ggml && !meta_up) continue;
        mm_up = st3.nodes[0];
        if (mm_up == sel_low || mm_up == sel_high || owner_recipes_.contains(mm_up) ||
            owner_recipes_.contains(gp.steps[si + 4].nodes[0])) {
          continue;
        }
        corridor_nodes.push_back(mm_up);
        corridor_nodes.push_back(gp.steps[si + 4].nodes[0]);
        tail_steps = 4;
      } else {
        continue;
      }
      if (meta_down) WriteHcAffineWeightMeta(mm_down, *meta_down);
      if (meta_up) WriteHcAffineWeightMeta(mm_up, *meta_up);
      const auto clear_affine_meta = [&]() {
        if (meta_down) ClearHcAffineWeightMeta(mm_down);
        if (meta_up) ClearHcAffineWeightMeta(mm_up);
      };
      std::vector<const ggml_tensor*> cnodes(corridor_nodes.begin(), corridor_nodes.end());
      if (!CheckHcCorridorTiled(cnodes, bf16_in, bf16_out)) {
        clear_affine_meta();
        continue;
      }
      const ggml_tensor* combine = has_combine ? st0.nodes[0] : nullptr;
      const ggml_tensor* prep = has_combine ? st0.nodes[1] : st0.nodes[0];
      std::array<const ggml_tensor*, 5> corridor_outputs{};
      std::size_t n_corridor_outputs = 0;
      corridor_outputs[n_corridor_outputs++] = prep;
      corridor_outputs[n_corridor_outputs++] = mm_down;
      corridor_outputs[n_corridor_outputs++] = hc_lo;
      std::array<const ggml_tensor*, 8> weight_srcs{};
      std::size_t n_weight_srcs = 0;
      const auto add_wsrc = [&](const ggml_tensor* t) {
        if (t != nullptr && n_weight_srcs < weight_srcs.size()) weight_srcs[n_weight_srcs++] = t;
      };
      if (meta_down) {
        add_wsrc(mm_down->src[meta_down->codes_src]);
        add_wsrc(mm_down->src[meta_down->scales_src]);
        if (meta_down->has_bias != 0) add_wsrc(mm_down->src[meta_down->bias_src]);
      } else {
        add_wsrc(mm_down->src[0]);
      }
      if (tail_steps == 3) {
        add_wsrc(st3.nodes[0]->src[0]);
        corridor_outputs[n_corridor_outputs++] = st3.nodes[0];
      } else {
        if (meta_up) {
          add_wsrc(mm_up->src[meta_up->codes_src]);
          add_wsrc(mm_up->src[meta_up->scales_src]);
          if (meta_up->has_bias != 0) add_wsrc(mm_up->src[meta_up->bias_src]);
        } else {
          add_wsrc(mm_up->src[0]);
        }
        corridor_outputs[n_corridor_outputs++] = mm_up;
        corridor_outputs[n_corridor_outputs++] = gp.steps[si + 4].nodes[0];
      }
      bool corridor_overlaps = false;
      for (std::size_t oi = 0; !corridor_overlaps && oi < n_corridor_outputs; ++oi) {
        for (std::size_t oj = oi + 1; oj < n_corridor_outputs; ++oj) {
          // mm_down (1) dies at hc_lo before mm_up (3) is written in every wave.
          if (tail_steps == 4 && oi == 1 && oj == 3) continue;
          if (overlaps_planned(corridor_outputs[oi], corridor_outputs[oj])) {
            corridor_overlaps = true;
            break;
          }
        }
        if (corridor_overlaps) break;
        for (std::size_t wi = 0; wi < n_weight_srcs; ++wi) {
          if (overlaps_planned(corridor_outputs[oi], weight_srcs[wi])) {
            corridor_overlaps = true;
            break;
          }
        }
        if (corridor_overlaps) break;
        for (const ggml_tensor* s_node : prep->src) {
          if (s_node != nullptr && overlaps_planned(corridor_outputs[oi], s_node)) {
            corridor_overlaps = true;
            break;
          }
        }
        if (corridor_overlaps) break;
        if (combine != nullptr) {
          for (const ggml_tensor* s_node : combine->src) {
            if (s_node != nullptr && overlaps_planned(corridor_outputs[oi], s_node)) {
              corridor_overlaps = true;
              break;
            }
          }
        }
      }
      if (corridor_overlaps) {
        clear_affine_meta();
        continue;
      }
      const HcPrepLayout layout{.width = prep->src[0]->ne[0],
                                .hc = prep->src[0]->ne[1],
                                .t = prep->src[0]->ne[2],
                                .combine = LlmpOpInt(prep, 3) == 1,
                                .inject = LlmpOpInt(prep, 4) == 1};
      const std::uint64_t xn_begin = layout.normed();
      const std::uint64_t xn_end = xn_begin + (static_cast<std::uint64_t>(layout.width) *
                                               static_cast<std::uint64_t>(layout.hc) *
                                               static_cast<std::uint64_t>(layout.t) * 2U);
      const auto touches_corridor_temp = [&](const ggml_tensor* t) -> bool {
        if (t == nullptr) return false;
        const ggml_tensor* root = storage(t);
        if (root == mm_down || root == hc_lo || (mm_up != nullptr && root == mm_up)) {
          return true;
        }
        if (root == prep) {
          const std::uint64_t off = view_offset_from_root(t);
          const std::uint64_t bytes = ggml_nbytes(t);
          if (off < xn_end && off + bytes > xn_begin) return true;
        }
        return false;
      };
      bool escaped = false;
      for (const TensorId o : p_.outputs()) {
        if (touches_corridor_temp(made_.at(o.v))) escaped = true;
      }
      for (const TensorId k : p_.keep()) {
        if (touches_corridor_temp(made_.at(k.v))) escaped = true;
      }
      for (const ggml_tensor* t : out_.keep) {
        if (touches_corridor_temp(t)) escaped = true;
      }
      for (std::size_t oj = 0; !escaped && oj < gp.steps.size(); ++oj) {
        if (oj >= si && oj <= si + tail_steps) continue;
        for (const ggml_tensor* node : gp.steps[oj].nodes) {
          if (node == nullptr) continue;
          if (touches_corridor_temp(node->view_src)) {
            escaped = true;
            break;
          }
          for (const ggml_tensor* s_node : node->src) {
            if (touches_corridor_temp(s_node)) {
              escaped = true;
              break;
            }
          }
          if (escaped) break;
        }
      }
      if (escaped) {
        clear_affine_meta();
        continue;
      }
      const std::string_view tiled_name =
          bf16_in ? (bf16_out ? kHcCorridorTiledBf16Name : kHcCorridorTiledBf16InName)
                  : (bf16_out ? kHcCorridorTiledBf16OutName : kHcCorridorTiledName);
      const auto tiled_idx = registry_.Find(tiled_name);
      const auto elided_idx = registry_.Find(kHcCorridorElidedName);
      if (!tiled_idx || !elided_idx) {
        clear_affine_meta();
        continue;
      }
      gp.steps[si].operation = registry_.at(*tiled_idx).operation;
      gp.steps[si].implementation = tiled_name;
      gp.steps[si].nodes = std::move(corridor_nodes);
      if (meta_down || meta_up) {
        std::erase_if(out_.selected, [&](const SelectedNode& s) {
          return (meta_down && s.tensor == mm_down) || (meta_up && s.tensor == mm_up);
        });
      }
      for (std::size_t k = 1; k <= tail_steps; ++k) {
        gp.steps[si + k].operation = registry_.at(*elided_idx).operation;
        gp.steps[si + k].implementation = kHcCorridorElidedName;
        auto& src_nodes = physical_steps_[physical_prefix + si + k].nodes;
        auto& dst_nodes = physical_steps_[physical_prefix + si].nodes;
        dst_nodes.insert(dst_nodes.end(), src_nodes.begin(), src_nodes.end());
        src_nodes.clear();
      }
      si += tail_steps;
    }
  }
  // Wave 37B: (1) elide kCausalMaskName when every consumer is analytical FlashAttnFa2;
  // (2) switch RmsNormMulRopeScaled -> FlashAttnFa2 Q corridors to packed F16.
  {
    const auto is_fa2_step = [](std::string_view name) {
      return name == kFlashAttnFa2Name || name == kFlashAttnFa2OutName ||
             name == kFlashAttnFa2F16QName || name == kFlashAttnFa2F16QOutName;
    };
    auto is_kept_root = [&](const ggml_tensor* root) {
      for (const TensorId o : p_.outputs())
        if (made_.at(o.v) != nullptr && storage(made_.at(o.v)) == root) return true;
      for (const TensorId k : p_.keep())
        if (made_.at(k.v) != nullptr && storage(made_.at(k.v)) == root) return true;
      for (const ggml_tensor* t : out_.keep)
        if (storage(t) == root) return true;
      return false;
    };
    struct MaskEdge {
      std::size_t producer_step = 0;
      bool valid = true;
      bool has_consumer = false;
    };
    struct QEdge {
      std::size_t producer_step = 0;
      bool valid = true;
      std::vector<std::size_t> consumer_steps;
    };
    const auto view_offs_from_root = [](const ggml_tensor* t) {
      std::size_t off = 0;
      while (t != nullptr && t->view_src != nullptr) {
        off += t->view_offs;
        t = t->view_src;
      }
      return off;
    };
    std::map<const ggml_tensor*, MaskEdge> mask_edges;
    std::map<const ggml_tensor*, QEdge> q_edges;
    for (std::size_t si = 0; si < gp.steps.size(); ++si) {
      const auto& st = gp.steps[si];
      if ((st.implementation == kCausalMaskName || st.implementation == kDecisionMaskName) &&
          st.nodes.size() == 1 && st.nodes[0] != nullptr) {
        const ggml_tensor* root = storage(st.nodes[0]);
        if (LlmpOpOf(root) == LlmpOp::kDecisionMask) {
          gp.steps[si].implementation = kDecisionMaskName;
        }
        if (root == st.nodes[0] && !is_kept_root(root)) {
          mask_edges.emplace(root,
                             MaskEdge{.producer_step = si, .valid = true, .has_consumer = false});
        }
      } else if (st.implementation == kRmsNormMulRopeScaledName && st.nodes.size() == 3 &&
                 st.nodes[0] != nullptr && st.nodes[2] != nullptr) {
        const ggml_tensor* rope = st.nodes[2];
        const ggml_tensor* x = st.nodes[0]->src[0];
        if (storage(rope) == rope && rope->type == GGML_TYPE_F32 && rope->nb[0] == sizeof(float) &&
            (rope->nb[1] & 3U) == 0U && (rope->nb[2] & 3U) == 0U && (rope->nb[3] & 3U) == 0U &&
            x != nullptr && storage(rope) != storage(x) && !is_kept_root(rope)) {
          q_edges.emplace(rope, QEdge{.producer_step = si, .valid = true, .consumer_steps = {}});
        }
      } else if ((st.implementation == "ggml.rope.ext" || st.implementation == "ggml.rope.neox") &&
                 st.nodes.size() == 1 && st.nodes[0] != nullptr &&
                 st.nodes[0]->op == GGML_OP_ROPE &&
                 (st.nodes[0]->op_params[2] == 0 ||
                  st.nodes[0]->op_params[2] == GGML_ROPE_TYPE_NEOX) &&
                 (st.nodes[0]->op_params[13] != 0 || st.nodes[0]->op_params[14] != 0)) {
        const ggml_tensor* rope = st.nodes[0];
        const ggml_tensor* x = rope->src[0];
        if (storage(rope) == rope && rope->type == GGML_TYPE_F32 && rope->nb[0] == sizeof(float) &&
            (rope->nb[1] & 3U) == 0U && (rope->nb[2] & 3U) == 0U && (rope->nb[3] & 3U) == 0U &&
            x != nullptr && storage(rope) != storage(x) && !is_kept_root(rope)) {
          q_edges.emplace(rope, QEdge{.producer_step = si, .valid = true, .consumer_steps = {}});
        }
      }
    }
    if (!mask_edges.empty() || !q_edges.empty()) {
      for (std::size_t si = 0; si < gp.steps.size(); ++si) {
        const auto& st = gp.steps[si];
        for (const ggml_tensor* node : st.nodes) {
          if (node == nullptr) continue;
          if (node->view_src != nullptr) {
            const ggml_tensor* vroot = storage(node->view_src);
            if (auto mit = mask_edges.find(vroot); mit != mask_edges.end())
              mit->second.valid = false;
            if (auto qit = q_edges.find(vroot); qit != q_edges.end()) qit->second.valid = false;
          }
          for (std::size_t k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor* s = node->src[k];
            if (s == nullptr) continue;
            const ggml_tensor* root = storage(s);
            if (auto mit = mask_edges.find(root); mit != mask_edges.end() && mit->second.valid) {
              if (is_fa2_step(st.implementation) && node == st.nodes[0] && k == 3 &&
                  FlashAttnFa2AnalyticalMaskEligible(s)) {
                mit->second.has_consumer = true;
              } else {
                mit->second.valid = false;
              }
            }
            if (auto qit = q_edges.find(root); qit != q_edges.end() && qit->second.valid) {
              if ((st.implementation == kFlashAttnFa2Name ||
                   st.implementation == kFlashAttnFa2OutName) &&
                  node == st.nodes[0] && k == 0 && s->type == GGML_TYPE_F32 &&
                  s->nb[0] == sizeof(float) && (s->nb[1] % 32U) == 0U && (s->nb[2] % 32U) == 0U &&
                  (s->nb[3] % 32U) == 0U && (view_offs_from_root(s) % 32U) == 0U) {
                qit->second.consumer_steps.push_back(si);
              } else {
                qit->second.valid = false;
              }
            }
          }
        }
      }
      for (const auto& [root, edge] : mask_edges) {
        if (edge.valid && edge.has_consumer) {
          if (LlmpOpOf(root) == LlmpOp::kDecisionMask) {
            gp.steps[edge.producer_step].implementation = kDecisionMaskElidedName;
            decision_elided_masks_.insert(root);
          } else {
            gp.steps[edge.producer_step].implementation = kCausalMaskElidedName;
          }
        }
      }
      for (const auto& [root, edge] : q_edges) {
        if (!edge.valid || edge.consumer_steps.empty()) continue;
        gp.steps[edge.producer_step].implementation =
            gp.steps[edge.producer_step].implementation == kRmsNormMulRopeScaledName
                ? kRmsNormMulRopeScaledF16Name
                : kRopeScaledF16Name;
        for (const std::size_t ci : edge.consumer_steps) {
          auto& cimpl = gp.steps[ci].implementation;
          if (cimpl == kFlashAttnFa2Name) {
            cimpl = kFlashAttnFa2F16QName;
          } else if (cimpl == kFlashAttnFa2OutName) {
            cimpl = kFlashAttnFa2F16QOutName;
          }
        }
      }
    }
  }
  if (auto checked = CheckOwnerRecipes(gp); !checked) return checked;
  if (auto checked = CheckSelectedHcRecipe(gp); !checked) return checked;
  // The prologue's steps (StepPlan::prologue): the lowered steps whose
  // IR steps are all the prologue's. One that also stands for a step that
  // runs every time (a pair, a norm and its mul run as one) is refused.
  if (!plan_.prologue.empty()) {
    if (!plan_.regions.empty()) return Refused("a prologue beside lanes");
    std::vector<bool> in_prologue(plan_.steps.size(), false);
    for (const std::uint32_t i : plan_.prologue) {
      if (i >= plan_.steps.size()) return Refused("a prologue step outside the plan");
      in_prologue[i] = true;
    }
    // Each plan step's IR steps.
    std::vector<std::vector<std::size_t>> covers(ir_end);
    for (std::size_t i = 0; i < plan_.steps.size(); ++i) {
      if (launches_nothing[i]) continue;
      for (std::size_t k = step_gp_first[i]; k <= step_gp_last[i] && k < ir_end; ++k)
        covers[k].push_back(i);
    }
    for (std::size_t k = 0; k < ir_end; ++k) {
      const auto& ir = covers[k];
      const auto members = std::ranges::count_if(ir, [&](std::size_t i) { return in_prologue[i]; });
      if (members == 0) continue;
      if (static_cast<std::size_t>(members) != ir.size())
        return Refused(std::format("lowered step {} joins prologue and per-run steps", k));
      out_.prologue.push_back(k);
    }
  }
  // The IR's lanes over the same steps (host masks, which launch nothing
  // here, are outside every region: the step lists only their own).
  std::vector<GraphPlan::Region> mapped_regions;
  mapped_regions.reserve(plan_.regions.size());
  for (const planner::Region& r : plan_.regions) {
    if (r.first > r.last || r.last >= plan_.steps.size()) {
      return Refused("invalid planner region bounds");
    }
    std::optional<std::size_t> gp_first;
    std::optional<std::size_t> gp_last;
    for (std::size_t k = r.first; k <= r.last; ++k) {
      if (launches_nothing[k]) continue;
      gp_first = gp_first ? std::min(*gp_first, step_gp_first[k]) : step_gp_first[k];
      gp_last = gp_last ? std::max(*gp_last, step_gp_last[k]) : step_gp_last[k];
    }
    if (!gp_first) continue;  // Every member was authenticated above.
    if (*gp_first > *gp_last || *gp_last >= gp.steps.size()) {
      return Refused("mapped region bounds out of range of lowered steps");
    }
    mapped_regions.push_back({.first = static_cast<std::uint32_t>(*gp_first),
                              .last = static_cast<std::uint32_t>(*gp_last)});
  }
  std::ranges::sort(mapped_regions, {}, &GraphPlan::Region::first);
  for (const auto& span : mapped_regions) {
    if (!gp.regions.empty() && span.first <= gp.regions.back().last) {
      gp.regions.back().last = std::max(gp.regions.back().last, span.last);
    } else {
      gp.regions.push_back(span);
    }
  }
  for (const auto& r : gp.regions)
    physical_regions_.push_back({.first = static_cast<std::uint32_t>(physical_prefix + r.first),
                                 .last = static_cast<std::uint32_t>(physical_prefix + r.last)});
  scheduled_ = true;
  gp.rows = in_.token ? in_.token->shape.rows() : 0;
  out_.plan = std::move(gp);
  return {};
}

std::expected<void, KernelFailure> Lowering::Slots() {
  for (auto [t, slot] : input_leaves_) {
    slot.device_address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
    slot.bytes = ggml_nbytes(t);
    out_.inputs.push_back(slot);
  }
  if (!in_.token) {
    for (const TensorId result : in_.io.outputs) {
      const TensorId planned = plan_.tensors.at(result.v);
      const ggml_tensor* t = planned.valid() ? made_.at(planned.v) : nullptr;
      if (t == nullptr || t->data == nullptr || !ggml_is_contiguous(t))
        return Refused("a spatial result was not made as a complete contiguous port");
      const auto& desc = g_.tensor(result);
      if (desc.segment == ir::kJoinedSegment)
        return Refused("a spatial result has no individual owner");
      if (auto valid = Matches(desc, t, "spatial output"); !valid) return valid;
      out_.outputs.push_back(
          {.device_address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data)),
           .bytes = ggml_nbytes(t),
           .tensor = result,
           .segment = desc.segment});
    }
  } else {
    // Each owner's own outputs: its token, or its rows of the logits.
    // A primitive/component fragment with neither semantic head tensor omits
    // vocabulary-head slots while keeping its graph outputs, shape metadata,
    // funding and physical layout; any step that declares a token head checks
    // every output owner's requested encoding.
    const planner::StepShape& shape = in_.token->shape;
    if (in_.token->step.logits.valid() || in_.token->step.greedy.valid()) {
      std::uint64_t first_output = 0;
      for (std::size_t i = 0; i < shape.segments.size(); ++i) {
        const auto& segment = shape.segments[i];
        const auto n = segment.outputs;
        if (n == 0) continue;
        // The common head produces logits and, when any owner requests them,
        // device choices. Each owner retains its own actual result encoding.
        // A sampled owner's (T6a-2) is its rows' device-sampler records.
        const bool greedy = segment.greedy;
        const bool sampled = greedy && segment.sampled;
        TensorId result = in_.token->step.logits;
        if (sampled) {
          result = in_.token->step.sampled;
        } else if (greedy) {
          result = in_.token->step.greedy;
        }
        if (!result.valid()) return Refused("the owner's requested head result is absent");
        const TensorId planned = plan_.tensors.at(result.v);
        const ggml_tensor* t = planned.valid() ? made_.at(planned.v) : nullptr;
        if (t == nullptr || t->data == nullptr) return Refused("the step's result was not made");
        static_assert(ir::kSampleRecordWords == static_cast<std::uint64_t>(kSampleRecordWords) &&
                      ir::kSampleRowWords == static_cast<std::uint64_t>(kSampleRowWords));
        if (sampled &&
            (t->type != GGML_TYPE_I32 || std::cmp_not_equal(t->ne[0], ir::kSampleRecordWords) ||
             t->nb[1] != ir::kSampleRecordWords * sizeof(std::int32_t)))
          return Refused("the step's sample records are not a record a row");
        std::uint64_t row = t->nb[1];
        if (!sampled && greedy) {
          row = sizeof(std::int32_t);
        }
        const bool greedy_prob = !sampled && greedy && IsDraftGreedyProb(planned) &&
                                 std::cmp_equal(t->ne[0], 2 * shape.outputs());
        if (!greedy_prob &&
            std::cmp_not_equal(greedy && !sampled ? t->ne[0] : t->ne[1], shape.outputs()))
          return Refused("the step's result does not hold its outputs");
        out_.outputs.push_back({.device_address = static_cast<std::uint64_t>(
                                                      reinterpret_cast<std::uintptr_t>(t->data)) +
                                                  (first_output * row),
                                .bytes = n * row,
                                .tensor = result,
                                .segment = static_cast<std::uint8_t>(i)});
        // The logits a greedy owner's choices came from stay in the
        // workspace (a graph output, never reused within the step), for a
        // caller that reads one row back (StepProgram::retained).
        const TensorId logits = in_.token->step.logits;
        const TensorId kept = greedy && logits.valid() ? plan_.tensors.at(logits.v) : TensorId{};
        if (const ggml_tensor* l = kept.valid() ? made_.at(kept.v) : nullptr;
            l != nullptr && l->data != nullptr && l->type == GGML_TYPE_F32 &&
            std::cmp_equal(l->ne[1], shape.outputs()) && l->ne[0] > 0 &&
            l->nb[0] == sizeof(float) &&
            l->nb[1] == static_cast<std::uint64_t>(l->ne[0]) * sizeof(float))
          out_.retained.push_back(
              {.device_address =
                   static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(l->data)) +
                   (first_output * l->nb[1]),
               .bytes = n * l->nb[1],
               .tensor = logits,
               .segment = static_cast<std::uint8_t>(i)});
        first_output += n;
      }
    }
    // Each owner's rows of a per-row result, after its head's (I2): a
    // drafter head's next features (carried to its slot), a block
    // drafter's confidence (host only) and a hidden step's final-norm rows
    // (host and the consumer's device port), each F32 [width, outputs].
    const auto rows_out = [&](TensorId result, kernels::OutputKind kind,
                              std::string_view what) -> std::expected<void, KernelFailure> {
      if (!result.valid() || shape.outputs() == 0) return {};
      const TensorId planned = plan_.tensors.at(result.v);
      const ggml_tensor* t = planned.valid() ? made_.at(planned.v) : nullptr;
      if (t == nullptr || t->data == nullptr || !ggml_is_contiguous(t) ||
          std::cmp_not_equal(t->ne[1], shape.outputs()) ||
          (kind != kernels::OutputKind::kFeatures && t->type != GGML_TYPE_F32)) {
        return Refused(std::format("the step's {} were not made whole", what));
      }
      std::uint64_t first = 0;
      for (std::size_t i = 0; i < shape.segments.size(); ++i) {
        const std::uint32_t n = shape.segments[i].outputs;
        if (n == 0) continue;
        out_.outputs.push_back({.device_address = static_cast<std::uint64_t>(
                                                      reinterpret_cast<std::uintptr_t>(t->data)) +
                                                  (first * t->nb[1]),
                                .bytes = n * t->nb[1],
                                .tensor = result,
                                .segment = static_cast<std::uint8_t>(i),
                                .kind = kind});
        first += n;
      }
      return {};
    };
    if (auto made = rows_out(in_.token->step.features, kernels::OutputKind::kFeatures, "features");
        !made)
      return made;
    if (auto made =
            rows_out(in_.token->step.confidence, kernels::OutputKind::kConfidence, "confidences");
        !made)
      return made;
    if (!in_.token->step.confidence.valid() && in_.token->step.greedy.valid() &&
        shape.outputs() != 0) {
      const TensorId planned = plan_.tensors.at(in_.token->step.greedy.v);
      if (IsDraftGreedyProb(planned)) {
        const ggml_tensor* t = made_.at(planned.v);
        if (t == nullptr || t->data == nullptr || !ggml_is_contiguous(t) ||
            t->type != GGML_TYPE_I32 || std::cmp_not_equal(t->ne[0], 2 * shape.outputs())) {
          return Refused("the draft step's argmax confidences were not made whole");
        }
        std::uint64_t first = 0;
        for (std::size_t i = 0; i < shape.segments.size(); ++i) {
          const std::uint32_t n = shape.segments[i].outputs;
          if (n == 0) continue;
          out_.outputs.push_back({.device_address = static_cast<std::uint64_t>(
                                                        reinterpret_cast<std::uintptr_t>(t->data)) +
                                                    ((shape.outputs() + first) * sizeof(float)),
                                  .bytes = n * sizeof(float),
                                  .tensor = in_.token->step.greedy,
                                  .segment = static_cast<std::uint8_t>(i),
                                  .kind = kernels::OutputKind::kConfidence});
          first += n;
        }
      }
    }
    if (auto made = rows_out(in_.token->step.hidden, kernels::OutputKind::kHidden, "hidden rows");
        !made)
      return made;
  }
  // Every tensor the steps touch, by the role of its storage.
  std::set<std::tuple<std::uint64_t, std::uint64_t, ir::Role>> seen;
  const auto use = [&](const ggml_tensor* t) {
    // A selected-only part descriptor names an entire pitched expert array,
    // but no operation reads that entire span. MakeRouting has authenticated
    // every reader and selected call before this exact leaf-identity check.
    // Actual part reservations and selected residency are checked by the
    // runner; ordinary aliases and all other tensor uses stay covered here.
    if (!out_.routing.empty() && out_.weight_reads) {
      for (const auto& [part_tensor, weight, role] : part_leaves_) {
        if (part_tensor != t) continue;
        const auto read = std::ranges::find(*out_.weight_reads, weight->ref, &RoutedWeight::ref);
        if (read != out_.weight_reads->end() && read->dynamic &&
            std::ranges::count_if(read->parts,
                                  [&](const auto& part) { return part.second == role; }) == 1)
          return;
      }
    }
    const ggml_tensor* root = t;
    while (root->view_src != nullptr) root = root->view_src;
    if (root->data == nullptr && LlmpOpOf(root) == LlmpOp::kDecisionMask &&
        decision_elided_masks_.contains(root)) {
      return;
    }
    ir::Role role = ir::Role::kActivation;
    if (state_tensors_.contains(root)) {
      role = ir::Role::kState;
    } else if (weight_tensors_.contains(root)) {
      role = ir::Role::kWeight;
    }
    const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
    if (seen.emplace(address, ggml_nbytes(t), role).second) {
      out_.tensors.push_back({.address = address, .bytes = ggml_nbytes(t), .role = role});
      out_.rebinding.uses.push_back(t);
    }
  };
  for (const ggml_tensor* n : out_.nodes) {
    use(n);
    // A fill's source only shapes it, and the builders' fills have none.
    for (const ggml_tensor* src : n->src) {
      if (src == nullptr) continue;
      // Companion bundle nodes (e.g. GdnOwnersCommitStep's gate/beta holder)
      // carry no device buffer of their own; register their real source tensors.
      if (src->op == GGML_OP_NONE && src->data == nullptr && src->src[0] != nullptr) {
        for (const ggml_tensor* inner : src->src) {
          if (inner != nullptr) use(inner);
        }
        continue;
      }
      use(src);
    }
  }
  return {};
}

// ------------------------------------------------- the fast forms (G3b)

// A packed `type` [ne0, ne1] view of a byte blob a llmpalooza operation
// wrote (several outputs in one tensor), from `offset`: qwen38_graph.cc's
// TypedView.
ggml_tensor* TypedView(ggml_context* c, ggml_tensor* blob, ggml_type type, std::int64_t ne0,
                       std::int64_t ne1, std::size_t offset) {
  const std::size_t row = ggml_row_size(type, ne0);
  ggml_tensor* v = ggml_view_1d(
      c, blob,
      static_cast<std::int64_t>(row * static_cast<std::size_t>(ne1) / ggml_type_size(blob->type)),
      offset);
  v->type = type;
  v->ne[0] = ne0;
  v->ne[1] = ne1;
  v->nb[0] = ggml_type_size(type);
  v->nb[1] = row;
  v->nb[2] = row * static_cast<std::size_t>(ne1);
  v->nb[3] = v->nb[2];
  return v;
}

ggml_tensor* TypedView3D(ggml_context* c, ggml_tensor* blob, ggml_type type, std::int64_t ne0,
                         std::int64_t ne1, std::int64_t ne2, std::size_t offset) {
  const std::size_t row = ggml_row_size(type, ne0);
  const std::size_t plane = row * static_cast<std::size_t>(ne1);
  ggml_tensor* v = ggml_view_1d(
      c, blob,
      static_cast<std::int64_t>(plane * static_cast<std::size_t>(ne2) / ggml_type_size(blob->type)),
      offset);
  v->type = type;
  v->ne[0] = ne0;
  v->ne[1] = ne1;
  v->ne[2] = ne2;
  v->nb[0] = ggml_type_size(type);
  v->nb[1] = row;
  v->nb[2] = plane;
  v->nb[3] = plane * static_cast<std::size_t>(ne2);
  return v;
}

// GGML's row norms take packed input: qwen38_graph.cc's Packed.
bool IsPacked(const ggml_tensor* x) {
  bool packed = x->nb[0] == ggml_type_size(x->type);
  for (int i = 1; i < GGML_MAX_DIMS; ++i) {
    packed = packed && x->nb[i] == x->nb[i - 1] * static_cast<std::size_t>(x->ne[i - 1]);
  }
  return packed;
}

std::string_view Lowering::Selected(NodeId id) const {
  const std::size_t impl = impl_of_.at(id.v);
  return impl == kNoImplementation ? std::string_view{} : registry_.at(impl).name;
}

bool Lowering::Direct(NodeId id) const {
  if (options_.selected_source && options_.selected_source->Owns(Selected(id))) return true;
  const ir::Node& n = p_.node(id);
  if (n.key.op != Op::kFused) return false;
  switch (n.key.fused) {
    case FusedKind::kGroupedMatMul:
    case FusedKind::kStateBankAttention:
    case FusedKind::kRoundedIndexMask:
    case FusedKind::kSoftmaxPoolCompress:
    case FusedKind::kSinkhornHcPre:
    case FusedKind::kSinkhornHcInit:
    case FusedKind::kSinkhornHcPostPre:
    case FusedKind::kHcNormPost:
    case FusedKind::kHcPrep:
    case FusedKind::kScaledUnary:
    case FusedKind::kHcFold:
    case FusedKind::kMatMulHcFold:
    case FusedKind::kHcCombine:
    case FusedKind::kPleMix:
    case FusedKind::kHcNorm:
    case FusedKind::kGdnConv:
    case FusedKind::kGdnHistory:
    case FusedKind::kGdnStep:
    case FusedKind::kGdnOwnersConv:
    case FusedKind::kGdnOwnersStep:
    case FusedKind::kGdnOwnersCommitHist:
    case FusedKind::kGdnOwnersCommitStep:
    case FusedKind::kMlaKvPrep:
    case FusedKind::kIndexerSparseMask:
    case FusedKind::kGdnChunk:
    case FusedKind::kGdnGates:
    case FusedKind::kGdnGateProducts:
    case FusedKind::kNormGate:
    case FusedKind::kKdaDecayGate:
    case FusedKind::kHeadGate:
    case FusedKind::kMeanPoolNormRopeStore:
    case FusedKind::kBlockSparseAttention:
    case FusedKind::kMoeRouter:
    case FusedKind::kMoeExperts:
    case FusedKind::kMoeGlu:
    case FusedKind::kMoeCombine:
    case FusedKind::kMatMulIdGlu:
    case FusedKind::kMatMulIdAdd:
    case FusedKind::kMatMulIdCombine:
    case FusedKind::kInverseRopeGroupedMatMul:
    case FusedKind::kSpatialChannelNorm:
    case FusedKind::kGroupNorm:
    case FusedKind::kRmsNormMulRopeSections:
    case FusedKind::kAttentionMaskPack:
    case FusedKind::kRopeTable:
    case FusedKind::kQkAttention:
    case FusedKind::kLayerNormModulateSplit:
    case FusedKind::kGatedResidualSplit:
    case FusedKind::kGatedResidualModulateSplit:
    case FusedKind::kSsmScan:
    case FusedKind::kSsmDt:
    case FusedKind::kSsmGateNorm:
    case FusedKind::kSsmChunk:
    case FusedKind::kSsmOwnersConv:
    case FusedKind::kSsmOwnersScan:
    case FusedKind::kBf16SiblingProducts:
    case FusedKind::kMxfp8SiblingProducts:
      return true;
    case FusedKind::kDupUpAdd:
      return Selected(id) == kDupUpAddName;
    case FusedKind::kRelativeWindowAttention:
      return Selected(id) == kRelativeWindowAttnName;
    case FusedKind::kAddId:
      return Selected(id) == "ggml.add_id";
    case FusedKind::kLstm:
      return Selected(id) == kLstmName;
    case FusedKind::kInstanceNormAffine:
      return Selected(id) == kInstanceNormAffineName;
    case FusedKind::kSnakeAlpha:
      return Selected(id) == kSnakeAlphaName;
    case FusedKind::kSnakeBeta:
      return Selected(id) == kSnakeBetaName;
    case FusedKind::kWeightNorm:
      return Selected(id) == kWeightNormName;
    case FusedKind::kBlockMix:
      return Selected(id) == kBlockMixName;
    case FusedKind::kWriteSlots:
      return Selected(id) == kWriteSlotsName;
    case FusedKind::kDualRmsNormConcat:
      return Selected(id) == kDualRmsNormConcatName;
    case FusedKind::kTanhGateMix:
      return Selected(id) == kTanhGateMixName;
    case FusedKind::kDualGateProjTanhMix:
      return Selected(id) == kDualGateProjTanhMixName;
    case FusedKind::kL2Clip:
      return Selected(id) == kL2ClipName;
    case FusedKind::kLlama4QueryScale:
      return Selected(id) == kLlama4QueryScaleName;
    case FusedKind::kDsaKvStoreFp8Ds:
      return Selected(id) == kDsaKvStoreFp8DsName;
    case FusedKind::kDsaIndexerStoreFp8:
      return Selected(id) == kDsaIndexerStoreFp8Name;
    case FusedKind::kDsaIndexerSelectFp8:
      return Selected(id) == kDsaIndexerSelectFp8Name;
    case FusedKind::kDsaSparseMqaFp8Ds:
      return Selected(id) == kDsaSparseMqaFp8DsName;
    case FusedKind::kGdpRecurrenceF32:
      return Selected(id) == kGdpRecurrenceF32Name;
    case FusedKind::kRelu2:
      return Selected(id) == kRelu2Name;
    case FusedKind::kClampedRelu2:
      return Selected(id) == kClampedRelu2Name;
    case FusedKind::kWideReadNorm:
      return Selected(id) == kWideReadNormName;
    case FusedKind::kWideWrite:
      return Selected(id) == kWideWriteName;
    case FusedKind::kShortConv:
      return Selected(id) == kShortConvName;
    case FusedKind::kGatedShortConv:
      return Selected(id) == kGatedShortConvName;
    case FusedKind::kDynamicConv:
      return Selected(id) == kDynamicConvName;
    case FusedKind::kBiasedAttention:
      return Selected(id) == kBiasedAttnName;
    case FusedKind::kStatelessAttention:
      return Selected(id) == kStatelessAttnName;
    case FusedKind::kRmsNormMulRope:
      return Selected(id) == kQsaPrepName || Selected(id) == kQsaPrepStreamingName ||
             Selected(id) == kDsv4QHeadName;
    case FusedKind::kMatMulGlu:
      return Selected(id).starts_with("llmp.vecq");
    case FusedKind::kMatMulAdd:
      return Selected(id) == kMxfp8GemmAddName;
    default:
      return false;
  }
}

ggml_tensor* Lowering::Part(TensorId planned, format::PartRole role) const {
  const auto at = parts_.find(planned.v);
  if (at == parts_.end()) return nullptr;
  const auto part = at->second.find(role);
  return part == at->second.end() ? nullptr : part->second;
}

ggml_tensor* Lowering::StoredInto(const ggml_tensor* leaf) const {
  const auto at = stores_.find(leaf);
  return at == stores_.end() ? nullptr : at->second;
}

void Lowering::Inside(ggml_tensor* t, TensorId root, std::uint64_t offset) {
  inside_.push_back({.t = t, .root = root, .offset = offset});
}

// The nodes the lowering makes: what the step returns, keeps or writes
// (state, a verify's saves), and what those read, through each node's
// sources but those its GGML form does not read (a fused selection's masks
// and block keys' view, a block-key pool's positions and cells, a
// preparation another kernel writes).
void Lowering::Needed() {
  needed_.assign(p_.nodes().size(), false);
  std::vector<NodeId> work;
  const auto need = [&](TensorId t) {
    if (!t.valid()) return;
    const NodeId id = p_.producer(t);
    if (!needed_.at(id.v)) {
      needed_.at(id.v) = true;
      work.push_back(id);
    }
  };
  for (const TensorId t : p_.outputs()) need(t);
  for (const TensorId t : p_.keep()) need(t);
  // A verify's saves and the rows they are stored at (MakeSaves).
  if (in_.token)
    for (const co::CommitSave& s : in_.token->step.saves) {
      need(plan_.tensors.at(s.tensor.v));
      if (s.rows.valid()) need(plan_.tensors.at(s.rows.v));
    }
  for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
    const ir::Node& n = p_.nodes()[i];
    // A write in place: a fused node's always, a cache store's into state.
    bool writes = n.key.op == Op::kSend || n.key.op == Op::kRecv || n.key.op == Op::kAllReduce ||
                  n.key.op == Op::kAllGather;
    ir::ForEachWrite(p_, n, [&](TensorId r) {
      writes = writes || n.key.op == Op::kFused || p_.tensor(r).role == ir::Role::kState;
    });
    if (writes && !needed_.at(i)) {
      needed_.at(i) = true;
      work.push_back(NodeId{i});
    }
  }
  while (!work.empty()) {
    const NodeId id = work.back();
    work.pop_back();
    const ir::Node& n = p_.node(id);
    if (const auto f = folded_.find(id.v); f != folded_.end()) {
      need(p_.node(f->second).out[0]);
      continue;
    }
    for (std::size_t i = 0; i < n.nsrc; ++i) {
      const TensorId s = n.src.at(i);
      if (!s.valid()) continue;
      if (n.key == ir::Fused(FusedKind::kBlockSparseAttention) && i >= 4 && i <= 7) {
        if (i == 4) need(p_.root(s));  // the block keys' leaf
        continue;
      }
      if (n.key == ir::Fused(FusedKind::kMeanPoolNormRopeStore) && i == 4) continue;
      // Stage the exact mask's proved equivalent positions, which may be
      // the original plain root rather than a replicated input.
      if (n.key == ir::Primitive(Op::kMaskBuild) && i == 0 &&
          n.Params<ir::MaskParams>().exact_rows &&
          n.Params<ir::MaskParams>().kind != ir::MaskKind::kBidirectional &&
          n.Params<ir::MaskParams>().kind != ir::MaskKind::kDecision && options_.device_masks &&
          !n.source(2).valid()) {
        need(exact_mask_positions_.at(n.out[0].v));
        continue;
      }
      need(s);
    }
    // A view reads its root.
    for (const TensorId o : n.outputs()) {
      if (p_.tensor(o).is_view()) need(p_.root(o));
    }
  }
}

std::uint8_t& Lowering::Known(TensorId root) {
  if (known_.empty()) {
    known_.assign(p_.tensor_count(), 0);
    within_.resize(p_.tensor_count());
    written_.resize(p_.tensor_count());
  }
  return known_.at(root.v);
}

TensorId Lowering::Within(TensorId root) {
  auto& known = Known(root);
  if ((known & 1U) == 0) {
    TensorId w = WithinRoot(p_, root);
    if (!w.valid() && root.valid()) {
      const NodeId prod = p_.producer(root);
      if (const auto it = mxfp8_elided_prepares_.find(prod.v); it != mxfp8_elided_prepares_.end()) {
        w = it->second;
      }
    }
    if (w.valid() && w != root) {
      if (const TensorId base = Within(w); base.valid()) w = base;
    }
    within_[root.v] = w;
    known |= 1U;
  }
  return within_[root.v];
}

std::uint64_t Lowering::Written(TensorId root) {
  auto& known = Known(root);
  if ((known & 2U) == 0) {
    written_[root.v] = WrittenBytes(p_, root);
    if (IsDraftGreedyProb(root)) {
      const auto own = planner::RootBytes(p_.tensor(root));
      const std::uint64_t base = std::max(written_[root.v], own.value_or(0));
      written_[root.v] = base <= std::numeric_limits<std::uint64_t>::max() / 2U
                             ? base * 2U
                             : std::numeric_limits<std::uint64_t>::max();
    }
    if (root.valid()) {
      const NodeId prod = p_.producer(root);
      if (prod.valid() && norm_gate_mxfp8_.contains(prod.v)) {
        const ir::Node& made = p_.node(prod);
        if (made.key == ir::Fused(FusedKind::kNormGate) && made.nout == 1U && made.out[0] == root) {
          const ir::TensorDesc& o = p_.tensor(made.src[0]);
          written_[root.v] = mxfp8::RowsLayout{.k = o.ne(0) * o.ne(1), .rows = o.ne(2)}.bytes();
        }
      } else if (prod.valid() && (sinkhorn_bf16_h_out_.contains(prod.v) ||
                                  sinkhorn_mxfp8_normed_.contains(prod.v))) {
        const ir::Node& made = p_.node(prod);
        if ((made.key == ir::Fused(FusedKind::kSinkhornHcInit) ||
             made.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) &&
            made.nout >= 3U && made.out[0] == root) {
          const bool has_post = made.key.fused == FusedKind::kSinkhornHcPostPre;
          const auto p = made.Params<ir::SinkhornPreParams>();
          const ir::TensorDesc& x = p_.tensor(made.src[has_post ? 1 : 0]);
          const std::size_t normed_idx = has_post ? 1U : 0U;
          const bool dual_normed = p.dual_normed && made.nout == (has_post ? 5U : 4U);
          const bool f16_normed = !dual_normed && made.nout > normed_idx &&
                                  p_.tensor(made.out[normed_idx]).format.encoding == Encoding::kF16;
          const bool bf16_h_out = has_post && sinkhorn_bf16_h_out_.contains(prod.v);
          const std::uint32_t mxfp8_normed =
              sinkhorn_mxfp8_normed_.contains(prod.v) ? sinkhorn_mxfp8_normed_.at(prod.v) : 0U;
          if (const auto layout =
                  SinkhornCorridorShape(x.ne(0), x.ne(1), x.ne(2), has_post, f16_normed,
                                        dual_normed, bf16_h_out, mxfp8_normed)) {
            written_[root.v] = layout->output_bytes;
          }
        }
      }
    }
    known |= 2U;
  }
  return written_[root.v];
}

std::expected<void, KernelFailure> Lowering::PlacePhysical() {
  // CheckQsaInputs and Needed authenticated the selected kernels' implicit
  // positions/cache semantics. These are physical facts of those recipes;
  // their proof-only operands remain in p_, not in the funded device arena.
  // Nothing they read changes between the two runs (before and after the
  // schedule), so the first makes the contract and the second only drops
  // the reads of what the schedule does not launch.
  auto& physical = physical_;
  bool reads_cleared = false;
  if (physical.materialized.empty()) {
    physical.materialized.resize(p_.tensor_count(), false);
    physical.reads.resize(p_.nodes().size());
    std::vector<bool> elided_decision_tensors(p_.tensor_count(), false);
    for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
      const auto& n = p_.nodes()[i];
      if (!needed_[i] || !device_.flash_attn_fa2_decision ||
          n.key != ir::Primitive(Op::kMaskBuild) ||
          n.Params<ir::MaskParams>().kind != ir::MaskKind::kDecision) {
        continue;
      }
      const TensorId m = n.out[0];
      const auto& md = p_.tensor(m);
      const auto& qd = p_.tensor(n.src[0]);
      if ((qd.ne(1) < static_cast<std::uint64_t>(kDecisionMaskFa2MinRows) &&
           md.ne(0) < static_cast<std::uint64_t>(kDecisionMaskFa2MinCells)) ||
          (md.ne(0) % 256U) != 0U || std::ranges::contains(p_.outputs(), m) ||
          std::ranges::contains(p_.keep(), m)) {
        continue;
      }
      const auto& readers = readers_.at(m.v);
      if (readers.empty()) continue;
      bool all_fa2 = true;
      for (const NodeId rid : readers) {
        const auto& rn = p_.node(rid);
        if (rn.key != ir::Primitive(Op::kAttention) || rn.nsrc < 4 || rn.src[3] != m) {
          all_fa2 = false;
          break;
        }
        const auto& q_ten = p_.tensor(rn.src[0]);
        if (!device_.flash_attn_fa2_decision(
                static_cast<std::int64_t>(q_ten.ne(0)), static_cast<std::int64_t>(qd.ne(1)),
                static_cast<std::int64_t>(md.ne(0)), static_cast<std::int64_t>(q_ten.ne(2)))) {
          all_fa2 = false;
          break;
        }
      }
      if (all_fa2) elided_decision_tensors[m.v] = true;
    }
    decision_elided_tensors_ = elided_decision_tensors;
    for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
      const auto& n = p_.nodes()[i];
      if (!needed_[i]) continue;
      const bool elide_decision =
          n.key == ir::Primitive(Op::kMaskBuild) && elided_decision_tensors[n.out[0].v];
      for (const auto t : n.outputs()) {
        if (!elide_decision) physical.materialized[t.v] = true;
      }
      auto& reads = physical.reads[i];
      if (scheduled_ && physical_no_launch_[i]) continue;
      if (const auto folded = folded_.find(i); folded != folded_.end()) {
        reads.push_back(p_.node(folded->second).out[0]);
        continue;
      }
      for (std::size_t j = 0; j < n.nsrc; ++j) {
        const auto t = n.src[j];
        if (!t.valid()) continue;
        if (n.key == ir::Fused(FusedKind::kBlockSparseAttention) && j >= 4 && j <= 7) {
          if (j == 4) reads.push_back(p_.root(t));
          continue;
        }
        if (n.key == ir::Fused(FusedKind::kMeanPoolNormRopeStore) && j == 4) continue;
        if (n.key == ir::Primitive(Op::kMaskBuild) && j == 0 &&
            n.Params<ir::MaskParams>().exact_rows &&
            n.Params<ir::MaskParams>().kind != ir::MaskKind::kBidirectional &&
            n.Params<ir::MaskParams>().kind != ir::MaskKind::kDecision && options_.device_masks &&
            !n.source(2).valid()) {
          reads.push_back(exact_mask_positions_.at(n.out[0].v));
          continue;
        }
        if (elided_decision_tensors[p_.root(t).v]) {
          // Analytical FlashAttnFa2 reads the elided decision mask producer's
          // 1D tag inputs directly; keep them live instead of the 2D mask.
          const auto& made = p_.node(p_.producer(p_.root(t)));
          if (made.source(0).valid()) reads.push_back(p_.root(made.src[0]));
          if (made.source(1).valid()) reads.push_back(p_.root(made.src[1]));
          continue;
        }
        reads.push_back(t);
        // A combined expert-reduction/post launch also consumes the reduction's
        // sources at the post. The backend owns this recipe and its extra reads.
        const auto& made = p_.node(p_.producer(p_.root(t)));
        if (n.key == ir::Fused(FusedKind::kHcNormPost) &&
            made.key == ir::Fused(FusedKind::kMoeCombine) &&
            readers_.at(made.out[0].v).size() == 1 &&
            !std::ranges::contains(p_.outputs(), made.out[0]) &&
            !std::ranges::contains(p_.keep(), made.out[0]) && n.nsrc >= 1 &&
            n.src[0] == made.out[0]) {
          const auto& post_out = p_.tensor(n.out[0]);
          const auto& norm_out = p_.tensor(n.out[1]);
          if (Dsv4HcPostExpertsFits(post_out.ne(0),
                                    static_cast<std::uint32_t>(p_.tensor(made.src[0]).ne(1)),
                                    n.Params<ir::HcNormPostParams>().streams, post_out.ne(2),
                                    norm_out.format.encoding == Encoding::kF16 ||
                                        norm_out.format.encoding == Encoding::kF32)) {
            for (const auto extra : made.sources())
              if (extra.valid()) reads.push_back(extra);
          }
        }
        // A fused SsmOwnersConv+Scan launch also consumes the conv's sources
        // (xbc, conv_w, conv_bias, histories) at the scan step.
        if (n.key == ir::Fused(FusedKind::kSsmOwnersScan) &&
            made.key == ir::Fused(FusedKind::kSsmOwnersConv) &&
            readers_.at(made.out[0].v).size() == 1 &&
            !std::ranges::contains(p_.outputs(), made.out[0]) &&
            !std::ranges::contains(p_.keep(), made.out[0]) && n.nsrc >= 1 &&
            n.src[0] == made.out[0]) {
          for (const auto extra : made.sources())
            if (extra.valid()) reads.push_back(extra);
        }
        // Analytical FlashAttnFa2 reads the mask producer's 1D positions or
        // decision tag inputs directly; keep them live until every FA2
        // attention consumer finishes.
        if (n.key == ir::Primitive(Op::kAttention) && j == 3 && n.source(0).valid() &&
            made.key == ir::Primitive(Op::kMaskBuild)) {
          if (made.Params<ir::MaskParams>().kind == ir::MaskKind::kDecision) {
            if (device_.flash_attn_fa2_decision &&
                device_.flash_attn_fa2_decision(
                    static_cast<std::int64_t>(p_.tensor(n.src[0]).ne(0)),
                    static_cast<std::int64_t>(p_.tensor(made.src[0]).ne(1)),
                    static_cast<std::int64_t>(p_.tensor(made.out[0]).ne(0)),
                    static_cast<std::int64_t>(p_.tensor(n.src[0]).ne(2)))) {
              if (made.source(0).valid()) reads.push_back(p_.root(made.src[0]));
              if (made.source(1).valid()) reads.push_back(p_.root(made.src[1]));
            }
          } else if (device_.flash_attn_fa2 &&
                     p_.tensor(n.src[0]).ne(1) >=
                         static_cast<std::uint64_t>(kFlashAttnFa2MinRows) &&
                     options_.device_masks && !made.source(2).valid()) {
            if (const auto exact = exact_mask_positions_.find(made.out[0].v);
                exact != exact_mask_positions_.end()) {
              reads.push_back(exact->second);
            } else if (made.source(0).valid()) {
              reads.push_back(p_.root(made.src[0]));
            }
          }
        }
      }
    }
  } else if (scheduled_) {
    for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
      if (physical_no_launch_[i] && !physical.reads[i].empty()) {
        physical.reads[i].clear();
        reads_cleared = true;
      }
    }
  }
  const auto steps_equal = [&]() {
    if (physical_steps_.size() != plan_.steps.size()) return false;
    for (std::size_t k = 0; k < physical_steps_.size(); ++k) {
      if (physical_steps_[k].nodes != plan_.steps[k].nodes) return false;
    }
    return true;
  };
  if (scheduled_ && !reads_cleared && steps_equal() && physical_regions_ == plan_.regions) {
    return {};
  }
  std::vector<TensorId> staged;
  std::vector<TensorId> preserved;
  for (const auto& [t, offset] : plan_.placement.offsets) {
    (void)offset;
    const auto role = p_.tensor(t).role;
    if (role == ir::Role::kInput || role == ir::Role::kConstant) staged.push_back(t);
  }
  for (const auto t : plan_.invariant)
    if (t.valid() && t.v < plan_.tensors.size() && plan_.tensors[t.v].valid())
      preserved.push_back(plan_.tensors[t.v]);
  std::vector<bool> prologue_nodes(p_.nodes().size(), false);
  for (const auto i : plan_.prologue) {
    if (i >= plan_.steps.size()) return Refused("a physical prologue step outside the plan");
    for (const auto id : plan_.steps[i].nodes) prologue_nodes[id.v] = true;
  }
  const auto preserve_result = [&](TensorId t) {
    auto root = p_.root(t);
    if (const auto holder = Within(root); holder.valid()) root = holder;
    if (prologue_nodes[p_.producer(root).v]) preserved.push_back(root);
  };
  // Only a prologue's results are kept between runs.
  if (!plan_.prologue.empty()) {
    for (std::uint32_t i = 0; i < physical.reads.size(); ++i)
      if (!prologue_nodes[i])
        for (const auto t : physical.reads[i]) preserve_result(t);
    for (const auto list : {p_.outputs(), p_.keep()}) {
      for (const auto t : list) preserve_result(t);
    }
  }
  auto alignment = plan_.placement.alignment;
  for (const auto& fact : plan_.root_alignments) {
    const auto role = p_.tensor(fact.root).role;
    if (role == ir::Role::kActivation || role == ir::Role::kOutput || role == ir::Role::kInput)
      alignment = std::max(alignment, fact.alignment);
  }
  if (!norm_gate_mxfp8_.empty() || !sinkhorn_mxfp8_normed_.empty()) {
    alignment = std::max<std::uint64_t>(alignment, 256U);
  }
  const auto steps = scheduled_ ? std::span<const planner::Selected>(physical_steps_)
                                : std::span<const planner::Selected>(plan_.steps);
  const auto regions = scheduled_ ? std::span<const planner::Region>(physical_regions_)
                                  : std::span<const planner::Region>(plan_.regions);
  const std::uint64_t skip_if_disjoint_at_most =
      (!in_.token || in_.token->step.saves.empty()) && in_.addresses.measuring()
          ? in_.addresses.measuring_activation_floor
          : 0;
  // The memos answer for the planned graph, the only one placed here.
  auto placed = planner::PlaceActivations(
      p_, steps, regions, staged, alignment,
      [this](const ir::Graph& graph, TensorId root) {
        return &graph == &p_ ? Written(root) : WrittenBytes(graph, root);
      },
      [this](const ir::Graph& graph, TensorId root) {
        return &graph == &p_ ? Within(root) : WithinRoot(graph, root);
      },
      preserved, &physical, skip_if_disjoint_at_most);
  if (!placed) return Refused(std::format("physical storage: {}", placed.error()));
  placement_ = std::move(*placed);
  out_.logical_extent = plan_.placement.extent;
  out_.unmaterialized_logical_bytes = 0;
  out_.unmaterialized_roots = 0;
  for (const auto& [root, offset] : plan_.placement.offsets) {
    (void)offset;
    if (physical.materialized[root.v]) continue;
    const auto bytes = planner::RootBytes(p_.tensor(root));
    if (!bytes || __builtin_add_overflow(out_.unmaterialized_logical_bytes, *bytes,
                                         &out_.unmaterialized_logical_bytes))
      return Refused("unmaterialized logical-byte inventory overflows");
    ++out_.unmaterialized_roots;
  }
  return {};
}

// The fast forms' primitive products, conversions, preparations, lookups
// and the gated delta rule (`made` false: none of those, the generic path).
std::expected<void, KernelFailure> Lowering::MakeSpecial(NodeId id, const ir::Node& n, bool& made) {
  made = true;
  const std::string_view impl = Selected(id);
  const auto src = [&](std::size_t i) { return made_.at(n.src.at(i).v); };
  const ir::TensorDesc& out = p_.tensor(n.out[0]);
  const auto out_type =
      out.format.encoding == Encoding::kBF16
          ? GGML_TYPE_BF16
          : (out.format.encoding == Encoding::kF16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
  switch (n.key.op) {
    case Op::kMatMul: {
      const ir::TensorDesc& w = p_.tensor(n.src[0]);
      const ir::TensorDesc& x = p_.tensor(n.src[1]);
      if (impl == kNvfp4GemmName) {
        // A checkpoint-declared W4A4 product (D-130): the weight's parts
        // (scale atoms as stored, or split scales moved into atoms per
        // call), the input's rows quantized in the step.
        ggml_tensor* codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* scales = Part(n.src[0], format::PartRole::kBlockScales);
        ggml_tensor* tensor_scale = Part(n.src[0], format::PartRole::kTensorScale);
        const bool atoms = w.format.layout == format::Layout::kScaleAtoms;
        if (codes == nullptr || scales == nullptr || tensor_scale == nullptr ||
            w.format.encoding != Encoding::kNvfp4 ||
            (w.format.layout != format::Layout::kSplit && !atoms) ||
            x.format.encoding != Encoding::kF32)
          return Refused("an NVFP4 W4A4 product's parts");
        ggml_tensor* t = Nvfp4Gemm(c_, src(1), codes, scales, tensor_scale,
                                   static_cast<std::int64_t>(w.ne(1)), atoms);
        Node(t, id);
        made_.at(n.out[0].v) = t;
        return {};
      }
      if (w.format.encoding == Encoding::kMxfp8) {
        ggml_tensor* codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* scales = Part(n.src[0], format::PartRole::kBlockScales);
        if (codes == nullptr || scales == nullptr) return Refused("an MXFP8 product's parts");
        if (x.format.encoding == Encoding::kF32) {
          ggml_tensor* t = Mxfp8MulMatVec(c_, codes, scales, src(1),
                                          w.format.layout == format::Layout::kScaleAtoms);
          made_.at(n.out[0].v) = t;
          Node(t, id);
          return {};
        }
        if (!ir::PreparedRows(x.format)) return Refused("an MXFP8 product of an unprepared input");
        const bool imported_atoms = w.format.layout == format::Layout::kScaleAtoms;
        ggml_tensor* swizzled = imported_atoms ? scales : Mxfp8Swizzle(c_, scales);
        ggml_tensor* t =
            Mxfp8Gemm(c_, src(1), codes, swizzled, out_type, static_cast<std::int64_t>(x.ne(1)));
        if (!imported_atoms) Node(swizzled, id);
        Node(t, id);
        made_.at(n.out[0].v) = t;
        if (!imported_atoms) Inside(swizzled, n.out[0], Round(ggml_nbytes(t), 256));
        return {};
      }
      if ((impl == kGemmBf16Name || impl == kGemmBf16LtName || impl == kGemvBf16InvariantName) &&
          ((w.format.encoding == Encoding::kBF16 && x.format.encoding == Encoding::kBF16) ||
           (w.format.encoding == Encoding::kF16 && x.format.encoding == Encoding::kF16))) {
        // The hyper-connections' products (their normed streams' and
        // low-rank rows): GemvBf16, which takes its vector kernel at one
        // column; any other GemmBf16. The vector kernel loads its weights
        // before its PDL wait (llmp_fused.cu LaunchGemvBf16As), so it takes
        // only a weight, never what an earlier kernel writes.
        const ir::Node& from = p_.node(p_.producer(p_.root(n.src[1])));
        const bool weight =
            p_.node(p_.producer(p_.root(n.src[0]))).key == ir::Primitive(Op::kWeight);
        const bool hc = weight && (from.key == ir::Fused(FusedKind::kHcPrep) ||
                                   from.key == ir::Fused(FusedKind::kScaledUnary));
        ggml_tensor* weights = src(0);
        ggml_tensor* values = src(1);
        if (auto checked = Matches(w, weights, "BF16 product weights"); !checked)
          return std::unexpected(checked.error());
        if (auto checked = Matches(x, values, "BF16 product input"); !checked)
          return std::unexpected(checked.error());
        if (w.ne(0) > INT32_MAX || w.ne(1) > INT32_MAX || w.ne(2) != 1 || w.ne(3) != 1 ||
            !ggml_is_contiguous(weights) || !ggml_is_contiguous(values))
          return Refused("a BF16 product requires unbatched packed weights and packed input");
        std::uint64_t columns = 1;
        for (std::size_t axis = 1; axis < 4; ++axis)
          if (__builtin_mul_overflow(columns, x.ne(axis), &columns) || columns > INT32_MAX)
            return Refused("a BF16 product's flattened columns exceed the native extent");
        const bool flatten = x.ne(2) != 1 || x.ne(3) != 1;
        if (flatten) {
          values = ggml_reshape_2d(c_, values, static_cast<std::int64_t>(x.ne(0)),
                                   static_cast<std::int64_t>(columns));
          Node(values, id);
        }
        ggml_tensor* t =
            hc ? GemvBf16(c_, weights, values, out_type) : GemmBf16(c_, weights, values, out_type);
        if (!hc && impl == kGemmBf16LtName) SetGemmBf16Pinned(t);
        if (impl == kGemvBf16InvariantName ||
            (hc && (plan_.owner_row_invariant ||
                    (selected_hc_ && (selected_hc_->low == id || selected_hc_->high == id)))))
          SetGemvBf16Wide(t);
        Node(t, id);
        if (flatten) {
          placed_root_[n.out[0].v] = t;
          const auto& output = p_.tensor(n.out[0]);
          t = ggml_reshape_4d(c_, t, static_cast<std::int64_t>(output.ne(0)),
                              static_cast<std::int64_t>(output.ne(1)),
                              static_cast<std::int64_t>(output.ne(2)),
                              static_cast<std::int64_t>(output.ne(3)));
          Node(t, id);
        }
        if (auto checked = Matches(p_.tensor(n.out[0]), t, "BF16 product output"); !checked)
          return std::unexpected(checked.error());
        made_.at(n.out[0].v) = t;
        return {};
      }
      if (impl == kGemmBf16QuantName) {
        ggml_tensor* weights = src(0);
        ggml_tensor* values = src(1);
        if (auto checked = Matches(w, weights, "quantized BF16 product weights"); !checked)
          return std::unexpected(checked.error());
        if (auto checked = Matches(x, values, "quantized BF16 product input"); !checked)
          return std::unexpected(checked.error());
        if (w.ne(0) > INT32_MAX || w.ne(1) > INT32_MAX || w.ne(2) != 1 || w.ne(3) != 1 ||
            x.ne(2) != 1 || x.ne(3) != 1 || !ggml_is_contiguous(weights) ||
            !ggml_is_contiguous(values))
          return Refused("a quantized BF16 product requires 2D packed weights and packed input");
        ggml_tensor* t = GemmBf16Quant(c_, weights, values, out_type);
        Node(t, id);
        if (auto checked = Matches(p_.tensor(n.out[0]), t, "quantized BF16 product output");
            !checked)
          return std::unexpected(checked.error());
        made_.at(n.out[0].v) = t;
        return {};
      }
      if (x.format.encoding == Encoding::kQ8_1 && impl == "llmp.vecq.dense") {
        ggml_tensor* t =
            VecQ(c_, src(0), src(1), nullptr, static_cast<std::int64_t>(x.ne(1)), false);
        OwnersAlone(t);
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      break;
    }
    case Op::kMatMulId: {
      const ir::TensorDesc& x = p_.tensor(n.src[1]);
      if (x.format.encoding == Encoding::kQ8_1 && impl == "llmp.vecq.experts") {
        const ir::TensorDesc& ids = p_.tensor(n.src[2]);
        // MatMulId broadcasts slot 0 of [K,1,T], but down products read
        // their own [K,U,T] slot. The preparation preserves this geometry.
        const bool per_slot = x.ne(1) != 1;
        ggml_tensor* t =
            VecQ(c_, src(0), src(1), src(2), static_cast<std::int64_t>(ids.ne(1)), per_slot);
        OwnersAlone(t);
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      if (impl == kMxfp8MoeGemvName) {
        const ir::TensorDesc& w = p_.tensor(n.src[0]);
        ggml_tensor* codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* scales = Part(n.src[0], format::PartRole::kBlockScales);
        if (codes == nullptr || scales == nullptr) {
          return Refused("MXFP8 expert GEMV requires codes and block-scale expert parts");
        }
        ggml_tensor* t =
            Mxfp8MoeGemv(c_, codes, scales, src(1), src(2), static_cast<std::int64_t>(w.ne(1)),
                         w.format.layout == format::Layout::kScaleAtoms);
        Node(t, id);
        made_.at(n.out[0].v) = t;
        return {};
      }
      if (impl == "llmp.mxfp8.matmul_id.cutlass") {
        const ir::TensorDesc& w = p_.tensor(n.src[0]);
        ggml_tensor* codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* scales = Part(n.src[0], format::PartRole::kBlockScales);
        if (codes == nullptr || scales == nullptr) {
          return Refused("MXFP8 grouped GEMM requires codes and block-scale expert parts");
        }
        const auto n_rows = static_cast<std::int64_t>(w.ne(1));
        const auto k = static_cast<std::int64_t>(w.ne(0));
        const auto experts = static_cast<std::int64_t>(w.ne(2));
        ggml_tensor* route = MoeRoute(c_, src(2), experts);
        ggml_tensor* a = Mxfp8MoeQuantize(c_, src(1), route);
        const bool imported_atoms = w.format.layout == format::Layout::kScaleAtoms;
        ggml_tensor* swizzled = imported_atoms ? scales : Mxfp8MoeSwizzle(c_, scales, n_rows, k);
        ggml_tensor* d = Mxfp8MoeGemm(c_, a, route, codes, swizzled, n_rows);
        ggml_tensor* t = Mxfp8MoeUnsort(c_, d, route);
        std::vector<ggml_tensor*> inner{route, a};
        if (!imported_atoms) inner.push_back(swizzled);
        inner.push_back(d);
        for (ggml_tensor* node_in : inner) Node(node_in, id);
        Node(t, id);
        made_.at(n.out[0].v) = t;
        std::uint64_t at = Round(ggml_nbytes(t), 256);
        for (ggml_tensor* node_in : inner) {
          Inside(node_in, n.out[0], at);
          at += Round(ggml_nbytes(node_in), 256);
        }
        return {};
      }
      break;
    }
    case Op::kConvert:
      if (impl == "ggml.convert") {
        if (auto match = Matches(p_.tensor(n.src[0]), src(0), "a cast source"); !match)
          return match;
        const auto& dims = out.shape().ne;
        ggml_type cast_type = GGML_TYPE_F32;
        if (out.format.encoding == Encoding::kF16) {
          cast_type = GGML_TYPE_F16;
        } else if (out.format.encoding == Encoding::kI32) {
          cast_type = GGML_TYPE_I32;
        }
        ggml_tensor* destination = ggml_new_tensor_4d(
            c_, cast_type, static_cast<std::int64_t>(dims[0]), static_cast<std::int64_t>(dims[1]),
            static_cast<std::int64_t>(dims[2]), static_cast<std::int64_t>(dims[3]));
        ggml_tensor* t = ggml_cpy(c_, src(0), destination);
        if (auto match = Matches(out, t, "a cast result"); !match) return match;
        placed_root_[n.out[0].v] = destination;
        made_.at(n.out[0].v) = t;
        Node(destination, id);
        Node(t, id);
        return {};
      }
      if (impl == kKvDecodeF16Name || impl == kKvDecodeFp8F16Name ||
          impl == kMlaKvDecodeFp8F16Name) {
        const auto& src_desc = p_.tensor(n.src[0]);
        if (impl == kMlaKvDecodeFp8F16Name && !src_desc.format.params.mla_fp8_split) {
          return Refused("MLA FP8 KV decode requires split-precision MLA FP8 source");
        }
        if (auto match = Matches(src_desc, src(0), "a block decode source"); !match) return match;
        const auto& dims = out.shape().ne;
        ggml_tensor* destination = ggml_new_tensor_4d(
            c_, GGML_TYPE_F16, static_cast<std::int64_t>(dims[0]),
            static_cast<std::int64_t>(dims[1]), static_cast<std::int64_t>(dims[2]),
            static_cast<std::int64_t>(dims[3]));
        ggml_tensor* t = ggml_cpy(c_, src(0), destination);
        if (impl == kMlaKvDecodeFp8F16Name) {
          SetMlaFp8Split(t);
        }
        if (auto match = Matches(out, t, "a block decode result"); !match) return match;
        placed_root_[n.out[0].v] = destination;
        made_.at(n.out[0].v) = t;
        Node(destination, id);
        Node(t, id);
        return {};
      }
      if (impl == kBf16Name) {
        ggml_tensor* t = ToBf16(c_, src(0));
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      if (impl == kQ16_0DecodeName) {
        ggml_tensor* t = Q16_0Decode(c_, src(0));
        if (!t) return Refused("llmp.q16_0.decode operand");
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      break;
    case Op::kPrepare:
      if (ir::PreparedRows(out.format)) {
        if (folded_.contains(id.v)) {
          // Written by the kernel of the node it is folded into.
          if (made_.at(n.out[0].v) == nullptr) return Refused("a folded preparation was not made");
          quiet_.at(id.v) = true;
          return {};
        }
        if (mxfp8_elided_prepares_.contains(id.v)) {
          ggml_tensor* pre = nullptr;
          if (const auto mv = mxfp8_view_.find(n.src[0].v); mv != mxfp8_view_.end()) {
            pre = mv->second;
          } else if (ggml_tensor* s = src(0); s != nullptr && s->type == GGML_TYPE_I8) {
            pre = s;
          }
          if (pre == nullptr) return Refused("an elided MXFP8 preparation source was not made");
          made_.at(n.out[0].v) = pre;
          quiet_.at(id.v) = true;
          return {};
        }
        ggml_tensor* t = Mxfp8Quantize(c_, src(0));
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      break;
    case Op::kGetRows: {
      const ir::TensorDesc& table = p_.tensor(n.src[0]);
      if (table.format.encoding == Encoding::kNvfp4 &&
          table.format.layout == format::Layout::kRowInterleaved) {
        ggml_tensor* rows = Part(n.src[0], format::PartRole::kData);
        ggml_tensor* scale = Part(n.src[0], format::PartRole::kTensorScale);
        if (rows == nullptr || scale == nullptr) return Refused("an NVFP4 table's parts");
        ggml_tensor* t = Nvfp4Rows(c_, rows, src(1), scale, static_cast<std::int64_t>(table.ne(0)));
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      if (impl == kQRowsName) {
        ggml_tensor* t = QRows(c_, src(0), src(1));
        made_.at(n.out[0].v) = t;
        Node(t, id);
        return {};
      }
      break;
    }
    case Op::kSsmConv: {
      // Past 32 tokens upstream's convolution loads whole 32-token windows,
      // which would read past the input when the tokens are not a multiple
      // of 32 (RE-032; CheckSsmConv refuses that): the input padded to
      // whole windows with a copy of its first columns, whose outputs are
      // dropped, as Qwen3.8's builder pads it. The copy and the padded
      // input sit in the result's place after it (KernelBytes).
      ggml_tensor* x = src(0);
      const std::int64_t pad = SsmConvPad(p_, n);
      if (pad == 0) break;
      const auto nt = static_cast<std::int64_t>(out.ne(1));
      ggml_tensor* first = ggml_view_3d(c_, x, pad, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
      ggml_tensor* copy = ggml_cont(c_, first);
      ggml_tensor* wide = ggml_concat(c_, x, copy, 0);
      ggml_tensor* conv = ggml_ssm_conv(c_, wide, src(1));
      ggml_tensor* t = ggml_view_3d(c_, conv, conv->ne[0], nt, conv->ne[2], conv->nb[1],
                                    conv->nb[1] * static_cast<std::size_t>(nt), 0);
      for (ggml_tensor* g : {first, copy, wide, conv, t}) Node(g, id);
      if (auto m = Matches(p_.tensor(n.out[0]), t, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      made_.at(n.out[0].v) = t;
      placed_root_[n.out[0].v] = conv;
      Inside(copy, n.out[0], Round(ggml_nbytes(conv), 256));
      Inside(wide, n.out[0], Round(ggml_nbytes(conv), 256) + Round(ggml_nbytes(copy), 256));
      return {};
    }
    case Op::kGatedDeltaNet: {
      const ir::TensorDesc& v = p_.tensor(n.src[2]);
      const auto d = static_cast<std::int64_t>(v.ne(0));
      const auto hv = static_cast<std::int64_t>(v.ne(1));
      const auto nt = static_cast<std::int64_t>(v.ne(2));
      const auto b = static_cast<std::int64_t>(v.ne(3));
      const auto dk = static_cast<std::int64_t>(p_.tensor(n.src[0]).ne(0));
      ggml_tensor* result = nullptr;
      if (Selected(id) == kGdnRectName || dk != d) {
        result = GatedDeltaNetRect(c_, src(0), src(1), src(2), src(3), src(4), src(5));
      } else {
        result = ggml_gated_delta_net_ext(c_, src(0), src(1), src(2), src(3), src(4), src(5),
                                          nullptr, nullptr, nullptr, nullptr, false);
      }
      Node(result, id);
      ggml_tensor* attn = ggml_view_4d(c_, result, d, hv, nt, b, ggml_row_size(result->type, d),
                                       ggml_row_size(result->type, d * hv),
                                       ggml_row_size(result->type, d * hv * nt), 0);
      ggml_tensor* state = ggml_view_4d(c_, result, dk, d, hv, b, ggml_row_size(result->type, dk),
                                        ggml_row_size(result->type, dk * d),
                                        ggml_row_size(result->type, dk * d * hv),
                                        ggml_row_size(result->type, d * hv * nt * b));
      Node(attn, id);
      Node(state, id);
      if (auto m = Matches(p_.tensor(n.out[0]), attn, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      if (auto m = Matches(p_.tensor(n.out[1]), state, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      made_.at(n.out[0].v) = attn;
      made_.at(n.out[1].v) = state;
      placed_root_[n.out[0].v] = result;
      return {};
    }
    default:
      break;
  }
  made = false;
  return {};
}

// llmpalooza's fast-form kernels over GGML tensors, as qwen38_graph.cc's
// builder makes them for the node's sources.
// NOLINTNEXTLINE(readability-function-size): direct-lowering dispatch over fused IR ops
std::expected<void, KernelFailure> Lowering::MakeDirect(NodeId id, const ir::Node& n) {
  const auto src = [&](std::size_t i) -> ggml_tensor* {
    return i < n.nsrc && n.src.at(i).valid() ? made_.at(n.src.at(i).v) : nullptr;
  };
  const auto desc = [&](std::size_t i) -> const ir::TensorDesc& { return p_.tensor(n.src.at(i)); };
  const auto set = [&](std::size_t o, ggml_tensor* t) { made_.at(n.out.at(o).v) = t; };
  for (std::size_t i = 0; i < n.nsrc; ++i) {
    // (The sources its kernels do not read are made where needed.)
    if (n.src.at(i).valid() && made_.at(n.src.at(i).v) == nullptr &&
        (n.key != ir::Fused(FusedKind::kBlockSparseAttention) || i < 4 || i > 7) &&
        (n.key != ir::Fused(FusedKind::kMeanPoolNormRopeStore) || i != 4)) {
      return Refused(std::format("{}'s source {} was not made", ir::OpKeyName(n.key), i));
    }
  }
  switch (n.key.fused) {
    case FusedKind::kGroupedMatMul: {
      const auto& w_prod = p_.node(p_.producer(n.src[0]));
      const bool direct_3d = w_prod.key == ir::Primitive(Op::kWeight);
      if (p_.tensor(n.out[0]).format.encoding != Encoding::kF32 ||
          Selected(id) != "llmp.vecq.grouped" ||
          (!direct_3d && (w_prod.key != ir::Primitive(Op::kReshape) || w_prod.nsrc != 1)) ||
          p_.tensor(n.src[0]).view_offset != 0)
        return Refused("a grouped product requires its complete weight or weight reshape");
      const ir::TensorId leaf_id = direct_3d ? n.src[0] : w_prod.src[0];
      const auto& leaf = p_.node(p_.producer(leaf_id));
      const auto& original = p_.tensor(leaf_id);
      const auto& w = desc(0);
      const auto& x_desc = desc(1);
      const auto parts = format::PartsOf(original.format);
      const auto* reference = std::get_if<ir::WeightRef>(&original.binding);
      const bool shape_ok =
          direct_3d ? (original.format.shape.rank == 3 && original.ne(1) == w.ne(1) &&
                       original.ne(2) == w.ne(2))
                    : (original.format.shape.rank == 2 && original.ne(1) % w.ne(2) == 0 &&
                       original.ne(1) / w.ne(2) == w.ne(1));
      const bool x_strided_ok =
          x_desc.format.encoding == Encoding::kF32 &&
          x_desc.format.layout == format::Layout::kDense && x_desc.nb[0] == sizeof(float) &&
          x_desc.nb[1] % sizeof(float) == 0 && x_desc.nb[2] % sizeof(float) == 0 &&
          x_desc.nb[1] >= sizeof(float) * w.ne(0);
      if (!reference || reference->expert_array || leaf.key != ir::Primitive(Op::kWeight) ||
          original.is_view() || original.format.stacked != 1 ||
          original.format.layout != format::Layout::kGgmlBlocks || original.ne(0) != w.ne(0) ||
          w.ne(2) < 2 || !shape_ok || !parts || parts->size() != 1 ||
          (*parts)[0].role != format::PartRole::kData || !x_strided_ok)
        return Refused("a grouped product lost its immutable complete source binding");
      ggml_tensor* prepared = QuantizeQ8(c_, src(1));
      ggml_tensor* result =
          VecQ(c_, src(0), prepared, nullptr, static_cast<std::int64_t>(desc(1).ne(2)), true);
      OwnersAlone(result);
      Node(prepared, id);
      Node(result, id);
      set(0, result);
      Inside(prepared, n.out[0], Round(ggml_nbytes(result), 256));
      return {};
    }
    case FusedKind::kStateBankAttention: {
      const auto p = n.Params<ir::AttnParams>();
      const auto slices = planner::StateBankSlices(p_, n.src[1], n.src[2]);
      if (!slices || !in_.token || !in_.token->state_spans ||
          (p.sparse_any && (src(0)->ne[0] != 512 || p.n_kv_max == 0)) ||
          p.n_kv_max > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
        return Refused("a state-bank attention without a supported span proof");
      const auto fact = in_.token->state_spans(*slices);
      const std::uint64_t raw_bytes = desc(1).ne(2) * desc(1).nb[2];
      const std::uint64_t bytes = raw_bytes + (desc(2).ne(2) * desc(2).nb[2]);
      if (!fact || fact->bank.encoding != Encoding::kF16 ||
          fact->bank.cell_bytes != desc(1).nb[2] || fact->bank.range.bytes != bytes ||
          fact->bank.range.offset > fact->region_bytes ||
          bytes > fact->region_bytes - fact->bank.range.offset)
        return Refused("a state-bank span differs from its exact operands");
      std::array<ggml_tensor*, 2> roots{};
      for (std::size_t i = 0; i < 2; ++i) {
        const auto root = p_.root(n.src[1 + i]);
        const auto prim = primitive_.at(root.v);
        const auto item = state_.find(prim.v);
        if (!prim.valid() || item == state_.end() || item->second->borrowed || item->second->tap ||
            item->second->ref != (*slices)[i].ref ||
            (*slices)[i].ref.stage != in_.token->shape.stage ||
            (*slices)[i].ref.segment >= in_.token->shape.segments.size())
          return Refused("a state-bank operand is not this owner's owned StepState");
        roots[i] = made_.at(root.v);
      }
      // Same descriptor and strides as Concat -> Permute, with the copy
      // replaced by a bound state span. Neither the mask nor any Attention
      // parameter or device choice changes.
      ggml_tensor* bank =
          ggml_new_tensor_4d(c_, GGML_TYPE_F16, src(1)->ne[0], 1, src(1)->ne[2] + src(2)->ne[2], 1);
      state_tensors_.insert(bank);
      state_banks_.push_back({.tensor = bank,
                              .refs = {(*slices)[0].ref, (*slices)[1].ref},
                              .roots = roots,
                              .slices = *slices,
                              .fact = *fact,
                              .raw_bytes = raw_bytes});
      ggml_tensor* keys = ggml_permute(c_, bank, 0, 2, 1, 3);
      ggml_tensor* values = ggml_permute(c_, bank, 0, 2, 1, 3);
      ggml_tensor* out =
          ggml_flash_attn_ext(c_, src(0), keys, values, src(3), p.scale, p.max_bias, p.softcap);
      if (p.accumulate == ir::Accumulate::kF32) ggml_prec_set_acc(out, GGML_PREC_F32);
      if (src(4) != nullptr) ggml_flash_attn_ext_set_sinks(out, src(4));
      if (p.n_kv_max != 0)
        ggml_flash_attn_ext_set_n_kv_max(out, static_cast<std::int32_t>(p.n_kv_max));
      if (p.sparse_any) SetFlashAttnSparseAny(out);
      if (auto match = Matches(p_.tensor(n.out[0]), out, "a state-bank attention"); !match)
        return std::unexpected(match.error());
      bank_attentions_.insert(out);
      for (ggml_tensor* t : {bank, keys, values, out}) Node(t, id);
      set(0, out);
      return {};
    }
    case FusedKind::kRoundedIndexMask: {
      const auto p = n.Params<ir::RoundedIndexMaskParams>();
      ggml_tensor* keys = ggml_view_2d(c_, src(1), src(1)->ne[0], src(1)->ne[2], src(1)->nb[2], 0);
      ggml_tensor* ids = Dsv4LidTopK(c_, src(0), keys, src(2), src(3), p.top);
      ggml_tensor* mask = Dsv4SparseMask(c_, src(4), ids, nullptr, p.raw_cells, p.cells);
      Node(keys, id);
      Node(ids, id);
      Node(mask, id);
      // IDs live after the visible mask in its funded root; score/radix
      // scratch is owned by the ordinary native GraphPlan workspace.
      Inside(ids, n.out[0], Round(ggml_nbytes(mask), 256));
      set(0, mask);
      return {};
    }
    case FusedKind::kSoftmaxPoolCompress: {
      const auto p = n.Params<ir::CompressorParams>();
      ggml_tensor* out =
          Dsv4Compress(c_, src(0), src(1), src(2), src(3), src(4), p.ratio, p.overlap);
      Node(out, id);
      set(0, out);
      return {};
    }
    case FusedKind::kSinkhornHcPre: {
      const auto p = n.Params<ir::SinkhornPreParams>();
      const auto width = src(0)->ne[0];
      const auto tokens = src(0)->ne[2];
      const auto layout = HcFullShape(static_cast<std::uint64_t>(width), p.streams,
                                      static_cast<std::uint64_t>(tokens));
      if (!layout) return Refused("HC preparation physical extents overflow");
      const auto hc = static_cast<std::int64_t>(layout->streams);
      ggml_tensor* partials = Dsv4HcMix(c_, src(0), src(1));
      ggml_tensor* blob =
          Dsv4HcPre(c_, partials, src(0), src(2), src(3), src(4), p.eps, p.hc_eps, p.iterations);
      if (!partials || !blob) return Refused("HC preparation descriptors");
      Node(partials, id);
      Node(blob, id);
      placed_root_[n.out[0].v] = blob;
      Inside(partials, n.out[0], Round(ggml_nbytes(blob), 256));
      const auto tail = static_cast<std::size_t>(width * tokens) * sizeof(float);
      ggml_tensor* normed =
          ggml_view_2d(c_, blob, width, tokens, static_cast<std::size_t>(width) * sizeof(float), 0);
      ggml_tensor* post = ggml_view_2d(c_, blob, hc, tokens, layout->tail * sizeof(float), tail);
      ggml_tensor* comb =
          ggml_view_3d(c_, blob, hc, hc, tokens, layout->streams * sizeof(float),
                       layout->tail * sizeof(float), tail + (layout->streams * sizeof(float)));
      Node(normed, id);
      Node(post, id);
      const bool placed_carries = std::ranges::any_of(placement_.offsets, [&](const auto& p) {
        return p.first == n.out[1] || p.first == n.out[2];
      });
      if (!placed_carries && DirectHcPreCarries(p_, n)) {
        Node(comb, id);
        set(0, normed);
        set(1, post);
        set(2, comb);
        return {};
      }
      ggml_tensor* post_packed = ggml_cont(c_, post);
      Node(post_packed, id);
      Node(comb, id);
      ggml_tensor* comb_packed = ggml_cont(c_, comb);
      Node(comb_packed, id);
      set(0, normed);
      set(1, post_packed);
      set(2, comb_packed);
      return {};
    }
    case FusedKind::kSinkhornHcInit:
    case FusedKind::kSinkhornHcPostPre: {
      const bool has_post = n.key.fused == FusedKind::kSinkhornHcPostPre;
      const bool shifted = !has_post && n.nsrc == 6;
      const auto p = n.Params<ir::SinkhornPreParams>();
      ggml_tensor* x_t = has_post ? src(1) : src(0);
      const auto width = x_t->ne[0];
      const auto hc = static_cast<std::int64_t>(p.streams);
      const auto tokens = x_t->ne[2];
      const std::size_t normed_ir_idx = has_post ? 1 : 0;
      const bool dual_normed = p.dual_normed && n.nout == (has_post ? 5U : 4U);
      const bool f16_normed = !dual_normed && n.nout > normed_ir_idx &&
                              p_.tensor(n.out[normed_ir_idx]).format.encoding == Encoding::kF16;
      std::uint32_t norm_mode = 0U;
      if (dual_normed) {
        norm_mode = 2U;
      } else if (f16_normed) {
        norm_mode = 1U;
      }
      const bool bf16_h_out = has_post && sinkhorn_bf16_h_out_.contains(id.v);
      const std::uint32_t mxfp8_normed =
          sinkhorn_mxfp8_normed_.contains(id.v) ? sinkhorn_mxfp8_normed_.at(id.v) : 0U;
      const auto layout = SinkhornCorridorShape(
          static_cast<std::uint64_t>(width), p.streams, static_cast<std::uint64_t>(tokens),
          has_post, f16_normed, dual_normed, bf16_h_out, mxfp8_normed, shifted);
      if (!layout) return Refused("Sinkhorn corridor physical extents overflow");
      const SinkhornCorridorParams cp{.rms_eps = p.eps,
                                      .hc_eps = p.hc_eps,
                                      .streams = p.streams,
                                      .iterations = p.iterations,
                                      .has_post = has_post ? 1U : 0U,
                                      .f16_normed = norm_mode,
                                      .bf16_h_out = bf16_h_out ? 1U : 0U,
                                      .mxfp8_normed = mxfp8_normed};
      ggml_tensor* y_add = (has_post && n.nsrc > 8 && n.src[8].valid()) ? src(8) : nullptr;
      ggml_tensor* blob =
          shifted    ? SinkhornCorridorInit(c_, src(0), src(1), src(2), src(3), src(4), cp, src(5))
          : has_post ? SinkhornCorridorPostCompact(c_, src(0), src(1), src(2), src(3), src(4),
                                                   src(5), src(6), src(7), cp, y_add)
                     : SinkhornCorridorInitCompact(c_, src(0), src(1), src(2), src(3), src(4), cp);
      if (!blob) return Refused("Sinkhorn corridor descriptors");
      Node(blob, id);
      placed_root_[n.out[0].v] = blob;
      std::size_t out_idx = 0;
      if (has_post) {
        ggml_tensor* h_out =
            TypedView3D(c_, blob, bf16_h_out ? GGML_TYPE_BF16 : GGML_TYPE_F32, width, hc, tokens,
                        static_cast<std::size_t>(layout->h_off));
        if (bf16_h_out) bf16_hc_residuals_.insert(h_out);
        Node(h_out, id);
        set(out_idx++, h_out);
      }
      const auto make_mxfp8_view = [&]() {
        const mxfp8::RowsLayout mxfp8_rows{.k = static_cast<std::uint64_t>(width),
                                           .rows = static_cast<std::uint64_t>(tokens)};
        ggml_tensor* normed_mxfp8 =
            TypedView(c_, blob, GGML_TYPE_I8, static_cast<std::int64_t>(mxfp8_rows.bytes()), 1,
                      static_cast<std::size_t>(layout->normed_mxfp8_off));
        Node(normed_mxfp8, id);
        return normed_mxfp8;
      };
      if (mxfp8_normed == 1U) {
        set(out_idx++, make_mxfp8_view());
      } else {
        ggml_tensor* normed = TypedView(c_, blob, f16_normed ? GGML_TYPE_F16 : GGML_TYPE_F32, width,
                                        tokens, static_cast<std::size_t>(layout->normed_off));
        Node(normed, id);
        set(out_idx++, normed);
        if (mxfp8_normed == 2U) {
          mxfp8_view_[n.out[normed_ir_idx].v] = make_mxfp8_view();
        }
      }
      ggml_tensor* post = TypedView(c_, blob, GGML_TYPE_F32, hc, tokens,
                                    static_cast<std::size_t>(layout->post_off));
      ggml_tensor* comb = TypedView3D(c_, blob, GGML_TYPE_F32, hc, hc, tokens,
                                      static_cast<std::size_t>(layout->comb_off));
      Node(post, id);
      Node(comb, id);
      set(out_idx++, post);
      set(out_idx++, comb);
      if (shifted) {
        auto* next = TypedView(c_, blob, GGML_TYPE_F32, hc, tokens,
                               static_cast<std::size_t>(layout->next_pre_off));
        Node(next, id);
        set(out_idx++, next);
      }
      if (dual_normed) {
        if (mxfp8_normed == 3U) {
          set(out_idx++, make_mxfp8_view());
        } else {
          ggml_tensor* normed_f16 = TypedView(c_, blob, GGML_TYPE_F16, width, tokens,
                                              static_cast<std::size_t>(layout->normed_f16_off));
          Node(normed_f16, id);
          set(out_idx++, normed_f16);
          if (mxfp8_normed == 4U) {
            mxfp8_view_[n.out[n.nout - 1U].v] = make_mxfp8_view();
          }
        }
      }
      return {};
    }
    case FusedKind::kHcNormPost: {
      const auto p = n.Params<ir::HcNormPostParams>();
      ggml_tensor* post = ggml_dsv4_hc_post(c_, src(0), src(1), src(2), src(3));
      ggml_tensor* flat = ggml_reshape_2d(c_, post, post->ne[0] * post->ne[1], post->ne[2]);
      ggml_tensor* norm = Dsv4HcNormF16(c_, flat, p.eps, GGML_TYPE_F32);
      Node(post, id);
      Node(flat, id);
      Node(norm, id);
      set(0, post);
      set(1, norm);
      return {};
    }
    case FusedKind::kHcPrep: {
      const auto p = n.Params<ir::HcNormPostParams>();
      const ir::TensorDesc& xd = desc(0);
      const auto width = static_cast<std::int64_t>(xd.ne(0));
      const auto hc = static_cast<std::int64_t>(xd.ne(1));
      const auto nt = static_cast<std::int64_t>(xd.ne(2));
      ggml_tensor* out = src(3) != nullptr ? ggml_reshape_2d(c_, src(3), width, nt) : nullptr;
      if (out != nullptr) Node(out, id);
      const bool has_inject = n.src[2].valid();
      const bool xn_f16 = p_.tensor(n.out[0]).format.encoding == Encoding::kF16;
      ggml_tensor* blob = nullptr;
      if (has_inject && desc(2).format.encoding == Encoding::kAffine &&
          !desc(2).format.params.fractional_offset && !desc(2).format.params.signed_codes) {
        const auto& fmt = desc(2).format;
        HcInjectSpec spec{};
        spec.kind = HcInjectKind::kAffine;
        spec.codes = Part(n.src[2], format::PartRole::kCodes);
        spec.scales = Part(n.src[2], format::PartRole::kBlockScales);
        spec.aux = Part(
            n.src[2], fmt.params.zero_point ? format::PartRole::kZeros : format::PartRole::kBiases);
        spec.bits = fmt.params.bits;
        spec.group = static_cast<std::uint16_t>(fmt.params.group);
        spec.scale_elem = fmt.params.scale == format::AffineScale::kF32
                              ? 3
                              : (fmt.params.scale == format::AffineScale::kBF16 ? 2 : 1);
        spec.zero_point = fmt.params.zero_point;
        blob = HcPrepQuantized(c_, src(0), src(1), spec, out, src(4), p.eps, xn_f16);
      } else if (has_inject && desc(2).format.encoding == Encoding::kMxfp8) {
        const auto& fmt = desc(2).format;
        HcInjectSpec spec{};
        spec.kind = fmt.layout == format::Layout::kScaleAtoms ? HcInjectKind::kMxfp8Atoms
                                                              : HcInjectKind::kMxfp8Split;
        spec.codes = Part(n.src[2], format::PartRole::kCodes);
        spec.scales = Part(n.src[2], format::PartRole::kBlockScales);
        blob = HcPrepQuantized(c_, src(0), src(1), spec, out, src(4), p.eps, xn_f16);
      } else {
        blob = HcPrep(c_, src(0), src(1), src(2), out, src(4), p.eps, xn_f16);
      }
      if (!blob) return Refused("HC preparation exceeds signed storage bounds");
      Node(blob, id);
      const HcPrepLayout layout{
          .width = width, .hc = hc, .t = nt, .combine = out != nullptr, .inject = has_inject};
      ggml_tensor* xn = TypedView(c_, blob, xn_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16, width * hc, nt,
                                  layout.normed());
      Node(xn, id);
      set(0, xn);
      placed_root_[n.out[0].v] = blob;
      std::size_t k = 1;
      if (has_inject) {
        ggml_tensor* logits = TypedView(c_, blob, GGML_TYPE_F32, hc, nt, layout.logits());
        Node(logits, id);
        set(k++, logits);
      }
      if (out != nullptr) {
        ggml_tensor* streams =
            TypedView(c_, blob, GGML_TYPE_F32, width * hc, nt, HcPrepLayout::streams());
        ggml_tensor* res = ggml_reshape_3d(c_, streams, width, hc, nt);
        Node(streams, id);
        Node(res, id);
        set(k++, res);
      }
      return {};
    }
    case FusedKind::kScaledUnary: {
      const auto p = n.Params<ir::ScaledUnaryParams>();
      const ggml_type out_type =
          p_.tensor(n.out[0]).format.encoding == Encoding::kF16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
      ggml_tensor* t = ScaledSiluBf16(c_, src(0), p.scale, out_type);
      if (!t) return Refused("scaled SiLU shape or scale exceeds native bounds");
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kHcFold: {
      const auto p = n.Params<ir::HcFoldParams>();
      if (n.nsrc == 3) {
        ggml_tensor* t = HcMix(c_, src(0), src(1), src(2), p.eps);
        if (!t) return Refused("HC norm fold exceeds native storage bounds");
        Node(t, id);
        set(0, t);
        return {};
      }
      const auto hc = static_cast<std::int64_t>(p.streams);
      const ir::TensorDesc& od = p_.tensor(n.out[0]);
      const auto width = static_cast<std::int64_t>(od.ne(0));
      const auto nt = static_cast<std::int64_t>(od.ne(1));
      if (!p.prepared && !p.rounded) {
        ggml_tensor* t = HcMixBf16(c_, src(0), src(1), hc);
        if (!t) return Refused("HC fold exceeds native parameter or storage bounds");
        Node(t, id);
        set(0, t);
        return {};
      }
      const bool write_f32 =
          std::ranges::contains(p_.outputs(), n.out[0]) ||
          std::ranges::contains(p_.keep(), n.out[0]) ||
          std::ranges::any_of(readers_.at(n.out[0].v), [&](NodeId r) { return needed_.at(r.v); });
      ggml_tensor* both = HcMixBf16(c_, src(0), src(1), hc, p.prepared, p.rounded, write_f32);
      if (!both) return Refused("prepared HC fold exceeds native storage bounds");
      Node(both, id);
      const HcMixLayout mix{.width = width, .t = nt, .mxfp8 = p.prepared, .bf16 = p.rounded};
      ggml_tensor* mixed = TypedView(c_, both, GGML_TYPE_F32, width, nt, HcMixLayout::mixed());
      Node(mixed, id);
      set(0, mixed);
      placed_root_[n.out[0].v] = both;
      std::size_t out_idx = 1;
      if (p.prepared) {
        ggml_tensor* rows =
            TypedView(c_, both, GGML_TYPE_I8, static_cast<std::int64_t>(mix.quantized_bytes()), 1,
                      mix.quantized());
        Node(rows, id);
        set(out_idx++, rows);
      }
      if (p.rounded) {
        const ggml_type rounded_type =
            src(0)->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
        ggml_tensor* rounded = TypedView(c_, both, rounded_type, width, nt, mix.rounded());
        Node(rounded, id);
        set(out_idx++, rounded);
      }
      return {};
    }
    case FusedKind::kMatMulHcFold: {
      const auto p = n.Params<ir::HcFoldParams>();
      ggml_tensor* t = GemmBf16HcFold(c_, src(0), src(1), src(2),
                                      static_cast<std::int64_t>(p.streams), p.rounded);
      if (!t) return Refused("BF16 hc_up + hc_fold exceeds native bounds");
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kHcCombine: {
      const ir::TensorDesc& xd = desc(0);
      ggml_tensor* out = ggml_reshape_2d(c_, src(1), static_cast<std::int64_t>(xd.ne(0)),
                                         static_cast<std::int64_t>(xd.ne(2)));
      Node(out, id);
      ggml_tensor* t = HcCombine(c_, src(0), out, src(2));
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kPleMix: {
      const auto p = n.Params<ir::PleMixParams>();
      const std::size_t owners = n.nsrc - 8;
      std::array<ggml_tensor*, ir::kPleOwnersMax> histories{};
      if (owners == 0 || owners > histories.size()) return Refused("a PLE cohort of 1 to 4");
      for (std::size_t o = 0; o < owners; ++o) histories[o] = src(8 + o);
      ggml_tensor* blob = PleMix(c_, src(0), src(1), src(2), src(3), src(4), src(5), src(6),
                                 std::span(histories).first(owners), p.conv, p.dil, p.eps);
      if (!blob) return Refused("PLE mix exceeds native bounds");
      Node(blob, id);
      const ir::TensorDesc& rd = desc(0);
      const auto width = static_cast<std::int64_t>(rd.ne(0));
      const auto hc = static_cast<std::int64_t>(rd.ne(1));
      const auto nt = static_cast<std::int64_t>(rd.ne(2));
      ggml_tensor* flat =
          TypedView(c_, blob, GGML_TYPE_F32, width * hc, nt, PleMixLayout::residual());
      ggml_tensor* out = ggml_reshape_3d(c_, flat, width, hc, nt);
      Node(flat, id);
      Node(out, id);
      set(0, out);
      placed_root_[n.out[0].v] = blob;
      for (std::size_t o = 0; o < owners; ++o) stores_[histories[o]] = blob;
      return {};
    }
    case FusedKind::kHcNorm: {
      const auto p = n.Params<ir::NormParams>();
      ggml_tensor* t = HcNorm(
          c_, src(0), src(1), p.eps,
          p_.tensor(n.out[0]).format.encoding == Encoding::kBF16 ? GGML_TYPE_BF16 : GGML_TYPE_F32);
      if (!t) return Refused("HC norm exceeds native storage bounds");
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGdnConv: {
      const auto p = n.Params<ir::GdnConvParams>();
      ggml_tensor* t = GdnConv(c_, src(0), src(1), src(2), p.qk_channels, p.head, p.eps, p.scale);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGdnChunk: {
      const auto p = n.Params<ir::GdnChunkParams>();
      if (p.conv.head != 128 || p.conv.qk_channels % (2 * p.conv.head) != 0)
        return Refused("a prefill's convolution and recurrence over heads of 128");
      const ir::TensorDesc& g = desc(3);
      const std::int64_t d = p.conv.head;
      const auto hv = static_cast<std::int64_t>(g.ne(1));
      const auto nt = static_cast<std::int64_t>(g.ne(2));
      const bool out_bf16 = p_.tensor(n.out[0]).format.encoding == Encoding::kBF16;
      GdnChunkGate gate{};
      if (p.gate != 0) {
        gate = GdnChunkGate{
            .z = src(6), .w = src(7), .fn = p.gate, .eps = p.norm_eps, .out_bf16 = out_bf16};
      }
      ggml_tensor* result =
          GdnChunk(c_, src(0), src(1), src(2), src(3), src(4), src(5),
                   static_cast<std::int64_t>(p.conv.qk_channels / 2 / p.conv.head), p.grouped,
                   p.conv.eps, p.conv.scale, gate);
      Node(result, id);
      ggml_tensor* attn = nullptr;
      ggml_tensor* state = nullptr;
      if (out_bf16) {
        ggml_tensor* attn2d = TypedView(c_, result, GGML_TYPE_BF16, d, hv * nt, 0);
        attn = ggml_reshape_4d(c_, attn2d, d, hv, nt, 1);
        state = ggml_view_4d(c_, result, d, d, hv, 1, ggml_row_size(GGML_TYPE_F32, d),
                             ggml_row_size(GGML_TYPE_F32, d * d),
                             ggml_row_size(GGML_TYPE_F32, d * d * hv),
                             ggml_row_size(GGML_TYPE_BF16, d * hv * nt));
        Node(attn2d, id);
      } else {
        attn = ggml_view_4d(c_, result, d, hv, nt, 1, ggml_row_size(result->type, d),
                            ggml_row_size(result->type, d * hv),
                            ggml_row_size(result->type, d * hv * nt), 0);
        state = ggml_view_4d(c_, result, d, d, hv, 1, ggml_row_size(result->type, d),
                             ggml_row_size(result->type, d * d),
                             ggml_row_size(result->type, d * d * hv),
                             ggml_row_size(result->type, d * hv * nt));
      }
      Node(attn, id);
      Node(state, id);
      if (auto m = Matches(p_.tensor(n.out[0]), attn, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      if (auto m = Matches(p_.tensor(n.out[1]), state, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      set(0, attn);
      set(1, state);
      placed_root_[n.out[0].v] = result;
      return {};
    }
    case FusedKind::kGdnHistory: {
      const auto p = n.Params<ir::GdnHistoryParams>();
      ggml_tensor* t = GdnHistory(c_, src(0), p.taps, src(1));
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGdnStep: {
      const auto p = n.Params<ir::GdnStepParams>();
      const ir::TensorDesc& q = desc(0);
      const ir::TensorDesc& v = desc(2);
      const std::int64_t state_ne0 = desc(5).format.encoding == Encoding::kQ16_0
                                         ? kQ16_0BlockI16
                                         : static_cast<std::int64_t>(q.ne(0));
      ggml_tensor* state =
          ggml_reshape_4d(c_, src(5), state_ne0, static_cast<std::int64_t>(v.ne(0)),
                          static_cast<std::int64_t>(v.ne(1)), 1);
      Node(state, id);
      const std::string_view sel = Selected(id);
      const bool kda_fused = sel == kKdaFusedStepName || sel == kKdaFusedChunkName;
      ggml_tensor* t = kda_fused ? KdaFusedStep(c_, src(0), src(1), src(2), src(3), src(4), state,
                                                p.write, p.state_only)
                                 : GdnStep(c_, src(0), src(1), src(2), src(3), src(4), state,
                                           p.write, p.state_only, p.grouped);
      Node(t, id);
      set(0, t);
      if (p.write) {
        set(1, src(5));
        stores_[src(5)] = t;
      }
      return {};
    }
    case FusedKind::kGdnOwnersConv: {
      // Each owner's history is written in place (the per-owner chain's
      // store): it is the latest store into that leaf.
      const auto p = n.Params<ir::GdnOwnersConvParams>();
      const std::size_t owners = n.nsrc - 3;
      std::array<ggml_tensor*, ir::kGdnOwnersMax> histories{};
      if (owners == 0 || owners > histories.size()) return Refused("an owner cohort of 1 to 7");
      for (std::size_t o = 0; o < owners; ++o) histories[o] = src(3 + o);
      ggml_tensor* t =
          GdnOwnersConv(c_, src(0), src(1), std::span(histories).first(owners), p.conv.qk_channels,
                        p.conv.head, p.conv.eps, p.conv.scale, !p.read_only);
      if (!t) return Refused("an owner cohort's convolution beyond its node");
      Node(t, id);
      set(0, t);
      if (!p.read_only) {
        for (std::size_t o = 0; o < owners; ++o) stores_[histories[o]] = t;
      }
      return {};
    }
    case FusedKind::kMlaKvPrep: {
      const auto p = n.Params<ir::MlaKvPrepParams>();
      if (n.nsrc < 5 || (n.nsrc - 3) % 2 != 0) {
        return Refused("mla_kv_prep requires 1 to 4 owner (cache, store) pairs");
      }
      const std::size_t owners = (n.nsrc - 3) / 2;
      if (owners == 0 || owners > ir::kMlaKvPrepOwnersMax) {
        return Refused("mla_kv_prep supports 1 to 4 owners");
      }
      std::array<ggml_tensor*, 2 * ir::kMlaKvPrepOwnersMax> pairs{};
      for (std::size_t i = 0; i < 2 * owners; ++i) pairs[i] = src(3 + i);
      float corr_lo = 0.0f;
      float corr_hi = 0.0f;
      if (p.ext_factor > 0.0f && p.qk_rope_dim > 0 && p.original_context > 0) {
        const auto corr_dim = [&](float n_rot) {
          return (static_cast<float>(p.qk_rope_dim) *
                  std::log(static_cast<float>(p.original_context) /
                           (n_rot * 2.0f * 3.14159265358979323846f))) /
                 (2.0f * std::log(p.rope_base));
        };
        corr_lo = std::max(0.0f, std::floor(corr_dim(p.beta_fast)));
        corr_hi = std::min(static_cast<float>(p.qk_rope_dim - 1), std::ceil(corr_dim(p.beta_slow)));
      }
      ggml_tensor* t = MlaKvPrep(c_, src(0), src(1), src(2), std::span(pairs).first(2 * owners),
                                 p.eps, p.rope_base, p.rope_scale, p.ext_factor, p.attn_factor,
                                 corr_lo, corr_hi, p.rope_mode == ir::RopeMode::kNeox, p.nope,
                                 static_cast<std::int32_t>(p.qk_rope_dim));
      if (!t) return Refused("mla_kv_prep node creation failed");
      Node(t, id);
      set(0, t);
      for (std::size_t o = 0; o < owners; ++o) stores_[pairs[2 * o]] = t;
      return {};
    }
    case FusedKind::kIndexerSparseMask: {
      const auto p = n.Params<ir::IndexerSparseMaskParams>();
      if ((p.select_tail != 0 && n.nsrc != 4) || (p.select_tail == 0 && n.nsrc != 3)) {
        return Refused("indexer_sparse_mask operand count mismatch");
      }
      ggml_tensor* tail = p.select_tail != 0 ? src(3) : nullptr;
      ggml_tensor* t = IndexerSparseMask(
          c_, src(0), src(1), src(2), tail, static_cast<std::int32_t>(p.ratio),
          static_cast<std::int32_t>(p.read), static_cast<std::int32_t>(p.read_groups));
      if (!t) return Refused("indexer_sparse_mask node creation failed");
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGdnOwnersStep: {
      const auto p = n.Params<ir::GdnOwnersStepParams>();
      const std::size_t owners = n.nsrc - 4;
      std::array<ggml_tensor*, ir::kGdnOwnersMax> states{};
      if (owners == 0 || owners > states.size()) return Refused("an owner cohort of 1 to 7");
      for (std::size_t o = 0; o < owners; ++o) states[o] = src(4 + o);
      const bool kda = Selected(id) == kKdaOwnersStepName;
      ggml_tensor* t =
          kda ? KdaOwnersStep(c_, src(0), src(1), src(2), std::span(states).first(owners),
                              p.k_heads, p.grouped, !p.read_only)
              : GdnOwnersStep(c_, src(0), src(1), src(2), std::span(states).first(owners),
                              p.k_heads, p.grouped, !p.read_only);
      if (!t) return Refused("an owner cohort's recurrence beyond its node");
      Node(t, id);
      set(0, t);
      if (!p.read_only) {
        for (std::size_t o = 0; o < owners; ++o) stores_[states[o]] = t;
      }
      return {};
    }
    case FusedKind::kGdnOwnersCommitHist: {
      const auto p = n.Params<ir::GdnOwnersCommitHistParams>();
      const std::size_t owners = p.owners;
      if (owners == 0 || owners > ir::kGdnOwnersCommitHistMax || n.nsrc != 1 + (2 * owners)) {
        return Refused("gdn_owners_commit_hist expects 1 to 5 owners");
      }
      std::array<ggml_tensor*, 2 * ir::kGdnOwnersCommitHistMax> pairs{};
      for (std::size_t i = 0; i < 2 * owners; ++i) pairs[i] = src(1 + i);
      ggml_tensor* t = GdnOwnersCommitHist(c_, src(0), std::span(pairs).first(2 * owners),
                                           p.max_rows, p.first_owner, p.taps);
      if (!t) return Refused("gdn_owners_commit_hist node creation failed");
      Node(t, id);
      set(0, t);
      for (std::size_t o = 0; o < owners; ++o) stores_[pairs[2 * o]] = t;
      return {};
    }
    case FusedKind::kGdnOwnersCommitStep: {
      const auto p = n.Params<ir::GdnOwnersCommitStepParams>();
      const std::size_t owners = p.owners;
      if (owners == 0 || owners > ir::kGdnOwnersCommitStepMax || n.nsrc != 1 + (4 * owners)) {
        return Refused("gdn_owners_commit_step expects 1 to 4 owners");
      }
      std::array<ggml_tensor*, 4 * ir::kGdnOwnersCommitStepMax> quads{};
      for (std::size_t i = 0; i < 4 * owners; ++i) quads[i] = src(1 + i);
      const bool kda = Selected(id) == kKdaOwnersCommitStepName;
      ggml_tensor* t = kda ? KdaOwnersCommitStep(c_, src(0), std::span(quads).first(4 * owners),
                                                 p.k_heads, p.max_rows, p.first_owner, p.grouped)
                           : GdnOwnersCommitStep(c_, src(0), std::span(quads).first(4 * owners),
                                                 p.k_heads, p.max_rows, p.first_owner, p.grouped);
      if (!t) return Refused("owners_commit_step node creation failed");
      Node(t, id);
      set(0, t);
      for (std::size_t o = 0; o < owners; ++o) stores_[quads[4 * o]] = t;
      return {};
    }
    case FusedKind::kGdnGates:
    case FusedKind::kGdnGateProducts: {
      const bool products = n.key == ir::Fused(FusedKind::kGdnGateProducts);
      ggml_tensor* gates = products ? GdnGateProducts(c_, src(0), src(1), src(2), src(3), src(4))
                                    : GdnGates(c_, src(0), src(1), src(2), src(3));
      if (gates == nullptr) return Refused("the GDN gates' operands");
      Node(gates, id);
      const ir::TensorDesc& a = desc(0);
      const auto hv = static_cast<std::int64_t>(products ? desc(1).ne(1) : a.ne(0));
      const auto nt = static_cast<std::int64_t>(a.ne(1));
      const std::size_t row = ggml_row_size(GGML_TYPE_F32, hv);
      const std::size_t plane = row * static_cast<std::size_t>(nt);
      ggml_tensor* gate = ggml_view_4d(c_, gates, 1, hv, nt, 1, sizeof(float), row, plane, 0);
      ggml_tensor* beta = ggml_view_4d(c_, gates, 1, hv, nt, 1, sizeof(float), row, plane, plane);
      Node(gate, id);
      Node(beta, id);
      set(0, gate);
      set(1, beta);
      placed_root_[n.out[0].v] = gates;
      return {};
    }
    case FusedKind::kSsmScan: {
      const auto p = n.Params<ir::SsmScanParams>();
      ggml_tensor* result = SsmScan(c_, src(0), src(1), src(2), src(3), src(4), src(5), p.mul_a);
      Node(result, id);
      const ir::TensorDesc& v = desc(2);
      const auto sv = static_cast<std::int64_t>(v.ne(0));
      const auto hv = static_cast<std::int64_t>(v.ne(1));
      const auto nt = static_cast<std::int64_t>(v.ne(2));
      const auto b = static_cast<std::int64_t>(v.ne(3));
      const auto sk = static_cast<std::int64_t>(desc(0).ne(0));
      ggml_tensor* attn = ggml_view_4d(c_, result, sv, hv, nt, b, ggml_row_size(result->type, sv),
                                       ggml_row_size(result->type, sv * hv),
                                       ggml_row_size(result->type, sv * hv * nt), 0);
      ggml_tensor* state = ggml_view_4d(c_, result, sk, sv, hv, b, ggml_row_size(result->type, sk),
                                        ggml_row_size(result->type, sk * sv),
                                        ggml_row_size(result->type, sk * sv * hv),
                                        ggml_row_size(result->type, sv * hv * nt * b));
      Node(attn, id);
      Node(state, id);
      if (auto m = Matches(p_.tensor(n.out[0]), attn, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      if (auto m = Matches(p_.tensor(n.out[1]), state, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      made_.at(n.out[0].v) = attn;
      made_.at(n.out[1].v) = state;
      placed_root_[n.out[0].v] = result;
      return {};
    }
    case FusedKind::kSsmDt: {
      const auto p = n.Params<ir::SsmDtParams>();
      ggml_tensor* t = SsmDt(c_, src(0), src(1), p.has_clamp, p.dt_min, p.dt_max);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kSsmGateNorm: {
      const auto p = n.Params<ir::SsmGateNormParams>();
      const ggml_type out_type = p_.tensor(n.out[0]).format.encoding == format::Encoding::kBF16
                                     ? GGML_TYPE_BF16
                                     : GGML_TYPE_F32;
      ggml_tensor* t = SsmGateNorm(c_, src(0), src(1), src(2), static_cast<std::int64_t>(p.groups),
                                   p.eps, out_type);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kSsmChunk: {
      const auto p = n.Params<ir::SsmChunkParams>();
      ggml_tensor* bias = p.has_bias ? src(7) : nullptr;
      ggml_tensor* a_head = p.fused_dt ? src(8) : nullptr;
      ggml_tensor* result =
          SsmChunk(c_, src(0), src(1), src(2), src(3), src(4), src(5), src(6), bias, a_head,
                   static_cast<std::int64_t>(p.heads), static_cast<std::int64_t>(p.head_dim),
                   static_cast<std::int64_t>(p.state_size), static_cast<std::int64_t>(p.groups),
                   p.fused_dt, p.has_dt_clamp, p.dt_min, p.dt_max);
      Node(result, id);
      const auto sv = static_cast<std::int64_t>(p.head_dim);
      const auto hv = static_cast<std::int64_t>(p.heads);
      const auto sk = static_cast<std::int64_t>(p.state_size);
      const auto nt = static_cast<std::int64_t>(desc(0).ne(1));
      ggml_tensor* attn = ggml_view_4d(c_, result, sv, hv, nt, 1, ggml_row_size(result->type, sv),
                                       ggml_row_size(result->type, sv * hv),
                                       ggml_row_size(result->type, sv * hv * nt), 0);
      ggml_tensor* state = ggml_view_4d(c_, result, sk, sv, hv, 1, ggml_row_size(result->type, sk),
                                        ggml_row_size(result->type, sk * sv),
                                        ggml_row_size(result->type, sk * sv * hv),
                                        ggml_row_size(result->type, sv * hv * nt));
      Node(attn, id);
      Node(state, id);
      if (auto m = Matches(p_.tensor(n.out[0]), attn, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      if (auto m = Matches(p_.tensor(n.out[1]), state, ir::OpKeyName(n.key)); !m)
        return std::unexpected(m.error());
      set(0, attn);
      set(1, state);
      placed_root_[n.out[0].v] = result;
      return {};
    }
    case FusedKind::kSsmOwnersConv: {
      const auto p = n.Params<ir::SsmOwnersConvParams>();
      const std::size_t owners = p.owners;
      std::array<ggml_tensor*, ir::kSsmOwnersMax> histories{};
      if (owners == 0 || owners > histories.size() || n.nsrc != 4 + owners)
        return Refused("an SSM owner cohort of 1 to 5");
      for (std::size_t o = 0; o < owners; ++o) histories[o] = src(4 + o);
      ggml_tensor* bias = p.has_bias ? src(3) : nullptr;
      ggml_tensor* t = SsmOwnersConv(c_, src(0), src(1), bias, std::span(histories).first(owners));
      if (!t) return Refused("an SSM owner cohort's conv beyond its node");
      Node(t, id);
      set(0, t);
      for (std::size_t o = 0; o < owners; ++o) stores_[histories[o]] = t;
      return {};
    }
    case FusedKind::kSsmOwnersScan: {
      const auto p = n.Params<ir::SsmOwnersScanParams>();
      const std::size_t owners = p.owners;
      std::array<ggml_tensor*, ir::kSsmOwnersMax> states{};
      if (owners == 0 || owners > states.size() || n.nsrc != 6 + owners)
        return Refused("an SSM owner cohort of 1 to 5");
      for (std::size_t o = 0; o < owners; ++o) states[o] = src(6 + o);
      ggml_tensor* a_head = p.fused_dt ? src(5) : nullptr;
      ggml_tensor* t = SsmOwnersScan(
          c_, src(0), src(1), src(2), src(3), a_head, std::span(states).first(owners),
          static_cast<std::int64_t>(p.heads), static_cast<std::int64_t>(p.head_dim),
          static_cast<std::int64_t>(p.state_size), static_cast<std::int64_t>(p.groups), p.fused_dt,
          p.has_dt_clamp, p.dt_min, p.dt_max);
      if (!t) return Refused("an SSM owner cohort's scan beyond its node");
      Node(t, id);
      set(0, t);
      for (std::size_t o = 0; o < owners; ++o) stores_[states[o]] = t;
      return {};
    }
    case FusedKind::kNormGate: {
      const auto p = n.Params<ir::NormGateParams>();
      const ir::TensorDesc& o = desc(0);
      const auto d = static_cast<std::int64_t>(o.ne(0));
      const auto heads = static_cast<std::int64_t>(o.ne(1));
      const auto nt = static_cast<std::int64_t>(o.ne(2));
      ggml_tensor* z = ggml_reshape_2d(c_, src(2), d * heads, nt);
      Node(z, id);
      // Folded into the preparation that reads it: MXFP8 rows.
      NodeId into{};
      for (const auto& [prepare, producer] : folded_) {
        if (producer == id) into = NodeId{prepare};
      }
      const format::Encoding out_enc = p_.tensor(n.out[0]).format.encoding;
      ggml_type out_type = GGML_TYPE_F32;
      if (out_enc == format::Encoding::kBF16) {
        out_type = GGML_TYPE_BF16;
      } else if (out_enc == format::Encoding::kF16) {
        out_type = GGML_TYPE_F16;
      }
      const ggml_type type =
          (into.valid() || norm_gate_mxfp8_.contains(id.v)) ? GGML_TYPE_I8 : out_type;
      ggml_tensor* t =
          GdnNormGate(c_, src(0), src(1), z, p.eps, type, static_cast<std::int32_t>(p.gate));
      Node(t, id);
      set(0, t);
      if (into.valid()) made_.at(p_.node(into).out[0].v) = t;
      return {};
    }
    case FusedKind::kKdaDecayGate: {
      const auto p = n.Params<ir::KdaDecayGateParams>();
      ggml_tensor* t = KdaDecayGate(c_, src(0), src(1), src(2), p.out_scale, p.a_scale);
      if (!t) return Refused("KDA decay gate operands or extents exceed native bounds");
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kHeadGate: {
      const auto p = n.Params<ir::HeadGateParams>();
      ggml_tensor* t = QsaGateQuantize(c_, src(0), src(1), p.head);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kRmsNormMulRope: {
      const auto p = n.Params<ir::NormRopeParams>();
      if (Selected(id) == kDsv4QHeadName) {
        const auto& r = p.rope;
        const bool f16_q =
            src(0)->ne[2] >= 64 &&
            Dsv4QHeadLegacy(static_cast<std::uint64_t>(src(0)->ne[0]),
                            static_cast<std::uint64_t>(src(0)->ne[1]),
                            static_cast<std::uint64_t>(src(0)->ne[2]),
                            {.eps = p.eps,
                             .original_context = static_cast<std::int32_t>(r.original_context),
                             .base = r.base,
                             .scale = r.scale,
                             .extension = r.ext_factor,
                             .attention = r.attn_factor,
                             .beta_fast = r.beta_fast,
                             .beta_slow = r.beta_slow,
                             .dims = r.dims,
                             .offset = r.offset}) &&
            !readers_.at(n.out[0].v).empty() &&
            std::ranges::all_of(readers_.at(n.out[0].v), [&](NodeId v_id) {
              const ir::Node& v = p_.node(v_id);
              return v.key == ir::Primitive(Op::kView) && !readers_.at(v.out[0].v).empty() &&
                     std::ranges::all_of(readers_.at(v.out[0].v), [&](NodeId perm_id) {
                       const ir::Node& perm = p_.node(perm_id);
                       return perm.key == ir::Primitive(Op::kPermute) &&
                              !readers_.at(perm.out[0].v).empty() &&
                              std::ranges::all_of(readers_.at(perm.out[0].v), [&](NodeId attn_id) {
                                const ir::Node& attn = p_.node(attn_id);
                                if (attn.key == ir::Fused(FusedKind::kStateBankAttention)) {
                                  return attn.src[0] == perm.out[0];
                                }
                                if (attn.key == ir::Primitive(Op::kAttention)) {
                                  return attn.src[0] == perm.out[0] &&
                                         p_.tensor(attn.src[1]).format.encoding == Encoding::kF16 &&
                                         p_.tensor(attn.src[2]).format.encoding == Encoding::kF16;
                                }
                                return false;
                              });
                     });
            });
        ggml_tensor* out =
            Dsv4QHead(c_, src(0), src(1),
                      {.eps = p.eps,
                       .original_context = static_cast<std::int32_t>(r.original_context),
                       .base = r.base,
                       .scale = r.scale,
                       .extension = r.ext_factor,
                       .attention = r.attn_factor,
                       .beta_fast = r.beta_fast,
                       .beta_slow = r.beta_slow,
                       .dims = r.dims,
                       .offset = r.offset},
                      f16_q ? GGML_TYPE_F16 : GGML_TYPE_F32);
        if (f16_q) f16_queries_.insert(out);
        Node(out, id);
        set(0, out);
        return {};
      }
      // llmp.qsa.prep: the heads of x's root at x's stride.
      ggml_tensor* x = src(0);
      ggml_tensor* root = x->view_src != nullptr ? x->view_src : x;
      const ir::TensorDesc& xd = desc(0);
      const auto d = static_cast<std::int64_t>(xd.ne(0));
      const auto heads = static_cast<std::int64_t>(xd.ne(1));
      const auto stride = static_cast<std::int64_t>(xd.nb.at(1) / sizeof(float));
      if (xd.view_offset != 0) return Refused("a head prep of a view past its root's start");
      // The source may be packed heads [d, heads, tokens], or a strided
      // head view over a wider product. QsaPrep consumes 2D token rows:
      // neither a 3D parent's head count nor its padded row count is t.
      if (auto matched = Matches(xd, x, "a head prep's logical head view"); !matched)
        return std::unexpected(matched.error());
      const auto rows = static_cast<std::int64_t>(xd.ne(2));
      const std::size_t pitch = x->nb[2];
      std::size_t head_span = 0;
      std::size_t head_bytes = 0;
      std::size_t view_bytes = 0;
      if (x->type != GGML_TYPE_F32 || root->type != GGML_TYPE_F32 || rows <= 0 || heads <= 0 ||
          d <= 0 || x->view_offs != 0 || x->nb[0] != sizeof(float) ||
          x->nb[1] % sizeof(float) != 0 || pitch == 0 || pitch % sizeof(float) != 0 ||
          (rows > 1 && pitch != xd.nb[2]) || !ggml_is_contiguous(root) ||
          __builtin_mul_overflow(static_cast<std::size_t>(heads - 1), x->nb[1], &head_span) ||
          __builtin_mul_overflow(static_cast<std::size_t>(d), sizeof(float), &head_bytes) ||
          __builtin_add_overflow(head_span, head_bytes, &head_span) || head_span > pitch ||
          __builtin_mul_overflow(static_cast<std::size_t>(rows), pitch, &view_bytes) ||
          view_bytes > ggml_nbytes(root) ||
          std::cmp_greater(pitch / sizeof(float), std::numeric_limits<std::int64_t>::max()))
        return Refused("a head prep needs authenticated token strides within its owning root");
      const auto row_values = static_cast<std::int64_t>(pitch / sizeof(float));
      if (root->ne[0] != row_values || root->ne[1] != rows || root->ne[2] != 1 ||
          root->ne[3] != 1 || root->nb[1] != pitch) {
        root = ggml_view_2d(c_, root, row_values, rows, pitch, 0);
        Node(root, id);
      }
      const float theta = std::pow(p.rope.base, -2.0F / static_cast<float>(p.rope.dims));
      // Each pair turns by its IMROPE section's positions (a step's rotary
      // positions, which media rows make differ by section).
      const auto sections = PackedSections(p.rope.sections);
      if (!sections) return Refused("IMROPE sections past a byte each");
      ggml_tensor* t = nullptr;
      if (Selected(id) == kQsaPrepStreamingName) {
        if (stride <= 0 || stride > INT32_MAX) return Refused("QSA head stride exceeds I32");
        t = QsaPrepStreaming(c_, root, src(1), src(2), d, heads,
                             {.eps = p.eps,
                              .theta_scale = theta,
                              .frequency_scale = p.rope.scale,
                              .attention = p.rope.attn_factor,
                              .dims = p.rope.dims,
                              .offset = p.rope.offset,
                              .step = static_cast<std::uint32_t>(stride),
                              .sections = *sections});
      } else {
        t = QsaPrep(c_, root, src(1), src(2), d, heads, stride, p.eps, theta, *sections);
      }
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kMeanPoolNormRopeStore: {
      const auto p = n.Params<ir::BlockPoolParams>();
      ggml_tensor* blocks = src(1);
      ggml_tensor* block_positions = src(3);
      const bool block_positions_windowed = step_window_block_positions_.contains(n.src[3].v);
      ggml_tensor* positions = SegmentPositions(n, 5, id);
      ggml_tensor* raw_leaf = made_.at(p_.root(n.src[0]).v);
      ggml_tensor* raw = StoredInto(raw_leaf);
      if (raw == nullptr) return Refused("a block pool before its raw keys' store");
      const auto sections = PackedSections(p.rope.sections);
      if (!sections) return Refused("IMROPE sections past a byte each");
      const float theta = std::pow(p.rope.base, -2.0F / static_cast<float>(p.rope.dims));
      ggml_tensor* t = Selected(id) == kQsaPoolStreamingName
                           ? QsaPoolStreaming(c_, raw, blocks, src(2), positions, block_positions,
                                              {.eps = p.eps,
                                               .theta_scale = theta,
                                               .frequency_scale = p.rope.scale,
                                               .attention = p.rope.attn_factor,
                                               .dims = p.rope.dims,
                                               .offset = p.rope.offset,
                                               .step = p.ratio,
                                               .sections = *sections},
                                              block_positions_windowed)
                           : QsaPool(c_, raw, blocks, src(2), positions, block_positions, p.ratio,
                                     p.eps, theta, *sections, block_positions_windowed);
      Node(t, id);
      // Its I32 [1] result is an ordering token (llmp.qsa.topk reads it),
      // never written, apart from every operand: past the positions' bytes
      // in their place (WrittenBytes), which every later reader keeps.
      const ir::TensorId held = p_.root(n.src[5]);
      Inside(t, held, Round(planner::RootBytes(p_.tensor(held)).value_or(0), 256));
      set(0, blocks);
      pools_[blocks] = t;
      stores_.erase(blocks);
      return {};
    }
    case FusedKind::kBlockSparseAttention: {
      const auto p = n.Params<ir::BlockSparseAttnParams>();
      ggml_tensor* blocks = made_.at(p_.root(n.src[4]).v);
      const auto pool = pools_.find(blocks);
      ggml_tensor* k = StoredInto(made_.at(p_.root(n.src[1]).v));
      ggml_tensor* v = StoredInto(made_.at(p_.root(n.src[2]).v));
      ggml_tensor* update = pool == pools_.end() ? StoredInto(blocks) : pool->second;
      if (update == nullptr || k == nullptr || v == nullptr) {
        return Refused("a selection before its block keys' update or its caches' stores");
      }
      const auto n_blocks = static_cast<std::int64_t>(desc(4).ne(1));
      // CheckQsaInputs authenticated the latest write and these owner's
      // positions. The real update descriptor supplies the ordering edge.
      ggml_tensor* positions = pool == pools_.end() ? SegmentPositions(n, 8, id) : update->src[3];
      ggml_tensor* top = QsaTopK(c_, src(3), blocks, positions, update, n_blocks, p.width, p.ratio);
      ggml_tensor* t = QsaAttn(c_, src(0), k, v, top, p.attn.scale);
      Node(top, id);
      Node(t, id);
      set(0, t);
      Inside(top, n.out[0], Round(ggml_nbytes(t), 256));
      return {};
    }
    case FusedKind::kMoeRouter: {
      const auto p = n.Params<ir::RouteParams>();
      const auto nt = static_cast<std::int64_t>(desc(0).ne(1));
      const auto used = static_cast<std::int64_t>(p.used);
      ggml_tensor* routed = MoeRouter(c_, src(0), src(1), src(2), used);
      Node(routed, id);
      const MoeRouterLayout layout{.used = used, .t = nt};
      ggml_tensor* ids = TypedView(c_, routed, GGML_TYPE_I32, used, nt, MoeRouterLayout::ids());
      ggml_tensor* w = TypedView(c_, routed, GGML_TYPE_F32, used, nt, layout.weights());
      ggml_tensor* gate = TypedView(c_, routed, GGML_TYPE_F32, 1, nt, layout.gate());
      for (ggml_tensor* t : {ids, w, gate}) Node(t, id);
      set(0, ids);
      set(1, w);
      set(2, gate);
      placed_root_[n.out[0].v] = routed;
      return {};
    }
    case FusedKind::kMoeGlu: {
      const bool relu2 = n.Params<ir::GluParams>().kind == ir::GluKind::kRelu2;
      const ggml_type out_type = p_.tensor(n.out[0]).format.encoding == format::Encoding::kBF16
                                     ? GGML_TYPE_BF16
                                     : GGML_TYPE_F32;
      ggml_tensor* t = MoeGlu(c_, src(0), src(1), src(2), src(3), src(4), relu2, out_type);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kMoeCombine: {
      if (Selected(id) == kDsv4CombineName) {
        ggml_tensor* w_down = src(2);
        if (w_down->ne[0] == src(0)->ne[1] && w_down->ne[2] == 1) {
          w_down = ggml_reshape_3d(c_, w_down, 1, w_down->ne[0], w_down->ne[1]);
          Node(w_down, id);
        }
        const bool has_hc_norm_post =
            readers_.at(n.out[0].v).size() == 1 && !std::ranges::contains(p_.outputs(), n.out[0]) &&
            !std::ranges::contains(p_.keep(), n.out[0]) && [&] {
              const NodeId r_id = readers_.at(n.out[0].v).front();
              const ir::Node& reader = p_.node(r_id);
              if (reader.key != ir::Fused(FusedKind::kHcNormPost) || reader.nsrc < 1 ||
                  reader.src[0] != n.out[0])
                return false;
              const auto& post_out = p_.tensor(reader.out[0]);
              const auto& norm_out = p_.tensor(reader.out[1]);
              return Dsv4HcPostExpertsFits(
                  post_out.ne(0), static_cast<std::uint32_t>(p_.tensor(n.src[0]).ne(1)),
                  reader.Params<ir::HcNormPostParams>().streams, post_out.ne(2),
                  norm_out.format.encoding == Encoding::kF16 ||
                      norm_out.format.encoding == Encoding::kF32);
            }();
        if (has_hc_norm_post && src(0)->ne[2] > kVecQTokens &&
            (device_.hc_post_experts || (in_.token && in_.token->shape.stage == 0)) &&
            Dsv4WeightedReduceFits(src(0), w_down)) {
          ggml_tensor* reduce = Dsv4OrderedReduce(c_, src(0), w_down);
          Node(reduce, id);
          ggml_tensor* add = ggml_add(c_, reduce, src(3));
          Node(add, id);
          elided_.emplace_back(reduce, add);
          set(0, add);
          return {};
        }
        auto* t = CombineSelectedWeights(c_, src(0), src(2), src(3));
        Node(t, id);
        set(0, t);
        return {};
      }
      const ir::TensorDesc& w = desc(2);
      ggml_tensor* weights = ggml_reshape_3d(c_, src(2), 1, static_cast<std::int64_t>(w.ne(0)),
                                             static_cast<std::int64_t>(w.ne(1)));
      Node(weights, id);
      ggml_tensor* t = MoeCombine(c_, src(0), src(1), src(5), weights, src(3), src(4));
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGatedResidualModulateSplit: {
      // The two nodes it joins, adjacent, the second marked (the selected recipe
      // launches them as one step).
      const auto p = n.Params<ir::SplitModulateParams>();
      const auto sum = TypeOf(p_.tensor(n.out[0]).format.encoding);
      const auto type = TypeOf(p_.tensor(n.out[1]).format.encoding);
      if (!sum || !type) return Refused("a residual or modulation of an unknown result type");
      ggml_tensor* residual = GatedResidualSplit(c_, src(0), src(1), src(2), src(3), p.split, *sum);
      ggml_tensor* modulated =
          LayerNormModulateSplit(c_, residual, src(4), src(5), p.eps, p.split, *type);
      MarkJoined(modulated);
      Node(residual, id);
      Node(modulated, id);
      set(0, residual);
      set(1, modulated);
      return {};
    }
    case FusedKind::kAddId: {
      ggml_tensor* t = ggml_add_id(c_, src(0), src(1), src(2));
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kBf16SiblingProducts: {
      const std::size_t count = n.nout;
      if (count < 2 || count > static_cast<std::size_t>(kBf16SiblingsMax) || n.nsrc != count + 1) {
        return Refused("bf16_sibling_products arity out of bounds");
      }
      std::array<ggml_tensor*, kBf16SiblingsMax> weights{};
      Bf16SiblingsLayout layout{};
      layout.rows = static_cast<std::int64_t>(desc(count).ne(1));
      layout.count = static_cast<int>(count);
      for (std::size_t i = 0; i < count; ++i) {
        weights[i] = src(i);
        layout.n[i] = static_cast<std::int64_t>(desc(i).ne(1));
      }
      ggml_tensor* blob = Bf16Siblings(c_, std::span(weights).first(count), src(count));
      if (!blob) return Refused("bf16_sibling_products exceeds storage bounds");
      Node(blob, id);
      placed_root_[n.out[0].v] = blob;
      for (std::size_t i = 0; i < count; ++i) {
        ggml_tensor* out = TypedView(c_, blob, GGML_TYPE_F32, layout.n[i], layout.rows,
                                     layout.offset(static_cast<int>(i)));
        Node(out, id);
        set(i, out);
      }
      return {};
    }
    case FusedKind::kMxfp8SiblingProducts: {
      const std::size_t count = n.nout;
      if (count < 2 || count > static_cast<std::size_t>(kMxfp8SiblingsMax) || n.nsrc != count + 1) {
        return Refused("mxfp8_sibling_products arity out of bounds");
      }
      std::array<ggml_tensor*, kMxfp8SiblingsMax> codes{};
      std::array<ggml_tensor*, kMxfp8SiblingsMax> scales{};
      Mxfp8SiblingsLayout layout{};
      layout.rows = static_cast<std::int64_t>(desc(count).ne(1));
      layout.count = static_cast<int>(count);
      std::uint32_t atoms_mask = 0;
      for (std::size_t i = 0; i < count; ++i) {
        codes[i] = Part(n.src[i], format::PartRole::kCodes);
        scales[i] = Part(n.src[i], format::PartRole::kBlockScales);
        if (codes[i] == nullptr || scales[i] == nullptr) {
          return Refused("mxfp8_sibling_products missing codes or scales part");
        }
        if (desc(i).format.layout == format::Layout::kScaleAtoms) {
          atoms_mask |= (std::uint32_t{1} << i);
        }
        layout.n[i] = static_cast<std::int64_t>(desc(i).ne(1));
      }
      ggml_tensor* blob = Mxfp8Siblings(c_, std::span(codes).first(count),
                                        std::span(scales).first(count), src(count), atoms_mask);
      if (!blob) return Refused("mxfp8_sibling_products exceeds storage bounds");
      Node(blob, id);
      placed_root_[n.out[0].v] = blob;
      for (std::size_t i = 0; i < count; ++i) {
        ggml_tensor* out = TypedView(c_, blob, GGML_TYPE_F32, layout.n[i], layout.rows,
                                     layout.offset(static_cast<int>(i)));
        Node(out, id);
        set(i, out);
      }
      return {};
    }
    case FusedKind::kDupUpAdd: {
      const auto p = n.Params<ir::DupUpParams>();
      ggml_tensor* t = DupUpAdd(c_, src(0), src(1), p.factor_t);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kRelativeWindowAttention: {
      const auto p = n.Params<ir::RelativeWindowAttnParams>();
      ggml_tensor* t = RelativeWindowAttn(c_, src(0), src(1), src(2), src(3), p.window, p.softcap);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kLstm: {
      ggml_tensor* t = Lstm(c_, src(0), src(1), src(2), src(3), n.Params<ir::LstmParams>().reverse);
      if (t == nullptr) return Refused("an LSTM takes both initial states or neither");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "LSTM"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kInstanceNormAffine: {
      const auto p = n.Params<ir::InstanceNormAffineParams>();
      ggml_tensor* t = InstanceNormAffine(c_, src(0), src(1), p.eps, p.gamma_bias);
      if (t == nullptr) return Refused("instance_norm_affine operands missing");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "instance_norm_affine"); !valid)
        return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kSnakeAlpha: {
      ggml_tensor* t = SnakeAlpha(c_, src(0), src(1));
      if (t == nullptr) return Refused("snake_alpha operands missing");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "snake_alpha"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kSnakeBeta: {
      ggml_tensor* t = SnakeBeta(c_, src(0), src(1), src(2));
      if (t == nullptr) return Refused("snake_beta operands missing");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "snake_beta"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kWeightNorm: {
      ggml_tensor* t = WeightNorm(c_, src(0), src(1));
      if (t == nullptr) return Refused("weight_norm operands missing");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "weight_norm"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kBlockMix: {
      const auto p = n.Params<ir::BlockMixParams>();
      ggml_tensor* partial = n.nsrc >= 3 && n.src[2].valid() ? src(2) : nullptr;
      ggml_tensor* t = BlockMix(c_, src(0), src(1), p.eps, partial);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "block mix"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kWriteSlots: {
      const auto p = n.Params<ir::WriteSlotsParams>();
      std::array<ggml_tensor*, 7> vals{};
      for (std::uint8_t k = 0; k < p.count; ++k) vals.at(k) = src(1 + k);
      ggml_tensor* t =
          WriteSlots(c_, src(0), std::span(vals).first(p.count), std::span(p.slots).first(p.count));
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "write slots"); !valid) return valid;
      if (const TensorId owner = Within(n.out[0]); owner.valid()) Inside(t, owner, 0);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kDualRmsNormConcat: {
      const auto p = n.Params<ir::NormParams>();
      ggml_tensor* t = DualRmsNormConcat(c_, src(0), src(1), p.eps);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dual rms norm concat"); !valid)
        return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kTanhGateMix: {
      ggml_tensor* t = TanhGateMix(c_, src(0), src(1), src(2), src(3));
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "tanh gate mix"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kDualGateProjTanhMix: {
      ggml_tensor* t = DualGateProjTanhMix(c_, src(0), src(1), src(2), src(3), src(4));
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dual gate proj tanh mix"); !valid) {
        return valid;
      }
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kL2Clip: {
      const auto p = n.Params<ir::L2ClipParams>();
      ggml_tensor* t = L2Clip(c_, src(0), p.threshold, p.eps);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "l2 clip"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kLlama4QueryScale: {
      const auto p = n.Params<ir::Llama4QueryScaleParams>();
      ggml_tensor* t = Llama4QueryScale(c_, src(0), src(1), p.beta, p.orig_ctx);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "llama4 query scale"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kDsaKvStoreFp8Ds: {
      const auto p = n.Params<ir::DsaKvStoreParams>();
      ggml_tensor* t = DsaKvStoreFp8Ds(c_, src(0), src(1), src(2), src(3), p.head_dim);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dsa kv store fp8_ds"); !valid) return valid;
      Node(t, id);
      stores_[src(0)] = t;
      set(0, t);
      return {};
    }
    case FusedKind::kDsaIndexerStoreFp8: {
      const auto p = n.Params<ir::DsaIndexerStoreParams>();
      ggml_tensor* t = DsaIndexerStoreFp8(c_, src(0), src(1), src(2), p.index_dim);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dsa indexer store fp8"); !valid) {
        return valid;
      }
      Node(t, id);
      stores_[src(0)] = t;
      set(0, t);
      return {};
    }
    case FusedKind::kDsaIndexerSelectFp8: {
      const auto p = n.Params<ir::DsaIndexerSelectParams>();
      ggml_tensor* t = DsaIndexerSelectFp8(c_, src(0), src(1), src(2), src(3), p.index_dim,
                                           p.indexer_heads, p.top_k, p.read_cells);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dsa indexer select fp8"); !valid) {
        return valid;
      }
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kDsaSparseMqaFp8Ds: {
      const auto p = n.Params<ir::DsaSparseMqaParams>();
      ggml_tensor* sel = n.nsrc >= 4 && n.src[3].valid() ? src(3) : nullptr;
      ggml_tensor* t = DsaSparseMqaFp8Ds(c_, src(0), src(1), src(2), sel, p.heads, p.head_dim,
                                         p.top_k, p.read_cells);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dsa sparse mqa fp8_ds"); !valid) {
        return valid;
      }
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGdpRecurrenceF32: {
      const auto p = n.Params<ir::GdpRecurrenceParams>();
      ggml_tensor* t = GdpRecurrenceF32(c_, src(0), src(1), src(2), src(3), p.k_heads, p.v_heads,
                                        p.k_head_dim, p.v_head_dim, p.householder, p.grouped != 0);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "gdp recurrence f32"); !valid) {
        return valid;
      }
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kRelu2: {
      ggml_tensor* t = Relu2(c_, src(0));
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "relu2"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kClampedRelu2: {
      const auto p = n.Params<ir::ClampedRelu2Params>();
      ggml_tensor* t = ClampedRelu2(c_, src(0), p.clamp_scale);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "clamped_relu2"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kWideReadNorm: {
      const auto p = n.Params<ir::WideReadNormParams>();
      const bool dual = p.dual != 0;
      if (n.nsrc != (dual ? 5U : 3U) || n.nout != (dual ? 2U : 1U)) {
        return Refused("wide_read_norm arity mismatch");
      }
      ggml_tensor* sc_logit = dual ? src(3) : nullptr;
      ggml_tensor* sc_norm_w = dual ? src(4) : nullptr;
      ggml_tensor* t = WideReadNorm(c_, src(0), src(1), src(2), sc_logit, sc_norm_w, p.eps);
      Node(t, id);
      if (!dual) {
        if (auto valid = Matches(p_.tensor(n.out[0]), t, "wide_read_norm"); !valid) return valid;
        set(0, t);
      } else {
        const std::int64_t width = t->ne[0];
        const std::int64_t rows = t->ne[1];
        const std::size_t row_bytes = ggml_row_size(t->type, width);
        const std::size_t plane_bytes = row_bytes * static_cast<std::size_t>(rows);
        ggml_tensor* main_view = ggml_view_2d(c_, t, width, rows, row_bytes, 0);
        ggml_tensor* sc_view = ggml_view_2d(c_, t, width, rows, row_bytes, plane_bytes);
        Node(main_view, id);
        Node(sc_view, id);
        if (auto valid = Matches(p_.tensor(n.out[0]), main_view, "wide_read_norm main"); !valid)
          return valid;
        if (auto valid = Matches(p_.tensor(n.out[1]), sc_view, "wide_read_norm shortcut"); !valid)
          return valid;
        set(0, main_view);
        set(1, sc_view);
        placed_root_[n.out[0].v] = t;
      }
      return {};
    }
    case FusedKind::kWideWrite: {
      const auto p = n.Params<ir::WideWriteParams>();
      ggml_tensor* t = WideWrite(c_, src(0), src(1), src(2), src(3), p.max_forget);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "wide_write"); !valid) return valid;
      if (const TensorId owner = Within(n.out[0]); owner.valid()) Inside(t, owner, 0);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kDynamicConv: {
      const auto p = n.Params<ir::DynamicConvParams>();
      ggml_tensor* t = DynamicConv(c_, src(0), src(1), src(2), p.side, p.taps, p.group, p.seg_rows);
      if (t == nullptr) return Refused("dynamic_conv beyond its node");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "dynamic conv"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kShortConv: {
      const auto p = n.Params<ir::ShortConvParams>();
      std::array<ggml_tensor*, ir::kShortConvOwnersMax> histories{};
      if (p.owners == 0 || p.owners > histories.size() || n.nsrc != 5 + std::size_t{p.owners})
        return Refused("short_conv requires 1..6 owner histories");
      for (std::uint8_t o = 0; o < p.owners; ++o) histories[o] = src(5 + o);
      ggml_tensor* coeffs = n.src[3].valid() ? src(3) : nullptr;
      ggml_tensor* addend = n.src[4].valid() ? src(4) : nullptr;
      ggml_tensor* t = ShortConv(c_, src(0), src(1), std::span(histories).first(p.owners), coeffs,
                                 p.scale, p.dynamic_heads, p.residual != 0, addend);
      if (t == nullptr) return Refused("short_conv beyond its node");
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "short conv"); !valid) return valid;
      Node(t, id);
      set(0, t);
      for (std::uint8_t o = 0; o < p.owners; ++o) stores_[histories[o]] = t;
      return {};
    }
    case FusedKind::kGatedShortConv: {
      const auto p = n.Params<ir::GatedShortConvParams>();
      std::array<ggml_tensor*, ir::kGatedShortConvOwnersMax> histories{};
      if (p.owners == 0 || p.owners > histories.size() || n.nsrc != 3 + std::size_t{p.owners})
        return Refused("gated_short_conv requires 1..6 owner histories");
      for (std::uint8_t o = 0; o < p.owners; ++o) histories[o] = src(3 + o);
      const bool save_bx = p.save_bx != 0;
      ggml_tensor* t =
          GatedShortConv(c_, src(0), src(1), std::span(histories).first(p.owners), save_bx);
      if (t == nullptr) return Refused("gated_short_conv beyond its node");
      Node(t, id);
      if (!save_bx) {
        if (auto valid = Matches(p_.tensor(n.out[0]), t, "gated short conv"); !valid) return valid;
        set(0, t);
        for (std::uint8_t o = 0; o < p.owners; ++o) stores_[histories[o]] = t;
      } else {
        const std::int64_t width = t->ne[0];
        const std::int64_t total = t->ne[1];
        const std::size_t row_bytes = ggml_row_size(t->type, width);
        const std::size_t plane_bytes = row_bytes * static_cast<std::size_t>(total);
        ggml_tensor* y_view = ggml_view_2d(c_, t, width, total, row_bytes, 0);
        ggml_tensor* bx_view = ggml_view_2d(c_, t, width, total, row_bytes, plane_bytes);
        Node(y_view, id);
        Node(bx_view, id);
        if (auto valid = Matches(p_.tensor(n.out[0]), y_view, "gated short conv y"); !valid)
          return valid;
        if (auto valid = Matches(p_.tensor(n.out[1]), bx_view, "gated short conv bx"); !valid)
          return valid;
        set(0, y_view);
        set(1, bx_view);
        placed_root_[n.out[0].v] = t;
      }
      return {};
    }
    case FusedKind::kBiasedAttention: {
      const auto p = n.Params<ir::BiasedAttnParams>();
      auto opt = [&](std::size_t i) -> ggml_tensor* {
        return i < n.nsrc && n.src[i].valid() ? src(i) : nullptr;
      };
      ggml_tensor* t = BiasedAttn(c_, src(0), src(1), src(2), src(3), opt(4), opt(5), opt(6),
                                  opt(7), p.scale, opt(8));
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "biased attention"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kStatelessAttention: {
      const auto p = n.Params<ir::StatelessAttnParams>();
      ggml_tensor* t = StatelessAttn(c_, src(0), src(1), src(2), src(3), p.scale, p.softcap,
                                     p.window, p.bidirectional != 0);
      if (auto valid = Matches(p_.tensor(n.out[0]), t, "stateless attention"); !valid) return valid;
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kSpatialChannelNorm: {
      const auto p = n.Params<ir::SpatialNormParams>();
      ggml_tensor* t = SpatialChannelNorm(c_, src(0), src(1), p.eps, p.scale, p.silu);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGroupNorm: {
      const auto p = n.Params<ir::GroupNormParams>();
      ggml_tensor* t = GroupNorm(c_, src(0), src(1), src(2), p.groups, p.eps, p.silu);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kLayerNormModulateSplit: {
      const auto p = n.Params<ir::SplitModulateParams>();
      const auto type = TypeOf(p_.tensor(n.out[0]).format.encoding);
      if (!type) return Refused("a modulation of an unknown result type");
      ggml_tensor* t = LayerNormModulateSplit(c_, src(0), src(1), src(2), p.eps, p.split, *type);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kGatedResidualSplit: {
      const auto p = n.Params<ir::SplitModulateParams>();
      ggml_tensor* t = GatedResidualSplit(c_, src(0), src(1), src(2), src(3), p.split);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kAttentionMaskPack: {
      const auto p = n.Params<ir::MaskPackParams>();
      ggml_tensor* t = AttentionMaskPack(c_, src(0), p.cells, p.rows);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kRopeTable: {
      const auto p = n.Params<ir::RopeSectionsParams>();
      if (p.sections < 1 || p.sections > 3 || p.mode != ir::RopeMode::kNormal)
        return Refused("a rotation table of one to three normal sections");
      std::array<ggml_tensor*, 3> positions{};
      for (std::size_t i = 0; i < p.sections; ++i) positions.at(i) = src(i);
      ggml_tensor* t = RopeTable(c_, std::span(positions).first(p.sections),
                                 std::span(p.dims).first(p.sections), p.base);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kQkAttention: {
      const auto p = n.Params<ir::QkAttentionParams>();
      const auto type = TypeOf(p_.tensor(n.out[0]).format.encoding);
      if (!type) return Refused("an attention of an unknown result type");
      ggml_tensor* t =
          QkAttention(c_, src(0), src(1), src(2), src(3), src(4), src(5), p.eps, p.scale, *type);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kRmsNormMulRopeSections: {
      const auto p = n.Params<ir::RopeSectionsParams>();
      if (p.sections < 1 || p.sections > 3) return Refused("one to three rotated sections");
      std::array<ggml_tensor*, 3> positions{};
      for (std::size_t i = 0; i < p.sections; ++i) positions.at(i) = src(2 + i);
      const auto type = TypeOf(p_.tensor(n.out[0]).format.encoding);
      if (!type) return Refused("a sectioned rotation of an unknown result type");
      ggml_tensor* t = NormRopeSections(c_, src(0), src(1), std::span(positions).first(p.sections),
                                        p.eps, p.base, p.mode == ir::RopeMode::kNeox,
                                        std::span(p.dims).first(p.sections), *type);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kInverseRopeGroupedMatMul: {
      const auto p = n.Params<ir::RopeParams>();
      const Dsv4OutAParams outa_params{
          .original_context = static_cast<std::int32_t>(p.original_context),
          .base = p.base,
          .scale = p.scale,
          .extension = p.ext_factor,
          .attention = p.attn_factor,
          .beta_fast = p.beta_fast,
          .beta_slow = p.beta_slow,
          .dims = p.dims,
          .offset = p.offset,
      };
      ggml_tensor* w_outa = src(0);
      if (!detail::Packed(w_outa) || w_outa->ne[0] <= 0) {
        return Refused("fused DeepSeek output-A stage requires a packed weight");
      }
      if (w_outa->ne[2] == 1) {
        const auto groups = (src(1)->ne[0] * src(1)->ne[1]) / w_outa->ne[0];
        if (groups <= 0 || w_outa->ne[1] % groups != 0) {
          return Refused("fused DeepSeek output-A stage weight rows do not divide into groups");
        }
        w_outa = ggml_reshape_3d(c_, w_outa, w_outa->ne[0], w_outa->ne[1] / groups, groups);
        Node(w_outa, id);
      }
      ggml_tensor* low = Dsv4OutA(c_, w_outa, src(1), src(2), outa_params);
      if (low == nullptr) return Refused("output-A geometry differs");
      Node(low, id);
      const auto rows = src(1)->ne[2];
      if (rows % 16 != 0) {
        ggml_tensor* view = ggml_view_2d(c_, low, low->ne[0], rows, low->nb[1], 0);
        Node(view, id);
        placed_root_[n.out[0].v] = low;
        set(0, view);
      } else {
        set(0, low);
      }
      return {};
    }
    case FusedKind::kMoeExperts: {
      const auto p = n.Params<ir::MoeExpertsParams>();
      const ir::TensorDesc& xd = desc(2);
      const ir::TensorDesc& ids = desc(3);
      const auto width = static_cast<std::int64_t>(xd.ne(0));
      const auto nt = static_cast<std::int64_t>(xd.ne(1));
      const auto used = static_cast<std::int64_t>(ids.ne(0));
      const auto f = static_cast<std::int64_t>(p.hidden);
      const auto e = static_cast<std::int64_t>(n.source(8).valid() ? p_.tensor(n.src[8]).ne(0)
                                                                   : desc(0).ne(2));
      ggml_tensor* weights = ggml_reshape_3d(c_, src(4), 1, used, nt);
      Node(weights, id);
      // scale_input: the weights scale each slot's gate and up products
      // (the activations' quantizations are scale-invariant per row, up to
      // rounding), and
      // the sum is unweighted. No gate logit (source 6): the shared product
      // added as it is.
      ggml_tensor* slot_weights = p.scale_input ? weights : nullptr;
      ggml_tensor* sum_weights = p.scale_input ? nullptr : weights;
      ggml_tensor* shared = n.source(5).valid() ? src(5) : nullptr;
      ggml_tensor* shared_gate = n.source(6).valid() ? src(6) : nullptr;
      if (shared == nullptr && shared_gate != nullptr) {
        return Refused("a shared expert gate requires a shared expert");
      }
      std::vector<ggml_tensor*> inner;
      ggml_tensor* t = nullptr;
      if (desc(0).format.encoding == Encoding::kMxfp8) {
        ggml_tensor* w13_codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* w13_scales = Part(n.src[0], format::PartRole::kBlockScales);
        ggml_tensor* w2_codes = Part(n.src[1], format::PartRole::kCodes);
        ggml_tensor* w2_scales = Part(n.src[1], format::PartRole::kBlockScales);
        if (w13_codes == nullptr || w13_scales == nullptr || w2_codes == nullptr ||
            w2_scales == nullptr) {
          return Refused("MXFP8 experts require codes and block-scale expert parts");
        }
        const bool w13_atoms = desc(0).format.layout == format::Layout::kScaleAtoms;
        const bool w2_atoms = desc(1).format.layout == format::Layout::kScaleAtoms;
        const float gate_cap =
            (!p.ungated_relu2 && p.glu.kind == ir::GluKind::kSwiGluSoftcap) ? p.glu.limit : 0.0f;
        const float up_cap =
            (!p.ungated_relu2 && p.glu.kind == ir::GluKind::kSwiGluSoftcap) ? p.glu.up_limit : 0.0f;
        const MoeGluKind glu_kind =
            p.ungated_relu2 ? MoeGluKind::kRelu2
                            : (p.glu.kind == ir::GluKind::kGeGluTanh ? MoeGluKind::kGeGluTanh
                                                                     : MoeGluKind::kSwiGlu);
        ggml_tensor* x = ggml_reshape_3d(c_, src(2), width, 1, nt);
        Node(x, id);
        if (nt <= kMxfp8MoeGemvMaxTokens) {
          ggml_tensor* act = Mxfp8MoeGemvGlu(c_, w13_codes, w13_scales, x, src(3), f, w13_atoms,
                                             slot_weights, gate_cap, up_cap, glu_kind);
          ggml_tensor* down = Mxfp8MoeGemv(c_, w2_codes, w2_scales, act, src(3), width, w2_atoms);
          t = MoeCombine(c_, down, src(3), nullptr, sum_weights, shared, shared_gate);
          inner = {act, down};
        } else {
          const std::int64_t w13_rows = p.ungated_relu2 ? f : 2 * f;
          ggml_tensor* route = MoeRoute(c_, src(3), e);
          ggml_tensor* a1 = Mxfp8MoeQuantize(c_, x, route);
          ggml_tensor* w13_sw =
              w13_atoms ? w13_scales : Mxfp8MoeSwizzle(c_, w13_scales, w13_rows, width);
          ggml_tensor* d1 = Mxfp8MoeGemm(c_, a1, route, w13_codes, w13_sw, w13_rows);
          ggml_tensor* a2 =
              Mxfp8MoeGluQuantize(c_, d1, route, slot_weights, gate_cap, up_cap, glu_kind);
          ggml_tensor* w2_sw = w2_atoms ? w2_scales : Mxfp8MoeSwizzle(c_, w2_scales, width, f);
          ggml_tensor* d2 = Mxfp8MoeGemm(c_, a2, route, w2_codes, w2_sw, width);
          t = Mxfp8MoeCombineSorted(c_, d2, route, sum_weights, shared, shared_gate);
          inner = {route, a1};
          if (!w13_atoms) inner.push_back(w13_sw);
          inner.push_back(d1);
          inner.push_back(a2);
          if (!w2_atoms) inner.push_back(w2_sw);
          inner.push_back(d2);
        }
      } else if (p.ungated_relu2) {
        ggml_tensor* up_codes = Part(n.src[0], format::PartRole::kCodes);
        ggml_tensor* up_scales = Part(n.src[0], format::PartRole::kBlockScales);
        ggml_tensor* down_codes = Part(n.src[1], format::PartRole::kCodes);
        ggml_tensor* down_scales = Part(n.src[1], format::PartRole::kBlockScales);
        if (up_codes == nullptr || up_scales == nullptr || down_codes == nullptr ||
            down_scales == nullptr) {
          return Refused("ungated NVFP4 experts require separate codes and scale-atoms parts");
        }
        const bool up_split = desc(0).format.layout == format::Layout::kSplit;
        const bool down_split = desc(1).format.layout == format::Layout::kSplit;
        const bool use_gemv = MoeGemvEligible(nt, used, e, up_split || down_split);
        if (use_gemv) {
          const bool prequant = nt >= 2 && f >= 32 && (f % 16) == 0;
          ggml_tensor* x = ggml_reshape_3d(c_, src(2), width, 1, nt);
          Node(x, id);
          ggml_tensor* act = MoeGemvRelu2(c_, up_codes, up_scales, x, src(3), f, src(8),
                                          slot_weights, up_split, prequant);
          ggml_tensor* down = MoeGemv(c_, down_codes, act, src(3), width, 0, width, 0, 0,
                                      down_scales, down_split, prequant);
          t = MoeCombine(c_, down, src(3), src(9), sum_weights, shared, shared_gate);
          inner = {act, down};
        } else {
          ggml_tensor* route = MoeRoute(c_, src(3), e);
          ggml_tensor* a1 = MoeQuantize(c_, src(2), route, f);
          ggml_tensor* d1 = MoeGemm(c_, a1, route, up_codes, f, 0, 0, up_scales);
          ggml_tensor* a2 = MoeGluQuantize(c_, d1, a1, route, src(8), src(8), slot_weights, 0.0f,
                                           0.0f, MoeGluKind::kRelu2);
          ggml_tensor* d2 = MoeGemm(c_, a2, route, down_codes, width, 0, 0, down_scales);
          t = MoeCombineSorted(c_, d2, a2, route, src(9), sum_weights, shared, shared_gate);
          inner = {route, a1, d1, a2, d2};
        }
      } else {
        ggml_tensor* experts = src(0);
        if (experts != src(1)) return Refused("the CUTLASS experts' arrays in two slabs");
        const moe::ExpertLayout layout{.ffn = static_cast<std::uint64_t>(f),
                                       .width = static_cast<std::uint64_t>(width)};
        const float gate_cap = p.glu.kind == ir::GluKind::kSwiGluSoftcap ? p.glu.limit : 0.0f;
        const float up_cap = p.glu.kind == ir::GluKind::kSwiGluSoftcap ? p.glu.up_limit : 0.0f;
        const MoeGluKind glu_kind =
            p.glu.kind == ir::GluKind::kGeGluTanh ? MoeGluKind::kGeGluTanh : MoeGluKind::kSwiGlu;
        const bool use_gemv = MoeGemvEligible(nt, used, e, /*split_scales=*/false);
        if (use_gemv) {
          const bool prequant = nt >= 2 && f >= 32 && (f % 16) == 0;
          ggml_tensor* x = ggml_reshape_3d(c_, src(2), width, 1, nt);
          Node(x, id);
          ggml_tensor* act = MoeGemvSwiglu(
              c_, experts, x, src(3), f, src(7), src(8), moe::ExpertLayout::gate_up_codes(),
              layout.gate_up_scales(), slot_weights, gate_cap, up_cap, glu_kind, prequant);
          ggml_tensor* down =
              MoeGemv(c_, experts, act, src(3), width, 0, width, layout.down_codes(),
                      layout.down_scales(), nullptr, false, prequant);
          t = MoeCombine(c_, down, src(3), src(9), sum_weights, shared, shared_gate);
          inner = {act, down};
        } else {
          ggml_tensor* route = MoeRoute(c_, src(3), e);
          ggml_tensor* a1 = MoeQuantize(c_, src(2), route, f);
          ggml_tensor* d1 = MoeGemm(c_, a1, route, experts, 2 * f,
                                    moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales());
          ggml_tensor* a2 = MoeGluQuantize(c_, d1, a1, route, src(7), src(8), slot_weights,
                                           gate_cap, up_cap, glu_kind);
          ggml_tensor* d2 =
              MoeGemm(c_, a2, route, experts, width, layout.down_codes(), layout.down_scales());
          t = MoeCombineSorted(c_, d2, a2, route, src(9), sum_weights, shared, shared_gate);
          inner = {route, a1, d1, a2, d2};
        }
      }
      for (ggml_tensor* x : inner) Node(x, id);
      Node(t, id);
      set(0, t);
      std::uint64_t at = Round(ggml_nbytes(t), 256);
      for (ggml_tensor* x : inner) {
        Inside(x, n.out[0], at);
        at += Round(ggml_nbytes(x), 256);
      }
      return {};
    }
    case FusedKind::kMatMulAdd: {
      const ir::TensorDesc& w = desc(0);
      const ir::TensorDesc& x = desc(1);
      if (Selected(id) != kMxfp8GemmAddName || w.format.encoding != Encoding::kMxfp8)
        return Refused("unexpected fused MatMulAdd implementation");
      ggml_tensor* codes = Part(n.src[0], format::PartRole::kCodes);
      ggml_tensor* scales = Part(n.src[0], format::PartRole::kBlockScales);
      if (codes == nullptr || scales == nullptr) return Refused("an MXFP8 product's parts");
      if (!ir::PreparedRows(x.format)) return Refused("an MXFP8 product of an unprepared input");
      const bool imported_atoms = w.format.layout == format::Layout::kScaleAtoms;
      ggml_tensor* swizzled = imported_atoms ? scales : Mxfp8Swizzle(c_, scales);
      ggml_tensor* t =
          Mxfp8GemmAdd(c_, src(1), codes, swizzled, src(2), static_cast<std::int64_t>(x.ne(1)));
      if (!imported_atoms) Node(swizzled, id);
      Node(t, id);
      set(0, t);
      if (!imported_atoms) Inside(swizzled, n.out[0], Round(ggml_nbytes(t), 256));
      return {};
    }
    case FusedKind::kMatMulGlu: {
      // llmp.vecq's GLU form: up's product with gate's (weights, then gate).
      const ir::TensorDesc& x = desc(2);
      const auto glu = n.Params<ir::GluParams>();
      const auto kind = VecQGluKind(glu.kind);
      if (!kind) return Refused("the selected VecQ GLU formula is unsupported");
      ggml_tensor* t = VecQ(c_, src(1), src(2), nullptr, static_cast<std::int64_t>(x.ne(1)), false,
                            src(0), *kind, glu.limit);
      OwnersAlone(t);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kMatMulIdGlu: {
      const ir::TensorDesc& ids = desc(3);
      const auto params = n.Params<ir::MoeExpertsParams>();
      if (params.stacked_gate_up || params.expert_scales)
        return Refused("GGML routed GLU requires separate weights without expert scales");
      const auto glu = params.glu;
      ggml_tensor* gate_bias = n.nsrc > 4 && n.src[4].valid() ? src(4) : nullptr;
      ggml_tensor* up_bias = n.nsrc > 5 && n.src[5].valid() ? src(5) : nullptr;
      const auto impl = Selected(id);
      if (impl == kMulMatIdGluQFused) {
        int ggml_glu = -1;
        switch (glu.kind) {
          case ir::GluKind::kSwiGlu:
            ggml_glu = static_cast<int>(GGML_GLU_OP_SWIGLU);
            break;
          case ir::GluKind::kGeGluTanh:
            ggml_glu = static_cast<int>(GGML_GLU_OP_GEGLU);
            break;
          case ir::GluKind::kSwiGluClamp:
            ggml_glu = static_cast<int>(GGML_GLU_OP_SWIGLU_CLAMP);
            break;
          case ir::GluKind::kSwiGluOai:
            ggml_glu = static_cast<int>(GGML_GLU_OP_SWIGLU_OAI);
            break;
          default:
            return Refused("unsupported GLU formula for ggml.mul_mat_id_glu.mmvq_fused");
        }
        ggml_tensor* t =
            MmvqMoe(c_, src(1), src(2), src(3), src(0), up_bias, gate_bias, ggml_glu, glu.limit);
        Node(t, id);
        set(0, t);
        return {};
      }
      const auto kind = VecQGluKind(glu.kind);
      if (!kind) return Refused("the selected VecQ GLU formula is unsupported");
      ggml_tensor* t = VecQ(c_, src(1), src(2), src(3), static_cast<std::int64_t>(ids.ne(1)), false,
                            src(0), *kind, glu.limit, up_bias, gate_bias);
      OwnersAlone(t);
      Node(t, id);
      set(0, t);
      return {};
    }
    case FusedKind::kMatMulIdAdd: {
      const ir::TensorDesc& x = desc(1);
      const ir::TensorDesc& ids = desc(2);
      const auto impl = Selected(id);
      if (impl == kMulMatIdAddQFused) {
        ggml_tensor* t = MmvqMoe(c_, src(0), src(1), src(2), nullptr, src(3), nullptr, -1, 0.0f);
        Node(t, id);
        set(0, t);
        return {};
      }
      const bool per_slot = x.ne(1) != 1;
      ggml_tensor* t = VecQ(c_, src(0), src(1), src(2), static_cast<std::int64_t>(ids.ne(1)),
                            per_slot, nullptr, VecQGlu::kNone, 0.0f, src(3), nullptr);
      OwnersAlone(t);
      Node(t, id);
      set(0, t);
      return {};
    }
    default:
      break;
  }
  return Refused(std::format("no GGML lowering of {}", ir::OpKeyName(n.key)));
}

// A verify's saves (StepGraph::saves): each stored into its buffer at the
// caller's address, at its rows (qwen38_graph.cc's Save).
std::expected<void, KernelFailure> Lowering::MakeSaves() {
  if (!in_.token) return {};
  out_.saves.reserve(in_.token->step.saves.size());
  struct PendingSave {
    ggml_tensor* buffer;
    ggml_tensor* packed;
    ggml_tensor* rows;
    std::int64_t width;
    std::int64_t n;
  };
  std::vector<PendingSave> pending;
  pending.reserve(in_.token->step.saves.size());
  for (const co::CommitSave& s : in_.token->step.saves) {
    const TensorId planned = plan_.tensors.at(s.tensor.v);
    const TensorId rows_input = s.rows.valid() ? plan_.tensors.at(s.rows.v) : TensorId{};
    ggml_tensor* src = planned.valid() ? made_.at(planned.v) : nullptr;
    ggml_tensor* rows = rows_input.valid() ? made_.at(rows_input.v) : nullptr;
    if (src == nullptr || rows == nullptr) return Refused("a save or its rows were not made");
    const std::int64_t width = src->ne[0];
    const std::int64_t n = ggml_nelements(src) / width;
    const bool slotted = s.segment == ir::kJoinedSegment && in_.addresses.save_rows != 0;
    if (slotted && std::cmp_less(in_.addresses.save_rows, n)) {
      return Refused("a verify's joined save exceeds its buffer");
    }
    ggml_tensor* buffer = ggml_new_tensor_2d(
        c_, GGML_TYPE_F32, width, slotted ? static_cast<std::int64_t>(in_.addresses.save_rows) : n);
    if (slotted) {
      for (auto& [tensor, input] : input_leaves_) {
        if (tensor == rows) input.commit_save = true;
      }
    }
    save_leaves_.emplace_back(buffer, &s);
    ggml_tensor* packed = IsPacked(src) ? src : ggml_cont(c_, src);
    if (packed != src) {
      out_.nodes.push_back(packed);
      extra_.insert(packed);
    }
    pending.push_back({buffer, packed, rows, width, n});
    out_.saves.push_back({.tensor = buffer,
                          .source = planned,
                          .packed = packed,
                          .layer = s.layer,
                          .component = s.component,
                          .what = s.what,
                          .segment = s.segment});
  }
  for (const PendingSave& p : pending) {
    ggml_tensor* flat = ggml_reshape_2d(c_, p.packed, p.width, p.n);
    ggml_tensor* store = ggml_set_rows(c_, p.buffer, flat, p.rows);
    out_.nodes.push_back(flat);
    out_.nodes.push_back(store);
    extra_.insert(store);
    out_.keep.push_back(store);
  }
  return {};
}

std::expected<void, KernelFailure> Lowering::MakeRouting() {
  if (in_.addresses.expert_part) {
    out_.weight_reads.emplace();
    out_.weight_reads->reserve(in_.io.weights.size());
    for (const auto& w : in_.io.weights)
      out_.weight_reads->push_back({w.ref, g_.tensor(w.tensor).format, w.parts, false});
  }
  std::size_t products = 0;
  for (const auto& selected : out_.selected)
    if (selected.call->route()) ++products;
  if (products == 0) return {};
  if (products > out_.plan.steps.size() || products == SIZE_MAX || !options_.routed_funder)
    return Refused("routed products need funded ordered steps");
  struct Group {
    ggml_tensor* ids = nullptr;
    std::vector<std::size_t> calls;
    std::size_t cut = 0, last = 0;
    TensorId original{};
  };
  // Count before allocating. At most one group per selected product, total
  // call/member entries <= products. 4096 covers each group object, fixed
  // copy arrays, call/member vectors and temporary/retained overlap.
  static_assert(sizeof(LoweredRouting) + sizeof(Group) + (16 * sizeof(RoutedCopy)) +
                    (8 * sizeof(std::size_t)) +
                    (2 * sizeof(std::pair<std::size_t, std::uint64_t>)) +
                    (4 * sizeof(std::unique_ptr<RoutedRecording>)) + 1024 <
                4096);
  std::uint64_t charge = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(products), std::uint64_t{4096}, &charge) ||
      __builtin_add_overflow(charge, std::uint64_t{4096}, &charge) || charge > SIZE_MAX ||
      !options_.routed_funder->Charge(charge))
    return Refused("ordered routed metadata was not admitted");
  out_.routing_payment = std::shared_ptr<const void>(
      new std::byte{}, [owner = options_.routed_funder, charge](const void* token) {
        delete static_cast<const std::byte*>(token);
        owner->Release(charge);
      });
  std::vector<Group> groups;
  groups.reserve(products);
  out_.routing.reserve(products);
  for (std::size_t index = 0; index != out_.selected.size(); ++index) {
    const auto route = out_.selected[index].call->route();
    if (!route) continue;
    // A route's IDs are a descriptor this lowering made (null otherwise,
    // which the group's checks below refuse).
    ggml_tensor* route_ids = TensorOf(route->ids);
    auto group = std::ranges::find(groups, route_ids, &Group::ids);
    if (group == groups.end()) {
      std::size_t count = 0;
      for (const auto& selected : out_.selected)
        if (const auto member = selected.call->route(); member && member->ids == route->ids)
          ++count;
      groups.push_back({.ids = route_ids, .calls = {}, .cut = out_.plan.steps.size()});
      group = groups.end() - 1;
      group->calls.reserve(count);
    }
    group->calls.push_back(index);
    const auto* marker = out_.selected[index].tensor;
    bool found = false;
    for (std::size_t step = 0; step != out_.plan.steps.size(); ++step) {
      const auto& operation = out_.plan.steps[step];
      if (!std::ranges::contains(operation.nodes, marker)) continue;
      if (found || operation.nodes.size() != 1 || operation.lane != 0)
        return Refused("routed product lacks one selected ordered operation");
      found = true;
      group->cut = std::min(group->cut, step);
      group->last = std::max(group->last, step);
    }
    if (!found) return Refused("routed product is absent from the selected plan");
  }
  std::ranges::sort(groups, {}, &Group::cut);
  for (std::size_t g = 1; g != groups.size(); ++g)
    if (groups[g - 1].last >= groups[g].cut)
      return Refused("routed group products interleave across continuation boundaries");
  for (const auto& r : out_.plan.regions) {
    if (r.first > r.last || r.last >= out_.plan.steps.size())
      return Refused("invalid region bounds in routed plan");
    for (const auto& g : groups) {
      if (r.first < g.cut && r.last >= g.cut)
        return Refused("lane region straddles routed continuation cut boundary");
      for (const auto call_idx : g.calls) {
        const auto* marker = out_.selected[call_idx].tensor;
        for (std::size_t s = r.first; s <= r.last; ++s) {
          if (std::ranges::contains(out_.plan.steps[s].nodes, marker))
            return Refused("lane region contains routed product operation");
        }
      }
    }
  }
  // Bind every primitive reader to its own real Route and effective lowered IDs.
  // A weight reused by several groups retains explicit membership in each.
  for (const auto& weight : in_.io.weights) {
    std::size_t readers = 0;
    std::size_t selected_readers = 0;
    for (const auto& group : groups)
      for (const auto index : group.calls)
        if (out_.selected[index].call->route()->weight == weight.ref) ++selected_readers;
    if (selected_readers != 0) {
      for (const auto& node : g_.nodes())
        for (std::size_t i = 0; i != node.nsrc; ++i) {
          if (!node.src[i].valid() || g_.root(node.src[i]) != weight.tensor) continue;
          if (i != 0 || node.src[i] != weight.tensor || node.key != ir::Primitive(Op::kMatMulId) ||
              node.nsrc != 3)
            return Refused("dynamic expert weight has an undeclared ordinary or alias reader");
          const auto input = node.src[2];
          const auto& producer = g_.node(g_.producer(input));
          if (producer.key != ir::Primitive(Op::kRoute) || producer.out[0] != input)
            return Refused("dynamic experts lack their original router IDs output");
          // Exposed IDs may map to a compact Cont while this direct product
          // still reads the native pitched Route. Authenticate the reader's
          // actual source, rather than conflating the two values' storage.
          const auto output = plan_.tensors.at(node.out[0].v);
          if (!output.valid()) return Refused("routed product lost its planned mapping");
          const auto& reader = p_.node(p_.producer(output));
          if (reader.key != ir::Primitive(Op::kMatMulId) || reader.nsrc != 3)
            return Refused("routed product changed its planned operation");
          const auto planned = reader.src[2];
          const auto planned_route = p_.producer(planned);
          if (p_.node(planned_route).key != ir::Primitive(Op::kRoute) ||
              p_.node(planned_route).out[0] != planned ||
              plan_.from.at(planned_route.v) != g_.producer(input))
            return Refused("router IDs lost their reader-specific producer");
          auto group = std::ranges::find(groups, made_.at(planned.v), &Group::ids);
          if (group == groups.end() || (group->original.valid() && group->original != input))
            return Refused("router IDs changed their actual group identity");
          group->original = input;
          std::size_t matching = 0;
          for (const auto index : group->calls)
            if (out_.selected[index].call->route()->weight == weight.ref) ++matching;
          if (matching == 0) return Refused("routed reader omitted its group membership");
          ++readers;
        }
      if (readers != selected_readers)
        return Refused("dynamic expert reader inventory changed during planning");
      for (const auto& group : groups) {
        std::size_t actual_count = 0;
        std::size_t selected_count = 0;
        for (const auto& node : g_.nodes()) {
          if (node.key != ir::Primitive(Op::kMatMulId) || node.nsrc != 3 ||
              node.src[0] != weight.tensor)
            continue;
          // The pass above authenticated each reader's actual planned source.
          if (node.src[2] == group.original) ++actual_count;
        }
        for (const auto index : group.calls)
          if (out_.selected[index].call->route()->weight == weight.ref) ++selected_count;
        if (actual_count != selected_count)
          return Refused("one routed group's exact weight readers changed during planning");
      }
    }
    if (!out_.weight_reads) return Refused("routed weights lack actual source-part binding");
    const auto read = std::ranges::find(*out_.weight_reads, weight.ref, &RoutedWeight::ref);
    if (read == out_.weight_reads->end()) return Refused("routed weight inventory is incomplete");
    read->dynamic = selected_readers != 0;
  }
  for (const auto& group : groups) {
    if (!group.original.valid()) return Refused("routed group lacks primitive source authority");
    for (const auto& node : g_.nodes()) {
      bool written = false;
      ir::ForEachWrite(g_, node, [&](TensorId r) { written = written || r == group.original; });
      if (written) return Refused("routed IDs are overwritten in place");
    }
  }
  std::uint64_t device = Round(out_.extent, 256);
  base::Sha256 identity;
  const auto graph = g_.Digest();
  identity.Update(std::as_bytes(std::span(graph)));
  identity.Update("ordered-routed-groups-v1");
  for (const auto& group : groups) {
    const auto first = out_.selected[group.calls.front()].call->route();
    auto* ids = group.ids;
    if (!ids || ids->type != GGML_TYPE_I32 || ids->ne[0] <= 0 || ids->ne[1] <= 0 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(std::int32_t) ||
        ids->nb[1] % sizeof(std::int32_t) != 0 ||
        ids->nb[1] / sizeof(std::int32_t) > static_cast<std::uint64_t>(INT32_MAX) ||
        static_cast<std::uint64_t>(ids->ne[0]) > ids->nb[1] / sizeof(std::int32_t))
      return Refused("routed IDs lack a complete pitched-row producer");
    const GroupedRouteShape shape{first->format.shape.ne[2], static_cast<std::uint64_t>(ids->ne[0]),
                                  static_cast<std::uint64_t>(ids->ne[1]), 1};
    const auto size = GroupedRouteBound(shape);
    if (!size) return Refused("routed worklist geometry exceeds its checked domain");
    LoweredRouting result;
    result.layout.shape = shape;
    result.graph_identity = graph;
    result.cut = group.cut;
    result.members.reserve(group.calls.size());
    result.descriptors.reserve(group.calls.size());
    result.uploads.reserve(3 + group.calls.size());
    result.layout.readback.reserve(5);
    identity.Update(std::format("{}:{}:{}:{}:{}:{};", group.original.v, group.cut, group.last,
                                shape.experts, shape.used, shape.tokens));
    for (const auto index : group.calls) {
      const auto route = out_.selected[index].call->route();
      if (route->format.shape.ne[2] != shape.experts)
        return Refused("one route group changes its expert count");
      const auto weight = std::ranges::find(*out_.weight_reads, route->weight, &RoutedWeight::ref);
      if (weight == out_.weight_reads->end()) return Refused("routed weight disappeared");
      const auto member = static_cast<std::size_t>(weight - out_.weight_reads->begin());
      if (!std::ranges::contains(result.members, member)) result.members.push_back(member);
      identity.Update(std::format("{}:{};", index, member));
    }
    const auto E = shape.experts;
    const auto P = size->pairs;
    const moe::RouteLayout layout{static_cast<std::int64_t>(E), static_cast<std::int64_t>(P),
                                  static_cast<std::int64_t>((shape.tokens + 63) / 64)};
    std::uint64_t host = 0;
    // Every group retains the existing signed-index route bound. The aggregate
    // checked placement includes all groups and their actual selected calls.
    const auto reserve = [](std::uint64_t& cursor,
                            std::uint64_t bytes) -> std::optional<std::uint64_t> {
      if (bytes > (1ULL << 40) || cursor > (1ULL << 40) - Round(bytes, 256)) return {};
      const auto at = cursor;
      cursor += Round(bytes, 256);
      return at;
    };
    const auto base = in_.addresses.measuring() ? kDistinct : in_.addresses.activations;
    const auto route_at = reserve(device, static_cast<std::uint64_t>(layout.ints()) * 4);
    if (!route_at || base > UINT64_MAX - device) return Refused("routed workspace overflow");
    result.preparation = MoeRoute(c_, ids, static_cast<std::int64_t>(E));
    TensorArena::Bind(result.preparation, base + *route_at);
    result.activation_offset = *route_at;
    result.activation_bytes = static_cast<std::uint64_t>(layout.ints()) * 4;
    if (auto checked = CheckMoeRoute(result.preparation); !checked) return checked;
    const auto read = [&](std::uint64_t from, std::uint64_t bytes, std::uint64_t& offset) -> bool {
      const auto at = reserve(host, bytes);
      if (!at) return false;
      offset = *at;
      result.layout.readback.push_back({from, *at, bytes});
      return true;
    };
    auto& r = result.layout;
    const auto prepared = base + *route_at;
    const auto id_address = reinterpret_cast<std::uintptr_t>(ids->data);
    const auto id_row = shape.used * sizeof(std::int32_t);
    std::uint64_t id_extent = 0;
    if (__builtin_mul_overflow(shape.tokens - 1, static_cast<std::uint64_t>(ids->nb[1]),
                               &id_extent) ||
        __builtin_add_overflow(id_extent, id_row, &id_extent) || id_extent > ggml_nbytes(ids) ||
        id_extent > UINT64_MAX - id_address)
      return Refused("routed IDs source extent overflow");
    if (id_address < base || id_address - base > out_.extent ||
        id_extent > out_.extent - (id_address - base))
      return Refused("actual routed IDs escaped the placed activation extent");
    if (!read(id_address, P * 4, r.ids)) return Refused("routed IDs readback overflow");
    if (shape.tokens > 1 && ids->nb[1] != id_row) {
      auto& copy = r.readback.back();
      copy.bytes = id_row;
      copy.rows = shape.tokens;
      copy.device_stride = ids->nb[1];
    }
    if (!read(prepared + (static_cast<std::uint64_t>(moe::RouteLayout::offsets()) * 4), (E + 1) * 4,
              r.offsets) ||
        !read(prepared + (static_cast<std::uint64_t>(layout.position()) * 4), P * 4, r.position) ||
        !read(prepared + (static_cast<std::uint64_t>(layout.token()) * 4), P * 4, r.token) ||
        !read(prepared + (static_cast<std::uint64_t>(layout.expert()) * 4), P * 4, r.expert))
      return Refused("routed readback extent overflow");
    SelectedRouteBuffers buffers;
    const auto uploaded = [&](std::uint64_t bytes, std::uint64_t& h, std::uint64_t& d) -> bool {
      const auto at = reserve(host, bytes);
      const auto to = reserve(device, bytes);
      if (!at || !to || base > UINT64_MAX - device) return false;
      h = *at;
      d = base + *to;
      result.uploads.push_back({d, h, bytes});
      return true;
    };
    if (!uploaded((E + 1) * 4, r.work_offsets, buffers.offsets) ||
        !uploaded(P * 4, r.work_tokens, buffers.tokens) ||
        !uploaded(P * 4, r.work_slots, buffers.slots))
      return Refused("routed worklist workspace overflow");
    const auto seen = reserve(host, P);
    if (!seen) return Refused("routed validation scratch overflow");
    r.seen = *seen;
    for (const auto index : group.calls) {
      auto& call = *out_.selected[index].call;
      std::uint64_t at = 0;
      if (!uploaded(call.route_descriptor_bytes(), at, buffers.descriptors))
        return Refused("routed descriptors overflow");
      if (auto bound = call.RouteBuffers(buffers); !bound) return bound;
      result.descriptors.emplace_back(index, at);
    }
    r.host_bytes = host;
    if (!in_.addresses.measuring() && device > in_.addresses.activation_bytes)
      return Refused("routed workspace exceeds the paid activation placement");
    result.layout.host_offset = out_.routed_pinned_bytes;
    if (__builtin_add_overflow(out_.routed_pinned_bytes, host, &out_.routed_pinned_bytes) ||
        out_.routed_pinned_bytes > (1ULL << 40))
      return Refused("aggregate routed pinned storage overflow");
    // Stable source-relative layout, not mutable process addresses. Measuring
    // and bound plans must preserve every group slice and physical copy pitch.
    identity.Update(std::format("{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{};", r.host_offset, r.host_bytes,
                                r.ids, r.offsets, r.position, r.token, r.expert, r.work_offsets,
                                r.work_tokens, r.work_slots, r.seen, ids->nb[1]));
    for (const auto& copy : r.readback) {
      identity.Update(std::format("r:{}:{}:{}:{}:{};", copy.device - base, copy.host_offset,
                                  copy.bytes, copy.rows, copy.device_stride));
    }
    for (const auto& copy : result.uploads)
      identity.Update(std::format("u:{}:{}:{};", copy.device - base, copy.host_offset, copy.bytes));
    for (const auto& [index, offset] : result.descriptors)
      identity.Update(std::format("d:{}:{};", index, offset));
    out_.routing.push_back(std::move(result));
  }
  const auto base = in_.addresses.measuring() ? kDistinct : in_.addresses.activations;
  out_.tensors.push_back({base + out_.extent, device - out_.extent, ir::Role::kActivation, false});
  out_.rebinding.uses.push_back(nullptr);  // the routed workspace tail: no descriptor, never moved
  out_.extent = device;
  out_.routing_identity = identity.Finish();
  return {};
}

// Capabilities describe shape/format metadata. The actual local fast
// launches additionally prove their bound strides, addresses and aliasing:
// after a lowering's final binding and after each rebinding (J1c).
std::expected<void, KernelFailure> CheckBoundLaunches(const GraphPlan& plan, bool measuring) {
  for (const auto& step : plan.steps) {
    std::expected<void, KernelFailure> valid;
    if (step.implementation == kDsv4HcPostNormF16Name) {
      if (step.nodes.size() != 2) return Refused("an HC post/norm pair without both outputs");
      valid = CheckDsv4HcPostNormF16(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kDsv4HcPostExpertsNormF16Name) {
      if (step.nodes.size() != 4) return Refused("an HC post experts/norm without four nodes");
      valid =
          CheckDsv4HcPostExpertsNormF16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kRmsNormMulF16Name ||
               step.implementation == kRmsNormMulF16ElideName) {
      if (step.nodes.size() != 3) return Refused("a norm/F16 conversion without its three nodes");
      if (!measuring) valid = CheckRmsNormMulF16(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRmsNormMulBf16Name ||
               step.implementation == kRmsNormMulBf16ElideName) {
      if (step.nodes.size() != 3) return Refused("a norm/BF16 conversion without its three nodes");
      if (!measuring) valid = CheckRmsNormMulBf16(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRmsNormMulQ8Name ||
               step.implementation == kRmsNormMulQ8ElideName) {
      if (step.nodes.size() != 3) return Refused("a norm/Q8_1 fusion without its three nodes");
      if (!measuring) valid = CheckRmsNormMulQ8(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRmsNormScaleMulBf16Name) {
      if (step.nodes.size() != 4)
        return Refused("a scaled norm/BF16 conversion without its four nodes");
      if (!measuring)
        valid =
            CheckRmsNormScaleMulBf16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kConcatRowsName || step.implementation == kConcatBf16Name) {
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckConcatRows(cnodes, step.implementation == kConcatBf16Name);
      }
    } else if (step.implementation == kNormAddNormBf16Name) {
      if (step.nodes.size() != 6)
        return Refused("a post-norm-add/pre-norm-BF16 step without its six nodes");
      if (!measuring)
        valid = CheckNormAddNormBf16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3],
                                     step.nodes[4], step.nodes[5]);
    } else if (step.implementation == kNormAddNormF32Name) {
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckNormAddNormF32(cnodes);
      }
    } else if (step.implementation == kBatchBf16ToF32Name) {
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckBatchBf16ToF32(cnodes);
      }
    } else if (step.implementation == kGemmBf16SiblingsMmaName) {
      if (step.nodes.size() < 2 || step.nodes.size() > 4) return Refused("invalid BF16 siblings");
      if (!measuring) valid = CheckCompactSiblings(step.nodes);
    } else if (step.implementation == kSoftcapName) {
      if (!SoftcapPairs(step.nodes)) return Refused("invalid softcap fusion");
      if (!measuring) valid = CheckSoftcap(step.nodes);
    } else if (step.implementation == kNormRopeName || step.implementation == kNormRopeScaleName) {
      const bool scaled = step.implementation == kNormRopeScaleName;
      if (step.nodes.size() != (scaled ? 3U : 2U)) return Refused("incorrect norm/RoPE node count");
      if (!measuring)
        valid = CheckNormRope(step.nodes[0], step.nodes[1], scaled ? step.nodes[2] : nullptr);
    } else if (step.implementation == kGemmaNormRopeScaleName) {
      if (step.nodes.size() != 4) return Refused("a norm/RoPE/scale step without its four nodes");
      if (!measuring)
        valid = CheckGemmaNormRopeScale(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kNormAddNormScaleBf16Name) {
      if (step.nodes.size() != 7)
        return Refused("a post-norm-add/scaled-norm-BF16 step without its seven nodes");
      if (!measuring)
        valid =
            CheckNormAddNormScaleBf16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3],
                                      step.nodes[4], step.nodes[5], step.nodes[6]);
    } else if (step.implementation == kParallelPostNormName) {
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckParallelPostNorm(cnodes);
      }
    } else if (step.implementation == kNormAddDualNormBf16Name) {
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckNormAddDualNormBf16(cnodes);
      }
    } else if (step.implementation == kFusedL2ClipName) {
      if (step.nodes.size() < 2 || step.nodes.size() > 5)
        return Refused("a fused-l2-clip step without 2..5 nodes");
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckFusedL2Clip(cnodes);
      }
    } else if (step.implementation == kShortConvKvPrepName) {
      if (step.nodes.size() < 2 || step.nodes.size() > kShortConvKvPrepMaxNodes)
        return Refused("a short-conv-kv-prep step without 2..16 nodes");
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckShortConvKvPrep(cnodes);
      }
    } else if (step.implementation == kQsaOwnersPoolStoreName) {
      if (step.nodes.size() < 4 || step.nodes.size() > 2 * kQsaOwnersPoolStoreMax ||
          (step.nodes.size() & 1U) != 0U)
        return Refused("a qsa-owners-pool-store step without 2..16 store/pool pairs");
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        valid = CheckQsaOwnersPoolStore(cnodes);
      }
    } else if (step.implementation == kRmsNormMulMoeQuantizeName) {
      if (step.nodes.size() != 3)
        return Refused("a norm/MoE-quantize step without its three nodes");
      if (!measuring)
        valid = CheckRmsNormMulMoeQuantize(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRopeScaledF16Name) {
      if (step.nodes.size() != 1) return Refused("an F16 scaled-RoPE step without its node");
      if (!measuring) valid = CheckRopeScaledF16(step.nodes[0]);
    } else if (step.implementation == kRmsNormMulRopeScaledName) {
      if (step.nodes.size() != 3) return Refused("a norm/scaled-RoPE step without its three nodes");
      if (!measuring)
        valid = CheckRmsNormMulRopeScaled(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRmsNormMulRopeScaledF16Name) {
      if (step.nodes.size() != 3)
        return Refused("an F16 norm/scaled-RoPE step without its three nodes");
      if (!measuring)
        valid = CheckRmsNormMulRopeScaledF16(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kFlashAttnFa2OutName) {
      if (step.nodes.size() != 2) return Refused("an FA2 half-output step without its two nodes");
      if (!measuring) valid = CheckFlashAttnFa2Out(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kFlashAttnFa2F16QName) {
      if (step.nodes.size() != 1) return Refused("an FA2 F16-Q step without its node");
      if (!measuring) valid = CheckFlashAttnFa2F16Q(step.nodes[0]);
    } else if (step.implementation == kFlashAttnFa2F16QOutName) {
      if (step.nodes.size() != 2)
        return Refused("an FA2 F16-Q half-output step without its two nodes");
      if (!measuring) valid = CheckFlashAttnFa2F16QOut(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kLayerNormAffineName) {
      if (step.nodes.size() != 3)
        return Refused("a layer-norm-affine step without its three nodes");
      if (!measuring) valid = CheckLayerNormAffine(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kAddLayerNormAffineName) {
      if (step.nodes.size() < 4 || step.nodes.size() > 6)
        return Refused("an add-layer-norm-affine step without its four to six nodes");
      if (!measuring) {
        const bool has_scale = step.nodes[0] != nullptr && step.nodes[0]->op == GGML_OP_MUL;
        const bool has_bf16 =
            step.nodes.back() != nullptr && LlmpOpOf(step.nodes.back()) == LlmpOp::kBf16;
        const std::size_t expected = 4 + (has_scale ? 1 : 0) + (has_bf16 ? 1 : 0);
        if (step.nodes.size() != expected)
          return Refused("an add-layer-norm-affine step with mismatched node count");
        const std::size_t off = has_scale ? 1 : 0;
        valid = CheckAddLayerNormAffine(step.nodes[off], step.nodes[off + 1], step.nodes[off + 2],
                                        step.nodes[off + 3], has_scale ? step.nodes[0] : nullptr,
                                        has_bf16 ? step.nodes.back() : nullptr);
      }
    } else if (step.implementation == kAddBiasGeluErfName) {
      if (step.nodes.size() != 2) return Refused("an add-bias-gelu-erf step without its two nodes");
      if (!measuring) valid = CheckAddBiasGeluErf(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kMulMatCublasBiasName) {
      if (step.nodes.size() != 2 && step.nodes.size() != 3)
        return Refused("a mul-mat-cublas-bias step without its two or three nodes");
      if (!measuring)
        valid = CheckMulMatCublasBias(step.nodes[0], step.nodes[1],
                                      step.nodes.size() == 3 ? step.nodes[2] : nullptr);
    } else if (step.implementation == kQkvCublasF16Name) {
      if (step.nodes.size() != 5 && step.nodes.size() != 7 && step.nodes.size() != 9 &&
          step.nodes.size() != 11)
        return Refused("a qkv-cublas-f16 step without its five, seven, nine, or eleven nodes");
      if (!measuring) {
        const bool has_kv = step.nodes.size() == 7 || step.nodes.size() == 11;
        const bool has_ln = step.nodes.size() == 9 || step.nodes.size() == 11;
        const std::size_t ln_off = has_kv ? 7 : 5;
        valid = CheckQkvCublasF16(
            step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3], step.nodes[4],
            has_kv ? step.nodes[5] : nullptr, has_kv ? step.nodes[6] : nullptr,
            has_ln ? step.nodes[ln_off] : nullptr, has_ln ? step.nodes[ln_off + 1] : nullptr,
            has_ln ? step.nodes[ln_off + 2] : nullptr, has_ln ? step.nodes[ln_off + 3] : nullptr);
      }
    } else if (step.implementation == kAddVec4Name) {
      if (step.nodes.size() != 1) return Refused("an add-vec4 step without its node");
      if (!measuring) valid = CheckAddVec4(step.nodes[0]);
    } else if (step.implementation == kBiasGeluMulMatBiasName) {
      if (step.nodes.size() != 4)
        return Refused("a bias-gelu-mul-mat-bias step without its four nodes");
      if (!measuring)
        valid = CheckBiasGeluMulMatBias(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kCopy3dF16Name) {
      if (step.nodes.size() != 2) return Refused("a copy3d-f16 step without its two nodes");
      if (!measuring) valid = CheckCopy3dF16(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kMulMatTransposedWName) {
      if (step.nodes.size() != 2)
        return Refused("a mul-mat-transposed-w step without its two nodes");
      if (!measuring) valid = CheckMulMatTransposedW(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kTransposeAddTransposeName) {
      if (step.nodes.size() != 3)
        return Refused("a transpose-add-transpose step without its three nodes");
      if (!measuring)
        valid = CheckTransposeAddTranspose(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kMulMatF16VecBiasName) {
      if (step.nodes.size() != 2)
        return Refused("a mul-mat-f16-vec-bias step without its two nodes");
      if (!measuring) valid = CheckMulMatF16VecBias(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kMlpGeluF16Name) {
      if (step.nodes.size() != 5 && step.nodes.size() != 9)
        return Refused("an mlp-gelu-f16 step without its five or nine nodes");
      if (!measuring) {
        const bool has_ln = step.nodes.size() == 9;
        valid = CheckMlpGeluF16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3],
                                step.nodes[4], has_ln ? step.nodes[5] : nullptr,
                                has_ln ? step.nodes[6] : nullptr, has_ln ? step.nodes[7] : nullptr,
                                has_ln ? step.nodes[8] : nullptr);
      }
    } else if (step.implementation == kClampBf16Name) {
      if (step.nodes.size() != 2) return Refused("a clamp-bf16 step without its two nodes");
      if (!measuring) valid = CheckClampBf16(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kAddBf16Name) {
      if (step.nodes.size() != 2) return Refused("an add-bf16 step without its two nodes");
      if (!measuring) valid = CheckAddBf16(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kMulAddName) {
      if (step.nodes.size() != 2) return Refused("a mul-add step without its two nodes");
      if (!measuring) valid = CheckMulAdd(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kConcatSwiGluBf16Name) {
      if (step.nodes.size() != 3) return Refused("a concat-swiglu-bf16 step without its 3 nodes");
      if (!measuring) valid = CheckConcatSwiGluBf16(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kConcatVec4Name) {
      if (step.nodes.size() != 1) return Refused("a concat-vec4 step without its node");
      if (!measuring) valid = CheckConcatVec4(step.nodes[0]);
    } else if (step.implementation == kLnModShiftName) {
      if (step.nodes.size() != 2 && step.nodes.size() != 3)
        return Refused("a ln-mod-shift step without its 2 or 3 nodes");
      if (!measuring)
        valid = CheckLnModShift(step.nodes[0], step.nodes[1],
                                step.nodes.size() == 3 ? step.nodes[2] : nullptr);
    } else if (step.implementation == kMulAddLnModShiftName) {
      if (step.nodes.size() != 4 && step.nodes.size() != 5)
        return Refused("a mul-add-ln-mod-shift step without its 4 or 5 nodes");
      if (!measuring)
        valid = CheckMulAddLnModShift(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3],
                                      step.nodes.size() == 5 ? step.nodes[4] : nullptr);
    } else if (step.implementation == kClampRmsNormName) {
      if (step.nodes.size() != 2 && step.nodes.size() != 3)
        return Refused("a clamp-rms-norm step without its two or three nodes");
      if (!measuring)
        valid = CheckClampRmsNorm(step.nodes[0], step.nodes[1],
                                  step.nodes.size() == 3 ? step.nodes[2] : nullptr);
    } else if (step.implementation == kGluClampBf16Name) {
      if (step.nodes.size() != 3 && step.nodes.size() != 5)
        return Refused("a glu-clamp-bf16 step without its three or five nodes");
      if (!measuring) {
        if (step.nodes.size() == 5) {
          valid = CheckGluClampBf16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3],
                                    step.nodes[4]);
        } else {
          valid = CheckGluClampBf16(nullptr, nullptr, step.nodes[0], step.nodes[1], step.nodes[2]);
        }
      }
    } else if (step.implementation == kAttentionTf32) {
      if (step.nodes.size() != 1 && step.nodes.size() != 2)
        return Refused("a tf32 flash attention step without its one or two nodes");
      if (!measuring)
        valid = CheckAttentionTf32(step.nodes[0], step.nodes.size() == 2 ? step.nodes[1] : nullptr);
    } else if (step.implementation == kRope2dName) {
      if (step.nodes.size() < 2 || step.nodes.size() > 6)
        return Refused("a multi-axis rope step without its 2 to 6 nodes");
      if (!measuring) {
        const bool has_lead = step.nodes.front()->op == GGML_OP_CONT;
        const std::size_t first_rope = has_lead ? 1U : 0U;
        const bool has_tail =
            step.nodes.size() > first_rope + 1U &&
            (step.nodes.back()->op == GGML_OP_CONT || step.nodes.back()->op == GGML_OP_CPY);
        const std::size_t n_ropes = step.nodes.size() - first_rope - (has_tail ? 1U : 0U);
        std::vector<const ggml_tensor*> ropes(n_ropes);
        for (std::size_t r = 0; r < n_ropes; ++r) ropes[r] = step.nodes[first_rope + r];
        valid = CheckRopeNd(ropes, has_tail ? step.nodes.back() : nullptr,
                            has_lead ? step.nodes.front() : nullptr);
      }
    } else if (step.implementation == kQkvBiasRopeName) {
      if (step.nodes.size() < 2 || step.nodes.size() > 7)
        return Refused("a qkv bias/rope step without its 2 to 7 nodes");
      if (!measuring) {
        std::array<const ggml_tensor*, 7> cnodes{};
        for (std::size_t r = 0; r < step.nodes.size(); ++r) cnodes[r] = step.nodes[r];
        valid =
            CheckQkvBiasRope(std::span<const ggml_tensor* const>(cnodes.data(), step.nodes.size()));
      }
    } else if (step.implementation == kAddRmsNormMulName) {
      if (step.nodes.size() != 3) return Refused("an add/norm fusion without its three nodes");
      if (!measuring) valid = CheckAddRmsNormMul(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kRmsNormMulVec256Name) {
      if (step.nodes.size() != 2) return Refused("a vec256 rms_norm_mul without its two nodes");
      if (!measuring) valid = CheckRmsNormMulVec256(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kRmsNormVec256Name) {
      if (step.nodes.size() != 1) return Refused("a vec256 rms_norm without its node");
      if (!measuring) valid = CheckRmsNormVec256(step.nodes[0]);
    } else if (step.implementation == kAddRmsNormMulBf16Name ||
               step.implementation == kAddRmsNormMulBf16ElideName) {
      if (step.nodes.size() != 4)
        return Refused("an add/norm/BF16 conversion without its four nodes");
      if (!measuring)
        valid = CheckAddRmsNormMulBf16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kAddRmsNormMulF16Name ||
               step.implementation == kAddRmsNormMulF16ElideName) {
      if (step.nodes.size() != 4)
        return Refused("an add/norm/F16 conversion without its four nodes");
      if (!measuring)
        valid = CheckAddRmsNormMulF16(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kAddRmsNormMulQ8Name ||
               step.implementation == kAddRmsNormMulQ8ElideName) {
      if (step.nodes.size() != 4) return Refused("an add/norm/Q8_1 fusion without its four nodes");
      if (!measuring)
        valid = CheckAddRmsNormMulQ8(step.nodes[0], step.nodes[1], step.nodes[2], step.nodes[3]);
    } else if (step.implementation == kAddSoftplusMulName) {
      if (step.nodes.size() != 3)
        return Refused("an add/softplus/mul triple without its three nodes");
      if (!measuring) valid = CheckAddSoftplusMul(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kSigmoidMulName) {
      if (step.nodes.size() != 2) return Refused("a sigmoid/mul pair without its two nodes");
      if (!measuring) valid = CheckSigmoidMul(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kSigmoidMulBf16Name) {
      if (step.nodes.size() != 3)
        return Refused("a sigmoid/mul/BF16 triple without its three nodes");
      if (!measuring) valid = CheckSigmoidMulBf16(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kDualRmsNormConcatBf16Name) {
      if (step.nodes.size() != 2)
        return Refused("a dual rms norm concat/BF16 pair without its two nodes");
      if (!measuring) valid = CheckDualRmsNormConcatBf16(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kSsmOwnersConvScanName) {
      if (step.nodes.size() != 2)
        return Refused("an SSM owners conv/scan pair without its two nodes");
      if (!measuring) valid = CheckSsmOwnersConvScan(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kGdnOwnersStepNormGateName) {
      if (step.nodes.size() != 2)
        return Refused("a GDN owners step/norm_gate pair without its two nodes");
      if (!measuring) valid = CheckGdnOwnersStepNormGate(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kGdnStepNormGateName) {
      if (step.nodes.size() != 2) return Refused("a GDN step/norm_gate pair without its two nodes");
      if (!measuring) valid = CheckGdnStepNormGate(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kKdaChunkNormGateName) {
      if (step.nodes.size() != 2)
        return Refused("a KDA chunk/norm_gate pair without its two nodes");
      if (!measuring) valid = CheckKdaChunkNormGate(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kKdaDecayChunkName) {
      if (step.nodes.size() != 2) return Refused("a KDA decay/chunk pair without its two nodes");
      if (!measuring) valid = CheckKdaDecayChunk(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kKdaDecayChunkNormGateName) {
      if (step.nodes.size() != 3)
        return Refused("a KDA decay/chunk/norm_gate triple without its three nodes");
      if (!measuring)
        valid = CheckKdaDecayChunkNormGate(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kKdaConvDecayChunkName) {
      if (step.nodes.size() != 2 && step.nodes.size() != 3)
        return Refused("a KDA conv/decay/chunk step without its two or three nodes");
      if (!measuring) {
        valid = step.nodes.size() == 2
                    ? CheckKdaConvDecayChunk(step.nodes[0], nullptr, step.nodes[1])
                    : CheckKdaConvDecayChunk(step.nodes[0], step.nodes[1], step.nodes[2]);
      }
    } else if (step.implementation == kKdaConvDecayChunkNormGateName) {
      if (step.nodes.size() != 3 && step.nodes.size() != 4)
        return Refused("a KDA conv/decay/chunk/norm_gate step without its three or four nodes");
      if (!measuring) {
        valid = step.nodes.size() == 3
                    ? CheckKdaConvDecayChunkNormGate(step.nodes[0], nullptr, step.nodes[1],
                                                     step.nodes[2])
                    : CheckKdaConvDecayChunkNormGate(step.nodes[0], step.nodes[1], step.nodes[2],
                                                     step.nodes[3]);
      }
    } else if (step.implementation == kKdaOwnersStepFusedName) {
      if (step.nodes.size() != 2 && step.nodes.size() != 3)
        return Refused("a fused KDA owners step without its two or three nodes");
      if (!measuring) {
        if (step.nodes.size() == 2) {
          const bool is_decay =
              step.nodes[0] != nullptr && LlmpOpOf(step.nodes[0]) == LlmpOp::kKdaDecayGate;
          valid = CheckKdaOwnersStepFused(is_decay ? step.nodes[0] : nullptr,
                                          is_decay ? nullptr : step.nodes[0], step.nodes[1]);
        } else {
          valid = CheckKdaOwnersStepFused(step.nodes[0], step.nodes[1], step.nodes[2]);
        }
      }
    } else if (step.implementation == kMoeCombineAddName) {
      if (step.nodes.size() != 2) return Refused("a MoE combine/add pair without its two nodes");
      if (!measuring) valid = CheckMoeCombineAdd(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kHcPrepBf16OutName ||
               step.implementation == kHcPrepBf16Name || step.implementation == kHcPrepBf16InName) {
      if (step.nodes.size() != 1) return Refused("a compact BF16 hc_prep step without its node");
      if (!measuring) {
        const bool bf16_in = step.implementation != kHcPrepBf16OutName;
        const bool bf16_out = step.implementation != kHcPrepBf16InName;
        valid = CheckHcPrepBf16(step.nodes[0], bf16_in, bf16_out);
      }
    } else if (step.implementation == kMoeCombineHcName ||
               step.implementation == kMoeCombineHcBf16OutName ||
               step.implementation == kMoeCombineHcBf16Name ||
               step.implementation == kMoeCombineHcBf16InName) {
      if (step.nodes.size() != 2) return Refused("a MoE combine/hc pair without its two nodes");
      if (!measuring) valid = CheckMoeCombineHc(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kMoeCombineHcPrepName ||
               step.implementation == kMoeCombineHcPrepBf16OutName ||
               step.implementation == kMoeCombineHcPrepBf16Name ||
               step.implementation == kMoeCombineHcPrepBf16InName) {
      if (step.nodes.size() != 2)
        return Refused("a MoE combine/hc_prep pair without its two nodes");
      if (!measuring) valid = CheckMoeCombineHcPrep(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kHcCorridorTiledName ||
               step.implementation == kHcCorridorTiledBf16OutName ||
               step.implementation == kHcCorridorTiledBf16Name ||
               step.implementation == kHcCorridorTiledBf16InName) {
      if (step.nodes.size() < 4 || step.nodes.size() > 6)
        return Refused("a tiled HC corridor step without its 4 to 6 nodes");
      if (!measuring) {
        std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
        const bool bf16_in = step.implementation == kHcCorridorTiledBf16Name ||
                             step.implementation == kHcCorridorTiledBf16InName;
        const bool bf16_out = step.implementation == kHcCorridorTiledBf16Name ||
                              step.implementation == kHcCorridorTiledBf16OutName;
        valid = CheckHcCorridorTiled(cnodes, bf16_in, bf16_out);
      }
    } else if (step.implementation == kHcCorridorElidedName) {
      if (step.nodes.size() != 1 || step.nodes[0] == nullptr)
        return Refused("an elided HC corridor step without its node");
    } else if (step.implementation == kVecQGluQ8Name) {
      if (step.nodes.size() != 2) return Refused("a vecq GLU/Q8_1 pair without its two nodes");
      if (!measuring) valid = CheckVecQGluQ8(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kRelu2Mxfp8QuantizeName) {
      if (step.nodes.size() != 2)
        return Refused("a relu2/mxfp8_quantize pair without its two nodes");
      if (!measuring) valid = CheckRelu2Mxfp8Quantize(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kGemvBf16HcLoName) {
      if (step.nodes.size() != 2) return Refused("a GemvBf16/hc_lo pair without its two nodes");
      if (!measuring) valid = CheckGemvBf16HcLo(step.nodes[0], step.nodes[1]);
    } else if (step.implementation == kVecQSiblingsName) {
      if (step.nodes.size() < 2 || step.nodes.size() > static_cast<std::size_t>(kVecQSiblingsMax))
        return Refused("a vecq.siblings fusion without its 2 to 3 nodes");
      if (!measuring) valid = CheckVecQSiblings(step.nodes);
    } else if (step.implementation == kBlockMixDualRmsNormConcatName) {
      if (step.nodes.size() != 2)
        return Refused("a block_mix/dual_rms_norm_concat fusion without its 2 nodes");
      if (!measuring) valid = CheckBlockMixDualRmsNormConcat(step.nodes[0], step.nodes[1], nullptr);
    } else if (step.implementation == kBlockMixDualRmsNormConcatBf16Name) {
      if (step.nodes.size() != 3)
        return Refused("a block_mix/dual_rms_norm_concat_bf16 fusion without its 3 nodes");
      if (!measuring)
        valid = CheckBlockMixDualRmsNormConcat(step.nodes[0], step.nodes[1], step.nodes[2]);
    } else if (step.implementation == kBlockMixRmsNormName ||
               step.implementation == kBlockMixRmsNormElideName ||
               step.implementation == kBlockMixRmsNormBf16ElideName) {
      if (step.nodes.size() < 2 || step.nodes.size() > 13)
        return Refused("a block_mix/rms_norm fusion without its 2 to 13 nodes");
      if (!measuring) {
        std::array<const ggml_tensor*, 13> cnodes{};
        for (std::size_t r = 0; r < step.nodes.size(); ++r) cnodes[r] = step.nodes[r];
        const bool emit_mix = step.implementation == kBlockMixRmsNormName;
        const bool emit_f32 = step.implementation != kBlockMixRmsNormBf16ElideName;
        valid = CheckBlockMixRmsNorm(
            std::span<const ggml_tensor* const>(cnodes.data(), step.nodes.size()), emit_mix,
            emit_f32);
      }
    } else if (step.nodes.size() == 1) {
      const auto* node = step.nodes[0];
      if (!measuring && step.implementation == kGatedDeltaNetLanesName) {
        valid = CheckGatedDeltaNetLanes(node);
      } else if (!measuring && step.implementation == kGatedDeltaNetChunkedName) {
        valid = CheckGatedDeltaNetChunked(node);
      } else if (!measuring && step.implementation == kGatedDeltaNetColumnsName) {
        valid = CheckGatedDeltaNetColumns(node);
      } else if (!measuring && step.implementation == kKdaStepName) {
        valid = CheckKdaStep(node);
      } else if (!measuring && step.implementation == kKdaChunkName) {
        valid = CheckKdaChunk(node);
      } else if (!measuring && step.implementation == kKdaFusedStepName) {
        valid = CheckKdaFusedStep(node);
      } else if (!measuring && step.implementation == kKdaFusedChunkName) {
        valid = CheckKdaFusedChunk(node);
      } else if (!measuring && step.implementation == kGatedDeltaNetName) {
        valid = CheckGatedDeltaNet(node);
      } else if (!measuring && step.implementation == kGdnRectName) {
        valid = CheckGatedDeltaNetRect(node);
      } else if (!measuring && step.implementation == kSsmConvName) {
        valid = CheckSsmConv(node);
      } else {
        switch (LlmpOpOf(node)) {
          case LlmpOp::kMoeRouter:
            valid = CheckMoeRouter(node);
            break;
          case LlmpOp::kMoeGlu:
            valid = CheckMoeGlu(node);
            break;
          case LlmpOp::kMoeCombine:
            valid = CheckMoeCombine(node);
            break;
          case LlmpOp::kDsv4Route:
            valid = CheckDsv4Route(node);
            break;
          case LlmpOp::kVideoRope:
            valid = CheckVideoRope(node);
            break;
          case LlmpOp::kDsv4Combine:
            valid = CheckDsv4Combine(node);
            break;
          case LlmpOp::kGdnConv:
            valid = CheckGdnConv(node);
            break;
          case LlmpOp::kGdnHistory:
            valid = CheckGdnHistory(node);
            break;
          case LlmpOp::kGdnStep:
            valid = CheckGdnStep(node);
            break;
          case LlmpOp::kKdaFusedStep:
            valid = CheckKdaFusedStep(node);
            break;
          case LlmpOp::kGdnOwnersConv:
            valid = CheckGdnOwnersConv(node);
            break;
          case LlmpOp::kPleMix:
            valid = CheckPleMix(node);
            break;
          case LlmpOp::kGdnOwnersStep:
            valid = CheckGdnOwnersStep(node);
            break;
          case LlmpOp::kKdaOwnersStep:
            valid = CheckKdaOwnersStep(node);
            break;
          case LlmpOp::kGdnOwnersCommitHist:
            valid = CheckGdnOwnersCommitHist(node);
            break;
          case LlmpOp::kGdnOwnersCommitStep:
            valid = CheckGdnOwnersCommitStep(node);
            break;
          case LlmpOp::kKdaOwnersCommitStep:
            valid = CheckKdaOwnersCommitStep(node);
            break;
          case LlmpOp::kQ16_0Decode:
            valid = CheckQ16_0Decode(node);
            break;
          case LlmpOp::kQ16_0Store:
            valid = CheckQ16_0Store(node);
            break;
          case LlmpOp::kMlaKvPrep:
            valid = CheckMlaKvPrep(node);
            break;
          case LlmpOp::kIndexerSparseMask:
            valid = CheckIndexerSparseMask(node);
            break;
          case LlmpOp::kGdnChunk:
            valid = CheckGdnChunk(node);
            break;
          case LlmpOp::kGdnGateProducts:
            valid = CheckGdnGateProducts(node);
            break;
          case LlmpOp::kSsmScan:
            valid = CheckSsmScan(node);
            break;
          case LlmpOp::kSsmDt:
            valid = CheckSsmDt(node);
            break;
          case LlmpOp::kSsmGateNorm:
            valid = CheckSsmGateNorm(node);
            break;
          case LlmpOp::kSsmChunk:
            valid = CheckSsmChunk(node);
            break;
          case LlmpOp::kSsmOwnersConv:
            valid = CheckSsmOwnersConv(node);
            break;
          case LlmpOp::kSsmOwnersScan:
            valid = CheckSsmOwnersScan(node);
            break;
          case LlmpOp::kGatedDeltaNetRect:
            valid = CheckGatedDeltaNetRect(node);
            break;
          case LlmpOp::kGdnGates:
            valid = CheckGdnGates(node);
            break;
          case LlmpOp::kGdnNormGate:
            valid = CheckGdnNormGate(node);
            break;
          case LlmpOp::kKdaDecayGate:
            valid = CheckKdaDecayGate(node);
            break;
          case LlmpOp::kSelect:
            valid = CheckSelect(node);
            break;
          case LlmpOp::kRelativeBias:
            valid = CheckRelativeBias(node);
            break;
          case LlmpOp::kFwht:
            valid = CheckFwht(node);
            break;
          case LlmpOp::kSwiGluSoftcap:
            valid = CheckSwiGluSoftcap(node);
            break;
          case LlmpOp::kBlockMix:
            valid = CheckBlockMix(node);
            break;
          case LlmpOp::kWriteSlots:
            valid = CheckWriteSlots(node);
            break;
          case LlmpOp::kDualRmsNormConcat:
            valid = CheckDualRmsNormConcat(node);
            break;
          case LlmpOp::kTanhGateMix:
            valid = CheckTanhGateMix(node);
            break;
          case LlmpOp::kDualGateProjTanhMix:
            valid = CheckDualGateProjTanhMix(node);
            break;
          case LlmpOp::kL2Clip:
            valid = CheckL2Clip(node);
            break;
          case LlmpOp::kLlama4QueryScale:
            valid = CheckLlama4QueryScale(node);
            break;
          case LlmpOp::kDsaKvStoreFp8Ds:
            valid = CheckDsaKvStoreFp8Ds(node);
            break;
          case LlmpOp::kDsaIndexerStoreFp8:
            valid = CheckDsaIndexerStoreFp8(node);
            break;
          case LlmpOp::kDsaIndexerSelectFp8:
            valid = CheckDsaIndexerSelectFp8(node);
            break;
          case LlmpOp::kDsaSparseMqaFp8Ds:
            valid = CheckDsaSparseMqaFp8Ds(node);
            break;
          case LlmpOp::kGdpRecurrenceF32:
            valid = CheckGdpRecurrenceF32(node);
            break;
          case LlmpOp::kRelu2:
            valid = CheckRelu2(node);
            break;
          case LlmpOp::kClampedRelu2:
            valid = CheckClampedRelu2(node);
            break;
          case LlmpOp::kWideReadNorm:
            valid = CheckWideReadNorm(node);
            break;
          case LlmpOp::kWideWrite:
            valid = CheckWideWrite(node);
            break;
          case LlmpOp::kShortConv:
            valid = CheckShortConv(node);
            break;
          case LlmpOp::kGatedShortConv:
            valid = CheckGatedShortConv(node);
            break;
          case LlmpOp::kDynamicConv:
            valid = CheckDynamicConv(node);
            break;
          case LlmpOp::kBiasedAttn:
            valid = CheckBiasedAttn(node);
            break;
          case LlmpOp::kStatelessAttn:
            valid = CheckStatelessAttn(node);
            break;
          case LlmpOp::kDsv4LidTopK:
            valid = CheckDsv4LidTopK(node);
            break;
          case LlmpOp::kDsv4SparseMask:
            valid = CheckDsv4SparseMask(node);
            break;
          case LlmpOp::kFp4IndexScore:
            valid = CheckFp4IndexScore(node);
            break;
          case LlmpOp::kRoundedIndexScore:
            valid = CheckRoundedIndexScore(node);
            break;
          case LlmpOp::kDsv4QHead:
            valid = CheckDsv4QHead(node);
            break;
          case LlmpOp::kDsv4Compress:
            valid = CheckDsv4Compress(node);
            break;
          case LlmpOp::kSinkhorn:
            valid = CheckSinkhorn(node);
            break;
          case LlmpOp::kDsv4HcMix:
            valid = CheckDsv4HcMix(node);
            break;
          case LlmpOp::kDsv4HcPre:
            valid = CheckDsv4HcPre(node);
            break;
          case LlmpOp::kSinkhornCorridor:
            valid = CheckSinkhornCorridor(node);
            break;
          case LlmpOp::kDsv4OutA:
            valid = CheckDsv4OutA(node);
            break;
          case LlmpOp::kFlashAttnOwners:
            if (step.implementation == kFlashAttnOwnersCommonName) {
              valid = CheckFlashAttnOwnersCommonNode(node);
            } else if (step.implementation == kFlashAttnOwnersMlaName) {
              valid = CheckFlashAttnOwnersMlaNode(node);
            } else {
              valid = CheckFlashAttnOwnersNode(node);
            }
            break;
          default:
            break;
        }
      }
    }
    if (!valid) return std::unexpected(valid.error());
  }
  return {};
}

std::expected<LoweredStep, KernelFailure> Lowering::Run() {
  auto inventory = LowerConstructionOf(in_);
  if (!inventory) return std::unexpected(inventory.error());
  if (!std::ranges::equal(in_.io.inputs, g_.inputs()) ||
      !std::ranges::equal(in_.io.outputs, g_.outputs()))
    return Refused("lowering needs the graph's exact typed ports");
  if (in_.token && &in_.token->step.graph != &g_)
    return Refused("token metadata belongs to another graph");
  if (!in_.token) {
    // First stateless physical domain. No token/state operation can enter a
    // branch that interprets a StepShape, synthesized inputs or state spans.
    const auto planned_implementation = [&](const ir::Graph& graph,
                                            const ir::Node& node) -> std::string_view {
      if (&graph != &p_) return {};
      const auto at = std::ranges::find_if(
          p_.nodes(), [&](const ir::Node& candidate) { return &candidate == &node; });
      if (at == p_.nodes().end()) return {};
      const ir::NodeId id{static_cast<std::uint32_t>(at - p_.nodes().begin())};
      for (const planner::Selected& selected : plan_.steps) {
        if (selected.nodes.size() == 1 && selected.nodes.front() == id)
          return registry_.at(selected.implementation).name;
      }
      return {};
    };
    const auto supported = [&](const ir::Graph& graph, const ir::Node& n) {
      // Closed explicit-operand forms only: the existing VAE shortcut,
      // learned RMS scaling, the spatial channel norm, the sectioned head
      // norm and rotation, and the image's attention with its packed mask
      // and rotation table. Each uses the same validated primitive operands;
      // none consults token metadata, state, side-input builders or saves.
      // Owner attention likewise consumes explicit Q/mask/K/V sources through
      // MakeOwners; it neither resolves a segment to state nor synthesizes a
      // cache pointer. Index/placement retain every root dependency, and the
      // selected recipe still validates the complete physical carrier.
      if (n.key == ir::Fused(FusedKind::kDupUpAdd) ||
          n.key == ir::Fused(FusedKind::kRelativeWindowAttention) ||
          n.key == ir::Fused(FusedKind::kRmsNormMul) ||
          n.key == ir::Fused(FusedKind::kSpatialChannelNorm) ||
          n.key == ir::Fused(FusedKind::kGroupNorm) ||
          n.key == ir::Fused(FusedKind::kRmsNormMulRopeSections) ||
          n.key == ir::Fused(FusedKind::kAttentionMaskPack) ||
          n.key == ir::Fused(FusedKind::kRopeTable) ||
          n.key == ir::Fused(FusedKind::kQkAttention) ||
          n.key == ir::Fused(FusedKind::kOwnerAttention) ||
          n.key == ir::Fused(FusedKind::kLayerNormModulateSplit) ||
          n.key == ir::Fused(FusedKind::kGatedResidualSplit) ||
          n.key == ir::Fused(FusedKind::kGatedResidualModulateSplit) ||
          n.key == ir::Fused(FusedKind::kSsmScan) || n.key == ir::Fused(FusedKind::kSsmDt) ||
          n.key == ir::Fused(FusedKind::kSsmGateNorm) || n.key == ir::Fused(FusedKind::kSsmChunk) ||
          n.key == ir::Fused(FusedKind::kLstm) ||
          n.key == ir::Fused(FusedKind::kInstanceNormAffine) ||
          n.key == ir::Fused(FusedKind::kSnakeAlpha) || n.key == ir::Fused(FusedKind::kSnakeBeta) ||
          n.key == ir::Fused(FusedKind::kWeightNorm) || n.key == ir::Fused(FusedKind::kBlockMix) ||
          n.key == ir::Fused(FusedKind::kWriteSlots) ||
          n.key == ir::Fused(FusedKind::kDualRmsNormConcat) ||
          n.key == ir::Fused(FusedKind::kTanhGateMix) ||
          n.key == ir::Fused(FusedKind::kDualGateProjTanhMix) ||
          n.key == ir::Fused(FusedKind::kL2Clip) ||
          n.key == ir::Fused(FusedKind::kLlama4QueryScale) ||
          n.key == ir::Fused(FusedKind::kRelu2) || n.key == ir::Fused(FusedKind::kClampedRelu2) ||
          n.key == ir::Fused(FusedKind::kWideReadNorm) ||
          n.key == ir::Fused(FusedKind::kWideWrite) || n.key == ir::Fused(FusedKind::kShortConv) ||
          n.key == ir::Fused(FusedKind::kGatedShortConv) ||
          n.key == ir::Fused(FusedKind::kDynamicConv) ||
          n.key == ir::Fused(FusedKind::kBiasedAttention) ||
          n.key == ir::Fused(FusedKind::kOwnerBiasedAttention) ||
          n.key == ir::Fused(FusedKind::kStatelessAttention))
        return true;
      if (n.key == ir::Fused(FusedKind::kHcCombine))
        return planned_implementation(graph, n) == kHcCombineName;
      if (n.key == ir::Fused(FusedKind::kGdnGates))
        return planned_implementation(graph, n) == kGdnGatesName;
      if (n.key == ir::Fused(FusedKind::kGdnGateProducts))
        return planned_implementation(graph, n) == kGdnGateProductsName;
      if (n.key == ir::Fused(FusedKind::kGdnConv)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kGdnConvName;
      }
      if (n.key == ir::Fused(FusedKind::kGdnStep)) {
        if (n.Params<ir::GdnStepParams>().write) return false;
        if (&graph == &g_) return true;
        const std::string_view selected = planned_implementation(graph, n);
        return selected == kGdnStepName || selected == kKdaFusedStepName ||
               selected == kKdaFusedChunkName;
      }
      if (n.key == ir::Primitive(Op::kSsmConv)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kSsmConvName;
      }
      if (n.key == ir::Primitive(Op::kGatedDeltaNet)) {
        if (&graph == &g_) return true;
        const auto selected = planned_implementation(graph, n);
        return selected == kGatedDeltaNetLanesName || selected == kGatedDeltaNetChunkedName ||
               selected == kGatedDeltaNetColumnsName || selected == kKdaStepName ||
               selected == kKdaChunkName || selected == kGatedDeltaNetName ||
               selected == kGdnRectName;
      }
      if (n.key == ir::Fused(FusedKind::kHcNormPost))
        return planned_implementation(graph, n) == kDsv4HcPostNormF16Name;
      if (n.key == ir::Fused(FusedKind::kSinkhornHcInit))
        return planned_implementation(graph, n) == kSinkhornPreCorridorName;
      if (n.key == ir::Fused(FusedKind::kSinkhornHcPostPre))
        return planned_implementation(graph, n) == kSinkhornPostPreCorridorName;
      if (n.key == ir::Primitive(Op::kHcPost)) {
        if (&graph == &g_) return true;
        const auto selected = planned_implementation(graph, n);
        return selected == kHcPostName || selected == kDsv4HcPostNormF16Name;
      }
      if (n.key == ir::Fused(FusedKind::kNormGate)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kGdnNormGateName;
      }
      if (n.key == ir::Fused(FusedKind::kKdaDecayGate)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kKdaDecayGateName;
      }
      if (n.key == ir::Fused(FusedKind::kAddId)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == "ggml.add_id";
      }
      if (n.key == ir::Fused(FusedKind::kRmsNormMulRope)) {
        const auto selected = planned_implementation(graph, n);
        return selected == kGemmaNormRopeName || selected == kQsaPrepName ||
               selected == kQsaPrepStreamingName;
      }
      if (n.key == ir::Fused(FusedKind::kRmsNormMulAdd))
        return planned_implementation(graph, n) == kGemmaNormAddName;
      // XM4's selected forms (fp8_gemm_add, fp8_glu_gemm): a planned
      // implementation the selected source owns (MakeSelected validates it).
      if (n.key == ir::Fused(FusedKind::kMatMulAdd) || n.key == ir::Fused(FusedKind::kGluMatMul)) {
        const auto selected = planned_implementation(graph, n);
        if (n.key == ir::Fused(FusedKind::kMatMulAdd) &&
            (selected == kMulMatAddFused || selected == kMulMatAddBf16Vec ||
             selected == kMulMatAddMmq || selected == kMxfp8GemmAddName))
          return true;
        if (n.key == ir::Fused(FusedKind::kGluMatMul) &&
            (selected == kGluMulMatMmq || selected == kGluMulMatAddMmq))
          return true;
        return !selected.empty() && options_.selected_source != nullptr &&
               options_.selected_source->Owns(selected);
      }
      // XM1's shared block-FP8 quantization: the stateless pair of a prepared
      // input and the products over it, each a planned selection the selected
      // source owns (MakeSelected validates its physical operands).
      // NV4P's shared NVFP4 quantization likewise.
      if (n.key == ir::Fused(FusedKind::kPrepareFp8Rows) ||
          n.key == ir::Fused(FusedKind::kPreparedFp8Product) ||
          n.key == ir::Fused(FusedKind::kRmsNormPrepareFp8) ||
          n.key == ir::Fused(FusedKind::kRmsNormPrepareFp4) ||
          n.key == ir::Fused(FusedKind::kPrepareFp4Rows) ||
          n.key == ir::Fused(FusedKind::kPreparedFp4Product) ||
          n.key == ir::Fused(FusedKind::kPrepareQ8Rows) ||
          n.key == ir::Fused(FusedKind::kPreparedQ8Product)) {
        const auto selected = planned_implementation(graph, n);
        return &graph != &g_ && !selected.empty() && options_.selected_source != nullptr &&
               options_.selected_source->Owns(selected);
      }
      if (n.key == ir::Fused(FusedKind::kMatMulGlu)) {
        const auto selected = planned_implementation(graph, n);
        return selected == kMulMatGluFused || selected == kMulMatGeGluFused ||
               selected == kMulMatGluQFused || selected == kMulMatGeGluQFused ||
               selected == kMulMatGluMmqFused || selected == kMulMatGeGluMmqFused;
      }
      if (n.key == ir::Fused(FusedKind::kMatMulIdGlu)) {
        const auto selected = planned_implementation(graph, n);
        return selected == kMulMatIdGluQFused || selected == "llmp.vecq.experts_glu";
      }
      if (n.key == ir::Fused(FusedKind::kMatMulIdAdd)) {
        const auto selected = planned_implementation(graph, n);
        return selected == kMulMatIdAddQFused || selected == "llmp.vecq.experts_add";
      }
      if (n.key == ir::Fused(FusedKind::kMoeCombine) ||
          n.key == ir::Fused(FusedKind::kMoeExperts)) {
        const auto selected = planned_implementation(graph, n);
        return &graph != &g_ && !selected.empty();
      }
      if (n.key == ir::Fused(FusedKind::kPreparedProducts)) {
        // Only a real planned selection may introduce this closed product
        // pair. The selected source still validates its physical operands in
        // MakeSelected; a fused source graph has no such planning provenance.
        const auto selected = planned_implementation(graph, n);
        const auto implementation = registry_.Find(selected);
        return &graph != &g_ && options_.selected_source && implementation &&
               registry_.at(*implementation).operation == n.key &&
               options_.selected_source->Owns(selected) &&
               (PackedProductPair(graph, n) || SeparatePreparedProducts(graph, n) ||
                selected.contains(".sibling"));
      }
      if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kMulMatBf16Siblings;
      }
      if (n.key == ir::Fused(FusedKind::kMxfp8SiblingProducts)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kMxfp8SiblingsName;
      }
      if (n.key == ir::Fused(FusedKind::kIndexerSparseMask)) {
        if (&graph == &g_) return true;
        return planned_implementation(graph, n) == kIndexerSparseMaskName;
      }
      if (n.key != ir::Primitive(n.key.op)) return false;
      if (n.key.op == Op::kPrepare) {
        if (n.nsrc != 1 || n.nout != 1 || !n.src[0].valid() || !n.out[0].valid()) return false;
        const auto& source = graph.tensor(n.src[0]).format;
        const auto& output = graph.tensor(n.out[0]).format;
        return source.encoding == format::Encoding::kF32 &&
               source.layout == format::Layout::kDense &&
               output.encoding == format::Encoding::kQ8_1 &&
               output.layout == format::Layout::kGgmlBlocks;
      }
      switch (n.key.op) {
        case Op::kInput:
        case Op::kWeight:
        case Op::kAllReduce:
        case Op::kAllGather:
        case Op::kSend:
        case Op::kRecv:
        case Op::kArgmax:
        case Op::kBitCast:
        case Op::kConv2d:
        case Op::kUpsample:
        case Op::kConv1d:
        case Op::kConvTranspose1d:
        case Op::kPad:
        case Op::kFill:
        case Op::kDiv:
        case Op::kView:
        case Op::kReshape:
        case Op::kPermute:
        case Op::kCont:
        case Op::kRepeat:
        case Op::kConvert:
        case Op::kAdd:
        case Op::kSub:
        case Op::kMul:
        case Op::kScale:
        case Op::kClamp:
        case Op::kUnary:
        case Op::kLayerNorm:
        case Op::kRmsNorm:
        case Op::kRope:
        case Op::kGlu:
        case Op::kConcat:
        case Op::kL2Norm:
        case Op::kMatMul:
        case Op::kRoute:
        case Op::kExpertSort:
        case Op::kMatMulId:
        case Op::kExpertReduce:
        case Op::kGetRows:
        case Op::kSoftMax:
        case Op::kAttention:
        case Op::kGatedDeltaNet:
        case Op::kSsmConv:
        case Op::kRelativeBias:  // a gather by positions, no state
        case Op::kFwht:          // row-local Walsh-Hadamard transform, no state
        case Op::kSumRows:       // a decision head's per-option dot products
          return true;
        // A row's keyed choice (the code predictor's codes, P6a-2h): a pure
        // function of its logits and parameters, no state.
        case Op::kSample:
          return n.Params<ir::SampleParams>().kind == ir::SampleKind::kRows;
        // A typed stage's KV cache update into a caller-managed input port
        // (never a token kState leaf).
        case Op::kCacheStore:
          return graph.tensor(graph.root(n.src[0])).role != ir::Role::kState;
        default:
          return false;
      }
    };
    for (const ir::Graph* graph : {&g_, &p_}) {
      const auto bad = std::ranges::find_if_not(
          graph->nodes(), [&](const ir::Node& node) { return supported(*graph, node); });
      if (bad != graph->nodes().end())
        return Refused(std::format("stateless GGML refuses {} in the {} graph",
                                   ir::OpKeyName(bad->key), graph == &g_ ? "source" : "planned"));
    }
  }
  if (auto checked = CheckSelectedHc(); !checked) return std::unexpected(checked.error());
  if (auto checked = CheckOwnerProducts(); !checked) return std::unexpected(checked.error());
  if (auto indexed = Index(); !indexed) return std::unexpected(indexed.error());
  if (auto checked = CheckQsaInputs(); !checked) return std::unexpected(checked.error());
  Needed();
  for (const planner::Applied& a : plan_.applied) {
    if (a.pattern != "hc_bf16_residual" ||
        a.numerical_change != planner::NumericalChange::kBf16ResidualCarry) {
      continue;
    }
    for (const NodeId made : a.made) {
      if (!made.valid() || made.v >= p_.nodes().size() || !needed_[made.v]) continue;
      const ir::Node& n = p_.node(made);
      if (n.key != ir::Fused(FusedKind::kSinkhornHcPostPre) || n.nout < 4 || !n.out[0].valid() ||
          Selected(made) != kSinkhornPostPreCorridorName) {
        continue;
      }
      const TensorId h_out = n.out[0];
      if (std::ranges::contains(p_.outputs(), h_out) || std::ranges::contains(p_.keep(), h_out)) {
        continue;
      }
      const auto& readers = readers_.at(h_out.v);
      if (readers.empty()) continue;
      bool all_ok = true;
      for (const NodeId r : readers) {
        if (!r.valid() || r.v >= p_.nodes().size() || !needed_[r.v]) {
          all_ok = false;
          break;
        }
        const ir::Node& rn = p_.node(r);
        if (rn.key != ir::Fused(FusedKind::kSinkhornHcPostPre) || rn.nsrc < 8 ||
            rn.src[1] != h_out || Selected(r) != kSinkhornPostPreCorridorName) {
          all_ok = false;
          break;
        }
        for (std::size_t j = 0; j < rn.nsrc; ++j) {
          if (j != 1 && rn.src[j] == h_out) {
            all_ok = false;
            break;
          }
        }
        if (!all_ok) break;
      }
      if (all_ok) {
        sinkhorn_bf16_h_out_.insert(made.v);
      }
    }
  }
  if (in_.addresses.measuring() || (in_.addresses.activations % 256U) == 0U) {
    std::set<std::uint32_t> saved_tensors;
    if (in_.token) {
      for (const co::CommitSave& s : in_.token->step.saves) {
        if (s.tensor.valid() && s.tensor.v < plan_.tensors.size() &&
            plan_.tensors[s.tensor.v].valid()) {
          saved_tensors.insert(plan_.tensors[s.tensor.v].v);
        }
        if (s.rows.valid() && s.rows.v < plan_.tensors.size() && plan_.tensors[s.rows.v].valid()) {
          saved_tensors.insert(plan_.tensors[s.rows.v].v);
        }
      }
    }
    std::set<std::uint32_t> folded_producers;
    for (const auto& [prepare, producer] : folded_) {
      (void)prepare;
      if (producer.valid()) folded_producers.insert(producer.v);
    }
    const auto escapes = [&](TensorId t) {
      return std::ranges::contains(p_.outputs(), t) || std::ranges::contains(p_.keep(), t) ||
             saved_tensors.contains(t.v);
    };
    for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
      if (!needed_[i]) continue;
      const NodeId id{i};
      const ir::Node& n = p_.node(id);
      const std::string_view impl = Selected(id);
      if (n.key == ir::Fused(FusedKind::kNormGate) && impl == kGdnNormGateName && n.nout == 1U &&
          n.nsrc == 3U && !folded_producers.contains(i)) {
        const ir::TensorDesc& o = p_.tensor(n.src[0]);
        const ir::TensorDesc& z = p_.tensor(n.src[2]);
        const TensorId ng = n.out[0];
        if (o.format.encoding == Encoding::kF32 && o.ne(0) == 128U && o.ne(2) >= 128U &&
            o.ne(3) == 1U &&
            (z.format.encoding == Encoding::kF32 || z.format.encoding == Encoding::kBF16)) {
          std::vector<std::uint32_t> reshapes;
          std::vector<std::uint32_t> elided_prepares;
          auto all_mxfp8 = [&](auto&& self, TensorId t) -> bool {
            if (escapes(t)) return false;
            const auto& readers = readers_.at(t.v);
            if (readers.empty()) return false;
            for (const NodeId r : readers) {
              if (IsDirectMxfp8Consumer(r, t)) {
                if (p_.node(r).key == ir::Primitive(Op::kPrepare)) {
                  const ir::TensorDesc& td = p_.tensor(t);
                  if (td.ne(0) != o.ne(0) * o.ne(1) || td.ne(1) != o.ne(2) || td.ne(2) != 1U ||
                      td.ne(3) != 1U) {
                    return false;
                  }
                  elided_prepares.push_back(r.v);
                }
                continue;
              }
              if (r.valid() && r.v < p_.nodes().size() && needed_[r.v]) {
                const ir::Node& rn = p_.node(r);
                if (rn.key == ir::Primitive(Op::kReshape) && rn.nsrc == 1U && rn.nout == 1U &&
                    rn.src[0] == t && self(self, rn.out[0])) {
                  reshapes.push_back(r.v);
                  continue;
                }
              }
              return false;
            }
            return true;
          };
          if (all_mxfp8(all_mxfp8, ng)) {
            norm_gate_mxfp8_.insert(i);
            for (const std::uint32_t r : reshapes) mxfp8_passthrough_reshapes_.insert(r);
            for (const std::uint32_t p_id : elided_prepares) {
              mxfp8_elided_prepares_[p_id] = ng;
            }
          }
        }
        continue;
      }
      const bool is_init =
          n.key == ir::Fused(FusedKind::kSinkhornHcInit) && impl == kSinkhornPreCorridorName;
      const bool is_post =
          n.key == ir::Fused(FusedKind::kSinkhornHcPostPre) && impl == kSinkhornPostPreCorridorName;
      if ((!is_init && !is_post) || (is_init && n.nsrc == 6)) continue;
      const std::size_t normed_ir_idx = is_post ? 1U : 0U;
      if (n.nout <= normed_ir_idx || !n.out[normed_ir_idx].valid()) continue;
      const auto p = n.Params<ir::SinkhornPreParams>();
      const bool dual_normed = p.dual_normed && n.nout == (is_post ? 5U : 4U);
      const bool f16_normed =
          !dual_normed && p_.tensor(n.out[normed_ir_idx]).format.encoding == Encoding::kF16;
      const TensorId x_id = n.src[is_post ? 1U : 0U];
      const ir::TensorDesc& x = p_.tensor(x_id);
      if ((x.ne(0) % 128U) != 0U || x.ne(2) < 128U) continue;
      const auto aligned16 = [&](TensorId tid) {
        return !tid.valid() || (p_.tensor(tid).view_offset % 16U) == 0U;
      };
      bool ops_aligned = aligned16(x_id) && aligned16(n.src[is_post ? 4U : 1U]) &&
                         aligned16(n.src[is_post ? 7U : 4U]);
      if (is_post) {
        ops_aligned = ops_aligned && aligned16(n.src[0U]) &&
                      (n.nsrc <= 8U || !n.src[8U].valid() || aligned16(n.src[8U]));
      }
      if (!ops_aligned) continue;
      const auto count_readers = [&](TensorId tid) {
        std::pair<std::size_t, std::size_t> counts{0U, 0U};
        for (const NodeId r : readers_.at(tid.v)) {
          if (IsDirectMxfp8Consumer(r, tid)) {
            ++counts.first;
          } else {
            ++counts.second;
          }
        }
        return counts;
      };
      const TensorId normed = n.out[normed_ir_idx];
      const auto [primary_mxfp8, primary_other] = count_readers(normed);
      std::uint32_t mode = 0U;
      if (dual_normed) {
        const TensorId normed_f16 = n.out[n.nout - 1U];
        const auto [f16_mxfp8, f16_other] = normed_f16.valid()
                                                ? count_readers(normed_f16)
                                                : std::pair<std::size_t, std::size_t>{0U, 0U};
        if (f16_mxfp8 > 0U && f16_mxfp8 >= primary_mxfp8) {
          mode = (f16_other == 0U && !escapes(normed_f16)) ? 3U : 4U;
        } else if (primary_mxfp8 > 0U) {
          mode = (primary_other == 0U && !escapes(normed)) ? 1U : 2U;
        }
      } else if (primary_mxfp8 > 0U) {
        mode = (primary_other == 0U && !escapes(normed)) ? 1U : 2U;
      }
      if (mode == 0U) continue;
      const bool bf16_h_out = is_post && sinkhorn_bf16_h_out_.contains(i);
      if (SinkhornCorridorShape(x.ne(0), p.streams, x.ne(2), is_post, f16_normed, dual_normed,
                                bf16_h_out, mode)) {
        sinkhorn_mxfp8_normed_[i] = mode;
        const TensorId mxfp8_tid = (mode == 3U || mode == 4U) ? n.out[n.nout - 1U] : normed;
        if (mxfp8_tid.valid()) {
          for (const NodeId r : readers_.at(mxfp8_tid.v)) {
            if (IsDirectMxfp8Consumer(r, mxfp8_tid) &&
                p_.node(r).key == ir::Primitive(Op::kPrepare)) {
              mxfp8_elided_prepares_[r.v] = n.out[0];
            }
          }
        }
      }
    }
  }
  if (auto placed = PlacePhysical(); !placed) return std::unexpected(placed.error());
  const auto tensors = inventory->descriptors;
  auto arena = TensorArena::Create(tensors);
  if (!arena) return std::unexpected(arena.error());
  out_.arena.emplace(std::move(*arena));
  if (auto room = out_.arena->Reserve(tensors); !room) return std::unexpected(room.error());
  c_ = out_.arena->context();
  // Planned nodes in order; a fused node's replaced primitive nodes each
  // at its own place in the primitive graph where its sources allow (the
  // builders' order: the narrowed final layer's residual gather between
  // the norm-add's norm and its add), else at the fused node's.
  for (std::uint32_t i = 0; i < p_.nodes().size(); ++i) {
    if (i < plan_.from.size()) {
      if (auto flushed = Flush(plan_.from[i]); !flushed) return std::unexpected(flushed.error());
    }
    if (auto made = MakeNode(NodeId{i}); !made) return std::unexpected(made.error());
  }
  if (auto saved = MakeSaves(); !saved) return std::unexpected(saved.error());
  if (auto bound = Bind(/*provisional=*/true); !bound) return std::unexpected(bound.error());
  if (auto checked = BindSelectedHc(); !checked) return std::unexpected(checked.error());
  if (auto checked = BindOwnerProducts(); !checked) return std::unexpected(checked.error());
  if (auto compared = EmitSchedule(); !compared) return std::unexpected(compared.error());
  // Descriptor-only provisional binding made group recipes checkable. No work
  // was submitted. Fund the real schedule, including moved paired products,
  // then authenticate every final address before publishing the program.
  if (auto placed = PlacePhysical(); !placed) return std::unexpected(placed.error());
  for (const auto& node : p_.nodes()) {
    if (node.key != ir::Fused(FusedKind::kSinkhornHcPre) || !needed_[p_.producer(node.out[0]).v])
      continue;
    const bool inside = DirectHcPreCarries(p_, node);
    const auto blob = placed_root_.find(node.out[0].v);
    if (blob == placed_root_.end()) return Refused("HC pre has no physical blob");
    for (const auto carry : {node.out[1], node.out[2]}) {
      const auto* tensor = made_.at(carry.v);
      const bool funded = std::ranges::any_of(
          placement_.offsets, [&](const auto& placed) { return placed.first == carry; });
      if (!tensor || funded == inside ||
          (inside ? tensor->view_src != blob->second : tensor->view_src != nullptr))
        return Refused("HC carry copy/view differs from its final physical contract");
    }
  }
  if (auto bound = Bind(/*provisional=*/false); !bound) return std::unexpected(bound.error());
  for (const auto* node : bank_attentions_) {
    if (auto valid = CheckFlashAttnMma(node); !valid) return std::unexpected(valid.error());
  }
  if (auto checked = BindSelectedHc(); !checked) return std::unexpected(checked.error());
  owner_recipes_.clear();
  if (auto checked = BindOwnerProducts(); !checked) return std::unexpected(checked.error());
  if (auto checked = CheckOwnerRecipes(out_.plan); !checked)
    return std::unexpected(checked.error());
  if (auto checked = CheckSelectedHcRecipe(out_.plan); !checked)
    return std::unexpected(checked.error());
  if (auto checked = CheckBoundLaunches(out_.plan, in_.addresses.measuring()); !checked)
    return std::unexpected(checked.error());
  // Routing creates executable preparations and their tail backing. Finish it
  // before assigning descriptor IDs or validating the complete physical graph.
  if (save_aux_extent_ < placement_.extent ||
      (!in_.addresses.measuring() && save_aux_extent_ > in_.addresses.activation_bytes))
    return Refused("saved CONT copies exceed the finalized activation placement");
  out_.extent = save_aux_extent_;
  if (auto routed = MakeRouting(); !routed) return std::unexpected(routed.error());
  if (auto slots = Slots(); !slots) return std::unexpected(slots.error());
  // Count the actual finalized arena, including leaves and auxiliary views.
  // The source's descriptor inventory prepays this exact typed table; its
  // retained capacity is included in program HostBytes and transfers with it.
  std::size_t descriptor_count = 0;
  for (auto* t = ggml_get_first_tensor(c_); t != nullptr; t = ggml_get_next_tensor(c_, t)) {
    if (descriptor_count == UINT32_MAX) return Refused("physical descriptor IDs overflow");
    ++descriptor_count;
  }
  if (descriptor_count > inventory->descriptors)
    return Refused("actual native descriptors exceed the paid inventory");
  out_.descriptor_bound = inventory->descriptors;
  out_.physical_tensors.reserve(descriptor_count);
  std::uint32_t descriptor_id = 0;
  for (auto* t = ggml_get_first_tensor(c_); t != nullptr; t = ggml_get_next_tensor(c_, t))
    out_.physical_tensors.push_back({.descriptor = t, .id = descriptor_id++});
  std::ranges::sort(out_.physical_tensors, [](const auto& a, const auto& b) {
    return std::less<const ggml_tensor*>{}(a.descriptor, b.descriptor);
  });
  const auto descriptor = [&](const ggml_tensor* t) -> PhysicalTensor* {
    return const_cast<PhysicalTensor*>(PhysicalTensorOf(out_, t));
  };
  for (std::uint32_t i = 0; i < made_.size(); ++i) {
    if (auto* record = descriptor(made_[i]); record != nullptr && !record->tensor.valid()) {
      record->tensor = TensorId{i};
      record->root = p_.root(TensorId{i});
      record->producer = p_.producer(TensorId{i});
    }
  }
  // ggml_cpy returns a view of a separately allocated destination. Both are
  // owned descriptors for this one planned output; record the actual write
  // destination as well as the view rather than treating it as an IR-less leaf.
  for (std::uint32_t i = 0; i < made_.size(); ++i) {
    const TensorId output{i};
    const auto producer = p_.producer(output);
    if (p_.node(producer).key != ir::Primitive(Op::kConvert)) continue;
    const auto selected = Selected(producer);
    if (selected != "ggml.convert" && selected != kKvDecodeF16Name &&
        selected != kKvDecodeFp8F16Name && selected != kMlaKvDecodeFp8F16Name)
      continue;
    const auto placed = placed_root_.find(output.v);
    auto* copy = made_[i];
    const bool checked =
        copy != nullptr &&
        (selected == kKvDecodeF16Name
             ? CheckKvDecodeF16(copy).has_value()
             : (selected == kKvDecodeFp8F16Name
                    ? CheckKvDecodeFp8F16(copy).has_value()
                    : (selected == kMlaKvDecodeFp8F16Name ? CheckMlaKvDecodeFp8F16(copy).has_value()
                                                          : CheckConvert(copy).has_value())));
    if (!copy || placed == placed_root_.end() || p_.root(output) != output || !checked ||
        copy->src[1] != placed->second || copy->view_src != copy->src[1] || copy->view_offs != 0 ||
        copy->type != copy->src[1]->type || !std::ranges::equal(copy->nb, copy->src[1]->nb))
      return Refused("a conversion destination differs from its owned planned output");
    auto* destination = descriptor(copy->src[1]);
    if (!destination || (destination->tensor.valid() && destination->tensor != output) ||
        (destination->root.valid() && destination->root != output) ||
        (destination->producer.valid() && destination->producer != producer))
      return Refused("a conversion destination has conflicting physical identity");
    destination->tensor = output;
    destination->root = output;
    destination->producer = producer;
  }
  for (const auto& leaf : out_.leaves) {
    auto* record = descriptor(leaf.tensor);
    if (!record || !leaf.primitive.valid() || leaf.primitive.v >= plan_.tensors.size()) continue;
    const auto tensor = plan_.tensors[leaf.primitive.v];
    if (!tensor.valid()) continue;
    if (!record->tensor.valid()) {
      record->tensor = tensor;
      record->root = p_.root(tensor);
      record->producer = p_.producer(tensor);
    }
    record->part = leaf.part;
  }
  for (std::uint32_t i = 0; i < launched_.size(); ++i)
    for (const auto* t : launched_[i])
      if (auto* record = descriptor(t)) record->producer = NodeId{i};
  for (auto& record : out_.physical_tensors)
    if (record.tensor.valid()) record.ir_format = p_.tensor(record.tensor).format;
  // Every source/storage edge, including routed preparations outside the
  // fixed graph schedule, belongs to this owned, finalized arena.
  for (const auto& record : out_.physical_tensors) {
    for (const auto* source : record.descriptor->src)
      if (source && !descriptor(source))
        return Refused("a physical source is outside its owned arena");
    const auto* storage = record.descriptor;
    std::size_t depth = 0;
    while (storage->view_src) {
      storage = storage->view_src;
      if (++depth > descriptor_count || !descriptor(storage))
        return Refused("a physical storage chain is outside its owned arena");
    }
  }
  // No report may silently omit an executable descriptor or source edge.
  for (const auto& step : out_.plan.steps)
    for (const auto* t : step.nodes) {
      if (!descriptor(t)) return Refused("a launch descriptor is outside its owned arena");
      for (const auto* source : t->src)
        if (source && !descriptor(source))
          return Refused("a launch source is outside its owned arena");
    }
  for (const auto& routing : out_.routing) {
    if (!registry_.Find(kMoeRouteName) || !descriptor(routing.preparation) ||
        !descriptor(routing.preparation->src[0]))
      return Refused("a routed preparation lacks its declared physical recipe");
    const auto& r = routing.layout;
    const auto prepared = reinterpret_cast<std::uintptr_t>(routing.preparation->data);
    if (prepared < routing.activation_offset || r.readback.size() != 5 ||
        routing.activation_bytes != ggml_nbytes(routing.preparation) ||
        routing.activation_offset > out_.extent ||
        routing.activation_bytes > out_.extent - routing.activation_offset ||
        r.host_offset > out_.routed_pinned_bytes ||
        r.host_bytes > out_.routed_pinned_bytes - r.host_offset)
      return Refused("routed report backing differs from its placed storage");
    const auto base = prepared - routing.activation_offset;
    const auto host_fits = [&](const kernels::RoutedCopy& copy) {
      std::uint64_t bytes = 0;
      return copy.rows != 0 && !__builtin_mul_overflow(copy.bytes, copy.rows, &bytes) &&
             copy.host_offset <= r.host_bytes && bytes <= r.host_bytes - copy.host_offset;
    };
    for (std::size_t i = 0; i < r.readback.size(); ++i) {
      const auto& copy = r.readback[i];
      const auto* source = i == 0 ? routing.preparation->src[0] : routing.preparation;
      const auto address = reinterpret_cast<std::uintptr_t>(source->data);
      std::uint64_t extent = 0;
      if (!host_fits(copy) || copy.device < address ||
          __builtin_mul_overflow(copy.rows - 1, copy.device_stride, &extent) ||
          __builtin_add_overflow(extent, copy.bytes, &extent) ||
          copy.device - address > ggml_nbytes(source) ||
          extent > ggml_nbytes(source) - (copy.device - address))
        return Refused("routed readback lacks complete source and pinned storage");
    }
    for (const auto& copy : routing.uploads) {
      if (!host_fits(copy) || copy.rows != 1 || copy.device < base ||
          copy.device - base > out_.extent || copy.bytes > out_.extent - (copy.device - base))
        return Refused("routed upload lacks complete activation and pinned storage");
    }
  }
  std::uint64_t physical_root_count = placement_.offsets.size();
  for (const auto& save : out_.saves)
    if (save.scratch_bytes != 0 &&
        __builtin_add_overflow(physical_root_count, std::uint64_t{1}, &physical_root_count))
      return Refused("saved CONT physical-root count overflows");
  std::uint64_t physical_root_bound = p_.tensor_count();
  if (__builtin_add_overflow(physical_root_bound, static_cast<std::uint64_t>(out_.saves.size()),
                             &physical_root_bound) ||
      physical_root_count > physical_root_bound || physical_root_count > SIZE_MAX)
    return Refused("physical roots exceed the paid tensor and save inventory");
  out_.physical_roots.reserve(static_cast<std::size_t>(physical_root_count));
  for (const auto& [root, offset] : placement_.offsets) {
    const auto& desc = p_.tensor(root);
    const auto bytes = planner::RootBytes(desc);
    if (!bytes) return Refused("a physical report root has no measurable size");
    const auto producer = p_.producer(root);
    const auto* concrete = descriptor(made_[root.v]);
    if (!concrete) return Refused("a materialized root has no concrete descriptor identity");
    out_.physical_roots.push_back({.root = root,
                                   .producer = producer,
                                   .operation = p_.node(producer).key,
                                   .component = p_.node(producer).component,
                                   .backend_tensor = concrete->id,
                                   .offset = offset,
                                   .bytes = std::max(*bytes, Written(root)),
                                   .ne = desc.shape().ne,
                                   .nb = desc.nb,
                                   .encoding = desc.format.encoding});
  }
  for (const auto& save : out_.saves) {
    if (save.scratch_bytes == 0) continue;
    const auto* concrete = descriptor(save.packed);
    std::uint64_t end = 0;
    if (!concrete || save.packed->type != GGML_TYPE_F32 ||
        __builtin_add_overflow(save.scratch_offset, save.scratch_bytes, &end) || end > out_.extent)
      return Refused("a saved CONT copy lacks its paid physical-root range");
    out_.physical_roots.push_back(
        {.root = {},
         .producer = {},
         .operation = ir::Primitive(Op::kCont),
         .component = save.component,
         .backend_tensor = concrete->id,
         .offset = save.scratch_offset,
         .bytes = save.scratch_bytes,
         .ne = {static_cast<std::uint64_t>(save.packed->ne[0]),
                static_cast<std::uint64_t>(save.packed->ne[1]),
                static_cast<std::uint64_t>(save.packed->ne[2]),
                static_cast<std::uint64_t>(save.packed->ne[3])},
         .nb = {save.packed->nb[0], save.packed->nb[1], save.packed->nb[2], save.packed->nb[3]},
         .encoding = Encoding::kF32});
  }
  if (out_.collective) {
    // The phase and largest rank-major gather share the activation lifetime.
    const auto base = in_.addresses.measuring() ? kDistinct : in_.addresses.activations;
    const auto offset = Round(out_.extent, 256);
    constexpr auto bytes = sizeof(providers::PhaseControl);
    if (offset < out_.extent || offset > UINT64_MAX - bytes || base > UINT64_MAX - offset - bytes ||
        (base + offset) % 64)
      return Refused("invalid phase address");
    const auto phase = base + offset;
    std::uint64_t scratch = 0, ordinal = 0;
    const auto facts = out_.collective->Facts();
    std::vector<providers::CollectiveCall> schedule;
    for (const auto& step : out_.plan.steps) {
      const auto op = step.operation.op;
      if (op != Op::kAllReduce && op != Op::kAllGather && op != Op::kSend && op != Op::kRecv)
        continue;
      if (step.lane || step.nodes.size() != 1)
        return Refused("collectives require the main stream");
      auto* marker = step.nodes.front();
      auto d = GetCollective(marker);
      if (d.ordinal != ordinal || d.provider != out_.collective)
        return Refused("collective execution order changed");
      auto* x = marker->src[0];
      schedule.push_back({.op = d.op,
                          .element = d.element,
                          .root = d.root,
                          .ordinal = d.ordinal,
                          .count = static_cast<std::uint64_t>(ggml_nelements(x ? x : marker))});
      ordinal += providers::WireOpsFor(schedule.back(), facts.limits);
      d.phase = phase;
      if (d.row_bytes) {
        d.scratch = phase + bytes;
        scratch = std::max<std::uint64_t>(scratch, ggml_nbytes(marker));
      }
      SetCollective(marker, d);
    }
    if (ordinal != out_.wires || scratch > UINT64_MAX - phase - bytes)
      return Refused("invalid collective extent or order");
    out_.schedule_digest = providers::ScheduleDigest(schedule, facts.backend_name, facts.limits);
    out_.extent = offset + bytes + scratch;
    if (!in_.addresses.measuring() && out_.extent > in_.addresses.activation_bytes)
      return Refused("collective workspace exceeds activation capacity");
    out_.inputs.push_back({.device_address = phase,
                           .bytes = bytes,
                           .kind = InputKind::kStepBytes,
                           .phase_control = true});
    out_.tensors.push_back({phase, bytes, ir::Role::kInput, false});
    out_.rebinding.uses.push_back(nullptr);
    if (scratch) {
      out_.tensors.push_back({phase + bytes, scratch, ir::Role::kActivation, false});
      out_.rebinding.uses.push_back(nullptr);
    }
  }
  out_.measuring = in_.addresses.measuring();
  if (auto recorded = RecordRebinding(); !recorded) return std::unexpected(recorded.error());
  return std::move(out_);
}

// What the final Bind bound from Addresses::state and Addresses::save, and
// what it derived from them, for StepProgram::Rebind (J1c). Only the
// leaves' own references are kept: the step's StepState and StepInput
// records belong to the build and die with it.
std::expected<void, KernelFailure> Lowering::RecordRebinding() {
  auto& r = out_.rebinding;
  r.complete = false;
  if (in_.addresses.measuring() || !in_.token) return {};
  if (r.uses.size() != out_.tensors.size()) return Refused("tensor uses lost their descriptors");
  r.leaves.reserve(state_leaves_.size() + save_leaves_.size() + external_.size());
  for (const auto& [t, s] : state_leaves_) {
    RebindLeaf leaf;
    leaf.tensor = t;
    leaf.state = s->ref;
    r.leaves.push_back(std::move(leaf));
  }
  for (const auto& [t, s] : save_leaves_)
    r.leaves.push_back({.tensor = t,
                        .save = true,
                        .layer = s->layer,
                        .component = s->component,
                        .what = s->what,
                        .segment = s->segment});
  for (const auto& [t, input] : external_)
    r.leaves.push_back({.tensor = t,
                        .save = true,
                        .layer = SavedLayer(*input),
                        .component = input->component,
                        .what = input->what,
                        .segment = input->segment});
  r.banks.reserve(state_banks_.size());
  for (const auto& bank : state_banks_)
    r.banks.push_back({.tensor = bank.tensor,
                       .raw = bank.roots[0],
                       .compressed = bank.roots[1],
                       .raw_bytes = bank.raw_bytes,
                       .offset = bank.fact.bank.range.offset,
                       .region_bytes = bank.fact.region_bytes});
  for (const auto& e : elided_)
    if (e.read_only_operand) r.elided.push_back({.tensor = e.tensor, .result = e.result});
  r.bank_attentions.assign(bank_attentions_.begin(), bank_attentions_.end());
  r.complete = true;
  return {};
}

}  // namespace

std::expected<std::vector<std::uint64_t>, KernelFailure> RebindTable(const LoweredStep& step,
                                                                     const Addresses& addresses) {
  const Rebinding& r = step.rebinding;
  if (!r.complete || step.measuring || addresses.measuring() || !step.routing.empty())
    return Refused("the step records no rebinding");
  std::vector<std::uint64_t> table;
  table.reserve(r.leaves.size());
  for (const RebindLeaf& leaf : r.leaves) {
    std::uint64_t address = 0;
    if (leaf.save) {
      address =
          addresses.save ? addresses.save(leaf.layer, leaf.component, leaf.what, leaf.segment) : 0;
    } else {
      address = addresses.state ? addresses.state(leaf.state) : 0;
    }
    if (address == 0)
      return Refused(leaf.save ? "a rebound verify save has no buffer"
                               : "a rebound state tensor has no address");
    table.push_back(address);
  }
  return table;
}

std::expected<void, KernelFailure> Rebind(LoweredStep& step, std::span<const std::uint64_t> table,
                                          std::vector<const ggml_tensor*>* changed) {
  Rebinding& r = step.rebinding;
  if (!r.complete || step.measuring || !step.routing.empty() || !step.arena)
    return Refused("the step cannot be rebound");
  if (table.size() != r.leaves.size()) return Refused("a rebinding table of another step");
  if (r.uses.size() != step.tensors.size()) return Refused("tensor uses lost their descriptors");
  ggml_context* const context = step.arena->context();
  // Every descriptor's address as it was, restored if anything is refused.
  std::vector<std::pair<ggml_tensor*, void*>> before;
  before.reserve(step.physical_tensors.size());
  for (auto* t = ggml_get_first_tensor(context); t != nullptr; t = ggml_get_next_tensor(context, t))
    before.emplace_back(t, t->data);
  const auto refuse = [&](std::string detail) {
    for (const auto& [t, data] : before) t->data = data;
    return Refused(std::move(detail));
  };
  // Each leaf's range in the old and the new binding.
  struct Move {
    std::uint64_t from = 0, to = 0, bytes = 0;
  };
  std::vector<Move> moves;
  moves.reserve(r.leaves.size());
  for (std::size_t i = 0; i < r.leaves.size(); ++i) {
    const ggml_tensor* t = r.leaves[i].tensor;
    const auto from = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
    std::uint64_t end = 0;
    if (from == 0 || table[i] == 0 || __builtin_add_overflow(table[i], ggml_nbytes(t), &end) ||
        __builtin_add_overflow(from, ggml_nbytes(t), &end))
      return refuse("a rebound leaf has no bounded address");
    moves.push_back({.from = from, .to = table[i], .bytes = ggml_nbytes(t)});
  }
  const auto within = [](std::uint64_t address, std::uint64_t first, std::uint64_t bytes) {
    return address >= first && address - first < bytes;
  };
  // The step's own inputs and outputs are the workspace's: none may lie in
  // a range a binding moves.
  const auto moved = [&](std::uint64_t address) {
    return std::ranges::any_of(moves, [&](const Move& m) {
      return within(address, m.from, m.bytes) || within(address, m.to, m.bytes);
    });
  };
  for (const auto& in : step.inputs)
    if (moved(in.device_address)) return refuse("an input lies in rebound state");
  for (const auto* list : {&step.outputs, &step.retained})
    for (const auto& out : *list)
      if (moved(out.device_address)) return refuse("an output lies in rebound state");
  for (std::size_t i = 0; i < r.leaves.size(); ++i) TensorArena::Bind(r.leaves[i].tensor, table[i]);
  for (const RebindBank& bank : r.banks) {
    const auto raw = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(bank.raw->data));
    const auto compressed =
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(bank.compressed->data));
    std::uint64_t expected = 0;
    std::uint64_t end = 0;
    if (raw == 0 || raw < bank.offset || __builtin_add_overflow(raw, bank.raw_bytes, &expected) ||
        expected != compressed ||
        __builtin_add_overflow(raw - bank.offset, bank.region_bytes, &end))
      return refuse("rebound state-bank pointers do not share the declared base and offsets");
    TensorArena::Bind(bank.tensor, raw);
  }
  for (const RebindElided& e : r.elided) {
    const ggml_tensor* root = e.result;
    std::uint64_t offset = 0;
    while (root->view_src != nullptr) {
      if (__builtin_add_overflow(offset, static_cast<std::uint64_t>(root->view_offs), &offset))
        return refuse("a rebound rope-store operand offset overflows");
      root = root->view_src;
    }
    const auto base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(root->data));
    std::uint64_t address = 0;
    if (e.tensor->op != GGML_OP_ROPE || e.tensor->src[0] != e.result || base == 0 ||
        offset > ggml_nbytes(root) || ggml_nbytes(e.result) > ggml_nbytes(root) - offset ||
        ggml_nbytes(e.tensor) > ggml_nbytes(e.result) ||
        __builtin_add_overflow(base, offset, &address))
      return refuse("a rebound rope-store operand has no bounded source address");
    TensorArena::Bind(e.tensor, address);
  }
  BindViews(step.nodes);
  // No stale pointer: every descriptor that pointed into a leaf's old range
  // now points at the same offset of its new range (one of them, where a
  // joined save's range holds an owner's), and none that did not moved.
  // The moves by first old address, with the furthest end before each, so
  // a descriptor's candidates are found by bisection.
  std::ranges::sort(moves, {}, &Move::from);
  std::vector<std::uint64_t> reach(moves.size());
  for (std::size_t i = 0; i < moves.size(); ++i)
    reach[i] = std::max(i ? reach[i - 1] : 0, moves[i].from + moves[i].bytes);
  for (const auto& [t, data] : before) {
    const auto was = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
    const auto now = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
    bool inside = false;
    bool matched = false;
    auto k = static_cast<std::size_t>(std::ranges::upper_bound(moves, was, {}, &Move::from) -
                                      moves.begin());
    while (k > 0 && reach[k - 1] > was) {
      const Move& m = moves[--k];
      if (!within(was, m.from, m.bytes)) continue;
      inside = true;
      matched = matched || now == m.to + (was - m.from);
    }
    if (inside ? !matched : now != was)
      return refuse(
          std::format("a descriptor ({}) did not follow its rebound state", ggml_op_desc(t)));
  }
  for (const ggml_tensor* t : step.nodes) {
    if (t->data == nullptr) {
      const bool elided_decision = LlmpOpOf(t) == LlmpOp::kDecisionMask &&
                                   std::ranges::any_of(step.plan.steps, [t](const auto& st) {
                                     return st.implementation == kDecisionMaskElidedName &&
                                            st.nodes.size() == 1 && st.nodes[0] == t;
                                   });
      if (!elided_decision) return refuse("a rebound node is not bound");
    }
  }
  if (auto checked = CheckBoundLaunches(step.plan, false); !checked)
    return refuse(checked.error().detail);
  for (const ggml_tensor* node : r.bank_attentions)
    if (auto valid = CheckFlashAttnMma(node); !valid) return refuse(valid.error().detail);
  for (std::size_t i = 0; i < step.tensors.size(); ++i)
    if (r.uses[i] != nullptr)
      step.tensors[i].address =
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(r.uses[i]->data));
  if (changed != nullptr) {
    changed->clear();
    for (const auto& [t, data] : before) {
      if (t->data != data) changed->push_back(t);
    }
    std::ranges::sort(*changed);
  }
  return {};
}

namespace {

// The fast forms' kernels' result bytes and intermediates (laid in the
// result's place after it, each 256-byte aligned), built over stand-ins of
// the node's sources in a context that allocates nothing: what MakeDirect
// and MakeSpecial make.
std::uint64_t KernelBytes(const ir::Graph& graph, const ir::Node& n) {
  if (n.key == ir::Primitive(Op::kSsmConv)) {
    // The padded convolution's result, the copy and the padded input.
    const std::int64_t pad = SsmConvPad(graph, n);
    const ir::TensorDesc& x = graph.tensor(n.src[0]);
    const ir::TensorDesc& o = graph.tensor(n.out[0]);
    const std::uint64_t rows = x.ne(1) * x.ne(2) * sizeof(float);
    return Round((o.ne(1) + static_cast<std::uint64_t>(pad)) * o.ne(0) * o.ne(2) * sizeof(float),
                 256) +
           Round(static_cast<std::uint64_t>(pad) * rows, 256) +
           Round((x.ne(0) + static_cast<std::uint64_t>(pad)) * rows, 256);
  }
  const std::size_t room = ggml_tensor_overhead() * 32;
  ggml_init_params params{.mem_size = room, .mem_buffer = nullptr, .no_alloc = true};
  ggml_context* c = ggml_init(params);
  if (c == nullptr) return 0;
  const auto leaf = [&](ir::TensorId t, ggml_type type) {
    const ir::TensorDesc& d = graph.tensor(t);
    std::array<std::int64_t, 4> ne{};
    for (std::size_t i = 0; i < 4; ++i) ne.at(i) = static_cast<std::int64_t>(d.ne(i));
    return ggml_new_tensor(c, type, 4, ne.data());
  };
  std::uint64_t total = 0;
  const auto add = [&](const ggml_tensor* t) { total += Round(ggml_nbytes(t), 256); };
  if (n.key == ir::Fused(FusedKind::kMoeExperts)) {
    const auto p = n.Params<ir::MoeExpertsParams>();
    const ir::TensorDesc& w0 = graph.tensor(n.src[0]);
    const ir::TensorDesc& w1 = graph.tensor(n.src[1]);
    const ir::TensorDesc& xd = graph.tensor(n.src[2]);
    const ir::TensorDesc& idd = graph.tensor(n.src[3]);
    const auto width = static_cast<std::int64_t>(xd.ne(0));
    const auto nt = static_cast<std::int64_t>(xd.ne(1));
    const auto used = static_cast<std::int64_t>(idd.ne(0));
    const auto f = static_cast<std::int64_t>(p.hidden);
    const auto e =
        static_cast<std::int64_t>(n.source(8).valid() ? graph.tensor(n.src[8]).ne(0) : w0.ne(2));
    if (w0.format.encoding == Encoding::kMxfp8) {
      add(ggml_new_tensor_2d(c, GGML_TYPE_F32, width, nt));
      if (nt <= kMxfp8MoeGemvMaxTokens) {
        add(ggml_new_tensor_3d(c, GGML_TYPE_F32, f, used, nt));
        add(ggml_new_tensor_3d(c, GGML_TYPE_F32, width, used, nt));
      } else {
        const std::int64_t w13_rows = p.ungated_relu2 ? f : 2 * f;
        const std::int64_t slots = used * nt;
        ggml_tensor* ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, used, nt);
        ggml_tensor* x3 = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 1, nt);
        ggml_tensor* route = MoeRoute(c, ids, e);
        ggml_tensor* a1 = Mxfp8MoeQuantize(c, x3, route);
        ggml_tensor* d1 = ggml_new_tensor_2d(c, GGML_TYPE_F32, w13_rows, slots);
        ggml_tensor* a2 =
            Mxfp8MoeGluQuantize(c, d1, route, nullptr, 0.0f, 0.0f,
                                p.ungated_relu2 ? MoeGluKind::kRelu2 : MoeGluKind::kSwiGlu);
        ggml_tensor* d2 = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, slots);
        add(route);
        add(a1);
        if (w0.format.layout != format::Layout::kScaleAtoms) {
          total += Round(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(w13_rows),
                                                   static_cast<std::uint64_t>(width)) *
                             static_cast<std::uint64_t>(e),
                         256);
        }
        add(d1);
        add(a2);
        if (w1.format.layout != format::Layout::kScaleAtoms) {
          total += Round(mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(width),
                                                   static_cast<std::uint64_t>(f)) *
                             static_cast<std::uint64_t>(e),
                         256);
        }
        add(d2);
      }
      return total;
    }
    const moe::ExpertLayout layout{.ffn = static_cast<std::uint64_t>(f),
                                   .width = static_cast<std::uint64_t>(width)};
    ggml_tensor* experts = ggml_new_tensor_2d(c, GGML_TYPE_I8, 16, e);
    ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, nt);
    ggml_tensor* ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, used, nt);
    ggml_tensor* scale = ggml_new_tensor_1d(c, GGML_TYPE_F32, e);
    ggml_tensor* weights = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, used, nt);
    ggml_tensor* shared =
        n.source(5).valid() ? ggml_new_tensor_2d(c, GGML_TYPE_F32, width, nt) : nullptr;
    ggml_tensor* gate = n.source(6).valid() ? ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, nt) : nullptr;
    const bool split_scales =
        p.ungated_relu2 && (graph.tensor(n.src[0]).format.layout == format::Layout::kSplit ||
                            graph.tensor(n.src[1]).format.layout == format::Layout::kSplit);
    const bool use_gemv = MoeGemvEligible(nt, used, e, split_scales);
    if (use_gemv) {
      ggml_tensor* x3 = ggml_reshape_3d(c, x, width, 1, nt);
      ggml_tensor* act = p.ungated_relu2 ? MoeGemvRelu2(c, experts, experts, x3, ids, f, scale)
                                         : MoeGemvSwiglu(c, experts, x3, ids, f, scale, scale,
                                                         moe::ExpertLayout::gate_up_codes(),
                                                         layout.gate_up_scales());
      ggml_tensor* down = p.ungated_relu2
                              ? MoeGemv(c, experts, act, ids, width, 0, width, 0, 0, experts)
                              : MoeGemv(c, experts, act, ids, width, 0, width, layout.down_codes(),
                                        layout.down_scales());
      add(MoeCombine(c, down, ids, scale, weights, shared, gate));
      add(act);
      add(down);
    } else {
      ggml_tensor* route = MoeRoute(c, ids, e);
      ggml_tensor* a1 = MoeQuantize(c, x, route, f);
      ggml_tensor* d1 = p.ungated_relu2
                            ? MoeGemm(c, a1, route, experts, f, 0, 0, experts)
                            : MoeGemm(c, a1, route, experts, 2 * f,
                                      moe::ExpertLayout::gate_up_codes(), layout.gate_up_scales());
      ggml_tensor* a2 = p.ungated_relu2 ? MoeGluQuantize(c, d1, a1, route, scale, scale, nullptr,
                                                         0.0f, 0.0f, MoeGluKind::kRelu2)
                                        : MoeGluQuantize(c, d1, a1, route, scale, scale);
      ggml_tensor* d2 = p.ungated_relu2 ? MoeGemm(c, a2, route, experts, width, 0, 0, experts)
                                        : MoeGemm(c, a2, route, experts, width, layout.down_codes(),
                                                  layout.down_scales());
      add(MoeCombineSorted(c, d2, a2, route, scale, weights, shared, gate));
      for (ggml_tensor* t : {route, a1, d1, a2, d2}) add(t);
    }
  } else if (n.key == ir::Fused(FusedKind::kBlockSparseAttention)) {
    const auto p = n.Params<ir::BlockSparseAttnParams>();
    const ir::TensorDesc& q = graph.tensor(n.src[0]);
    add(leaf(n.out[0], GGML_TYPE_F32));
    total += Round(static_cast<std::uint64_t>(QsaTopKRow(p.width)) * q.ne(2) * sizeof(std::int32_t),
                   256);
  } else if (n.key == ir::Primitive(Op::kMatMul) || n.key == ir::Fused(FusedKind::kMatMulAdd)) {
    const ir::TensorDesc& w = graph.tensor(n.src[0]);
    total = Round(planner::RootBytes(graph.tensor(n.out[0])).value_or(0), 256) +
            (w.format.layout == format::Layout::kScaleAtoms
                 ? 0
                 : Round(mxfp8::SwizzledScaleBytes(w.ne(1), w.ne(0)), 256));
  } else if (n.key == ir::Primitive(Op::kMatMulId)) {
    const ir::TensorDesc& w = graph.tensor(n.src[0]);
    const ir::TensorDesc& idd = graph.tensor(n.src[2]);
    const auto k = static_cast<std::int64_t>(w.ne(0));
    const auto n_rows = static_cast<std::int64_t>(w.ne(1));
    const auto experts = static_cast<std::int64_t>(w.ne(2));
    const auto used = static_cast<std::int64_t>(idd.ne(0));
    const auto tokens = static_cast<std::int64_t>(idd.ne(1));
    const auto slots = used * tokens;
    ggml_tensor* ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, used, tokens);
    ggml_tensor* x = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, 1, tokens);
    ggml_tensor* route = MoeRoute(c, ids, experts);
    ggml_tensor* a = Mxfp8MoeQuantize(c, x, route);
    ggml_tensor* d = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_rows, slots);
    ggml_tensor* out = ggml_new_tensor_3d(c, GGML_TYPE_F32, n_rows, used, tokens);
    add(out);
    add(route);
    add(a);
    if (w.format.layout != format::Layout::kScaleAtoms) {
      total += Round(mxfp8::SwizzledScaleBytes(w.ne(1), w.ne(0)) * w.ne(2), 256);
    }
    add(d);
  } else if (n.key == ir::Primitive(Op::kGatedDeltaNet)) {
    const ir::TensorDesc& q = graph.tensor(n.src[0]);
    const ir::TensorDesc& v = graph.tensor(n.src[2]);
    if (q.ne(0) != v.ne(0)) {
      const std::uint64_t sv = v.ne(0);
      const std::uint64_t hv = v.ne(1);
      const std::uint64_t nt = v.ne(2);
      const std::uint64_t b = v.ne(3);
      const std::uint64_t sk = q.ne(0);
      total = ((sv * hv * nt * b) + (sk * sv * hv * b)) * sizeof(float);
    } else {
      ggml_tensor* r =
          ggml_gated_delta_net_ext(c, leaf(n.src[0], GGML_TYPE_F32), leaf(n.src[1], GGML_TYPE_F32),
                                   leaf(n.src[2], GGML_TYPE_F32), leaf(n.src[3], GGML_TYPE_F32),
                                   leaf(n.src[4], GGML_TYPE_F32), leaf(n.src[5], GGML_TYPE_F32),
                                   nullptr, nullptr, nullptr, nullptr, false);
      total = ggml_nbytes(r);
    }
  } else if (n.key == ir::Fused(FusedKind::kGdnChunk)) {
    // The attention then the new state, as ggml_gated_delta_net lays them out.
    const ir::TensorDesc& attn = graph.tensor(n.out[0]);
    const ir::TensorDesc& state = graph.tensor(n.out[1]);
    total = ((attn.ne(0) * attn.ne(1) * attn.ne(2) * attn.ne(3)) +
             (state.ne(0) * state.ne(1) * state.ne(2) * state.ne(3))) *
            sizeof(float);
  } else if (n.key == ir::Fused(FusedKind::kSsmChunk)) {
    const ir::TensorDesc& attn = graph.tensor(n.out[0]);
    const ir::TensorDesc& state = graph.tensor(n.out[1]);
    total = ((attn.ne(0) * attn.ne(1) * attn.ne(2) * attn.ne(3)) +
             (state.ne(0) * state.ne(1) * state.ne(2) * state.ne(3))) *
            sizeof(float);
  } else if (n.key == ir::Fused(FusedKind::kSsmScan)) {
    const ir::TensorDesc& q = graph.tensor(n.src[0]);
    const ir::TensorDesc& v = graph.tensor(n.src[2]);
    const std::uint64_t sv = v.ne(0);
    const std::uint64_t hv = v.ne(1);
    const std::uint64_t nt = v.ne(2);
    const std::uint64_t b = v.ne(3);
    const std::uint64_t sk = q.ne(0);
    total = ((sv * hv * nt * b) + (sk * sv * hv * b)) * sizeof(float);
  }
  ggml_free(c);
  return total;
}

}  // namespace

ir::TensorId WithinRoot(const ir::Graph& graph, ir::TensorId root) {
  const ir::Node& n = graph.node(graph.producer(root));
  if (PackedProductPair(graph, n) && root == n.out[1]) return n.out[0];
  // A blob kernel's later outputs, in its first output's place.
  const bool blob =
      n.key == ir::Fused(FusedKind::kHcPrep) || n.key == ir::Fused(FusedKind::kHcFold) ||
      n.key == ir::Fused(FusedKind::kMoeRouter) || n.key == ir::Fused(FusedKind::kGdnGates) ||
      n.key == ir::Fused(FusedKind::kGdnGateProducts) ||
      n.key == ir::Fused(FusedKind::kGatedShortConv) ||
      n.key == ir::Fused(FusedKind::kWideReadNorm) || n.key == ir::Primitive(Op::kGatedDeltaNet) ||
      n.key == ir::Fused(FusedKind::kSsmScan) || n.key == ir::Fused(FusedKind::kSsmChunk) ||
      n.key == ir::Fused(FusedKind::kGdnChunk) ||
      n.key == ir::Fused(FusedKind::kBf16SiblingProducts) ||
      n.key == ir::Fused(FusedKind::kMxfp8SiblingProducts) || SelectedRoutePlane(graph, n) != 0 ||
      n.key == ir::Fused(FusedKind::kSinkhornHcInit) ||
      n.key == ir::Fused(FusedKind::kSinkhornHcPostPre) || DirectHcPreCarries(graph, n);
  if (blob && n.nout > 1 && root != n.out[0]) return n.out[0];
  // In-place stream slot update: when every other reader of r (and its views)
  // is a strict transitive ancestor of kWriteSlots / kWideWrite and no written
  // value aliases r, the output reuses r's buffer in place.
  if ((n.key == ir::Fused(FusedKind::kWriteSlots) || n.key == ir::Fused(FusedKind::kWideWrite)) &&
      root == n.out[0]) {
    const ir::TensorId src = n.src[0];
    const ir::TensorId src_root = graph.root(src);
    const auto escapes = [&](std::span<const ir::TensorId> list) {
      return std::ranges::any_of(
          list, [&](const ir::TensorId t) { return t.valid() && graph.root(t) == src_root; });
    };
    if (src == src_root && src_root != root &&
        graph.node(graph.producer(src_root)).out[0] == src_root &&
        graph.tensor(src_root).role == ir::Role::kActivation &&
        graph.tensor(src_root).format == graph.tensor(root).format && !escapes(graph.outputs()) &&
        !escapes(graph.keep())) {
      bool value_aliases = false;
      for (std::size_t k = 1; k < n.nsrc; ++k) {
        if (n.src[k].valid() && graph.root(n.src[k]) == src_root) {
          value_aliases = true;
          break;
        }
      }
      if (!value_aliases) {
        const ir::NodeId nid = graph.producer(root);
        const std::uint32_t start = graph.producer(src_root).v + 1;
        std::vector<ir::NodeId> other_readers;
        ir::NodeId min_reader = nid;
        bool later_reader = false;
        for (std::uint32_t i = start; i < graph.nodes().size(); ++i) {
          if (i == nid.v) continue;
          const ir::Node& u = graph.nodes()[i];
          bool reads_src = false;
          for (const ir::TensorId s : u.sources()) {
            if (s.valid() && graph.root(s) == src_root) {
              reads_src = true;
              break;
            }
          }
          if (!reads_src) continue;
          if (i > nid.v) {
            later_reader = true;
            break;
          }
          other_readers.push_back(ir::NodeId{i});
          if (i < min_reader.v) min_reader = ir::NodeId{i};
        }
        if (!later_reader) {
          bool all_ancestors = true;
          if (!other_readers.empty()) {
            std::vector<std::uint8_t> visited(nid.v - min_reader.v + 1, 0);
            std::vector<std::uint32_t> stack{nid.v};
            visited[nid.v - min_reader.v] = 1;
            while (!stack.empty()) {
              const std::uint32_t cur = stack.back();
              stack.pop_back();
              for (const ir::TensorId s : graph.nodes()[cur].sources()) {
                if (!s.valid()) continue;
                const std::uint32_t p = graph.producer(s).v;
                if (p >= min_reader.v && p <= nid.v && !visited[p - min_reader.v]) {
                  visited[p - min_reader.v] = 1;
                  stack.push_back(p);
                }
                const ir::TensorId sr = graph.root(s);
                if (graph.tensor(sr).role == ir::Role::kState) {
                  for (std::uint32_t w = cur; w-- > min_reader.v;) {
                    if (visited[w - min_reader.v]) continue;
                    const ir::Node& wn = graph.nodes()[w];
                    bool writes_sr = false;
                    ir::ForEachWrite(graph, wn,
                                     [&](ir::TensorId r) { writes_sr = writes_sr || r == sr; });
                    if (writes_sr) {
                      visited[w - min_reader.v] = 1;
                      stack.push_back(w);
                      break;
                    }
                  }
                }
              }
            }
            for (const ir::NodeId r : other_readers) {
              if (!visited[r.v - min_reader.v]) {
                all_ancestors = false;
                break;
              }
            }
          }
          if (all_ancestors) return src_root;
        }
      }
    }
  }
  // A preparation into MXFP8 rows of a gated norm's result alone (through
  // its reshape): llmp.gdn.norm_gate writes the rows in the norm's place.
  if (n.key == ir::Primitive(Op::kPrepare) && ir::PreparedRows(graph.tensor(root).format)) {
    const auto readers = [&](ir::TensorId t) {
      std::size_t count = 0;
      for (const ir::Node& r : graph.nodes()) {
        for (const ir::TensorId s : r.sources()) count += s == t ? 1 : 0;
      }
      return count + (std::ranges::contains(graph.outputs(), t) ? 1 : 0) +
             (std::ranges::contains(graph.keep(), t) ? 1 : 0);
    };
    // The chain's shape first: counting a tensor's readers scans the graph,
    // and most preparations read no gated norm.
    ir::TensorId t = n.src[0];
    while (graph.node(graph.producer(t)).key == ir::Primitive(Op::kReshape))
      t = graph.node(graph.producer(t)).src[0];
    const ir::Node& from = graph.node(graph.producer(t));
    if (from.key != ir::Fused(FusedKind::kNormGate)) return {};
    for (ir::TensorId r = n.src[0];; r = graph.node(graph.producer(r)).src[0]) {
      if (readers(r) != 1) return {};
      if (r == t) break;
    }
    return from.out[0];
  }
  return {};
}

std::uint64_t WrittenBytes(const ir::Graph& graph, ir::TensorId root) {
  const ir::TensorDesc& t = graph.tensor(root);
  const ir::Node& made = graph.node(graph.producer(root));
  if (PackedProductPair(graph, made) && root == made.out[0]) {
    const auto own = planner::RootBytes(t);
    if (!own || *own > std::numeric_limits<std::uint64_t>::max() / 2)
      return std::numeric_limits<std::uint64_t>::max();
    return *own * 2;
  }
  // The fast forms' blobs and kernels with intermediates (lowered by
  // MakeDirect and MakeSpecial), at their first output.
  if (made.nout > 0 && made.out[0] == root) {
    // The positions a block pool reads hold its marker after them
    // (MakeDirect's llmp.qsa.pool).
    if (made.key.op == Op::kInput) {
      for (const ir::Node& r : graph.nodes()) {
        if (r.key == ir::Fused(FusedKind::kMeanPoolNormRopeStore) && r.nsrc > 5 &&
            graph.root(r.src[5]) == root) {
          return Round(planner::RootBytes(t).value_or(0), 256) + 256;
        }
      }
    }
    const auto rows = [&](std::size_t i) { return graph.tensor(made.src.at(i)); };
    if (made.key == ir::Fused(FusedKind::kGroupedMatMul)) {
      const auto x = rows(1);
      const auto output = planner::RootBytes(t);
      // Validate before the padding/product arithmetic, including direct IR
      // callers whose native capability has not yet been selected.
      if (!output || *output > UINT64_MAX - 255 || x.ne(0) == 0 || x.ne(0) > INT32_MAX - 511 ||
          x.ne(0) % 32 != 0 || x.ne(1) < 2 || x.ne(1) > 256 || x.ne(2) == 0 ||
          x.ne(2) > static_cast<std::uint64_t>(kVecQMaxTokens) || x.ne(3) != 1)
        return UINT64_MAX;
      const auto prepared =
          Q8Bytes(static_cast<std::int64_t>(x.ne(0)), static_cast<std::int64_t>(x.ne(1) * x.ne(2)));
      const auto offset = Round(*output, 256);
      if (prepared <= 0 || static_cast<std::uint64_t>(prepared) > UINT64_MAX - offset)
        return UINT64_MAX;
      return offset + static_cast<std::uint64_t>(prepared);
    }
    if (made.key == ir::Fused(FusedKind::kRoundedIndexMask)) {
      const auto p = made.Params<ir::RoundedIndexMaskParams>();
      return Round(planner::RootBytes(t).value_or(0), 256) +
             Round(std::uint64_t{p.top} * t.ne(1) * sizeof(std::int32_t), 256);
    }
    if (made.key == ir::Fused(FusedKind::kPleMix)) {
      const auto x = rows(0);
      return PleMixLayout{.width = static_cast<std::int64_t>(x.ne(0)),
                          .hc = static_cast<std::int64_t>(x.ne(1)),
                          .rows = static_cast<std::int64_t>(x.ne(2))}
          .bytes();
    }
    if (made.key == ir::Fused(FusedKind::kSinkhornHcPre)) {
      const auto x = rows(0);
      // First output's root: normalized values and pitched carry tails,
      // followed by the mix partials. Packed carry copies have own roots.
      const auto layout = HcFullShape(x.ne(0), x.ne(1), x.ne(2));
      return layout ? layout->root_bytes : UINT64_MAX;
    }
    if (made.key == ir::Fused(FusedKind::kSinkhornHcInit) ||
        made.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
      const bool has_post = made.key.fused == FusedKind::kSinkhornHcPostPre;
      const auto p = made.Params<ir::SinkhornPreParams>();
      const auto x = rows(has_post ? 1 : 0);
      const std::size_t normed_idx = has_post ? 1 : 0;
      const bool dual_normed = p.dual_normed && made.nout == (has_post ? 5U : 4U);
      const bool f16_normed = !dual_normed && made.nout > normed_idx &&
                              graph.tensor(made.out[normed_idx]).format.encoding == Encoding::kF16;
      const auto layout = SinkhornCorridorShape(x.ne(0), x.ne(1), x.ne(2), has_post, f16_normed,
                                                dual_normed, false, 0, !has_post && made.nsrc == 6);
      return layout ? layout->output_bytes : UINT64_MAX;
    }
    if (made.key == ir::Fused(FusedKind::kHcPrep)) {
      const ir::TensorDesc& x = rows(0);
      return HcPrepLayout{.width = static_cast<std::int64_t>(x.ne(0)),
                          .hc = static_cast<std::int64_t>(x.ne(1)),
                          .t = static_cast<std::int64_t>(x.ne(2)),
                          .combine = made.nsrc > 3 && made.src[3].valid(),
                          .inject = made.nsrc > 2 && made.src[2].valid()}
          .bytes();
    }
    if (made.key == ir::Fused(FusedKind::kHcFold)) {
      const auto p = made.Params<ir::HcFoldParams>();
      if (!p.prepared && !p.rounded) return 0;
      return HcMixLayout{.width = static_cast<std::int64_t>(t.ne(0)),
                         .t = static_cast<std::int64_t>(t.ne(1)),
                         .mxfp8 = p.prepared,
                         .bf16 = p.rounded}
          .bytes();
    }
    if (made.key == ir::Fused(FusedKind::kMoeRouter)) {
      const auto p = made.Params<ir::RouteParams>();
      return static_cast<std::uint64_t>(
                 MoeRouterLayout{.used = p.used, .t = static_cast<std::int64_t>(t.ne(1))}.ints()) *
             sizeof(std::int32_t);
    }
    if (made.key == ir::Fused(FusedKind::kGdnGates)) {
      return rows(0).ne(0) * rows(0).ne(1) * 2 * sizeof(float);
    }
    if (made.key == ir::Fused(FusedKind::kGdnGateProducts)) {
      return rows(1).ne(1) * rows(0).ne(1) * 2 * sizeof(float);
    }
    if ((made.key == ir::Fused(FusedKind::kGatedShortConv) &&
         made.Params<ir::GatedShortConvParams>().save_bx != 0) ||
        (made.key == ir::Fused(FusedKind::kWideReadNorm) &&
         made.Params<ir::WideReadNormParams>().dual != 0)) {
      const auto own = planner::RootBytes(t);
      if (!own || *own > std::numeric_limits<std::uint64_t>::max() / 2)
        return std::numeric_limits<std::uint64_t>::max();
      return *own * 2;
    }
    if (made.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
      const std::size_t count = made.nout;
      if (count < 2 || count > static_cast<std::size_t>(kBf16SiblingsMax) ||
          made.nsrc != count + 1) {
        return UINT64_MAX;
      }
      Bf16SiblingsLayout layout{};
      layout.rows = static_cast<std::int64_t>(rows(count).ne(1));
      layout.count = static_cast<int>(count);
      for (std::size_t i = 0; i < count; ++i) {
        layout.n[i] = static_cast<std::int64_t>(rows(i).ne(1));
      }
      return layout.bytes();
    }
    if (made.key == ir::Fused(FusedKind::kMxfp8SiblingProducts)) {
      const std::size_t count = made.nout;
      if (count < 2 || count > static_cast<std::size_t>(kMxfp8SiblingsMax) ||
          made.nsrc != count + 1) {
        return UINT64_MAX;
      }
      Mxfp8SiblingsLayout layout{};
      layout.rows = static_cast<std::int64_t>(rows(count).ne(1));
      layout.count = static_cast<int>(count);
      for (std::size_t i = 0; i < count; ++i) {
        layout.n[i] = static_cast<std::int64_t>(rows(i).ne(1));
      }
      return layout.bytes();
    }
    if (made.key == ir::Fused(FusedKind::kInverseRopeGroupedMatMul)) {
      return t.ne(0) *
             static_cast<std::uint64_t>(Dsv4OutARows(static_cast<std::int64_t>(t.ne(1)))) *
             sizeof(float);
    }
    if ((made.key == ir::Primitive(Op::kSsmConv) && SsmConvPad(graph, made) != 0) ||
        made.key == ir::Fused(FusedKind::kMoeExperts) ||
        made.key == ir::Fused(FusedKind::kBlockSparseAttention) ||
        made.key == ir::Primitive(Op::kGatedDeltaNet) ||
        made.key == ir::Fused(FusedKind::kSsmScan) || made.key == ir::Fused(FusedKind::kSsmChunk) ||
        made.key == ir::Fused(FusedKind::kGdnChunk) ||
        ((made.key == ir::Primitive(Op::kMatMul) || made.key == ir::Fused(FusedKind::kMatMulAdd)) &&
         graph.tensor(made.src[0]).format.encoding == Encoding::kMxfp8 &&
         ir::PreparedRows(graph.tensor(made.src[1]).format)) ||
        (made.key == ir::Primitive(Op::kMatMulId) &&
         made.Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kMxfp8F32)) {
      return KernelBytes(graph, made);
    }
  }
  // The fused routing's ids are its whole sort's first slots (MakeRoute):
  // the sort's bytes, a row of every expert.
  if (made.key == ir::Primitive(Op::kRoute) && made.nout == 2 && made.out[0] == root) {
    if (made.Params<ir::RouteParams>().kind == ir::RouteKind::kHash ||
        made.Params<ir::RouteParams>().kind == ir::RouteKind::kSqrtSoftplusBias ||
        made.Params<ir::RouteParams>().kind == ir::RouteKind::kSigmoidTopK)
      return 2 * SelectedRoutePlane(graph, made);
    return made.Params<ir::RouteParams>().experts * t.ne(1) * sizeof(std::int32_t);
  }
  // The fused scaled reduce's products take its place (MakeReduce).
  if (made.key == ir::Primitive(Op::kExpertReduce) && made.nsrc == 4) {
    const ir::TensorDesc& x = graph.tensor(made.src[0]);
    return x.ne(0) * x.ne(1) * x.ne(2) * sizeof(float);
  }
  // MXFP8 rows as llmp.mxfp8.quantize (or a fusion ending in it) writes
  // them: the scales at a 256-byte boundary past the codes.
  if (t.role != ir::Role::kWeight && ir::PreparedRows(t.format)) {
    return mxfp8::RowsLayout{.k = t.ne(0), .rows = t.ne(1)}.bytes();
  }
  if (made.key != ir::Primitive(Op::kPrepare) || t.format.encoding != Encoding::kQ8_1 ||
      t.ne(3) != 1) {
    return 0;
  }
  const std::int64_t bytes =
      Q8Bytes(static_cast<std::int64_t>(t.ne(0)), static_cast<std::int64_t>(t.ne(1) * t.ne(2)));
  return bytes > 0 ? static_cast<std::uint64_t>(bytes) : 0;
}

const PhysicalTensor* PhysicalTensorOf(const LoweredStep& step, const ggml_tensor* tensor) {
  if (!tensor) return nullptr;
  const auto at = std::ranges::lower_bound(
      step.physical_tensors, tensor, std::less<const ggml_tensor*>{}, &PhysicalTensor::descriptor);
  return at != step.physical_tensors.end() && at->descriptor == tensor ? &*at : nullptr;
}

void StreamPhysicalPlanReport(const LoweredStep& lowered, const execution::Registry& registry,
                              const kernels::PlanReportSink& sink,
                              const PhysicalReportMetrics& metrics) {
  if (!sink) return;
  base::json::Stream writer(sink);
  const auto number = [&](std::string_view key, std::uint64_t value) {
    writer.Raw(",");
    writer.Quoted(key);
    writer.Raw(":");
    writer.Number(value);
  };
  writer.Raw(R"({"kind":"physical_plan")");
  number("operand_schema", 1);
  // Exact record counts, not execution counts or routed-subset bounds.
  number("descriptor_count", lowered.physical_tensors.size());
  number("graph_steps", lowered.plan.steps.size());
  number("routed_groups", lowered.routing.size());
  number("physical_roots", lowered.physical_roots.size());
  number("logical_activation_bytes", lowered.logical_extent);
  number("physical_activation_bytes", lowered.extent);
  number("omitted_logical_bytes", lowered.unmaterialized_logical_bytes);
  number("omitted_roots", lowered.unmaterialized_roots);
  number("pool_bytes", metrics.pool_bytes);
  number("lanes", metrics.lanes);
  number("lane_scratch_bytes", metrics.lane_scratch_bytes);
  number("launches", metrics.launches);
  number("routed_pinned_bytes", lowered.routed_pinned_bytes);
  writer.Raw("}\n");
  const auto physical_id = [&](const ggml_tensor* tensor) {
    const auto* record = PhysicalTensorOf(lowered, tensor);
    base::Check(record != nullptr, "reported executable has an owned descriptor ID");
    writer.Number(record->id);
  };
  const auto storage_id = [&](const ggml_tensor* tensor) {
    while (tensor->view_src) tensor = tensor->view_src;
    physical_id(tensor);
  };
  if (!lowered.routing.empty()) {
    writer.Raw(R"({"kind":"routed_arena")");
    number("descriptors", lowered.physical_tensors.size());
    number("paid_descriptor_bound", lowered.descriptor_bound);
    number("groups", lowered.routing.size());
    number("graph_steps", lowered.plan.steps.size());
    writer.Raw("}\n");
  }
  // A group executes its prefix [previous cut, cut), prepares/reads back
  // routing, then uploads the validated continuation buffers before step cut.
  // Keep graph recipe ordinals unchanged and insert the distinct continuation
  // record at its actual cut. All addresses below become source-relative
  // descriptor/activation offsets, never process addresses or payloads.
  const auto routing_record = [&](std::size_t group) {
    const auto& route = lowered.routing[group];
    const auto& r = route.layout;
    const auto* preparation = route.preparation;
    const auto* ids = preparation->src[0];
    const auto activation_base =
        reinterpret_cast<std::uintptr_t>(preparation->data) - route.activation_offset;
    const auto implementation = registry.Find(kMoeRouteName);
    base::Check(implementation.has_value(), "routed preparation has its declared implementation");
    writer.Raw(R"({"kind":"routed_group")");
    number("group", group);
    number("segment", group);
    number("continuation_segment", group + 1);
    number("begin", group == 0 ? 0 : lowered.routing[group - 1].cut);
    number("cut", route.cut);
    number("experts", r.shape.experts);
    number("used", r.shape.used);
    number("tokens", r.shape.tokens);
    number("host_offset", r.host_offset);
    number("host_bytes", r.host_bytes);
    number("activation_offset", route.activation_offset);
    number("activation_bytes", route.activation_bytes);
    number("readback_copies", r.readback.size());
    number("upload_copies", route.uploads.size());
    number("selected_descriptor_count", route.descriptors.size());
    writer.Raw(R"(,"preparation":{"implementation":)");
    writer.Quoted(kMoeRouteName);
    writer.Raw(R"(,"identity":")");
    writer.Hex(registry.identity(*implementation));
    writer.Raw(R"(","descriptor":)");
    physical_id(preparation);
    writer.Raw(R"(,"ids_descriptor":)");
    physical_id(ids);
    writer.Raw(R"(,"reads":[)");
    storage_id(ids);
    writer.Raw(R"(],"writes":[)");
    storage_id(preparation);
    writer.Raw(R"(]},"readback":[)");
    for (std::size_t i = 0; i < r.readback.size(); ++i) {
      if (i) writer.Raw(",");
      const auto& copy = r.readback[i];
      const auto* source = i == 0 ? ids : preparation;
      writer.Raw(R"({"direction":"device_to_host","after":"prefix_completion")");
      number("ordinal", i);
      writer.Raw(R"(,"source_descriptor":)");
      physical_id(source);
      writer.Raw(R"(,"source_storage":)");
      storage_id(source);
      number("source_offset", copy.device - reinterpret_cast<std::uintptr_t>(source->data));
      number("activation_offset", copy.device - activation_base);
      number("host_offset", r.host_offset + copy.host_offset);
      number("bytes", copy.bytes);
      number("rows", copy.rows);
      number("device_stride", copy.device_stride);
      number("host_stride", copy.bytes);
      writer.Raw("}");
    }
    writer.Raw(R"(],"uploads":[)");
    for (std::size_t i = 0; i < route.uploads.size(); ++i) {
      if (i) writer.Raw(",");
      const auto& copy = route.uploads[i];
      writer.Raw(R"({"direction":"host_to_device","before":"continuation_graph")");
      number("ordinal", i);
      number("activation_offset", copy.device - activation_base);
      number("host_offset", r.host_offset + copy.host_offset);
      number("bytes", copy.bytes);
      number("rows", copy.rows);
      number("device_stride", copy.device_stride);
      writer.Raw("}");
    }
    writer.Raw(R"(],"selected_descriptors":[)");
    for (std::size_t i = 0; i < route.descriptors.size(); ++i) {
      if (i) writer.Raw(",");
      const auto& [selected, offset] = route.descriptors[i];
      writer.Raw("{");
      writer.Raw(R"("selected_index":)");
      writer.Number(selected);
      writer.Raw(R"(,"descriptor":)");
      physical_id(lowered.selected[selected].tensor);
      number("host_offset", r.host_offset + offset);
      number("bytes", lowered.selected[selected].call->route_descriptor_bytes());
      writer.Raw("}");
    }
    writer.Raw(R"(],"validation_scratch":{"host_offset":)");
    writer.Number(r.host_offset + r.seen);
    number("bytes", r.shape.used * r.shape.tokens);
    writer.Raw(R"(}}
)");
  };
  std::size_t next_group = 0;
  for (std::size_t i = 0; i <= lowered.plan.steps.size(); ++i) {
    while (next_group < lowered.routing.size() && lowered.routing[next_group].cut == i)
      routing_record(next_group++);
    if (i == lowered.plan.steps.size()) break;
    const auto& step = lowered.plan.steps[i];
    const auto at = registry.Find(step.implementation);
    if (!at) continue;  // Binding refuses an absent executable identity.
    const auto& impl = registry.at(*at);
    writer.Raw(R"({"kind":"launch_recipe")");
    number("step", i);
    writer.Raw(",\"implementation\":");
    writer.Quoted(impl.name);
    writer.Raw(R"(,"identity":")");
    writer.Hex(registry.identity(*at));
    writer.Raw("\"");
    writer.Raw(R"(,"op":")");
    writer.Raw(ir::OpName(impl.operation.op));
    if (impl.operation.op == ir::Op::kFused) {
      writer.Raw(".");
      writer.Raw(ir::FusedKindName(impl.operation.fused));
    }
    writer.Raw("\"");
    number("lane", step.lane);
    number("ordered_nodes", step.nodes.size());
    writer.Raw(",\"nodes\":[");
    for (std::size_t j = 0; j < step.nodes.size(); ++j) {
      if (j) writer.Raw(",");
      const auto* node = PhysicalTensorOf(lowered, step.nodes[j]);
      base::Check(node != nullptr, "reported launch has an owned descriptor ID");
      writer.Number(node->id);
    }
    writer.Raw("]");
    // The executor's declared accesses, in concrete-node/source order.
    // Preserve multiplicity; views name their actual backing descriptor.
    writer.Raw(R"(,"reads":[)");
    bool first_read = true;
    for (const auto* node : step.nodes)
      for (const auto* source : node->src)
        if (source) {
          if (!first_read) writer.Raw(",");
          first_read = false;
          storage_id(source);
        }
    writer.Raw(R"(],"writes":[)");
    for (std::size_t j = 0; j < step.nodes.size(); ++j) {
      if (j) writer.Raw(",");
      storage_id(step.nodes[j]);
    }
    writer.Raw("]");
    writer.Raw(",\"prologue\":");
    writer.Boolean(std::ranges::contains(lowered.prologue, i));
    writer.Raw("}\n");
  }
  base::Check(next_group == lowered.routing.size(), "all routed continuations have a graph cut");
  const auto id = [&](const ggml_tensor* tensor) {
    const auto* record = PhysicalTensorOf(lowered, tensor);
    if (record)
      writer.Number(record->id);
    else
      writer.Raw("null");
  };
  for (const auto& record : lowered.physical_tensors) {
    const auto* tensor = record.descriptor;
    writer.Raw(R"({"kind":"physical_node")");
    number("id", record.id);
    writer.Raw(R"(,"ir_node":)");
    if (record.producer.valid())
      writer.Number(record.producer.v);
    else
      writer.Raw("null");
    writer.Raw(R"(,"tensor":)");
    if (record.tensor.valid())
      writer.Number(record.tensor.v);
    else
      writer.Raw("null");
    writer.Raw(R"(,"root":)");
    if (record.root.valid())
      writer.Number(record.root.v);
    else
      writer.Raw("null");
    writer.Raw(R"(,"op":)");
    writer.Quoted(ggml_op_name(tensor->op));
    // Describe the actual operated view, not just its backing activation
    // root. Weight parts and backend-only intermediates have no such root.
    writer.Raw(R"(,"dtype":)");
    writer.Quoted(ggml_type_name(tensor->type));
    writer.Raw(R"(,"shape":[)");
    for (unsigned axis = 0; axis < 4; ++axis) {
      if (axis) writer.Raw(",");
      writer.Number(static_cast<std::uint64_t>(tensor->ne[axis]));
    }
    writer.Raw(R"(],"strides":[)");
    for (unsigned axis = 0; axis < 4; ++axis) {
      if (axis) writer.Raw(",");
      writer.Number(tensor->nb[axis]);
    }
    writer.Raw(R"(],"ir_format":)");
    if (record.ir_format) {
      writer.Raw(R"({"encoding":)");
      writer.Quoted(format::Info(record.ir_format->encoding).name);
      writer.Raw(R"(,"layout":)");
      writer.Quoted(format::Info(record.ir_format->layout).name);
      writer.Raw(R"(,"shape":[)");
      for (unsigned axis = 0; axis < 4; ++axis) {
        if (axis) writer.Raw(",");
        writer.Number(record.ir_format->shape.ne[axis]);
      }
      writer.Raw("]}");
    } else {
      writer.Raw("null");
    }
    writer.Raw(R"(,"part":)");
    if (record.part) {
      writer.Quoted(format::PartRoleName(*record.part));
    } else {
      writer.Raw("null");
    }
    writer.Raw(R"(,"storage":)");
    const auto* storage = tensor;
    while (storage->view_src) storage = storage->view_src;
    id(storage);
    writer.Raw(R"(,"view_source":)");
    id(tensor->view_src);
    number("view_offset", tensor->view_offs);
    writer.Raw(R"(,"sources":[)");
    std::size_t sources = std::size(tensor->src);
    while (sources && tensor->src[sources - 1] == nullptr) --sources;
    for (std::size_t i = 0; i < sources; ++i) {
      if (i) writer.Raw(",");
      id(tensor->src[i]);
    }
    writer.Raw("]}\n");
  }
  for (const auto& root : lowered.physical_roots) {
    writer.Raw(R"({"kind":"physical_root")");
    number("root", root.root.v);
    number("producer", root.producer.v);
    number("component", root.component);
    number("backend_tensor", root.backend_tensor);
    writer.Raw(R"(,"op":")");
    writer.Raw(ir::OpName(root.operation.op));
    if (root.operation.op == ir::Op::kFused) {
      writer.Raw(".");
      writer.Raw(ir::FusedKindName(root.operation.fused));
    }
    writer.Raw("\"");
    number("offset", root.offset);
    number("bytes", root.bytes);
    writer.Raw(",\"encoding\":");
    writer.Quoted(format::Info(root.encoding).name);
    writer.Raw(",\"shape\":[");
    for (unsigned axis = 0; axis < 4; ++axis) {
      if (axis) writer.Raw(",");
      writer.Number(root.ne[axis]);
    }
    writer.Raw("],\"strides\":[");
    for (unsigned axis = 0; axis < 4; ++axis) {
      if (axis) writer.Raw(",");
      writer.Number(root.nb[axis]);
    }
    writer.Raw("]}\n");
  }
}

std::expected<LowerConstructionInventory, KernelFailure> LowerConstructionOf(
    const LowerInput& input) {
  const auto& planned = input.plan.graph;
  const auto& original = input.io.graph;
  // Physical descriptor IDs and all graph IDs use uint32_t. The traversal
  // category below bounds fewer than four pointers per descriptor on this ABI.
  if (sizeof(void*) != 8 || planned.tensor_count() > UINT32_MAX ||
      planned.nodes().size() > UINT32_MAX || original.tensor_count() > UINT32_MAX ||
      original.nodes().size() > UINT32_MAX || input.plan.tensors.size() > original.tensor_count() ||
      input.plan.from.size() > planned.nodes().size())
    return Refused("native construction ID width or pointer ABI exceeds its inventory");
  std::uint64_t descriptors = planned.tensor_count();
  const auto add = [&](std::uint64_t n) {
    return !__builtin_add_overflow(descriptors, n, &descriptors);
  };
  if (!add(16)) return Refused("native descriptor inventory overflows");
  for (const auto& applied : input.plan.applied) {
    for (const auto replaced : applied.replaced) {
      if (!replaced.valid() || replaced.v >= original.nodes().size())
        return Refused("native inventory has an invalid replaced node");
      const auto& node = original.node(replaced);
      if (node.nout > node.out.size() || !add(node.nout))
        return Refused("replaced-output descriptor inventory overflows");
    }
  }
  for (const auto& node : planned.nodes()) {
    if (node.key == ir::Primitive(Op::kRoute) && !add(10))
      return Refused("route descriptor inventory overflows");
    if ((node.key == ir::Primitive(Op::kMatMulId) || node.key == ir::Primitive(Op::kFill) ||
         node.key == ir::Primitive(Op::kConvert) || node.key == ir::Primitive(Op::kSend)) &&
        !add(1))
      return Refused("native auxiliary descriptor inventory overflows");
    if (node.key == ir::Primitive(Op::kConv2d) && !add(2))
      return Refused("convolution descriptor inventory overflows");
    if (node.key == ir::Primitive(Op::kExpertReduce)) {
      if (node.nsrc < 1 || !node.src[0].valid() || node.src[0].v >= planned.tensor_count())
        return Refused("expert reduction inventory needs its actual source tensor");
      std::uint64_t slots = 0;
      if (__builtin_mul_overflow(planned.tensor(node.src[0]).ne(1), std::uint64_t{2}, &slots) ||
          !add(3) || !add(slots))
        return Refused("expert reduction descriptor inventory overflows");
    }
    if (node.key == ir::Primitive(Op::kSsmConv)) {
      if (node.nout < 1 || !node.out[0].valid() || node.out[0].v >= planned.tensor_count() ||
          planned.tensor(node.out[0]).ne(1) > INT64_MAX)
        return Refused("SSM convolution inventory needs its actual output tensor");
      if (SsmConvPad(planned, node) != 0 && !add(4))
        return Refused("padded SSM convolution descriptor inventory overflows");
    }
    if ((node.key.op == Op::kFused || node.key.op == Op::kMatMul || node.key.op == Op::kWeight ||
         node.key.op == Op::kGatedDeltaNet) &&
        !add(8))
      return Refused("native operation descriptor inventory overflows");
  }
  std::uint64_t saves = 0;
  if (input.token &&
      (__builtin_mul_overflow(static_cast<std::uint64_t>(input.token->step.saves.size()),
                              std::uint64_t{4}, &saves) ||
       !add(saves)))
    return Refused("saved-root descriptor inventory overflows");
  const auto overhead = ggml_tensor_overhead();
  std::size_t arena_bytes = 0;
  if (descriptors > UINT32_MAX || descriptors > SIZE_MAX || overhead == 0 || overhead > 512 ||
      __builtin_mul_overflow(static_cast<std::size_t>(descriptors), overhead, &arena_bytes))
    return Refused("native arena descriptor count, ABI or byte inventory overflows");
  std::uint64_t bytes = 0;
  std::uint64_t roots = 0;
  std::uint64_t physical_root_bound = planned.tensor_count();
  if (input.token &&
      __builtin_add_overflow(physical_root_bound,
                             static_cast<std::uint64_t>(input.token->step.saves.size()),
                             &physical_root_bound))
    return Refused("physical-root inventory overflows");
  if (__builtin_mul_overflow(
          descriptors, std::uint64_t{512 + 1024 + 32 + (2 * sizeof(PhysicalTensor))}, &bytes) ||
      __builtin_mul_overflow(physical_root_bound, 2 * std::uint64_t{sizeof(PhysicalRoot)},
                             &roots) ||
      __builtin_add_overflow(bytes, roots, &bytes) ||
      __builtin_add_overflow(
          bytes, std::uint64_t{sizeof(ConstructionPayment)} + (std::uint64_t{2} * 64), &bytes))
    return Refused("native construction byte inventory overflows");
  if (input.token) {
    constexpr std::uint64_t kStringEnvelope = 64;
    std::uint64_t save_records = 0;
    if (__builtin_mul_overflow(static_cast<std::uint64_t>(input.token->step.saves.size()),
                               static_cast<std::uint64_t>(sizeof(SavedLeaf)), &save_records) ||
        __builtin_add_overflow(bytes, save_records, &bytes))
      return Refused("saved-leaf host inventory overflows");
    for (const auto& save : input.token->step.saves) {
      auto name_bytes = static_cast<std::uint64_t>(save.what.size());
      if (__builtin_add_overflow(name_bytes, std::uint64_t{1}, &name_bytes) ||
          __builtin_add_overflow(name_bytes, kStringEnvelope, &name_bytes) ||
          __builtin_add_overflow(bytes, name_bytes, &bytes))
        return Refused("saved-leaf name inventory overflows");
    }
  }
  return LowerConstructionInventory{.descriptors = static_cast<std::size_t>(descriptors),
                                    .bytes = bytes};
}

std::expected<void, KernelFailure> CheckIrIndexBounds(const ir::Graph& graph) {
  constexpr std::uint64_t limit = std::numeric_limits<std::int32_t>::max();
  for (const ir::Node& node : graph.nodes()) {
    const auto op = ir::OpKeyName(node.key);
    for (const ir::TensorId output : node.outputs()) {
      const auto& tensor = graph.tensor(output);
      for (std::size_t dim = 0; dim < tensor.shape().rank; ++dim) {
        if (tensor.ne(dim) > limit || tensor.nb.at(dim) > limit)
          return Refused(
              std::format("{}: output {} dimension {} exceeds int32 indexing", op, output.v, dim));
      }
    }
    // Permute's locals use every stride, including those past rank;
    // attention's launch takes operands' row and plane strides as int32.
    if (node.key.op == ir::Op::kPermute || node.key.op == ir::Op::kAttention) {
      const bool permute = node.key.op == ir::Op::kPermute;
      for (const ir::TensorId source : node.sources()) {
        if (!source.valid()) continue;
        const auto& tensor = graph.tensor(source);
        for (std::size_t dim = permute ? 0 : 1; dim < (permute ? 4U : 3U); ++dim) {
          if (tensor.nb.at(dim) > limit)
            return Refused(
                std::format("{}: source {} stride {} exceeds int32 indexing", op, source.v, dim));
        }
      }
    }
  }
  return {};
}

std::expected<LoweredStep, KernelFailure> LowerStep(const LowerInput& input,
                                                    const execution::Registry& registry,
                                                    const DeviceChoices& device,
                                                    const LowerOptions& options) {
  // The original graph preserves primitive stride requirements that a fusion
  // hides; the planned graph also authenticates any generated descriptors.
  if (auto bounds = CheckSelectedIrIndexBounds(input, registry); !bounds)
    return std::unexpected(bounds.error());
  Lowering lowering(input, registry, device, options);
  return lowering.Run();
}

}  // namespace llmp::kernels::ggml
