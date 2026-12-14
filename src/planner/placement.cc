// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "planner/placement.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "format/tensor_format.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "planner/lanes.h"
#include "planner/select.h"

namespace llmp::planner {
namespace {

std::unexpected<std::string> Error(std::string detail) {
  return std::unexpected(std::move(detail));
}

constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

bool Placed(const ir::TensorDesc& t) {
  return !t.is_view() && (t.role == ir::Role::kActivation || t.role == ir::Role::kOutput);
}

}  // namespace

std::expected<std::uint64_t, std::string> RootBytes(const ir::TensorDesc& tensor) {
  const std::uint64_t unit = ir::UnitBytes(tensor.format);
  const std::uint64_t per = ir::UnitElements(tensor.format);
  if (unit == 0 || per == 0) {
    const auto parts = format::PartsOf(tensor.format);
    if (!parts) {
      return Error("a tensor's format has no size");
    }
    std::uint64_t bytes = 0;
    for (const format::PartExtent& p : parts->parts()) {
      if (p.bytes > kMax - bytes) {
        return Error("a tensor's size overflows");
      }
      bytes += p.bytes;
    }
    return bytes;
  }
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(tensor.ne(0) / per, tensor.nb[0], &bytes)) {
    return Error("a tensor's size overflows");
  }
  for (std::size_t d = 1; d < format::kMaxDims; ++d) {
    std::uint64_t reach = 0;
    if (tensor.ne(d) == 0 || __builtin_mul_overflow(tensor.ne(d) - 1, tensor.nb.at(d), &reach) ||
        reach > kMax - bytes) {
      return Error("a tensor's size overflows");
    }
    bytes += reach;
  }
  return bytes;
}

std::expected<Fit, std::string> FitIntervals(std::span<const Interval> intervals) {
  Fit fit;
  fit.offsets.reserve(intervals.size());
  if (intervals.empty()) return fit;
  const auto place = [&](const Interval& v,
                         std::uint64_t offset) -> std::expected<void, std::string> {
    if (offset > kMax - v.bytes) return Error("the activation region overflows");
    fit.offsets.push_back(offset);
    fit.extent = std::max(fit.extent, offset + v.bytes);
    return {};
  };
  // Short lifetimes (a plan without lanes: a step or a few, a mean of 8 to
  // 9 in Qwen3.8's) meet few placed intervals each, found by their first
  // steps; long ones (lanes' regions: means of 60 to 200) meet many, and
  // sorting those costs more than the scan, which walks every placed
  // interval below the result (measured on Qwen3.8's plans, F16).
  constexpr std::int64_t kShort = 32;
  std::int64_t low = intervals.front().first;
  std::int64_t high = intervals.front().last;
  std::uint64_t steps = 0;
  bool ordered = true;
  for (const Interval& v : intervals) {
    low = std::min(low, v.first);
    high = std::max(high, v.last);
    ordered = ordered && v.first <= v.last;
    // Unsigned: a span of the whole int64 range must not overflow.
    if (ordered) steps += static_cast<std::uint64_t>(v.last) - static_cast<std::uint64_t>(v.first);
  }
  const std::uint64_t span = static_cast<std::uint64_t>(high) - static_cast<std::uint64_t>(low);
  const auto count = static_cast<std::uint64_t>(intervals.size());
  if (!ordered || steps > 16 * count || span > (4 * count) + 1024) {
    // The scan: every placed interval in offset order, past each whose
    // steps meet this one's, until one starts beyond the candidate's end.
    struct Placed {
      std::uint64_t offset = 0, end = 0;
      std::int64_t first = 0, last = 0;
    };
    std::vector<Placed> placed;
    placed.reserve(intervals.size());
    for (const Interval& v : intervals) {
      std::uint64_t offset = 0;
      for (const Placed& b : placed) {
        if (b.offset >= offset + v.bytes) break;
        if (b.first <= v.last && v.first <= b.last) offset = std::max(offset, b.end);
      }
      if (auto placed_at = place(v, offset); !placed_at) return std::unexpected(placed_at.error());
      const Placed at{offset, offset + v.bytes, v.first, v.last};
      placed.insert(std::ranges::lower_bound(placed, at.offset, {}, &Placed::offset), at);
    }
    return fit;
  }
  // By first step those of at most kShort steps (one starting before this
  // one's first by more ends before it), the longer in one list: together
  // every placed interval whose steps meet this one's, swept in offset
  // order to the same lowest free offset the scan finds.
  const auto position = [&](std::int64_t step) {
    return static_cast<std::size_t>(static_cast<std::uint64_t>(step) -
                                    static_cast<std::uint64_t>(low));
  };
  std::vector<std::vector<std::uint32_t>> starting(static_cast<std::size_t>(span) + 1);
  std::vector<std::uint32_t> longer;
  std::vector<std::uint32_t> met;
  std::vector<std::uint64_t> ends;
  ends.reserve(intervals.size());
  for (std::size_t i = 0; i < intervals.size(); ++i) {
    const Interval& v = intervals[i];
    const auto meets = [&](std::uint32_t j) {
      return intervals[j].first <= v.last && v.first <= intervals[j].last;
    };
    met.clear();
    for (const std::uint32_t j : longer)
      if (meets(j)) met.push_back(j);
    const std::int64_t from = v.first - low > kShort ? v.first - kShort : low;
    for (std::size_t q = position(from); q <= position(v.last); ++q)
      for (const std::uint32_t j : starting[q])
        if (meets(j)) met.push_back(j);
    std::ranges::sort(met, {}, [&](std::uint32_t j) { return fit.offsets[j]; });
    std::uint64_t offset = 0;
    for (const std::uint32_t j : met) {
      if (fit.offsets[j] >= offset + v.bytes) break;
      offset = std::max(offset, ends[j]);
    }
    if (auto placed_at = place(v, offset); !placed_at) return std::unexpected(placed_at.error());
    ends.push_back(offset + v.bytes);
    const auto id = static_cast<std::uint32_t>(i);
    if (v.last - v.first > kShort)
      longer.push_back(id);
    else
      starting[position(v.first)].push_back(id);
  }
  return fit;
}

std::expected<Placement, std::string> PlaceActivations(
    const ir::Graph& graph, std::span<const Selected> steps, std::span<const Region> regions,
    std::span<const ir::TensorId> staged, std::uint64_t alignment, const RootBytesOf& written,
    const RootWithin& within, std::span<const ir::TensorId> preserved,
    const PhysicalStorage* physical, std::uint64_t skip_if_disjoint_at_most) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    return Error("the alignment is not a power of two");
  }
  if (physical && (physical->materialized.size() != graph.tensor_count() ||
                   physical->reads.size() != graph.nodes().size()))
    return Error("physical storage inventory differs from the graph");
  if (physical)
    for (const auto& reads : physical->reads)
      for (const auto t : reads)
        if (!t.valid() || t.v >= graph.tensor_count() || !physical->materialized[graph.root(t).v])
          return Error("a physical read names an absent materialization");
  const auto sources = [&](ir::NodeId id) -> std::span<const ir::TensorId> {
    return physical ? std::span<const ir::TensorId>(physical->reads[id.v])
                    : graph.node(id).sources();
  };
  struct Life {
    ir::TensorId tensor{};
    std::int64_t first = 0;  // the step computing it; -1 for a staged input
    std::int64_t last = 0;   // the last step reading it
    std::uint64_t bytes = 0;
    std::uint64_t offset = 0;
  };
  std::vector<Life> lives;
  std::vector<std::size_t> index(graph.tensor_count(), ~std::size_t{0});
  // A root inside another's place stands for it.
  std::vector<ir::TensorId> inside(graph.tensor_count(), ir::TensorId{});
  const auto track = [&](ir::TensorId t, std::int64_t first) -> std::expected<void, std::string> {
    if (physical && !physical->materialized[t.v]) return {};
    if (index.at(t.v) != ~std::size_t{0}) {
      return {};
    }
    if (within) {
      if (const ir::TensorId owner = within(graph, t); owner.valid() && owner != t) {
        ir::TensorId root_owner = owner;
        while (inside.at(root_owner.v).valid() && inside.at(root_owner.v) != root_owner) {
          root_owner = inside.at(root_owner.v);
        }
        inside.at(t.v) = root_owner;
        return {};
      }
    }
    auto bytes = RootBytes(graph.tensor(t));
    if (!bytes) {
      return std::unexpected(bytes.error());
    }
    if (written) {
      const std::uint64_t physical_bytes = written(graph, t);
      const ir::NodeId prod = graph.producer(t);
      const bool compact_blob =
          physical_bytes > 0 && prod.valid() && graph.node(prod).nout > 0 &&
          graph.node(prod).out[0] == t &&
          (graph.node(prod).key == ir::Fused(ir::FusedKind::kSinkhornHcPostPre) ||
           graph.node(prod).key == ir::Fused(ir::FusedKind::kHcPrep));
      bytes = compact_blob ? physical_bytes : std::max(*bytes, physical_bytes);
    }
    if (*bytes > kMax - (alignment - 1)) {
      return Error("an activation's rounded size overflows");
    }
    index.at(t.v) = lives.size();
    lives.push_back({.tensor = t,
                     .first = first,
                     .last = first,
                     .bytes = (*bytes + alignment - 1) / alignment * alignment});
    return {};
  };
  for (const ir::TensorId input : staged) {
    const ir::TensorDesc& t = graph.tensor(input);
    if (t.is_view() || (t.role != ir::Role::kInput && t.role != ir::Role::kConstant)) {
      return Error("a staged tensor is not an input leaf");
    }
    if (auto r = track(input, -1); !r) {
      return std::unexpected(r.error());
    }
  }
  std::vector<bool> stepped(graph.nodes().size(), false);
  for (std::size_t s = 0; s < steps.size(); ++s) {
    for (const ir::NodeId id : steps[s].nodes) {
      stepped.at(id.v) = true;
      for (const ir::TensorId o : graph.node(id).outputs()) {
        if (Placed(graph.tensor(o))) {
          if (auto r = track(o, static_cast<std::int64_t>(s)); !r) {
            return std::unexpected(r.error());
          }
        }
      }
    }
  }
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const ir::Node& n = graph.nodes()[i];
    if (!LaunchesNothing(n.key) && !stepped[i]) {
      return Error(std::format("node {} ({}) is computed by no step", i, ir::OpKeyName(n.key)));
    }
  }
  std::vector<ir::TensorId> root_of;
  root_of.reserve(graph.tensor_count());
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    root_of.push_back(graph.root(ir::TensorId{i}));
  }
  const auto holder = [&](ir::TensorId t) {
    ir::TensorId r = root_of[t.v];
    while (inside.at(r.v).valid() && inside.at(r.v) != r) {
      r = inside.at(r.v);
    }
    return r;
  };
  const auto read = [&](ir::TensorId t, std::int64_t s) {
    const std::size_t at = index.at(holder(t).v);
    if (at != ~std::size_t{0}) {
      lives[at].last = std::max(lives[at].last, s);
    }
  };
  for (std::size_t s = 0; s < steps.size(); ++s) {
    const auto step = static_cast<std::int64_t>(s);
    for (const ir::NodeId id : steps[s].nodes) {
      for (const ir::TensorId src : sources(id)) {
        if (!src.valid()) {
          continue;
        }
        read(src, step);
        // A prepared input keeps its source live with it.
        const ir::Node& made = graph.node(graph.producer(root_of[src.v]));
        if (made.key == ir::Primitive(ir::Op::kPrepare)) {
          read(made.src[0], step);
        }
      }
    }
  }
  // Keep operands live across adjacent post-plan fusion windows so the
  // activation allocator does not alias a later step's output onto an earlier
  // step's input and silently block lowering fusions via overlaps() checks in
  // kernels/ggml/lower.cc.
  const auto single_same_lane = [&](std::size_t idx, std::uint32_t lane) -> const ir::Node* {
    if (idx >= steps.size() || steps[idx].lane != lane || steps[idx].nodes.size() != 1) {
      return nullptr;
    }
    return &graph.node(steps[idx].nodes[0]);
  };
  const auto read_all_sources = [&](ir::NodeId id, std::int64_t until) {
    for (const ir::TensorId src : sources(id)) {
      if (src.valid()) read(src, until);
    }
  };
  const auto reads_output_at = [&](const ir::Node& consumer, const ir::Node& producer,
                                   std::size_t src_idx) -> bool {
    return producer.nout >= 1 && producer.out[0].valid() && src_idx < consumer.nsrc &&
           consumer.src[src_idx].valid() &&
           root_of[consumer.src[src_idx].v] == root_of[producer.out[0].v];
  };
  const auto reads_output_any = [&](const ir::Node& consumer, const ir::Node& producer) -> bool {
    if (producer.nout == 0 || !producer.out[0].valid()) return false;
    const ir::TensorId prod_root = root_of[producer.out[0].v];
    for (std::size_t j = 0; j < consumer.nsrc; ++j) {
      if (consumer.src[j].valid() && root_of[consumer.src[j].v] == prod_root) return true;
    }
    return false;
  };
  const auto is_bf16_to_f32 = [&](const ir::Node& n) -> bool {
    return n.key == ir::Primitive(ir::Op::kConvert) && n.nsrc >= 1 && n.src[0].valid() &&
           n.nout >= 1 && n.out[0].valid() &&
           graph.tensor(n.src[0]).format.encoding == format::Encoding::kBF16 &&
           graph.tensor(n.out[0]).format.encoding == format::Encoding::kF32;
  };
  for (std::size_t s = 0; s < steps.size(); ++s) {
    if (steps[s].nodes.size() != 1) continue;
    const std::uint32_t lane = steps[s].lane;
    const ir::NodeId id0 = steps[s].nodes[0];
    const ir::Node& n0 = graph.node(id0);
    const auto step = static_cast<std::int64_t>(s);
    // 1. Q+K RoPE sharing positions -> llmp.qkv_bias_rope (adjacent or short lookahead).
    if (n0.key == ir::Primitive(ir::Op::kRope) && n0.nsrc >= 2 && n0.src[0].valid()) {
      for (std::size_t k = s + 1, lim = std::min(steps.size(), s + 5); k < lim; ++k) {
        const ir::Node* nk = single_same_lane(k, lane);
        if (nk == nullptr) continue;
        if (nk->key == ir::Primitive(ir::Op::kRope) && nk->nsrc >= 2 && nk->src[1] == n0.src[1]) {
          read(n0.src[0], static_cast<std::int64_t>(k));
          break;
        }
      }
    }
    // 2. Add -> RmsNormMul [-> Prepare | Convert] -> llmp.add_rms_norm_mul[_f16|_q8].
    if (n0.key == ir::Primitive(ir::Op::kAdd)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr && n1->key == ir::Fused(ir::FusedKind::kRmsNormMul) &&
          reads_output_at(*n1, n0, 0)) {
        std::int64_t until = step + 1;
        if (const ir::Node* n2 = single_same_lane(s + 2, lane);
            n2 != nullptr &&
            (n2->key == ir::Primitive(ir::Op::kPrepare) ||
             n2->key == ir::Primitive(ir::Op::kConvert)) &&
            reads_output_at(*n2, *n1, 0)) {
          until = step + 2;
          if (n0.nout >= 1 && n0.out[0].valid()) read(n0.out[0], until);
        }
        read_all_sources(id0, until);
      }
      // 3. Add -> Unary(softplus) -> Mul -> llmp.add_softplus_mul.
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr && n1->key == ir::Primitive(ir::Op::kUnary) &&
          reads_output_at(*n1, n0, 0)) {
        if (const ir::Node* n2 = single_same_lane(s + 2, lane);
            n2 != nullptr && n2->key == ir::Primitive(ir::Op::kMul) && reads_output_any(*n2, *n1)) {
          read_all_sources(id0, step + 2);
        }
      }
    }
    // 4. RmsNormMul -> Prepare | Convert -> llmp.rms_norm_mul_{q8,bf16,f16}.
    if (n0.key == ir::Fused(ir::FusedKind::kRmsNormMul)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr &&
          (n1->key == ir::Primitive(ir::Op::kPrepare) ||
           n1->key == ir::Primitive(ir::Op::kConvert)) &&
          reads_output_at(*n1, n0, 0)) {
        read_all_sources(id0, step + 1);
      }
    }
    // 5. Cont -> RmsNorm | RmsNormMul [-> Rope] -> Cont elision / llmp.rms_norm_mul_rope_scaled.
    if (n0.key == ir::Primitive(ir::Op::kCont)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr &&
          (n1->key == ir::Primitive(ir::Op::kRmsNorm) ||
           n1->key == ir::Fused(ir::FusedKind::kRmsNormMul)) &&
          reads_output_at(*n1, n0, 0)) {
        std::int64_t until = step + 1;
        if (n1->key == ir::Fused(ir::FusedKind::kRmsNormMul)) {
          if (const ir::Node* n2 = single_same_lane(s + 2, lane);
              n2 != nullptr && n2->key == ir::Primitive(ir::Op::kRope) &&
              reads_output_at(*n2, *n1, 0)) {
            until = step + 2;
          }
        }
        read_all_sources(id0, until);
      }
    }
    // 6. DualRmsNormConcat -> Convert -> llmp.dual_rms_norm_concat_bf16.
    if (n0.key == ir::Fused(ir::FusedKind::kDualRmsNormConcat)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr && n1->key == ir::Primitive(ir::Op::kConvert) &&
          reads_output_at(*n1, n0, 0)) {
        read_all_sources(id0, step + 1);
      }
    }
    // 6b. KdaDecayGate -> ... -> GdnStep|GatedDeltaNet [-> NormGate] or single-token
    // GdnOwnersStep -> llmp.kda.decay_chunk[_norm_gate] / llmp.kda.owners_step_fused.
    if (n0.key == ir::Fused(ir::FusedKind::kKdaDecayGate)) {
      for (std::size_t k = s + 1; k < steps.size(); ++k) {
        const ir::Node* nk = single_same_lane(k, lane);
        if (nk == nullptr) continue;
        if ((nk->key == ir::Fused(ir::FusedKind::kGdnStep) ||
             nk->key == ir::Primitive(ir::Op::kGatedDeltaNet)) &&
            reads_output_at(*nk, n0, 3)) {
          auto until = static_cast<std::int64_t>(k);
          if (const ir::Node* ng = single_same_lane(k + 1, lane);
              ng != nullptr && ng->key == ir::Fused(ir::FusedKind::kNormGate) &&
              reads_output_at(*ng, *nk, 0)) {
            until = static_cast<std::int64_t>(k + 1);
            read_all_sources(steps[k].nodes[0], until);
          }
          read_all_sources(id0, until);
          break;
        }
        if (nk->key == ir::Fused(ir::FusedKind::kGdnOwnersStep) && reads_output_at(*nk, n0, 1)) {
          const auto p = nk->Params<ir::GdnOwnersStepParams>();
          if (p.owners >= 1 && nk->nsrc >= 1 && nk->src[0].valid() &&
              graph.tensor(nk->src[0]).ne(1) == p.owners) {
            read_all_sources(id0, static_cast<std::int64_t>(k));
          }
          break;
        }
      }
    }
    // 6c. Unary(Sigmoid) -> ... -> single-token GdnOwnersStep -> llmp.kda.owners_step_fused.
    if (n0.key == ir::Primitive(ir::Op::kUnary) &&
        n0.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSigmoid) {
      for (std::size_t k = s + 1; k < steps.size(); ++k) {
        const ir::Node* nk = single_same_lane(k, lane);
        if (nk == nullptr) continue;
        if (nk->key == ir::Fused(ir::FusedKind::kGdnOwnersStep) && reads_output_at(*nk, n0, 2)) {
          const auto p = nk->Params<ir::GdnOwnersStepParams>();
          if (p.owners >= 1 && nk->nsrc >= 1 && nk->src[0].valid() &&
              graph.tensor(nk->src[0]).ne(1) == p.owners) {
            read_all_sources(id0, static_cast<std::int64_t>(k));
          }
          break;
        }
      }
    }
    // 6d. GdnConv -> ... -> GdnStep|GatedDeltaNet [-> NormGate] ->
    // llmp.kda.conv_decay_chunk[_norm_gate], including any intervening CacheStore of conv_state.
    if (n0.key == ir::Fused(ir::FusedKind::kGdnConv)) {
      for (std::size_t k = s + 1; k < steps.size(); ++k) {
        const ir::Node* nk = single_same_lane(k, lane);
        if (nk == nullptr) continue;
        if ((nk->key == ir::Fused(ir::FusedKind::kGdnStep) ||
             nk->key == ir::Primitive(ir::Op::kGatedDeltaNet)) &&
            reads_output_at(*nk, n0, 0) && reads_output_at(*nk, n0, 1) &&
            reads_output_at(*nk, n0, 2)) {
          auto until = static_cast<std::int64_t>(k);
          if (const ir::Node* ng = single_same_lane(k + 1, lane);
              ng != nullptr && ng->key == ir::Fused(ir::FusedKind::kNormGate) &&
              reads_output_at(*ng, *nk, 0)) {
            until = static_cast<std::int64_t>(k + 1);
            read_all_sources(steps[k].nodes[0], until);
          }
          read_all_sources(id0, until);
          if (n0.nsrc >= 2 && n0.src[1].valid()) {
            const ir::TensorId hist_root = root_of[n0.src[1].v];
            for (std::size_t m = s + 1; m < k; ++m) {
              const ir::Node* nm = single_same_lane(m, lane);
              if (nm != nullptr && nm->key == ir::Primitive(ir::Op::kCacheStore) && nm->nsrc >= 3 &&
                  nm->src[0].valid() && root_of[nm->src[0].v] == hist_root) {
                read_all_sources(steps[m].nodes[0], until);
              }
            }
          }
          break;
        }
      }
    }
    // 6e. Batched 3D MatMul -> Permute({0, 2, 1, 3}) -> Cont -> strided ggml.mul_mat.cublas
    // (lower.cc 3a): keep the MatMul's sources live through Cont so Cont's output buffer
    // never aliases mm->src[0] or mm->src[1].
    if (n0.key == ir::Primitive(ir::Op::kMatMul) && n0.nout >= 1 && n0.out[0].valid()) {
      const auto& mm_out = graph.tensor(n0.out[0]);
      if (mm_out.ne(2) > 1 && mm_out.ne(3) == 1) {
        for (std::size_t k = s + 1, lim = std::min(steps.size(), s + 3); k < lim; ++k) {
          const ir::Node* nk = single_same_lane(k, lane);
          if (nk == nullptr) break;
          if (nk->key == ir::Primitive(ir::Op::kPermute) && reads_output_at(*nk, n0, 0)) continue;
          if (nk->key == ir::Primitive(ir::Op::kCont) && reads_output_at(*nk, n0, 0) &&
              nk->nsrc >= 1 && nk->src[0].valid()) {
            const ir::Node& perm = graph.node(graph.producer(nk->src[0]));
            if (perm.key == ir::Primitive(ir::Op::kPermute) && perm.nsrc >= 1 &&
                perm.src[0] == n0.out[0] &&
                perm.Params<ir::PermuteParams>().axes == std::array<std::uint8_t, 4>{0, 2, 1, 3}) {
              read_all_sources(id0, static_cast<std::int64_t>(k));
            }
          }
          break;
        }
      }
    }
    // 7. RmsNormMulAdd -> [Mul] -> RmsNormMul -> Convert -> llmp.norm_add_norm_f32 (F16 epilogue).
    if (n0.key == ir::Fused(ir::FusedKind::kRmsNormMulAdd)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane); n1 != nullptr) {
        if (n1->key == ir::Fused(ir::FusedKind::kRmsNormMul) && reads_output_at(*n1, n0, 0)) {
          if (const ir::Node* n2 = single_same_lane(s + 2, lane);
              n2 != nullptr && n2->key == ir::Primitive(ir::Op::kConvert) &&
              reads_output_at(*n2, *n1, 0)) {
            read_all_sources(id0, step + 2);
          }
        } else if (n1->key == ir::Primitive(ir::Op::kMul) && reads_output_any(*n1, n0)) {
          if (const ir::Node* n2 = single_same_lane(s + 2, lane);
              n2 != nullptr && n2->key == ir::Fused(ir::FusedKind::kRmsNormMul) &&
              reads_output_at(*n2, *n1, 0)) {
            if (const ir::Node* n3 = single_same_lane(s + 3, lane);
                n3 != nullptr && n3->key == ir::Primitive(ir::Op::kConvert) &&
                reads_output_at(*n3, *n2, 0)) {
              read_all_sources(id0, step + 3);
            }
          }
        }
      }
    }
    // 8. MoeCombine | MoeExperts -> Add | HcCombine | HcPrep ->
    // llmp.moe_combine_{add,hc,hc_prep}, plus L2-tiled HC corridor
    // (HcPrep -> hc_down -> hc_lo -> MatMulHcFold | hc_up -> HcFold).
    const auto next_real_same_lane = [&](std::size_t from,
                                         std::uint32_t l) -> std::optional<std::size_t> {
      for (std::size_t k = from + 1; k < steps.size(); ++k) {
        if (steps[k].lane != l || steps[k].nodes.size() != 1) return std::nullopt;
        if (LaunchesNothing(graph.node(steps[k].nodes[0]).key)) continue;
        return k;
      }
      return std::nullopt;
    };
    struct HcCorridorSpan {
      std::size_t down_idx = 0;
      std::size_t lo_idx = 0;
      std::size_t end_idx = 0;
    };
    const auto hc_corridor_span = [&](std::size_t prep_idx,
                                      std::uint32_t l) -> std::optional<HcCorridorSpan> {
      const ir::Node& prep = graph.node(steps[prep_idx].nodes[0]);
      if (prep.key != ir::Fused(ir::FusedKind::kHcPrep) || prep.nsrc < 3 || prep.nout < 1 ||
          !prep.src[0].valid() || !prep.out[0].valid()) {
        return std::nullopt;
      }
      if (graph.tensor(prep.src[0]).ne(2) <= 16) return std::nullopt;
      const auto down_idx = next_real_same_lane(prep_idx, l);
      if (!down_idx) return std::nullopt;
      const ir::Node& down = graph.node(steps[*down_idx].nodes[0]);
      if (down.key != ir::Primitive(ir::Op::kMatMul) || !reads_output_at(down, prep, 1)) {
        return std::nullopt;
      }
      const auto lo_idx = next_real_same_lane(*down_idx, l);
      if (!lo_idx) return std::nullopt;
      const ir::Node& lo = graph.node(steps[*lo_idx].nodes[0]);
      if (lo.key != ir::Fused(ir::FusedKind::kScaledUnary) || !reads_output_at(lo, down, 0)) {
        return std::nullopt;
      }
      const auto fold_idx = next_real_same_lane(*lo_idx, l);
      if (!fold_idx) return std::nullopt;
      const ir::Node& fold = graph.node(steps[*fold_idx].nodes[0]);
      if (fold.key == ir::Fused(ir::FusedKind::kMatMulHcFold) && reads_output_at(fold, lo, 1) &&
          reads_output_at(fold, prep, 2)) {
        return HcCorridorSpan{.down_idx = *down_idx, .lo_idx = *lo_idx, .end_idx = *fold_idx};
      }
      if (fold.key == ir::Primitive(ir::Op::kMatMul) && reads_output_at(fold, lo, 1)) {
        const auto mix_idx = next_real_same_lane(*fold_idx, l);
        if (mix_idx) {
          const ir::Node& mix = graph.node(steps[*mix_idx].nodes[0]);
          if (mix.key == ir::Fused(ir::FusedKind::kHcFold) && reads_output_at(mix, prep, 0) &&
              reads_output_at(mix, fold, 1)) {
            return HcCorridorSpan{.down_idx = *down_idx, .lo_idx = *lo_idx, .end_idx = *mix_idx};
          }
        }
      }
      return std::nullopt;
    };
    if (n0.key == ir::Fused(ir::FusedKind::kMoeCombine) ||
        n0.key == ir::Fused(ir::FusedKind::kMoeExperts)) {
      if (const auto s1 = next_real_same_lane(s, lane); s1.has_value()) {
        const ir::Node& n1 = graph.node(steps[*s1].nodes[0]);
        if (reads_output_any(n1, n0)) {
          const bool taken_by_add_norm =
              n1.key == ir::Primitive(ir::Op::kAdd) &&
              [&]() {
                const auto s2 = next_real_same_lane(*s1, lane);
                return s2.has_value() &&
                       graph.node(steps[*s2].nodes[0]).key ==
                           ir::Fused(ir::FusedKind::kRmsNormMul) &&
                       reads_output_at(graph.node(steps[*s2].nodes[0]), n1, 0);
              }();
          if ((n1.key == ir::Primitive(ir::Op::kAdd) && !taken_by_add_norm) ||
              n1.key == ir::Fused(ir::FusedKind::kHcCombine)) {
            read_all_sources(id0, static_cast<std::int64_t>(*s1));
          } else if (n1.key == ir::Fused(ir::FusedKind::kHcPrep)) {
            const auto span = hc_corridor_span(*s1, lane);
            const std::size_t end = span ? span->end_idx : *s1;
            read_all_sources(id0, static_cast<std::int64_t>(end));
            if (n0.nout >= 1 && n0.out[0].valid()) {
              read(n0.out[0], static_cast<std::int64_t>(end));
            }
          }
        }
      }
    }
    if (n0.key == ir::Fused(ir::FusedKind::kHcPrep)) {
      if (const auto span = hc_corridor_span(s, lane); span.has_value()) {
        const auto until = static_cast<std::int64_t>(span->end_idx);
        read_all_sources(id0, until);
        const ir::Node& down = graph.node(steps[span->down_idx].nodes[0]);
        if (down.nout >= 1 && down.out[0].valid()) read(down.out[0], until);
        const ir::Node& lo = graph.node(steps[span->lo_idx].nodes[0]);
        if (lo.nout >= 1 && lo.out[0].valid()) read(lo.out[0], until);
      }
    }
    // 9. MatMulGlu | MatMulIdGlu -> Prepare -> llmp.vecq.glu_q8.
    if (n0.key == ir::Fused(ir::FusedKind::kMatMulGlu) ||
        n0.key == ir::Fused(ir::FusedKind::kMatMulIdGlu)) {
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr && n1->key == ir::Primitive(ir::Op::kPrepare) &&
          reads_output_at(*n1, n0, 0)) {
        read_all_sources(id0, step + 1);
      }
    }
    // 10. [RmsNorm] -> [Mul] -> L2Clip -> [Scale] -> [Mul] -> llmp.l2_clip.fused.
    if (n0.key == ir::Primitive(ir::Op::kRmsNorm) || n0.key == ir::Primitive(ir::Op::kMul) ||
        n0.key == ir::Fused(ir::FusedKind::kL2Clip)) {
      std::size_t cur = s;
      const ir::Node* cur_n = &n0;
      bool seen_clip = (n0.key == ir::Fused(ir::FusedKind::kL2Clip));
      if (!seen_clip) {
        if (const ir::Node* nxt = single_same_lane(cur + 1, lane);
            nxt != nullptr && reads_output_any(*nxt, *cur_n)) {
          if (n0.key == ir::Primitive(ir::Op::kRmsNorm) &&
              nxt->key == ir::Primitive(ir::Op::kMul)) {
            cur += 1;
            cur_n = nxt;
            if (const ir::Node* nxt2 = single_same_lane(cur + 1, lane);
                nxt2 != nullptr && nxt2->key == ir::Fused(ir::FusedKind::kL2Clip) &&
                reads_output_at(*nxt2, *cur_n, 0)) {
              cur += 1;
              cur_n = nxt2;
              seen_clip = true;
            }
          } else if (nxt->key == ir::Fused(ir::FusedKind::kL2Clip)) {
            cur += 1;
            cur_n = nxt;
            seen_clip = true;
          }
        }
      }
      if (seen_clip) {
        if (const ir::Node* nxt = single_same_lane(cur + 1, lane);
            nxt != nullptr && nxt->key == ir::Primitive(ir::Op::kScale) &&
            reads_output_at(*nxt, *cur_n, 0)) {
          cur += 1;
          cur_n = nxt;
        }
        if (const ir::Node* nxt = single_same_lane(cur + 1, lane);
            nxt != nullptr && nxt->key == ir::Primitive(ir::Op::kMul) &&
            reads_output_any(*nxt, *cur_n)) {
          cur += 1;
        }
        if (cur > s && n0.nsrc >= 1 && n0.src[0].valid()) {
          read(n0.src[0], static_cast<std::int64_t>(cur));
        }
      }
    }
    // 11. BlockMix -> ([Cont] -> RmsNorm | RmsNormMul -> [Convert]){1..4} -> llmp.block_mix_rms_norm*.
    if (n0.key == ir::Fused(ir::FusedKind::kBlockMix)) {
      std::size_t cur = s + 1;
      std::size_t last = s;
      int norms = 0;
      while (norms < 4) {
        const ir::Node* nxt = single_same_lane(cur, lane);
        if (nxt == nullptr) break;
        if (nxt->key == ir::Primitive(ir::Op::kCont)) {
          cur += 1;
          continue;
        }
        if (nxt->key == ir::Primitive(ir::Op::kRmsNorm) ||
            nxt->key == ir::Fused(ir::FusedKind::kRmsNormMul)) {
          last = cur;
          cur += 1;
          ++norms;
          if (const ir::Node* cv = single_same_lane(cur, lane);
              cv != nullptr && cv->key == ir::Primitive(ir::Op::kConvert) &&
              reads_output_at(*cv, *nxt, 0)) {
            last = cur;
            cur += 1;
          }
          continue;
        }
        break;
      }
      if (norms > 0 && last > s) {
        read_all_sources(id0, static_cast<std::int64_t>(last));
      }
      // 11b. BlockMix -> DualRmsNormConcat -> [Convert] ->
      // llmp.block_mix_dual_rms_norm_concat[_bf16].
      if (const ir::Node* n1 = single_same_lane(s + 1, lane);
          n1 != nullptr && n1->key == ir::Fused(ir::FusedKind::kDualRmsNormConcat) &&
          reads_output_any(*n1, n0)) {
        std::size_t dual_last = s + 1;
        if (const ir::Node* n2 = single_same_lane(s + 2, lane);
            n2 != nullptr && n2->key == ir::Primitive(ir::Op::kConvert) &&
            reads_output_at(*n2, *n1, 0)) {
          dual_last = s + 2;
        }
        const auto until = static_cast<std::int64_t>(dual_last);
        read_all_sources(id0, until);
        read_all_sources(steps[s + 1].nodes[0], until);
        if (n0.nout >= 1 && n0.out[0].valid()) read(n0.out[0], until);
      }
    }
    // 12. Consecutive BF16->F32 Convert steps -> llmp.batch_bf16_to_f32.
    if (is_bf16_to_f32(n0)) {
      std::size_t end_conv = s;
      while (end_conv + 1 < steps.size() && end_conv - s < 15) {
        const ir::Node* nxt = single_same_lane(end_conv + 1, lane);
        if (nxt == nullptr || !is_bf16_to_f32(*nxt)) break;
        ++end_conv;
      }
      if (end_conv > s) {
        read(n0.src[0], static_cast<std::int64_t>(end_conv));
      }
    }
  }
  for (const Region& region : regions) {
    const auto first = static_cast<std::int64_t>(region.first);
    const auto last = static_cast<std::int64_t>(region.last);
    const auto widen = [&](ir::TensorId t) {
      const std::size_t at = index.at(holder(t).v);
      if (at != ~std::size_t{0}) {
        Life& life = lives[at];
        life.first = life.first < 0 ? life.first : std::min(life.first, first);
        life.last = std::max(life.last, last);
      }
    };
    for (std::size_t s = region.first; s <= region.last && s < steps.size(); ++s) {
      for (const ir::NodeId id : steps[s].nodes) {
        const ir::Node& n = graph.node(id);
        for (const ir::TensorId o : n.outputs()) {
          widen(o);
        }
        for (const ir::TensorId src : sources(id)) {
          if (src.valid()) {
            widen(src);
          }
        }
      }
    }
  }
  const auto end = static_cast<std::int64_t>(steps.size());
  const auto to_end = [&](ir::TensorId t) {
    const std::size_t at = index.at(holder(t).v);
    if (at != ~std::size_t{0}) {
      lives[at].last = end;
    }
  };
  for (std::size_t i = graph.nodes().size(); i-- > 0;) {
    const ir::Node& n = graph.nodes()[i];
    if (!LaunchesNothing(n.key)) {
      for (const ir::TensorId o : n.outputs()) {
        to_end(o);
      }
      break;
    }
  }
  for (const auto list : {graph.outputs(), graph.keep()}) {
    for (const ir::TensorId t : list) {
      to_end(t);
    }
  }
  for (const ir::TensorId t : preserved) {
    to_end(t);
    if (const std::size_t at = index.at(holder(t).v); at != ~std::size_t{0}) lives[at].first = -1;
  }
  // In-place Concat(a, b, axis=1) placement: when both operands are single-consumer,
  // non-escaping, contiguous 2D activations (ne[2] == ne[3] == 1) whose exact byte
  // extents partition dst with bytes(a) % alignment == 0, alias `a` to [0..bytes(a))
  // and `b` to [bytes(a)..bytes(a)+bytes(b)) of `dst` and widen `dst`'s lifetime to
  // cover both producers. This eliminates workspace duplication and enables concat
  // elision once lowering skips contiguous in-place dim-1 concats.
  struct SubSlice {
    ir::TensorId parent{};
    std::uint64_t delta = 0;
  };
  std::vector<SubSlice> sub_slice(graph.tensor_count());
  std::vector<bool> aliased(lives.size(), false);
  {
    std::vector<std::uint32_t> root_readers(graph.tensor_count(), 0);
    std::vector<ir::NodeId> only_reader(graph.tensor_count(), ir::NodeId{});
    for (const Selected& step : steps) {
      for (const ir::NodeId id : step.nodes) {
        for (const ir::TensorId src : sources(id)) {
          if (!src.valid()) continue;
          const ir::TensorId r = root_of[src.v];
          ++root_readers[r.v];
          only_reader[r.v] = id;
        }
      }
    }
    std::vector<bool> escaped(graph.tensor_count(), false);
    const auto mark_escaped = [&](ir::TensorId t) {
      if (t.valid()) escaped[root_of[t.v].v] = true;
    };
    for (const ir::TensorId t : staged) mark_escaped(t);
    for (const auto list : {graph.outputs(), graph.keep(), preserved}) {
      for (const ir::TensorId t : list) mark_escaped(t);
    }
    for (std::size_t i = graph.nodes().size(); i-- > 0;) {
      const ir::Node& n = graph.nodes()[i];
      if (!LaunchesNothing(n.key)) {
        for (const ir::TensorId o : n.outputs()) mark_escaped(o);
        break;
      }
    }
    std::vector<bool> has_inner(graph.tensor_count(), false);
    for (std::uint32_t t = 0; t < graph.tensor_count(); ++t) {
      if (inside[t].valid()) {
        has_inner[t] = true;
        has_inner[inside[t].v] = true;
      }
    }
    const auto unwrap_root = [&](ir::TensorId t) -> std::optional<ir::TensorId> {
      const ir::TensorDesc& td_in = graph.tensor(t);
      if (!td_in.is_view()) return t;
      const ir::TensorId root = root_of[t.v];
      if (!root.valid() || root == t) return std::nullopt;
      const ir::TensorDesc& tr = graph.tensor(root);
      if (tr.is_view() || td_in.view_offset != 0 || td_in.format.encoding != tr.format.encoding ||
          !ir::IsContiguous(td_in) || !ir::IsContiguous(tr)) {
        return std::nullopt;
      }
      const auto view_bytes = RootBytes(td_in);
      const auto root_bytes = RootBytes(tr);
      if (!view_bytes || !root_bytes || *view_bytes != *root_bytes) return std::nullopt;
      return root;
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
      if (steps[s].nodes.size() != 1) continue;
      const ir::NodeId id = steps[s].nodes[0];
      const ir::Node& n = graph.node(id);
      if (n.key != ir::Primitive(ir::Op::kConcat) || n.nsrc != 2 || n.nout != 1 ||
          n.Params<ir::ConcatParams>().dim != 1) {
        continue;
      }
      const ir::TensorId a = n.src[0];
      const ir::TensorId b = n.src[1];
      const ir::TensorId dst = n.out[0];
      if (!a.valid() || !b.valid() || !dst.valid()) continue;
      const auto ra = unwrap_root(a);
      const auto rb = unwrap_root(b);
      if (!ra || !rb || *ra == *rb || *ra == dst || *rb == dst) continue;
      const ir::TensorDesc& ta = graph.tensor(a);
      const ir::TensorDesc& tb = graph.tensor(b);
      const ir::TensorDesc& tra = graph.tensor(*ra);
      const ir::TensorDesc& trb = graph.tensor(*rb);
      const ir::TensorDesc& td = graph.tensor(dst);
      if (td.is_view() || tra.role != ir::Role::kActivation || trb.role != ir::Role::kActivation ||
          !Placed(td)) {
        continue;
      }
      const std::size_t ia = index.at(ra->v);
      const std::size_t ib = index.at(rb->v);
      const std::size_t idst = index.at(dst.v);
      if (ia == ~std::size_t{0} || ib == ~std::size_t{0} || idst == ~std::size_t{0} ||
          aliased[ia] || aliased[ib] || aliased[idst]) {
        continue;
      }
      if (root_readers[ra->v] != 1 || only_reader[ra->v] != id || escaped[ra->v] ||
          has_inner[ra->v] || root_readers[rb->v] != 1 || only_reader[rb->v] != id ||
          escaped[rb->v] || has_inner[rb->v]) {
        continue;
      }
      if (ta.ne(2) != 1 || ta.ne(3) != 1 || tb.ne(2) != 1 || tb.ne(3) != 1 || td.ne(2) != 1 ||
          td.ne(3) != 1 || ta.ne(0) != tb.ne(0) || td.ne(0) != ta.ne(0) ||
          td.ne(1) != ta.ne(1) + tb.ne(1) || ta.format.encoding != td.format.encoding ||
          tb.format.encoding != td.format.encoding || ir::UnitBytes(td.format) == 0 ||
          ir::UnitElements(td.format) == 0 || !ir::IsContiguous(ta) || !ir::IsContiguous(tb) ||
          !ir::IsContiguous(td)) {
        continue;
      }
      const auto ba = RootBytes(ta);
      const auto bb = RootBytes(tb);
      const auto bd = RootBytes(td);
      if (!ba || !bb || !bd || *ba > kMax - *bb || *ba + *bb != *bd || (*ba % alignment) != 0) {
        continue;
      }
      if (written && (written(graph, *ra) > *ba || written(graph, *rb) > *bb)) continue;
      const auto step = static_cast<std::int64_t>(s);
      if (lives[ia].first >= step || lives[ib].first >= step) continue;
      lives[idst].first = std::min({lives[idst].first, lives[ia].first, lives[ib].first});
      lives[idst].last = std::max({lives[idst].last, lives[ia].last, lives[ib].last});
      aliased[ia] = true;
      aliased[ib] = true;
      sub_slice[ra->v] = {.parent = dst, .delta = 0};
      sub_slice[rb->v] = {.parent = dst, .delta = *ba};
    }
  }
  const auto resolve_aliased = [&]() {
    for (std::size_t i = 0; i < lives.size(); ++i) {
      if (!aliased[i]) continue;
      ir::TensorId cur = lives[i].tensor;
      std::uint64_t delta = 0;
      while (sub_slice[cur.v].parent.valid()) {
        delta += sub_slice[cur.v].delta;
        cur = sub_slice[cur.v].parent;
      }
      lives[i].offset = lives[index.at(cur.v)].offset + delta;
    }
  };
  std::uint64_t disjoint_extent = 0;
  bool overflow = false;
  for (std::size_t i = 0; i < lives.size(); ++i) {
    if (aliased[i]) continue;
    if (__builtin_add_overflow(disjoint_extent, lives[i].bytes, &disjoint_extent)) {
      overflow = true;
      break;
    }
  }
  if (!overflow && skip_if_disjoint_at_most > 0 && disjoint_extent <= skip_if_disjoint_at_most) {
    Placement placement{.alignment = alignment};
    placement.offsets.reserve(lives.size());
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < lives.size(); ++i) {
      if (aliased[i]) continue;
      lives[i].offset = at;
      at += lives[i].bytes;
    }
    resolve_aliased();
    for (const Life& life : lives) {
      placement.offsets.emplace_back(life.tensor, life.offset);
    }
    placement.extent = at;
    return placement;
  }
  std::vector<std::size_t> order;
  order.reserve(lives.size());
  for (std::size_t i = 0; i < lives.size(); ++i) {
    if (!aliased[i]) order.push_back(i);
  }
  std::ranges::stable_sort(
      order, [&](std::size_t a, std::size_t b) { return lives[a].bytes > lives[b].bytes; });
  Placement placement{.alignment = alignment};
  std::vector<Interval> intervals;
  intervals.reserve(order.size());
  for (const std::size_t i : order)
    intervals.push_back({.first = lives[i].first, .last = lives[i].last, .bytes = lives[i].bytes});
  auto fit = FitIntervals(intervals);
  if (!fit) return std::unexpected(std::move(fit.error()));
  for (std::size_t k = 0; k < order.size(); ++k) lives[order[k]].offset = fit->offsets[k];
  resolve_aliased();
  placement.extent = fit->extent;
  placement.offsets.reserve(lives.size());
  for (const Life& life : lives) {
    placement.offsets.emplace_back(life.tensor, life.offset);
  }
  return placement;
}

}  // namespace llmp::planner
