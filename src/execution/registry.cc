// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/registry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/sha256.h"
#include "execution/fusion_ranks.h"
#include "execution/rank_data.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/decompose.h"
#include "ir/op.h"

namespace llmp::execution {
namespace {

std::unexpected<PlanRejection> Rejected(PlanError error, std::size_t operation,
                                        std::string detail) {
  return std::unexpected(
      PlanRejection{.error = error, .operation = operation, .detail = std::move(detail)});
}

// Fields are length-prefixed, so no two sequences of fields hash alike by
// moving bytes from one field to the next.
void Field(base::Sha256& hash, std::string_view text) {
  std::array<std::uint8_t, 8> length{};
  for (std::size_t i = 0; i < length.size(); ++i) {
    length[i] = static_cast<std::uint8_t>(static_cast<std::uint64_t>(text.size()) >> (8 * i));
  }
  hash.Update(std::as_bytes(std::span(length)));
  hash.Update(text);
}

bool ValidName(std::string_view name) {
  return !name.empty() && name.size() <= Registry::kMaxName &&
         std::ranges::all_of(name, [](char c) {
           return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_';
         });
}

// The registry index of the implementation a plan names for its operation
// at `position`: never another implementation, whatever the registry has.
std::expected<std::size_t, PlanRejection> Lookup(const Registry& registry,
                                                 llmp::ir::OpKey operation, std::string_view name,
                                                 std::size_t position) {
  if (!ValidName(name)) {
    return Rejected(PlanError::kInvalid, position, "not an implementation name");
  }
  const auto found = registry.Find(name);
  if (!found) {
    return Rejected(PlanError::kUnsupported, position,
                    std::format("no implementation {} in this build", name));
  }
  const Implementation& implementation = registry.at(*found);
  if (implementation.operation != operation) {
    return Rejected(
        PlanError::kWrongOperation, position,
        std::format("{} implements {}, not {}", name, llmp::ir::OpKeyName(implementation.operation),
                    llmp::ir::OpKeyName(operation)));
  }
  return *found;
}

// A capability's identity text: every field but the predicate.
std::string CapabilityText(const Capability& c) {
  std::string text = std::format("op {}; operands", ir::OpKeyName(c.op));
  for (const OperandRule& rule : c.operands) {
    text += std::format(" [{}:", rule.operand);
    for (const format::Encoding e : rule.encodings) {
      text += std::format(" {}", format::Info(e).name);
    }
    text += " /";
    for (const format::Layout l : rule.layouts) {
      text += std::format(" {}", format::Info(l).name);
    }
    text += "]";
  }
  text += std::format(
      "; device {}-{} needs {}; rows {}-{} k%{} n%{}; rung {}; expansion {}; lossy {}; "
      "row_invariant {}; capturable {}; group {}; priority {}",
      c.device.min_arch, c.device.max_arch, c.device.needs, c.shape.min_rows, c.shape.max_rows,
      c.shape.k_multiple, c.shape.n_multiple, static_cast<int>(c.rung),
      static_cast<int>(c.expansion), c.lossy, c.row_invariant, c.capturable, c.group, c.priority);
  // Added only when set, so that the identities of capabilities without
  // them are unchanged.
  if (c.device.forbids != 0U) text += std::format("; forbids {}", c.device.forbids);
  if (c.needs_state_span) text += "; needs contiguous state span";
  if (c.expands) text += "; concrete expansion predicate";
  if (c.fusion_needs_measurement) text += "; automatic fusion requires measurement";
  if (c.priority_for) text += "; concrete workload priority";
  if (c.rung_for) text += "; concrete operand rung";
  if (c.product_arithmetic) text += "; authenticated product arithmetic recipe";
  if (c.pitched_output) text += "; output 0 at source 0's row pitch";
  if (c.needs_tuning) {
    text += "; needs tuning";
  }
  if (c.batch != 0) {
    text += std::format("; batch {}", c.batch);
  }
  if (!c.launches.empty()) {
    text += "; launches";
    for (const std::string_view l : c.launches) {
      text += std::format(" {}", l);
    }
  }
  return text;
}

// A primitive op, or kFused with the kind it names; both in the op set.
bool ValidOpKey(ir::OpKey key) {
  return ir::OpName(key.op) != "unknown" && ir::FusedKindName(key.fused) != "unknown" &&
         (key.op == ir::Op::kFused) == (key.fused != ir::FusedKind::kNone);
}

bool ValidCapability(const Capability& c) {
  if (!ValidOpKey(c.op)) {
    return false;
  }
  const bool known_rung = c.rung == Rung::kNative || c.rung == Rung::kOnChipDecode ||
                          c.rung == Rung::kBf16Decode || c.rung == Rung::kPrimitive;
  if (!known_rung || static_cast<std::uint8_t>(c.expansion) > 2 ||
      (!c.group.empty() && !ValidName(c.group)) || c.shape.min_rows > c.shape.max_rows ||
      c.shape.k_multiple == 0 || c.shape.n_multiple == 0 || c.device.min_arch > c.device.max_arch ||
      (c.device.needs & c.device.forbids) != 0U) {
    return false;
  }
  for (std::size_t i = 0; i < c.operands.size(); ++i) {
    for (std::size_t j = i + 1; j < c.operands.size(); ++j) {
      if (c.operands[i].operand == c.operands[j].operand) {
        return false;
      }
    }
    for (const format::Encoding e : c.operands[i].encodings) {
      if (static_cast<std::size_t>(e) >= format::Encodings().size()) {
        return false;
      }
    }
    for (const format::Layout l : c.operands[i].layouts) {
      if (static_cast<std::size_t>(l) >= format::Layouts().size()) {
        return false;
      }
    }
  }
  return true;
}

// Every rule that constrains an operand finds it in the query, in a format
// the rule takes: a query that leaves a constrained operand out does not
// match (an operand no rule names is unconstrained).
bool OperandsMatch(const Capability& c, std::span<const OperandFormat> operands) {
  for (const OperandRule& rule : c.operands) {
    if (rule.encodings.empty() && rule.layouts.empty()) {
      continue;
    }
    const auto operand = std::ranges::find_if(
        operands, [&](const OperandFormat& o) { return o.operand == rule.operand; });
    if (operand == operands.end() ||
        (!rule.encodings.empty() &&
         std::ranges::find(rule.encodings, operand->encoding) == rule.encodings.end()) ||
        (!rule.layouts.empty() &&
         std::ranges::find(rule.layouts, operand->layout) == rule.layouts.end())) {
      return false;
    }
  }
  return true;
}

bool Computes(const Capability& c, const CapabilityQuery& q) {
  if (c.op != q.op || !OperandsMatch(c, q.operands)) {
    return false;
  }
  if (q.arch < c.device.min_arch || q.arch > c.device.max_arch ||
      (q.features & c.device.needs) != c.device.needs || (q.features & c.device.forbids) != 0U) {
    return false;
  }
  if (q.rows < c.shape.min_rows || q.rows > c.shape.max_rows || q.k % c.shape.k_multiple != 0 ||
      q.n % c.shape.n_multiple != 0) {
    return false;
  }
  if (q.op.op == ir::Op::kMatMul || q.op.op == ir::Op::kMatMulId ||
      q.op == ir::Fused(ir::FusedKind::kGroupedMatMul) ||
      q.op == ir::Fused(ir::FusedKind::kPreparedI16Product) ||
      q.op == ir::Fused(ir::FusedKind::kPreparedFp8Product) ||
      q.op == ir::Fused(ir::FusedKind::kPreparedFp4Product) ||
      q.op == ir::Fused(ir::FusedKind::kPreparedQ8Product)) {
    ir::ProductParams product{};
    if (q.params.size() >= sizeof(product)) std::memcpy(&product, q.params.data(), sizeof(product));
    if (product.arithmetic != ir::ProductArithmetic::kImplementation &&
        (!c.product_arithmetic || c.product_arithmetic(q) != product.arithmetic))
      return false;
  } else if (q.op == ir::Fused(ir::FusedKind::kMatMulGlu) ||
             q.op == ir::Fused(ir::FusedKind::kPreparedI16ProductGlu)) {
    ir::GluParams glu{};
    if (q.params.size() >= sizeof(glu)) std::memcpy(&glu, q.params.data(), sizeof(glu));
    if (glu.arithmetic != ir::ProductArithmetic::kImplementation &&
        (!c.product_arithmetic || c.product_arithmetic(q) != glu.arithmetic))
      return false;
  } else if (q.op == ir::Fused(ir::FusedKind::kMatMulIdGlu) ||
             q.op == ir::Fused(ir::FusedKind::kRoutedExperts)) {
    ir::MoeExpertsParams experts{};
    if (q.params.size() >= sizeof(experts)) std::memcpy(&experts, q.params.data(), sizeof(experts));
    if (experts.glu.arithmetic != ir::ProductArithmetic::kImplementation &&
        (!c.product_arithmetic || c.product_arithmetic(q) != experts.glu.arithmetic))
      return false;
  }
  const bool expands = Expands(c, q);
  if (expands && q.rows <= q.policy.max_decode_rows) {
    return false;
  }
  if (c.needs_state_span && !q.state_span) return false;
  // A row-invariant plan (D-092) takes row-invariant implementations, and
  // any implementation of a one-query-row attention: an exact verify's
  // per-row attention (components/attention.cc) is the one-row decode
  // step's own node, so it takes that step's kernel.
  const bool one_row_attention = q.op == ir::Primitive(ir::Op::kAttention) && q.rows == 1;
  if ((c.lossy && !q.policy.allow_lossy) ||
      (q.row_invariant && !c.row_invariant && !one_row_attention) ||
      (q.capturable && !c.capturable)) {
    return false;
  }
  return c.accepts == nullptr || c.accepts(q);
}

// Explicit exact-shape or all-positive-rows algorithm qualification.
bool Tuned(const Implementation& implementation, const CapabilityQuery& q) {
  if (!implementation.capability) return false;
  return !implementation.capability->needs_tuning ||
         std::ranges::any_of(q.tuned, [&](const TunedShape& t) {
           return MatchesTunedShape(t, implementation.name, q);
         });
}

}  // namespace

bool MatchesTunedShape(const TunedShape& t, std::string_view implementation,
                       const CapabilityQuery& q) {
  if (t.op && *t.op != q.op) return false;
  if (t.glu_kind) {
    if (q.params.size() < sizeof(ir::GluParams)) return false;
    ir::GluParams glu{};
    std::memcpy(&glu, q.params.data(), sizeof(glu));
    if (glu.kind != *t.glu_kind) return false;
  }
  if (t.heads != 0 || t.kv_heads != 0 || t.kv_len != 0) {
    const auto q_op = std::ranges::find(q.operands, std::uint8_t{0}, &OperandFormat::operand);
    const auto k_op = std::ranges::find(q.operands, std::uint8_t{1}, &OperandFormat::operand);
    if (t.heads != 0 && (q_op == q.operands.end() || q_op->ne[2] != t.heads)) return false;
    if (t.kv_heads != 0 && (k_op == q.operands.end() || k_op->ne[2] != t.kv_heads)) return false;
    if (t.kv_len != 0 && (k_op == q.operands.end() || k_op->ne[1] != t.kv_len)) return false;
  }
  if (t.experts != 0 || t.active_experts != 0) {
    const auto w_op = std::ranges::find(q.operands, std::uint8_t{0}, &OperandFormat::operand);
    const auto ids_op = std::ranges::find(q.operands, std::uint8_t{2}, &OperandFormat::operand);
    if (t.experts != 0 && (w_op == q.operands.end() || w_op->ne[2] != t.experts)) return false;
    if (t.active_experts != 0 &&
        (ids_op == q.operands.end() || ids_op->ne[0] != t.active_experts)) {
      return false;
    }
  }
  return t.implementation == implementation &&
         (t.all_rows ? t.rows == 1 && q.rows > 0 : t.rows == q.rows) && t.k == q.k && t.n == q.n &&
         (!t.weight_codebook || format::IsValidCodebook(*t.weight_codebook)) &&
         std::ranges::all_of(q.operands,
                             [&](const auto& o) {
                               return o.operand != 0 ||
                                      (format::CodebookOf(o.encoding, o.params) ==
                                           t.weight_codebook.value_or(format::Codebook::kNone) &&
                                       (t.weight_bits == 0 || o.params.k_bits == t.weight_bits) &&
                                       (!t.weight_encoding || o.encoding == *t.weight_encoding));
                             }) &&
         ((!t.weight_codebook && t.weight_bits == 0 && !t.weight_encoding) ||
          std::ranges::any_of(q.operands, [](const auto& o) { return o.operand == 0; })) &&
         (!t.output_encoding ||
          (std::ranges::any_of(q.operands,
                               [](const auto& o) { return o.operand == kOutputOperand; }) &&
           std::ranges::all_of(q.operands, [&](const auto& o) {
             return o.operand != kOutputOperand || o.encoding == *t.output_encoding;
           })));
}

// A row-invariant query (D-092's exact verify) asks for its one-row step's
// winner: each of its rows computes what that step computes, so it takes the
// kernel that step takes (in its row-invariant form), whatever wins at its
// own row count.
bool HasMeasuredWinner(const CapabilityQuery& query, std::string_view implementation) {
  CapabilityQuery decided = query;
  if (decided.row_invariant) decided.rows = 1;
  return std::ranges::any_of(query.tuned, [&](const TunedShape& t) {
    return t.measured_winner && MatchesTunedShape(t, implementation, decided);
  });
}

bool Expands(const Capability& c, const CapabilityQuery& q) {
  bool expands = c.expansion == Expansion::kTransientWorkspace;
  if (c.expansion == Expansion::kDenseF32Accumulation) {
    ir::ProductParams product{};
    if (q.params.size() >= sizeof(product)) std::memcpy(&product, q.params.data(), sizeof(product));
    const auto weight = std::ranges::find(q.operands, std::uint8_t{0}, &OperandFormat::operand);
    expands =
        product.accumulate == ir::Accumulate::kF32 && weight != q.operands.end() &&
        weight->binding.source != OperandSource::kState &&
        (weight->encoding == format::Encoding::kF16 || weight->encoding == format::Encoding::kBF16);
  }
  return expands && (!c.expands || c.expands(q));
}

base::Sha256Digest IdentityOf(const Implementation& implementation) {
  base::Sha256 hash;
  Field(hash, "llmp.implementation.v1.ir-key");
  Field(hash, implementation.name);
  Field(hash, llmp::ir::OpKeyName(implementation.operation));
  Field(hash, implementation.source);
  Field(hash, implementation.revision);
  Field(hash, implementation.build);
  Field(hash, implementation.variant);
  // Added only past the first version, as the capability below.
  if (implementation.version != 1) Field(hash, std::format("version {}", implementation.version));
  // Only a declared capability adds a field, so the identities of
  // implementations declared without one are unchanged.
  if (implementation.capability) {
    Field(hash, CapabilityText(*implementation.capability));
  }
  return hash.Finish();
}

Registry::Registry(std::vector<Implementation> implementations,
                   std::vector<base::Sha256Digest> identities, std::vector<std::size_t> by_name,
                   RankData ranks)
    : rank_digest_(RankDataDigest(ranks)),
      ranks_(std::move(ranks)),
      implementations_(std::move(implementations)),
      identities_(std::move(identities)),
      by_name_(std::move(by_name)) {
  base::Sha256 hash;
  hash.Update("llmp-registry-set-v2");
  hash.Update(std::as_bytes(std::span(rank_digest_)));
  for (const auto index : by_name_) hash.Update(std::as_bytes(std::span(identities_[index])));
  digest_ = hash.Finish();
  for (std::size_t i = 0; i < implementations_.size(); ++i)
    if (implementations_[i].capability) by_op_.push_back(i);
  std::ranges::stable_sort(by_op_, [this](std::size_t a, std::size_t b) {
    return implementations_[a].capability->op < implementations_[b].capability->op;
  });
}

std::span<const std::size_t> Registry::Capable(ir::OpKey op) const {
  const auto range = std::ranges::equal_range(
      by_op_, op, {}, [this](std::size_t i) { return implementations_[i].capability->op; });
  return {range.begin(), range.end()};
}

std::expected<Registry, PlanRejection> Registry::Create(std::vector<Implementation> implementations,
                                                        RankData ranks) {
  if (implementations.size() > kMaxImplementations) {
    return Rejected(PlanError::kInvalid, 0,
                    std::format("{} implementations, more than {}", implementations.size(),
                                kMaxImplementations));
  }
  std::vector<base::Sha256Digest> identities;
  identities.reserve(implementations.size());
  std::vector<std::size_t> by_name(implementations.size());
  for (std::size_t i = 0; i < implementations.size(); ++i) {
    if (!ValidOpKey(implementations[i].operation) || !ValidName(implementations[i].name)) {
      return Rejected(PlanError::kInvalid, 0,
                      "an implementation name that is empty, too long "
                      "or not lower-case letters, digits, '.' and '_'");
    }
    if (implementations[i].version == 0) {
      return Rejected(PlanError::kInvalid, 0,
                      std::format("{} declares kernel version 0", implementations[i].name));
    }
    if (const auto& cap = implementations[i].capability; cap && !ValidCapability(*cap)) {
      return Rejected(PlanError::kInvalid, 0,
                      std::format("{} declares a malformed capability", implementations[i].name));
    }
    identities.push_back(IdentityOf(implementations[i]));
    by_name[i] = i;
  }
  std::ranges::sort(by_name, [&](std::size_t a, std::size_t b) {
    return implementations[a].name < implementations[b].name;
  });
  const auto duplicate = std::ranges::adjacent_find(by_name, [&](std::size_t a, std::size_t b) {
    return implementations[a].name == implementations[b].name;
  });
  if (duplicate != by_name.end()) {
    return Rejected(PlanError::kInvalid, 0,
                    std::format("two implementations named {}", implementations[*duplicate].name));
  }
  for (const auto& rank : ranks.records) {
    const auto implementation =
        std::ranges::find(implementations, rank.implementation, &Implementation::name);
    const bool has_device_selector = !rank.device_class.empty() || rank.min_features != 0 ||
                                     rank.min_multiprocessors != 0 || rank.max_multiprocessors != 0;
    const bool sm_range_valid =
        rank.max_multiprocessors == 0 || rank.min_multiprocessors <= rank.max_multiprocessors;
    if (!has_device_selector || !sm_range_valid || rank.rows_min > rank.rows_max ||
        rank.stacked == 0 || implementation == implementations.end() ||
        implementation->operation != rank.op ||
        static_cast<std::size_t>(rank.encoding) >= format::Encodings().size() ||
        static_cast<std::size_t>(rank.layout) >= format::Layouts().size())
      return Rejected(PlanError::kInvalid, 0, "malformed or unbound backend rank record");
  }
  const auto sm_bounds =
      [](const DeviceMeasuredRank& r) -> std::pair<std::uint32_t, std::uint32_t> {
    if (r.multiprocessors != 0) return {r.multiprocessors, r.multiprocessors};
    return {r.min_multiprocessors, r.max_multiprocessors == 0
                                       ? std::numeric_limits<std::uint32_t>::max()
                                       : r.max_multiprocessors};
  };
  for (std::size_t i = 0; i < ranks.records.size(); ++i) {
    const auto& a = ranks.records[i];
    const auto [a_sm_lo, a_sm_hi] = sm_bounds(a);
    for (std::size_t j = i + 1; j < ranks.records.size(); ++j) {
      const auto& b = ranks.records[j];
      const auto [b_sm_lo, b_sm_hi] = sm_bounds(b);
      const bool class_overlap =
          a.device_class.empty() || b.device_class.empty() || a.device_class == b.device_class;
      const bool arch_overlap = a.arch == 0 || b.arch == 0 || a.arch == b.arch;
      const bool sm_overlap = a_sm_lo <= b_sm_hi && b_sm_lo <= a_sm_hi;
      const bool feat_overlap = (a.min_features & b.forbids_features) == 0U &&
                                (b.min_features & a.forbids_features) == 0U;
      if (a.implementation == b.implementation && a.op == b.op && class_overlap &&
          (a.device_model.empty() || b.device_model.empty() || a.device_model == b.device_model) &&
          arch_overlap && sm_overlap && feat_overlap && a.encoding == b.encoding &&
          a.layout == b.layout && a.params == b.params && a.stacked == b.stacked &&
          a.rows_min <= b.rows_max && b.rows_min <= a.rows_max &&
          (a.k == 0 || b.k == 0 || a.k == b.k) && (a.n == 0 || b.n == 0 || a.n == b.n))
        return Rejected(PlanError::kInvalid, 0, "overlapping backend rank records");
    }
  }
  for (const auto& r : ranks.fusions) {
    if (!ValidFusionRank(r) || !ir::HasDecomposition(r.op))
      return Rejected(PlanError::kInvalid, 0,
                      std::format("malformed fusion rank row for {}", r.implementation));
  }
  Registry registry(std::move(implementations), std::move(identities), std::move(by_name),
                    std::move(ranks));
  return registry;
}

std::optional<std::size_t> Registry::Find(std::string_view name) const {
  const auto found = std::ranges::lower_bound(
      by_name_, name, {},
      [this](std::size_t i) -> std::string_view { return implementations_[i].name; });
  if (found == by_name_.end() || implementations_[*found].name != name) {
    return std::nullopt;
  }
  return *found;
}

const Implementation& Registry::at(std::size_t index) const {
  base::Check(index < implementations_.size(), "registry index in range");
  return implementations_[index];
}

const base::Sha256Digest& Registry::identity(std::size_t index) const {
  base::Check(index < identities_.size(), "registry index in range");
  return identities_[index];
}

std::expected<Plan, PlanRejection> Plan::Build(const Registry& registry,
                                               std::span<const Choice> choices) {
  if (choices.empty() || choices.size() > kMaxOperations) {
    return Rejected(
        PlanError::kInvalid, 0,
        std::format("{} operations; a plan has 1 to {}", choices.size(), kMaxOperations));
  }
  std::vector<Step> steps;
  steps.reserve(choices.size());
  base::Sha256 hash;
  Field(hash, "llmp.plan.v0");
  Field(hash, std::format("{}", choices.size()));
  for (std::size_t i = 0; i < choices.size(); ++i) {
    const Choice& choice = choices[i];
    const auto found = Lookup(registry, choice.operation, choice.implementation, i);
    if (!found) {
      return std::unexpected(found.error());
    }
    const Implementation& implementation = registry.at(*found);
    const base::Sha256Digest& identity = registry.identity(*found);
    Field(hash, llmp::ir::OpKeyName(choice.operation));
    Field(hash, implementation.name);
    hash.Update(std::as_bytes(std::span(identity)));
    steps.push_back({.operation = choice.operation,
                     .implementation = implementation.name,
                     .identity = identity});
  }
  return Plan(std::move(steps), hash.Finish());
}

const Implementation& BoundPlan::at(std::size_t operation) const {
  base::Check(operation < bound_.size(), "plan operation in range");
  return *bound_[operation];
}

std::expected<BoundPlan, PlanRejection> Resolve(const Registry& registry, const Plan& plan) {
  std::vector<const Implementation*> bound;
  bound.reserve(plan.steps().size());
  for (std::size_t i = 0; i < plan.steps().size(); ++i) {
    const Plan::Step& step = plan.steps()[i];
    const auto found = Lookup(registry, step.operation, step.implementation, i);
    if (!found) {
      return std::unexpected(found.error());
    }
    const Implementation& implementation = registry.at(*found);
    if (registry.identity(*found) != step.identity) {
      return Rejected(
          PlanError::kStale, i,
          std::format("{} is {} in this build; the plan was made for {}", implementation.name,
                      base::ToHex(registry.identity(*found)), base::ToHex(step.identity)));
    }
    bound.push_back(&implementation);
  }
  return BoundPlan(std::move(bound), plan.identity());
}

std::optional<std::uint32_t> DeviceRank(const CapabilityQuery& query,
                                        std::string_view implementation,
                                        std::span<const DeviceMeasuredRank> table,
                                        std::uint32_t version) {
  const auto weight = std::ranges::find(query.operands, 0, &OperandFormat::operand);
  // A routed product's weight stacks its experts (ne[2]) and its input b is
  // [k, slots, rows] (ShapeOfNode's kMatMulId); every other ranked operation
  // is two-dimensional.
  const bool routed = query.op == ir::Primitive(ir::Op::kMatMulId);
  if (weight == query.operands.end() || weight->ne[0] != query.k || weight->ne[1] != query.n ||
      (!routed && weight->ne[2] != 1) || weight->ne[3] != 1)
    return {};
  const auto input = std::ranges::find(query.operands, 1, &OperandFormat::operand);
  if (input == query.operands.end()) return {};
  if (query.op == ir::Primitive(ir::Op::kMatMul) &&
      (input->ne[0] != query.k || input->ne[1] != query.rows))
    return {};
  if (routed && (input->ne[0] != query.k || input->ne[2] != query.rows || input->ne[3] != 1))
    return {};
  if (query.op == ir::Primitive(ir::Op::kGetRows) && input->ne[0] != query.rows) return {};
  if (!routed)
    for (const auto& operand : query.operands)
      if (operand.ne[2] != 1 || operand.ne[3] != 1) return {};
  // A row-invariant query ranks as its one-row step does (HasMeasuredWinner).
  const std::uint64_t ranked_rows = query.row_invariant ? 1 : query.rows;
  for (const auto& record : table) {
    const bool class_ok = record.device_class.empty() || record.device_class == query.device_class;
    const bool model_ok = record.device_model.empty() || record.device_model == query.device_model;
    const bool arch_ok = record.arch == 0 || record.arch == query.arch;
    const bool sm_ok =
        (record.multiprocessors == 0 || record.multiprocessors == query.multiprocessors) &&
        (record.min_multiprocessors == 0 || query.multiprocessors >= record.min_multiprocessors) &&
        (record.max_multiprocessors == 0 ||
         (query.multiprocessors > 0 && query.multiprocessors <= record.max_multiprocessors));
    const bool features_ok = (query.features & record.min_features) == record.min_features &&
                             (query.features & record.forbids_features) == 0U;
    if (record.implementation == implementation && record.version == version &&
        record.op == query.op && class_ok && model_ok && arch_ok && sm_ok && features_ok &&
        record.encoding == weight->encoding && record.layout == weight->layout &&
        record.params == weight->params && record.stacked == weight->stacked &&
        ranked_rows >= record.rows_min && ranked_rows <= record.rows_max &&
        (record.k == 0 || record.k == query.k) && (record.n == 0 || record.n == query.n))
      return record.rank;
  }
  return {};
}
base::Sha256Digest RankDataDigest(const RankData& data) {
  std::vector<base::Sha256Digest> records;
  records.reserve(data.records.size());
  for (const auto& r : data.records) {
    base::Sha256 hash;
    Field(hash, r.device_class);
    Field(hash, r.device_model);
    Field(hash, r.implementation);
    Field(hash, std::format("stacked:{}", r.stacked));
    Field(hash, std::format("params:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}", r.params.k_bits,
                            static_cast<unsigned>(r.params.codebook), r.params.half_bit,
                            r.params.tensor_scale, r.params.bits, r.params.group,
                            static_cast<unsigned>(r.params.scale), r.params.zero_point,
                            r.params.block_rows, r.params.block_cols) +
                    (r.params.f16_activations ? ":f16" : "") +
                    (r.params.fp4_inputs ? ":fp4in" : "") + (r.params.fp8_inputs ? ":fp8in" : "") +
                    (r.params.fractional_offset ? ":foff" : "") +
                    (r.params.i8_inputs ? ":i8in" : "") + (r.params.signed_codes ? ":s8" : "") +
                    (r.params.ring_signs ? ":rsigns" : ""));
    Field(hash, ir::OpKeyName(r.op));
    Field(hash, std::format("{}:{}:{}:{}:{}:{}:{}:{}:{}:{}", r.arch, r.multiprocessors,
                            static_cast<unsigned>(r.encoding), static_cast<unsigned>(r.layout),
                            r.rows_min, r.rows_max, r.k, r.n, r.rank, r.version));
    if (r.min_features != 0 || r.forbids_features != 0 || r.min_multiprocessors != 0 ||
        r.max_multiprocessors != 0) {
      Field(hash, std::format("caps:{}:{}:{}:{}", r.min_features, r.forbids_features,
                              r.min_multiprocessors, r.max_multiprocessors));
    }
    records.push_back(hash.Finish());
  }
  std::ranges::sort(records);
  // Fusion rows in order: the first matching row decides (fusion_ranks.h).
  base::Sha256 fusions;
  Field(fusions, "llmp-fusion-ranks-v5");
  for (const auto& r : data.fusions) {
    Field(fusions, r.device_class);
    Field(fusions, r.implementation);
    Field(fusions, r.provenance);
    Field(fusions, ir::OpKeyName(r.op));
    Field(fusions, std::format("{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}", r.version,
                               static_cast<unsigned>(r.encoding), static_cast<unsigned>(r.layout),
                               r.rows_min, r.rows_max, r.width_min, r.width_max, r.outputs_min,
                               r.outputs_max, r.fused_ns, r.decomposition_ns, r.samples));
  }
  const auto fusion_digest = fusions.Finish();
  base::Sha256 hash;
  Field(hash, "llmp-device-measured-ranks-v6");
  hash.Update(std::as_bytes(std::span(fusion_digest)));
  for (const auto& record : records) hash.Update(std::as_bytes(std::span(record)));
  return hash.Finish();
}
namespace {

bool EligibleCandidate(const Registry& registry, const CapabilityQuery& query,
                       const Implementation& implementation, FusionPreference fusion_preference) {
  if (!implementation.capability || !Computes(*implementation.capability, query) ||
      !Tuned(implementation, query))
    return false;
  if (fusion_preference == FusionPreference::kDecomposition) return false;
  const auto rank =
      std::ranges::find(query.measured, implementation.name, &MeasuredRank::implementation);
  const auto device_rank =
      DeviceRank(query, implementation.name, registry.ranks().records, implementation.version);
  return !query.automatic_fusion || !implementation.capability->fusion_needs_measurement ||
         rank != query.measured.end() || device_rank ||
         fusion_preference == FusionPreference::kFusion;
}

}  // namespace

namespace {
struct RankedCandidate {
  std::size_t index = 0;
  std::uint8_t rung = 0;
  std::uint64_t measured = 0;  // unranked last
  std::uint16_t priority = 0;
  bool preferred = false;
  std::string_view name;
};

RankedCandidate RankCandidate(const Registry& registry, const CapabilityQuery& query,
                              std::size_t index) {
  const Implementation& implementation = registry.at(index);
  const auto rank = std::ranges::find_if(query.measured, [&](const MeasuredRank& m) {
    return m.implementation == implementation.name;
  });
  const auto device_rank =
      DeviceRank(query, implementation.name, registry.ranks().records, implementation.version);
  std::uint64_t measured_rank = ~std::uint64_t{0};
  if (rank != query.measured.end()) {
    measured_rank = std::uint64_t{rank->rank};
  } else if (HasMeasuredWinner(query, implementation.name)) {
    // Live device-measured winner overrides static DeviceRank and analytical heuristics.
    measured_rank = std::uint64_t{1} << 31U;
  } else if (device_rank) {
    measured_rank = (std::uint64_t{1} << 32U) + *device_rank;
  }
  const auto& cap = implementation.capability;
  Rung rung = Rung::kNative;
  std::uint16_t priority = 0;
  if (cap) {
    rung = cap->rung_for ? cap->rung_for(query) : cap->rung;
    priority = cap->priority_for ? cap->priority_for(query) : cap->priority;
  }
  return {.index = index,
          .rung = static_cast<std::uint8_t>(rung),
          .measured = measured_rank,
          .priority = priority,
          .preferred = std::ranges::contains(query.preferred, implementation.name),
          .name = implementation.name};
}

bool RankedBefore(const RankedCandidate& a, const RankedCandidate& b) {
  if (a.measured != b.measured) return a.measured < b.measured;
  if (a.preferred != b.preferred) return a.preferred;
  if (a.rung != b.rung) return a.rung < b.rung;
  if (a.priority != b.priority) return a.priority > b.priority;
  return a.name < b.name;
}
}  // namespace

// Each scan visits only the implementations of the query's operation
// (Registry::Capable): Computes refuses every other. The order a scan
// visits them in decides nothing, since RankedBefore is a total order.
std::vector<std::size_t> Candidates(const Registry& registry, const CapabilityQuery& query) {
  std::vector<RankedCandidate> ranked;
  for (const std::size_t i : registry.Capable(query.op)) {
    const Implementation& implementation = registry.at(i);
    const auto fusion = FusionPreferenceFor(registry, query, implementation.name);
    if (!EligibleCandidate(registry, query, implementation, fusion)) continue;
    if (fusion == FusionPreference::kDecomposition) continue;
    ranked.push_back(RankCandidate(registry, query, i));
  }
  // D-053: correctness (the filter above), then measured speed; the
  // ladder's rung and the static priority order what is not measured.
  std::ranges::sort(ranked, RankedBefore);
  std::vector<std::size_t> out;
  out.reserve(ranked.size());
  for (const RankedCandidate& r : ranked) out.push_back(r.index);
  return out;
}

std::optional<std::size_t> BestCandidate(const Registry& registry, const CapabilityQuery& query) {
  return NextCandidate(registry, query, std::nullopt);
}

std::optional<std::size_t> NextCandidate(const Registry& registry, const CapabilityQuery& query,
                                         std::optional<std::size_t> after) {
  if (after && *after >= registry.size()) return std::nullopt;
  std::optional<RankedCandidate> best;
  std::optional<RankedCandidate> previous;
  if (after && *after < registry.size()) previous = RankCandidate(registry, query, *after);
  for (const std::size_t i : registry.Capable(query.op)) {
    const Implementation& implementation = registry.at(i);
    const auto fusion = FusionPreferenceFor(registry, query, implementation.name);
    if (!EligibleCandidate(registry, query, implementation, fusion) ||
        fusion == FusionPreference::kDecomposition)
      continue;
    const RankedCandidate current = RankCandidate(registry, query, i);
    if (previous && !RankedBefore(*previous, current)) continue;
    if (!best || RankedBefore(current, *best)) best = current;
  }
  if (!best) return std::nullopt;
  return best->index;
}

bool IsCandidate(const Registry& registry, const CapabilityQuery& query, std::size_t index) {
  if (index >= registry.size()) return false;
  const auto& implementation = registry.at(index);
  const auto fusion = FusionPreferenceFor(registry, query, implementation.name);
  return EligibleCandidate(registry, query, implementation, fusion) &&
         fusion != FusionPreference::kDecomposition;
}

bool HasCandidate(const Registry& registry, const CapabilityQuery& query) {
  return std::ranges::any_of(registry.Capable(query.op), [&](std::size_t i) {
    const Implementation& implementation = registry.at(i);
    const auto fusion = FusionPreferenceFor(registry, query, implementation.name);
    return EligibleCandidate(registry, query, implementation, fusion);
  });
}

}  // namespace llmp::execution
