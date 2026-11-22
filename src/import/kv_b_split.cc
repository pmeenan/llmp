// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/kv_b_split.h"

#include <algorithm>
#include <array>
#include <set>
#include <utility>

#include "components/component.h"
#include "format/encoding.h"

namespace llmp::import {
namespace {
// NOLINTBEGIN(readability-redundant-member-init)
struct Candidate {
  std::uint32_t output = 0;
  KvbSplitGeometry geometry{};
  std::string k_name{}, v_name{};
};
// NOLINTEND(readability-redundant-member-init)
}  // namespace

std::expected<std::vector<std::uint32_t>, Error> SplitMergedKvB(
    const spec::Stage& stage, std::span<const Tensor> sources, const SplitRoleName& name_of,
    std::vector<TensorAssembly>& outputs) {
  std::vector<Candidate> found;
  std::set<std::uint32_t> seen;
  bool splittable = true;
  spec::EachComponent(stage, [&](const spec::ComponentRef& ref, const std::string&) {
    const auto* def = components::Find(ref.kind, ref.version);
    if (def == nullptr) return;
    for (const auto& w : ref.weights) {
      const auto role = components::RoleIndex(*def, w.role);
      if (!role || def->roles[*role].import_transform.split_k.empty()) continue;
      const auto& transform = def->roles[*role].import_transform;
      const auto at = std::ranges::find(outputs, w.tensor, &TensorAssembly::name);
      if (at == outputs.end()) continue;
      const auto oi = static_cast<std::uint32_t>(at - outputs.begin());
      if (!seen.insert(oi).second) continue;
      const auto integer = [&](std::string_view name) -> std::uint64_t {
        const auto* p = ref.Find(name);
        const auto* n = p ? std::get_if<std::int64_t>(&p->value) : nullptr;
        return n && *n > 0 ? static_cast<std::uint64_t>(*n) : 0;
      };
      Candidate c{.output = oi};
      c.geometry = {.heads = integer("heads"),
                    .nope = integer("qk_nope_dim"),
                    .v = integer("v_dim"),
                    .lora = integer("kv_lora_rank")};
      const auto k_name = name_of(at->name, transform.split_k);
      const auto v_name = name_of(at->name, transform.split_v);
      // A checkpoint holding both forms (merged and native k_b/v_b) keeps the merged
      // one: a split would write the native names twice.
      const auto holds = [&](const std::optional<std::string>& n) {
        return n && std::ranges::find(outputs, *n, &TensorAssembly::name) != outputs.end();
      };
      const bool native = holds(k_name) || holds(v_name);
      const auto& format = at->format;
      const bool whole = at->parts.size() == 1 && at->parts[0].kind == PartAssemblyKind::kCopy &&
                         at->parts[0].part == format::PartRole::kData &&
                         at->parts[0].sources.size() == 1 && !at->permutation && !at->fold &&
                         !at->relayout_from && !at->separate_tensor_scale && !at->kv_split;
      const bool dense =
          format.layout == format::Layout::kDense && format.stacked == 1 &&
          format.shape.rank == 2 &&
          (format.encoding == format::Encoding::kF16 ||
           format.encoding == format::Encoding::kBF16 || format.encoding == format::Encoding::kF32);
      if (native || !whole || !dense || !k_name || !v_name || c.geometry.heads == 0 ||
          c.geometry.nope == 0 || c.geometry.v == 0 || c.geometry.lora == 0 ||
          format.shape.ne[0] != c.geometry.lora ||
          format.shape.ne[1] != c.geometry.heads * (c.geometry.nope + c.geometry.v) ||
          at->parts[0].sources[0] >= sources.size() ||
          sources[at->parts[0].sources[0]].format != format) {
        splittable = false;
        continue;
      }
      c.geometry.element_bytes = format.encoding == format::Encoding::kF32 ? 4 : 2;
      c.k_name = *k_name;
      c.v_name = *v_name;
      found.push_back(std::move(c));
    }
  });
  if (!splittable || found.empty()) return std::vector<std::uint32_t>{};
  std::vector<std::uint32_t> changed;
  for (const auto& c : found) {
    const auto source = outputs[c.output].parts[0].sources[0];
    auto make = [&](std::string name, bool values) {
      auto geometry = c.geometry;
      geometry.values = values;
      TensorAssembly out{.name = std::move(name), .format = outputs[c.output].format};
      out.format.shape.rank = 3;
      out.format.shape.ne =
          values ? std::array<std::uint64_t, format::kMaxDims>{geometry.lora, geometry.v,
                                                               geometry.heads, 1}
                 : std::array<std::uint64_t, format::kMaxDims>{geometry.nope, geometry.lora,
                                                               geometry.heads, 1};
      out.parts = {{.part = format::PartRole::kData,
                    .kind = PartAssemblyKind::kKvbSplit,
                    .sources = {source}}};
      out.kv_split = geometry;
      out.non_expert_3d = true;  // a per-head matrix stack, not an expert array
      return out;
    };
    outputs[c.output] = make(c.k_name, false);
    changed.push_back(c.output);
    outputs.push_back(make(c.v_name, true));
    changed.push_back(static_cast<std::uint32_t>(outputs.size() - 1));
  }
  std::ranges::sort(changed);
  return changed;
}

}  // namespace llmp::import
