// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/component_bindings.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <string_view>

#include "components/step.h"
#include "engine/ple_rows.h"
#include "format/tensor_format.h"
#include "spec/stored.h"

namespace llmp::runtime {
namespace {
std::unexpected<std::string> Refuse(std::string_view what) {
  return std::unexpected(std::string(what));
}
}  // namespace
std::expected<std::unique_ptr<StoredBindingPayment>, std::string> StoredBindingPayment::Create(
    const artifact::Artifact& artifact,
    std::shared_ptr<engine::ExecutionMetadataAllowance> allowance) {
  const auto bytes = StoredBindingBytes(artifact);
  if (!bytes) return std::unexpected(bytes.error());
  if (!allowance || !allowance->Charge(*bytes))
    return Refuse("stored binding construction was not prepaid");
  return std::unique_ptr<StoredBindingPayment>(
      new StoredBindingPayment(std::move(allowance), *bytes, std::string(artifact.id())));
}
StoredBindingPayment::~StoredBindingPayment() { allowance_->Release(bytes_); }
bool StoredBindingPayment::Names(const artifact::Artifact& artifact) const {
  return artifact_ == artifact.id();
}
std::expected<StoredComponentBindings, std::string> ReadStoredComponents(
    const artifact::Artifact& artifact, std::unique_ptr<StoredBindingPayment> payment,
    std::optional<std::pair<spec::ModelSpec, spec::Source>> pre_read) {
  if (!payment || !payment->Names(artifact))
    return Refuse("stored binding has no matching payment");
  StoredComponentBindings out(std::move(payment));
  if (pre_read.has_value()) {
    out.model = std::move(pre_read->first);
    out.source = std::move(pre_read->second);
  } else {
    auto model = spec::StoredSpec(artifact);
    if (!model) return std::unexpected(model.error());
    out.model = std::move(*model);
    auto source = spec::BindingSourceOf(artifact);
    if (!source) return std::unexpected(source.error());
    out.source = std::move(*source);
  }
  // First consumable domain is one target in one artifact, like the existing
  // stored Gemma consumer. The component visitor itself supports compositions.
  if (out.model.stages.size() != 1 || out.model.stages[0].artifact != 0)
    return Refuse("stored runtime binding requires one target artifact stage");
  const std::array<std::span<const components::BoundTensor>, 1> tables{out.source.tensors};
  std::vector<bool> non_paged_resources(artifact.resources().size(), false);
  std::vector<ir::WeightRef> blocked_row_weights;
  auto visited = components::VisitWeightBindings(
      out.model, tables,
      [&](const components::WeightBindingView& weight) -> std::expected<void, std::string> {
        if (weight.artifact != 0 || weight.ref.stage != 0)
          return Refuse("stored runtime weight names an unavailable artifact stage");
        if (weight.head_rows) {
          if (weight.head_rows > static_cast<std::uint64_t>(INT32_MAX) ||
              (out.logit_width && out.logit_width != weight.head_rows))
            return Refuse("stored output head vocabulary differs");
          out.logit_width = static_cast<std::uint32_t>(weight.head_rows);
        }
        for (const auto& [name, role] : weight.parts) {
          const auto index = weight.ref.expert_array ? artifact.FindExpertArray(name)
                                                     : artifact.FindResource(name);
          if (!index) return Refuse("stored weight part is missing from the opened artifact");
          if (weight.ref.expert_array) {
            const auto& array = artifact.expert_arrays()[*index];
            if (!array.format || array.format->shape.rank > 2)
              return Refuse("stored expert has no supported source slice");
            auto full = *array.format;
            if (array.slice) full.shape = array.slice->global_shape;
            full.shape.rank = 3;
            full.shape.ne[2] = artifact.partition() ? array.global_expert_count : array.count;
            if (full != weight.format || array.part != role)
              return Refuse("stored expert role format or count differs from its source");
            const auto& matrix = *array.format;
            // Parts are format facts. Resident grouped execution advertises
            // its own capabilities after these exact placements are bound.
            if (array.is_heterogeneous()) {
              if (array.slices.size() != array.count)
                return Refuse("heterogeneous expert array slice count differs from expert count");
              for (std::uint32_t e = 0; e < array.count; ++e) {
                const auto& sfmt = array.slice_format_at(e);
                const auto sbytes = array.slice_bytes_at(e).value();
                const auto sread = array.slice_readable_at(e).value();
                if (sfmt.encoding != matrix.encoding || sfmt.layout != matrix.layout ||
                    sfmt.shape != matrix.shape || sread < sbytes)
                  return Refuse("heterogeneous expert slice format or span is inconsistent");
                const auto e_parts = format::PartsOf(sfmt);
                const auto e_part =
                    e_parts ? e_parts->Find(role) : std::optional<format::PartExtent>{};
                if (!e_part || e_part->bytes != sbytes)
                  return Refuse("stored expert part has no exact source slice extent");
              }
            } else {
              const auto parts = format::PartsOf(matrix);
              const auto part = parts ? parts->Find(role) : std::optional<format::PartExtent>{};
              if (!part || part->bytes != array.slice_bytes.value())
                return Refuse("stored expert part has no exact source slice extent");
            }
          } else {
            const auto& resource = artifact.resources()[*index];
            if (!resource.format) return Refuse("stored resource has no format");
            auto global = *resource.format;
            if (resource.slice) global.shape = resource.slice->global_shape;
            const auto parts = format::PartsOf(*resource.format);
            const auto part = parts ? parts->Find(role) : std::optional<format::PartExtent>{};
            if (global != weight.format || resource.part != role || !part ||
                part->bytes != resource.bytes.value())
              return Refuse("stored role format or extent differs from its source");
          }
          const ComponentWeightPlace place{.artifact = static_cast<std::uint16_t>(weight.artifact),
                                           .array = weight.ref.expert_array,
                                           .index = *index};
          const auto [old, inserted] = out.places.emplace(std::pair{weight.ref, role}, place);
          if (!inserted && old->second != place)
            return Refuse("stored weight role has conflicting aliases");
          if (!place.array && !weight.rows_per_token) non_paged_resources[*index] = true;
          if (!weight.rows_per_token || !format::RowBytes(weight.format, role)) continue;
          if (place.array) {
            if (weight.optional_row_table) {
              blocked_row_weights.push_back(weight.ref);
              continue;
            }
            return Refuse("stored row table cannot be an expert array");
          }
          const auto& resource = artifact.resources()[*index];
          bool shares_group = false;
          if (!resource.is_external()) {
            for (std::size_t i = 0; i < artifact.resources().size(); ++i) {
              if (i != *index && !artifact.resources()[i].is_external() &&
                  artifact.resources()[i].group == resource.group) {
                shares_group = true;
                break;
              }
            }
          }
          if (weight.optional_row_table) {
            if (!resource.rows || shares_group) {
              blocked_row_weights.push_back(weight.ref);
              continue;
            }
          } else {
            if (!resource.rows)
              return Refuse("stored row role lacks row-addressable source placement");
            if (shares_group)
              return Refuse("stored row table shares its group with another resource");
          }
          if (std::ranges::any_of(out.rows, [&](const auto& row) {
                return row.weight == weight.ref && row.part == role;
              }))
            continue;
          auto heads = weight.rows_per_token;
          if (resource.is_external() && resource.slice) {
            const auto& external = artifact.external_tables()[*resource.external_table];
            if (external.segments.size() != 1 ||
                external.segments.front().first_head !=
                    resource.slice->band * external.segments.front().head_count ||
                (!artifact.cells().empty() &&
                 external.segments.front().valid_rows != external.rows) ||
                heads !=
                    std::uint64_t{external.segments.front().head_count} * resource.slice->bands)
              return Refuse("external row table has inconsistent head count");
            heads = external.segments.front().head_count;
          }
          out.rows.push_back({.weight = weight.ref,
                              .resource = *index,
                              .format = *resource.format,
                              .part = role,
                              .rows_per_token = heads});
        }
        return {};
      });
  if (!visited) return std::unexpected(visited.error());
  // Any resource also referenced by a non-rows_on_demand role (e.g. tied
  // embedding + lm_head) must stay resident on GPU, never paged off-GPU.
  for (const auto& row : out.rows) {
    if (row.resource < non_paged_resources.size() && non_paged_resources[row.resource])
      blocked_row_weights.push_back(row.weight);
  }
  if (!blocked_row_weights.empty()) {
    std::erase_if(out.rows, [&](const auto& row) {
      return std::ranges::contains(blocked_row_weights, row.weight);
    });
  }
  if (!out.logit_width) return Refuse("stored target has no bound output head");
  return out;
}

std::vector<engine::RunnerConfig::RowTable> SelectPagedRowTables(
    const spec::ModelSpec& spec, const artifact::Artifact& artifact,
    const artifact::Artifact* draft_artifact,
    std::span<const engine::RunnerConfig::RowTable> candidates,
    std::span<const planner::StepShape> setup, std::uint64_t total_state_bytes,
    std::uint64_t required_headroom, std::uint64_t node_budget) {
  if (candidates.empty()) return {};
  const auto add_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  const auto mul_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  const auto artifact_bytes = [&](const artifact::Artifact& art) -> std::uint64_t {
    std::uint64_t bytes = 0;
    for (const auto& res : art.resources()) {
      bytes = add_sat(bytes, res.bytes.value());
    }
    for (const auto& arr : art.expert_arrays()) {
      if (arr.is_heterogeneous()) {
        for (std::uint32_t e = 0; e < arr.count; ++e) {
          bytes = add_sat(bytes, arr.slice_bytes_at(e).value());
        }
      } else {
        bytes =
            add_sat(bytes, mul_sat(static_cast<std::uint64_t>(arr.count), arr.slice_bytes.value()));
      }
    }
    return bytes;
  };
  std::uint64_t total_artifact_bytes = artifact_bytes(artifact);
  if (draft_artifact != nullptr) {
    total_artifact_bytes = add_sat(total_artifact_bytes, artifact_bytes(*draft_artifact));
  }

  struct LogicalRowGroup {
    ir::WeightRef weight;
    std::uint64_t table_bytes = 0;
    std::uint64_t slot_row_bytes = 0;
    std::uint64_t max_lookups = 0;
    std::uint64_t lookups_per_step = 0;
    bool external = false;
    std::vector<std::size_t> part_indices;
  };
  std::map<ir::WeightRef, LogicalRowGroup> by_weight;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto& row = candidates[i];
    const artifact::Artifact& owner =
        spec.stages.at(row.weight.stage).artifact == 0 ? artifact : *draft_artifact;
    auto& group = by_weight[row.weight];
    if (group.part_indices.empty()) {
      group.weight = row.weight;
      group.lookups_per_step = std::max<std::uint64_t>(1U, row.rows_per_token);
      for (const planner::StepShape& s : setup) {
        if (s.stage == row.weight.stage) {
          group.max_lookups =
              std::max(group.max_lookups, mul_sat(std::uint64_t{s.rows()}, row.rows_per_token));
        }
      }
    }
    const auto& res = owner.resources()[row.resource];
    if (res.is_external()) group.external = true;
    group.table_bytes = add_sat(group.table_bytes, res.bytes.value());
    group.slot_row_bytes =
        add_sat(group.slot_row_bytes, format::RowBytes(row.format, row.part).value_or(0));
    group.part_indices.push_back(i);
  }

  std::uint64_t all_row_tables_bytes = 0;
  std::uint64_t kept_tables = 0;
  std::vector<LogicalRowGroup*> pageable;
  std::vector<engine::RunnerConfig::RowTable> paged;
  pageable.reserve(by_weight.size());
  for (auto& [weight, group] : by_weight) {
    all_row_tables_bytes = add_sat(all_row_tables_bytes, group.table_bytes);
    if (group.external) {
      // Shard-less external tables (e.g. 189 GiB Engram) have no shard group
      // and must always be row-paged from their external backing file.
      for (const std::size_t idx : group.part_indices) {
        paged.push_back(candidates[idx]);
      }
    } else if (!engine::RowPagingPays(group.table_bytes, group.max_lookups, group.slot_row_bytes)) {
      kept_tables = add_sat(kept_tables, group.table_bytes);
    } else {
      pageable.push_back(&group);
    }
  }
  const std::uint64_t base_weights = total_artifact_bytes >= all_row_tables_bytes
                                         ? total_artifact_bytes - all_row_tables_bytes
                                         : 0;

  // Sort pageable logical tables by `lookups_per_step / table_bytes` descending.
  std::ranges::sort(pageable, [](const LogicalRowGroup* a, const LogicalRowGroup* b) {
    const auto lhs = static_cast<unsigned __int128>(a->lookups_per_step) *
                     static_cast<unsigned __int128>(b->table_bytes);
    const auto rhs = static_cast<unsigned __int128>(b->lookups_per_step) *
                     static_cast<unsigned __int128>(a->table_bytes);
    if (lhs != rhs) return lhs > rhs;
    return a->weight < b->weight;
  });

  for (const LogicalRowGroup* group : pageable) {
    const std::uint64_t candidate_weights =
        add_sat(base_weights, add_sat(kept_tables, group->table_bytes));
    if (engine::RowTableFitsResident(candidate_weights, total_state_bytes, node_budget,
                                     required_headroom)) {
      kept_tables = add_sat(kept_tables, group->table_bytes);
    } else {
      for (const std::size_t idx : group->part_indices) {
        paged.push_back(candidates[idx]);
      }
    }
  }
  return paged;
}
}  // namespace llmp::runtime
