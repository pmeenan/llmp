// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/component_domain.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "engine/request_cohort.h"
#include "engine/support.h"
#include "runtime/llm_policy.h"

namespace llmp::runtime {
namespace {
using engine::support::Error;
struct ConstructionCharge {
  ConstructionCharge() = default;
  ConstructionCharge(const ConstructionCharge&) = delete;
  ConstructionCharge& operator=(const ConstructionCharge&) = delete;
  ConstructionCharge(ConstructionCharge&&) = delete;
  ConstructionCharge& operator=(ConstructionCharge&&) = delete;
  std::shared_ptr<engine::ExecutionMetadataAllowance> allowance;
  std::uint64_t bytes = 0;
  ~ConstructionCharge() { allowance->Release(bytes); }
};
// Domain data and its existing node allowance have one complete lifetime.
struct DerivedDomain {
  std::shared_ptr<ConstructionCharge> charge;
  engine::NumericalDomain domain;
};
}  // namespace

std::expected<std::vector<planner::StepShape>, std::string> ComponentSetupShapes(
    std::span<const model::StateLayoutDerived> layouts, std::span<const model::Batching> batching,
    std::uint32_t owners, std::uint32_t read_align, const engine::DecodingMode& mode,
    const engine::NumericalDomain* explicit_domain,
    std::span<const planner::StepShape> diagnostic_shapes, bool device_tokens, bool hidden_prompts,
    bool injected_prompts, bool device_sampling, bool side_steps, bool all_outputs,
    bool bidirectional_spans, bool decision_prompts, bool shifted_hc) {
  if (layouts.empty() || layouts.size() != batching.size() || owners == 0 ||
      owners > engine::kMaxRequestSlots || read_align == 0 || read_align % 256 != 0)
    return Error("setup measurement needs the actual stage and owner capacities");
  if (explicit_domain) {
    if (auto valid = ValidateServingEnvelope(*explicit_domain, layouts, batching, owners); !valid)
      return Error(valid.error());
  }
  for (std::size_t i = 0; i < layouts.size(); ++i)
    if (layouts[i].context == 0 || layouts[i].max_rows == 0 ||
        layouts[i].max_rows > layouts[i].context || batching[i].max_segments == 0 ||
        batching[i].max_segments > engine::kMaxRequestSlots)
      return Error("setup measurement lacks an actual component row capacity");
  std::uint64_t drafter_rows = 0;
  for (const auto& draft : mode.drafters) {
    if (draft.stage == 0 || draft.stage >= layouts.size() || draft.max_depth == 0)
      return Error("setup measurement has an invalid drafter stage");
    if (mode.combine == engine::DecodingMode::Drafters::kCascade)
      drafter_rows += draft.max_depth;
    else
      drafter_rows = std::max(drafter_rows, std::uint64_t{draft.max_depth});
    if (drafter_rows > UINT32_MAX - 1) return Error("setup verify rows overflow");
  }
  const std::uint64_t verify = (mode.drafters.empty() && mode.history_depth == 0)
                                   ? 0
                                   : std::max(drafter_rows, std::uint64_t{mode.history_depth}) + 1;
  if (verify > UINT32_MAX) return Error("setup verify rows overflow");
  const auto max_drafter_verify =
      static_cast<std::uint32_t>(drafter_rows > 0 ? drafter_rows + 1 : 0);
  const auto has_indexed_attention = [](const model::StateLayoutDerived& state) {
    return std::ranges::any_of(state.items, [](const auto& item) {
      return item.contract.kind == model::StateKind::kIndex ||
             item.contract.kind == model::StateKind::kBlockKeys;
    });
  };
  const auto wants_dense_qsa = [&](std::size_t stage) {
    return has_indexed_attention(layouts[stage]) &&
           layouts[stage].context > std::max<std::uint32_t>(read_align, 2048U);
  };
  // Reserve the actual representation bound before filling: two owner
  // frontiers, prompt/decode in both output modes, then complete draft frontiers.
  // The ordinary construction payment owns this schedule inventory. Explicit
  // diagnostic entries add exactly their separately prepaid vector capacity.
  const bool target_dense = wants_dense_qsa(0);
  const std::size_t verify_buckets = (verify == 0) ? 0U : 1U;
  const auto& target = batching.front();
  const auto joined_width = std::min(owners, target.max_segments);
  const auto joined_cap = target.max_prompt_step_rows == 0
                              ? target.max_step_rows
                              : (target.max_step_rows == 0
                                     ? target.max_prompt_step_rows
                                     : std::min(target.max_prompt_step_rows, target.max_step_rows));
  const auto frontier = target.join_prefill ? std::min(joined_width, joined_cap) : 0U;
  const auto chunk = [&] {
    auto rows = layouts.front().max_rows;
    if (target.max_segment_rows != 0) rows = std::min(rows, target.max_segment_rows);
    if (target.max_step_rows != 0) rows = std::min(rows, target.max_step_rows);
    return rows;
  }();
  // AcceptsSinkhornCorridor fuses shifted HC only at 33–288 total rows.
  // Outside that range the full chunk already measures the decomposed plan.
  constexpr auto kShortRows = ir::kShiftedHcMinRows - 1U;
  const auto short_widths =
      shifted_hc && ir::ShiftedHcCorridorRows(chunk) ? std::clamp(frontier, 1U, kShortRows) : 0U;
  std::size_t capacity =
      (frontier > 1U ? (std::size_t{2} * (frontier - 1U)) +
                           (injected_prompts && all_outputs ? frontier - 1U : 0U)
                     : 0U) +
      9 + (std::size_t{2} * short_widths) + (4U * verify_buckets) + (injected_prompts ? 4U : 0U) +
      (injected_prompts && all_outputs ? 1U : 0U) + (hidden_prompts && injected_prompts ? 2U : 0U) +
      (device_sampling ? (2U + (2U * verify_buckets)) : 0U) + (side_steps ? 4U : 0U) +
      (target_dense
           ? (4U + (4U * verify_buckets) + (device_sampling ? (2U + (2U * verify_buckets)) : 0U))
           : 0U);
  for (const auto& draft : mode.drafters) {
    const bool draft_dense = wants_dense_qsa(draft.stage);
    const bool draft_sampled = device_sampling && draft.device_sampling &&
                               draft.shape == engine::DrafterSpec::Shape::kAutoregressive;
    std::size_t extra = std::size_t{4} + (draft_dense ? 4U : 0U) +
                        (draft_sampled ? (2U + (draft_dense ? 2U : 0U)) : 0U) +
                        (draft.catch_up ? 8U : 0U);
    if (draft.catch_up && verify > 1) {
      const auto v = static_cast<std::size_t>(verify);
      const auto w2_v = std::min<std::size_t>(v, std::max<std::size_t>(max_drafter_verify, 8U));
      std::size_t pairs = 0;
      std::size_t catchup_shapes = 0;
      if (__builtin_mul_overflow(w2_v, w2_v, &pairs) ||
          __builtin_add_overflow(v, pairs, &catchup_shapes) ||
          (draft_dense &&
           __builtin_mul_overflow(catchup_shapes, std::size_t{2}, &catchup_shapes)) ||
          __builtin_add_overflow(extra, catchup_shapes, &extra))
        return Error("setup shape capacity overflows");
    }
    if (__builtin_add_overflow(capacity, extra, &capacity))
      return Error("setup shape capacity overflows");
  }
  if (__builtin_add_overflow(capacity, diagnostic_shapes.size(), &capacity))
    return Error("diagnostic setup shape capacity overflows");
  std::vector<planner::StepShape> shapes;
  shapes.reserve(capacity);
  const auto add = [&](std::uint16_t stage, planner::Phase phase, std::uint32_t wanted_owners,
                       std::uint32_t rows, std::uint32_t outputs, bool greedy, bool hidden = false,
                       bool injected = false, bool sampled = false, bool hidden_logits = false,
                       bool packed = false,
                       bool dense_past = false) -> std::expected<void, std::string> {
    const auto& state = layouts[stage];
    const auto& caps = batching[stage];
    if (rows == 0 || rows > state.max_rows ||
        (caps.max_segment_rows != 0 && rows > caps.max_segment_rows) ||
        (caps.max_step_rows != 0 && rows > caps.max_step_rows))
      return Error("a complete setup unit exceeds its actual component row capacity");
    auto width = std::min(wanted_owners, caps.max_segments);
    // An exact verify batches owners up to the row-invariant 32-column bound.
    if (phase == planner::Phase::kVerify && mode.row_invariant) {
      constexpr std::uint32_t kRowInvariantMaxRows = 32;
      width = std::min(width, std::max<std::uint32_t>(1U, kRowInvariantMaxRows / rows));
    }
    if (caps.max_step_rows != 0) width = std::min(width, caps.max_step_rows / rows);
    std::vector<engine::StageReads> reads;
    reads.reserve(layouts.size());
    for (const auto& layout : layouts)
      reads.push_back({.context = layout.context,
                       .read_align = read_align,
                       .frozen = model::ReadsFrozen(layout)});
    auto composer = engine::WaveComposer::Make(caps, std::move(reads));
    if (!composer) return Error(composer.error());
    std::vector<engine::PendingWork> work;
    work.reserve(width);
    for (std::uint32_t i = 0; i < width; ++i)
      work.push_back({.slot = i,
                      .stage = stage,
                      .phase = phase,
                      .past = (packed || dense_past) ? 0U : state.context - rows,
                      .rows = rows,
                      .outputs = outputs,
                      .want_head = outputs != 0,
                      .greedy = greedy,
                      .sampled = sampled,
                      .row_invariant = phase == planner::Phase::kVerify && mode.row_invariant &&
                                       (rows > 1 || width > 1),
                      .hidden = hidden,
                      .hidden_logits = hidden_logits,
                      .embeds = injected,
                      .spans = injected && bidirectional_spans,
                      .packed = packed,
                      .decision = decision_prompts && stage == 0 &&
                                  phase == planner::Phase::kPrefill && !greedy && !sampled &&
                                  !hidden && !hidden_logits && !injected && !packed});
    auto composed = composer->Compose(work);
    if (!composed.refused.empty()) return Error(composed.refused.front().second);
    for (auto& step : composed.steps) {
      if (explicit_domain)
        if (auto checked = explicit_domain->CheckShape(step.shape); !checked)
          return Error(checked.error());
      if (std::ranges::find(shapes, step.shape) == shapes.end())
        shapes.push_back(std::move(step.shape));
    }
    return {};
  };
  if (decision_prompts) {
    // Standalone decision models execute only plain target prefill steps with
    // structured MaskKind::kDecision masks and sparse readout (never decode).
    const std::uint32_t max_out = std::min(chunk, 512U);
    if (auto result = add(0, planner::Phase::kPrefill, 1U, chunk, max_out, false); !result)
      return Error(result.error());
    return shapes;
  }
  // A short first chunk can use split attention with a larger partial-result
  // workspace than the widest chunk. Probe an unaligned tail in the first read bucket
  // so this scratch is included in the reusable launch pool.
  if (!layouts.front().items.empty() && chunk > read_align / 2) {
    const auto rows = (read_align / 2) - 1;
    if (auto result = add(0, planner::Phase::kPrefill, 1U, rows, all_outputs ? rows : 1U, false,
                          false, false, false, false, false, true);
        !result)
      return Error(result.error());
  }
  // A short document can use split attention and need more launch scratch
  // than the unsplit full chunk. Probe within the first aligned read bucket.
  if (injected_prompts && all_outputs && chunk > read_align / 2U) {
    const auto rows = read_align / 2U;
    if (auto result = add(0, planner::Phase::kPrefill, 1, rows, rows, false, false, true); !result)
      return Error(result.error());
  }
  // Probe both head modes at the largest equal per-owner length below fusion.
  for (std::uint32_t width = 1; width <= short_widths; ++width) {
    const auto rows = kShortRows / width;
    for (const bool greedy : {false, true}) {
      if (greedy && !device_tokens) continue;
      if (auto result =
              add(0, planner::Phase::kPrefill, width, rows, all_outputs ? rows : 1U, greedy);
          !result)
        return Error(result.error());
    }
  }
  // At the same total row count each owner adds masks and independent state.
  // A full chunk per owner can split before we measure the joined frontier.
  if (frontier > 1U) {
    for (std::uint32_t width = 2; width <= frontier; ++width) {
      const auto rows = std::min(chunk, joined_cap / width);
      // Retrieval returns every row even when patches replace token embeddings.
      if (injected_prompts && all_outputs)
        if (auto result = add(0, planner::Phase::kPrefill, width, rows, rows, false, false, true);
            !result)
          return Error(result.error());
      for (const bool greedy : {false, true}) {
        if (greedy && !device_tokens) continue;
        if (auto result =
                add(0, planner::Phase::kPrefill, width, rows, all_outputs ? rows : 1U, greedy);
            !result)
          return Error(result.error());
      }
    }
  }
  for (const auto width : {1U, std::min(owners, batching.front().max_segments)}) {
    for (const bool greedy : {false, true}) {
      if (greedy && !device_tokens) continue;
      if (width == 1 || batching.front().join_prefill)
        if (auto result =
                add(0, planner::Phase::kPrefill, width, chunk, all_outputs ? chunk : 1U, greedy);
            !result)
          return Error(result.error());
      // Packed stateless embedding wave (EMB-SPEED): >16 sequences packed into
      // one stateless target prefill segment from position 0.
      if (all_outputs && !greedy && width == 1 && layouts.front().items.empty())
        if (auto result = add(0, planner::Phase::kPrefill, 1U, chunk, chunk, false, false, false,
                              false, false, true);
            !result)
          return Error(result.error());
      // A prompt chunk with injected rows and spans (I3).
      if (injected_prompts && (width == 1 || batching.front().join_prefill))
        if (auto result = add(0, planner::Phase::kPrefill, width, chunk, all_outputs ? chunk : 1U,
                              greedy, false, true);
            !result)
          return Error(result.error());
      // A hidden prompt's chunk publishes every row's final norm (I2).
      if (hidden_prompts && !greedy && (width == 1 || batching.front().join_prefill))
        if (auto result = add(0, planner::Phase::kPrefill, width, chunk, chunk, false, true);
            !result)
          return Error(result.error());
      // A side step's chunks (P6a-2f): a whole prompt chunk and a frame's
      // one row, each returning its last row's logits and final norm.
      if (side_steps && !greedy && (width == 1 || batching.front().join_prefill))
        for (const std::uint32_t rows : {chunk, 1U})
          if (auto result =
                  add(0, planner::Phase::kPrefill, width, rows, 1, false, true, false, false, true);
              !result)
            return Error(result.error());
      // A side step's prompt chunk with injected rows (P6a-Base voice cloning:
      // speaker embedding added onto the prompt's speaker row).
      if (side_steps && injected_prompts && !greedy &&
          (width == 1 || batching.front().join_prefill))
        if (auto result =
                add(0, planner::Phase::kPrefill, width, chunk, 1, false, true, true, false, true);
            !result)
          return Error(result.error());
      // A hidden prompt with injected rows (a decision record's images,
      // P1c): both at once.
      if (hidden_prompts && injected_prompts && !greedy &&
          (width == 1 || batching.front().join_prefill))
        if (auto result = add(0, planner::Phase::kPrefill, width, chunk, chunk, false, true, true);
            !result)
          return Error(result.error());
      if (auto result = add(0, planner::Phase::kDecode, width, 1, 1, greedy); !result)
        return Error(result.error());
      if (target_dense)
        if (auto result = add(0, planner::Phase::kDecode, width, 1, 1, greedy, false, false, false,
                              false, false, true);
            !result)
          return Error(result.error());
      // The device sampler's plain decode (T6a-2).
      if (greedy && device_sampling) {
        if (auto result = add(0, planner::Phase::kDecode, width, 1, 1, true, false, false, true);
            !result)
          return Error(result.error());
        if (target_dense)
          if (auto result = add(0, planner::Phase::kDecode, width, 1, 1, true, false, false, true,
                                false, false, true);
              !result)
            return Error(result.error());
      }
      if (verify != 0) {
        const bool multi_slot_history_capped = mode.is_moe || mode.history_depth > 7U;
        const auto rows =
            (width == 1U || !multi_slot_history_capped)
                ? static_cast<std::uint32_t>(verify)
                : ((width == 2U) ? std::min<std::uint32_t>(static_cast<std::uint32_t>(verify),
                                                           std::max(max_drafter_verify, 8U))
                                 : std::min<std::uint32_t>(static_cast<std::uint32_t>(verify),
                                                           std::max(max_drafter_verify, 4U)));
        if (auto result = add(0, planner::Phase::kVerify, width, rows, rows, greedy); !result)
          return Error(result.error());
        if (target_dense)
          if (auto result = add(0, planner::Phase::kVerify, width, rows, rows, greedy, false, false,
                                false, false, false, true);
              !result)
            return Error(result.error());
        // A sampled verify's draws (SampSpec).
        if (greedy && device_sampling) {
          if (auto result =
                  add(0, planner::Phase::kVerify, width, rows, rows, true, false, false, true);
              !result)
            return Error(result.error());
          if (target_dense)
            if (auto result = add(0, planner::Phase::kVerify, width, rows, rows, true, false, false,
                                  true, false, false, true);
                !result)
              return Error(result.error());
        }
      }
      for (const auto& draft : mode.drafters) {
        const bool block = draft.shape == engine::DrafterSpec::Shape::kBlock;
        const auto rows = block ? draft.max_depth + (draft.anchor_row ? 1U : 0U) : 1U;
        if (auto result = add(draft.stage, planner::Phase::kDraft, width, rows,
                              block ? draft.max_depth : 1U, draft.device_tokens && greedy);
            !result)
          return Error(result.error());
        if (wants_dense_qsa(draft.stage))
          if (auto result = add(draft.stage, planner::Phase::kDraft, width, rows,
                                block ? draft.max_depth : 1U, draft.device_tokens && greedy, false,
                                false, false, false, false, true);
              !result)
            return Error(result.error());
        if (!block && greedy && device_sampling && draft.device_sampling) {
          if (auto result =
                  add(draft.stage, planner::Phase::kDraft, width, 1U, 1U, true, false, false, true);
              !result)
            return Error(result.error());
          if (wants_dense_qsa(draft.stage))
            if (auto result = add(draft.stage, planner::Phase::kDraft, width, 1U, 1U, true, false,
                                  false, true, false, false, true);
                !result)
              return Error(result.error());
        }
        if (draft.catch_up) {
          std::uint32_t draft_chunk = layouts[draft.stage].max_rows;
          if (batching[draft.stage].max_segment_rows != 0)
            draft_chunk = std::min(draft_chunk, batching[draft.stage].max_segment_rows);
          if (batching[draft.stage].max_step_rows != 0)
            draft_chunk = std::min(draft_chunk, batching[draft.stage].max_step_rows);
          for (const auto caught : {static_cast<std::uint32_t>(verify), draft_chunk}) {
            for (const bool head : {false, true})
              if (auto result = add(draft.stage, planner::Phase::kDraft, width, caught,
                                    head ? 1U : 0U, head && draft.device_tokens);
                  !result)
                return Error(result.error());
          }
        }
      }
    }
  }
  // Pre-build catch-up draft shapes across all accepted-row counts (1..verify)
  // for width 1 and heterogeneous width-2 pairs (r0, r1) so live MTP catch-up
  // waves never incur CPU plan-compilation misses. For indexed-attention
  // drafters (QSA) with context > 2048, emit both sparse (context - rows) and
  // dense (past = 0, read_cells = read_align) shapes.
  if (verify > 1) {
    const auto max_r = static_cast<std::uint32_t>(verify);
    for (const auto& draft : mode.drafters) {
      if (!draft.catch_up) continue;
      const bool draft_dense = wants_dense_qsa(draft.stage);
      for (std::uint32_t r0 = 1; r0 <= max_r; ++r0) {
        if (auto result = add(draft.stage, planner::Phase::kDraft, 1U, r0, 1U, draft.device_tokens);
            !result)
          return Error(result.error());
        if (draft_dense)
          if (auto result = add(draft.stage, planner::Phase::kDraft, 1U, r0, 1U,
                                draft.device_tokens, false, false, false, false, false, true);
              !result)
            return Error(result.error());
      }
      const auto& state = layouts[draft.stage];
      const auto& caps = batching[draft.stage];
      if (std::min(owners, caps.max_segments) >= 2) {
        std::vector<engine::StageReads> reads;
        reads.reserve(layouts.size());
        for (const auto& layout : layouts)
          reads.push_back({.context = layout.context,
                           .read_align = read_align,
                           .frozen = model::ReadsFrozen(layout)});
        auto composer = engine::WaveComposer::Make(caps, std::move(reads));
        if (!composer) return Error(composer.error());
        const auto w2_max_r = std::min<std::uint32_t>(max_r, std::max(max_drafter_verify, 8U));
        for (std::uint32_t r0 = 1; r0 <= w2_max_r; ++r0) {
          for (std::uint32_t r1 = 1; r1 <= w2_max_r; ++r1) {
            if (r0 > state.max_rows || r1 > state.max_rows ||
                (caps.max_segment_rows != 0 &&
                 (r0 > caps.max_segment_rows || r1 > caps.max_segment_rows)) ||
                (caps.max_step_rows != 0 && std::uint64_t{r0} + r1 > caps.max_step_rows))
              continue;
            for (const bool dense_past : {false, true}) {
              if (dense_past && !draft_dense) continue;
              const std::array<engine::PendingWork, 2> work{{
                  {.slot = 0,
                   .stage = draft.stage,
                   .phase = planner::Phase::kDraft,
                   .past = dense_past ? 0U : state.context - r0,
                   .rows = r0,
                   .outputs = 1U,
                   .want_head = true,
                   .greedy = draft.device_tokens,
                   .row_invariant = false},
                  {.slot = 1,
                   .stage = draft.stage,
                   .phase = planner::Phase::kDraft,
                   .past = dense_past ? 0U : state.context - r1,
                   .rows = r1,
                   .outputs = 1U,
                   .want_head = true,
                   .greedy = draft.device_tokens,
                   .row_invariant = false},
              }};
              auto composed = composer->Compose(work);
              if (!composed.refused.empty()) return Error(composed.refused.front().second);
              for (auto& step : composed.steps) {
                if (explicit_domain)
                  if (auto checked = explicit_domain->CheckShape(step.shape); !checked)
                    return Error(checked.error());
                if (std::ranges::find(shapes, step.shape) == shapes.end())
                  shapes.push_back(std::move(step.shape));
              }
            }
          }
        }
      }
    }
  }
  if (!diagnostic_shapes.empty() && explicit_domain == nullptr)
    return Error("diagnostic setup shapes require their explicit execution domain");
  for (const auto& shape : diagnostic_shapes) {
    if (auto checked = explicit_domain->CheckShape(shape); !checked) return Error(checked.error());
    const auto& state = layouts[shape.stage];
    const auto& caps = batching[shape.stage];
    if (shape.read_align != read_align ||
        shape.segments.size() > std::min(owners, caps.max_segments) ||
        (caps.max_step_rows != 0 && shape.rows() > caps.max_step_rows))
      return Error("diagnostic setup exceeds the actual owner, read or total row capacity");
    for (const auto& segment : shape.segments)
      if (segment.slot >= owners || segment.rows > state.max_rows ||
          (caps.max_segment_rows != 0 && segment.rows > caps.max_segment_rows) ||
          segment.past > state.context || segment.rows > state.context - segment.past ||
          segment.read_cells > state.context || segment.read_cells < segment.past + segment.rows ||
          segment.outputs > segment.rows || segment.want_head != (segment.outputs != 0) ||
          (segment.greedy && !device_tokens) || (segment.sampled && !device_sampling))
        return Error("diagnostic setup exceeds actual state, output or backend capacity");
    const auto group_limit = shape.row_invariant && caps.invariant_group_segments != 0
                                 ? caps.invariant_group_segments
                                 : caps.group_segments;
    std::uint32_t group_owners = 0;
    std::uint64_t group_rows = 0;
    std::uint8_t group = 0;
    for (const auto& segment : shape.segments) {
      if (segment.group != group) {
        if (group_owners == 0 || segment.group != group + 1)
          return Error("diagnostic setup has invalid joined group order");
        group = segment.group;
        group_rows = group_owners = 0;
      }
      group_rows += segment.rows;
      ++group_owners;
      if ((group_limit != 0 && group_owners > group_limit) ||
          (caps.group_rows != 0 && group_owners > 1 && group_rows > caps.group_rows))
        return Error("diagnostic setup exceeds the actual joined group capacity");
    }
    if (std::ranges::find(shapes, shape) == shapes.end()) shapes.push_back(shape);
  }
  return shapes;
}

std::expected<std::shared_ptr<const engine::NumericalDomain>, std::string> ComponentServingDomain(
    const spec::ModelSpec& model_spec, std::span<const model::StateLayoutDerived> layouts,
    std::span<const model::Batching> batching, std::uint32_t slots,
    const engine::DecodingMode& mode,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& allowance,
    const std::function<bool(std::uint64_t)>& charge_metadata) {
  const bool composed = model_spec.stages.size() > 1;
  const bool history = mode.history_depth != 0;
  std::uint64_t drafter_rows = 0;
  for (const auto& draft : mode.drafters) {
    if (mode.combine == engine::DecodingMode::Drafters::kCascade)
      drafter_rows += draft.max_depth;
    else
      drafter_rows = std::max(drafter_rows, std::uint64_t{draft.max_depth});
    if (drafter_rows > UINT32_MAX - 1) return Error("serving verify row bound overflows");
  }
  const std::uint64_t verify =
      (composed || history) ? std::max(drafter_rows, std::uint64_t{mode.history_depth}) + 1 : 0;
  if (verify > UINT32_MAX) return Error("serving verify row bound overflows");
  const auto verify_rows = static_cast<std::uint32_t>(verify);
  const bool mode_ok = [&] {
    if (composed) {
      return mode.kind == engine::DecodingMode::Kind::kSpeculative && verify_rows != 0 &&
             mode.drafters.size() == layouts.size() - 1;
    }
    if (history) {
      return mode.kind == engine::DecodingMode::Kind::kSpeculative && mode.drafters.empty();
    }
    return mode.kind == engine::DecodingMode::Kind::kPlain && mode.drafters.empty();
  }();
  if ((model_spec.pipeline != spec::PipelineKind::kLlm &&
       model_spec.pipeline != spec::PipelineKind::kEmbedding &&
       model_spec.pipeline != spec::PipelineKind::kDecision) ||
      model_spec.stages.empty() || model_spec.stages.size() > std::uint64_t{UINT16_MAX} + 1 ||
      model_spec.stages.size() != layouts.size() || batching.size() != layouts.size() ||
      slots == 0 || slots > engine::kMaxRequestSlots || !mode_ok || !allowance)
    return Error("a serving domain needs its complete state and owner envelope");
  std::uint64_t bytes = sizeof(DerivedDomain) + sizeof(ConstructionCharge) + 512;
  for (std::size_t i = 0; i < layouts.size(); ++i) {
    const auto& stage = model_spec.stages[i];
    if ((i == 0 ? stage.role != spec::StageRole::kTarget
                : stage.role != spec::StageRole::kDrafter) ||
        layouts[i].max_rows == 0 || (i == 0 && verify_rows > layouts[i].max_rows))
      return Error("a serving domain needs the actual target and drafter bounds");
    if (i != 0) {
      const auto& draft = mode.drafters[i - 1];
      if (draft.stage != i || draft.max_depth == 0 || draft.shared_wave_depth > draft.max_depth ||
          (draft.shared_wave_depth != 0 &&
           draft.shape != engine::DrafterSpec::Shape::kAutoregressive) ||
          verify_rows > layouts[i].max_rows ||
          (!layouts[i].borrowed.empty() && !draft.borrows_target) ||
          (draft.features && model::FeatureTap(layouts[i]) == nullptr))
        return Error("a serving domain disagrees with the actual drafter schedule");
    }
    // Input vectors, canonical domain, the retained shared owner and the
    // maximum temporary moved representation; no graph or tensor payload.
    const auto stage_bytes = sizeof(engine::NumericalStage) + stage.name.size() + 1 +
                             (6 * sizeof(engine::NumericalUse)) +
                             (5 * sizeof(engine::NumericalPhase));
    std::uint64_t copy_bytes = 0;
    if (__builtin_mul_overflow(std::uint64_t{4}, static_cast<std::uint64_t>(stage_bytes),
                               &copy_bytes) ||
        __builtin_add_overflow(bytes, copy_bytes, &bytes))
      return Error("serving domain construction bound overflows");
  }
  if (!(charge_metadata ? charge_metadata(bytes) : allowance->Charge(bytes)))
    return Error("serving domain metadata allowance is insufficient");
  auto charge = std::make_shared<ConstructionCharge>();
  charge->allowance = allowance;
  charge->bytes = bytes;
  std::vector<engine::NumericalStage> stages;
  stages.reserve(layouts.size());
  for (std::size_t i = 0; i < layouts.size(); ++i) {
    engine::NumericalStage stage{
        .stage = static_cast<std::uint16_t>(i),
        .name = model_spec.stages[i].name,
        .uses = {engine::NumericalUse::kPrompt, engine::NumericalUse::kDecode,
                 engine::NumericalUse::kScore},
        .phases = {}};
    if (composed || history) {
      stage.uses.push_back(engine::NumericalUse::kSpeculative);
    }
    const std::size_t phase_reserve = [&]() -> std::size_t {
      if (i != 0) return 1;
      return (composed || history) ? 5 : 3;
    }();
    stage.phases.reserve(phase_reserve);
    const auto add = [&](planner::Phase phase, std::uint32_t rows) {
      if (batching[i].max_segment_rows != 0) rows = std::min(rows, batching[i].max_segment_rows);
      const auto owners = std::min(slots, batching[i].max_segments);
      auto total = std::uint64_t{owners} * rows;
      if (batching[i].max_step_rows != 0)
        total = std::min(total, std::uint64_t{batching[i].max_step_rows});
      stage.phases.push_back(
          {.phase = phase,
           .max_owners = owners,
           .max_owner_rows = rows,
           .max_total_rows = total,
           .row_invariant = (phase == planner::Phase::kVerify && mode.row_invariant) ||
                            phase == planner::Phase::kCommit});
    };
    if (i == 0) {
      add(planner::Phase::kPrefill, layouts[i].max_rows);
      add(planner::Phase::kDecode, 1);
      if (composed || history) {
        add(planner::Phase::kVerify, verify_rows);
      }
      add(planner::Phase::kScore, layouts[i].max_rows);
      if (composed || history) add(planner::Phase::kCommit, verify_rows);
    } else {
      const auto& draft = mode.drafters[i - 1];
      add(planner::Phase::kDraft, draft.shape == engine::DrafterSpec::Shape::kBlock
                                      ? draft.max_depth + (draft.anchor_row ? 1U : 0U)
                                      : layouts[i].max_rows);
    }
    stages.push_back(std::move(stage));
  }
  auto domain = engine::NumericalDomain::Create(std::move(stages));
  if (!domain) return Error(domain.error());
  if (auto checked = ValidateServingEnvelope(*domain, layouts, batching, slots); !checked)
    return Error(checked.error());
  auto owner = std::make_shared<DerivedDomain>(
      DerivedDomain{.charge = std::move(charge), .domain = std::move(*domain)});
  return std::shared_ptr<const engine::NumericalDomain>(owner, &owner->domain);
}

}  // namespace llmp::runtime
