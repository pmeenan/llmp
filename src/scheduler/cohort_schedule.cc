// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "scheduler/cohort_schedule.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace llmp::scheduler {

ScheduleChoice NextCohortUnit(std::span<const ScheduledMember> members,
                              double starvation_bound_seconds) {
  using Stage = ScheduledMember::Stage;
  bool generating = false;
  bool due = false;
  std::optional<std::size_t> shortest;
  std::optional<std::size_t> aged;
  for (std::size_t i = 0; i < members.size(); ++i) {
    const ScheduledMember& m = members[i];
    if (m.stage == Stage::kGeneration) {
      generating = true;
      due = due || m.waited_seconds >= starvation_bound_seconds;
      continue;
    }
    const auto older = [&](std::optional<std::size_t> other) {
      return !other || m.admitted < members[*other].admitted;
    };
    if (!shortest || m.remaining < members[*shortest].remaining ||
        (m.remaining == members[*shortest].remaining && older(shortest))) {
      shortest = i;
    }
    if (m.waited_seconds >= starvation_bound_seconds &&
        (!aged || m.waited_seconds > members[*aged].waited_seconds ||
         (m.waited_seconds == members[*aged].waited_seconds && older(aged)))) {
      aged = i;
    }
  }
  if (generating && (due || !shortest)) {
    return {.decode = true, .prompt = std::nullopt};
  }
  // A started prompt about to finish goes before an aged one.
  const bool finishing = shortest && members[*shortest].finishing;
  return {.decode = false, .prompt = aged && !finishing ? aged : shortest};
}

LaneChoice ChooseLanes(std::span<const LaneUnit> lanes, std::size_t start) {
  LaneChoice choice;
  if (lanes.empty()) return choice;
  std::optional<std::size_t> rotation;
  std::optional<std::size_t> swap;
  std::optional<std::size_t> aged;
  std::optional<std::size_t> output;
  std::size_t working = 0;
  for (std::size_t k = 0; k < lanes.size(); ++k) {
    const std::size_t i = (start + k) % lanes.size();
    if (lanes[i].waits) continue;
    if (!rotation) rotation = i;
    if (lanes[i].swap && !swap) swap = i;
    if (lanes[i].aged && !aged) aged = i;
    if (lanes[i].output && !output) output = i;
    ++working;
  }
  if (swap) {
    choice.lanes.push_back(*swap);  // an activation runs alone, first
    return choice;
  }
  if (aged) rotation = aged;  // past the starvation bound: its turn now
  // The prefill that goes first among `lanes` with work: the first aged one
  // in rotation order (aged lanes keep their order, D-102), else the
  // shortest, the first in rotation order of equals.
  const auto first_prefill = [&] {
    std::optional<std::size_t> best;
    for (std::size_t k = 0; k < lanes.size(); ++k) {
      const std::size_t i = (start + k) % lanes.size();
      if (lanes[i].waits || !lanes[i].prefill) continue;
      if (lanes[i].aged) return std::optional<std::size_t>{i};
      if (!best || lanes[i].expected_seconds < lanes[*best].expected_seconds) best = i;
    }
    return best;
  };
  if (working >= 2 && !lanes[*rotation].prefill) {
    for (std::size_t i = 0; i < lanes.size(); ++i)
      if (!lanes[i].waits && !lanes[i].prefill) choice.lanes.push_back(i);
    if (choice.lanes.size() >= 2) {
      choice.overlapped = true;
      // A prefill left out runs next, not after every decoding lane, which
      // would overlap them again first.
      choice.next = first_prefill();
      return choice;
    }
    choice.lanes.clear();
  }
  if (rotation && lanes[*rotation].prefill && !lanes[*rotation].aged) {
    // Generated output is delivered before another lane's prompt runs (not
    // before an aged one's: its turn is now).
    if (output) {
      choice.lanes.push_back(*output);
      return choice;
    }
    rotation = first_prefill();  // the shortest prefill first
  }
  if (!rotation) {
    // Every lane waits: a media wait goes before a pause (it ends on its own).
    for (std::size_t k = 0; k < lanes.size() && !rotation; ++k) {
      const std::size_t i = (start + k) % lanes.size();
      if (lanes[i].media) rotation = i;
    }
    if (!rotation) rotation = start % lanes.size();
  }
  choice.lanes.push_back(*rotation);
  return choice;
}

CohortGate GateCohortUnit(std::span<const GatedMember> members, bool resident) {
  bool device = false;
  for (const GatedMember& m : members) {
    if (m.output && !m.paused) return CohortGate::kOutput;
    device = device || m.device;
  }
  if (!device) return CohortGate::kPaused;
  return resident ? CohortGate::kSchedule : CohortGate::kSwap;
}

// ------------------------------------------------ compatible group batching

CompatibleGroupSelection SelectCompatibleCohortGroup(std::span<const BatchCandidate> candidates,
                                                     std::size_t max_batch_size,
                                                     std::uint64_t memory_budget_bytes,
                                                     double starvation_bound_seconds) {
  CompatibleGroupSelection result;
  if (candidates.empty() || max_batch_size == 0 || memory_budget_bytes == 0) {
    return result;
  }

  // 1. Check for aged candidates that fit within memory_budget_bytes
  std::optional<std::size_t> aged_lead;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.memory_bytes > memory_budget_bytes) {
      continue;
    }
    if (c.waited_seconds >= starvation_bound_seconds) {
      if (!aged_lead || c.waited_seconds > candidates[*aged_lead].waited_seconds ||
          (c.waited_seconds == candidates[*aged_lead].waited_seconds &&
           c.admitted < candidates[*aged_lead].admitted)) {
        aged_lead = i;
      }
    }
  }

  std::size_t lead_idx = 0;
  if (aged_lead.has_value()) {
    lead_idx = *aged_lead;
    result.aged_preemption = true;
  } else {
    // 2. Otherwise pick the oldest candidate in admission order that fits
    std::optional<std::size_t> oldest_lead;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const auto& c = candidates[i];
      if (c.memory_bytes > memory_budget_bytes) {
        continue;
      }
      if (!oldest_lead || c.admitted < candidates[*oldest_lead].admitted) {
        oldest_lead = i;
      }
    }
    if (!oldest_lead.has_value()) {
      return result;
    }
    lead_idx = *oldest_lead;
    result.aged_preemption = false;
  }

  result.compatibility_group = candidates[lead_idx].compatibility_group;
  result.selected_indices.push_back(lead_idx);
  result.total_memory_bytes = candidates[lead_idx].memory_bytes;

  // 3. Greedily admit compatible peers in admission order
  std::vector<std::size_t> peers;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (i != lead_idx && candidates[i].compatibility_group == result.compatibility_group) {
      peers.push_back(i);
    }
  }
  std::ranges::sort(peers, [&](std::size_t a, std::size_t b) {
    if (candidates[a].admitted != candidates[b].admitted) {
      return candidates[a].admitted < candidates[b].admitted;
    }
    return a < b;
  });

  for (std::size_t p : peers) {
    if (result.selected_indices.size() >= max_batch_size) {
      break;
    }
    if (candidates[p].memory_bytes <= memory_budget_bytes - result.total_memory_bytes) {
      result.selected_indices.push_back(p);
      result.total_memory_bytes += candidates[p].memory_bytes;
    }
  }

  // 4. Identify fork_leader_index if multiple selected members share non-zero prefix_hash
  const auto& lead_cand = candidates[lead_idx];
  if (lead_cand.prefix_hash != 0 && lead_cand.prefix_tokens > 0) {
    std::size_t matches = 0;
    for (std::size_t idx : result.selected_indices) {
      if (candidates[idx].prefix_hash == lead_cand.prefix_hash &&
          candidates[idx].prefix_tokens >= lead_cand.prefix_tokens) {
        ++matches;
      }
    }
    if (matches >= 2) {
      result.fork_leader_index = result.selected_indices.front();
    }
  }
  if (!result.fork_leader_index.has_value()) {
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> prefix_groups;
    for (std::size_t idx : result.selected_indices) {
      if (candidates[idx].prefix_hash != 0 && candidates[idx].prefix_tokens > 0) {
        prefix_groups[candidates[idx].prefix_hash].push_back(idx);
      }
    }
    for (const auto& [hash, indices] : prefix_groups) {
      if (indices.size() >= 2) {
        result.fork_leader_index = indices.front();
        break;
      }
    }
  }

  return result;
}

// --------------------------------------------------------- copy-on-fork plan

CopyOnForkPlan ComputeCopyOnForkPrefillRows(std::span<const BatchCandidate> branch_requests,
                                            std::span<const std::uint32_t> prompt_tokens) {
  CopyOnForkPlan plan;
  const std::size_t count = std::min(branch_requests.size(), prompt_tokens.size());
  for (std::size_t i = 0; i < count; ++i) {
    plan.naive_prefill_rows += prompt_tokens[i];
  }

  std::unordered_map<std::uint64_t, std::vector<std::size_t>> prefix_groups;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& req = branch_requests[i];
    if (req.prefix_hash != 0 && req.prefix_tokens > 0 && req.prefix_tokens <= prompt_tokens[i]) {
      prefix_groups[req.prefix_hash].push_back(i);
    }
  }

  std::uint64_t rows_saved = 0;
  for (const auto& [hash, indices] : prefix_groups) {
    if (indices.size() >= 2) {
      std::uint32_t common_prefix = branch_requests[indices.front()].prefix_tokens;
      for (std::size_t idx : indices) {
        common_prefix = std::min(common_prefix, branch_requests[idx].prefix_tokens);
      }
      for (std::size_t k = 1; k < indices.size(); ++k) {
        plan.forked_branches++;
        rows_saved += common_prefix;
      }
    }
  }

  plan.forked_prefill_rows = plan.naive_prefill_rows - rows_saved;
  return plan;
}

// ------------------------------------------------- agent workload simulation

AgentWorkloadMetrics SimulateAgentWorkload(std::span<const ScheduledMember> initial_members,
                                           std::uint32_t generate_tokens_per_member,
                                           std::uint32_t chunk_rows, double prefill_ms_per_token,
                                           double decode_wave_ms, bool causal_mixed_waves,
                                           bool legacy_unit_count_schedule,
                                           double starvation_bound_seconds) {
  AgentWorkloadMetrics metrics;
  if (initial_members.empty()) {
    return metrics;
  }

  struct SimMember {
    ScheduledMember::Stage stage = ScheduledMember::Stage::kPrompt;
    std::uint64_t admitted = 0;
    std::uint32_t remaining_prompt = 0;
    std::uint32_t remaining_gen = 0;
    std::uint32_t passed = 0;
    std::uint32_t waited = 0;
    double waited_seconds = 0.0;
    double last_prompt_unit_time = 0.0;
    double last_gen_token_time = 0.0;
    double max_prompt_wait = 0.0;
    double max_token_gap = 0.0;
    bool has_run_prompt = false;
    bool has_run_gen = false;
  };

  std::vector<SimMember> members;
  members.reserve(initial_members.size());
  for (const auto& init_m : initial_members) {
    SimMember sm;
    sm.stage = init_m.stage;
    sm.admitted = init_m.admitted;
    if (init_m.stage == ScheduledMember::Stage::kPrompt) {
      sm.remaining_prompt = init_m.remaining;
      sm.remaining_gen = generate_tokens_per_member;
    } else {
      sm.remaining_prompt = 0;
      sm.remaining_gen = generate_tokens_per_member;
      sm.waited = init_m.waited;
      sm.waited_seconds = init_m.waited_seconds;
    }
    members.push_back(sm);
  }

  double current_time = 0.0;

  while (true) {
    std::vector<ScheduledMember> active_members;
    std::vector<std::size_t> active_member_indices;

    for (std::size_t i = 0; i < members.size(); ++i) {
      auto& m = members[i];
      if (m.stage == ScheduledMember::Stage::kPrompt && m.remaining_prompt > 0) {
        ScheduledMember act;
        act.stage = ScheduledMember::Stage::kPrompt;
        act.admitted = m.admitted;
        act.remaining = m.remaining_prompt;
        act.passed = m.passed;
        act.waited = 0;
        act.waited_seconds = m.waited_seconds;
        act.finishing = (m.remaining_prompt <= kPromptFinishRows);
        active_members.push_back(act);
        active_member_indices.push_back(i);
      } else if (m.stage == ScheduledMember::Stage::kGeneration && m.remaining_gen > 0) {
        ScheduledMember act;
        act.stage = ScheduledMember::Stage::kGeneration;
        act.admitted = m.admitted;
        act.remaining = 0;
        act.passed = 0;
        act.waited = m.waited;
        act.waited_seconds = m.waited_seconds;
        act.finishing = false;
        active_members.push_back(act);
        active_member_indices.push_back(i);
      }
    }

    if (active_members.empty()) {
      break;
    }

    ScheduleChoice choice;
    if (legacy_unit_count_schedule) {
      bool gen_exists = false;
      bool gen_due = false;
      for (const auto& act : active_members) {
        if (act.stage == ScheduledMember::Stage::kGeneration) {
          gen_exists = true;
          if (act.waited >= 1) gen_due = true;
        }
      }
      std::vector<std::size_t> prompt_act_indices;
      for (std::size_t a = 0; a < active_members.size(); ++a) {
        if (active_members[a].stage == ScheduledMember::Stage::kPrompt) {
          prompt_act_indices.push_back(a);
        }
      }

      if ((gen_exists && gen_due) || prompt_act_indices.empty()) {
        choice.decode = true;
      } else {
        std::vector<std::size_t> aged_indices;
        for (std::size_t a : prompt_act_indices) {
          if (active_members[a].passed >= kPromptAgeUnits) {
            aged_indices.push_back(a);
          }
        }
        if (!aged_indices.empty()) {
          std::size_t best = aged_indices[0];
          for (std::size_t a : aged_indices) {
            if (active_members[a].admitted < active_members[best].admitted) {
              best = a;
            }
          }
          choice.prompt = best;
        } else {
          std::size_t best = prompt_act_indices[0];
          for (std::size_t a : prompt_act_indices) {
            if (active_members[a].remaining < active_members[best].remaining ||
                (active_members[a].remaining == active_members[best].remaining &&
                 active_members[a].admitted < active_members[best].admitted)) {
              best = a;
            }
          }
          choice.prompt = best;
        }
      }
    } else {
      choice = NextCohortUnit(active_members, starvation_bound_seconds);
    }

    if (choice.decode) {
      const double duration_s = decode_wave_ms / 1000.0;
      metrics.standalone_decode_waves++;

      for (std::size_t a = 0; a < active_members.size(); ++a) {
        const std::size_t mem_idx = active_member_indices[a];
        auto& m = members[mem_idx];
        if (m.stage == ScheduledMember::Stage::kGeneration && m.remaining_gen > 0) {
          m.remaining_gen--;
          const double gap = (current_time + duration_s) - m.last_gen_token_time;
          m.max_token_gap = std::max(m.max_token_gap, gap);
          m.last_gen_token_time = current_time + duration_s;
          m.waited = 0;
          m.waited_seconds = 0.0;
        } else if (m.stage == ScheduledMember::Stage::kPrompt) {
          m.waited_seconds += duration_s;
          m.passed++;
        }
      }
      current_time += duration_s;
    } else if (choice.prompt.has_value()) {
      const std::size_t chosen_act_idx = *choice.prompt;
      const std::size_t chosen_mem_idx = active_member_indices[chosen_act_idx];
      auto& chosen_m = members[chosen_mem_idx];

      const std::uint32_t chunk = std::min(chosen_m.remaining_prompt, chunk_rows);
      const double base_duration_s = (static_cast<double>(chunk) * prefill_ms_per_token) / 1000.0;

      bool any_generating = false;
      for (const auto& act : active_members) {
        if (act.stage == ScheduledMember::Stage::kGeneration) {
          any_generating = true;
          break;
        }
      }

      if (causal_mixed_waves && !legacy_unit_count_schedule && any_generating) {
        const double marginal_s = (0.15 * decode_wave_ms) / 1000.0;
        const double step_duration_s = base_duration_s + marginal_s;
        metrics.mixed_causal_waves++;

        for (std::size_t a = 0; a < active_members.size(); ++a) {
          const std::size_t mem_idx = active_member_indices[a];
          auto& m = members[mem_idx];
          if (m.stage == ScheduledMember::Stage::kGeneration && m.remaining_gen > 0) {
            m.remaining_gen--;
            const double gap = (current_time + step_duration_s) - m.last_gen_token_time;
            m.max_token_gap = std::max(m.max_token_gap, gap);
            m.last_gen_token_time = current_time + step_duration_s;
            m.waited = 0;
            m.waited_seconds = 0.0;
          } else if (mem_idx != chosen_mem_idx && m.stage == ScheduledMember::Stage::kPrompt) {
            m.waited_seconds += step_duration_s;
            m.passed++;
          }
        }

        chosen_m.remaining_prompt -= chunk;
        const double p_gap = (current_time + step_duration_s) - chosen_m.last_prompt_unit_time;
        chosen_m.max_prompt_wait = std::max(chosen_m.max_prompt_wait, p_gap);
        chosen_m.last_prompt_unit_time = current_time + step_duration_s;
        chosen_m.has_run_prompt = true;
        chosen_m.passed = 0;
        chosen_m.waited_seconds = 0.0;

        if (chosen_m.remaining_prompt == 0) {
          chosen_m.stage = ScheduledMember::Stage::kGeneration;
          chosen_m.remaining_gen = generate_tokens_per_member;
          chosen_m.last_gen_token_time = current_time + step_duration_s;
          chosen_m.has_run_gen = false;
          chosen_m.waited = 0;
          chosen_m.waited_seconds = 0.0;
        }

        metrics.prefill_units++;
        current_time += step_duration_s;
      } else {
        const double step_duration_s = base_duration_s;

        for (std::size_t a = 0; a < active_members.size(); ++a) {
          const std::size_t mem_idx = active_member_indices[a];
          auto& m = members[mem_idx];
          if (m.stage == ScheduledMember::Stage::kGeneration && m.remaining_gen > 0) {
            m.waited++;
            m.waited_seconds += step_duration_s;
          } else if (mem_idx != chosen_mem_idx && m.stage == ScheduledMember::Stage::kPrompt) {
            m.waited_seconds += step_duration_s;
            m.passed++;
          }
        }

        chosen_m.remaining_prompt -= chunk;
        const double p_gap = (current_time + step_duration_s) - chosen_m.last_prompt_unit_time;
        chosen_m.max_prompt_wait = std::max(chosen_m.max_prompt_wait, p_gap);
        chosen_m.last_prompt_unit_time = current_time + step_duration_s;
        chosen_m.has_run_prompt = true;
        chosen_m.passed = 0;
        chosen_m.waited_seconds = 0.0;

        if (chosen_m.remaining_prompt == 0) {
          chosen_m.stage = ScheduledMember::Stage::kGeneration;
          chosen_m.remaining_gen = generate_tokens_per_member;
          chosen_m.last_gen_token_time = current_time + step_duration_s;
          chosen_m.has_run_gen = false;
          chosen_m.waited = 0;
          chosen_m.waited_seconds = 0.0;
        }

        metrics.prefill_units++;
        current_time += step_duration_s;
      }
    }
  }

  metrics.total_completion_seconds = current_time;
  for (const auto& m : members) {
    metrics.worst_prompt_wait_seconds =
        std::max(metrics.worst_prompt_wait_seconds, m.max_prompt_wait);
    metrics.worst_inter_token_gap_seconds =
        std::max(metrics.worst_inter_token_gap_seconds, m.max_token_gap);
  }
  return metrics;
}

}  // namespace llmp::scheduler
