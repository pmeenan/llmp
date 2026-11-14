<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# A per-request draft schedule (M3.5 slice S1b-1, 2026-11-13)

**What changed.**

- **One draft schedule per conversation.** `execution::DraftSchedule`
  (`src/execution/draft_schedule.{h,cc}`) replaces `AdaptiveDepth`.
  - It holds the conversation's acceptance profile: conditional acceptance
    by depth and by proposal source, prior 0.5, memory 128.
  - It chooses the depth: between max − 1 and max (the two whose cost ratio
    is calibrated, D-103), it takes the one with the most expected tokens
    (E(W) = 1 + p1 + p1·p2 + …) for its cost.
  - It starts with four units at max and switches only past a 3% gain. At
    max − 1 it probes max for four units every 32.
  - Only complete units teach it. A unit capped by a joined wave's shared
    depth teaches the profile only.
- **Carried with the conversation.** The schedule travels in kept records,
  turn checkpoints and snapshots, as AdaptiveDepth's state did, and it is
  reset for a new conversation (`Llm::ResetDecodingFor`).
  - DSpark's verdicts and sampled requests teach the profile.
  - HDraft's history-copy source plugs in as `ProposalSource::kHistoryCopy`
    (`DraftSchedule::ObserveDrafts`).
- **The profile's prior weighs as one observation.** A depth's n-th
  observation moves it by 1/(n + 1) until that reaches 1/128. With the
  plain 1/128 average, a request's first hundred units decided on the prior.
- **The engine's own fallback uses it too.** `AdaptiveDepth` is deleted.
- **Typed confidences.** A drafter's confidences now come from the step's
  typed confidence output, never by matching the outputs' size:
  - `StepReport::confidence` gives each segment's `OutputKind::kConfidence`
    range, and `WaveOutcome::confidence` slices it.
  - The propose callback takes a `std::span<const float>`.
  - `execution::DraftConfidences` replaces `ExtractDraftConfidences`.
  - A short or out-of-range confidence output refuses that draft run; it is
    no longer silently ignored.

## Speed

The rules are in [prereg-s1b1.json](prereg-s1b1.json), printed with its
SHA-256 by the job. The job was `s1b-gpu1b` on `spark-b`.

- **Arms.** The old arm is main `1174135c` (refbuild, runtime
  `fb95912fba68`); the new arm is runtime `81d7797f4b09`.
- **Measurement.** `speed_gate.py` with each family's default
  configuration, 2 ABBA blocks.
- **Reading the slowdowns.** Each figure is the mean slowdown of new
  against old; negative means new is faster.

| Metric | qwen38 (MTP) C1 | C2 | C4 | deepseek (DSpark) C1 | C2 | C4 |
| --- | --- | --- | --- | --- | --- | --- |
| decode tok/s | **−8.79%** (48.47 → 53.14) | −0.43% | +0.19% | +0.10% | −0.18% | −0.11% |
| prefill s | −0.03% | −0.14% | −0.09% | −0.12% | −0.11% | −0.15% |
| wall tok/s | −3.91% | −0.24% | −0.37% | −0.05% | −0.07% | −0.13% |

- **Verdict.** Every metric is within D-085's +10%, and Qwen3.8's three
  decode cells are within the +2.0% adoption bound. The profile replaces
  AdaptiveDepth (the prereg's first branch).
- **Why C1 is faster.** C1 is where the depth choice runs: at C2 and C4,
  Qwen3.8's joined waves cap MTP at depth 2 (`shared_wave_depth`). The
  likely causes are two:
  - At max, the schedule no longer probes the shorter depth, which
    AdaptiveDepth did for 4 units in every 36.
  - Its expected tokens come from per-depth conditionals that every unit
    teaches.
- **Out of scope.** speed_gate's own 1% verdict (INCOMPLETE at two blocks)
  is informational. Peak memory was −0.008 and −0.025 GiB.

**Not run.** DSpark at `draft_rows` 4 and 5: this slice changes neither
their draft nor their verify. They are measured with S1b's later slices,
which key verify graphs by total rows and split draft from verify.

## Checks (spark-b, spark-native)

- **`s1b-gpu1b` step 2:** `-R "Qwen38|Dsv4" -L "gpu|models"`. 155 of 155
  pass, none skipped.
- **`s1b-shared5`:** the final tree, `-LE 'models|timing'`.
  - 4,773 of 4,774 tests pass, none skipped, and one disabled timing test
    was not run.
  - The one failure is `ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu`,
    which also fails on main (S1's and IC-2's runs). It passed in this
    slice's earlier full run, `s1b-shared3`.
- **The reset rule.** On main, a schedule restarts with cleared state only
  for MTP (`ClearStateFor`); a restore clears state too, so the reset
  stays MTP-only there.
  - A block drafter's (DSpark's) profile is therefore not reset between
    conversations on a slot. No DSpark decision reads it yet.
  - The reset belongs at the conversation boundary. That is owed in S1b's
    next slice.

## S1b-2: the reset at the conversation boundary

- **The rule.** A draft schedule is the conversation's, not the slot
  state's. `Llm::ClearStateFor` no longer touches it. `Llm::Clear` resets
  every drafter's (MTP's and DSpark's) only when the branch's next prompt
  starts a new conversation (`Conversation::kNew`):
  - an explicit clear;
  - a prompt that extends neither the branch's history nor one of its
    turn checkpoints (`Llm::ReusePrompt`).
- **What keeps it** (`Conversation::kContinues`). A prompt that extends
  the history continues the conversation even when none of its state is
  reused and it is prefilled from its start. Examples: a prompt equal to
  a spilled history, a spill or turn-checkpoint restore that failed, a
  shared prefix or a peer's pages. Before, MTP's schedule restarted in
  every such case, while a block drafter's never restarted.
- **History already gone.** Releasing idle state, or forgetting a failed
  turn, drops the history too. That conversation's next prompt therefore
  counts as a new one.
- **Tests.**
  - `EngineLlmTest.ASpilledConversationComesBackExactly` now checks that
    the restored conversation keeps learning from its profile.
  - `EngineLlmTest.TheDrafterProfileRestartsOnlyAtTheConversationBoundary`
    checks that a spilled conversation asked again in full keeps its
    profile, and that another conversation on the slot starts from the
    prior.
  - `EngineLlmTest.DecodeObservationPreservesMappedTwoOwnerRunAndMarksOverflow`
    checks that a re-prefilled conversation keeps its schedule.
  - No test reaches the failed-restore branches. Spill files are
    unnamed, so a test cannot damage them.
- **Speed.** Not measured. No decision reads a block drafter's profile
  yet, and MTP's schedule still restarts with each new conversation, as
  in speed_gate's runs.

**Verify graphs keyed by total rows: not built in S1b-2.** An inventory of
the verify step shows that every stateful component emits its ops per
segment, with the segment's rows fixed in the graph:

- DSV4's `attention.mqa`: the window store, indexer, compressor and
  attention.
- Qwen3.8's `attention.qsa`, `attention.gdn` (SsmConv and GatedDeltaNet)
  and `residual.ple`.
- The shared `EmitSegmentQueries`, `EmitSegmentAttention`, `MaskBuild` and
  `CommitSave` sites.

DSV4's compressor block count is also a function of each segment's rows
and past, and it reaches the key as a shape parameter (`mqa.cc`
`CompressorBlocks`, `ShapeParameters`).

Making per-segment rows and offsets device inputs takes two things: about
six kernel kinds in segment-table (varlen) form (attention with sinks,
MaskBuild, IndexScore/TopK, SsmConv, GatedDeltaNet and the compressor's
pool gather), and joined-rows forms of those view and store sites. The
work is split into:

- **S1b-2a:** the segment table input, the verify key by total rows and
  segment count, the packer, and masks, positions and saves from the
  table.
- **S1b-2b:** Qwen3.8's qsa, gdn and ple.
- **S1b-2c:** DSV4's mqa, its indexer and its compressor.

