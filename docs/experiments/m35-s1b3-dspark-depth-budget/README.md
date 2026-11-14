<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DSpark: two-graph draft/verify, budgeted-wave graph cost and draft depth (M3.5 slice S1b-3, 2026-11-13)

The rules and decision trees were written before any run:
[prereg.json](prereg.json). The arms' configuration templates are
[speculative.toml](speculative.toml), [draft-rows-4.toml](draft-rows-4.toml)
and [draft-rows-5.toml](draft-rows-5.toml).

## Two-graph draft/verify: it already holds

The plan asked for separate draft and verify graphs, so that a
confidence-budgeted verify can change its width without recapturing the
draft. The code already works that way:

- `DecodingOrchestrator::Speculate` (`engine/decoding.cc`) runs the block
  drafter's step first: stage 1, `Phase::kDraft`, its whole block
  (`draft_before_limit`).
- It then runs one verify: stage 0, `Phase::kVerify`, the anchor plus the
  admitted drafts.
- The two run as separate `RunWave` calls, and `WaveComposer::Kind` never
  joins two stages.
- The wave's admission (`DecodingPolicy::admit`, the confidence budget)
  cuts the verify only after the draft has run. A cut unit also teaches
  `DraftSchedule` nothing, because its `full` flag is cleared. So the
  draft's key never depends on the verify's width.

Neither the review nor the runs found a path that replays a draft graph
against another verify's width or slot. Nothing new is bound, so J1c's
`RecordRebinding` is unchanged. A new unit test pins the property:
`DecodingTest.AnAdmissionThatCutsTheVerifyNeverReplansTheDraft`. Three
units with three different verify compositions plan new verifies and
never a new draft. The runs below confirm it: the budget arm has exactly
as many draft plans as the unbudgeted arm.

**The counters.** S1b-2m's per-phase `captured` and `capture_seconds`
read 0 because they keyed on the run counter.

- They now count a new `GraphStats::recordings` counter (one per
  `CaptureInto`, and one per routed segment recorded). Each capture site
  takes the counter's delta: the step's queue, the look-ahead's
  `CaptureAhead`, `QueueCommit` and the routed continuation.
- A prefill-phase step that joins a verify is reported apart, as phase
  128. No run below had one.
- The `capture` totals now include `recordings`.
- Unit tests check that every recording is attributed exactly once:
  `FirstCaptureTest.EachCaptureIsAttributedToItsStageAndPhase` and the
  look-ahead case in `PrefillTest.AFullNextChunkIsRecordedBesideTheCurrentRunAndReplays`.
- On every run below, the per-phase sums equal the totals.

## Budgeted waves: what verify graphs cost

**Setup.**

- **Job.** `s1b3-gpu` on spark-b, spark-native, this tree (main `6b517fec`
  plus the diagnostic). One run per cell; DeepSeek V4 Flash with DSpark at
  `draft_rows` 3.
- **Configuration.** `wave_form = "speculative"`, so C2 and C4 verify at
  all. The gate's own configuration decodes them plain.
- **Arms.**
  - *spec*: no budget.
  - *budget*: `LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET` set to the confidence
    screen's first-candidate table (`costs_uniform_blocks` in
    [results.json](../m35-dspark-confidence-budget/results.json)), the
    table under which that screen saw 160 plans and 66 graphs.
- **Denominator.** Decode wall is as in S1b-2m: the sum over passes,
  warm-up included, of the last reply's end minus the first token.

| Run | Verify plans / graphs | Compositions / keys by total rows | Verify graphs held | Verify capture | Share of decode wall | Draft plans / graphs | Decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| spec C1 | 2 / 2 | 1 / 2 | 30.5 MiB | 0.054 s | 0.81% | 2 / 2 | 40.30 |
| budget C1 | 5 / 4 | 3 / 5 | 74.2 MiB | 0.109 s | 1.62% | 2 / 2 | 40.08 |
| spec C2 | 5 / 4 | 2 / 5 | 95.9 MiB | 0.161 s | 0.54% | 4 / 4 | 51.99 |
| budget C2 | 20 / 16 | 10 / 12 | 420.7 MiB | 0.735 s | **2.39%** | 4 / 4 | 47.38 |
| spec C4 | 15 / 7 | 4 / 10 | 263.7 MiB | 0.454 s | 0.59% | 7 / 5 | 51.18 |
| budget C4 | 67 / 29 | 50 / **17** | 1009.8 MiB (0.99 GiB) | 1.904 s | **2.20%** | 7 / 7 | 32.02 |

No run reclaimed a plan or graph, dropped a graph, refused a capture or
reported a problem. The peak was 112.4 to 114.9 GiB in every run.

**Verdict: S1b-2a/b/c's build bar is met.** The first branch of the tree
holds: verify capture is 2.39% of decode wall at C2 and 2.20% at C4, both
above 2%.

- **Memory.** Verify graphs at C4 hold 0.99 GiB, just under the 1 GiB
  branch.
- **What keying by total rows would remove.** At C4 the 67 verify plans
  come down to 17 keys, a quarter. The other three quarters each paid a
  plan build and an eager run before their capture.
- **The budget arm's speed.** Budget C4 decodes at 32.0 tok/s against
  spec's 51.2, and C2 at 47.4 against 52.0. Most of that is the table: it
  trimmed 617 drafts at C4. That table also trimmed too much in the
  screen. So this measures the shape cost, not a budget worth adopting.
  The budget stays a diagnostic, off by default.

## Draft depth: `draft_rows` 3, 4 and 5 against main

**Setup.**

- **Job.** Same job, using `speed_gate.py run --cells 1,2,4` with the
  gate's default DeepSeek configuration (`wave_form = "plain"`, so only C1
  speculates).
- **Arms.** *old* is main `6b517fec`'s refbuild (`55cef18e…`); *r3*, *r4*
  and *r5* are this tree (`e2321521…`) at `draft_rows` 3, 4 and 5.
- **Blocks.** Two: old, r3, r4, r5, then r5, r4, r3, old.

Decode tok/s, each arm's two runs:

| Arm | C1 | C2 | C4 |
| --- | --- | --- | --- |
| old | 35.29, 35.14 | 34.34, 34.41 | 54.34, 54.78 |
| r3 | 35.32, 35.34 | 34.22, 34.11 | 54.82, 54.31 |
| r4 | 30.79, 30.71 | 34.39, 34.44 | 54.39, 54.43 |
| r5 | 30.27, 30.26 | 34.38, 34.51 | 53.31, 54.26 |

The noise is 0.9%, the larger of r3's and old's C4 spreads.

- **r3 against old.** C1 +0.3%, C2 −0.6%, C4 +0.0%, all within D-085's
  1.10× and within noise.
  - Greedy replies are byte-identical between old and r3 in every cell
    and run.
  - Each arm repeats its own replies exactly between its two runs.
- **Deeper drafts do not pay.** C1 drops 12.7% at r4 (30.75) and 14.0% at
  r5 (30.27), outside 1.10× of main. S1 saw the same informational numbers
  (35.4 / 30.8 / 30.2).
  - The extra rows are accepted rarely: across the C1 runs, 167 and 172
    drafts were accepted against 164, for 348 and 410 drafted against 270.
  - C2 and C4 decode plain and are unchanged.
  - r4's and r5's C1 replies differ from r3's: the wider verify changes
    reduction order. Each depth repeats its own replies exactly, and
    neither depth is a default.

So DSpark's default stays at 3.
