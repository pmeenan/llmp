<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XLEAK: composition dependence of a greedy owner's decode (M3.5, 2026-11-20)

**Status: not taken (owner ruling, 2026-11-20, option 1).** This is the record of a measured
cost; the fill below was never merged. It cost llama32 C2 decode 1.38x (wall 1.13x) in mixed
waves and did not close the case it was built for: the owner's divergence came from wave kind
(a peer that proposes turns the owner's plain step into a verify), which no fill changes. The
composition dependence is I2-class, not a leak ([RE-087](../../rough-edges.md)); the
`HistoryRowsGemmaGpu` test was scoped to a fixed wave kind and composition instead, and full
invariance stays plan.md's I2 per-alias batch-invariant mode, off by default. Kept from this
slice: `tools/speed_gate.py --sample-mix` (a mixed greedy and sampled wave). The text below is
as written during the slice; its "Fix", "shipped" and test names describe the withdrawn change.

A greedy owner's decode bits followed a sampled peer's content: plan forms are
keyed by the wave's total rows, and a device-verified sampled unit verified
`1 + k` rows with `k` following its content (plan.md I2 through composition,
no data leak; RE-087). `Llm::FillsVerifyFor` now also fills such a unit, and
the engine fills it when a greedy unit shares its wave (`greedy_peer`,
`src/engine/decoding.cc`). Pre-registration: [prereg.json](prereg.json).

## Speed gate (spark-b, `spark-job --gpu`, `speed_gate.py run --sample 1`, 3 runs per arm)

Old: refbuild of main `eb270379`; new: this tree; both spark-native. Slowdown =
new/old for `prefill_s`, old/new for rates (above 1 is slower). Completion tokens
are equal in every cell.

| Cell | Full fill (every sampled unit) | Fill beside a greedy unit (shipped) |
| --- | --- | --- |
| gemma26 C1/C2/C4 decode | 1.013 / **1.208** / 0.971 | 1.000 / 1.025 / 0.997 |
| gemma26 C1/C2/C4 wall | 1.005 / 1.039 / 0.996 | 0.992 / 1.007 / 0.992 |
| llama32 C1/C2/C4 decode | 0.993 / **1.160** / 0.905 | 1.009 / 1.033 / 1.010 |
| llama32 C1/C2/C4 wall | 0.989 / 0.972 / 0.966 | 1.016 / 1.017 / 1.015 |
| qwen25 C1/C2/C4 decode | 0.995 / 0.989 / **1.104** | 0.999 / 0.990 / 1.003 |
| qwen25 C1/C2/C4 wall | 1.001 / 0.969 / 0.996 | 1.003 / 0.995 / 1.009 |
| gemma3 C1/C2 decode | 0.999 / 1.041 | 1.002 / 0.989 |
| gemma3 C1/C2 wall | 0.999 / 1.030 | 1.002 / 1.006 |

Prefill_s is within 0.98-1.03 in every cell of both arms. The full fill pays
filler rows in all-sampled waves, where no greedy owner needs the invariance
(decode-window 1.10-1.21x, wall within 1.04x); filling only beside a greedy unit
keeps every cell within 1.034 of main. The all-sampled gate does not exercise a
mixed wave: that case's rows are `owners x width` by construction and its
invariance is `EngineLlmTest.DeviceSampledUnitBesideAGreedyOneIsFilledLikeIt`.
Not measured: llama32 at a 32,768 context (HDraft-b's rule 3 side; speed_gate's
8K-class prompts stay within 8,192 past positions).

## Mixed-wave cells (spark-b, `spark-job --gpu`, `--sample 1 --sample-mix --cells 2,4`)

The first gate never ran the fill (all requests sampled, so no greedy peer). This one
runs it: in each cell the odd-indexed request samples (temperature 1, seed 1 + prompt
index) and the others are greedy (C2 one of each, C4 two of each); `tools/speed_gate.py`
gained `--sample-mix` for it. Prereg addendum: [prereg.json](prereg.json) (`addendum_mixed_wave`,
written before the runs): no cell slower than 1.10x on the decode window; if that fails, judge
on wall throughput (AGENTS.md rule 11); if both fail, report. Old: refbuild of main
`eb270379` (`llmp-runtime` sha256 `feb1b85e63...`); new: this tree synced from the
worktree (diff sha256 `492cc82c...` at the sync, binary sha256 `ea3f02daaf84...`), both spark-native,
3 runs per arm ordered old,new,new,old,old,new after a priming run, one job a model, every
run's completion tokens as asked. Slowdown as above (above 1 is slower); ranges are min-max of 3.

| Cell | prefill_s | decode_tok_s | wall_tok_s |
| --- | --- | --- | --- |
| gemma26 C2 | 0.998 | 1.010 | 1.001 |
| gemma26 C4 | 1.001 | 1.001 | 1.014 |
| llama32 C2 | 1.013 | **1.380** (old 334.2 [321.7-343.2], new 242.2 [240.6-245.2]) | **1.129** (old 148.5 [146.4-150.4], new 131.5 [129.7-133.8]) |
| llama32 C4 | 0.997 | 0.960 | 0.978 |

**llama32 C2 fails the pre-registered bound on both the decode window (1.380x) and wall
throughput (1.129x), with disjoint ranges.** Per the addendum this is reported, not narrowed
further here: the fill's cost lands where a greedy unit and a sampled unit share a two-unit wave
(filler rows of the sampled peer; the Q8_0 llama32 is weight-bound per row so the extra rows
cost). gemma26 (MoE) and llama32 C4 are within the bound. The orchestrator rules on the
llama32 C2 cell.

## Deviations from the pre-registration

- The llama32 32,768-context cell (the `bit_ceil` side, three runs per arm of C1/C2/C4 at
  about 24K-token prompts) was not run: HDraft-b's transcripts and its long-prompt corpus
  setup are not reproducible here, and `speed_gate.py` has no such family. The beyond-8,192 side
  stays unmeasured, and the fill's `bit_ceil` path is unchanged by this fix.
- The runs were on spark-b (the refbuild of `eb270379` lives there), not spark.
- Provenance of the first gates' "new" binary: the full-fill arm and the beside-a-greedy arm
  (gate2) were built from this worktree on spark-b earlier on 2026-11-20 as `spark-native`
  `llmp-runtime`; the binaries' hashes and the raw run records are no longer on spark-b, so
  those tables rest on the recorded numbers only and the mixed-wave table above is the one with
  a recorded binary hash. That `decoding.cc` and `serving.h` were unchanged between the gate2
  build and this tree is not verified (the worktree is uncommitted).

## Correctness

main + fix: `HistoryRowsGemmaGpu` and `HistoryRowsGemmaPlainGpu` pass for gemma3,
gemma26 and gemma31; shared `-LE 'models|timing'` 5,138 of 5,138 passed. On the
XM2d tree (with or without the fix) `HistoryRowsGemmaGpu/gemma26` still fails in
its tokens-only mode: at identical composition (owner 8 rows at position 764, peer
8 rows at 209, traced) the owner's tokens differ with the peer's content. See
RE-087 and plan.md XLEAK.
