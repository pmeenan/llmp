<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# What per-width verify graphs cost today (M3.5 slice S1b-2m, 2026-11-13)

**Question.** Is it worth keying verify graphs by total rows (S1b-2a/b/c,
about six kernel kinds in segment-table form) before S1b-3? The rules
and the decision tree are in [prereg.json](prereg.json) (SHA-256
`c6e423ed…`, printed by the job).

**How it was measured.**

- **Build.** Main `13d714f6` plus a diagnostic in
  `ModelRunner::report_json`:
  - capture totals;
  - by stage and phase: the plans and graphs held, the distinct row
    compositions among them, the keys left if segment rows were keyed by
    their totals, the measured device bytes held and the capture seconds
    held.
- **Job.** `s1b2m-gpu` on spark-b, spark-native.
- **Runs.** `speed_gate.py run`, each family's default configuration,
  one run per cell. The numbers come from each runtime's
  `serving final` report.
- **Denominator.** Decode wall is the sum over passes, warm-up included,
  of the last reply's end minus the first token.

## Results

No reclaimed plans or graphs, no dropped graphs and no capture refusals
appeared in any run.

| Run | Verify plans / graphs | Row compositions / keys by total rows | Verify graphs held | Verify capture | Share of decode wall | All captures |
| --- | --- | --- | --- | --- | --- | --- |
| DSpark C1 | 2 / 2 | 1 / 2 | 35.7 MiB | 0.057 s | 0.86% | 0.059 s, 36 MiB |
| DSpark C2 | 2 / 0 | 1 / 2 | 0 | 0 | 0 | 0.100 s, 85 MiB (decode) |
| DSpark C4 | 2 / 0 | 1 / 1 | 0 | 0 | 0 | 0.139 s, 99 MiB (decode) |
| Qwen3.8 MTP C1 | 12 / 3 | 4 / 12 | 36.6 MiB | 0.041 s | 0.56% | 0.594 s, 77 MiB |
| Qwen3.8 MTP C2 | 21 / 5 | 8 / 21 | 76.7 MiB | 0.088 s | 0.41% | 1.270 s, 176 MiB |
| Qwen3.8 MTP C4 | 39 / 7 | 12 / 39 | 101.3 MiB | 0.131 s | 0.26% | 2.907 s, 321 MiB |

- **DSpark at C2 and C4 runs no captured verify.** Its adaptive wave form
  decodes plain there, so those cells capture only decode graphs.
- **Keying by total rows would not remove a verify plan today.** Every
  phase has as many keys by total rows as it has plans. The plans differ
  in their read classes, slot assignments and positions, not in
  per-request widths: joined waves share one depth
  (`shared_wave_depth`), and DSpark's budget is off.
- **Prefill captures dominate the capture time.** Qwen3.8 C4 spends
  2.75 s capturing prefill graphs (206 MiB), 5.4% of its decode wall and
  4.1% of its cell wall. That is outside this question. It is a lead for
  the prefill-graph work, not for S1b-2.

## Verdict: S1b-3 next, S1b-2a/b/c not built now

No branch of the tree that builds S1b-2a is met:

- Verify capture is at most 0.86% of decode wall (threshold 2%).
- Verify graphs at C4 hold at most 101 MiB (threshold 1 GiB).
- No pressure event occurred.

Per-width shapes only appear once per-request widths do. The DSpark
confidence screen saw them: 160 plans and 66 graphs against 65 and 22,
3.6 GB. So S1b-3, with its budgeted waves, re-measures these counters,
and S1b-2a/b/c wait on that result.

**Kept for that re-measure:** the diagnostic counters in `report_json`.

- The per-phase `captured` and `capture_seconds` read 0 in these runs.
  They were attributed on the run counter, which `Count` moves only after
  the capture site.
- The fix, which attributes on each capture site's recordings (`GraphStats::recordings`), is in
  the tree but is not yet run on a GPU.
- The table's capture seconds are the per-phase seconds held (exact here,
  since nothing was reclaimed or dropped).
