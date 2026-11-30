<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SpeedPolicy-1 speed gate (m35-speedpolicy)

Prereg: prereg.json (bounds unchanged). Rerun on the current binary: one spark-native llmp-runtime per host, built from the
same worktree source. Hosts: spark-b (qwen38, gemma31) and spark (llama32, deepseek, gemma3), `spark-job --gpu` jobs, 3 blocks per arm, arm order rotated
(ABC, BCA, CAB), greedy plus `--sample 1` cells for gemma3, gemma31, llama32. Raw outputs: ~/scratch/spg-out and spark ~/scratch/spg-x
on each host (removed at cleanup); steps and templates were generated per arm from tools/speed_gate.py's
family config. Arms: auto / spec (wave_form speculative) / plain (deepseek, qwen38 wave_form plain) or off (history_rows 0);
the qwen38 and deepseek C1-only nospec arm (speculation = false) gives 27.3 and 22.0 tok/s. Medians of decode_tok_s,
[min, max] over 3 runs, median prefill_s.

History: the first rerun (spark-b, before the bound-replacement and 1/32 fixes) failed qwen38 C1 (auto 46.7 vs spec 49.2)
and C4 (auto 65.7 [64.2, 82.0] vs spec 82.1: a SettleWave bound 2.54 vs measured 1.86 held all service); both fixed, now
49.4 vs 49.4 and 82.5 vs 83.2. Extra blocks 4-6 (spark ~/scratch/spg-x): llama32 sampled C2/C4 (prereg: noise > 3% -> 3 more
blocks), shown as blocks 1-3, 4-6 and the pooled 6 runs; deepseek C4 with a calibration in force (arm autocal, a fixed data_dir
primed by one run, so a second service; plain and spec are first-service and independent of calibration). Baseline for
qwen38/deepseek C1 is nospec (and spec); elsewhere plain/off.

| model-mode | cell | arms (median [min, max], pf) | spec/base | auto/best | verdict |
|---|---|---|---|---|---|
| deepseek-greedy | C1 | auto 35.3 [35.3, 35.3] pf 8.92s; nospec 22.0 [21.4, 22.1] pf 9.32s; plain 35.5 [35.3, 35.5] pf 8.91s; spec 35.2 [35.1, 35.3] pf 8.91s | 1.601 | 1.002 | PASS |
| deepseek-greedy | C2 | auto 51.2 [51.1, 51.5] pf 18.85s; plain 34.7 [34.6, 34.8] pf 18.83s; spec 51.2 [51.1, 51.4] pf 18.84s | 1.476 | 1.000 | PASS |
| deepseek-greedy | C4 | auto 51.1 [51.0, 51.2] pf 37.36s; plain 51.9 [51.8, 52.3] pf 37.40s; spec 51.7 [51.5, 52.0] pf 37.39s | 0.996 | 0.984 | FAIL |
| deepseek-greedy (calibration in force, blocks 4-6) | C4 | autocal 50.5 [50.3, 50.6] pf 35.01s; plain 51.9 [51.7, 52.1] pf 35.09s; spec 52.9 [52.3, 52.9] pf 35.00s | 1.018 | 0.956 | FAIL |
| gemma3-greedy | C1 | auto 137.4 [136.9, 137.4] pf 0.71s; off 78.3 [78.3, 78.5] pf 0.71s; spec 136.6 [136.6, 137.0] pf 0.71s | 1.743 | 1.006 | PASS |
| gemma3-greedy | C2 | auto 165.7 [164.5, 166.5] pf 1.19s; off 141.4 [140.0, 141.7] pf 1.17s; spec 164.5 [163.4, 167.3] pf 1.20s | 1.163 | 1.008 | PASS |
| gemma3-greedy | C4 | auto 281.7 [281.4, 289.3] pf 2.36s; off 200.0 [198.9, 200.9] pf 2.34s; spec 279.9 [278.8, 287.9] pf 2.36s | 1.399 | 1.006 | PASS |
| gemma3-sampled | C1 | auto 123.9 [123.1, 124.3] pf 0.71s; off 77.3 [77.0, 77.5] pf 0.71s; spec 123.0 [122.7, 123.7] pf 0.71s | 1.592 | 1.007 | PASS |
| gemma3-sampled | C2 | auto 160.8 [153.8, 168.6] pf 1.22s; off 138.8 [138.7, 139.5] pf 1.21s; spec 164.1 [153.6, 166.1] pf 1.22s | 1.182 | 0.980 | PASS |
| gemma3-sampled | C4 | auto 217.6 [214.7, 219.0] pf 2.41s; off 197.2 [196.2, 197.2] pf 2.41s; spec 210.8 [209.2, 212.9] pf 2.42s | 1.069 | 1.032 | PASS |
| gemma31-greedy | C1 | auto 63.3 [63.1, 63.3] pf 8.54s; off 10.5 [10.4, 10.5] pf 8.52s; spec 63.2 [63.1, 63.3] pf 8.51s | 6.043 | 1.001 | PASS |
| gemma31-greedy | C2 | auto 93.2 [92.8, 95.3] pf 19.48s; off 18.6 [18.5, 18.6] pf 19.58s; spec 95.1 [93.9, 95.2] pf 19.58s | 5.121 | 0.980 | PASS |
| gemma31-greedy | C4 | auto 156.4 [154.8, 156.5] pf 38.59s; off 21.8 [21.7, 21.9] pf 38.47s; spec 156.1 [155.9, 156.5] pf 38.66s | 7.173 | 1.002 | PASS |
| gemma31-sampled | C1 | auto 28.7 [28.7, 28.8] pf 8.50s; off 10.4 [10.4, 10.4] pf 8.50s; spec 28.7 [28.7, 28.8] pf 8.50s | 2.774 | 0.999 | PASS |
| gemma31-sampled | C2 | auto 93.8 [92.0, 94.4] pf 19.62s; off 18.4 [18.4, 18.5] pf 19.56s; spec 92.8 [92.5, 94.4] pf 19.56s | 5.033 | 1.011 | PASS |
| gemma31-sampled | C4 | auto 154.8 [154.2, 154.8] pf 38.68s; off 21.7 [21.6, 21.9] pf 38.50s; spec 154.0 [153.5, 154.4] pf 38.57s | 7.097 | 1.005 | PASS |
| llama32-greedy | C1 | auto 306.5 [300.7, 309.6] pf 0.38s; off 144.5 [144.1, 145.6] pf 0.39s; spec 307.3 [306.0, 312.5] pf 0.38s | 2.127 | 0.997 | PASS |
| llama32-greedy | C2 | auto 237.2 [236.0, 240.1] pf 0.82s; off 238.0 [235.5, 240.9] pf 0.82s; spec 239.2 [231.3, 242.0] pf 0.82s | 1.005 | 0.992 | PASS |
| llama32-greedy | C4 | auto 729.3 [720.1, 741.0] pf 1.74s; off 357.4 [354.9, 357.9] pf 1.77s; spec 708.3 [702.0, 728.7] pf 1.75s | 1.982 | 1.030 | PASS |
| llama32-sampled | C1 | auto 157.9 [156.3, 158.9] pf 0.40s; off 141.7 [141.5, 141.9] pf 0.38s; spec 158.7 [156.3, 159.3] pf 0.38s | 1.120 | 0.995 | PASS |
| llama32-sampled | C2 blocks 1-3 | auto 283.2 [282.5, 288.3] pf 0.82s; off 233.0 [232.1, 233.1] pf 0.81s; spec 297.4 [284.4, 298.0] pf 0.81s | 1.276 | 0.952 | FAIL |
| llama32-sampled | C2 blocks 4-6 | auto 287.4 [280.3, 299.2] pf 0.80s; off 229.4 [228.5, 232.6] pf 0.80s; spec 293.6 [291.5, 293.8] pf 0.79s | 1.280 | 0.979 | PASS |
| llama32-sampled | C2 pooled 6 | auto 285.3 [280.3, 299.2] pf 0.81s; off 232.4 [228.5, 233.1] pf 0.80s; spec 293.7 [284.4, 298.0] pf 0.80s | 1.264 | 0.971 | PASS |
| llama32-sampled | C4 blocks 1-3 | auto 423.0 [407.2, 442.2] pf 1.80s; off 351.7 [349.3, 353.1] pf 1.74s; spec 437.5 [419.0, 442.0] pf 1.72s | 1.244 | 0.967 | FAIL |
| llama32-sampled | C4 blocks 4-6 | auto 393.9 [392.2, 409.4] pf 1.68s; off 355.9 [352.5, 356.5] pf 1.67s; spec 402.5 [399.3, 409.8] pf 1.66s | 1.131 | 0.979 | PASS |
| llama32-sampled | C4 pooled 6 | auto 408.3 [392.2, 442.2] pf 1.74s; off 352.8 [349.3, 356.5] pf 1.70s; spec 414.4 [399.3, 442.0] pf 1.69s | 1.175 | 0.985 | PASS |
| qwen38-greedy | C1 | auto 49.4 [49.3, 49.6] pf 3.27s; nospec 27.3 [27.1, 27.3] pf 3.53s; plain 49.0 [48.8, 49.0] pf 3.30s; spec 49.4 [49.2, 49.5] pf 3.27s | 1.813 | 1.000 | PASS |
| qwen38-greedy | C2 | auto 71.4 [71.3, 71.7] pf 6.87s; plain 43.1 [43.0, 43.2] pf 6.83s; spec 72.0 [71.6, 72.1] pf 6.87s | 1.668 | 0.992 | PASS |
| qwen38-greedy | C4 | auto 82.5 [81.7, 84.4] pf 14.30s; plain 64.0 [63.9, 64.0] pf 14.26s; spec 83.2 [82.4, 83.7] pf 14.29s | 1.301 | 0.992 | PASS |

## Verdict (first gate; superseded: the slice passes at re-gate r9 below)
- Not all pass. Failure: deepseek-greedy C4 (the only cell failing on its pooled data).
  - First service: auto 51.1 [51.0, 51.2] vs plain 51.9 [51.8, 52.3] (0.984 of best, range wholly below plain's); spec 51.7 [51.5, 52.0].
  - Second service, calibration in force (blocks 4-6): autocal 50.5 [50.3, 50.6] vs plain 51.9 [51.7, 52.1], spec 52.9 [52.3, 52.9]
    (spec/plain 1.018, ranges disjoint; below the 1.05 line, the measured width-4 costs are 3.007 spec vs plain-form kept
    ~3.16-3.40). auto/best 0.956 FAIL. Auto mixes forms at width 4 (runtime.log waves: 36 speculative and 128 plain waves in each
    of 3 runs), paying the drafter's catch-up on each switch, so it is slower than either pure form: a policy bug, fix and rerun.
- Noise: llama32 sampled C2 (auto/best 0.952 blocks 1-3, 0.979 blocks 4-6, 0.971 pooled) and C4 (0.967, 0.979, 0.985) were
  below 0.97 in blocks 1-3 only; the 3 extra blocks and the pooled 6-run medians pass (ranges overlap spec's), and auto keeps speculating
  where it wins (spec/off 1.26 and 1.18 pooled). Per the decision tree: a tie, pass.
- Marginal passes (0.97-0.98): gemma3 sampled C2 0.980 (ranges overlap, spec 153.6-166.1), gemma31 greedy C2 0.980 (92.8-95.3 vs spec 93.9-95.2).
- Fixed since the older binary: qwen38 C1 (0.952 -> 1.000), gemma31 C4 greedy and sampled (0.942/0.920 -> 1.002/1.005);
  llama32 greedy C2 is now a tie (auto 237.2, off 238.0, spec 239.2).
- The older binary's per-host numbers are replaced in full; only the History line above is kept.

## Re-gate r3 (2026-11-16, prereg addendum_switch_cost; spark sp-gate-r3)
- deepseek-greedy C1 auto 35.0 [35.0,35.1] / plain 35.1 / spec 35.1 PASS; C2 auto 50.5 [50.3,50.8] / spec 50.7 [50.6,50.8] PASS.
- deepseek-greedy C4: auto 51.2 [50.9,51.4], autocal 50.7 [50.6,50.8], plain 51.9 [51.7,52.1] (n6), spec 52.4 [51.9,52.7] (n6):
  FAIL (auto ranges wholly below plain's; spec/plain 1.010, not a win). The switching fix holds (one switch per run at width 4);
  the replies' final wave ran as a width-4 probe (0.62 s with a new graph), and autocal's recorded cost 3.026 under-states its
  in-service 3.2-3.4. Next: addendum_last_wave.
- gemma3-sampled C2 auto 173.9 [168.6,175.7] vs spec 187.1 [174.2,188.5] (0.929, ranges overlap, spec spread 8%); C4 auto 209.1
  [207.5,215.1] vs spec 213.2 [210.4,214.5] (0.981) PASS. llama32-sampled C2 263.1 vs spec 263.6 (0.998), C4 379.2 vs 378.3 PASS.

## Re-gate r4 (2026-11-16, prereg addendum_last_wave; spark sp-gate-r4)
- deepseek-greedy C4: auto 49.6 [49.4,49.7], autocal 50.6 [50.5,50.6], plain 51.8 [51.6,52.6] (n6), spec 52.6 [52.4,52.9] (n6): FAIL.
  Auto ran 25-31 speculative and 150-165 plain waves at width 4; its timed speculative waves average 0.236 s against plain 0.0712 s
  (3.31 plain waves) while the cost in force is 3.047, so the cost under-states the in-service cost by about 8% and the policy
  speculates where spec/plain is 1.016. Open: the cost-estimate branch of addendum_last_wave's tree.

## Re-gate r6 (2026-11-16, prereg addendum_r6; spark sp-gate-r6, diagnostic sp-diag6c)
- Diagnostic: auto's plain waves cost what forced plain's do (width-4 steady median 0.0779-0.0785 s vs 0.0781-0.0783 s).
  The loss was a calibration write on the serving thread (20-27 ms, 3-4 a pass) and uncharged probe pairs that build new
  graphs (0.62 s + 0.28 s for 23 tokens, about 0.45 s of plain), plus a probe on the replies' last steps. Fixed per addendum_r6.
- deepseek-greedy C1 auto 35.1 [35.0,35.1] / plain 35.2 / spec 35.1 (C1's plain arm speculates too: wave_form forces widths
  of two or more), tie; C2 auto 50.7 [50.6,51.0] / spec 50.7 / plain 34.4 PASS; C4 first service auto 51.8 [51.6,51.9] /
  plain 51.8 [51.6,52.3] / spec 51.9 [51.9,52.1] PASS (was 49.8).
- deepseek-greedy C4 calibration in force: autocal 49.6 [49.5,50.9] FAIL. No writes during turns now; the measured pass
  runs one probe pair at the pass's new context (0.624 s + 0.277 s, 26 tokens; charge then 2.48, interval 498), about 4%
  of a 10 s window. The record carries no probe charge, so a calibrated service starts uncharged (interval 64-128).
- gemma3-sampled C2 auto 171.8 [171.7,184.3] / spec 172.4 [169.9,176.0] / off 136.1 PASS.

## Re-gates r7-r8 (2026-11-16, prereg addendum_r7/r8; spark sp-gate-r7/r8)
- r8 (decode_tok_s; wall_tok_s in brackets is information): deepseek-greedy C4 calibration in force autocal 49.3 [49.2,49.7]
  vs plain 52.2, spec 52.7: FAIL (0.935). First service C4 auto 49.6 vs 51.5 (0.963), gemma3-sampled C2 auto 186.0 vs spec 196.8
  (0.945); the rest pass. Per wave: six draft-verify waves at each calibrated start, a probe that took speculation up on one
  high wave ran eight waves at a true ratio near 1.02, one probe at a shape without graphs ("run anyway", 0.653 s), and tails
  put out of step by speculation.

## Re-gate r9 (2026-11-16, prereg addendum_r9; spark sp-gate-r9) - PASS
One spark-native binary (main c70f41a9 + slice), trace on in every arm; decode_tok_s median [range] / wall_tok_s median.
| cell | auto | spec | plain/off | auto / best |
| --- | --- | --- | --- | --- |
| deepseek-greedy C4, calibration in force (3 blocks) | 52.4 [52.3,52.5] / 11.4 | 52.9 [52.6,53.1] / 11.3 | 52.4 [51.4,52.5] / 11.4 | 0.991 (wall 1.00) |
| deepseek-greedy C2 first service | 44.2 / 10.9 | 44.6 / 10.9 | 35.3 / 10.3 | 0.991 (wall 1.00) |
| deepseek-greedy C4 first service | 51.7 / 10.5 | 51.6 / 10.4 | 51.7 / 10.5 | 1.000 (wall 1.00) |
| gemma3-sampled C2 | 194.3 / 96.6 | 195.2 / 95.8 | 145.4 / 87.5 | 0.995 (wall 1.01) |
| gemma3-sampled C4 | 227.6 / 104.3 | 222.9 / 103.1 | 205.9 / 106.6 | 1.021 (wall 0.98) |
| llama32-sampled C2 | 279.2 / 144.0 | 279.5 / 143.4 | 250.5 / 141.9 | 0.999 (wall 1.00) |
| llama32-sampled C4 | 427.4 / 163.8 | 404.2 / 161.0 | 386.1 / 172.3 | 1.057 (wall 0.951) |
- Every cell passes the prereg metric (decode_tok_s, auto >= 0.97 x best). The owner's wall_tok_s fallback (prereg
  addendum_r9.owner_amendment) was not needed. On wall_tok_s, llama32-sampled C4 is 0.951 of off (it was 0.929 in r8):
  whole-run time includes prefill and history work the policy does not choose (plan.md follow-ups).
- DeepSeek C4 autocal ran plain from its first wave (recorded wave_kept 3.1 against cost 3.07: a near tie, probe interval
  609 > the 254 width-4 waves of a run, so no probe ran); its priming service ran 23 draft-verify waves before deciding.
- After the gate, the review found that a width started plain from its record knew no shape with draft-verify graphs, so
  its probes could never run; fixed (a width that knows none probes at its first due wave). The gate's runs never reached a
  probe at width 4 (above), so the fix does not change them.

## Startup calibration cost (first warm-up pass seconds, auto vs spec, mean of 3)
llama32 5.1 vs 5.0 (greedy), 6.1 vs 6.0 (sampled); gemma3 8.9 vs 8.9, 9.7 vs 9.6; gemma31 81.4 vs 81.1, 83.6 vs 82.6;
deepseek 92.9 vs 93.3; qwen38 58.7 vs 42.9 (the first auto run alone took 90.0 s, the other two 43.1 and 43.0, as in the older
run; without it auto equals spec). Calibration is therefore within about 1 s of spec except that qwen38 first-run outlier. Per-run
detail: warm.txt.
