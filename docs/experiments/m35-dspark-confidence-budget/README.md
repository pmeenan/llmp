<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DSpark confidence calibration screen

**Result:** calibrated; confidence-budgeted verification built and **not
adopted** (it measured slower). Defaults are unchanged.

The plan item "Drafter confidence calibration screen" (docs/plan.md, owner
2026-10-20): does DSpark's trained confidence head (`conf_proj`) predict
which of its drafts DeepSeek V4 Flash accepts, well enough to budget verify
rows by it? If it does, confidence-budgeted verification follows; if not,
the negative result is recorded and nothing is adopted.

## What runs

- **Models.** Target DeepSeek V4 Flash 0731 v1 `01a5e5ba…`
  (`unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93`, UD-Q2_K_XL) with DSpark
  v1 `e14bf29f…` (`dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf`, same
  repository and revision), the published pair (`v1-ids.json` `deepseek`,
  `dspark`). That GGUF carries `conf_proj.weight` `[4352, 1]` (stage width
  4096 + Markov rank 256). The antirez `DeepSeek-V4-Flash-DSpark-support-0731.gguf`
  (`antirez/deepseek-v4-gguf@f71f23d5`) is a different layout
  (`general.architecture = deepseek4-dspark`, `mtp.N.*` tensors with a
  confidence head per stage, `mtp.N.confidence_head.proj.weight`) that no
  llmpalooza mapping imports, so it is not part of this screen.
- **Confidence on the device.** Admission enables the composed DSpark head's
  `confidence` parameter when the drafter artifact holds `conf_proj.weight`
  (`runtime/component_admission.cc`, `spec::ConfigureComposedConfidenceHead`).
  The Markov head (`components/blocks.cc`, `Markov`) then computes, for each
  draft row i, `c_i = sigmoid(conf_proj · [h_i; w1[prev_i]])` with `h_i`
  the pre-norm stream sum carried from the final norm and `prev_i` the
  previous row's draft token (the anchor for row 0), as one F32 per row
  after the row's device token. The serving policy reads them with the
  tokens (`runtime/llm_execution.cc`, `Llm::Policy` propose).
- **Recording.** With `LLMP_DIAGNOSTIC_DRAFT_CALIBRATION=DIR`, the service
  appends one JSON line per judged verify to
  `DIR/<model>.draft-calibration.jsonl`: slot, wave width, position, the
  confidences of the judged draft rows and how many of them the target
  accepted (`execution::DraftCalibrationRecord`, `DraftCalibrationLog`). No
  token or text is written. It is a diagnostic, absent from configuration.
- **Prompts.** The `--check greedy` set: the fixed prompts' `decode` and
  `chat` entries (docs/experiments/fast-swap/prompts.json, eight prompts),
  and four agentic transcripts (`agentic_prompts.json` here; the source text they quote spells its license tags' hyphen as the JSON escape `\u002d`, so REUSE and the header check do not read them as the file's own tags, with the parsed prompts unchanged: tool-using
  coding-agent conversations built from this repository's own sources at
  `096601da`, 6.5K–10K characters each). Greedy (`temperature = 0`), C1 one
  request at a time and C4 four together, every wave speculative
  (`wave_form = "speculative"`), so C4 drafts too.
- **Script.** `calibrate.py run` starts the runtime and drives the cells;
  `calibrate.py analyze` computes the result below. Raw records and
  runtime logs stay outside the repository; `results.json` is the
  aggregate.

## The bound (fixed before the first run)

> Note (S1 review): `ChooseConfidenceVerifyRows` has since been removed; the text below is unchanged.

The reading the confidence budget uses (`AdmitDraftsByConfidence`,
`ChooseConfidenceVerifyRows`): row d's confidence `c_d` is the probability
that draft d is accepted given drafts 1..d−1 were, so `C_d = c_1 ⋯ c_d` is
the probability that rows 1..d are all accepted. Under greedy agreement
the outcome of every judged row is known: row d is accepted when the
verdict keeps at least d drafts.

- **Calibrated** means, in every cell (greedy C1, greedy C4, agentic C1,
  agentic C4): the cumulative reading's expected calibration error (ten
  equal-width buckets of `C_d`, weighted by rows, against "rows 1..d
  accepted", every judged row) is at most **0.05**, and at every depth with
  at least 100 rows `|mean C_d − realised rate|` is at most **0.05**.
- **Useful for budgeting** additionally needs discrimination: the AUROC of
  `c_d` against "row d accepted", over the rows reached (drafts 1..d−1
  accepted), at least **0.70** in every cell. A calibrated head that cannot
  tell good drafts from bad ones would only reproduce the counted
  acceptance profile.
- Also reported, not bound: mean |confidence − outcome| and Brier score of
  both readings, the conditional reading's ECE and per-depth means.

Only if both hold does confidence-budgeted verification get built here, and
it is adopted only on measured C1/C2/C4 decode gains (D-085: more than the
noise of a few repeats, matched runs on one Spark).

## Calibration result: calibrated

Runs `f-greedy` and `f-agentic` (spark-b, GB10, 2026-11-03; jobs
`s1-cal-final-greedy`, `s1-cal-final-agentic`; the final S1 tree's
`spark-native` build, `llmp-runtime` SHA-256 `f0337868…b4c2eb2`; the
default `draft_rows = 3`; every cell after a warm-up of each width). Each
job's first step printed the SHA-256 of `calibrate.py` (`bdc288a1…99c6741`,
the script that analyzed them, unchanged since), of this README
(`45ee37b7…`, before these results were written) and of its section "The
bound" (`8f002540…`). Aggregate: `results.json` (`calibration`).

Provenance of the bound: the bound text above and `BOUND` in
`calibrate.py` were written before the first run (`s1-cal-greedy`, 21:36),
but the files were edited afterwards (other subcommands, and the verdict's
restriction to the C1/C4 cells when a C2 cell was added), so the order
cannot be proven from the files alone. The numbers did not move: the
earlier runs on older builds of the same slice (`s1-cal-greedy`,
`s1-cal-agentic` without warm-up; `s1-cal-r3` with it) gave the same verify
counts and the same metrics in every cell as these final-binary runs;
greedy decoding repeats exactly.

| Cell | Verifies | Rows | ECE (C) | mean \|C − a\| | Brier | mean C / realised | ECE (c) | AUROC (c) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| greedy C1 | 569 | 1703 | 0.0493 | 0.282 | 0.141 | 0.635 / 0.594 | 0.038 | 0.857 | calibrated, useful |
| greedy C4 | 554 | 1660 | 0.0255 | 0.272 | 0.133 | 0.648 / 0.635 | 0.028 | 0.862 | calibrated, useful |
| agentic C1 | 388 | 1161 | 0.0233 | 0.247 | 0.121 | 0.706 / 0.715 | 0.018 | 0.863 | calibrated, useful |
| agentic C4 | 379 | 1135 | 0.0227 | 0.236 | 0.112 | 0.726 / 0.738 | 0.022 | 0.880 | calibrated, useful |
| pooled | 1890 | 5659 | 0.0195 | 0.263 | 0.129 | 0.672 / 0.660 | 0.020 | 0.866 | |

A greedy C2 cell (not bound; `s1-cal-r3` only, an older build) gave ECE
0.0271 and AUROC 0.852.

Per depth (cumulative `C_d` against rows 1..d accepted; every depth has
more than 100 rows in every cell):

| Cell | d = 1 | d = 2 | d = 3 |
| --- | --- | --- | --- |
| greedy C1 | 0.825 / 0.777 | 0.625 / 0.585 | 0.453 / 0.420 |
| greedy C4 | 0.833 / 0.818 | 0.639 / 0.621 | 0.470 / 0.466 |
| agentic C1 | 0.875 / 0.881 | 0.702 / 0.716 | 0.540 / 0.547 |
| agentic C4 | 0.887 / 0.894 | 0.725 / 0.728 | 0.567 / 0.593 |

Pooled cumulative buckets (rows: mean C / realised): [0, 0.1) 170:
0.067 / 0.035; [0.1, 0.2) 358: 0.153 / 0.120; [0.2, 0.3) 345: 0.251 /
0.214; [0.3, 0.4) 377: 0.352 / 0.337; [0.4, 0.5) 454: 0.449 / 0.412;
[0.5, 0.6) 451: 0.549 / 0.519; [0.6, 0.7) 519: 0.652 / 0.642; [0.7, 0.8)
533: 0.747 / 0.719; [0.8, 0.9) 588: 0.849 / 0.886; [0.9, 1] 1864: 0.981
/ 0.980.

Every bound cell passes both parts of the bound. The head is slightly
over-confident on the short greedy prompts at C1 (its ECE, 0.0493, is
just inside 0.05, a margin of 0.0007; its depth-1 error 0.048), and well calibrated on the
agentic transcripts. It discriminates: AUROC 0.85–0.88 for a single row,
0.87–0.90 for the cumulative reading. The mean |confidence − outcome|
(0.24–0.28) is the irreducible part of predicting a 0/1 outcome, not a
calibration error. The C1 and C4 rates differ because joined waves
change bits (and so trajectories), not because the head does.

Caveat: a reply's last verify can end on an accepted stop token, which
the verdict counts as its bonus token rather than an accepted draft; that
undercounts at most one row a request (8 + 4 of the 5,659 rows here).

## Confidence-budgeted verification

Built because the head is calibrated and useful (above).

- **Where.** The orchestrator's joined-wave admission
  (`engine/decoding.h` `DecodingPolicy::admit`): after every drafter ran
  and before the wave's one verify, the policy may verify only a prefix of
  each unit's proposals. A unit cut this way teaches no adaptive depth.
  The serving adapter's admission (`runtime/llm_execution.cc`,
  `Llm::Policy`) takes each slot's per-row confidences and calls
  `execution::ChooseWaveConfidenceBudgets`: rows in descending cumulative
  confidence across slots, each slot a prefix (a draft is admitted on the
  confidences up to it, so sampled drafts stay unbiased), keeping the row
  count with the most expected tokens per wave cost. Without costs it
  keeps what `min_draft_confidence` admits (the causal threshold, as
  before). The earlier propose-time trimming, with its unmeasured cost
  curve (`1 + 0.05 · i · (depth_cost_ratio − 1)`) and fixed 0.25 blend with
  the acceptance profile, is removed.
- **Costs.** By wave width, a wave's time by the draft rows it verifies
  in all, from the calibration records' consecutive same-slot waves
  (`calibrate.py costs`: the median gap between their verdicts), linear
  between measured row counts (`execution::BudgetCostsByTotalRows`). No
  schedule reads a clock: the table is measured once and handed to the
  runtime (for this screen, `LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET=
  "W:R=ms,...;..."`, a diagnostic).
- **Depth.** `draft_rows` above 3 does not start at four request slots:
  the four slots' five-row verify exceeds the backend's fixed 4 MiB
  per-lane scratch (`runtime/component_build.cc` `kLaneScratchBytes`;
  "the step exceeds its declared per-lane scratch capacity", runs
  `r4-greedy` and `r5-greedy`). The budget therefore runs at the default
  depth 3; deeper blocks wait on lane scratch sized from the measured
  steps.

### What the screen showed before the A/B

- **Verify rows cost.** Waves that verify fewer of a three-row DSpark
  block (run `b1-*`, `calibrate.py costs` over `r3-*` and `b1-*`): one
  request 64.95 / 72.67 / 80.84 ms for 1 / 2 / 3 verified drafts (1,790
  full waves); two requests 97.77 / 106.14 / 114.12 / 122.98 ms for 3–6
  drafts in all. A verified draft row costs about 8 ms at C1, a tenth of
  the wave.
- **First candidate (every width budgeted, `s1-budget-it1b`).** Its first
  cost table came from uniform waves of 1-, 2- and 3-row blocks
  (`r1`–`r3`), which also pay a smaller draft, so it trimmed too much at
  C4. Against `r3` on the same prompts: C1 cell 49.5 s against 50.8 s,
  C2 43.4 s against 40.9 s, C4 52.8 s against 38.6 s (greedy), agentic C4
  34.4 s against 25.9 s. Per-request widths multiply the verify's captured
  shapes: 160 plans and 66 graphs against 65 and 22 (graph memory 3.6 GB),
  each new shape a plan build and an eager run before its capture. One run
  each, a screen, not a measurement of the final policy.
- **Replay with the measured costs** (`calibrate.py simulate`, the `r3`
  records under `costs-it1`): budgeting each request would gain +2.9% /
  +4.5% / +0.1% (greedy C1 / C2 / C4) and +1.7% / +2.9% (agentic C1 /
  C4); one depth a wave (no new shapes past a width's depths) +2.9% /
  +2.5% / −0.1% and +1.7% / +1.1%. No measured cost exists for a cut wave
  of three or four requests (every such wave had a new shape), so the
  replay never cuts those.

So the per-request budget at two or more requests needs the verify graphs
the plan item names (keyed by total rows, per-request row counts and
offsets as device inputs), which is lowering work outside this slice; and
the expected gain at C1 is small. The A/B therefore measures the one
form that adds no shapes past a lone request's four: the budget at C1.

### The A/B (fixed before its first run)

- **Arms**, one `llmp-runtime` build, `tools/speed_gate.py run --family
  deepseek --cells 1,2,4` (8K-class prompts from the pinned corpus, 128
  greedy tokens, decode and wall rates by its own clock):
  - *old*: the default serving configuration (DeepSeek with DSpark,
    `speculation = true`, the adaptive wave form, context 262,144, chunk
    4,096, four request slots);
  - *new*: the same, with `LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET=
    "1:1=64.95,2=72.67,3=80.84"` (width 1 only; wider waves as *old*).
- **Blocks:** two, each old/new/new/old on spark-b.
- **Rule:** adopt the C1 budget only if `C1.decode_tok_s` of *new* over
  *old* (block means) exceeds 1 + noise, and `C2` and `C4` decode stay
  above 1 − noise, where noise is the largest relative difference between
  one block's two runs of the same arm (any arm, any of the three cells).
  Otherwise nothing is adopted.

### A/B result: not adopted

Jobs `s1-ab-b1a`, `s1-ab-b1b`, `s1-ab-b2a`, `s1-ab-b2b` (spark-b,
2026-11-03, runtime SHA-256 `b9c50bed…` for every run; the scheduler ran
block 2's first half before block 1's). That build predates the final
tree (`f0337868…`). Between them only these changed: the unused
`ChooseConfidenceVerifyRows` and `ConfidenceCalibration` were removed; the
plain orchestrator's policy drops `admit` (it never speculates); the
budget table's parser moved to `execution::ParseBudgetCostTable` and now
also refuses empty numbers and trailing separators (the A/B's table has
neither); and
comments and tests. Neither arm's executed path changed (the old arm's
admission returns at once with no costs and `min_draft_confidence` 0;
the new arm's costs and budget are the same code), so the verdict
stands; it was not re-run. Decode tokens a second, each run:

| Run | C1 | C2 | C4 |
| --- | ---: | ---: | ---: |
| b1 old | 36.35 | 46.87 | 64.82 |
| b1 new | 35.37 | 46.81 | 64.82 |
| b1 new | 35.40 | 46.64 | 64.77 |
| b1 old | 36.33 | 46.76 | 64.73 |
| b2 old | 35.87 | 45.63 | 63.30 |
| b2 new | 35.23 | 46.62 | 64.79 |
| b2 new | 35.29 | 46.91 | 64.87 |
| b2 old | 36.19 | 46.83 | 64.88 |

New over old (block means): C1 0.976, C2 1.005, C4 1.006; the rule's noise
is 2.6% (block 2's two old C2 runs). C1 decode is lower in every one of
the four pairs, by 2.4% on average, so the C1 budget does not exceed 1 +
noise and is not adopted; C2 and C4, where it does nothing, are unchanged.
Wall rates (prefill included): 0.997 / 1.008 / 1.002.

Why the replay's +2–3% did not appear: the costs came from the short
`--check greedy` prompts (under 400 positions), and the A/B decodes after
8K-class prompts, where a verify row's share of the wave differs; and a
cut verify gives up its rows' expected tokens whatever their cost. A
context-dependent cost table is possible, but at ±2% it would not clear
D-085's noise.

**What stays.** The instrument (the calibration record), the wave
admission (`DecodingPolicy::admit`, which now also carries
`min_draft_confidence`'s causal threshold) and the budget as a diagnostic
(`LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET`, off). Owed before a per-request
budget can pay at two or more requests: verify graphs keyed by total rows
with per-request row counts as device inputs (and the two-graph
draft/verify split and per-request acceptance profile the plan names);
deeper blocks need lane scratch sized from the measured steps.

