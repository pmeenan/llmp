<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gemma 4 prompts batch in prefill (M3.5 slice J2, 2026-11-06)

Before this slice, every rule in Gemma 4's `kPolicies`
(`src/spec/mappings/gemma4.cc`) set `prompts_alone`, a setting inherited
from M3's served recipe. As a result, Gemma 4 26B-A4B and 31B never
prefilled two prompts together, text or image. That is a batching gap
under AGENTS.md rule 11.

**Change.** The four envelope rules (context ≤ 4,096 with ≤ 2 slots, and
≤ 8,192 with ≤ 4 slots) no longer set `prompts_alone`, so prompt chunks
join in prefill. They set no `joined_prompt_rows`: the cap rule chose
unbounded on both models (below). The two rules outside the envelope keep
`owners_alone`, so each owner still steps alone there, as M3 served. The
envelope rules also enable a new opt-in planner option, `owner_solo_prompts`
(`src/planner/pattern.cc`). With it, two owners' joined prompt chunks keep
each owner's own attention instead of owner attention's two-owner prompt
form (see [the 31B C2 diagnosis](#the-31b-two-prompt-wave)). No per-model
code was added: the change is the mapping's policy data (D-107).

**Verdict.**
- Quality passes on both models, for text and image prompts, against
  llama.cpp and mtmd.
- The exact invariants pass:
  - every composition joined;
  - a joined composition reruns bit-equal;
  - no row depends on a peer's content at the peer's shape.
- Speed passes on 31B: prefill waves, the lone prompt and chat.
- On 26B-A4B, two registered cells miss: chat decode at C4 (0.917) and one
  end-to-end cell (L64 × C4, 1.060). Both run under the recipe's history-copy
  speculation, so they measure the continuation's content, not the join.
  With plain decode the join is neutral. The orchestrator accepted this as
  an exception on 2026-11-06 (see [Chat](#chat)).

**Pre-registration.**
- [prereg-j2.json](prereg-j2.json) (`c1aff62c…0b71`) was written before any
  run it governs.
- [prereg-j2-v2.json](prereg-j2-v2.json) re-registers the text quality rule
  and one image exact check. The orchestrator approved it on 2026-11-06,
  after the development run, and accepted v1's failure as an exception
  (see Quality).
- Every governed job prints both hashes first.

## The cap (prereg-j2.json cap_rule)

The cap jobs were `j2-cap2-gemma26` and `j2-cap2-gemma31`, on runtime
`80ab4e92…`. Each candidate was one runtime, run twice. Each ran J1b's
[prefill.py](../m35-j1b-qwen35-joined-quality/prefill.py) over L 64/256/1024
× C 2/4. The score is the geometric mean of the wave's time to first
token, using the median of the two runs per cell
([cap-gemma26.json](cap-gemma26.json), [cap-gemma31.json](cap-gemma31.json)).

| Model | Candidate (rows) | Geomean | / best |
| --- | --- | --- | --- |
| 26B-A4B (chunk 1,024) | unbounded (≤ 4,096) | 0.3110 s | 1.000 |
| | 2,048 | 0.3158 | 1.015 |
| | 1,024 | 0.3215 | 1.034 |
| 31B (chunk 256) | unbounded (≤ 1,024) | 1.0555 | 1.000 |
| | 512 | 1.0907 | 1.033 |

Under the 3% rule the choice is unbounded for both models. With K1's
column groups, no narrower step is faster. 4 × 1,024 IDs on 26B-A4B takes
1.018 s unbounded, against 1.106 s at a 1,024-row cap.

The first cap jobs, `j2-cap-gemma*`, named the v0 artifact IDs. They
refused at startup and measured nothing (an erratum, recorded in v2).

## Quality

### Text: joined prompts against llama.cpp

**The reference.**
- [`gemma4_joined_golden.sh`](../../../tools/reference/gemma4_joined_golden.sh)
  with [`.py`](../../../tools/reference/gemma4_joined_golden.py), jobs
  `j2-golden` (timed out at 31B n_ubatch 16) and `j2-golden2` (resumed).
- llama.cpp v0.6.0 in `llmp-llamacpp-reference:20261103`, on the two
  archived GGUFs, flash attention on.
- Documents A and B are 1,152 IDs each, from VQ's passage. Both models'
  tokenizers give the same IDs.
- n_ubatch 1 is the truth. n_ubatch 2, 4, 16, 64, 256, 512, 1,024 and
  2,048 are the reference's own spread on the batch axis.
- The golden is `tests/unit/data/gemma4/joined_rows.json` (`0c2d80af…3f06`).

**The spread is large on both models.**

| Model | mean \|ΔNLL\| | Hard argmax changes (80 rows) |
| --- | --- | --- |
| 26B-A4B | 0.58 to 0.83 nats | 7 to 15 |
| 31B (dense) | 0.54 to 0.84 nats | 2 to 12 |

That agrees with VQ (`m35-vq-verify-equivalence`).

**The test** is `Gemma4EnvelopeServingGpu.JoinedPromptsScoreWithinLlamaCppAndLeakNothing`
(`tests/unit/gemma4_serving_gpu_test.cc`), at context 8,192 with 4 slots
and the profile's chunk.
- It uses 40 positions p in each document.
- The last row of each prompt of p IDs is prefilled from an empty history,
  in four compositions:
  - alone;
  - beside one peer of its length (joined2);
  - beside another peer of other content;
  - beside three peers (joined4).

**v1 failed and was withdrawn** (development run `j2-dev1`; the same
numbers in `j2-q1`). Its absolute bound was each statistic's largest
value over the 8 geometries. The joined arms exceeded it on some
statistics, for example 26B joined2 p99 \|ΔNLL\| 6.44 against 4.83. The
solo arm, the status quo, also exceeded it on 26B: mean top-16 2.30
against 2.09, and p99 10.9 against 8.86. The bound could not separate a
joining defect from sampling noise on 80 rows.

**v2 rule, which passes** on the final tree (`j2-q2`): paired over the
same rows, joined minus solo ≤ the reference's envelope + 2σ of a
10,000-resample paired bootstrap. Each cell is the arm's value, with Δ
against solo ≤ its bound. It also passed before `owner_solo_prompts`
(`j2-q1`).

| Model | Arm | mean \|ΔNLL\| | p99 \|ΔNLL\| | mean top-16 | p99 top-16 | hard |
| --- | --- | --- | --- | --- | --- | --- |
| 26B-A4B | solo | 0.666 | 4.20 | 2.296 | 10.90 | 9 |
| | joined2 | 0.710 (+0.045 ≤ 0.990) | 3.71 (−0.49) | 2.494 (+0.20 ≤ 2.67) | 14.07 (+3.16 ≤ 18.5) | 15 (+6 ≤ 21.2) |
| | joined4 | 0.681 (+0.015 ≤ 1.026) | 3.20 (−1.00) | 2.199 (−0.10) | 9.68 (−1.22) | 14 (+5 ≤ 20.9) |
| 31B | solo | 0.736 | 8.10 | 1.707 | 8.32 | 5 |
| | joined2 | 0.782 (+0.046 ≤ 1.018) | 9.91 (+1.81 ≤ 12.7) | 2.235 (+0.53 ≤ 2.54) | 17.54 (+9.22 ≤ 23.8) | 15 (+10 ≤ 18.6) |
| | joined4 | 0.626 (−0.110) | 3.68 (−4.42) | 1.705 (−0.002) | 13.20 (+4.88 ≤ 19.9) | 5 (0 ≤ 17.0) |

**Exact checks**, both models, all 40 positions:
- every composition joined (unjoined 0);
- joined2 reruns bit-equal (unrepeated 0);
- A beside B is bit-equal to A beside other content (content-dependent 0).

This includes the 26B-A4B mixture: its rows do not depend on a peer's
routing.

### Text: short prompts (follow-up, 2026-11-07)

The gate above scores prompts of 96 to 1,149 IDs. After J2 landed,
`GemmaNativeV1ServingGpu.PublishedMatchesFrozenRowsStateAndSpillContinuation`
failed for Gemma26/31: its two 7-ID prompts now join into one 14-row step
on the 4,096/2 envelope rule, so its v1 frozen digests moved. That length
had no quality evidence, so the same rule was registered for short prompts
([prereg-j2-short.json](prereg-j2-short.json), `48883f7e…f474`) before the
reference or any native run it governs.

- **Reference** (job `j2fix-golden-short`, which hit its limit after 15 of
  18 runs, resumed by `j2fix-golden-short2`, both on `spark-b`):
  `gemma4_joined_golden.sh tokenize`, `run-short`, `summarize-short`.
  It uses the same image, GGUFs and geometries on the first 96 IDs of A and
  B. The documents are the same IDs as J2's golden. The output is
  `tests/unit/data/gemma4/joined_short_rows.json` (`252ad5c0…0b45`).
- **Rows**: positions 3 + 2 i (i = 0..39), so prompts of 3 to 81 IDs,
  including 7.
- **The reference's spread** is as large as on long prompts. Its bounds
  (worst geometry) on 26B-A4B are mean \|ΔNLL\| 0.759, p99 3.72, top-16
  mean 2.24, p99 6.39 and 14 hard rows; on 31B, 0.482, 2.52, 1.60, 7.09
  and 7.
- **The test** is
  `Gemma4EnvelopeServingGpu.JoinedShortPromptsScoreWithinLlamaCppAndLeakNothing`:
  the long gate's body over the short golden. It passes on both models
  (job `j2fix-qshort`, `spark-b`, worktree `m35/j2fix` on main `c207070d`).
  The long gate reran in the same job and passed with the numbers above.

| Model | Arm | mean \|ΔNLL\| | p99 \|ΔNLL\| | mean top-16 | p99 top-16 | hard |
| --- | --- | --- | --- | --- | --- | --- |
| 26B-A4B | solo | 0.527 | 2.75 | 1.834 | 5.57 | 9 |
| | joined2 | 0.683 (+0.155 ≤ 0.912) | 3.18 (+0.43 ≤ 5.21) | 1.980 (+0.15 ≤ 2.45) | 5.49 (−0.09) | 13 (+4 ≤ 18.0) |
| | joined4 | 0.642 (+0.115 ≤ 0.939) | 2.96 (+0.21 ≤ 5.57) | 1.983 (+0.15 ≤ 2.53) | 8.32 (+2.74 ≤ 10.1) | 10 (+1 ≤ 19.3) |
| 31B | solo | 0.384 | 2.24 | 1.422 | 5.92 | 7 |
| | joined2 | 0.437 (+0.053 ≤ 0.586) | 2.86 (+0.62 ≤ 3.52) | 1.538 (+0.12 ≤ 1.83) | 7.06 (+1.14 ≤ 9.74) | 8 (+1 ≤ 10.5) |
| | joined4 | 0.443 (+0.059 ≤ 0.590) | 2.32 (+0.08 ≤ 3.33) | 1.463 (+0.04 ≤ 1.90) | 6.20 (+0.28 ≤ 10.2) | 5 (−2) |

The exact checks pass on both models: unjoined 0, unrepeated 0 and
content_dependent 0.

The Gemma26/31 v1 frozen digests were then re-recorded (job
`j2fix-record`, `tests/unit/data/v1_frozen/gemma_Gemma{26,31}.json`, with
provenance). Gemma3's recorded digests did not change. The frozen test now
also asserts two exact invariants at its fixed composition. The same two
prompts, joined again from empty histories and continued without a spill,
are bit-equal to the spilled-and-restored run in every head, token, row,
history, state image and continuation.

### Images: joined image prompts against mtmd

`VisionServingGpuGemma4.ImagePromptsBatchWithOtherPromptsExactly` is no
longer skipped. It asserts that its waves joined (1 joined wave each, and
0 unjoined among the scored prefixes).

**Quality.** Each prefix of mtmd's three-image prompt is prefilled beside
a text prompt of its length, then scored against mtmd under the tower's
registered whole-prompt bounds (`bounds-gemma4-{26,31}.json`, unchanged).

| Tower | Rows | hard (≤) | mean \|ΔNLL\| (≤) | p99 (≤) | top-32 mean (≤) | p99 (≤) |
| --- | --- | --- | --- | --- | --- | --- |
| gemma26v | 76 | 19 (26) | 1.123 (1.970) | 6.11 (17.53) | 2.772 (4.363) | 10.25 (20.17) |
| gemma31v | 76 | 6 (20) | 0.616 (1.129) | 4.14 (10.80) | 2.085 (3.136) | 8.84 (14.18) |

These are the final tree's numbers (`j2-q2`). Before `owner_solo_prompts`
(`j2-q1`) they were 18 / 1.265 / 8.38 / 3.234 / 11.65 and 8 / 0.560 / 3.41 /
1.847 / 6.87, also within the bounds.

**Exact checks** (v2):
- shapes.png's prompt beside alpha.png's prompt is bit-equal to beside its
  own prompt: same layout, other content;
- beside text_a is bit-equal to beside text_b;
- a repeat beside text_a is bit-equal;
- the cohort twice is bit-equal.

**The check v2 replaced.** v1 registered "beside an image peer equal to
beside a text peer". That compares two step graphs: an image peer injects
rows, a text peer does not. It is printed, not gated.
- In `j2-dev1` and `j2-q1` the worst logit difference was 1.41 on gemma26v
  and 2.32 on gemma31v, while peers of the same shape with other content
  differed by 0.
- The cause was the two-owner prompt form: it took one owner-roots kernel
  for the pair. With `owner_solo_prompts` each owner's attention is its own,
  and on the final tree (`j2-q2`) beside an image peer and beside a text
  peer are bit-equal too (difference 0 on both towers).

## Speed

**Setup.**
- Final tree, jobs `j2-sp2-gemma{26,31}-{1..5}`.
- Runtime `01fa6579…`: main `5203c8df` with this slice. The code is the
  same as the checked tree; that build preceded only a comment change.
- Five jobs a model, with the arm order alternating. Each arm runs on one
  runtime: J1b's prefill.py, then
  [c1gate.py](../m35-j1c-qwen35-joined-adopt/c1gate.py) (`--slots 4`), then
  `bench.py batch`.
- Context 8,192, 4 slots, the recipe's defaults (history-copy speculation
  on). Medians come from [summarize.py](summarize.py).
- Summaries are in [results/](results/).

**Prefill waves** (joined / alone; rule ≤ 1.05 on the wave's TTFT and E2E):

| Model | L × C | TTFT | E2E (16 tokens) | mean TTFT |
| --- | --- | --- | --- | --- |
| 26B-A4B | 64 × 2 | 0.152 / 0.224 s = 0.677 | 0.961 | 0.902 |
| | 64 × 4 | 0.145 / 0.278 = 0.521 | **1.060 (content, below)** | 0.829 |
| | 256 × 2 | 0.700 | 0.934 | 0.929 |
| | 256 × 4 | 0.587 | 0.726 | 0.941 |
| | 1,024 × 2 | 0.894 | 0.985 | 1.190 |
| | 1,024 × 4 | 0.938 | 0.911 | 1.503 |
| 31B | 64 × 2 | 0.292 / 0.453 = 0.643 | 0.929 | 0.854 |
| | 64 × 4 | 0.642 | 0.922 | 1.022 |
| | 256 × 2 | 0.941 | 1.007 | 1.253 |
| | 256 × 4 | 0.934 | 0.997 | 1.492 |
| | 1,024 × 2 | 0.999 | 0.995 | 1.326 |
| | 1,024 × 4 | 0.961 | 0.967 | 1.539 |

Mean TTFT is worse joined at long prompts, because every prompt of a step
answers at its end. It is reported, not gated, as in J1c. Throughput is the
criterion under rule 11: every wave finishes no later joined, and earlier
at short prompts.

**Lone prompt** (c1gate.py, warm, median of five jobs; rule ≤ 1.03; both
pass):

| Model | Alone | Joined | Ratio | Cold first use (alone / joined) |
| --- | --- | --- | --- | --- |
| 26B-A4B | 0.2740 s | 0.2736 s | 0.999 | 0.291 / 0.331 s |
| 31B | 1.3109 s | 1.3184 s | 1.006 | 1.328 / 1.410 s |

The cold first use is the plan cache's per-slot first lowering, as in
J1c. A slot whose only prompt plans are joined ones pays it on its first
lone prompt.

### Chat

**Recipe defaults** (bench.py batch, 15 runs an arm; rule: decode ≥ 0.95,
1-token wall ≤ 1.05 at C2 and C4):

| Model | Cell | Decode alone / joined (tok/s) | Ratio | 1-token wall ratio |
| --- | --- | --- | --- | --- |
| 26B-A4B | C1 | 109.81 / 109.11 | 0.994 | 0.994 |
| | C2 | 139.63 / 142.86 | 1.023 | 0.952 |
| | C4 | 120.01 / 110.03 | **0.917 (content, below)** | 0.922 |
| 31B | C1 | 18.12 / 18.07 | 0.997 | 1.004 |
| | C2 | 30.86 / 30.72 | 0.995 | 1.037 |
| | C4 | 49.38 / 49.44 | 1.001 | 0.954 |

**26B-A4B's two misses measure content** (accepted exception,
orchestrator, 2026-11-06).
- Joined prefill arithmetic differs (the mixture's batch sensitivity, which
  is inside the reference's own spread above). So joined greedy texts part
  from solo: 0 of 15 runs equal at C2 and C4, against 15 of 15 alone.
- The recipe's drafterless history-copy speculation then accepts a
  different number of drafts on those texts. In `j2-sp-*`, alone accepted
  2,319 drafts in 704 units, and joined accepted 2,014–2,045 in 857–869.
- Across jobs, joined e2e walls vary with which requests join which step,
  between 0.46 and 0.84 s for one request.
- With plain decode (`history_rows 0`), the same binary shows the join is
  neutral:

| Diagnostic (history_rows 0) | Cell | Alone | Joined | Ratio |
| --- | --- | --- | --- | --- |
| `j2-chat0-gemma26-{1,2}` (before `owner_solo_prompts`) | C2 decode | 72.86 tok/s | 73.36 | 1.007 |
| | C4 decode | 99.78 | 99.78 | 1.000 |
| `j2-pf0-gemma26-{1,2,3}` (before `owner_solo_prompts`) | L64 × C4 E2E | 0.729 s | 0.584 | 0.802 |
| `j2-fin0-gemma26-{1,2}` (final tree, runtime `4b95c7ad…`) | C2 decode | 73.46 | 73.41 | 0.999 |
| | C4 decode | 99.86 | 99.98 | 1.001 |
| | L64 × C4 E2E | 0.722 s | 0.581 | 0.805 |
| | L256 × C4 E2E | 0.980 s | 0.759 | 0.774 |

### The 31B two-prompt wave

With owner attention's two-owner prompt form, the first speed runs
(`j2-sp-*`, runtime `b8d08eb4…`, superseded) failed 31B's C2 1-token wall
at 1.083.

**Diagnosis** (`j2-diag-31`, `--debug-plans`, 2 × 1,024-ID waves, plans
warm).
- The joined 512-row step's attention ran as one
  `llmp.flash_attn.owner_roots.mma_common` launch per layer (59).
- The lone 256-row steps took `ggml.flash_attn_ext.mma_gqa2` (50) and `mma`
  (9).
- The products (`ggml.mul_mat.mmq` 287, `llmp.mul_mat.mmq_pair_dense` 59)
  were identical.
- The form applies only to exactly two owners of equal rows and reads,
  which is why C4 was already faster.

**Fix.** The opt-in option `owner_solo_prompts` turns that form off, and
Gemma 4's envelope rules enable it. Being opt-in, it leaves every other
model's pattern digest unchanged.

| Wave (2 × 1,024 IDs, warm) | Alone | Joined, prompt form | Joined, own attention (`j2-diag3`) |
| --- | --- | --- | --- |
| 31B | 2.60 s | 2.80 s (1.08) | 2.68 s (1.03) |
| 26B-A4B | 0.543 s | — | 0.519 s (0.955) |

The remaining 3% on 31B is in the 512-row products. The form is a lead
for the other families that join two equal prompts; it is recorded in
[the optimization inventory](../../optimization-inventory.md).

## Checks

All on `spark`, on the final tree: main `734902c2` with this slice, after
`mise run prepare` (job `j2-rebuild2`).

| Job | What | Result |
| --- | --- | --- |
| `j2-cpu5` (`--shared`) | `-R 'MappingTest\|NativeGemmaAdmission\|GgmlLowerGemma4\|LlmPolicy\|[Pp]attern\|[Pp]lanner\|[Pp]olicy' -LE 'gpu\|models\|timing'` | 241 of 241 pass |
| `j2-chk-g4` | `-R 'Gemma4\|gemma4' -L 'gpu\|models'` (Gemma 4 serving, envelope, vision, components; this slice's two tests) | 50 of 50 pass, none skipped |
| `j2-chk-vis` | `-R '[Vv]ision' -E 'Gemma4\|gemma4' -L 'gpu\|models'` | 14 of 14 pass |
| `j2-chk-shared` | `-L gpu -LE 'models\|timing'` | 560 of 560 pass, none skipped |

The governed quality run `j2-q2` and the speed runs `j2-sp2-*` ran on main
`5203c8df` with this slice. `734902c2` (G6a) changes MXFP4 products only,
and neither model uses them.

## Files

- [prereg-j2.json](prereg-j2.json), [prereg-j2-v2.json](prereg-j2-v2.json),
  [prereg-j2-short.json](prereg-j2-short.json): the rules.
- [job.sh](job.sh): every job.
- [arms.py](arms.py): the A/B launcher, J1b's with Gemma 4's
  configuration and cap arms.
- [summarize.py](summarize.py): the cap choice and the speed medians.
- [cap-gemma26.json](cap-gemma26.json), [cap-gemma31.json](cap-gemma31.json),
  and [results/](results/): the speed medians (final tree), plus the
  history_rows-0 diagnostics (`*-pre-*`: before `owner_solo_prompts`).
- `tools/reference/gemma4_joined_golden.{sh,py}` and
  `tests/unit/data/gemma4/joined_rows.json` (and `joined_short_rows.json`):
  the reference.

Raw outputs are outside Git, on `spark` under `~/.local/share/llmp/m35-j2/`
and `~/.local/share/llmp/jobs/j2-*`.
