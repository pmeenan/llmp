<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gemma 4 owners join outside the bounded envelope (M3.5 slice J3, 2026-11-14)

Before this slice, Gemma 4 26B-A4B and 31B stepped each request alone
(`owners_alone`) whenever a configuration left the bounded recipes'
domains: a context above 8,192 or more than four slots
(`src/spec/mappings/gemma4.cc`, `kPolicies`). That is M3's scalar route.

**Change.** The two unbounded rules (the experts profile and the dense
one) no longer set `owners_alone`. Requests now join prompt chunks and
decode steps up to the approval's 262,144 tokens and twelve owners. The
rule text is unchanged (`owner_solo_prompts`, no padded reads), and those
rules still name no prompt chunk, so serving takes the recipe's 128 rows
there. E2B/E4B's per-layer rule keeps `owners_alone`: their approval stops
at 8,192 and four owners, and this slice measures neither. The default
context stays 8,192 (`ApprovedDefaultContext` counts only bounded rules).
No engine code changed.

**Verdict.** Quality and the exact invariants pass on both models. Speed:
every cell passes the 1.10 rule except one: 26B-A4B W C2 decode (0.823)
misses with speculation on and passes with plain decode, so it is J2's
content exception (below). Prefill and wall improve to 0.44 to 0.70 on
26B-A4B and decode to 1.9 to 2.2x on 31B. Memory: the pre-registered 1.10x
bound on the activation/pool reservation is missed as written and accepted by
orchestrator ruling (see Memory); the 262,144 x 12 startups pass.

**Pre-registration.**
- [prereg-j3.json](prereg-j3.json) (`a54c51eb…8d92`) was written before any
  run it governs.
- [prereg-j3-v2.json](prereg-j3-v2.json) (`383ab81b…98ce`) re-registers Q2's
  histories after the first Q2 run (see Q2), and adds the unequal-reads cell M
  and the 262,144 × 12 startup that the review asked for. Every job prints
  both hashes first.

## Quality

### Q1: joined prompts at context 32,768 and eight slots

`Gemma4WideServingGpu.{JoinedPromptsScoreWithinLlamaCppAndLeakNothing,
JoinedShortPromptsScoreWithinLlamaCppAndLeakNothing}` runs J2's gate body
(prereg-j2-v2.json's rule and goldens) at context 32,768 and eight slots,
with the served rule's own 128-row chunk. It adds an arm of eight owners (A,
B and six other-content prompts). The rule is joined − alone ≤ the
reference's own envelope + 2σ of a paired bootstrap, for each of mean and
p99 |ΔNLL|, mean and p99 top-16 and hard rows. The prompts are 3 to 1,149
IDs, so these reads stay at or below 1,152 cells. Job `j3-t1`, spark.

All 60 cells pass (2 models × 2 goldens × 3 arms × 5 statistics). Every
joined − alone difference is far inside its bound. Worst cases:
- mean |ΔNLL|: +0.043 (26B short, eight owners), bound ≈ 0.85;
- hard rows: +3 (31B long, one peer), bound 21.

| Model, golden | alone mean \|ΔNLL\| | 2 owners | 4 owners | 8 owners |
| --- | --- | --- | --- | --- |
| 26B-A4B, long | 0.742 | 0.704 | 0.697 | 0.529 |
| 31B, long | 0.676 | 0.591 | 0.556 | 0.484 |
| 26B-A4B, short | 0.634 | 0.606 | 0.616 | 0.677 |
| 31B, short | 0.259 | 0.221 | 0.226 | 0.241 |

**Exact**, on both models and both goldens: unjoined 0, unrepeated 0,
content_dependent 0.

### Q2: joined decodes at long, unequal reads

`Gemma4WideDecodeServingGpu.JoinedDecodesAtLongReadsScoreAsAloneAndLeakNothing`
runs at context 32,768 and eight slots.
- Owner o's history is 2,000 + 2,500 o filler IDs, then 640 IDs of a golden
  document, so rows run from 2,641 to 20,141.
- Each owner teacher-forces the document's next 33 IDs, every owner alone and
  then all eight joined in one wave a step.
- 256 decode rows are paired across the two arms.
- The truth is the document's own next ID. Q2a: the target NLL's paired shift
  ≤ the golden's mean bound + 2σ. Q2b: mean and p99 |joined − alone| ≤ the
  golden's own batch-axis movement. Q2c: argmax changes outside near ties ≤
  the golden's hard count × 256/80.
- Exact: owner 0's 33 rows are bit-equal (SHA-256) whichever content its peers
  hold.

**v1 (stride-pattern filler, job `j3-t2`)** passed, but the filler is token
salad. The tail's target NLL was 11.5 nats on 26B and 9.7 on 31B, near
uniform, so v2 replaced the filler with the other document's running text:

| Model | Filler | NLL alone / joined | shift (≤ bound) | \|moved\| mean / p99 | hard (≤) | leak |
| --- | --- | --- | --- | --- | --- | --- |
| 26B-A4B | v1 | 11.527 / 11.526 | −0.0015 (≤ 0.887) | 0.230 / 1.63 | 4 (≤ 48) | 0 |
| 31B | v1 | 9.740 / 9.731 | −0.0084 (≤ 0.867) | 0.158 / 0.77 | 1 (≤ 38.4) | 0 |

**v2 (running-text filler, `Gemma4WideDecodeServingGpu`, job `j3-t3`)**
passes on the final tree:

| Model | NLL alone / joined | shift (≤ bound) | \|moved\| mean (≤) / p99 (≤) | hard (≤) | leak |
| --- | --- | --- | --- | --- | --- |
| 26B-A4B | 9.781 / 9.769 | −0.0116 (≤ 0.877) | 0.182 (≤ 0.834) / 1.32 (≤ 4.83) | 1 (≤ 48) | 0 |
| 31B | 10.521 / 10.537 | +0.0163 (≤ 0.867) | 0.173 (≤ 0.837) / 0.63 (≤ 9.91) | 0 (≤ 38.4) | 0 |


### The existing Gemma 4 checks

`Gemma4ServingGpu`'s fixture (context 4,096, twelve slots) is outside the
envelope, so its owners now join. In job `j3-t2`, four of its checks held
alone-only properties and failed. They are restated under rule 11, and
none is loosened:
- `PinnedPublicationCapacity…`: staging now holds a row a slot (12 to 16
  rows; measured 15.0 MiB), not one row.
- `IndependentScalarCohorts…ReplaySeededTokens`: seeded tokens of joined
  cohorts parted from lone runs in 16 of 52 owners at temperature 0.7. That
  is batch-sensitive arithmetic at a draw's boundary; the joined quality is
  Q2's. It now asserts what must hold exactly: a lone owner replays its
  lone tokens, and every 1-to-12-owner composition replays its own tokens
  bit for bit.
- `CapacityRefusal…` and `CallbackStop…`: the same schedule is replayed
  without pressure or callback and must match bit for bit. The tokens
  that come from lone steps must still equal the lone run's.

Final tree (job `j3-t3`, spark): `Gemma4ServingGpu` 26 of 26 pass (both
models, the restated checks included) and `Gemma4WideDecodeServingGpu` 2 of 2.
`Gemma4EnvelopeServingGpu`, `VerifyEquivalenceGpu`, `GemmaNativeV1ServingGpu`
and `Gemma4AssistantServingGpu` were not rerun on the final tree in this
finishing pass; they are the integration checkpoint's `models` sets.

## Speed

**Setup.**
- Arms: main's refbuild of `f8154cac` (owners alone) and this slice, both
  spark-native, on spark under `spark-job --gpu`.
- Two jobs a cell set, in alternating order. Recipe defaults
  (history-copy speculation on). [job.sh](job.sh), [arms.py](arms.py),
  [summarize.py](summarize.py), [mixed.py](mixed.py).
- L: context 32,768, 4 slots, 16,384-ID prompts (bench.py batch, 64
  tokens).
- W: context 8,192, 8 slots, 1,024-ID prompts (128 tokens).
- M: context 32,768, 8 slots, eight prompts of 2K to 16K IDs (unequal
  reads; v2).
- Rule: j3/main medians, prefill and wall ≤ 1.10, decode ≥ 1/1.10.

Medians of two runs a cell (three for C1 below), j3 / main ratios;
[results.json](results.json) holds every cell (`runs`; `runs-c1`; `runs-h0`).

| Cell | prefill | wall | decode | verdict |
| --- | --- | --- | --- | --- |
| 26B L C1 / C2 / C4 | 0.996 / 0.692 / 0.518 | 1.004 / 0.699 / 0.541 | 0.905* / 1.298 / 1.235 | pass (*see C1) |
| 26B W C1 / C2 / C4 / C8 | 0.995 / 0.702 / 0.515 / 0.443 | 1.000 / 1.017 / 0.664 / 0.647 | 0.997 / **0.823** / 1.358 / 1.319 | C2 decode misses (see below) |
| 26B M C8 | 0.499 | 0.536 | 1.204 | pass |
| 31B L C1 / C2 / C4 | 1.002 / 0.968 / 1.002 | 1.003 / 0.973 / 0.948 | 0.985 / 0.990 / 1.918 | pass |
| 31B W C1 / C2 / C4 / C8 | 0.999 / 0.990 / 1.007 / 0.943 | 0.993 / 0.884 / 0.603 / 0.616 | 1.009 / 1.174 / 2.035 / 1.971 | pass |
| 31B M C8 | 0.969 | 0.870 | 2.163 | pass |

**26B L C1 rerun (orchestrator ruling 2).** C1 does not join, so the first
decode ratio of 0.905 (68.6 / 62.1 tok/s of two runs) could only be noise.
Three runs an arm, alternating order (job `j3-c1`): main 62.87 / 63.77 /
62.89 (median 62.89), j3 65.20 / 64.36 / 53.99 (median 64.36); ratio 1.023,
prefill 1.002, wall 0.999. Passes. The spread of a single arm (54 to 65
tok/s) is larger than the 10% bound, so C1 decode medians of two are weak
evidence either way.

**26B W C2 decode, 0.823 (wall 1.017 passes).** Decision tree of
prereg-j3.json: rerun the failing cells with `history_rows 0` (plain decode,
J2's diagnostic; job `j3-sp2`, `runs-h0`). With plain decode every 26B cell
passes: W C2 decode 1.514 (48.9 / 74.1 tok/s), W C1 1.009, C4 2.055, C8
2.423, L C1 1.028, C2 1.094, C4 1.477; prefill and wall at or below 1.001.
So the miss is the history-copy speculation accepting different drafts on
the joined arithmetic's text, as in J2, not a decode regression: recorded as
the J2-style content exception (speculation off, joined decode is faster than
owners alone at every concurrency; speculation on, main's alone path wins
this one cell by 1.2x in decode tok/s while the cell's wall stays 1.017).
Both arms' own default is speculation on, so the default is unchanged.

## Memory and admission

Startups (job `j3-sp2`, `runs/st-*`), each arm started and stopped under
admission. All four configurations start on j3; the 262,144 x 12 startups
pass on both models (ready in 5.0 s on 26B-A4B and 7.0 s on 31B on j3; 4.6 s
and 7.9 s on main).

| Model, geometry | workspace activations main to j3 | fixed memory main to j3 | budget main to j3 |
| --- | --- | --- | --- |
| 26B-A4B 32,768 x 12 | 0.04 to 0.47 GiB | 1.44 to 2.03 GiB | 111.30 to 111.15 GiB |
| 31B 131,072 x 4 | 0.08 to 0.33 GiB | 1.58 to 1.87 GiB | 111.58 to 111.51 GiB |
| 26B-A4B 262,144 x 12 | 0.11 to 1.29 GiB | 1.51 to 2.85 GiB | 111.25 to 110.26 GiB |
| 31B 262,144 x 12 | 0.12 to 1.44 GiB | 1.62 to 3.11 GiB | 111.33 to 111.31 GiB |

**The pre-registered bound is missed as written.** prereg-j3.json bounded
the activation/pool reservation at 1.10x main's. It is 8x to 12x on the
workspace (26B 32K x 12: 0.05 to 0.52 GiB; 31B 128K x 4: 0.09 to 0.35 GiB),
so the bound is not met and is not reworded here. Orchestrator ruling:
accepted. The joined workspace scales with the rows a wave joins by design,
so main (owners alone, one row) and j3 are not the same composition. The
growth is under 1.4 GiB of about 111 GiB (rule 11: limits come from real
resources), and the budget and startup at 262,144 x 12 still fit.

## Open

- No gate reads long prompt chunks joined: Q1 reads to 1,152 cells and Q2's
  decodes to 20,141, and speed cell L's single 16K prompts are not a joined
  long-read quality check. A long-read prompt-chunk quality gate is open.
- Twelve-owner quality is tested by replay (`Gemma4ServingGpu`, every
  1-to-12 composition replays its own tokens), not against a reference at
  twelve joined owners; Q1/Q2 go to eight.
- No `ggml_lower` recipe covers more than four owners at joined shapes; the
  wider joins run the rule's unbounded path. Speed above about 16K reads is
  unmeasured (cells L and M stop there; startups reach 262,144 x 12).
- 26B-A4B W C2 decode: the speculation content exception above.
- E2B/E4B keep `owners_alone` (approved to 8,192 and four owners).

## Files

- [prereg-j3.json](prereg-j3.json) and [prereg-j3-v2.json](prereg-j3-v2.json):
  the rules.
- [job.sh](job.sh): every job.
- [arms.py](arms.py), [mixed.py](mixed.py), [summarize.py](summarize.py): the
  launcher, the unequal-reads client and the medians.
- [results.json](results.json): the speed medians.
- Raw outputs stay outside Git, on spark under `~/.local/share/llmp/m35-j3/`.
