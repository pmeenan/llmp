<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G4-31: Gemma 4 31B EXL3 against ExLlamaV3 and transformers (M3.5, 2026-11-20)

Slice G4-31 measured `turboderp/gemma-4-31b-it-exl3` on **main 4fdb2bc7** (spark-native refbuild
`786596874c070aca`; no code change; XM2d's FA2 D256 change was not yet in). Bounds and the decision tree are in
[prereg.json](prereg.json), written before any import or dump; [run.sh](run.sh) is every step (D2f-2's
recipe for this model). Truth: transformers BF16 sdpa on `google/gemma-4-31B-it@842da379` (eager measured for its
own variance); reference: ExLlamaV3 v1.6.6 on the same files at four geometries (one uncached forward, cached
forwards of 512, 64 and 8 tokens); prompts: D2f-2's five-text turn set in Gemma 4's own turn (5,115 scored rows).
Rule (D2f-2's truth-spread, `truth_spread_bounds.py`): bound = max(ExLlamaV3 vs truth, ExLlamaV3 pairwise,
eager vs sdpa) + ExLlamaV3's spread against the truth, per statistic. Native at 512-, 8- and 1-row prefill chunks.
All on spark (spark-c4e2), artifacts in the shared store (each import replaced the earlier import of the same
checkpoint).

| Quant (revision) | Import | ExLlamaV3 vs truth (|dNLL| / hard / PPL) | Bound | Native vs truth, n512 / n8 / n1 | Verdict |
| --- | --- | --- | --- | --- | --- |
| 4.00 bpw mul1 (`13e18523`) | ok | 0.2038-0.2040 / 57-59 / +0.52..+0.59% | 0.205 / 61 / 0.651% | 0.2036/59/+0.529, 0.2038/58/+0.557, 0.2038/57/+0.552 | pass |
| 3.00 bpw mul1 (`5b465217`) | ok | 0.3961-0.3966 / 310-314 / +0.47..+0.64% | 0.398 / 318 / 0.810% | 0.3960/314/+0.470, 0.3961/311/+0.473, 0.3961/313/+0.473 | pass |
| 2.00 bpw mul1 (`37c1d76c`) | ok | 1.0154-1.0163 / 1,247-1,253 / +22.49..+22.70% | 1.018 / 1,259 / 22.92% | 1.0152/1253/+22.50, 1.0153/1253/+22.52, 1.0153/1251/+22.52 | pass |
| 2.50 bpw mul1 (`d72250d4`) | ok | 0.8112-0.8118 / 882-885 / +20.02..+20.11% | 0.813 / 888 / 20.21% | 0.8112/890/+20.04, 0.8112/890/+20.04, 0.8113/892/+20.07 | **hard mismatches 890-892 > 888**; the other two statistics pass |
| 3.00 bpw mcg (`d27c062b`) | ok | 0.4069-0.4075 / 317-318 / -2.22..-2.19% | 0.409 / 319 / 2.250% | 0.4068/318/-2.231, 0.4071/320/-2.241, 0.4070/320/-2.242 | n512 passes; **n8, n1 hard 320 > 319** |

The 2.0 and 2.5 bpw rates are far from the BF16 truth (ExLlamaV3's own distance: +20-23% PPL); native sits at
ExLlamaV3's distance to within 0.001 nats on every rate, and on PPL change within 0.1 point. The truth itself
(eager against sdpa) is 0.051 / 1 / -0.062%. The five missed counts are hard-mismatch rows (an argmax that
disagrees with the truth by more than the 0.5-nat near-tie rule): on 2.5 bpw n512 native has 7 rows ExLlamaV3 c512
lacks and 1 it has alone (ExLlamaV3's own c0 against its c512: 4 and 3). Five of the seven sit at 0.50-0.52 nats on
native's side while ExLlamaV3 also disagrees with the truth there, so the count flips with the threshold (the
bound's margin is 3 rows of 5,115); the other two are near ties on native's side (0.01 nats) against a truth gap of
1.0 (bf16 truth steps). No bound was changed; q25 and m30 are not claimed under the rule as written, and the rows
and numbers are here for an owner or orchestrator ruling in D2f-2's manner (truth spread governs, and these are
inside it on mean |dNLL| and PPL change).

## Fresh-row re-gate (2026-11-21, [prereg-fresh.json](prereg-fresh.json), written before any fresh dump)

The orchestrator ruled the first gate's misses (2.50 mul1, 3.00 mcg) stand on that corpus and re-gated on held-out rows:
five documents at corpus offsets 4,096, 8,192, 12,288, 16,384 and 20,480 (disjoint from the first gate's; 5,115 rows),
the same rule per quant on the fresh rows (bounds-QUANT-truthspread-turn-text-fresh.json, written before any native
dump), truth sdpa/eager and ExLlamaV3 at four geometries re-run, native at 512/8/1-row chunks, same main `4fdb2bc7`.
Truth's eager-against-sdpa variance on these rows is 0.0558 / 1 / +0.172%.

| Quant | ExLlamaV3 vs truth (|dNLL| / hard / PPL) | Bound | Native n512 / n8 / n1 (|dNLL| / hard / PPL) | Verdict |
| --- | --- | --- | --- | --- |
| 4.00 mul1 (control) | 0.2058-0.2061 / 58-60 / +0.007..+0.015% | 0.207 / 62 / 0.1802% | 0.2051/58/-0.204, 0.2061/61/+0.016, 0.2061/61/+0.024 | **n512 PPL 0.204 > 0.1802**; the rest pass |
| 2.50 mul1 | 0.7962-0.7972 / 938-944 / +9.94..+10.11% | 0.799 / 950 / 10.275% | 0.7966/942/+9.938, 0.7963/941/+9.942, 0.7961/941/+9.916 | pass, all statistics, all chunks |
| 3.00 mcg | 0.4070-0.4078 / 312-314 / -2.09..-2.12% | 0.409 / 316 / 2.1453% | 0.4071/316/-2.118, 0.4072/318/-2.104, 0.4071/318/-2.123 | **n8, n1 hard 318 > 316** (n512 316 passes) |

Reading: 2.50 mul1 passes on fresh rows (its first-gate miss was 3 rows). 3.00 mcg misses again by 2 rows at 8- and
1-row chunks (first gate: 1 row), mean |dNLL| and PPL inside. The pre-registered control missed: native 4.00 at 512-row
chunks gives PPL -0.204% against a bound of 0.1802%, while its own 8- and 1-row chunks give +0.016/+0.024% and
ExLlamaV3's four geometries sit at +0.007..+0.015%; the bound is set by the truth's eager/sdpa PPL variance (+0.172%
here) and the control's miss is 0.023 points. Per the prereg's decision tree the procedure is suspect until diagnosed, so
no verdict on 2.50 and mcg 3.00 is final; no bound was changed. Open: why native n512 PPL is 0.2 points below its
n8/n1 on these rows (not seen on the first gate's rows: +0.529 / +0.557 / +0.552), and mcg 3.00's two extra hard rows.
Models tests (`g431-fresh` last step, 20/20 passed, no Skipped): ImportRealArchives, Gemma4 Envelope/Wide/WideDecode/Serving,
GemmaNativeV1Serving, Exl3Trellis*, M35RealWeights.Exl3, ComponentRunnerExl3 (spark, refbuild 786596874c070aca).

## The control's n512 PPL miss, diagnosed (2026-11-21; no bound changed, no verdict changed)

From the existing dumps, then diagnostic re-dumps of q40 under the same prompts (tags `n512r1`, `n512r2`,
`n512fa2off`, `n512scoff`, `n256`, `n256fa2off`; never the prereg files):

- **One document, one onset, not a uniform shift.** Native n512's whole -10.4-nat total (against n8's +0.8) is
  document 2 (corpus offset 12,288): -7.0 nats there against n8's +5.1, n1's +4.5 and ExLlamaV3's +4.6..+4.8; the
  other four documents match n8 within 0.3 nats. Against n8 it is identical to 0.005 nats up to target 506, then
  +0.085, -0.050, -0.175 at targets 507-509 and about 0.065 nats a row (mean |d|) to the document's end: one
  perturbation inside the first 512-row chunk (row 505-506, not at a chunk, window or tile boundary) carried by the
  K/V of later rows. q25's n512 has its own one-off of the same kind (document 0 from target 820).
- **Deterministic, FA2-prefill only, geometry-specific.** Two re-runs and document 2 alone on a fresh server are
  bit-identical to the prereg dump (no stale-state or race). `LLMP_DIAGNOSTIC_FA2_PREFILL=off` at 512 rows removes it
  (document 2 against n8: mean |d| 0.0039, -0.45 nats; q25's too); the step-scoped tile classes off changes nothing;
  FA2 at 256-row chunks (the same 64-row query and key tiles for rows 448-511) has none. Current main's FA2 (XM2d's
  64 x 32 D256 tile) reproduces it (document 2 against n8: -11.5 nats, onset 507).
- **Per-op check of the suspect op: FA2 computes the node correctly.** A scratch shadow kernel (main 9bee65f5,
  spark-b, never committed) recomputed every FA2 call of document 2's n512 prefill (50 sliding layers x the two 512-row chunks x
  32 heads x every row) in FP32 from the node's own F32 Q, F16 K/V and mask: the largest output difference is
  0.026 (values to 6; the F16 rounding of Q), with nothing distinct at rows 500-511. No masking, tile,
  classification or softmax defect.
- **Size against the truth's own implementation noise.** The event (document 2's tail: mean |d| 0.061, signed
  -11.8 nats, max 0.76 against native without FA2) is the size of the truth's own BF16 eager-against-sdpa difference
  on every document (mean |d| 0.046-0.067, signed -9.9..+13.7 nats a document, max 0.44-1.88), while native's other
  configurations agree with each other and with ExLlamaV3 to 0.003-0.006 (ExLlamaV3's four geometries run one set of
  kernels, so its cross-geometry spread, 0.008% PPL, does not sample this variance). On that tail native n512 is
  closer to the truth than every other quantized run (mean |dNLL| 0.199 against 0.207-0.209).

Reading (for the orchestrator's ruling): no native defect was found; a correct-to-F16 attention rounding at one
sensitive spot of one document moves five-document PPL by 0.22 points, inside the scale of the truth's own
per-document implementation shifts. The PPL bound (0.1802%) is narrower than that per-document variance.

## Orchestrator ruling (2026-11-21, quality, AGENTS.md rule 11)

- The 4.0 mul1 control's fresh-row n512 PPL miss (-0.204% against 0.1802%) is diagnosed as not a native defect: one
  document's FA2 prefill one-off at row ~506 (FA2 matches an FP32 recomputation to F16 rounding of Q), of the size of the
  truth's own eager-against-sdpa per-document spread; |dNLL| and hard rows pass. The fresh-row PPL bound came from
  ExLlamaV3's same-kernel geometries, which cannot sample implementation variance. The pre-registered results stand as
  measured (no bound edited).
- **Approved now:** 4.0, 3.0 and 2.0 mul1: each passed the first pre-registered gate on every statistic and passed
  speed (D-085), and the control's one fresh-row miss is explained above. Entries `gemma-4-31b-it-exl3-4.00bpw`
  (`1ec9e596...`), `-3.00bpw` (`bd9085cb...`) and `-2.00bpw` (`d1d8b9d5...`) in `runtime/approvals.cc`, envelope 8,192
  context and four owners (the measured C1-C4 and 8K-prefill cells).
- **Not approved yet:** 2.5 mul1 (first gate hard-row miss; fresh gate pass) and 3.0 mcg (missed hard rows at n8/n1 in both
  gates). Open plan item: a larger pre-registered corpus (e.g. 20+ documents so one document's implementation noise
  averages out), with the PPL and hard-row bounds including the truth's own eager-against-sdpa spread, written before the
  run. Speed for both already passes.
- Note (not a failure): 2.5 mul1 C4 request 1 departs from its solo greedy run at token 97 (batch against solo is
  agreement, not an invariant).

## Large-corpus re-gate (2026-11-21, [prereg-large.json](prereg-large.json), written before any large-corpus dump)

The orchestrator's open item: 2.50 mul1 (`d72250d4`) and 3.00 mcg (`d27c062b`) on a corpus large enough that one
document's implementation noise averages out, with the truth's own eager-against-sdpa spread carried in the PPL and
hard-row bounds. Corpus: **20 documents** of `<bos>` + 1,023 runtime IDs at offsets 21,504 + 1,024 k (k = 0..19) of
`ids-large.i32` (the first 180,000 characters of the corpus, 50,619 IDs; its first 27,900 IDs equal the earlier gates'
`ids.i32`, checked), disjoint from both earlier gates (their documents end at ID 21,503), in Gemma 4's own turn,
**20,460 scored rows** (4x the fresh gate). Truth: transformers BF16 sdpa (governing) and eager on
`google/gemma-4-31B-it@842da379`; reference: ExLlamaV3 v1.6.6 at c0 / c512 / c64 / c8; native: **main a402bbb2**
(refbuild `e8e631a23a79e6ca`, with XM2d's FA2 D256 tile the earlier gates did not have) at 512-, 8- and 1-row chunks, one slot.
Bounds by `truth_spread_bounds.py --truth-additive` before any native dump (`bounds-QUANT-truthspread-turn-text-large.json`):
mean |dNLL| = max(E, P, T) + S as before; hard rows and |PPL change| = max(E, P) + **T** + S (E = ExLlamaV3's geometries
against the sdpa truth, P their pairs, T the eager truth against the sdpa truth, S = max E - min E). T on these rows is
0.0547 / 1 / +0.089% (the earlier gates' per-document shifts of ~10 nats average to 0.089% PPL over 20 documents). All
steps are `run.sh` modes (`ids-large`, `q-large-prompts`, then the earlier `q-hf`, `q-exl3`, `q-text`, `q-tbounds`,
`q-native`, `q-tcompare` with `Q_DIR=$D/ql QT=-large Q_PHASE=-turn`).

| Quant | ExLlamaV3 vs truth (|dNLL| / hard / PPL), c0 c512 c64 c8 | Bound | Native n512 / n8 / n1 (|dNLL| / hard / PPL) | Verdict |
| --- | --- | --- | --- | --- |
| 2.50 bpw mul1 (`d72250d4`) | 0.7885/3702/+10.596, 0.7881/3703/+10.516, 0.7881/3694/+10.509, 0.7882/3698/+10.467 | 0.789 / 3,713 / 10.8128% | 0.7877/3702/+10.504, 0.7877/3698/+10.487, 0.7877/3704/+10.469 | **pass, every statistic, every chunk** |
| 3.00 bpw mcg (`d27c062b`) | 0.4131/1243/-0.907, 0.4124/1236/-0.949, 0.4124/1235/-0.936, 0.4124/1233/-0.958 | 0.414 / 1,254 / 1.098% | 0.4126/1239/-0.915, 0.4128/1243/-0.928, 0.4127/1241/-0.937 | **pass, every statistic, every chunk** |

ExLlamaV3's pairwise spread is 0.0096 / 2 / 0.116% (2.50) and 0.0087 / 0 / 0.052% (mcg). Native sits at ExLlamaV3's distance
to the truth (mean |dNLL| 0.0004-0.0008 nats below ExLlamaV3's on 2.50; within 0.0004 of its geometries on mcg) and inside
the bounds with 9-15 hard rows (2.50: 9-15, mcg: 11-15) and 0.16-0.34 PPL points to spare; the earlier gates' misses (3 rows and 1-2 rows of 5,115) do not recur. Native results: [large-results.json](large-results.json). Not
produced: the per-document diagnostic table of the prereg's reported-not-governing list (no statistic was over a bound, so
there was nothing to diagnose). Verdict: both quants pass quality on the pre-registered large-corpus gate; speed already
passed (above). **Approved** in `runtime/approvals.cc` as `gemma-4-31b-it-exl3-2.50bpw` (artifact `2aab99de...`, inventory
`8b429b52...`) and `gemma-4-31b-it-exl3-3.00bpw-mcg` (`08e9bc6d...`, inventory `e3729516...`), envelope 8,192 context and four
owners (as 4.0, 3.0 and 2.0 mul1); `v1-ids.json` pins both artifacts; `ApprovalsModels` (spark-b, whose store holds them
after the direct-link copy) passes. Only 3.5 and 6.0 bpw remain unmeasured (not on the NAS).

## Speed (spark, exclusive `g431-speed-a`, main 4fdb2bc7, page cache dropped before each native start)

Decode tok/s, native against ExLlamaV3 v1.6.6 (same IDs, same session; F16 K/V; medians of 3 repeats for ExLlamaV3,
bench.py's three repeats for native), 8,192-token prefill tok/s. D-085: ratio >= 0.909. Raw output:
[speed.txt](speed.txt), [quality.txt](quality.txt).

| Quant | 8K prefill (native / ExLlamaV3) | C1 decode after 8K | C1 after 1K | C2 after 1K | C4 after 1K |
| --- | --- | --- | --- | --- | --- |
| 4.00 mul1 | 818 / 362 (2.26x) | 12.11 / 12.30 (0.984) | 12.51 / 12.72 (0.983) | 23.45 / 23.91 (0.981) | 42.30 / 44.35 (0.954) |
| 3.00 mul1 | 817 / 357 (2.29x) | 14.85 / 12.88 (1.153) | 15.58 / 13.33 (1.168) | 28.59 / 25.83 (1.107) | 50.80 / 52.63 (0.965) |
| 2.50 mul1 | 819 / 362 (2.27x) | 16.31 / 15.31 (1.066) | 17.08 / 15.87 (1.076) | 31.30 / 28.95 (1.081) | 55.19 / 55.08 (1.002) |
| 2.00 mul1 | 820 / 358 (2.29x) | 18.64 / 18.91 (0.986) | 19.65 / 19.71 (0.997) | 35.51 / 34.39 (1.033) | 61.12 / 58.55 (1.044) |
| 3.00 mcg | 815 / 353 (2.31x) | 14.92 / 15.08 (0.990) | 15.48 / 15.75 (0.983) | 28.52 / 29.57 (0.965) | 50.77 / 52.69 (0.963) |

Every cell is inside D-085's band; D2f-1d's 0.891-0.906 C2/C4 (3.0 bpw mcg, main before D2f-1c) is
measured here for mcg at 0.963-0.965 (main 4fdb2bc7). 2.50, 2.00 and mcg 3.00 are `g431-speed-b` (exclusive, same
recipe). The `batch` cells' greedy cross-check against solo runs held (`greedy_ok`) at C1/C2/C4 except 2.50 mul1
C4: request 1 parts from its solo run at token 97 with a solo top-1 margin of 3.61 nats (not a near tie; the
C4 first-token deltas are 0.005-0.35 nats on every rate, 0 at C1/C2). Open, not diagnosed here.

## What is left

- Done: the larger pre-registered corpus (see "Large-corpus re-gate": both quants pass and are approved). The two
  checkpoints can be unstaged from spark once nothing else needs them.
- 3.5 and 6.0 bpw are not on the NAS and not in this slice.
- Kept for it: the 2.50 mul1 (`d72250d4`) and mcg 3.00 (`d27c062b`) checkpoints staged on spark and the shared-store
  artifacts of every rate; the dumps, the diagnostic re-dumps and the worktree copies were deleted (the truth and
  ExLlamaV3 dumps are regenerated by `run.sh`). The 4.00, 3.00 and 2.00 checkpoints were unstaged (the NAS holds them).

Checks for the approvals (2026-11-21, tree = main 9bee65f5 plus this change): shared `-LE 'models|timing'` set on
spark-b 5,148 of 5,148 passed (one Skipped, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`: the media module is
built, so the core-profile refusal does not apply); `approvals_test` 5/5 and `ApprovalsModels` on spark against the
published store (its ids filtered to the artifacts spark holds: the Llama 4 Scout and the two Mistral 4 artifacts live
on another host); models tests from the 9bee65f5 refbuild on spark: ImportRealArchives (3), Gemma4 Envelope / Wide /
WideDecode / Serving, GemmaNativeV1Serving, ComponentRunnerExl3 (2), Exl3Trellis* (9), M35RealWeights (6), no Skipped.

Checks for the large-corpus approvals (2026-11-21, tree = main a402bbb2 plus this change; the same tree carries Q35-C9b): spark-b
`regate-finb2`: shared `-LE 'models|timing'` set 5,154 of 5,154 passed (one Skipped, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, the
media module is built); the touched `-L models -LE models-large -R 'Gemma4|GemmaNativeV1|Exl3|M35RealWeights|ImportRealArchives'` set 47 of 47
passed. `ApprovalsModels` passed on spark-b with the two new entries (its store holds both artifacts, copied from spark over the direct link,
`rsync -a --inplace`); in the final run it fails only on `qwen3.8-flash-next-modelopt` and `qwen3.8-flash-next-mlx`, whose
spark-b artifacts another slice re-imported at 12:26 (their pinned inventories in this tree are the earlier ones), not on any Gemma
artifact. boundaries: 917 files, 0 problems.

