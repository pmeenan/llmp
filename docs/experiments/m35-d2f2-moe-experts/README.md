<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-2a / D2f-2: Gemma 4 26B-A4B EXL3 MoE experts

Slices D2f-2a (EXL3 MoE experts served from multi-part expert slabs) and D2f-2
(the decode MoE fused as one routed-experts node, ExLlamaV3's `exl3_moe_coop`).
Pre-registration: [prereg.json](prereg.json) and its addenda (`quality_bos`,
`quality_review`, `quality_docs`, `quality_matched`,
`quality_phase1_truth_spread`, `quality_turn_format`); steps: [run.sh](run.sh). Raw dumps live outside
Git (`~/.local/share/llmp/d2f2/q` on `spark`).

## The first phase's failure and its diagnosis (recorded 2026-11-15, before re-judging)

The first phase scores F16's Gemma 4 prompt (1,023 targets, no `<bos>`) against
transformers BF16 (sdpa). Bounds from ExLlamaV3 v1.6.6's four geometries
(`bounds-MODEL.json`, max + spread):

| model | bound mean \|dNLL\| / hard / \|PPL\| | ExLlamaV3 geometries vs truth |
| --- | --- | --- |
| g254 | 1.458 / 298 / 94.49% | 1.085-1.271 / 260-279 / +17.6% to +56.1% |
| g41 | 0.863 / 216 / 14.34% | 0.716-0.789 / 152-184 / -7.4% to +9.0% |

On the pre-rebase tree (main 3421e39f plus these slices), base at 512-row chunks
passed g254 (1.2997 / 274 / +59.37%) and **failed g41 on all three statistics**
(1.2139 / 236 / +51.05%). Diagnostic g41 runs: base 8 rows 1.144, 64 rows
0.800; fused 8 rows 0.815, 1 row 0.819.

Diagnosis:

- No `MUL_MAT_ID` defect: 96 unit cases of the routed product against a CPU
  reference stay within rel_rms 3.2e-3 (`Exl3MatMulIdRouted*`).
- The prompt itself is unstable in the truth. transformers BF16 with eager
  attention against the same model with sdpa (`truth-eager.jsonl` vs
  `truth-sdpa.jsonl`, logits.compare at 0.5 nats): **1.2327 / 254 / +46.84%**,
  further from the truth than any ExLlamaV3 geometry, and in the range of
  native's "bad mode" chunks (1.14-1.21). With `<bos>` first: 0.6429 / 137 /
  +21.38%.
- The `<bos>` phase passes every arm run so far: g41 base 512 rows 0.8121, fused
  8 rows 0.7981, 1 row 0.7705 against the 0.882 bound; g254 1.2955-1.3023
  against 1.343.

The orchestrator's ruling (rule 11: bounds come from the truth's measured
variance) keeps the first phase governing, with bounds re-derived from the
truth's own spread on its prompt (`quality_phase1_truth_spread`,
`bounds-MODEL-truthspread.json`); `bounds-MODEL.json` and the results above are
not rewritten. The `<bos>`, `-docs` and matched checks govern as written.

## Results on the rebased tree (main 5412e77d)

Job `d2f2-q5`/`d2f2-q5c` on spark (2026-11-15): bounds first (`bounds-MODEL-docs.json`,
`bounds-MODEL-matched{,-bos,-docs}.json`, `bounds-MODEL-truthspread.json`), then native base
(`b`, per projection) and new (`n`, fused at 1-8 rows) at 512/64/8/1-row chunks. Mean |dNLL| /
hard mismatches / PPL change; `F` marks a failed bound. Base and new are identical at 512 and 64
rows (no fused node there).

| model, phase | check (bound) | b512 | b64 | b8 | b1 | n8 | n1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| g41 no-`<bos>` | truth-spread (1.306/286/52.18%) | 1.214/236/+51.0% | 0.800/194/+10.3% | 1.144/247/+49.7% | 0.809/194/+7.2% | 0.815/189/+11.0% | 0.819/187/+5.1% |
| | matched (0.657/147/17.74%) | 1.145/209/+63.2% F | 0.644/154/+6.4% F | 1.016/204/+42.2% F | 0.477/98/+1.8% | 0.364/69/+5.4% | 0.487/93/-0.2% |
| g254 no-`<bos>` | truth-spread (1.458/298/94.49%) | 1.300/274/+59.4% | 1.267/272/+48.9% | 1.257/268/+50.9% | 1.307/275/+61.6% | 1.297/274/+62.1% | 1.333/268/+61.1% |
| | matched (0.856/173/32.67%) | 0.540/118 | 0.576/133 | 0.589/126 | 0.631/128 | 0.604/133 | 0.632/132 |
| g41 `<bos>` | truth (0.882/176/17.55%) | 0.812/169/+12.6% | 0.804/161/+15.2% | 0.752/166/+10.9% | 0.760/166/+9.4% | 0.798/158/+10.0% | 0.771/165/+11.6% |
| | matched (0.322/56/4.44%) | 0.276/60 F | 0.321/57/+5.1% F | 0.325/61 F (closer) | 0.319/47 | 0.322/46 | 0.325/53 F (closer) |
| g254 `<bos>` | truth (1.343/300/38.40%) | 1.302/281 | 1.298/284 | 1.295/279 | 1.288/290 | 1.296/283 | 1.296/288 |
| | matched (0.377/63/7.09%) | 0.314/58 | 0.310/45 | 0.309/51 | 0.276/48 | 0.294/43 | 0.310/48 |
| g41 -docs | truth (1.578/1137/44.15%) | 1.251/945 | 1.239/951 | 1.257/948 | 1.257/946 | 1.250/943 | 1.245/932 |
| | matched (0.843/597/38.52%) | 0.832/573 | 0.421/306 | 0.823/571 | 0.849/554 F | 0.831/569 | 0.844/566 F |
| g254 -docs | truth (1.806/1342/35.50%) | 1.752/1345 F | 1.751/1346 F | 1.745/1340 | 1.760/1335 | 1.758/1346 F | 1.749/1341 |
| | matched (0.392/260/5.72%) | 0.398/261 F (closer) | 0.383/251 | 0.430/280 F (closer) | 0.430/285 F (closer) | 0.432/281 F (closer) | 0.426/295 F (closer) |

"(closer)": native's distance to the truth is below ExLlamaV3's at that geometry, which
`quality_matched`'s branch excuses. Unexcused failures remain on both rates:

- g41 matched, no `<bos>`: 512 and 8 rows per projection (1.145 and 1.016 against 0.657) and
  64 rows (hard 154 > 147); `<bos>`: 512 rows (hard 60 > 56) and 64 rows (57 > 56, PPL 5.1% >
  4.4%); -docs: 1 row (0.849 and 0.844 > 0.843).
- g254 -docs truth: 512, 64 rows and fused 8 rows, hard mismatches 1,345-1,346 > 1,342.

By the decision trees these are native defects to find before any claim; nothing is claimed.

Observations for the follow-up:

- On g41's first-phase prompt native is bimodal by chunk: 512 and 8 rows per projection sit at
  1.14-1.21 from the truth, 64 and 1 rows and the fused 8 rows at 0.80-0.82, while ExLlamaV3's four
  geometries span 0.72-0.79. The fused 8-row node (F32 gate/up) agrees with ExLlamaV3's 8-token
  decode (matched 0.364); the per-projection 8-row product does not (1.016).
- The prompts sit in a low-likelihood regime for every engine: on the `<bos>` document the BF16
  truth's mean NLL is 5.94 nats (top-1 agreement with the text 0.35), with confident repeated
  wrong predictions (NLL 18-22 on plain English), so the gate statistics are dominated by
  low-probability tokens where small numeric differences move NLL by nats.

## The bimodal first-phase prompt (recorded 2026-11-15, before `quality_turn_format`)

The lead: per projection at 8 rows, base is 1.016 from ExLlamaV3's c8 on the first phase's matched
check while the fused node is 0.364. Findings, from the recorded g41 dumps:

- **The per-projection path takes F32 inputs.** The IR's MoE stream is F32 and base lowers every
  routed product to `exl3.device.moe.matmul_id.f32_input` (`run.sh plans base g41`, job `d2f2-turn`
  step 1: 4,884 nodes); its operand rules (`kF32RoutedRules`) fix the input at F32 and allow an F16
  or F32 output, and the census names implementations, not the output encodings, so whether any
  routed output is F16 is not shown here. The trellis kernels' own inputs are RN-converted F16, as
  in ExLlamaV3 and the fused node (`x_half`). `Exl3MatMulIdRoutedGemmaShapesMatchReference` checks
  the routed product at 1, 8, 64 and 512 rows on Gemma's shapes against a CPU decode of the same
  weights (per pair rel_rms below 3.2e-3, overall 1.5e-3).
- **Native's two modes are the truth's two modes.** By mean |dNLL| against each dump: native at
  2, 4, 8, 128 and 512 rows per projection is 1.14-1.21 from the sdpa truth but **0.92-0.95 from
  the eager truth**; native at 1, 16, 32, 64 and 256 rows, the fused node at 1 and 8 rows and all
  eight ExLlamaV3 geometries (c0-c512) are 0.72-0.82 from sdpa and 1.22-1.33 from eager. The two
  BF16 truths differ by 1.23 (attention kernel only). The mode does not follow precision or row
  count (2 and 4 rows sit with 512, 16 and 256 with 1).
- **It is not set at the first tokens.** Bad-mode b8 and good-mode 16-row runs are identical at
  positions 1-11 and first differ by more than 0.05 nats at position 20; by 64-position windows the
  bad mode's excess over the sdpa truth appears from position 128 on (reviewer's recomputation).

Conclusion: no precision defect is found in the per-projection path; on this degenerate prompt small
arithmetic differences pick one of two attractors that the truth itself shows under a
kernel change. Its matched check against c8 measured agreement with ExLlamaV3's own fused kernel,
which the fused node ports. No fix and no new unit test (there is no defect for one to catch).

## Turn-format results (`quality_turn_format`, main 90f613b1)

Jobs `d2f2-turn` / `d2f2-turn2` on spark (2026-11-15). Five texts (F16's document and the four
-docs documents), each scored as Gemma 4's own model turn after `<bos>` and `GEMMA4_TURN`; 5,115
text rows. Bounds were written before any native `-turn` dump: truth spread
(`bounds-MODEL-truthspread-turn-text.json`) and matched (`bounds-MODEL-matched-turn-text.json`).
The truth is stable in this regime: eager against sdpa is 0.106 / 10 / +0.28% (raw text: 1.23).

| | truth-spread bound | ExLlamaV3 c0/c512/c64/c8 vs truth | matched bound (ExLlamaV3 pairwise) |
| --- | --- | --- | --- |
| g41 | 0.194 / 90 / 0.912% | 0.190/83, 0.187/76, 0.187/80, 0.188/76 | 0.057 / 7 / 0.162% |
| g254 | 0.485 / 515 / 2.169% | 0.480/510, 0.481/505, 0.481/508, 0.478/506 | 0.048 / 6 / 0.302% |

Native (mean |dNLL| / hard / PPL change; matched against ExLlamaV3 at the matching geometry, 1 row
against c8). Base and new are the same plan at 512 and 64 rows.

| model, arm | vs truth (governing) | matched |
| --- | --- | --- |
| g41 b512 / b64 / b8 / b1 | 0.1866/77/-0.63%, 0.1877/86/-0.64%, 0.1865/77/-0.85%, 0.1875/81/-0.63% | 0.061/4, 0.062/8, 0.061/2, 0.058/6: all F |
| g41 n8 / n1 | 0.1855/81/-0.60%, 0.1875/81/-0.51% | 0.061/6, 0.060/5 (PPL 0.24%): F |
| g254 b512 / b64 / b8 / b1 | 0.4794/507/+1.37%, 0.4796/508/+1.38%, 0.4795/512/+1.41%, 0.4803/505/+1.43% | 0.051/5, 0.050/4, 0.051/4, 0.051/2 (PPL 0.17-0.44%): all F |
| g254 n8 / n1 | 0.4794/512/+1.47%, 0.4785/506/+1.36% | 0.050/3, 0.050/0 (PPL 0.38-0.49%): F |

- **Truth spread: every arm and chunk passes on both rates**, and native's distance to the truth
  sits inside ExLlamaV3's own range across its geometries (g41 0.1855-0.1877 against
  0.1866-0.1899; g254 0.4785-0.4803 against 0.4783-0.4812).
- **Matched: every cell fails**, mostly on mean |dNLL| (g41 0.058-0.062 > 0.057, g254
  0.050-0.051 > 0.048), some on hard mismatches (g41 b64 8 > 7) or PPL. `quality_matched`'s branch
  (native closer to the truth than ExLlamaV3 at that geometry) excuses g41 b512, b8, b1, n8, n1 and
  g254 b512, b64; it leaves g41 b64 (0.1877 vs 0.1866) and g254 b8, b1, n8, n1 (0.4785-0.4803 vs
  c8's 0.4783) unexcused, by 0.0002-0.0020 nats.
- Measured beside it (mean |dNLL| only): native's distance to ExLlamaV3 is the same at every chunk
  and against every ExLlamaV3 geometry (g41 0.058-0.063, g254 0.050-0.053), and native's own spread
  across its chunks (b512 against b1/b8/b64/n8: g41 0.037-0.043, g254 0.033-0.037) is smaller than
  ExLlamaV3's (0.044-0.057). No chunk or arm stands out.

**Status at the time:** not claimed under `quality_turn_format` as written; the orchestrator's
ruling follows.

## Orchestrator ruling (2026-11-15)

The `quality_turn_format` addendum's matched check (native against ExLlamaV3 at matched geometry)
failed in all 16 cells (g41 0.058-0.062 against the 0.057 bound; g254 0.050-0.051 against 0.048).
Its excuse branch (native closer to the truth than ExLlamaV3 at that geometry) left g41 b64/n64 and
g254 b8/b1/n8/n1 unexcused, by 0.0002-0.002 nats.

The orchestrator ruled under AGENTS.md rule 11 (gates measure quality, not agreement with one
engine's arithmetic; re-gate on quality when a gate measured agreement) that the matched check is an
agreement check and that the truth-spread check governs. All 16 cells pass the truth-spread check:
g41 native 0.1855-0.1877 against the 0.194 bound (ExLlamaV3 0.1866-0.1899); g254 native
0.4785-0.4803 against 0.485 (ExLlamaV3 0.4783-0.4812); the truth itself (eager against sdpa) is
0.106 / 10 / +0.28%. Native's chunk spread (0.033-0.043) is smaller than ExLlamaV3's geometry spread
(0.044-0.057), and native is no farther from the truth than ExLlamaV3's worst geometry in any cell.
The matched-check failure stays recorded as a failure of that check; prereg.json is unchanged.

## Serving fix found by the speed job: routed pairs above 4,096

The first speed start (`run.sh batch`, 4 slots) refused to serve: a 1,024-row step routes
8 × 1,024 = 8,192 pairs and `kMaxRoutedPairs` (4,096, an llmp-only constant; upstream's `exl3_mgemm`
has no batch bound) left `MUL_MAT_ID` without an implementation. The bound is now the products'
int indexing (INT32_MAX / 128; every call still checks pairs × k and pairs × n against INT32_MAX),
and `Exl3MatMulIdRoutedGemmaShapesMatchReference` adds 1,024-token cases (8,192 pairs) at the three
MCG rates (job `d2f2-rt2`, both trees, pass). Quality runs used at most 512 rows (4,096 pairs), so
their plans are unchanged by it.

## Speed (job `d2f2-speed4`, spark, 2026-11-15)

Medians of 3 [min-max] in tokens/s; C1 decode 64 tokens after 512 / 8,192, C1/C2/C4 decode 128
tokens after 1,024 (aggregate); ExLlamaV3 v1.6.6's generator on the same IDs (128 tokens in every cell).

| model, cell | base (per projection) | new (fused 1-8 rows) | new / base | ExLlamaV3 | new / ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| g254 C1 decode @512 | 44.1 [43.2-44.6] | 66.7 [64.3-67.7] | 1.51x | 74.2 | 0.90 |
| g254 C1 decode @8192 | 41.8 [41.4-42.6] | 61.8 [58.4-63.7] | 1.48x | 68.4 | 0.90 |
| g254 C1 / C2 / C4 @1024 | 44.2 / 56.3 / 67.7 | 66.2 / 104.1 / 162.7 | 1.50x / 1.85x / 2.40x | 72.0 / 116.2 / 178.0 | 0.92 / 0.90 / 0.91 |
| g254 prefill 512 / 8192 | 99.1 / 98.9 | 100.0 / 99.2 | 1.0x | 686 / 1422 | 0.15 / 0.07 |
| g41 C1 decode @512 | 41.2 [40.2-41.4] | 57.6 [57.4-59.6] | 1.40x | 63.1 | 0.91 |
| g41 C1 decode @8192 | 38.9 [38.0-40.1] | 50.3 [34.8-58.0] | 1.29x | 58.9 | 0.85 |
| g41 C1 / C2 / C4 @1024 | 41.1 / 53.6 / 67.5 | 57.6 / 90.6 / 140.1 | 1.40x / 1.69x / 2.08x | 61.4 / 98.8 / 151.0 | 0.94 / 0.92 / 0.93 |
| g41 prefill 512 / 8192 | 99.3 / 98.9 | 99.8 / 98.9 | 1.0x | 610 / 1388 | 0.16 / 0.07 |

- **Fusion:** it wins in every decode cell on both rates (1.29x-2.40x, ranges apart; the speed-feature
  rule's >= 1.05x and the prereg's +3% / -2% both hold), and prefill (no fused node above 8 rows) is
  unchanged. Adopted, as registered (1-8 rows; per projection above).
- **Against ExLlamaV3 (D-085, 0.90x):** decode sits at 0.85-0.94x (g254 C1 @512, @8192 and C2 at
  0.90, g41 C1 @8192 at 0.85, its range 34.8-58.0 is noisy); prefill is 0.07-0.16x: native prefill
  stays near 99 tokens/s at every depth (the routed products run as one-row GEMVs per pair). Both are
  open speed items (prereg: they do not block the quality claim or the fusion's adoption).
- `greedy_ok` (batched against solo greedy text, an agreement check, never governing) is false in
  some batch cells of both arms (new g254 C2; base g254 C4, g41 C2 and C4).
