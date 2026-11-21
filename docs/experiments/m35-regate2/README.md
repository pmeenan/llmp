<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# REGATE-2: Qwen3.8-27B EXL3 4.0 and 3.0 bpw on a 20-document gate (M3.5, 2026-11-21)

F10a/F11c ([report](../m35-f10a/README.md)) left `turboderp/Qwen3.8-27B-exl3` 4.0 bpw (`@113cf7ab`, artifact `132ed6a0`) and
3.0 bpw (`@86b95530`, `1eb70d53`) passing every speed cell against ExLlamaV3 v1.6.6 and missing only the PPL change, by
0.0015-0.013 points, on a bound whose truth eager-against-sdpa spread entered only as one candidate for the maximum. This
slice re-gates both exactly as G4-31's large-corpus gate did ([prereg-large](../m35-g4-31/prereg-large.json)). Tree: main
`f189cab3` (spark-native refbuild `044983654838dc41` of llmp-runtime; no code change before the dumps).
[prereg.json](prereg.json) was written before any ID file, prompt file, dump or bounds file; [run.sh](run.sh) is every step;
raw dumps stay outside Git, [results.json](results.json) holds the cells.

## Corpus, truth, references, bounds

- Rows: twenty documents of `<|endoftext|>` (248,044, the config's `bos_token_id`; the tokenizer has no bos token) plus 1,023
  of F17's Q-gate corpus IDs (`ids.i32`, sha `f9b22d93...`) at offsets 10,240 + 1,024 k, k = 0..19. F17 and F10a scored only IDs
  below 9,216, so no ID is shared. 20 x 1,023 = 20,460 scored rows (prompts sha `8cd1648d...`).
- Truth: transformers BF16 (`llmp-hf-reference:20261103`) on `Qwen/Qwen3.8-27B@37561816` (F10a's revision), sdpa-default
  (governing) and eager (its own variance). Reference: ExLlamaV3 v1.6.6 at F17's three geometries (c0 uncached, c512, c64).
- Bounds ([m35-g4-31/truth_spread_bounds.py](../m35-g4-31/truth_spread_bounds.py) `--truth-additive`, written before any native
  dump, never rewritten): mean |dNLL| = max(E, P, T) + S; hard rows and |PPL change| = max(E, P) + T + S.

| Quant | ExLlamaV3 vs truth (mean / hard / PPL %) | Pairwise max | Eager vs sdpa truth | Bound |
| --- | --- | --- | --- | --- |
| 4.0 | 0.1568-0.1581 / 323-336 / +2.369..+2.530 | 0.0147 / 1 / 0.157 | 0.0368 / 1 / +0.207 | 0.160 / 350 / 2.8983 |
| 3.0 | 0.3064-0.3067 / 1815-1822 / +3.034..+3.112 | 0.0101 / 1 / 0.076 | 0.0368 / 1 / +0.207 | 0.308 / 1830 / 3.397 |

## Result

Native (llmp-runtime f189cab3, one slot, F16 K/V) against the sdpa truth, mean |dNLL| / hard mismatches / PPL change %:

| Quant | n512 | n64 | n1 | Verdict |
| --- | --- | --- | --- | --- |
| 4.0 | 0.1570 / 323 / +2.485 | 0.1570 / 324 / +2.464 | 0.1572 / 326 / +2.510 | **pass** every statistic at every chunk |
| 3.0 | 0.3071 / 1811 / +2.948 | 0.3071 / 1818 / +2.937 | 0.3071 / 1813 / +2.927 | **pass** every statistic at every chunk |

Native sits inside ExLlamaV3's own range against the truth on hard rows (4.0 323-326 against 323-336) and 0.1-0.2 points of PPL
closer (3.0 +2.93..+2.95 against +3.03..+3.11); against ExLlamaV3 c0 native differs by 0.0102-0.0106 mean |dNLL|, 0-2 hard
rows, PPL -0.02..-0.10% (reported, not governing). F10a's PPL misses were the bound's margin, not native: the truth's
eager-against-sdpa PPL variance is 0.207% on these rows, now carried in full. No bound was edited and no second corpus drawn.

## Speed and approval

Speed is F10a's (same-day, 3 rounds, alternated, against ExLlamaV3 v1.6.6, main `f5849342`): 8K prefill 1.100x (4.0) and
1.315x (3.0), decode after 8K 0.962/1.092, C1 0.971/1.105, C2 0.976/1.062, C4 0.919/0.9093 (3.0 on the line, ranges disjoint).
The engine path for EXL3 is unchanged since (`f5849342`..`f189cab3` touches approvals, a boundary-check line and the MLX affine
grouped-vector gate only), so no speed rerun. Approved in `runtime/approvals.cc` as `qwen3.8-27b-exl3-4.0bpw` (artifact
`132ed6a0...`, inventory `25925d45...`) and `qwen3.8-27b-exl3-3.0bpw` (`1eb70d53...`, inventory `f47f105c...`), architecture
`qwen3_5`, container `exl3`, folds `norm.plus_one` and `ssm.a_neg_exp`, spec `24c44bd6...`, envelope 8,192 context and four
owners (the measured C1-C4 and 8K-prefill cells). `v1-ids.json` pins both artifacts.

## Checks

See the commit report: `approvals_test` and `ApprovalsModels` (58 of 58 `approvals|Approvals` tests) on spark-b, whose store
holds both artifacts (copied earlier over the direct link); the touched `models` tests below.
