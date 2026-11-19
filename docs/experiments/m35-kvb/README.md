<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KVB: split the merged MLA `kv_b` at import (M3.5, 2026-11-19)

D2f-2c left one per-step cost on Mistral Small 4 EXL3: the checkpoint stores a single merged
`kv_b` per layer (dense F16, each head's `nope` K rows then its `v` V rows), and the absorbed
decode form needs each head's K block transposed, so every decode step rebuilt `k_b` with a
`Cont(Permute)` in all 36 layers (about 20 us a layer, 0.72 ms of a 20.0 ms C1 step). GGUF
checkpoints already store `k_b`/`v_b`. The importer now splits a dense merged `kv_b` into those
roles (a lossless move of elements chosen by the role's declared transform, never by
architecture; fold `mla.kv_b_split`): `src/import/kv_b_split.{h,cc}`, `PartRoutePlan::KvbSplit`,
[engine-components.md](../../engine-components.md). A quantized `kv_b`, or any stage with one
unsplittable layer, a head or a checkpoint that also holds native `k_b`/`v_b`, stays merged.
Scripts: [run.sh](run.sh) (modes, data layout), [verify_split.py](verify_split.py); bounds written
before the runs: [prereg.json](prereg.json). Raw outputs stay on the Spark (not in Git).

## 1. Exactness: byte-equal

`verify_split.py OLD NEW` reads the artifact main imported and the one this tree imported: every
new `k_b` must be the old `kv_b`'s elements, each head's K block transposed, every new `v_b` the
V rows, and every other tensor byte-identical.

| artifact | host | layers split | other tensors | missing / extra / differing |
| --- | --- | --- | --- | --- |
| EXL3 2.03 (`c6936380`) | spark | 36 of 36 | 59,182 | 0 / 0 / 0 |
| EXL3 3.03 (`40f14dee`) | spark-b | 36 of 36 | 58,314 | 0 / 0 / 0 |
| EXL3 4.03 (`b322f515`) | spark-b | 36 of 36 | 57,874 | 0 / 0 / 0 |

Each split layer prints `ok blk.N.attn_kv_b.weight -> blk.N.attn_k_b.weight [32, 256, 64]
blk.N.attn_v_b.weight [32, 128, 256]` (shapes in the artifact's dimension order).

## 2. Plan

`--debug-plans` chat of a 24 KB prompt (m2): the 1-row decode plan loses 36 steps and 72
`ggml.cont` (the k_b relayout and its copy in each layer). The new binary on the old artifact
(`mixed`) still builds the merged path, so old artifacts keep running.

## 3. Decode A/B (spark, m2 = EXL3 2.03, `run.sh ab m2 1,2,4 3 kvb1`)

Three alternated main/new pairs (order flipping each pair), a fresh runtime each (4 slots, 8,192
context, the artifact's pages dropped first); `bench.py batch`: 128 decoded tokens after a
1,024-token prompt. main = refbuild `de090c96713dc708` (22bc161d, spark-native) on the artifact
main imported; new = this tree's spark-native on the re-imported artifact (same ID).

| cell | main tok/s (3 runs) | new tok/s (3 runs) | new / main |
| --- | --- | --- | --- |
| C1 | 57.2 / 56.4 / 57.2 | 60.3 / 59.1 / 59.0 | 1.033 |
| C2 | 85.9 / 85.1 / 84.5 | 88.0 / 87.9 / 87.7 | 1.033 |
| C4 | 123.6 / 122.6 / 122.8 | 125.9 / 125.4 / 125.0 | 1.021 |

All three ranges are disjoint. Solo greedy tokens are identical in all 6 runs (the arithmetic is
the same F16 operand; only where the transpose happens moved). Peak memory 64.3-64.4 GiB for both
arms. The change is speed-only (rule 11): it wins at 1.02-1.03x with disjoint ranges, below the
1.05x line, so the paper-cut clause applies: its own part (36 k_b copies of about 20 us, 0.72 ms
of a 20.0 ms C1 step, 3.6%) is removed from the plan entirely (section 2) and no cell regresses.

## 4. Prefill

Prefill of the 1,024-token prompt (same runs): C1 0.628-0.659 s main, 0.612-0.642 s new; C4
2.31-2.33 s main, 2.28-2.31 s new: neutral. The split adds a `k_b` `Cont(Permute)` (about 1 MB a
layer) to the expanded prefill form (kv_b read as k_b and v_b), so depth was measured
(`run.sh abdepth m2 7680 3 kvb1`, `--gpu`, one C1 request of a 7,680-token prompt then 128 decoded,
three alternated pairs, pages dropped first):

| arm | prefill s (3 runs) | prefill tok/s | decode tok/s | peak GiB |
| --- | --- | --- | --- | --- |
| main | 3.821 / 3.825 / 3.826 | 2,010 / 2,008 / 2,007 | 51.22 / 51.41 / 51.27 | 63.4-63.6 |
| new | 3.612 / 3.621 / 3.620 | 2,126 / 2,121 / 2,122 | 53.72 / 53.55 / 53.49 | 63.4-63.8 |

New prefills 1.056x faster at 7,680 (ranges disjoint; no regression beyond main's range) and
decodes 1.04x faster after 7,680 tokens.

## 5. Checks

- Shared set `-LE 'models|timing'` on the spark-native build: 5,103 of 5,103 passed (1 expected
  media skip).
- Review fixes: the pair's halves must carry equal geometry (`IndexedPartPlan`), a layer holding
  native `k_b`/`v_b` stays merged, every component site (heads, side) is walked, and tests for
  each, for a mixed Q8_0/F16 stage and for the normalized spec (`split_kv_b` true, fold recorded,
  spec validates) on the archived EXL3 2.03 checkpoint.
- Artifact IDs are stable (D-138); the content digest changed. The shared store's three EXL3
  artifacts were replaced in place by the new imports.
