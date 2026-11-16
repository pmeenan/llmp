<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-1c: EXL3 decode takes the larger 16-row tile

Slice D2f-1c of M3.5 (2026-11-16): Muse Glimmer 30B EXL3 dense decode was
-20% against ExLlamaV3 v1.6.6 (D2f-1). Bounds and the decision tree were
registered in [prereg.json](prereg.json) after the discovery screen and
before any end-to-end run; [run.sh](run.sh) is every step's command. All
runs on spark-b, exclusive, page cache dropped (spark-job, then
`run.sh drop` before every arm); `main` is the refbuild of `ba2a56c8`.

## Where the 20% went

At decode the generic EXL3 source (every EXL3 checkpoint without a pinned
tuning profile: all of them but the Qwen2.5 0.5B fixtures) launched every
packed product on upstream's smallest tile, 16x16x128 (shape 1), at the full
co-resident grid: `DefaultGemmPlan`'s cost model counts each block's serial
work, which is the same for every 16-row tile, and the tie went to shape 1.
ExLlamaV3 autotunes the shape and grid of each product at first use
(`CoopKernelAutotuner`, `exl3_gemm.cu`), and its picks are the larger tiles.
`llmp_exl3_decode_screen` (new; `benchmarks/exl3_decode_screen.cc`) times
every plan the generic source can launch for one product at decode rows,
over 256 MiB of rotated weight copies so no product is served from L2.
On the discovery run (`d2f1c-screen2`, before the change) shape 1 was
1.05-1.50x slower than the best plan on every product of 16 or more column
tiles; Muse's gate/up/down (6,656 x 19,968, 19,968 x 6,656, mul1 4 bpw)
1.19-1.23x, its q/o 1.08-1.13x, Gemma 4 31B's 3.0 bpw products 1.23-1.50x.
Summed over Muse's 52 layers this was about 15 ms of the 77 ms token.

## Change

`DefaultGemmPlan` (`src/kernels/exl3/packed_tuning.cc`), GB10 only: the
16-row tile is the largest tile with at least 16 column tiles, the one with
more columns on a tie; else the one with the most column tiles, the larger
on a tie. The grid stays min(co-resident, slices). It depends on k and n
only (row-invariant plans stay row-invariant); the 32/48/64-row tiles past
16 rows keep their passes rule; the multi-GEMM takes the same tile
(Amendment 1). Other devices (the RTX 3080 Ti, sm_86) keep the old choice:
the rule was measured on the GB10 only (review finding).

## Amendment 1 (2026-11-16, after the first models-test run)

prereg.json's `change` says the rule applies to single products, "not the
multi-GEMM". The first run of the EXL3 `models` tests (`d2f1c-models`, spark)
failed `ComponentRunnerExl3Gpu.Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput`:
its row-invariance check requires the multi-GEMM's output to equal the single
product's bit for bit per matrix (2.73556614 against 2.73557115 at leg 0,
row 0), and with the single product on the new tile and the multi-GEMM on the
old one the two summed in different orders. The test was not changed; the
multi-GEMM now takes the same 16-row tile as the single product
(`DefaultGemmPlan` computes it for both; the multi-GEMM keeps its own
concurrency rule). The multi-GEMM runs in the generic source only for routed
expert products below the grouped prefill's crossover (`exl3.device.moe.matmul_id`,
fewer than 4 pairs an expert) and where a plan asks for the paired product;
decode of Muse and Gemma 4 31B has none (plan census), and Gemma 4 26B-A4B's
decode MoE is the fused routed-experts node (1-8 rows). Its speed is covered
by one added cell, registered here before it runs: Gemma 4 26B-A4B 4.10 bpw
(g41) prefill of 1,024 tokens at 32-row chunks (`run.sh chunked ARM g41 32
1024 3`, 256 routed pairs a chunk, about 2 an expert: the per-pair multi-GEMM
path), main against new alternating, exclusive; rule as the prereg's
regression rule (new no slower than main beyond main's min-max range).

## Part level (`d2f1c-screen3`, the new build)

Per product, the new plan against the old (16x16x128 at 48 blocks) in the
same run, medians of 5 batches of 40 launches [min-max], at 1, 2 and 4 rows:

| Product (codebook, bpw, k x n) | New tile | Old / new | Ranges |
| --- | --- | --- | --- |
| Muse q, gate (mul1 4, 6,656 x 4,096) | 16x32x256 | 1.06-1.08x | disjoint at 1 and 4 rows |
| Muse o (mul1 4, 4,096 x 6,656) | 16x32x256 | 1.10-1.11x | disjoint |
| Muse gate/up (mul1 4, 6,656 x 19,968) | 16x32x256 | 1.08-1.12x | disjoint |
| Muse down (mul1 4, 19,968 x 6,656) | 16x32x256 | 1.05-1.08x | disjoint |
| Muse head (mul1 6, 6,656 x 202,112) | 16x32x128 | 1.00-1.01x | overlapping |
| Gemma 4 31B 3.0 bpw (mcg 3; q, kv, o, gate/up, down, global q/o) | 16x32x256 | 1.22-1.43x | disjoint |
| Gemma 4 heads (mcg 6, 5,376 / 2,816 x 262,144) | 16x32x256 | 1.03-1.06x | disjoint |
| Gemma 4 26B-A4B attention, shared MLP (mcg 4) | 16x32x256 / 16x32x128 | 1.03-1.05x | mixed |

At 8, 12 and 16 rows (`d2f1c-screen5`, review finding: the plain GEMM also
takes 9-16 rows) the new plan is 1.00-1.41x the old; one product reads
slower, Gemma 4 26B-A4B's 2,816 x 4,096 at 16 rows (36.4 against 35.7 us,
ranges 36.2-46.6 and 35.6-38.8, overlapping). The large heads gain 1.00-1.03x
at every row count (the Muse head's ranges overlap): those products are
not part-level wins, only no losses.

At 1-4 rows no product is slower. Muse's k/v (n 256) stay on upstream's GEMV. The new
plan is not the best one: 16x16x512 or a 40-46-block grid is up to 1.07-1.11x
faster still on the widest products (follow-up, not taken: a grid rule needs
its own screen).

## End to end (`d2f1c-speed-muse`, `d2f1c-s2`)

Decode tokens/s, medians [min-max]; C1 at 8K over 64 tokens (3 repeats x 2
jobs an arm), C1/C2/C4 after 1,024-token prompts over 128 tokens (one cell a
job, 2 jobs an arm); arms main, new, new, main; ExLlamaV3 v1.6.6
(`exl3_speed.py`, same IDs) 3 repeats.

| Model | Cell | main | new | ExLlamaV3 | new / main | new / ExLlamaV3 |
| --- | --- | --- | --- | --- | --- | --- |
| Muse 30B (mul1 4.0) | C1 @8K | 12.53 [12.49-12.76] | 13.95 [13.87-14.05] | 15.72 | **1.113** | **0.887** |
| | C1 @1K | 13.08 | 14.56 | 15.94 | 1.113 | 0.914 |
| | C2 @1K | 25.23 | 28.09 | 30.49 | 1.113 | 0.921 |
| | C4 @1K | 49.27 | 54.64 | 60.02 | 1.109 | 0.910 |
| Gemma 4 31B (mcg 3.0) | C1 @8K | 11.24 [11.08-11.37] | 13.97 [13.81-14.07] | 15.32 | **1.243** | 0.912 |
| | C1 @1K | 11.58 | 14.26 | 15.91 | 1.231 | 0.896 |
| | C2 @1K | 21.65 | 26.61 | 29.90 | 1.229 | 0.890 |
| | C4 @1K | 38.68 | 46.35 | 52.01 | 1.198 | 0.891 |
| Gemma 4 26B-A4B (mcg 4.10, MoE) | C1 @8K | 53.89 [51.76-56.30] | 54.83 [52.66-57.50] | 59.05 | 1.018 | 0.929 |
| | C1 @1K | 57.92 | 58.66 | 61.61 | 1.013 | 0.952 |
| | C2 @1K | 86.80 | 88.55 | 99.04 | 1.020 | 0.894 |
| | C4 @1K | 132.16 | 133.65 | 150.95 | 1.011 | 0.885 |

Every new cell is faster than main, disjoint ranges for Muse and Gemma 4 31B;
Gemma 4 26B-A4B's dense products are a small part of its decode (the routed
experts run the fused node), its C1 @8K ranges overlap (rule: no cell slower
than main beyond its range; none is). Against ExLlamaV3 (D-085, 0.909) Muse
passes at 1K (C1 0.914, C2 0.921, C4 0.910) and fails at 8K (0.887); Gemma 4
31B passes C1 @8K only.

### What is left at 8K (Muse, `nsys` of one 8K request, the new build)

Decode step 71.1 ms (31 steps): the packed products 63.0 ms (313 launches),
the k/v GEMVs 2.2 ms, attention 3.3 ms (`flash_attn_ext_vec` 2.3, the
13 full-attention layers' `flash_attn_ext_f16` 0.6, combine 0.4), F32/F16
conversions 1.0 ms (418 launches: each product converts its F32 input),
norms, adds and scales 1.6 ms. From 1K to 8K Muse loses 0.6 tokens/s here
against 0.2 for ExLlamaV3. ExLlamaV3's per-kernel split was not obtained:
its decode runs in CUDA graphs and the image's `nsys` (2026.3, newer than
the Spark's host 2025.3, so the report is exported inside the image) traced
22 eager kernels only, with and without `--cuda-graph-trace=node`. The
remaining gap is therefore named from our side: the screens show the
products 1.0-1.11x off the best plan (about 3-5 ms of the 63), the input
conversions and attention at depth the rest.

## The multi-GEMM cell (Amendment 1, `d2f1c-x`)

Gemma 4 26B-A4B 4.10 bpw prefill of 1,024 tokens at 32-row chunks (the
per-pair routed multi-GEMM): main 98.7 [98.4-99.0] tokens/s, new 107.5
[107.0-107.9] (6 repeats an arm, alternating): 1.09x, disjoint. No regression.

## Quality (`d2f1c-q`, prereg `1423ff75…`)

ExLlamaV3's teacher-forced scores on 1,024 runtime-tokenizer IDs (1,023
targets) against native at 1-row steps (every scored row through the decode
products):

| Model | Arm | Hard | PPL change | mean \|dNLL\| | Rule |
| --- | --- | --- | --- | --- | --- |
| Muse | main, chunk 1 | 0 | -0.104% | 0.00508 | |
| | new, chunk 1 | 0 | -0.127% | 0.00549 | pass: bounds-short and <= 1.10 x main + 0.001 = 0.00659 |
| | new, chunk 4 | 0 | -0.095% | 0.00572 | pass |
| Gemma 4 31B 3.0 | main, chunk 1 | 52 | +4.25% | 0.27337 | fails bounds-short |
| | new, chunk 1 | 50 | +4.14% | 0.27350 | paired rule passes (0.3017); bounds-short fails as main does |

Muse passes. On Gemma 4 31B EXL3 both arms are 0.27 nats from ExLlamaV3
(prereg decision tree: the plan is not the cause, the old plan fails the
same way). The scored text starts without Gemma's `<bos>`, which D2f-2
found degenerate for Gemma 4 (its `-bos` phase); Gemma 4 31B EXL3 is not a
served checkpoint, and this divergence is recorded as open, not waived
(plan.md, D2f-1c).

## Screen benchmark notes

`llmp_exl3_decode_screen` fills the output with NaN before each validation
launch (review finding: a plan writing part of the output must not pass on
the previous plan's results). The first version of that fill
(`cudaMemset` on the legacy stream, unsynchronized) raced the provider's
stream and showed up to all outputs "unwritten" on large products at 2+ rows
(`d2f1c-probe`, `-probe2`); after a device synchronize every plan of every
probed case writes every output (`d2f1c-probe3`: 144 plans, Muse and Gemma
heads, 6,656 x 65,536, 2,048 x 202,112, 19,968 x 21,504 at 1-32 rows). The
first screen's GEMV mismatch (`d2f1c-screen1`) was the same kind of
artefact (validation against a different rotated weight copy, fixed before
`d2f1c-screen2`).

## Checks

- spark, final tree (`d2f1c-final`, spark-native): the shared
  `-LE 'models|timing'` set, 4,964 passed, 3 disabled (timing), 1 skipped
  (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`: the media module
  is built); EXL3 unit tests with `-V`: 94 passed, no gtest skips.
- spark, EXL3 `models` tests (`-R "Exl3|ComponentRunnerExl3|Exl3Trellis"`):
  17 of 17 on the amended tree (`d2f1c-models2`) and on the final tree with
  `-V` (`d2f1c-models3`), no skips. The first run (`d2f1c-models`) failed the
  multi-GEMM bit-identity check: Amendment 1.
- spark-b: `Exl3Validate` (21 passed) on the first tree; every speed and
  quality job above.
- Review: one adversarial review (opus). Findings taken: the rule limited to
  the GB10; the 8-16-row screen; the NaN fill; honest part-level ranges;
  comment accuracy. Left open: the per-product grid (up to 1.11x), F16
  outputs and half-bit mul1 unscreened (unit tests cover their correctness).
