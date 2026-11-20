<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# X3K2: EXL3 decode products against ExLlamaV3, per kernel (M3.5, 2026-11-20)

Q35-C7 put Qwen3.8-27B EXL3 3.0 bpw's C4 product gap (3.4 ms a step) on the
28 K2 products that run upstream's GEMV. This slice diffed every product
kernel against what ExLlamaV3 v1.6.6 actually launches at the same shapes,
screened the plans per product on the GB10, and changed two plan rules,
generically by rate and shape. Bounds and decision tree: `prereg.json`
(written before the gates, with two quality addenda written before the dumps
they govern).

## Census (x3k2-census1/2, spark-b; main d9d91f90, refbuild 29951e17)

`run.sh exl3-census` (ExLlamaV3 with its graphs under torch.profiler; the
window holds about 10 decode steps, scaled by its 60 GDN beta/alpha launches
against 48 layers) and `run.sh nsys` (native, 24 steps). C4, 1,024-token
prompts, ms a step:

| | Native 3.0 | ExLlamaV3 3.0 | Native 4.0 | ExLlamaV3 4.0 |
| --- | --- | --- | --- | --- |
| K3 products | 37.45 (297, all 16x32x256) | 35.97 (16x16x512, 48 blocks) | | |
| K4 products + head | 8.67 | 8.98 | 62.6 (16x32x256) | 62.5 (16x16x512) |
| K2 products | 3.62 (GEMV, narrow and wide) | 3.69 (GEMV, narrow and wide) | | |
| GDN recurrence | 4.43 (F32 state) | 1.77 (FP16) | 4.42 | 1.77 |
| beta/alpha products | 0.72 (two) | 0.36 (one) | 0.76 | 0.37 |
| Kernel busy | 58.9 | 53.8 | 71.8 | 67.6 |

- **K2 is not the gap:** ExLlamaV3 also runs upstream's GEMV for its K2
  products (24 wide, 5 narrow, 3 wide F32 a step) and they cost what native's
  cost. Q35-C7's attribution compared step totals.
- **The K3 tile is:** ExLlamaV3's autotuner (`CoopKernelAutotuner`) picks
  16x16x512 at 48 blocks for every K3 product; native's `DefaultGemmPlan`
  (D2f-1c) breaks the equal-area tie with 16x32x256 toward more columns.
- At 4.0 the products are at parity although ExLlamaV3 takes 16x16x512 there
  too (the two tiles tie at 4 bpw, below).
- The rest is outside the products: the F32 GDN state (Q35-C8's F16 mode is a
  per-alias option, off by default; another slice) and the two beta/alpha
  products.

## Screens (`llmp_exl3_decode_screen`, x3k2-screen1..5)

`SCREEN_CHECK_ONLY=1 SCREEN_BATCHES=30` (this slice adds the batch count and
keeps both GEMV configurations): every 16-row tile at the full grid and both
GEMV configurations, 30 alternated batches of 40 launches over 256 MiB of
rotating weights, medians. 102 products (mul1, mcg, 3inst; 2-6 bpw; Qwen3.8
27B, Gemma 4 31B/26B, Muse, Mistral Small 4, Qwen2.5 shapes and heads) at 1,
2, 4 and 8 rows. Findings on the GB10:

- **The tie:** 16x16x512 against 16x32x256 where both keep 16 column tiles
  (n >= 8,192): at 2-3 bpw the wider tile won on every product (1.013-1.049 on
  the K3 shapes, mcg and mul1); at 4-6 bpw it ranged 0.984-1.053 (4 bpw
  5,120 x 10,240 0.987-0.997, Gemma 4 26B's 5 bpw 2,816 x 8,192 0.984-0.999).
- **Upstream's GEMV envelope** (`exl3_gemv_cfg`, measured upstream on an RTX
  3090): its narrow configuration past one co-resident wave lost to the GEMM on
  every such product, 1.08-1.45x (at 2 bpw upstream takes it for every n up to
  8,192, e.g. 17,408 x 5,120 165 against 115 us; at 3-4 bpw where k <= 2,048);
  within one wave it wins or ties (6,656 x 256 1.3x, 2,048 x 1,024 1.09x). Its
  wide configuration at 2 bpw lost 1.012-1.20x to the GEMM at k 5,120-6,656; at
  4 bpw it is kept (896 x 151,936 1.09x faster than the GEMM).

`screen-changed.csv` (`screen_verdict.py` over screens 2-4) lists the 152
cells the two rules change (140 with the amended tie): every one is faster
than main's plan (medians, 1.012-1.453). The min-max ranges of the 30 batches overlap in 81 of them
(single outlier batches); the verdict rests on the medians.

## Levers (src/kernels/exl3/packed_tuning.cc, selected_source.cc)

1. `DefaultGemmPlan` on sm_121 takes the wider tile on the tie at 2 and 3 bpw
   where it keeps 24 column tiles (n >= 12,288; integer rates; 1 bpw,
   half-integer and 4-8 bpw keep D2f-1c's choice). Screen 5 (rows 12-128,
   the plan is row-independent) found the wider tile 1.015-1.065x at
   12,288-21,504 outputs at every row count but 0.973-0.998x at 8,192/10,240
   outputs at 12-64 rows, so the first rule (n >= 8,192) was narrowed. The
   plan stays row-independent and the multi-GEMM takes the same tile.
2. `DeviceDeclinesGemv`, in the generic source's GEMV predicate: on sm_121 the
   narrow GEMV past one co-resident wave and the 2 bpw wide GEMV from k 5,120
   are declined, so the packed GEMM takes the product. The pinned (frozen)
   profiles keep their GEMVs; where a pinned profile has no frozen record it
   falls back to `DefaultGemmPlan` and so to rule 1 (their Qwen2 0.5B shapes
   are 4 bpw or narrower than 8,192, so none moves).

## Gates (final rule; `gate.sh`, 3 rounds, arms rotated, decode tok/s median (range))

Both confirmation gates ran on the final rule (tie from n >= 12,288) built from the rebased tree
(main 9eb182ab plus this slice) against main's refbuild 29951e17 (d9d91f90) and ExLlamaV3 v1.6.6:

| Key | Arm | C1 | C2 | C4 | 8K C1 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.8 27B EXL3 3.0 (spark-b, x3k2-gate3b) | candidate | 19.31 (19.26-19.39) | 36.13 (35.99-36.33) | 66.99 (66.87-67.14) | 18.39 (18.33-18.46) |
| | main | 18.90 (18.85-18.93) | 35.54 (35.51-35.59) | 65.64 (65.59-65.81) | 18.09 (18.08-18.11) |
| | ExLlamaV3 | 17.50 (17.49-17.51) | 33.89 (33.86-33.91) | 73.42 (73.31-73.48) | 16.89 (16.89-16.92) |
| | cand / main | 1.022 | 1.016 | 1.020 | 1.016 |
| | cand / ExLlamaV3 (main) | 1.103 (1.080) | 1.066 (1.049) | 0.912 (0.894) | 1.089 (1.071) |
| Gemma 4 31B EXL3 2.0 (spark, x3k2-gateg3) | candidate | 19.98 (19.82-19.99) | 34.90 (34.90-35.20) | 60.40 (60.24-60.67) | 18.70 (18.22-18.73) |
| | main | 17.42 (17.31-17.44) | 31.12 (31.09-31.24) | 54.24 (54.12-54.34) | 16.58 (16.57-16.64) |
| | ExLlamaV3 | 19.99 (19.98-19.99) | 34.51 (34.43-34.52) | 58.64 (58.59-58.73) | 18.99 (18.98-19.01) |
| | cand / main | 1.147 | 1.121 | 1.114 | 1.128 |
| | cand / ExLlamaV3 (main) | 0.999 (0.871) | 1.011 (0.902) | 1.030 (0.925) | 0.985 (0.873) |

Every cell is disjoint from main's range and above it: no regression on either key. Qwen3.8 27B
3.0 is a paper cut by the owner's 2026-11-16 rule (products 1.012-1.45x, end to end 1.016-1.022x,
no cell slower than main's range); Gemma 4 31B 2.0 clears the 1.05x speed-feature bar on every
cell. The earlier rule (n >= 8,192) measured 1.019-1.026x (3.0, x3k2-gate3) and 1.108-1.151x
(Gemma, x3k2-gateg2); narrowing it to 12,288 left 3.0 at 1.016-1.022x and Gemma at 1.114-1.147x. Qwen3.8 27B EXL3 4.0: all
its tensors are 4 bpw (one 6 bpw head), so neither rule moves a plan; its teacher-forced logits
are identical to main's (1,023 targets), so it has no gate.

## Quality

**Qwen3.8 27B EXL3 3.0 (F17's dumps and bounds).** Teacher forcing at 512-row chunks never reaches the
packed decode products (the candidate's dumps equal main's), so the decode path was dumped at chunk 1
(short, 1,023 targets) and chunk 4 (depth, 9,215 targets), candidate and main same-day. Against
ExLlamaV3 (governing, F17's bounds files) both pass: short mean |dNLL| 0.0048, depth 0.0073, 0 hard.
Against the BF16 truth the preregistered criterion (candidate <= the maximum distance of main's
same-chunk dump and ExLlamaV3's three geometries, on mean |dNLL|, hard and |PPL delta|) is missed on
the depth mean by 7.5e-5 and was missed on the earlier rule by 1 hard mismatch; F17's own main fails
the degenerate `truth_verdict` the same way (the reference's hard self-pair spread is 0). The bisect
(x3k2-q5; the final-rule candidate and runtimes built with one rule each, depth, chunk 4):

| Depth chunk 4 against the BF16 truth | mean \|dNLL\| | hard | \|PPL delta\| % |
| --- | --- | --- | --- |
| main (same day) | 0.206742 | 377 | 3.620 |
| candidate (both rules, final) | 0.206817 | 377 | 3.617 |
| tile rule only | 0.206776 | 379 | 3.618 |
| GEMV rule only | 0.206804 | 377 | 3.615 |
| main at chunk 512 (a different arithmetic geometry of the same plans) | 0.206840 | 377 | 3.621 |
| ExLlamaV3 uncached / chunk 512 / chunk 64 | 0.206582 / 0.206714 / 0.206583 | 376 / 378 / 378 | 3.601 / 3.599 / 3.596 |

Decision (prereg decision tree, rule 11): neither rule is responsible beyond the run-to-run spread
the baseline itself shows. Main's own two chunk geometries differ by 9.8e-5 in mean |dNLL|, more than
the candidate's 7.5e-5 excess over the maximum; the candidate's mean lies between main's chunk 4
and chunk 512 dumps. Its hard count (377) is inside the spread (376-378), and its |PPL delta| is
below main's. Each rule alone moves the mean by 3.4e-5 (tile) and 6.2e-5 (GEMV) in the same
direction and neither moves it past main's own geometry spread, so no lever is dropped. The
`<= max` criterion on five dumps is an extreme-value statistic that 1e-4 of arithmetic variation
trips; it is reported as missed by 7.5e-5 on one metric, and not loosened. Short (chunk 1): candidate
0.17229 against main 0.17220 mean |dNLL|, 32 hard both, inside the spread of main and ExLlamaV3's
geometries.
Accepted (orchestrator, 2026-11-20): the miss is within main's own geometry spread on the same
axis, so under rule 11 (quality against truth within its measured variance) X3K2 lands with it
recorded here rather than dropping either rule.

**Gemma 4 31B EXL3 2.0 (gq.sh, x3k2-gq3; no Gemma EXL3 gate existed: D2f-1c's raw-text one sat 0.27
nats from ExLlamaV3 in both arms).** The scored text is the first 1,023 corpus IDs inside Gemma 4's own
model turn after `<bos>` (D2f-2's `quality_turn_format`, RE-056), candidate and main at 1-row steps
(every target through the decode plans), the BF16 truth (transformers, google/gemma-4-31B-it, sdpa)
and ExLlamaV3 v1.6.6 on the same checkpoint. A first attempt on raw text after `<bos>` left every
engine at a mean NLL of 9-10 nats (truth 8.7) and was replaced before it was scored (prereg
`amended_before_scoring`). Distances to the truth (the engine's NLL there: truth 3.490, ExLlamaV3
3.726, main 3.725, candidate 3.725):

| Distance to the BF16 truth, 1,023 text targets | mean \|dNLL\| | hard | \|PPL delta\| % |
| --- | --- | --- | --- |
| candidate (final rule) | 0.90180 | 203 | 26.52 |
| main | 0.90187 | 203 | 26.54 |
| ExLlamaV3 | 0.90308 | 200 | 26.63 |
| tile rule only (its dump is bit-equal to main's: 1-row products are GEMVs) | 0.90187 | 203 | 26.54 |
| GEMV rule only | 0.90155 | 203 | 26.54 |

The candidate is within the spread of main and ExLlamaV3 on every metric (and at or below main's
distance on mean and PPL): pass. The 2.0 bpw checkpoint sits 0.9 nats from the truth in every engine
(quantization, not this slice); the slice does not move it. The tile rule does not touch this gate's 1-row products; at batch it rests on the screened
products (every changed cell faster) and the speed gate's batched-against-solo greedy check, which
held in all 9 candidate C1/C2/C4 batches (3 rounds; main's too), and 3.0's tile on the decode dumps
above (tile-only mean +3.4e-5, inside main's geometry spread).

## Checks (rebased onto main 9eb182ab; spark-native on both Sparks)

- Build: spark-native, whole tree, spark (x3k2-buildf) and spark-b (x3k2-buildb).
- Shared `-LE 'models|timing'` set (spark-b, x3k2-shared, `--shared --mem 48G`, ctest -V to a
  file): 100% of 5,125 passed, 3 disabled (the `Timing*` tests); the one `Skipped`
  (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, "the media module decodes these")
  is a media-profile test outside this slice. `Exl3Validate|Exl3Selected`
  inside it: 43 tests, 43 passed (the suites that carry this slice's `tests/unit/exl3_validate_test.cc` changes).
- EXL3 `models` tests (spark-b, x3k2-models, `--gpu-functional --mem 40G`): 25 of 25 passed
  (`Exl3Trellis*` 8, `Exl3TrellisSelection`, `ComponentRunnerExl3Inputs`, `ComponentRunnerExl3Gpu`,
  `M35RealWeights*` incl. the EXL3 decode against ExLlamaV3's reconstruction on real tensors,
  `ImportRealArchives*` (all archived EXL3 checkpoints, Gemma 4 dense and MoE), the Muse, Mistral
  KVB and EXL3 import fixtures).
- Gates: x3k2-gate3b (spark-b) and x3k2-gateg3 (spark), `--gpu`; quality: x3k2-q5 and x3k2-gq3
  (spark, `--gpu-functional`). The earlier-rule gates (x3k2-gate3, x3k2-gateg2) and the chunk-512
  and short dumps are in the sections above.
