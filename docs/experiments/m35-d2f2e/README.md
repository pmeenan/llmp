<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-2e: a heavy-expert tier in the fused EXL3 MoE prefill (M3.5, 2026-11-19)

D2f-2d's census ([../m35-d2f2d/README.md](../m35-d2f2d/README.md#4-census-at-2048-tokens-against-exllamav3-census))
put Gemma 4 26B-A4B EXL3's routed experts at 485 ms of an 818 ms prefill of 2,048 tokens, all in
`exl3_moe_kernel`, against ExLlamaV3's 154 ms of fused kernel plus 70 ms batched reconstruction
and 69 ms CUTLASS GEMM. This slice gives F8b's fused prefill MoE (`exl3.device.moe.fused`) the
tier ExLlamaV3 runs for its heavy experts. Script [run.sh](run.sh), summaries
[summary.py](summary.py), pre-registration [prereg.json](prereg.json) (written after the
exploratory threshold sweep, before the gate).

## 1. What ExLlamaV3 runs, and what we run now

ExLlamaV3 v1.6.6 (`exllamav3/modules/block_sparse_mlp.py`, `moe_batch_recon.py`): the caller reads
the expert counts to the host, runs every expert of at most `fused_rows` rows through
`exl3_moe_kernel` (`fused_rows` 256 with the mul1 codebook's 32/64-row tiles, else 128: MCG, so
Gemma 4 26B-A4B splits at 128), and the experts above it through its batched reconstruct tier:
groups of up to 16 experts within a 256 MiB weight budget, one reconstruct launch a projection
(folded Hadamards by default, `EXL3_MOE_RECON_FOLDED=1`), one strided-batched cuBLAS GEMM a
projection, slots summed by the same deterministic gather. In its census at 2,048 tokens that is
one group a layer (86 batched reconstructs over 29 layers, three projections each), so at most 16
experts a layer.

Ours ([heavy_moe.h](../../../src/kernels/exl3/heavy_moe.h), [heavy_moe.cu](../../../src/kernels/exl3/heavy_moe.cu),
patch [0012](../../../third_party/patches/exllamav3/0012-llmp-moe-heavy.patch)), with no host round trip:

- the fused launch's row tiers are clamped to the bound (`MoeFusedArgs::count_max`); every expert
  above it is the tier's;
- one block lists the heavy experts and their pointer tables from the fused preparation's counts;
- each heavy expert's input rows are gathered into its own F32 slot rows as two F16 slabs, rotated
  into gate's and up's bases as the fused kernel rotates them (suh, H128);
- per batch of list entries (128 MiB of gate and up weights, 16 experts at Gemma 4 26B-A4B's shapes), with a
  launch for every batch the call could fill: gate and up reconstructed in the rotated basis
  (`llmp_reconstruct_live_kernel`: a port of upstream's `reconstruct_batch_kernel`, exact in F16, skipping entries
  past the device-side count), one CUTLASS grouped GEMM for both (F16 out), the fused kernel's step
  between its products (output rotations, GLU, down's input rotation), down reconstructed, a
  grouped GEMM into the slots (F32), down's output rotation times the routing weight;
- the unchanged gather sums each token's slots in k order.

Two differences from upstream, both measured. Folded weights (upstream's default) round the
rotated weights to F16 and doubled the product's error in the unit test (relative RMS 1.4-1.8e-3
against the FP64 forward, above the routed products' 1.5e-3 bound); the rotated-basis form
measures 5.0-6.8e-4, below the fused kernel's 5.9-9.1e-4. And the bound: ours is measured on our
fused kernel, not upstream's (section 2).

The tier runs for a call when its tokens exceed the bound (a router's top-k experts are distinct,
so no expert holds more rows than tokens; without the tier the fused kernel takes every expert, so
a call is correct either way). Its scratch (gate/up outputs for the call's assignments and the
weight slabs) is charged in the operation's `scratch_bytes`.

## 2. Threshold sweep (spark, `--gpu` jobs `d2f2e-sweep`, `d2f2e-sweep2`, 2 runs an arm, exploratory)

`LLMP_DIAGNOSTIC_EXL3_MOE_HEAVY_ROWS=N` (0: no tier), C1 prefill tok/s (median of 2), context
40,960, default chunk (Gemma 4,096 rows; Mistral its own):

| Bound | g41 512 | g41 2,048 | g41 8,192 | m2 512 | m2 2,048 | m2 8,192 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (off) | 1,982 | 2,464 | 2,379 | 1,222 | 2,099 | 1,750 |
| 32 | 1,544 | 2,479 | 2,759 | 791 | 942 | 1,062 |
| 64 | 1,829 | 2,616 | 2,825 | 1,080 | 1,252 | 1,173 |
| 128 | 2,033 | 2,782 | 2,889 | 1,195 | 1,725 | 1,365 |
| 192 | 2,065 | 2,840 | 2,914 | | | |
| 256 | 2,055 | 2,866 | 2,913 | 1,178 | 2,002 | 1,608 |
| 384 | 2,013 | 2,828 | 2,900 | 1,199 | 2,067 | 1,703 |
| 512 | 1,942 | 2,795 | 2,856 | 1,198 | 2,089 | 1,738 |
| 768 | 1,933 | 2,695 | 2,802 | | | |
| 1,024 | | | | 1,205 | 2,084 | 1,751 |

MCG (Gemma, whose fused kernel runs every expert in 16-row tiles) peaks at 192-256 rows; mul1
(Mistral Small 4, 32/64-row tiles, four experts a token over 4,096 x 2,048 experts) gains at no
bound. Policy (`selected_source.h`): MCG 256, mul1 0 (off). Gemma's experts are skewed enough
that some exceed 1,536 rows of a 2,048-token call (a bound of 1,536 still gave 1.03x/1.11x at
2,048/8,192), so the tier fires at every measured depth.

## 3. Unit test (spark, `d2f2e-bu4`)

`ComponentRunnerExl3Gpu.Exl3FusedMoeCoopMatchesReference` gains four cases against the FP64
forward of the independent CPU trellis decoder (Gemma 4's geometry, W 2,816, F 768): four experts
of 72 rows above a bound of 60 beside seven of about 41 below it (MCG 4-bit, F32 input, an invalid
ID; mul1 2.5/3-bit, F16 input, tanh GELU), all 40 experts of 8 rows above a bound of 1 (three
batches of 15 with live experts, six empty), and MCG's policy bound at 264 rows an expert. Relative
RMS 6.84e-4, 6.85e-4, 5.23e-4 and 5.20e-4 (bound 1.5e-3, unchanged); each case's second run
repeats its output bit for bit. The F8b window case (264 rows, mul1) keeps the tier off and its
256 + 8-row windows. All 15 cases pass.

## 4. Speed gate

Pre-registered ([prereg.json](prereg.json)); spark `--gpu` job `d2f2e-gate2` (the final tree:
128 MiB weight batches) and `d2f2e-gate` (Mistral, and the first Gemma run with 256 MiB batches);
arms alternated new/main x3, one server start a run, the artifact's page cache dropped before each
start, context 40,960, 64 decoded tokens after each prefill; main = refbuild of 7b2d109f. Median
[min-max] tok/s ([speed-gate2.json](speed-gate2.json), [speed-gate1.json](speed-gate1.json)):

| Cell | main prefill | new prefill | new/main | main decode | new decode |
| --- | --- | --- | --- | --- | --- |
| g41 512 | 1,991.0 [1,979.7-1,994.4] | 2,082.9 [2,064.9-2,098.7] | 1.046 | 63.94 | 63.79 |
| g41 2,048 | 2,396.5 [2,388.8-2,415.3] | 2,789.5 [2,788.4-2,815.3] | 1.164 | 62.80 | 62.89 |
| g41 8,192 | 2,371.6 [2,370.4-2,384.6] | 2,931.8 [2,927.5-2,955.0] | 1.236 | 59.86 | 60.22 |
| g41 16,384 | 2,286.1 [2,280.7-2,295.2] | 2,807.0 [2,796.8-2,809.2] | 1.228 | 56.69 | 57.08 |
| g254 512 | 1,981.0 [1,962.4-2,024.7] | 2,061.4 [2,058.3-2,110.0] | 1.041 | 74.50 | 75.20 |
| g254 2,048 | 2,346.4 [2,340.2-2,350.8] | 2,804.9 [2,783.8-2,810.9] | 1.195 | 73.33 | 73.32 |
| g254 8,192 | 2,318.3 [2,313.6-2,323.9] | 2,933.7 [2,926.6-2,940.2] | 1.265 | 68.66 | 69.00 |
| g254 16,384 | 2,226.2 [2,220.4-2,227.7] | 2,797.5 [2,796.1-2,804.1] | 1.257 | 66.62 | 66.27 |
| m2 2,048 (gate 1) | 2,095.7 [2,093.3-2,096.3] | 2,097.8 [2,096.6-2,102.6] | 1.001 | 56.17 | 55.99 |
| m2 8,192 (gate 1) | 1,739.2 [1,738.4-1,745.0] | 1,739.8 [1,733.7-1,743.1] | 1.000 | 53.79 | 54.38 |

Every Gemma cell passes the speed-feature rule: 1.16-1.27x from 2,048 tokens, and at 512 tokens
1.04-1.05x with each arm's range apart from main's (the smaller-gain clause). Decode is unchanged
(0.99-1.01x, ranges overlapping where below 1). Mistral 2.03 (mul1, tier off) is inside D-085's
band. Peak memory (median of 3 starts): g41 35.25 against 35.02 GiB (+0.23), g254 25.21 against
24.93 GiB (+0.28), inside the 0.5 GiB bound. The first gate, with 256 MiB weight batches, had the
same speed (g41 1.03/1.17/1.23/1.23x, g254 1.03/1.19/1.27/1.25x) but raised g41's peak 0.67 GiB, so
the batch was halved before this gate; a row's arithmetic does not depend on the batching (the
unit test's outputs are identical).

## 5. Against ExLlamaV3 v1.6.6

spark-b, `--gpu` job `d2f2e-exl3b` (the staged checkpoints as temporary peer copies, released
after): ExLlamaV3's generator (D2f-2's `exl3_speed.py`, 3 repeats, 64 generated; its first
2,048-token repeat is a warm-up outlier, so medians) and this tree's new arm in the same job
(2 repeats), context 40,960 ([exl3-compare.json](exl3-compare.json)):

| Cell | ExLlamaV3 prefill | new prefill | new/ExLlamaV3 | ExLlamaV3 decode | new decode |
| --- | --- | --- | --- | --- | --- |
| g41 2,048 | 2,464 | 2,898 | 1.18 | 60.81 | 62.96 |
| g41 8,192 | 1,497 | 2,953 | 1.97 | 58.82 | 61.57 |
| g41 16,384 | 2,027 | 2,824 | 1.39 | 56.52 | 59.21 |
| g254 2,048 | 2,450 | 2,879 | 1.18 | 71.06 | 72.27 |
| g254 8,192 | 1,660 | 2,961 | 1.78 | 68.13 | 68.04 |
| g254 16,384 | 1,953 | 2,813 | 1.44 | 64.82 | 67.06 |

At 2,048 tokens, where D2f-2d left us at 1.01x/0.96x, we are 1.18x ahead.

Census, one 2,048-token prefill of g41 (nsys, spark-b, [census/native-g41-2048.txt](census/native-g41-2048.txt)):
prefill busy 691 ms (D2f-2d: 817). Routed experts per op, against ExLlamaV3's (D2f-2d census):

| Part | ours (ms) | ExLlamaV3 (ms) |
| --- | --- | --- |
| fused kernel (`exl3_moe_kernel`) | 187 (experts of at most 256 rows) | 154 (at most 128 rows) |
| reconstruction | 39 (`llmp_reconstruct_live_kernel`, rotated basis) | 70 (`reconstruct_had_batch_kernel`, folded) |
| GEMM | 77 (CUTLASS grouped: gate/up 47, down 30) | 69 (CUTLASS, cuBLAS batched) |
| rotations, gather, GLU | 20 input gather + rotation, 28 output rotation, 5 GLU | in the fold; index gathers |

The tier's rows cost 169 ms against ExLlamaV3's 139; the difference is the activation rotations
the rotated-basis form needs (about 48 ms), which buy its accuracy (section 1). The fused part is
33 ms above ExLlamaV3's with twice the row bound.

## 6. Quality (spark-b, `d2f2e-qprep`, `d2f2e-qnat`, `--gpu-functional`)

D2f-2d's checks with their committed bounds (prereg.json "quality"); the truth (transformers BF16
sdpa on `google/gemma-4-26B-A4B-it@4d7ae498`) and the prompts regenerated by D2f-2d's recipe;
reports in [quality/](quality). Every prompt of the turn set is 1,024-1,035 IDs: that is more than
the bound, which proves only the lowering condition (the tier is bound), not that an expert
crossed 256 rows (top-8 of 128 experts averages 64 rows an expert at 1,024 tokens). The long cells
(4,096-row chunks, 256 rows an expert on average) do exercise it; the turn cells mostly check
that the bound tier's launches leave the fused path's quality unchanged.

| Cell | native (mean abs dNLL / hard mismatches / PPL change) | bound | D2f-2d |
| --- | --- | --- | --- |
| g41 turn (5,115 targets) | 0.1864 / 83 / -0.654% | 0.194 / 90 / 0.912% | 0.1853 / 83 / -0.643% |
| g254 turn | 0.4802 / 500 / +1.656% | 0.485 / 515 / 2.169% | 0.4811 / 505 / +1.442% |
| g41 long (4,607 targets) | 0.8757 / 895 / +0.559% | 1.12 / 2,784 / 6.42% | |
| g254 long | 1.5397 / 1,631 / +6.124% | 1.915 / 4,902 / 16.85% | |

All pass. Mistral Small 4 EXL3 needs no gate: mul1's tier is off, its launches are main's.

## 7. Checks

- Unit: `ComponentRunnerExl3Gpu.Exl3FusedMoeCoopMatchesReference` 15/15 cases (spark, `d2f2e-bu4`, final tree).
- Shared `-LE 'models|timing'` set on the final tree (spark-b, `d2f2e-shared`, spark-native):
  5,109 of 5,109 passed; not run: `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`
  (skipped: the media profile is built) and three disabled timing tests.
- `-L models -R Exl3` (spark-b, `d2f2e-models2`, `--gpu-functional`): 18 of 18 passed, none skipped.
- `tools/llmp_boundaries.py`: 0 problems. clang-format (SDK) on the changed sources.
- The quality dumps (section 6) ran on spark-b's build before the weight batch was halved; a row's
  arithmetic does not depend on the batch (section 3's outputs are identical across the change).

## 8. Open

- mul1 (Mistral Small 4 EXL3) gains at no bound on this tier: its fused kernel's 32/64-row tiles
  are already efficient at the rows its 2,048-row chunks route (64 an expert on average), and each
  reconstructed expert is 4x Gemma's. A cheaper reconstruction (or the m-tiled fused kernel taking
  more rows) would be the lead, not a lower bound.
- The tier's GEMM is D2f-2b's CUTLASS sm80 `GemmGrouped` (64x128x32); ExLlamaV3 runs cuBLAS
  strided-batched GEMMs. Not compared per tile.
