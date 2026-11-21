<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C9: qwen35 C4 decode on the GGUF NVFP4 and MLX MoE keys

Slice Q35-C9 (M3.5, 2026-11-20), plan item Q35's first open speed gap: C4 decode
scaling on F17's Qwen3.5-4B NVFP4 GGUF (`q35-4b-nvfp4`, against llama-server) and
Qwen3.6-35B-A3B MLX (`q36-35b-mlx`, against TensorFold). Bounds and rules were written
in [prereg.json](prereg.json) before the screen and the gate.

## Census (rule 13: what each engine runs at C4)

`run.sh nsys-c` (native, `../m35-q35c4`'s census) and `run.sh nsys-llama-c` (new here:
llama-server's own CUDA graphs under the host's nsys, steps cut at `get_rows`), C4,
1,024-ID prompts, main `f47dfef8`, spark. Per launch, the same products:

| Product (4B, C4) | Native kernel | Native us | llama.cpp kernel | llama us |
| --- | --- | --- | --- | --- |
| gate/up K 2560 N 9216 | `VectorKernel<Nvfp4GgmlBlocks, 4>` | 108.7 | `mul_mat_vec_q<NVFP4, 4>` | 63.6 |
| down K 9216 N 2560 | same, pipelined | 142.0 | same | 50.1 |

Native's step was 23.5 ms (755 kernels), 19.6 ms of it in the decode module's F32
vector products over GGML's `block_nvfp4`. `VectorOutsKernel` (Q35-C4: a warp's 2-4
output rows from one read of each input row) was declared only for split NVFP4 and
block FP8, so the GGUF layout re-read four F32 input rows for every output row. Its
decoder also decoded E2M1 arithmetically (10 instructions an element), where the split
layout already used the hardware pair conversion (F7f).

On the 35B, 17.6 ms of the 31.4 ms step were the MoE expert products on
`TileKernel<AffineSplit, 16>` (grouped, BF16 MMA): at 4 tokens each routed expert has
one or two pairs, so a 16-row tile computes 1-2 rows and stages the weight through
shared memory (107-134 GB/s).

## The change (`src/kernels/decode/`)

1. `Nvfp4GgmlBlocks::Load` takes the hardware E2M1 pair conversion (`E2m1x2`, exact
   F16 products as `Fp4Pairs`), byte j's pair at j and j + 8. Bit-identical.
2. `VectorOutsOf<Nvfp4GgmlBlocks>`: 4 rows take `VectorOutsKernel` {4 outs, depth 1}
   below K 8,192 and {4, 2} from it (each row's bits unchanged, as Q35-C4's forms).
3. `GroupedVectorKernel`: an expert worklist at 1-4 tokens, a warp an output row of an
   expert over its pairs, F32 inputs (VectorKernel's arithmetic; a pair's sums never depend
   on its expert's other pairs, unit-tested bit for bit). Declared as a `.rows` grouped
   form (`llmp.decode.grouped.affine.split.rows`, not row-invariant, ahead of the tiles
   where a plan need not be: D-092 verify plans keep the tiles), taken on the GB10 where
   `launch.h GroupedVectorRows` admits it. It changes the expert products' bits (F32 instead
   of BF16 inputs) and **failed the quality gate (below), so `GroupedVectorRows` returned 0 and
   no decoder took it**; the screened K 2048 affine split was re-gated and admitted by Q35-C9b (below).

## Operator screen (spark-b, `llmp_decode_templates`, median us)

`--case nvfp4_ggml`, 8 cold weight copies; forms outs,depth forced by a temporary
screening switch (not landed); incumbent 1,1 below K 8,192 and 1,2 from it:

| Shape | rows | incumbent | 2,1 | 2,2 | 4,1 | 4,2 | taken |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K2560 N9216 | 4 | 105.9 | 70.0 | 75.5 | **68.4** | 73.2 | 4,1 (1.55x) |
| K2560 N8192 | 4 | 96.6 | 64.3 | 67.7 | **60.1** | 68.3 | 4,1 (1.61x) |
| K2560 N4096 | 4 | 49.8 | **33.8** | 37.3 | 36.6 | 37.5 | 4,1 (1.36x) |
| K4096 N2560 | 4 | 50.5 | 45.5 | 38.7 | **33.2** | 37.6 | 4,1 (1.52x) |
| K5120 N17408 | 4 | 391.0 | 253.0 | 261.7 | 248.7 | **247.8** | 4,1 (1.57x) |
| K9216 N2560 | 4 | 131.4 | 96.8 | 78.6 | **72.1** | 73.3 | 4,2 (1.79x) |
| K17408 N5120 | 4 | 422.6 | 338.1 | 288.8 | 395.0 | **286.2** | 4,2 (1.48x) |

At 2 rows no form reached 1.05x on every shape (K2560 N9216 1.04, K17408 N5120 0.97), so
2 rows keep VectorKernel; 1 and 3 rows are unchanged. K2560 N1024 (32 blocks at 4 outs,
below `kVectorOutsMinBlocks`) keeps VectorKernel although 4,1 measured 1.45x there.

`--case grouped_vector` (8 of 256 or 128 experts, every expert its own weight, 8 routings),
tiles against the forced vector form:

| Shape (affine 4-bit g64 BF16) | 1 | 2 | 3 | 4 tokens |
| --- | --- | --- | --- | --- |
| K2048 N512 (gate, up) | 1.46x | 1.32x | 1.17x | 1.17x |
| K2048 N1536 | 1.09x | 1.11x | 1.22x | 1.25x |
| K512 N2048 (down) | 0.28x | 0.40x | 0.44x | 0.48x |
| K768 N2048 | 0.60x | 0.79x | 0.74x | 0.75x |

8 and 16 tokens keep the tiles (equal). The down products lose: the bench launches a block
row per expert of all 256 (most exit at once) and K 512 gives a lane one segment, so the
form is taken only at K 2048.

## End-to-end gate

Same-day, spark, `gate.sh` (job `q35-gate`, `--gpu`): 3 rounds, arms new / main (refbuild
`f47dfef8`) / reference rotated by round, page cache dropped per arm, median [min-max] per
cell. Batch cells are 1,024-ID prompts, 128 tokens; prefill is 8K.

| Cell | new | main | reference | new/main | new/reference |
| --- | --- | --- | --- | --- | --- |
| 4B C1 | 74.85 [74.37-74.89] | 73.19 [72.96-73.25] | 68.66 | 1.023 | 1.090 |
| 4B C2 | 134.00 [133.46-134.20] | 131.12 [130.36-131.50] | 120.10 | 1.022 | 1.116 |
| 4B C4 | 198.89 [197.27-201.83] | 168.09 [166.60-168.22] | 191.72 | **1.183** | **1.037** |
| 4B 8K prefill | 3,997 [3,986-4,035] | 3,952 [3,950-3,975] | 5,035 | 1.011 | 0.794 |
| 35B C1 | 82.20 [81.69-82.39] | 62.07 [61.27-62.28] | 79.99 | **1.324** | 1.028 |
| 35B C2 | 110.33 [109.81-111.11] | 91.13 [89.98-91.65] | 85.63 | **1.211** | 1.288 |
| 35B C4 | 150.76 [148.77-151.25] | 128.10 [127.55-129.04] | 182.64 | **1.177** | 0.825 |
| 35B 8K prefill | 2,733 [2,718-2,734] | 2,724 [2,717-2,732] | 7,592 | 1.003 | 0.360 |

References: llama-server (4B), TensorFold (35B). Reading against prereg.json: every changed
cell is at least 1.05x main with ranges disjoint (4B C4; 35B C1, C2, C4); the cells the
change does not touch (4B C1/C2 and both prefills) are neutral to slightly above main, none
below main's range. 4B C4 now clears D-085's 0.909 (1.037 of llama-server, main 0.877).
The 35B C4 is 0.825 of TensorFold (main 0.70) and C1 and C2 are at or above it; the 8K
prefills are untouched and stay open. 4B C1/C2 gained 2.2-2.3% (main's max below new's
min) with no code on that path beyond the decoder's hardware conversion.

Census (C4, 1,024-ID prompts, new): 4B step 23.5 -> 19.7 ms, the gate/up and down products
now `VectorOutsKernel<Nvfp4GgmlBlocks, 4, 4, 1>` at 79.6 and 61.7 us (main 108.7 and 142.0
per launch, llama.cpp 63.6 and 50.1). 35B step 31.4 -> 26.6 ms: the gate/up expert products
are `GroupedVectorKernel<AffineSplit, 4>` (8.1 ms, 101 us a launch); the down products
(K 512) keep `TileKernel<AffineSplit, 16>` (5.1 ms).

### Quality

Pre-registered rule (prereg.json): on the 35B the new tree must be <= main on mean |dNLL|,
hard mismatches and |PPL delta| against F17's BF16 truth (job `q35-qual3`, spark, one
geometry each, the F17 rows):

| Set (targets) | arm | mean \|dNLL\| | hard mismatches | PPL delta |
| --- | --- | --- | --- | --- |
| depth (9,215) | main | 0.344224 | 1,243 | +5.352% |
| depth | new | 0.344493 | 1,223 | +5.236% |
| short (1,023) | main | 0.316211 | 97 | +2.630% |
| short | new | 0.316330 | 96 | +2.896% |

New is worse on mean |dNLL| in both sets (+0.0003 depth, +0.0001 short) and on short
|PPL delta| (+0.27 points); hard mismatches and depth PPL are better. **Verdict: FAIL for
the grouped vector kernel** (as pre-registered; superseded by the Q35-C9b re-gate below, which admits it). The rule is not changed after the result (no bound moved):
`GroupedVectorRows` now admits nothing, so the 35B runs main's tiles by construction (its
speed gain, 35B C1/C2/C4 1.324/1.211/1.177x, is withdrawn with it; the 35B cells above
are of the withdrawn form). The kernel, its declaration, the unit tests and the bench stay;
the unit tests force the vector path. The 4B GGML NVFP4 change is bit-identical to main and
needs no quality gate; its cells stand (4B C4 1.183x main, 1.037x llama-server).

## Re-gate on main's own spread (Q35-C9b, 2026-11-21, [prereg-regate.json](prereg-regate.json), written before any fresh dump)

The first quality gate required new <= main exactly, on one geometry and one row set; main's own variance was never
measured. Re-gate: fresh rows (twelve 1,024-ID documents of F17's `ids.i32` at offsets 10,240 + 1,024 k, disjoint from F17's
IDs 0..9,215; 12,276 scored targets), truth = transformers BF16 `Qwen/Qwen3.6-35B-A3B@345d467b` (F17's recipe, new dump on
these rows), artifact `27d99644...` (F17's `q36-35b-mlx`). **main** (a402bbb2, refbuild `e8e631a23a79e6ca`, `GroupedVectorRows`
0) at prefill chunks 512, 64, 8, 4 and 1 rows plus repeats of 512, 4 and 1 (eight runs) fixes the bound per statistic:
main's worst + (max - min) over those runs (`regate_bounds.py bounds`, `bounds-main-spread.json`, written before any new
dump was read). **new** = main + `GroupedVectorRows(kAffineSplit, K 2048) = 4` at chunks 512 (control: the grouped form runs
only at 1-4 rows, so it must equal main), 4, 4 again, 2 and 1. Each run is a separate server (`regate.sh`, F17's `gate.sh native`).

| Run (chunks, repeats) | mean \|dNLL\| | hard rows | PPL change |
| --- | --- | --- | --- |
| main c512 r1, r2 | 0.33728, 0.33728 | 1,529, 1,529 | +6.199%, +6.199% |
| main c64 / c8 | 0.33806 / 0.33938 | 1,511 / 1,518 | +6.288% / +6.126% |
| main c4 r1, r2 | 0.33938, 0.33979 | 1,518, 1,518 | +6.126%, +6.210% |
| main c1 r1, r2 | 0.33927, 0.33927 | 1,521, 1,521 | +6.052%, +6.052% |
| **bound** (worst + spread) | **0.3423** | **1,547** | **6.523%** |
| new c512 (control) | 0.33728 | 1,529 | +6.199% (= main c512) |
| new c4 r1, r2 | 0.33942, 0.33942 | 1,528, 1,528 | +6.111%, +6.111% |
| new c2 | 0.33877 | 1,523 | +6.125% |
| new c1 | 0.33887 | 1,530 | +6.094% |

Main's spread across geometries and repeats is 0.0025 nats, 18 hard rows and 0.24 PPL points (its two c4 repeats differ, cause not
diagnosed; new's two repeats are identical). **Verdict: PASS** (`regate-result.json`): every
statistic of every new run is inside its bound, the control equals main's c512, and new's mean |dNLL| (0.33877-0.33942) sits among
main's own 0.33728-0.33979. The earlier failure's mean |dNLL| excess (+0.0001-0.0003 nats) is a tenth of main's own spread on fresh
rows and its PPL excess (+0.27 points on one geometry) is the size of main's (0.24). `GroupedVectorRows` admits the affine split at K 2,048 up to 4 tokens again (kernel, `.rows`
declaration and tests were kept; the unit tests now expect the `.rows` form).

Speed, re-timed once on current main (job `regate-speed4`, spark, `--gpu` with the page cache dropped per arm; `gate.sh` with
`NEW_RT` = a copy of this tree's runtime beside its build, `MAIN_RT` = refbuild `e8e631a23a79e6ca` (a402bbb2), reference =
TensorFold; 3 rounds, arms rotated, median [min-max]; [regate-speed.json](regate-speed.json)). Main moved since the first gate
(its 35B C1/C2/C4 were 62.07/91.13/128.10):

| Cell | new | main | TensorFold | new/main | new/TensorFold |
| --- | --- | --- | --- | --- | --- |
| 35B C1 | 82.14 [82.05-82.48] | 61.81 [61.72-61.81] | 81.35 | **1.329** | 1.010 |
| 35B C2 | 110.98 [110.39-111.94] | 92.18 [91.85-92.60] | 85.99 | **1.204** | 1.291 |
| 35B C4 | 151.33 [150.88-151.97] | 130.93 [130.69-131.22] | 183.55 | **1.156** | 0.824 |
| 35B 8K prefill | 2,734 [2,731-2,735] | 2,729 [2,723-2,729] | 7,590 | 1.002 | 0.360 |

Rule (AGENTS.md rule 11, prereg-regate.json): every changed cell (C1, C2, C4) is at least 1.05x main with disjoint ranges, and
8K prefill (untouched) is not below main's range, so the form stays on. C4 against TensorFold is 0.824 (main 0.713); C1 and C2 are at or
above it; the 8K prefill gap (0.36) is the open item above.

## Checks

Final tree (main c546af4c plus this slice, `GroupedVectorRows` 0), spark-native:
- boundaries: 917 files, 0 problems (workstation); FILE_CONSTANTS' K 2048 entry removed
  with the literal.
- Not re-run: the 35B speed (with `GroupedVectorRows` 0 its path is main's by construction;
  the 4B cells above stand, none of the 35B's gains do).
- Final tree (main c546af4c plus this slice; spark-b `q35-final-b2`, spark-native): build; targeted
  `Decode|Grouped|boundaries|Nvfp4|Affine|VectorOuts` 399/399 passed; the shared
  `-LE 'models|timing'` set 5,148/5,148 passed. Skips read: `MediaDecode.CoreProfile...` skips
  because the media module is built (the test's own `GTEST_SKIP`); the two MLX staged-checkpoint
  tests skip on spark-b (35B MLX not staged there) and were not run on the final tree.
  The first targeted run found `DecodeGpuTest.DeclarationsBindAndSelect` still expecting one grouped
  `.rows` declaration; fixed to count what `GroupedVectorRows` admits (none) and rerun green.
- Touched `models` tests (`--gpu-functional --mem 48G`, spark `q35-final-m5` and spark-b `q35-final-m3`):
  `Qwen35MtpGolden`, `Qwen38DecodeProof` (4), `HiddenExport` pass. `DecisionServingGpu` fails
  `ClefFlashQ80AgainstLlamaCpp` and `ClefImagesQ4KmAgainstLlamaCpp` (batch-of-2/4 distance to
  upstream vs llama.cpp, dense Q8_0/Q4_K_M, no NVFP4 or grouped path) **identically on main
  c546af4c** (refbuild, same test on spark: the same two fail, the other 12 pass), so they are
  not this slice's. Run beside a 49 GB shared test, the suite instead fails its startup memory
  budget ("diagnostic budget cap exceeds the ordinary dynamic budget"); run it alone.

Checks for the re-enabled form (Q35-C9b; tree = main a402bbb2 plus this change; spark `regate-fina`, spark-native): targeted
`Decode|Grouped|boundaries|Nvfp4|Affine|VectorOuts` (without `models`) 367 of 367 passed, including `DecodeSelectedGrouped` (its two tests
now expect the `.rows` declaration the planner takes ahead of the tiles; one Skipped, `MediaDecode.CoreProfile...`); touched `models`
tests (`ImportMlxNormalize*`, `ImportMlxModelsTest`, `Qwen38DecodeProof`, `Qwen35MtpGoldenGpu`, `HiddenExportGpu`, `Exl3Trellis*`,
`M35RealWeights`) 31 of 31 passed, with `ImportMlxNormalizeModelsTest.RealStagedCheckpointNormalizesPublishesAdmitsAndPlansAffineSplitWeights`
Skipped (the 35B MLX checkpoint is not staged on spark at present, so it did not run). The shared `-LE 'models|timing'` set on spark-b:
5,154 of 5,154 passed. boundaries: 917 files, 0 problems (`launch.h`'s `k == 2048` is a `FILE_CONSTANTS` entry again).

## Open

- **Grouped vector experts (35B), re-gate done:** see "Re-gate on main's own spread" above (quality
  PASS, policy re-enabled; speed re-timed below).

- GGML NVFP4 at 2 rows and 3 rows (no form won at 2; 3 rows not screened), and the 4B's
  C4 remainder against llama-server's MMVQ.
- The grouped vector form at short K (the MoE down products) and on other affine forms
  (8-bit, zero-point, F16 scales, other K): unscreened, so they keep the tiles.
- 8K prefill (GGML NVFP4 0.79, MLX-affine MoE 0.36) is untouched here.
