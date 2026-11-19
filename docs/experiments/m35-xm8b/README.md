<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM8b: affine decode products at 5-8 rows (landed in the tree, 2026-11-19)

Follow-up to [XM8](../m35-xm8/README.md)'s census: the affine tensor-core vector kernel
(`AffineVectorKernel`, `src/kernels/decode/decode_affine.cu`) falls from weight bandwidth at
4 rows to 128-136 GB/s at 5-8 rows on Llama 3.3 70B's down_proj. Bounds and decision tree:
[prereg.json](prereg.json), written before any XM8b run.

## Operator screen (spark-b job `xm8b-screen1`, spark job `xm8b-screen2`)

[screen.sh](screen.sh) / [screen.py](screen.py), `--reps 16 --batches 5`, cross build, `--gpu`.
Arms (scratch knobs in the screened build, not landed): `two_part` (main), `one_part` (one F16
input part a row), `one_part_nt2` (one part plus a forced empty second n-tile), `mt2` (32 output
rows a warp at every row count, a separate build). Table: [screen-summary.txt](screen-summary.txt)
(`.rows` = production choice, `.best` = fastest forced tile form, us).

| Product (AWQ) | rows | two_part .rows / best | one_part | one_part_nt2 | mt2 |
| --- | ---: | --- | ---: | ---: | ---: |
| Llama down K28672 N8192 | 4 | 563 / 563 | 562 | 564 | (r4: one n-tile) |
| | 5 | 896 / 766 | 564 | 567 | 588 |
| | 8 | 963 / 890 | 572 | 572 | 609 |
| Llama gate_up GLU | 8 | 1175 / 1127 | 1132 | 1135 | 1226 / 1114 |
| Qwen27 gate_up GLU | 8 | 615 / 470 | 605 / 434 | - | 711 / 527 |

1. **The cost is input-side, not mma.** `one_part_nt2` (the second n-tile's mma and epilogue,
   no second part's input) runs as fast as `one_part`: the extra columns' input staging and
   fragment traffic cost, not the tensor-core work.
2. **Why down_proj.** Past 4 rows (more than 8 columns) the prepared input's 2-stage ring no
   longer fits beside the codes at 2 blocks an SM, so the kernel reads each warp's input
   fragments from global memory; at K 28672 a row-block's prepared input (K x columns x 2 B,
   about 0.6-0.9 MB) does not stay in L1, so every warp re-reads it from L2 (2.5-4x the
   weight bytes). Shapes with K <= 6144 keep it near the SM and stay fast in the global form.
3. **Exact lever (option b): 32 output rows a warp.** Two m-tiles share each input fragment
   (half the input traffic per weight byte; one block an SM, so the ring fits). Exact (same
   per-column arithmetic). Llama down at 5-8 rows: 588-609 us (AWQ), 585-613 (GPTQ), 591-618
   (act-order), 722-779 (MLX g64) against 766-990 for the best 16-row form: >= 1.15x everywhere.
   It loses on every GLU, on MLX g32 against its in-block form, and on K <= 6144.
4. **One part (option a)** reaches 213-217 GB/s on down at 5-8 rows (6% past the exact lever)
   and helps the GLUs and MLX g32 4-row cells by 1.05-1.10x over their best two-part form; it
   is a numerics change and needs the quality gate (prereg "quality"). Not built for landing.
5. **Selection gaps (exact).** The prepared-input table (`affine_tiles.h`,
   `prepared_kib_per_sm`, F11-2d) keeps GLUs on each block's own input below 16 rows, but the
   prepared form now wins there: Qwen27 gate_up r8 615 -> 470 us (AWQ), act-order Llama
   gate_up r8 1515 -> 1079; Qwen3.8 Flash Next in_proj r5-7 180-215 -> 135-154. Rows 3, 5-7
   take the larger of their neighbours' thresholds, which misses these.

## Status (2026-11-19)

Landed in the tree (uncommitted, worktree `m35/xm8b`); exact (no numerics change), so the one-part
quality gate is not run (it is a follow-up below).

- `kMt` (16 or 32 output rows a warp) is a template parameter of the affine vector kernel and its
  launch helpers; `AffineWideRule` (`affine_tiles.h`; sm_121, plain products, groups 1 and 2,
  K >= 28672, rows 5-8; sm_86 none) picks 32. Forced `vector_mtile` knob (0, 16 or 32; others
  refused; plain products only, GLUs have no 32-row instantiation) for benchmarks and tests.
  Row invariance (D-092, review fix): the 32-row launch takes the split-K and cluster the 16-row
  form picks (`LaunchAffineVectorWide`), and runs 16 rows where the 32-row form would pick others
  or cannot hold them; `AffineWideTilesKeepRowInvarianceAtLongK` (automatic selection, K 28672,
  N 1024 and 8192, rows 5-8, rule and both knob values against the one-row product, bit for bit).
  A debug print showed Llama down N 8192: split 1, cluster 2 in both forms; N 1024: 2/2 in both.
- The prepared-input threshold was measured at every row 1-8 and 16 on GB10 and sm_86
  ([prepared_rule.py](prepared_rule.py) over 3 passes, `llmp_decode_templates --case affine_decode
  --inputs`), but only the GB10 groups-1 forms (AWQ, GPTQ, act-order GPTQ) at rows 1-8 land
  (`kAffinePreparedRowsData` in `affine_tiles.h`): the end-to-end A/B ran on GB10 only, with up to
  8 slots. Everything else keeps main's table (`kAffineTilesData`, rows 3 and 5-7 and 9-15 the
  larger of the neighbours): MLX's forms (groups 2 and 4; their per-row re-measurement, e.g. MLX
  g32 plain at 5-8 rows from 426 KiB an SM to never, lost 0.5% at C4/C8 in the first A/B), sm_86
  (measured here but with no end-to-end A/B), and rows 9-15 on GB10 (GLU and act-order GLU stay on
  each block's own input there). `DecodeAffineTilesTest` pins the MLX g32, the GB10 groups-1 plain,
  the GLU rows 9-15 and the sm_86 groups-1 plain values.
- Tests: `DecodeGpuTest.AffineWideTilesMatchTheNarrowOnes`,
  `AffineWideTilesKeepRowInvarianceAtLongK`; after the review fixes `decode_test`, `decode_gpu_test`
  and `DecodeAffineTiles` (69 tests) pass on GB10 (spark-native) and on sm_86 (native; 2 expected
  skips there).

Rule evidence (two-part, GB10, screen3, us at rows 5 / 8, `.rows.m16` against `.rows.m32`): Llama
q_proj K 8192: AWQ 169.1/170.4 vs 170.9/175.5, GPTQ 153.5/156.8 vs 157.8/164.3, MLX g64
182.4/185.1 vs 206.2/221.7; Qwen3.8-27B down_proj K 17408: AWQ 230.1/237.3 vs 229.5/235.3,
GPTQ 218.1/226.0 vs 214.7/225.1 (within 1.05x), MLX g64 253.6/247.2 vs 295.6/284.4. 32 rows
therefore starts at K 28672 (Llama down_proj: 1.15-1.64x faster at 5-8 rows, see screen above).

### End-to-end A/B (spark-b, `run.sh ab MODEL 3 ab1`, decode tokens/s, median [min-max])

Main = refbuild of 22bc161d. Batch decode, 1,024-token prompts, 128 tokens, 8 slots. AWQ ran 3 new
and 2 main runs (the job's 2,400 s limit cut main-3), GPTQ and MLX 3 and 3. Page cache dropped
before every start. Table from [summary.py](summary.py).

| model, cell | main | new | new / main |
| --- | --- | --- | --- |
| Llama 3.3 70B AWQ C1 | 5.6 [5.6-5.6] | 5.6 [5.6-5.6] | 1.001 |
| C2 | 11.1 [11.1-11.1] | 11.1 [11.1-11.2] | 1.001 |
| C4 | 21.6 [21.6-21.6] | 21.6 [21.5-21.6] | 1.000 |
| **C8** | 34.9 [34.8-35.1] | 39.8 [39.6-39.8] | **1.138, disjoint** |
| Llama 3.3 70B GPTQ C1 | 5.6 [5.6-5.6] | 5.6 [5.5-5.6] | 1.000 |
| C2 | 11.1 [11.1-11.1] | 11.1 [11.1-11.1] | 1.000 |
| C4 | 21.3 [21.3-21.4] | 21.4 [21.4-21.4] | 1.001 |
| **C8** | 34.6 [34.5-34.6] | 39.4 [39.4-39.4] | **1.139, disjoint** |
| (first build) Qwen3.8 Flash Next MLX C1 | 24.1 [23.8-24.2] | 23.9 [23.9-24.1] | 0.992 (overlap) |
| C2 | 37.1 [37.0-37.3] | 37.2 [37.2-37.2] | 1.003 |
| C4 | 51.1 [50.9-51.2] | 50.7 [50.6-50.9] | 0.994 (disjoint, new min below main min) |
| C8 | 61.0 [60.8-61.0] | 60.6 [60.6-60.7] | 0.995 (disjoint, new min below main min) |

Greedy identity: `solo_tokens` are one distinct sequence across both arms in every model (the runs
that recorded them: AWQ 5, GPTQ 5, MLX 6), as expected for an exact change.
Reading: the Llama products win where they run (C8 uses 5-8 row products; 1.14x, above 1.05x
with disjoint ranges), and rows 1-4 cells equal main.

**MLX, first A/B (the table re-measured for every form): C4/C8 0.994/0.995, disjoint.** MLX never
takes the wide tiles (K below 28672); the loss came from the re-measured MLX prepared entries
(groups 4 plain, rows 5-8: 426 KiB an SM to never, row 4: 170 to 426; GLU rows 1-2 and 5-6 to
never), which moved Qwen3.8 Flash Next's products to each block's own input where main prepared
once. Fix (data-driven: a selection changes only where an end-to-end win backs it): groups 2 and 4
keep main's values, expanded per row. The groups-1 entries, `AffineWideRule` and the kernel are
the code the Llama A/B above ran, so Llama's selection is untouched (no re-run).

Qwen3.8 Flash Next MLX re-timed (spark-b, `run.sh ab mlx 3 ab2`, 3 alternated pairs, same method):

| cell | main | new | new / main |
| --- | --- | --- | --- |
| C1 | 24.4 [24.1-24.5] | 24.2 [23.9-24.4] | 0.989 (ranges overlap) |
| C2 | 37.1 [36.9-37.2] | 37.1 [37.0-37.4] | 1.002 |
| C4 | 51.2 [51.2-51.3] | 51.2 [51.1-51.3] | 0.999 (ranges overlap) |
| C8 | 61.0 [61.0-61.3] | 60.9 [60.5-61.7] | 1.000 (ranges overlap) |

Greedy tokens identical over the 6 runs. C1 reads about 1% low in both MLX A/Bs (0.992, 0.989),
inside main's range both times; MLX's C1 selection is unchanged from main (groups 4 rows 1 as
before) and its products take no wide tile, so what remains is the kernel's `kMt` template
parameter (code generation) or noise; not chased at this size.

## Checks (2026-11-19)

After the review fixes (rebased on 83affd6b): GB10 spark-native shared `-LE 'models|timing'` set 5,106
tests, 0 failed, 1 skipped (MediaDecode core profile only); sm_86 native `Decode*` 47 gpu tests pass
(2 expected skips: cluster split and FP8 GEMM). The numbers below are from before the fixes.

GB10 spark-native (full tree): shared `-LE 'models|timing'` set 5,104 tests, 0 failed (two jobs: the
first hit its limit at 5,018 passed under a loaded host, the rest ran as `-I 5248,6000`: 86 passed);
`DecodeGpuTest` 46 passed including `AffineWideTilesMatchTheNarrowOnes`; skips: MediaDecode core
profile only. `models` (7 tests, `--gpu-functional --mem 70G`): AWQ/MLX and act-order GPTQ decode
against upstream dequantizers, `M35GpuTest.ActOrderDeviceDecodeMatchesGptqModelOnRealWeights`,
`ImportMlxModelsTest` pass; `ImportMlxNormalizeModelsTest.RealStagedCheckpointNormalizes...`
skips (staged checkpoint absent). These test decode and import, not the products: the product
checks are `decode_gpu_test` and the end-to-end token identity above. No unit `models` test runs
Llama 3.3 70B through a server. `tools/llmp_boundaries.py`: 0 problems.

## Follow-ups

- **Size-band prepared rule:** the table is per row but per shape class only by KiB an SM; a rule
  keyed on K and N bands (down_proj-like against square) may pick up the remaining 5-7 row
  GLU and in_proj cells.
- **One-part F16 input** (option a): 213-217 GB/s on down at 5-8 rows (about 6% beyond 32-row
  tiles) and 1.05-1.10x over the best two-part form on GLUs and MLX g32 4-row cells (screen
  above). It is a numerics change and needs prereg "quality": decode_gpu_test FP64 bound 2^-10 and
  the F11 teacher-forced gate at CHUNK=8 against the FP32 truth. Not built for landing.
- The `llmp_decode_templates --case all` failure on main (plan.md).
