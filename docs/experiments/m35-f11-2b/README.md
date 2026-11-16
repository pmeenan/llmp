<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-2b: affine decode products on tensor cores

Slice F11-2b of M3.5 (2026-11-14), on F11's Llama 3.3 70B checkpoints
([F11 report](../m35-f11-llama33-70b/README.md), section 5;
[F11-2a](../m35-f11-2a/README.md)). Pre-registration:
[prereg.json](prereg.json), written before any measured run.

## What changed

`llmp.decode.vector.affine.split` and `llmp.decode.vector_glu.affine.split`
(1 to 16 rows; act-order `permuted_split` runs the same kernel over its
gathered input) have a kernel of their own for 4-bit affine weights with
groups of 32, 64 or a multiple of 128 (`AffineVectorKernel`,
`src/kernels/decode/decode_affine.cu`). Other widths, other groups and
devices below sm_80 keep the F32 `VectorKernel`. No weight is relaid.

- **Tiles.** A warp computes 16 output rows (one m-tile) over its share of
  K with `mma.sync` m16n8k16. (Two m-tile instances were removed in review:
  their shared memory halves the resident blocks on the GB10 and sm_86, so
  the chooser never took them.)
- **Staged codes.** Each warp copies its rows' codes into shared memory
  with `cp.async`, 256 contiguous bytes a row a stage (16 lanes a row, as
  the F32 vector kernel streams a row), two stages in flight; the
  lanes then read their A fragments from shared memory (codes XOR-swizzled against
  bank conflicts). A stage's scales, zero points and biases are loaded the
  same stages ahead, one chunk's a lane, and shared by shuffle.
- **Exact codes.** The A operand is the codes minus the zero point (AWQ,
  GPTQ, compressed-tensors) or minus 8 (MLX), exact in the tile element:
  F16 for `f16_activations` models, BF16 otherwise.
- **Near-F32 input, parts in columns.** The F32 input is split into a sum
  of F16 (two, rounded) or BF16 (three, truncated) parts, keeping 22 or 24
  bits; each part is a column of the B operand (column c is part
  c mod parts of input row c / parts), so one mma takes every part of up to
  8 / parts rows, and a row's parts are added after K. One row needs one
  n-tile; 16 rows need four (F16) or six (BF16).
- **Exact range (F16).** F16 parts alone overflow above 65,504 and lose
  precision below 2^-14, where the F32 kernel did not. Each block first
  takes every input row's largest |x| over all of K (all 128 threads, an
  unsigned maximum of the magnitudes' bits, so independent of order and of
  the other rows) and scales the row by the power of two that puts it in
  [2^14, 2^15); the row's output is scaled back before its row scale.
  Both scalings are exact, so a row and the same row times 2^c give
  bit-identical sums (`AffineVectorTilesKeepTheF32InputRange`: outliers
  65,504 to 3e7, rows x 2^20 and x 2^-40, within the F32 bound and
  bit-exact). A row holding inf or NaN keeps scale 1 (the F32 kernel's
  inf/NaN). BF16 parts have F32's range and are not scaled.
- **Scales in F32.** A lane reads each group's code words at its own offset,
  so every mma step stays inside one group (groups of 32, 64 or 128 and
  more); each group's partial sum is scaled by its F32 scale, plus
  `(b + 8 s)` times the group's input sum (MLX biases, the row's part-0
  column only).
- **Split-K and the GLU.** Warps sharing a tile split K by N, K and the
  device only, summed in warp order through shared memory. A GLU's gate and
  up run in separate warps of one block, joined in shared memory; when they
  share one input (every GLU but act-order's two gathers) it is split once.
- **Row-invariant.** A row's arithmetic never depends on the other rows:
  each column's sums are its own, whatever the n-tiles (bit-exact test,
  every group, both elements, split K).

- **Default by shape.** `VectorPath::kAuto` (production) takes the
  tensor-core form only when the product's codes are at least 64 KiB per
  SM (N K / 2, twice for a GLU; 3 MiB on a GB10's 48 SMs), from N, K and
  the device, never the rows; below that the F32 `VectorKernel` runs at
  every row count. `kTiles` and `kF32` force one kernel (tests, benchmark).
- **PDL.** On sm_90 on the kernel is launched programmatically: before
  `cudaGridDependencySynchronize` it only prefetches its first stage's code
  lines to L2 (addresses, never values; `tools/pdl_audit.py`, RE-069), and
  it triggers the next launch after its main loop.

## Product level

`llmp_decode_templates --case affine_decode`, spark-b `--gpu`, medians of
16 replays x 3 batches per pass; ratio = F32 vector kernel time / new time
(above 1 is faster). Exploration (2026-11-14, jobs `f112b-u2`, `f112b-s4`):

- The fixed per-launch cost is small: at K 512, N 1024 the tensor-core
  form takes 3.1 to 3.6 us against the F32 kernel's 2.5 to 2.6 us. The
  losses at one row are shapes with few warps for the device: Qwen3.8 27B's
  v_proj (K 5120, N 1024, 2.5 MiB) at 0.88 / 0.90 / 0.78 (AWQ / GPTQ / MLX)
  and K 1024 to 2048 at N 1024 (MLX 0.75 to 0.84), while Llama 3.3 70B's
  v_proj (K 8192, N 1024, 4 MiB) runs at 1.37 to 1.46 and every larger
  shape at 0.94 (Qwen 27B gate_up, MLX) or better. Two rows already gain on
  all but qwen27.v and the K 2048 MLX case.
- Unrolling the chunk loop by two (no arithmetic change) moved the
  geometric means by 0 to 2% (r1 1.06 both, r8 1.83 to 1.87) with more
  spills: not kept. Three or four code stages were no faster (earlier runs).
- Split 4 instead of the model's split 2 lifts small-N MLX and GPTQ shapes
  (qwen27.v MLX r1 0.78 to 0.90, K 2048 MLX 0.78 to 0.98, llama.v GPTQ/MLX
  r2-r4 +10 to 15%) but leaves qwen27.v below 0.91 at one row: a follow-up
  (F11-2d), with the small products' multi-row gains the size rule gives up
  (qwen27.v 1.46 to 1.78x at 8 to 16 rows).
- Threshold: between qwen27.v's 2.5 MiB (loses) and llama.v's 4 MiB
  (gains), 3 MiB on the GB10 (64 KiB an SM). Shapes below it run the F32
  kernel, as on main.

Final table (spark-b job `f112b-table`, the landing kernel; rows 1, 2, 4,
8, 16, 3 passes, every format and shape; ratio F32 / production path):
minimum 0.92 at one row (Qwen 27B gate_up GLU, MLX), 0.94 at two (Llama
gate_up GLU, MLX), 0.98, 0.99 and 0.99 at 4, 8 and 16. Every shape below
the size rule is the F32 kernel (0.96 to 1.00, run-to-run noise). Above it:
one row 0.92 to 1.44 (Llama q/v/down 1.24 to 1.44), 16 rows 1.29 to 5.3.
Per-cell table (ratio F32 kernel / production path, median of 3 passes; the
second column is the F32 kernel's time at one row in us):

| shape | format | F32 us at 1 row | r1 | r2 | r4 | r8 | r16 |
|---|---|---|---|---|---|---|---|
| llama.down_proj | awq | 653.7 | 1.24 | 1.24 | 1.53 | 1.70 | 2.39 |
| llama.down_proj | gptq | 655.7 | 1.25 | 1.19 | 1.49 | 1.60 | 1.55 |
| llama.down_proj | mlx | 805.1 | 1.31 | 1.25 | 1.43 | 1.41 | 1.29 |
| llama.gate_up | awq | 1077.9 | 1.03 | 1.12 | 2.09 | 2.51 | 1.64 |
| llama.gate_up | gptq | 1058.8 | 1.00 | 1.11 | 1.99 | 1.43 | 1.70 |
| llama.gate_up | mlx | 1215.0 | 0.97 | 0.94 | 1.46 | 1.07 | 1.36 |
| llama.q_proj | awq | 190.1 | 1.33 | 1.88 | 2.60 | 3.15 | 4.16 |
| llama.q_proj | gptq | 190.1 | 1.33 | 1.73 | 2.61 | 2.94 | 2.39 |
| llama.q_proj | mlx | 227.2 | 1.43 | 1.81 | 2.51 | 2.32 | 1.99 |
| llama.v_proj | awq | 36.6 | 1.43 | 1.52 | 1.85 | 1.63 | 1.87 |
| llama.v_proj | gptq | 36.3 | 1.44 | 1.58 | 1.83 | 1.55 | 1.85 |
| llama.v_proj | mlx | 42.0 | 1.35 | 1.54 | 1.72 | 1.19 | 1.53 |
| qwen27.down_proj | awq | 252.5 | 1.34 | 1.95 | 2.41 | 2.56 | 3.62 |
| qwen27.down_proj | gptq | 252.9 | 1.33 | 1.94 | 2.06 | 2.50 | 3.50 |
| qwen27.down_proj | mlx | 310.8 | 1.45 | 1.91 | 1.97 | 1.88 | 3.08 |
| qwen27.gate_up | awq | 392.8 | 1.01 | 1.16 | 2.21 | 3.39 | 3.82 |
| qwen27.gate_up | gptq | 392.8 | 1.00 | 1.13 | 2.23 | 3.20 | 2.75 |
| qwen27.gate_up | mlx | 444.7 | 0.92 | 0.98 | 1.63 | 2.00 | 2.04 |
| qwen27.o_proj | awq | 75.6 | 1.07 | 1.20 | 2.51 | 3.28 | 5.26 |
| qwen27.o_proj | gptq | 73.4 | 1.01 | 1.29 | 2.46 | 3.55 | 4.87 |
| qwen27.o_proj | mlx | 83.8 | 1.02 | 1.10 | 2.13 | 2.65 | 3.91 |
| qwen27.q_proj | awq | 140.9 | 1.03 | 1.12 | 2.14 | 3.12 | 5.01 |
| qwen27.q_proj | gptq | 135.0 | 1.00 | 1.13 | 2.16 | 3.60 | 4.62 |
| qwen27.q_proj | mlx | 150.7 | 1.02 | 1.12 | 2.02 | 2.59 | 3.41 |
| qwen27.v_proj | awq | 16.1 | 0.98 | 1.00 | 0.99 | 1.00 | 1.00 |
| qwen27.v_proj | gptq | 16.4 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| qwen27.v_proj | mlx | 18.1 | 0.99 | 0.98 | 0.99 | 0.99 | 1.00 |
| small.k1024 | awq | 3.5 | 0.98 | 1.00 | 1.00 | 0.99 | 1.00 |
| small.k1024 | gptq | 3.6 | 0.99 | 0.99 | 0.99 | 1.00 | 1.00 |
| small.k1024 | mlx | 3.4 | 0.98 | 0.99 | 1.00 | 0.99 | 1.00 |
| small.k2048 | awq | 5.8 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 |
| small.k2048 | gptq | 5.6 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| small.k2048 | mlx | 5.7 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 |
| small.k512 | awq | 2.5 | 0.98 | 0.99 | 0.98 | 1.00 | 1.00 |
| small.k512 | gptq | 2.6 | 1.00 | 0.98 | 0.98 | 0.99 | 1.00 |
| small.k512 | mlx | 2.5 | 0.96 | 0.98 | 0.98 | 0.99 | 1.00 |
| small.k5120n512 | awq | 12.0 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 |
| small.k5120n512 | gptq | 12.2 | 0.98 | 0.99 | 1.00 | 1.00 | 0.99 |
| small.k5120n512 | mlx | 13.2 | 1.00 | 0.99 | 0.99 | 1.00 | 1.00 |


## Quality

Llama 3.3 70B at prefill chunk 16 (`CHUNK=16`, so every linear runs the
decode products), against the FP32 truth and vLLM's three geometries (F11's
`gate.sh quality`; rule: mean |dNLL| <= vLLM's smallest, |PPL change| <=
vLLM's largest, hard mismatches <= vLLM's largest). spark-b jobs `f112b-qnew`
(this tree) and `f112b-qmain` (main refbuild `0789fc2e`, a control, not a
gate), same prompts, truth and artifacts. Short = 1,023 targets, depth =
9,215.

| Format | Phase | New: mean / PPL / hard | Main: mean / PPL / hard | vLLM: smallest mean / largest PPL / largest hard |
| --- | --- | ---: | ---: | ---: |
| AWQ | short | 0.00100 / 0.0061 / 0 | 0.00090 / 0.0046 / 0 | 0.00270 / 0.0181 / 0 |
| AWQ | depth | 0.00128 / 0.0040 / 0 | 0.00115 / 0.0047 / 0 | 0.00296 / 0.0064 / 0 |
| GPTQ | short | 0.00191 / 0.0070 / 0 | 0.00185 / 0.0088 / 0 | 0.02129 / 0.1645 / 0 |
| GPTQ | depth | 0.00206 / 0.0003 / 0 | 0.00209 / 0.0028 / 0 | 0.02337 / 0.1348 / 0 |
| CT | short | 0.00205 / 0.0015 / 0 | 0.00197 / 0.0032 / 0 | 0.02040 / 0.0952 / 0 |
| CT | depth | 0.00218 / 0.0112 / 0 | 0.00216 / 0.0036 / 0 | 0.02283 / 0.0687 / 0 |

All six phases pass; the new kernel is 2.1 to 11 times closer to the truth
than vLLM and within 0.00013 (mean |dNLL|) of main's own chunk-16 run.

## Speed

F11's `gate.sh native-bench` (bench.py, exact IDs, greedy, no prompt cache),
spark-b `--gpu`, both arms on one host and the same artifacts, production
defaults: this tree against main's refbuild `0789fc2e`. Jobs `f112b-speed`
(order: AWQ batch, GPTQ batch, AWQ speed, GPTQ speed; new then main). Decode
tok/s; speed = 8K prompt, 128 tokens, median of 3 repeats (the first repeat
runs warm-up-high: 6.3 against 5.4); batch = 1,024-token prompts, 128 tokens,
slots 4, aggregate. vLLM from F11 section 5 (same hosts): AWQ C1 8K 5.54,
batch 5.92 / 11.66 / 22.70; GPTQ (pre-#54809 build) 5.58, 5.91 / 11.60 /
22.57. Every batch cell kept its greedy rule (`greedy_ok`).

| Format | Cell | New | Main | New / main | vLLM | New / vLLM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AWQ | C1, 8K prompt | 5.43 | 4.85 | 1.12 | 5.54 | 0.98 |
| AWQ | batch C1 | 5.76 | 5.13 | 1.12 | 5.92 | 0.97 |
| AWQ | batch C2 | 9.98 | 8.08 | 1.23 | 11.66 | 0.86 |
| AWQ | batch C4 | 17.25 | 9.59 | 1.80 | 22.70 | 0.76 |
| GPTQ | C1, 8K prompt | 5.37 | 4.87 | 1.10 | 5.58 | 0.96 |
| GPTQ | batch C1 | 5.71 | 5.20 | 1.10 | 5.91 | 0.97 |
| GPTQ | batch C2 | 10.43 | 7.55 | 1.38 | 11.60 | 0.90 |
| GPTQ | batch C4 | 17.04 | 9.20 | 1.85 | 22.57 | 0.76 |

8K prefill is unchanged (AWQ 404.5 / 404.5, GPTQ 403.6 / 401.1 tok/s, new /
main), so no cell regresses against main (D-085's 1.10x holds with room).
Against vLLM, C1 decode passes (within 4%), C2 is 0.86 (AWQ) and 0.90
(GPTQ), below the 0.909 bound, and C4 is 0.76 for both: decision-tree
outcome B. The remaining gap is at 2 to 4 rows, past the F32-to-tensor-core
switch, where the product-level table shows the Llama gate_up and down
products at 1.0 to 2.5x; F11's decode speed exception narrows to C2 (-10 to
-14%) and C4 (-24%) against vLLM.

## Qwen3.8 Flash Next MLX 4-bit (served; groups of 32)

Artifact `9d322a6d...`, spark-b job `f112b-mlx`; the method of
[m35-qwen38-tensorfold-quality-and-mlx](../m35-qwen38-tensorfold-quality-and-mlx/README.md)
(`llmp_qwen38_quality_diag --teacher-only --mode mlx_norm_fix`, which corrects
the artifact's double-folded norms on the device, as that report does).
TensorFold MLX's Teacher32 heads were regenerated in the pinned container
(mean NLL 0.7995, 28/32 target match, as that report). Bound (prereg
addendum): 32/32 argmax agreement and 28/32 target match at chunk 16, mean NLL
<= 0.8395 (TensorFold's x 1.05).

| Arm | Chunk | Argmax agreement with TensorFold | Target match | Mean NLL | Mean abs dNLL to TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: |
| New | 16 | 32/32 | 28/32 | 0.8352 | 0.100 |
| Main `0789fc2e` | 16 | 32/32 | 28/32 | 0.8521 | 0.078 |
| New | 512 | 31/32 | 27/32 | 0.8759 | 0.129 |
| Main | 512 | 31/32 | 27/32 | 0.8680 | 0.124 |

Chunk 16 (every linear a decode product) passes the bound; chunk 512
(activation quantization on, not gated here) is the same as main's within
0.01 NLL. Main's own chunk-16 mean NLL has moved from the report's 0.7866 to
0.8521 since that report (the main arm is the refbuild, so this slice did not cause it; not investigated here).

MLX end-to-end decode speed, fixed length (prereg addendum b): literal
Completions now take `ignore_eos` (the served model, whose artifact carries
the double-folded norms, otherwise stops after 1 to 31 tokens), bench.py
`--ignore-eos`, over a counting-sequence ID file (Qwen3.8's tokenizer on
"1, 2, ..., 4000", 22,891 IDs); every request generated its 128 tokens (127
counted after the first). Main arm: refbuild `2e437051` plus only the
`ignore_eos` runtime patch. Decode tok/s, new / main (8K: median of
repeats 2 and 3; repeat 1 runs warm-up):

| Job (host) | C1 | C2 | C4 | 8K C1 |
| --- | ---: | ---: | ---: | ---: |
| `f112b-g3` (spark) | 22.99 / 23.78 = 0.967 | 31.89 / 34.84 = 0.915 | 47.08 / 45.19 = 1.042 | 22.85 / 23.72 = 0.963 |
| `f112b-g6` (spark-b) | 22.31 / 23.76 = 0.939 | **31.76 / 35.16 = 0.903** | 43.59 / 45.74 = 0.953 | 22.91 / 23.73 = 0.966 |
| `f112b-mlxre` (spark-b, re-measure; void, below) | 18.84 / 23.60 = 0.798 | 14.09 / 35.34 = 0.399 | 45.74 / 45.64 = 1.002 | |
| `f112b-s1` (spark-b, addendum c) | 22.73 / 23.16 = 0.981 | 34.59 / 32.42 = 1.067 | 47.22 / 44.70 = 1.056 | 22.72 / 19.92 = 1.141 |
| `f112b-s2` (spark-b, addendum c) | 22.67 / 23.44 = 0.967 | 34.68 / 34.32 = 1.011 | 47.36 / 45.73 = 1.036 | 22.94 / 23.88 = 0.961 |

g6's C2 (bold) was below the 0.909 bound, which the prereg's decision tree
answered with the re-measure `f112b-mlxre`. That run failed C1 and C2 with
`instantiate_seconds` 12.1 (main 0.11) inside the timed cells, but its
arms were not comparable: every earlier job started the new arm first, and
mlxre's followed straight on a `-j6` shared test set. Its new start was slow
in host-only phases too (lowering 4.4 s against 0.7, rebinding 1.4 against
0.3), which no kernel explains. Probes on spark-b (`f112b-inst1`: quiet
machine, order main new new main; `f112b-inst2`: a 51 GB artifact read
into the page cache before each start, order main new main new) found the
start's memory condition, not the arm: every start instantiated in 0.10 to
0.12 s except inst2's first, **main's** own build with 104 GB cached and
18.6 GB free, which took 6.99 s and decoded C1/C2 at 15.6/18.4 tok/s
(RE-057's class; the new kernels hold no local memory and at most 8 bytes
of stack a thread, and their attribute and occupancy queries run once per
instance). Addendum c's re-measure therefore drops the page cache before
every start (RE-057's `POSIX_FADV_DONTNEED`), alternates the arm order and
rebuilds both arms on main `3421e39f` (main arm plus only `ignore_eos`).
Both jobs pass every cell, and every new start's `instantiate_seconds` is
within 0.04 s of its job's main starts (batch 0.10 to 0.13, 8K 1.07 to
1.11 s in both arms). s1's main means include a start whose C2 read 29.65
(the other main start 35.18) and an 8K repeat at 18.0. New C1 is 0.95 to
0.98 of main in every quiet run (inst1, s1, s2), the one-row groups-of-32
cost below (F11-2d).

g3 and g6 ran the landing kernel's BF16 path (g6 an F16 variant later
dropped, which shares the BF16 code). 8K prefill is unchanged (947 to 957
tok/s both arms, every job). `greedy_ok` is false at C2/C4 in both arms alike (the
artifact's norms; not gated). Before the split-rule fix below
(`f112b-g2`), C2 and C4 were 0.41 and 0.44 of main.

## Review fixes (second pass, 2026-11-14)

- **Exact F16 range** (above). The whole-row maximum costs one more L2
  read of the input a block: kernel table `f112b-g3` (spark, against
  `f112b-table`'s ratios): llama.v_proj AWQ at 8 and 16 rows 0.82 / 0.86 of
  the pre-fix kernel (still 1.34 / 1.60 times the F32 kernel), llama.q_proj
  AWQ r8 0.93; other formats unchanged within run noise. A per-chunk scale
  inside the convert (no extra read, two more barriers and a fold into the
  group scales) measured worse (`f112b-g6`: v_proj AWQ r8 0.66, q_proj 0.71)
  and was not kept.
- **One GLU input.** `RunVectorGlu` passes `x2 = nullptr` when gate and up
  share the input (and the kernel treats `x2 == x` as one): GLU cells
  (`f112b-g3`, F32 / production against `f112b-table`): llama.gate_up r8 /
  r16 AWQ 2.51 -> 3.19 / 1.64 -> 4.94, GPTQ 1.43 -> 2.33 / 1.70 -> 3.57, MLX
  1.07 -> 1.79 / 1.36 -> 2.86; qwen27.gate_up r16 AWQ 3.82 -> 5.89, GPTQ
  2.75 -> 5.32, MLX 2.04 -> 3.36; one row unchanged (0.94 to 1.02).
- **Split rule.** K is split only while the previous split's grid is below
  one wave of blocks: Qwen3.8's in_proj_qkvz (K 2560, N 16384) had taken
  split 4 for a fuller last wave and every block converts the whole input,
  so at 16 rows it ran 0.89 to 0.92 of the F32 kernel (`f112b-kq`); now 4.3
  to 5.2 (AWQ) and 3.9 (MLX groups of 32) times faster (`f112b-g3`,
  `f112b-g6`). An N sweep
  at K 2560 (`f112b-kz`) showed the same at N 13312.
- **One m-tile.** The 2 m-tile instances are removed.
- **Benchmark.** `--case affine_decode` adds MLX groups of 32 (`mlx32`) and
  Qwen3.8 Flash Next's dense shapes (`q38.*`), and `--only PREFIX`.
- **Open (F11-2d):** groups of 32 at one row: the GLUs (llama, qwen27
  gate_up) run 0.70 of the F32 kernel and q38.o_proj 0.81 to 0.89 (above
  the size rule, so production takes them); end to end, Qwen3.8 MLX C1 is
  0.94 to 0.97 of main.

## Checks

- Final tree, rebased on `5568b9da`: shared `-LE 'models|timing' -j6` on a
  fresh spark copy, job `f112b-r3shared`: 4,894 of 4,894 passed (Skipped:
  the same unrelated `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`;
  two Disabled timing cases). On `3421e39f`, spark job `f112b-r2unit`:
  `decode_gpu_test *Affine*` (6), `LiteralRequest` (4) and
  `ActOrderDeviceDecodeMatchesGptqModelOnRealWeights`: 11/11 passed, 0
  skipped. The MLX re-measure `f112b-s1`/`f112b-s2` (above).
- Earlier tree (rebased on `2e437051`), spark-b job `f112b-fin2`
  (spark-native): `decode_gpu_test *Affine*` (6, including the new
  `AffineVectorTilesKeepTheF32InputRange`, worst 0.28 of its bound), the
  `LiteralRequest` api tests (4) and
  `gpu.M35GpuTest.ActOrderDeviceDecodeMatchesGptqModelOnRealWeights`: 11/11
  passed, 0 skipped; shared `-LE 'models|timing' -j6`: 4,870 of 4,870
  passed (one unrelated Skipped:
  `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`; one Disabled
  timing case).
- Quality spot check, Llama 3.3 70B AWQ short phase at chunk 16 (`gate.sh`
  with `PHASES=short`), spark-b `f112b-q2` (landing kernel): mean |dNLL|
  0.00088 (vLLM's smallest 0.00270), PPL change 0.0096 (largest 0.0181),
  hard 0: passes (the dropped per-chunk variant, `f112b-q4`: 0.00090 /
  0.0059 / 0).
- Earlier round: `decode_gpu_test *Affine*` 5/5 on the workstation's RTX
  3080 Ti (sm_86) before the review fixes; not re-run on sm_86.
- Reviews (opus, medium): round 1 (whole-row prescale) and round 2 (the
  per-chunk variant, then dropped) found nothing must-fix. Open from round
  1: a GLU's two act-order inputs share one maximum, so the test cannot
  tell the up's scale index from the gate's.
- Review round 3 (opus, medium; the instantiation diagnosis and the rebase
  onto `3421e39f`): the diagnosis holds on the logs and journals; its
  must-fixes were stale report and plan text and an RE-057 claim about the
  kernel log, all corrected. No code change came out of it.

## Files

- [prereg.json](prereg.json): rules and decision tree.
- `benchmarks/decode_templates.cc` (`--case affine_decode`).
- Raw outputs stay on the Sparks and are not committed.
