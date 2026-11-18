<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C6: Qwen3.8-27B C4, same-day gate and per-op diff (M3.5, 2026-11-18)

Q35-C5's main arm ran below Q35-C4's numbers, so its ratios used day-old
references. This slice ran the owed same-day gate on main `14845ebd`, then
took per-op censuses of each key against vLLM (rule 13); no ExLlamaV3 census was
taken, so EXL3's non-product attributions compare with vLLM's kernels, not its
reference's.
Bounds and the decision tree: `prereg.json`, written before the gate.

## Same-day gate (job `q35c6-gate`, spark)

`gate.sh`: three rounds per key, the arm order alternating by round, each
arm's files dropped from the page cache first, staged checkpoints.

- Native: the refbuild of `14845ebd` (`../m35-q35c4/run.sh batch`).
- References: vLLM v0.33.0 (F17's `speed.sh reference`) and ExLlamaV3 v1.6.6
  (`exl3_speed.py` at concurrency 1, 2 and 4, each the median of its 3
  repeats).

Decode tok/s, median (range) of 3:

| Key | Native C1 / C2 / C4 | Reference C1 / C2 / C4 | C4 ratio | 0.909 |
| --- | --- | --- | --- | --- |
| NVFP4 | 11.55 / 22.42 / 36.78 (36.74-36.92) | 12.20 / 23.36 / 44.87 (44.53-44.97) | 0.820 | fails |
| FP8 | 7.97 / 15.64 / 27.63 (27.62-27.90) | 7.76 / 15.58 / 30.09 (30.08-30.10) | 0.918 | **meets** |
| EXL3 4.0 | 14.94 / 28.29 / 53.20 (53.13-53.38) | 15.83 / 29.63 / 59.02 (58.74-59.04) | 0.901 | fails (0.8% short) |

FP8 meets the line today: vLLM ran 30.09, below Q35-C4's 30.25, and native
27.63, above Q35-C5's 27.48. FP8's C1 and C2 sit above vLLM's. NVFP4 and EXL3
stay open.

## Census (job `q35c6-census`)

`../m35-q35c4/run.sh nsys-c` / `nsys-vllm-c` at C4 with 1,024-token prompts,
the last 24 decode steps. The vLLM arms are eager: nsys drops Torch graph
nodes on the GB10, as in Q35-C4. Native step wall/busy: NVFP4 108.8/107.4 ms, FP8
144.4/143.4, EXL3 73.5/72.1. vLLM busy: NVFP4 92.5, FP8 136.3.

ms/step by operation:

| Operation | Native NVFP4 | vLLM NVFP4 | Native FP8 | vLLM FP8 |
| --- | --- | --- | --- | --- |
| MLP gate+up (64 layers) | 30.56 (two W4A4 GEMMs, 238.7 us each) | 28.33 (one merged GEMM, 442.6 us) | 52.48 (two VectorOuts, 410 us) | 51.63 (merged, 806.7 us) |
| MLP down | 16.26 | 15.21 | 32.06 (pipelined VectorKernel, 500.9 us) | with out/o below |
| W4A4 weight scales into atoms, per call | 6.10 (`SplitScalesToAtoms`, the head's 0.71 included) | 0 | - | - |
| W4A4 activation quantization | 3.63 (193 x 18.8 us) | 0.40 (`cvt_fp16_to_fp4`: 64 x 4.1 us and 65 x 2.1 us) | - | - |
| GDN in_proj (qkv and z, FP8) | 22.20 (12.35 + 9.85) | 18.16 (one merged cuDNN product) | 22.21 | 18.41 (merged) |
| GDN out_proj and attention o (FP8) | 10.98 | 11.59 | 11.05 | 38.87 with down (128 launches of one CUTLASS kernel, 303.7 us average) against native's 43.11 |
| Attention q/k/v (FP8) | 6.02 | 5.25 (merged) | 6.16 | 5.37 (merged) |
| GDN recurrence | 4.40 (`GdnOwnersStepKernel`) | 3.43 | 4.48 | 3.46 |
| LM head | 3.19 + 0.71 atoms | 3.11 | 10.73 (BF16) | 11.07 (BF16) |

- **NVFP4 (busy gap 14.9 ms a step, 107.4 against vLLM eager's 92.5):**
  per-call scale atoms (6.1 ms), activation quantization (3.2 ms over
  vLLM's) and the unmerged gate/up (2.2 ms) make 11.5 ms; the unmerged
  q/k/v/z products add 4.8 ms. These sum past the gap because native is
  leaner elsewhere (vLLM's eager elementwise kernels and BF16 GEMMs). The first two are F7f's levers
  (weight scale atoms at import, shared activation quantization), in flight.
- **W4A4 band at 4 rows:** the GEMM's gate/up product takes 238.7 us plus
  its atoms (28.1 us) and quantization (18.8 us). Q35-C4's screen timed
  `VectorOutsKernel` (4,1) at 227 us on that shape. F7d's band
  (`Nvfp4GemmMinRows`, 4 rows from N 5,120) predates VectorOuts and was not
  re-screened against it. Once F7f lands its atoms, re-screen the band at
  2 to 4 rows against VectorOuts.
- **FP8 (passes):** the remaining differences are the down product's long-K
  form (down, out and o 43.1 ms against vLLM's 38.9) and the unmerged in_proj
  (3.8 ms).
- **EXL3 (gap 7.4 ms a step at the gate's tok/s, 75.2 against 67.8 ms;
  the census's own wall is 73.5 ms):**
  - The trellis products take 58.4 ms (368 `exl3_gemm_kernel` launches)
    plus a 6-bit head (4.2 ms). The pair screen's single 5120x17408 K4
    product reads 44.6 MB in 200 us (223 GB/s, near the ~242 GB/s GPU scan
    in environment.md).
  - The rest: the GDN recurrence (4.4 ms against vLLM's 3.4 on the same
    shapes), 129 F32-to-F16 input conversions (0.76 ms, 5.8 us each after
    `rms_norm`, which runs 4 blocks for 4 rows, 5.9 us each) and 1.5 ms idle.

## Lever screened: EXL3 fused gate/up (`exl3_mgemm_kernel`)

ExLlamaV3 runs gate and up of one input as one `exl3_mgemm_kernel` at up to
32 rows (its `BC_GatedMLP`). The planner pairs them
(`paired_glu_products`) only where a fusion row measures the multi-GEMM
faster (`fusion_needs_measurement`). None exists, so every decode GLU runs
two GEMMs.

`SCREEN_PAIR=1 llmp_exl3_decode_screen` (this slice adds the mode) times
two products at the current plan against one multi-GEMM at
`DefaultMultiGemmPlan`. Weight pairs rotate over about 256 MiB. Times are
medians of 10 batches, us; only the fused second output is checked (relative
RMS 0 against the GEMM plan, at most 3.5e-4 against the GEMV plan). The multi-GEMM arm
excludes the pointer-table upload production issues before each launch
(`WritePointerTable`), which favours it.

| Case | Rows 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| mul1 K4 5120x17408 (27B) | 408 / 404 | 404 / 407 | 404 / 407 | 408 / 415 |
| mcg K4 5120x17408 | 400 / 404 | 400 / 405 | 403 / 408 | 407 / 416 |
| mul1 K3 5120x17408 | 333 / 320 | 325 / 320 | 327 / 323 | 330 / 329 |
| mul1 K4 8192x28672 | 1026 / 1026 | 1027 / 1028 | 1031 / 1037 | 1038 / 1049 |
| mul1 K4 2048x6144 (GEMV) | 79 / 70 | 78 / 70 | 80 / 71 | 81 / 72 |
| mcg K4 896x4864 (GEMV) | 39 / 37 | 41 / 37 | 41 / 38 | 42 / 39 |
| mul1 K2 4096x14336 (GEMV) | 174 / 157 | 175 / 157 | 175 / 157 | 180 / 159 |

(two products / multi-GEMM; rows 3 were also run, `pair-screen.csv`)

On 27B's K4 shapes the fused gate/up runs from 1.1% faster to 2.3% slower
than the two products, slower at 4 rows; K3 at 27B's shape is 0.5% to 4.1%
faster, under the 1.05x a speed-only path needs. Both already run near
bandwidth, so it is not a lever for this gap. The fusion row machinery was
not changed. Where today's plan is upstream's GEMV (small GLUs, and K2),
the multi-GEMM is 1.06x to 1.14x faster at every row count: a fusion row
for those needs its own sweep.

## Open (scheduled until served)

- **NVFP4 C4 (0.820):**
  - F7f's atoms at import and shared quantization (9.5 ms);
  - then the W4A4-versus-VectorOuts band at 4 rows;
  - merged same-input products, as vLLM runs them (gate|up, GDN qkv|z,
    attention q|k|v; 7.0 ms on NVFP4, 5.4 ms on FP8): an import-time relayout by
    tensor role (D-108, D-113), or a multi-weight product launch.
- **EXL3 C4 (0.901, 0.8% short):** the GDN recurrence at 4 owners (1 ms
  over vLLM's packed decode kernel), the rms_norm and input-conversion
  pair before each trellis product (an F16-output norm), and the idle
  time between kernels.

Files: `prereg.json`, `gate.sh`, `summarize.py`. Raw outputs stayed under
`~/.local/share/llmp/q35c6` and `~/.local/share/llmp/q35c4/out` on `spark` and
were deleted at hand-back.
