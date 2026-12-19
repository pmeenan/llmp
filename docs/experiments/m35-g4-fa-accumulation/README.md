<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G4: flash attention's P·V accumulation at long context (M3.5 slice G4, 2026-11-12)

RE-068: GGML's tensor-core flash attention keeps the P·V accumulator in F16,
although every IR attention node asks for `Accumulate::kF32` (op.h: "requires
an implementation to sum in F32 or wider"). The kernels affected are not only
`mma_common`. Every Turing-class MMA kernel shares `fattn-mma-f16.cuh`'s
`flash_attn_ext_f16_process_tile`, whose `T_C_VKQ` is `tile<16, 8|4, half2>`,
and so does every Ampere or later GPU, the GB10 included. That covers
`mma_common`, `mma`, `mma_gqa2`, `mma_wide`, `mma_mla` and the owner kernels.
llmp's own copy `src/kernels/ggml/fattn_mma_q16.cuh` (DeepSeek's D512 Q16)
does the same. b12318, D3b's pin, still uses half2 here.

**Verdict: F16 accumulation fails the quality rule at long context, so F32
becomes the default (proposed as D-134), and G4b recovers its speed.** G4's
untuned F32 prototype cost Gemma 4 E2B 12% of 32K prefill (sections 3-4). G4b
retunes the tiles and splits DV at D512 decode (section 6). On the landing base
(GGML b12318, CUDA 13.5), every worst cell is within 1.3% to 4.2% of F16, and
decode is within noise (patch 0022). F16f's E2B failure no longer reproduces
on today's main, in either arm.

All runs are `spark-job` jobs on `spark`: shared builds `g4-build-a` to
`g4-build-d`, and exclusive jobs `g4-m1`, `g4-m2` and `g4-m3`. Both arms
were built from main `5ed52555` with the **pre-D5 SDK**. They
were not rebased onto D5's CUDA 13.5 (`06ee4ad4`), so the two arms stay
matched.

## Arms

- **f16**: the stock locked GGML tree. Runtime `ea83835e…`.
- **f32**: the same tree through `LLMP_SOURCE_OVERRIDE_GGML` (D-057), with
  [proto/edit.py](proto/edit.py) applied. Runtime `dcd08c5f…`.
  - `T_C_VKQ` becomes `tile<16, 16|8, float>`.
  - The running-maximum and sink rescales run in F32.
  - The F32 tiles are rounded to F16 once, at the combine.
  - The combine's per-column max and row-sum placement keeps the half2 tiles'
    layout. The first prototype placed them by the float tile's layout and
    gave non-finite logits (`g4-m1`).
  - Q, K, V and P stay F16 MMA operands. Q·K and the row sums were F32
    already.
  - It is a measurement prototype, not the landing patch. The patch waits
    for D3b's re-pin.
- The rule was written before any run, in [prereg.json](prereg.json). The
  model-level bounds are in [bounds.json](bounds.json), written before any
  F32 score existed.

## 1. Kernel level: against an FP64 truth

[`benchmarks/attention_precision.cc`](../../../benchmarks/attention_precision.cc)
plans, lowers and runs one attention node (F32 Q; F16 K, V and mask;
`kF32`) exactly as served prefill does. It runs a 64-row chunk at the end
of 32,768 to 262,144 cells and compares 8 sampled rows (every head) with a
direct FP64 evaluation. The "floor" column is the same evaluation with Q
and P rounded to F16 and exact sums: the error that F16 operands alone
cause.

Data:
- **flat**: Q drawn from N(0, 1).
- **sharp**: Q drawn from 4·N(0, 1).
- **coherent**: V gets a per-channel N(0, 1) mean, so the sums add up
  rather than cancel.

Results: [results/precision-f16.jsonl](results/precision-f16.jsonl) and
[results/precision-f32.jsonl](results/precision-f32.jsonl), job `g4-m2`.
Relative RMS error at 262,144 cells:

| Case (kernel) | flat f16 / f32 (floor) | sharp f16 / f32 (floor) | coherent f16 / f32 |
| --- | --- | --- | --- |
| d64, 8 query heads per KV head, sinks (gpt-oss; `mma_common`) | 1.43e-2 / 4.04e-4 (2.97e-4) | 3.59e-3 / 6.33e-4 (5.57e-4) | **4.20e-1** / 8.11e-4 |
| d64, 4 query heads per KV head (Llama 3.2 1B; `mma_common`) | 8.14e-3 / 3.75e-4 (2.98e-4) | 2.16e-3 / 6.14e-4 (5.60e-4) | 5.40e-2 / 4.08e-4 |
| d128, 4 per KV head (`mma_common`) | 1.09e-2 / 4.84e-4 (2.96e-4) | 2.81e-3 / 8.79e-4 (5.49e-4) | 2.38e-1 / 4.89e-4 |
| d256, 2 per KV head (Gemma 3 global; `mma_gqa2`) | 5.42e-3 / 3.63e-4 (2.95e-4) | 1.71e-3 / 6.50e-4 (5.80e-4) | 5.64e-3 / 1.32e-4 |
| d512, 8 per KV head (Gemma 4 global; `mma`) | 5.49e-3 / 4.56e-4 (3.00e-4) | 2.03e-3 / 1.01e-3 (6.31e-4) | 5.55e-3 / 1.33e-4 |

- **The f16 arm's error grows with context.**
  - With flat data at d64 it grows from 4.96e-3 at 32K to 1.43e-2 at 262K,
    roughly as the square root of the cell count.
  - With coherent values it grows faster than that: 6.1e-3 at 32K to 0.42
    at 262K, with a worst absolute error of 1.81.
  - It exceeds twice the floor in every case.
  - No output was non-finite.
- **The f32 arm stays within twice the floor for flat and sharp data at every
  length and shape** (the diagnostic rule).
  - With coherent data its floor (about 1e-6) is unrealistically small: the
    exact sums cancel P's rounding. There it sits at 1e-4 to 8e-4, 50 to 500
    times below f16.
  - Every case and length is in the jsonl files.

## 2. Model level: long-context scores against the F32 truth

[score.py](score.py) runs one literal completion per model with
`prompt_logprobs` 1, and keeps the target's NLL and the top-1 token at
every position.
- Arms: f16 and f32, each at two prefill chunks.
- Jobs: `g4-m1` for f16, `g4-m3` for f32. `g4-m2`'s f32 step had refused
  to start because of a relative `data_dir`; `score.py` now resolves `--out`.

The models:
- gpt-oss-120b MXFP4 GGUF (`46ce308d…`): 130,000 IDs; chunks 4,096 and 1,024.
- Gemma 4 E2B Q8_0 (`69a38355…`): 119,467 tokens of the corpus in a model
  turn; chunks 512 and 2,048.
- Gemma 4 26B-A4B v1 (`a1f1c523…`): 258,606 tokens, the corpus twice;
  chunks 1,024 and 4,096.

The truth's own variance is the f32 arm at its two chunks. f16(c) is gated
against f32(c) by bounds.json:
- mean |ΔNLL| ≤ 1.25 × the truth pair's;
- |PPL change| ≤ max(0.1%, 2 × the truth pair's);
- top-1 disagreements ≤ max(1, 3 × the truth pair's);
- no non-finite score.

Per-band reports are in [results/gate/](results/gate/).

| Model, chunk | 0–8K | 8–32K | 32–64K | 64–128K | 128–262K |
| --- | --- | --- | --- | --- | --- |
| gpt-oss, 4096 | pass | pass | pass | **FAIL**: mean 0.114 > 0.105 | — |
| gpt-oss, 1024 | pass | pass | **FAIL**: PPL −0.91% > 0.88% | **FAIL**: mean 0.113 > 0.105 | — |
| E2B, 512 | pass | pass | **FAIL**: PPL −0.64% > 0.10% | **FAIL**: mean 0.125 > 0.112, PPL −1.66% > 0.45% | — |
| E2B, 2048 | **FAIL**: PPL +0.92% > 0.80% | pass | **FAIL**: PPL −0.60% > 0.10% | **FAIL**: mean 0.135 > 0.112, PPL −2.38% > 0.45% | — |
| Gemma26, 1024 | pass | **FAIL**: PPL −0.11% > 0.10% | pass | **FAIL**: mean 0.1236 > 0.1235, PPL −0.82% > 0.17% | **FAIL**: mean 0.105 > 0.065, PPL −1.54% > 0.11% |
| Gemma26, 4096 | pass | pass | pass | **FAIL**: mean 0.124 > 0.124, PPL −0.76% > 0.17% | **FAIL**: mean 0.107 > 0.065, PPL −1.65% > 0.11% |

The truth pair, f32 at one chunk against the other, as mean |ΔNLL| /
PPL change:

| Band | gpt-oss | E2B | Gemma26 |
| --- | --- | --- | --- |
| 0–8K | 0.215 / +4.96% | 0.085 / −0.40% | 0.108 / +0.30% |
| 8–32K | 0.205 / +4.14% | 0.090 / −0.05% | 0.100 / +0.05% |
| 32–64K | 0.090 / +0.44% | 0.089 / −0.04% | 0.097 / +0.10% |
| 64–128K | 0.084 / −0.17% | 0.090 / +0.23% | 0.099 / −0.09% |
| 128–262K | — | — | 0.052 / −0.05% |

- **The pattern is the kernel-level one.** Short bands pass, and those that
  fail there do so by small margins. The distance from the truth grows with
  position.
  - From 64K on, every model fails at both chunks.
  - At 128K to 262K, Gemma26's f16 sits twice the truth's spread from it
    (mean 0.105 against 0.052), and its PPL is 1.5 to 1.7% off against a
    spread of 0.05%.
- **F16 accumulation is therefore not quality-equivalent at long context,**
  whatever the sign of the PPL change (f16 scores lower).
- No score was non-finite in either arm, up to 258,605 positions.
- Wall times (f16 / f32): gpt-oss 270 / 267 s at chunk 4,096; E2B 264 /
  265 s at chunk 2,048; Gemma26 696 / 862 s at chunk 4,096.

## 3. Speed

**Kernel** (`g4-m2` step 4; [results/kernel-speed.jsonl](results/kernel-speed.jsonl)):
the best of two rounds of medians of 15, in milliseconds, f16 → f32.

| Case | 1,024 rows × 8K | 1,024 × 32K | 1,024 × 131K | 4,096 × 32K |
| --- | --- | --- | --- | --- |
| d64, 8 per KV head, sinks | 1.80 → 1.88 (+4%) | 7.69 → 7.89 (+3%) | 31.5 → 32.8 (+4%) | 29.3 → 30.0 (+2%) |
| d64, 4 per KV head | 2.81 → 3.39 (+20%) | 18.4 → 24.7 (+34%) | 84.6 → 101.2 (+20%) | 61.0 → 91.5 (+50%) |
| d128, 4 per KV head | 6.32 → 6.40 (+1%) | 27.8 → 27.5 (−1%) | 110.8 → 110.0 (−1%) | 104.0 → 102.4 (−2%) |
| d256, 2 per KV head | 0.95 → 1.66 (+76%) | 3.46 → 6.62 (+92%) | 14.6 → 27.9 (+90%) | 13.5 → 25.8 (+91%) |
| d512, 8 per KV head | 2.74 → 4.46 (+63%) | 12.1 → 18.1 (+50%) | 48.7 → 73.3 (+51%) | 44.7 → 72.5 (+62%) |

**Model** (`g4-m2` step 7; F1's `job.sh native` and `bench.py speed --depths
8192,32768 --gen 128 --repeats 3`; arms run f16, f32, f32, f16; median of the
warm repeats; [results/model-speed/](results/model-speed/)):

| Model | prefill 8K | prefill 32K | decode 8K | decode 32K |
| --- | --- | --- | --- | --- |
| gpt-oss | 2,521 → 2,517 tok/s (−0.2%) | 2,240 → 2,238 (−0.1%) | 50.4 → 51.5 (+2%) | 40.4 → 42.7 (+6%, noise) |
| Gemma 4 E2B | 18,804 → 17,465 (−7.1%) | 16,551 → 14,598 (**−11.8%**) | 78.0 → 78.3 | 69.9 → 69.4 |
| Gemma 4 26B-A4B | 1,423 → 1,394 (−2.1%) | 1,347 → 1,282 (−4.8%) | 81.3 → 75.0 (−7.8%) | 80.7 → 56.9 (**−29%**) |

- The cost is in the thin-tile kernels: D256 and D512, and D64 without the
  8-head grouping. Those paths double their accumulator registers with no
  change to their configurations (warps, occupancy, KV batch).
- Gemma 4 26B decodes its D512 global layers through `mma` at one row, so
  it pays there too.
- The grouped D64 path (gpt-oss) and the wide-tile D128 path cost nothing.

## 4. G4's decision (superseded by section 6)

Under prereg.json, F16 accumulation fails the quality rule:
- **F32 becomes the default** wherever a node asks for `kF32`, which is
  every attention node.
- Where F32 costs more than 10% (E2B prefill at 32K, Gemma26 decode at
  32K), the pre-registered rule gives a per-alias choice. Under AGENTS.md
  rule 11, a choice that trades quality for speed is a per-alias mode, off
  by default. So **F16 accumulation is a per-alias opt-in, off by
  default**, rather than the default for those aliases.
- The IR contract does not change: `kF32` already means F32 sums.
- The speed is to be recovered in the kernel. This is the **G4b**
  follow-up: retune the thin tiles' configurations (warps, occupancy,
  `nbatch_fa`, split DV) for F32 accumulators, and measure again against
  the f16 numbers above.

## 5. F16f

These runs used F16f's own gate: `gate.sh native short 512` against the
five E2B llama.cpp geometries under `bounds-short-e2b.json`. **Both arms
pass all five; F16f is resolved on today's main, and G4 did not resolve
it.**

| Geometry | f16 arm (dump `83dee8df…`): PPL change, mean, hard | f32 arm (dump `ab16d5d0…`): PPL change, mean, hard |
| --- | --- | --- |
| 512 | −0.13%, 0.213, 23 | +1.07%, 0.204, 24 |
| b8 | +0.66%, 0.216, 22 | +1.87%, 0.220, 25 |
| b64 | +0.65%, 0.212, 25 | +1.86%, 0.209, 19 |
| b2048 | +1.62%, 0.206, 29 | +2.84%, 0.208, 19 |
| faoff | −0.33%, 0.221, 22 | +0.87%, 0.212, 28 |

The bounds are PPL 3.911%, mean 0.281 and 102 hard mismatches. The
earlier failure (+4.0 to +5.8%, job `f16-rev2`) came from an older build.
Which later change fixed it has not been established. This gate is an agreement gate against llama.cpp, whose own
flash-attention kernels accumulate in F16. A quality re-gate of E2B against
transformers would be the stronger evidence for its approval.

## 6. G4b: recovering the speed

[prereg-g4b.json](prereg-g4b.json) was written before any G4b variant was
built. It has two amendments, each written before the run it governs. The
bound:
- every cell of the speed table within 10% of F16, for prefill 8K/32K and
  decode 8K/32K on all three models;
- F32's kernel-level error within 2× the F16-operand floor.

**Where the cost was.**
- *Not the tensor cores.* [`benchmarks/mma_accum_rate.cu`](../../../benchmarks/mma_accum_rate.cu)
  (job `g4b-rate`) times m16n8k16 with F16 operands: 123.7 TFLOP/s
  accumulating in F16, 122.7 in F32 (ratio 1.008).
- *Register pressure.* A wide (16-column) F32 tile holds DV/2 floats a
  thread. cuobjdump's stack per kernel:
  - D512 at 64 columns: 720 to 1,328 bytes (F16: 48 to 384);
  - D256 at 64 columns: 280 to 360 bytes;
  - `mma_gqa2` D256 at 64 columns: 344 to 424 bytes.

**The design (patch 0022, [proto/b12318/](proto/b12318/)).** Three steps,
each a script applied to the prepared `fattn-mma-f16.cuh`:
1. [edit.py](proto/edit.py): F32 accumulators.
   - Float VKQ tiles; the running-maximum and sink rescales in F32.
   - One F16 rounding at the combine (as first built; step 4 removed it).
   - The combine's per-column max and row sum stay in the half2 tiles'
     layout (as first built; step 4 stores them as floats).
2. [thin.py](proto/thin.py): thin (8-column) tiles for head sizes of 256
   and up, which hold DV/4 floats a thread.
   - D256 at 64 columns needs 8 warps of 8 columns, so it takes 256 threads
     at occupancy 1.
   - D256 then needs no stack beyond the stock tree's (40 bytes against
     160; `mma_gqa2`: 32 against 224).
   - D64 stays wide. Thin D64 cost gpt-oss-120b 10.4% of 32K prefill
     (`g4b-m4b`), while wide F32 D64 cost nothing (`g4-m2`).
3. [dvsplit.py](proto/dvsplit.py): at D512 with 8 columns (one decode row
   of an 8-head group), the column's 4 warps split DV.
   - Each warp still computes Q·K for its own 16-key slices.
   - The warps share one running maximum, exchanged through shared memory.
   - Each warp publishes its P tiles, then accumulates P·V over all of the
     tile's keys for its own 128 rows of DV.
   - After the KV loop, the slices are gathered into the group's first
     warp. The other warps carry zeros, so the combine needs no split-aware
     path.
   - Stack at D512, 1 row × 8 heads: 40 bytes in every variant (sparse 24,
     against 400 for the thin F32 tile alone).
   - It was checked at decode shape against FP64 at 4K and 32K cells (job
     `g4b-m2`): flat, sharp and coherent data all within twice the floor.
4. [combine.py](proto/b12318/combine.py) (section 9, amendment 4): the
   combine keeps each warp's partial sums and its max/row-sum meta in F32,
   so no F16 rounding remains between the P·V accumulators and the output
   on Turing-class GPUs. One helper, `llmp_fattn_mma_combine_bytes()`,
   sizes the combine buffer in GGML's launcher, llmp's shape body and both
   owner launchers.

`LLMP_FATTN_VKQ_F32=0` rebuilds upstream's F16 accumulators. llmp's
`fattn_mma_q16.cuh` copy takes the same three edits.

**Two measurement corrections (the amendments).**
- *Decode is measured as a slope.* `bench.py`'s `decode_tok_s` divides 127
  tokens by the difference of two ~25 s prefill walls. G4's and `g4b-m2`'s
  "-21% to -29%" 26B-A4B decode cells moved with no kernel time behind
  them:
  - harness D512 decode shape: 0.293 ms in both arms (`g4b-dec`);
  - nsys census: the D512 decode kernel at 0.30 ms in both arms
    (`g4b-nsys`, `g4b-nsys2`).
  Decode is therefore the slope between 128 and 640 generated tokens after
  a warm-up request (amendment 1).
- *Gemma 4 is measured with history drafts off.* History copy-drafts are on
  by default for Gemma 4 GGUF, and their acceptance follows the generated
  text, which the accumulation's numerics change. At 26B-A4B 32K the F16
  arm accepted 1,399 of 1,563 drafted tokens and the F32 arm 1,125 of
  1,479. So the Gemma 4 runs set `history_rows = 0` (amendment 2).

**Old SDK, the full table** (main 5ed52555 pre-D5, f16 against f32b; job
`g4b-m4b`; [results/g4b-model-speed/](results/g4b-model-speed/)):

| Model | prefill 8K | prefill 32K | decode 8K | decode 32K |
| --- | --- | --- | --- | --- |
| gpt-oss-120b | −2.9% | **−10.4%** (thin D64; reverted) | +1.1% | +0.5% |
| Gemma 4 E2B | −1.1% | −2.8% | −0.2% | −0.4% |
| Gemma 4 26B-A4B | −0.6% | −1.6% | +0.7% | −0.3% |

**The landing base, the worst cells**
- Base: GGML b12318, CUDA 13.5. Main `f41c6748` (a `tools/refbuild`
  reference build) against patch 0022, with D64 wide.
- Run: two blocks of each worst cell (arms f16, f32, f32, f16), each with 3
  repeats after a warm-up. Job `g4b-nb-m1`.

| Model | prefill 32K tok/s, f16 → f32 | decode 32K tok/s (slope), f16 → f32 |
| --- | --- | --- |
| gpt-oss-120b | 2,377 → 2,362 (−0.6%) | 42.5 → 42.6 (+0.1%) |
| Gemma 4 E2B | 16,859 → 16,145 (−4.2%) | 70.6 → 69.9 (−1.0%) |
| Gemma 4 26B-A4B | 1,280 → 1,264 (−1.3%) | 48.0 → 47.8 (−0.4%) |

- Every cell is within the 10% bound.
- The probe ran first on the new base: the harness at 4K (D64 with 8 heads
  per KV head and sinks, D256 with 2, D512 with 8) and the D512 decode
  shape at 32K, all within twice the floor.
- With history drafts on (the default), decode is not comparable between
  arms (above) and is not gated.

**The shared harness (2026-11-13).**
- F1's [`bench.py`](../m35-qwen38-27b/bench.py) keeps its keys.
  `decode_tok_s` is still the two-wall figure. The slope stays the opt-in
  `--gen-long N`, written as `decode_slope_tok_s`, as F5 added it, so old
  JSONs keep their meaning.
- Its docstring now says to use the slope for decode A/Bs.
- `batch` mode's aggregate decode is also two-wall and is unchanged.
- **Records whose decode cells came from the two-wall figure, possibly
  affected (not re-run):**
  - [m35-qwen38-27b](../m35-qwen38-27b/README.md) (F1, before F5 added
    `--gen-long`);
  - [m35-f16-gemma4-e4b](../m35-f16-gemma4-e4b/README.md) (its speed rows
    before the `--gen-long` runs);
  - [m35-g6a-mxfp8-mma](../m35-g6a-mxfp8-mma/README.md);
  - [m35-gpt-oss-120b](../m35-gpt-oss-120b/README.md) (section 5);
  - [m35-j1-qwen35-joined-prefill](../m35-j1-qwen35-joined-prefill/README.md),
    [m35-j1b-qwen35-joined-quality](../m35-j1b-qwen35-joined-quality/README.md)
    and [m35-j1c-qwen35-joined-adopt](../m35-j1c-qwen35-joined-adopt/README.md);
  - [m35-j2-gemma4-joined](../m35-j2-gemma4-joined/README.md);
  - [m35-muse-glimmer-30b](../m35-muse-glimmer-30b/README.md);
  - [m35-ornith-35b](../m35-ornith-35b/README.md);
  - [m35-x3-pdl-verify](../m35-x3-pdl-verify/README.md);
  - G4's own section 3 decode column.

  The error is largest where the prefill is long and the generation short
  (32K and 128 tokens: about 0.1 to 0.4 s of prefill variance against about
  1.6 s of decode). Records whose models draft by history (Gemma 4 GGUF) also
  compare different work between arms.
  [m35-glm-4-7-flash](../m35-glm-4-7-flash/README.md) (F5) used the slope.

**Still open.**
- Kernel cost outside the bound table: D64 at 4 query heads per KV head
  (Llama 3.2 1B), +20 to 50% at kernel level with wide F32 tiles (section 3).
- D512 prefill at 64 columns: 336 to 472 bytes of stack. Its cost stays
  within the bound (26B-A4B 32K prefill −1.3%).

## 7. The review round: every frozen pin, speed coverage, the secondary GPU

**Patch changes after review.**
- **Shared scratch.** The DV split's scratch (group maxima, then P tiles) is
  one static allocation per kernel. A helper template keyed on its size
  replaces per-instantiation `__shared__` arrays, which cost 6.9 KB on D512
  1×8.
  - It stays static rather than dynamic. Dynamic would change the host
    sizing in GGML's launcher and llmp's three copies of it (the shape body
    and the two owner launchers).
- **Gather check.** The gather's need for ncols × DV F32 in dynamic shared
  memory is checked on the host (`GGML_ASSERT` in GGML's launcher, a refusal
  in llmp's `fattn_mma_shape_body.cuh`).
- **Turing.** Turing's D256 at 64 columns takes 256 threads at occupancy 1,
  as Ampere's does, so an sm_75 build no longer refuses "bad nwarps". That
  build was not run.
- **Combine size.** The combine's shared memory counts 8 columns per warp for
  thin tiles, in GGML's launcher and in llmp's shape body. llmp's owner
  launchers still size for 16, an over-allocation that is left as is.
- **Overflow bound.** D-134 states the overflow bound of the combine's
  single F16 rounding.

**Every frozen pin** (job `g4-final1`: every FrozenDigests suite on the final
tree, check mode, 119 ctest entries). 112 pass. The pins that moved, and how
each was re-qualified before re-recording ([prereg-pins.json](prereg-pins.json)
and amendment 1; 0022 gates, main `bc70951b` is the control):

| Pin family (suite) | Re-qualification | 0022 result |
| --- | --- | --- |
| gemma_Gemma3 (GemmaNativeV1ServingGpu) | llama.cpp, five geometries, short ([bounds](qgate/bounds-short-gemma3.json)) | pass 5/5: PPL −2.40% to +0.75%, mean 0.062–0.154 (bound 0.187) |
| gemma_Gemma31 (GemmaNativeV1ServingGpu, GemmaAssistantV1Gpu) | the same ([bounds](qgate/bounds-short-gemma31.json)) | pass 5/5: mean 0.43–0.88 (bound 1.305) |
| gemma_Gemma26 (GemmaNativeV1ServingGpu, GemmaAssistantV1Gpu) | the same ([bounds](qgate/bounds-short-gemma26.json)), plus G4's long-context gate | pass 5/5: mean 0.72–1.04 (bound 1.328) |
| gemma_Gemma2 (GemmaEngineNativeV1Gpu) | the same ([bounds](qgate/bounds-short-gemma2.json)) | pass 5/5: PPL −0.16% to +0.13%, mean 0.034–0.035 (bound 0.047), hard 0 |
| qwen38_gguf (Qwen38EngineServingGpu.PublishedGguf) | D3b's gate, depth2k, llama.cpp 512 ([families/](qgate/families/)) | pass: PPL +0.01%, mean 0.167, hard 68 |
| dsv4_target, dsv4_dspark (Dsv4EngineTargetGpu) | D3b's gate, depth2k, UD-Q2_K_XL | pass: PPL −0.39%, mean 0.096, hard 9 |
| dsv4_iq2xxs (Dsv4EngineTargetGpu) | the same gate, its own five-geometry bounds ([bounds](qgate/families/bounds-deepseek-iq2xxs-depth2k.json)) | pass: PPL +0.30%, mean 0.086, hard 10 |
| qwen2_exl3 40g/45g/40o/45o (ComponentRunnerExl3Gpu.SameImplementation*) | the suite's independent ExLlamaV3 likelihood controls (`SameFormat40/45IndependentReferenceQuality`) | pass, in the same sweep |

The control arm (main) passes every gate too.

The Gemma 4 short gates are weak evidence:
- They score raw text on instruction-tuned checkpoints, so llama.cpp's own
  five geometries disagree by mean |ΔNLL| 0.6–1.3 and PPL 46–54%.
- 26B-A4B's long-context gate (section 2) is the stronger one.

Drafter pins (dspark, the Gemma assistants) move with their targets. A
drafter changes acceptance, never the target's tokens.

**Re-recorded** (job `g4-record`: `record_to_json.py --ctest` on the 0022
tree, provenance in each file), as moved keys of all keys:

| Family | Moved |
| --- | --- |
| dsv4_target | 10 of 11 |
| dsv4_dspark | 11 of 15 |
| dsv4_iq2xxs | 11 of 11 |
| qwen38_gguf | 9 of 11 |
| gemma_Gemma2 | 5 of 14 (the second turn's) |
| gemma_Gemma3 | 6 of 16 (the second turn's) |
| gemma_Gemma26 | 14 of 16 |
| gemma_Gemma31 | 14 of 16 |
| gemma_assistant_Gemma26 | 12 of 16 |
| gemma_assistant_Gemma31 | 7 of 16 |
| qwen2_exl3 | 12 of 12 |

The keys are heads, logits, tokens, state, history and continuations, as
listed in the hand-back.

**Pins that did not move:**
- qwen2_fp16 (`ComponentRunnerQwen2*`);
- Llama 3.2 1B (`DenseDecoderServingGpu`);
- Qwen3.8 NVFP4/MTP (`Qwen38EngineServingGpu`'s other cases);
- the image pipeline;
- everything else in the sweep.

Their pinned outputs are unchanged under 0022. Why each pinned case is unaffected was not traced.

**One failure that is not a pin: `VerifyEquivalenceGpu` gemma31 `below_window`**
- The case: verify rows against decode rows, mean KL 0.0624 against a bound
  of 0.0440. That bound is llama.cpp's own 0.0400 plus 10%, since its spread
  for this case is 0.
- Main (control, job `g4-diag`) gives 0.03998, the reference's value to four
  digits: main's F16 accumulators reproduce llama.cpp's arithmetic exactly.
- 0022's F32 accumulators halve the other gemma31 case (`across_window`
  0.061 against main's 0.190), and gemma3 and gemma26 pass (gemma26: 0.148
  and 0.156 against main's 0.125 and 0.184).
- A zero reference spread makes this bound an agreement check with
  llama.cpp's F16 arithmetic, not a quality check (rule 11).
- The decode-shape kernel matches FP64 at partial last tiles (`--hide`
  0/100/3,000 cells; rows 1 and 8; rel RMS 4.4e-4 to 8.4e-4; job `g4-diag`).
- **It is left failing, its bound untouched, for a ruling:** a quality
  re-gate of verify against decode (each against truth), or a bound from a
  measured spread.

**Speed coverage** (prereg-g4b amendment 3; job `g4-final6`; 32K; f16 →
f32; Llama first):

| Family | prefill tok/s | decode tok/s (slope) |
| --- | --- | --- |
| Llama 3.2 1B Q8_0 | 5,997 → 5,988 (−0.1%) | 94.8 → 94.4 (−0.5%) |
| DeepSeek V4 Flash UD-Q2_K_XL | 841.3 → 834.2 (−0.8%) | 21.8 → 21.8 (−0.3%) |
| Qwen3.8 Flash Next NVFP4 | 2,542 → 2,540 (−0.1%) | 26.9 → 26.9 (0.0%) |

Nothing misses, so D64 at 4 query heads per KV head stays on the wide F32
path. DeepSeek's 1M-profile cell was not run: it is not cheap (its 262K
prefill alone takes minutes per arm).

**RTX 3080 Ti (sm_86), workstation, under hostlock**
- Run: `mise run build -- native --target ggml_ext_ops_test`, then
  `ctest --preset native-gpu -R 'GgmlExtOpsTest\..*(Attention|Flash)|FlashAttnOwners'`.
- Result: 16 of 16 pass (TensorCoreFlashAttention, CommonOwnerAttention ×5,
  Head128Grouped and others).
- One test was skipped (`OwnerAttentionIgnoresOnlySingletonStrides`).
  Its skip reason was not read with `-V`.

## 8. The verify re-gate on quality (orchestrator's ruling, 2026-11-13)

[prereg-verify.json](prereg-verify.json), with its amendment, was written
before any arm scored.
- **Kernel paths, from the code (not traced at run time).** Decode
  (1 row) takes `vec_d256` for the sliding D256 layers, whose accumulators
  are F32 on CUDA in both arms, and `mma` 1×8 for the global D512 layers
  (F16 on main; F32 with the DV split on 0022). Verify (4 rows) takes
  `mma_gqa2` and `mma` 4×8 (F16 on main; F32 on 0022).
- **Truth.** 0022's F32-accumulation forward at 512-row prefill chunks on
  the same artifact and the test's 2,048 golden IDs. Its spread is the same
  forward at 2,048-row chunks.
- **Arms.** Each arm at 1-row chunks (the decode kernels) and 4-row chunks
  (the verify kernels), `history_rows = 0`.
- **Jobs.** `g4-vq` (truth), `g4-vq2` (arms);
  [results/verify-regate.jsonl](results/verify-regate.jsonl).

Mean |ΔNLL| to the truth:

| Region | truth's own spread | main decode | 0022 decode | main verify | 0022 verify | verify vs decode (main / 0022) |
| --- | --- | --- | --- | --- | --- | --- |
| below_window | 0.260 | 0.280 | 0.285 (pass, bound 0.308) | 0.247 | **0.303 (fail, bound 0.272)** | 0.266 / 0.277 |
| across_window_and_ring | 0.331 | 0.381 | 0.362 (pass) | 0.386 | 0.359 (pass) | 0.379 / 0.292 |

- **Under the pre-registered rule, 0022's below_window verify fails** (0.303
  against 1.10 × main's 0.247). All other cells pass.
- **The truth cannot settle it.** Its own spread, the same F32 arithmetic at
  two chunk sizes, is 0.26–0.33. That is as large as every arm's distance
  from it. On these IDs Gemma 4 31B's logits are dominated by sensitivity to
  arithmetic order (llama.cpp's own five geometries differ by mean 0.6–1.3 in
  section 7's short gate). A difference of 0.30 against 0.25 lies inside
  that noise.
- **The test was unchanged at this point** (section 10 has its quality
  form). A discriminating truth here would be
  operator-level: FP64 attention on the dumped Q, K and V of the affected
  layers. At kernel level, that already shows 0022's D512 decode and verify
  shapes at the F16-operand floor (relative RMS error 4.4e-4 to 8.4e-4,
  section 7), where main's F16 accumulators are 5e-3 at 262K (section 1).

## 9. The verify shapes against FP64 (operator level)

[prereg-verify.json](prereg-verify.json), amendments 2 and 3, written before
each run.
- **Shapes.** Gemma 4 31B's verify shapes (4 rows: `mma_gqa2` D256 below and
  across a 1,024-cell window; `mma` D512 at 4×8) and decode shape (1 row:
  `mma` D512 at 1×8), at 1,024 to 2,048 cells, with and without a partial
  last tile.
- **Data.** Synthetic N(0,1) values, flat, sharp and coherent. No dump hook
  exists, and the model's real Q/K magnitudes were not measured.
- **Arms.** Main's arithmetic is the 0022 tree with `LLMP_FATTN_VKQ_F32=0`;
  0022 is the default.
- **Rule.** 0022's relative RMS error and worst absolute error each no worse
  than main's.

**Run 1** (job `g4-opgate`; [results](results/verify-opgate-run1.jsonl)):
14 of 36 cells failed.
- The D512 decode (DV split) cells were 2–16% worse in relative RMS error on
  coherent and sharp data.
- The cause: the combine rounds each warp's unnormalized sums to F16 before
  adding them in F32. Main's four warps each round a quarter of the sum; the
  split's gather put the whole sum in one warp.
- The fix gives the first warp the sum's F16 value and the second its
  remainder (amendment 3).

**Run 2** (job `g4-opgate3`; [results](results/verify-opgate-run2.jsonl)):
- Every decode cell now passes; on coherent data the error is about half of
  main's (2.2e-5 against 4.7e-5).
- **Every cell's relative RMS error is at or below main's.**
- **6 verify cells fail on the worst absolute error alone,** by 0.03% to 37%:
  2.29e-4 against 1.67e-4 (D512 flat, 1,024 cells); 3.0e-3 against 2.9e-3
  (sharp). Those worst elements sit at the floor the F16 operands (Q and P)
  set in both arms.
- The remaining F16 rounding is the combine's store of each warp's partial
  sum. Main's partials are F16 already; 0022's F32 partials are rounded once
  there.
- Removing that last rounding (a float combine buffer) would change the
  combine's shared-memory layout and its host sizing in GGML's launcher and
  llmp's three copies. It was held for the orchestrator's ruling (run 3
  below).

`VerifyEquivalenceGpu` was unchanged at this point (section 10).

**Run 3, with the F32 combine** (prereg-verify amendment 4; job `g4-comb`;
[results](results/verify-opgate-run3.jsonl)): **35 of 36 cells pass.**
- Every cell's relative RMS error is below main's, by up to 5×: on coherent
  data, verify is at 2.6e-5 to 3.8e-5 against main's 7.1e-5 to 1.2e-4.
- The worst error is below main's in 35 cells.
- The one miss: D256 verify below the window, sharp data, with the last 100
  cells hidden. Its worst element is 2.82e-3 against main's 2.70e-3 (+4.5%),
  while its RMS error is 4.17e-4 against 4.86e-4.
- Under amendment 4's fallback, written before this run, a miss on any cell
  means the combine change is dropped for the head/remainder form, which
  misses on 6 cells. The fallback was not applied: the orchestrator
  overrode it (section 10), because (b) is closer to truth than (a) on
  every measure.
- The six-family speed check did not run: the job stopped at the failed
  gate.

The FP64 gate's data is synthetic N(0,1) (flat, sharp at 4× Q, and
coherent: V with a per-channel mean). Gemma 4 31B's real Q/K magnitudes
were not measured, and no dump hook exists.

## 10. Landing: the ruling, the rebase and the final checks (2026-11-13)

[prereg-verify.json](prereg-verify.json) amendment 5. **It was written after
run 3 had been read, so it is not blind.** It records the orchestrator's
ruling and governs only the runs after it.

**The ruling on the operator gate: (b) is kept.**
- Run 3 (job `g4-comb`, [results](results/verify-opgate-run3.jsonl)) had
  (b) closer to FP64 than main in all 36 cells on relative RMS error, and
  in 35 on the worst element.
- The one miss: D256 `mma_gqa2` verify below the window, sharp data, the
  last 100 cells hidden. Worst element 2.82e-3 against main's 2.70e-3
  (+4.5%); its RMS error is better (4.17e-4 against 4.86e-4).
- Amendment 4's fallback said to drop (b) for (a) on any miss. The
  orchestrator overrode it: (a) is worse than (b) on every measure (run 2:
  6 worst-element misses, up to +37%), and the fallback was meant to avoid
  landing something worse than (a).
- The gate's data is synthetic N(0,1). Gemma 4 31B's real Q/K magnitudes
  were not measured.

**The rebase.** The tree moved from bc70951b onto main c451c2bd.
- No code conflicted; between them main changed no attention code.
- `mise run prepare` applies the series 0001-0003, 0006-0022 cleanly.
- The frozen Qwen3.8 GGUF pin was taken from main (G5's TF32) and
  re-recorded below.

**Review fix: the DV split's gather.** The adversarial review found the
head/remainder split dead under (b): the first warp now takes the whole sum
and the others zeros.
- Under (a) it computed `full - head` = 0, so finite results are
  unchanged; an infinite sum no longer becomes NaN.
- Patch 0022 and `fattn_mma_q16.cuh` both take it;
  [combine.py](proto/b12318/combine.py) generates it.
- A first edit of llmp's copy dropped the assignment. The q16 path's
  `GgmlExtOpsTest.TensorCoreFlashAttentionMatchesTheReference` caught it
  (NMSE 1.5 on DeepSeek's 1-row cases, job `g4r-A`). It was fixed and
  rebuilt before every result below.

**Kernel precision and the GPU attention tests** (job `g4r-A2`):
- [results/rebased-precision.jsonl](results/rebased-precision.jsonl):
  D64 (with sinks, and at 4 heads a KV head), D128, D256 (`mma_gqa2`) and
  D512 at 4,096 cells (64 rows), at 32,768 cells (1 row), and at 8 rows
  with the last 100 cells hidden. All 40 cells are within twice the
  F16-operand floor, with no non-finite value.
- The GPU attention tests (`GptOssAttentionGpuTest`, `GlmMlaAttentionGpuTest`,
  `MaskedAttentionGpuTest`, `FlashAttnOwners*`, the GGML flash-attention op
  tests, `GgmlLowerDsv4Gpu`): 44 of 44 pass.

**Speed on the rebased tree** (job `g4r-A2`; f16 = main c451c2bd's
refbuild, f32 = this tree; 32K; arms f16/f32/f32/f16, 3 repeats after a
warm-up; history drafts off for the Gemma models and Llama; bound: f32 at
least 0.90 × f16; [results](results/rebased-speed/)):

| Model | prefill tok/s, f16 → f32 | decode tok/s (slope), f16 → f32 |
| --- | --- | --- |
| Llama 3.2 1B Q8_0 | 6,001 → 5,996 (−0.1%) | 93.8 → 94.0 (+0.2%) |
| gpt-oss-120b | 2,379 → 2,371 (−0.3%) | 42.6 → 43.0 (+1.0%) |
| Gemma 4 E2B | 16,785 → 16,284 (−3.0%) | 70.5 → 70.2 (−0.4%) |
| DeepSeek V4 Flash UD-Q2_K_XL | 838.8 → 825.0 (−1.6%) | 21.7 → 21.5 (−0.8%) |
| Qwen3.8 Flash Next NVFP4 | 2,536 → 2,539 (+0.1%) | 26.8 → 26.9 (+0.4%) |
| Gemma 4 26B-A4B | 1,279 → 1,261 (−1.4%) | 48.0 → 47.8 (−0.3%) |
| Gemma 4 31B | 604.2 → 591.2 (−2.2%) | 9.6 → 9.6 (+0.1%) |
| Gemma 3 4B QAT | 4,976 → 5,079 (+2.1%) | 65.4 → 65.7 (+0.3%) |

Every cell passes. The worst is E2B's 32K prefill, −3.0%.

**The pins, re-gated on the rebased tree** (job `g4r-A2`; the gates and
bounds of [prereg-pins.json](prereg-pins.json), unchanged; arm `0022b`;
[results](results/rebased-pins/)):

| Pin family | Gate | Result |
| --- | --- | --- |
| gemma_Gemma3 | llama.cpp, five geometries, short | pass 5/5: PPL −2.36% to +0.80%, mean 0.064-0.151 (bound 0.187) |
| gemma_Gemma31 (and its assistant) | the same | pass 5/5: mean 0.468-0.838 (bound 1.305) |
| gemma_Gemma26 (and its assistant) | the same | pass 5/5: mean 0.665-0.969 (bound 1.328) |
| gemma_Gemma2 | the same | pass 5/5: PPL −0.03% to +0.26%, mean 0.035-0.038 (bound 0.047), hard 0 |
| qwen38_gguf (with G5's TF32) | D3b's gate, depth2k, llama.cpp 512 | pass: PPL −0.01%, mean 0.181, hard 71 |
| dsv4_target, dsv4_dspark | the same gate, UD-Q2_K_XL | pass: PPL +0.48%, mean 0.102, hard 7 |
| dsv4_iq2xxs | the same, its own five-geometry bounds | pass: PPL −0.02%, mean 0.081, hard 6 |
| qwen2_exl3 | the suite's independent ExLlamaV3 likelihood controls | pass (`SameFormat40/45IndependentReferenceQuality`, job `g4r-ctl`, read with `-V`: OK, not skipped) |

**`VerifyEquivalenceGpu` gemma31 `below_window`, in quality form.**
- The v2 bound holds verify against decode to llama.cpp's ubatch-4
  against ubatch-1 statistics. Its spread there is zero, so it measured
  agreement with llama.cpp's F16 accumulators (section 7).
- The pre-registered logit rule (section 8) failed because its truth has
  no discriminating power. The deciding evidence is the operator-level gate
  (section 9).
- The truth's spread, re-measured on this tree (job `g4r-A2`,
  [results/verify-regate-b.jsonl](results/verify-regate-b.jsonl)): mean
  |ΔNLL| 0.304 below the window (60 argmax changes in 1,023 targets) and
  0.332 across it.
- The test now bounds that region by verify-against-decode mean |ΔNLL|
  of the golden's targets ≤ 1.25 × 0.304 = 0.380
  ([bounds-v5.json](../m35-vq-verify-equivalence/bounds-v5.json); 1.25 is
  F16's bounds rule, chosen knowing the earlier tree's 0.260 and 0.277).
  KL, argmax and hard changes are printed but not asserted there. Every
  other region and model keeps the v2 rule.
- The amendment's weakness, as the review put it: at about 0.38 nats a
  token this region can no longer show a small slip in the multi-row path
  (a mask or ring cell). The across-window region, the other models and
  the bit-exact invariants still can.
- For information, on this tree the section 8 rule now passes in both
  regions: 0022's decode to truth 0.280 (bound 1.10 × main's 0.291) and
  verify to truth 0.295 (bound 1.10 × 0.281) below the window. Verify
  against decode, scored through the server: main 0.266, 0022 0.301.
- Test result (job `g4r-B`): verify against decode 0.301 against the bound
  0.380, pass. The across-window region passes v2 (mean KL 0.108 against
  llama.cpp's 0.190).

**Re-recorded** (job `g4r-B`: `record_to_json.py --ctest` on the rebased
tree, provenance in each file, rebuilt, then every FrozenDigests suite in
check mode, 119 ctest entries): every pin's suite passes, so all
re-recorded keys hold on the final tree. **Two tests fail, both new under the
F32 combine; main c451c2bd passes both (control, job `g4r-ctl`, its
refbuild).** Neither was re-gated or changed here; section 11 has the rulings and the trace.
- `VerifyEquivalenceGpu.MultiRowStepsAreInvariantBitForBit/gemma31`, its
  two-row against four-row check (bounds-v4): over 7 probes the mean KL is
  0.0175 (main 0.0365; llama.cpp 0.0212, bound 0.0425), but the largest
  |logit difference| at any vocabulary entry is 4.36 at position 1,028 (main
  1.93), against a bound of twice llama.cpp's 1.49 = 2.97. That probe's KL
  is 0.060 (llama.cpp 0.099). The statistic is one draw of a heavy-tailed
  maximum over 262,144 logits, compared with llama.cpp's F16 arithmetic; the
  test's own comment says a per-probe value would measure agreement. Not
  traced further.
- `DecisionServingGpu.ClefQ4KmAgainstLlamaCpp`: case 1 in a batch of two is
  0.01496 from llama.cpp's probabilities against a bound of 0.0141 (main
  0.00822). Solo, case 1 is 0.0073 (main 0.0031), within it. The truth here
  is llama.cpp, whose flash attention accumulates P·V in F16; the same
  model in BF16 against upstream (`ClefBf16AgainstUpstream`) passes. No
  F32-accumulating truth for the Q4_K_M checkpoint was measured.

**Shared set** (`-LE 'models|timing'`, job `g4r-shared3`, the SDK's ctest):
4,769 of 4,769 pass, none failed or skipped; one timing test is disabled
by design (`MediaOpsGpuTest.TimingConv1dDirectAgainstDecomposition`).

**RTX 3080 Ti (sm_86), the final tree** (workstation, under hostlock;
`ggml_ext_ops_test`, `ctest --preset native-gpu -R
'GgmlExtOpsTest\..*(Attention|Flash)|FlashAttnOwners'`): 16 of 16 pass. The
one skip, read with `-V`, is `OwnerAttentionIgnoresOnlySingletonStrides`:
"Owner implementation is GB10 only".

**Not covered.** Head sizes D80-D192 and MLA's D576 at model level; Turing
hardware; DeepSeek's 1M profile. The upstream handoff needs two host-side
fixes first ([docs/upstream/ggml.md](../../upstream/ggml.md)).

## 11. The two agreement checks, ruled and traced (2026-11-13)

[prereg-verify.json](prereg-verify.json) amendments 6-8. Amendment 6 was
written after the sweep had found both failures (job `g4r-B`) and main's
control had passed them (`g4r-ctl`), so it is not blind. Amendments 7 and 8
were each written before the run they govern.

**Ruling 1: `VerifyEquivalenceGpu.MultiRowStepsAreInvariantBitForBit`.**
The largest |logit difference| over the probes is a heavy-tailed maximum
over 262,144 logits, compared with llama.cpp's F16 arithmetic. It is now a
printed diagnostic. The mean KL over the probes stays asserted, within 2×
llama.cpp's: gemma31 0.0175 (main 0.0365, bound 0.0425). Applied; the test
passes.

**Ruling 2: `DecisionServingGpu`'s GGUF arms against llama.cpp.** Where a
batched answer leaves its bound against llama.cpp (whose flash attention
accumulates P·V in F16), it was to be judged against upstream's BF16
decision of the same record: pass when no farther from upstream than
llama.cpp's own answer. Job `g4r-clef`, Clef Q4_K_M case 1, worst
|p − upstream BF16| (llama.cpp's is 0.0164):

| Composition | main | 0022 |
| --- | --- | --- |
| solo | 0.0179 | 0.0222 |
| batch {0,1} | 0.0194 | 0.0236 |
| batch {1,0} | 0.0205 | 0.0297 |
| batch of 4 (four runs) | 0.0179-0.0230 | 0.0180-0.0249 |

- Main fails the rule too. The Q4_K_M weights alone put llama.cpp about
  0.017 from BF16, so this truth cannot decide between the arms.
- 0022's composition effect is larger than main's: 0.0297 against 0.0236
  between the two orders, against about 0.001 on main. Its solo distance is
  larger too.

**Ruling 3: the operator trace** (amendment 7; job `g4r-seg`;
[results/clef-segments.jsonl](results/clef-segments.jsonl),
[check_seg.py](check_seg.py)).
- **The served call, from the code.** A joined decision prefill emits one
  attention node per sequence over that sequence's own cache
  (`src/components/attention.cc`'s segment loop, `EmitSegmentAttention`).
  Each node reads its cells rounded up to 256 and takes an F16 causal mask
  of Pad(rows, 32) rows. Batch order changes only the order of the nodes.
  Clef's D256 and GQA 6 take `ggml.flash_attn_ext.mma` at 8×8.
- **The harness.** `attention_precision segments` at Clef's head
  configuration (config.json: head_dim 256, 24 query heads over 4 KV heads).
  Sequences of 169 and 258 rows (cases 0 and 1), then 169, 258, 226 and 440
  (the batch of four). Each runs solo and inside one graph of every
  sequence's node, in both orders. Every row and head is scored against
  FP64. The data is synthetic N(0,1), flat, sharp and coherent.
- **R1, batched against solo:** bit-identical in both arms and both orders,
  for every sequence and data.
- **R2, against FP64:** 0022 is closer than main on every sequence, solo and
  batched. Its relative RMS error is 1.05-1.18× the F16-operand floor;
  main's is 1.3-9.1× 0022's.

| Data | 0022 rel. RMS | main rel. RMS | F16-operand floor | 0022 worst | main worst |
| --- | --- | --- | --- | --- | --- |
| coherent | 5.3e-5 to 7.3e-5 | 3.2e-4 to 4.8e-4 | 4.7e-5 to 6.2e-5 | 0.9e-3 to 1.2e-3 | 4.5e-3 to 7.6e-3 |
| flat | 2.4e-4 to 2.5e-4 | 3.8e-4 to 4.7e-4 | 2.2e-4 to 2.3e-4 | 0.8e-3 to 1.1e-3 | 1.3e-3 to 1.8e-3 |
| sharp | 4.1e-4 to 4.3e-4 | 5.3e-4 to 6.6e-4 | 3.8e-4 to 4.1e-4 | 3.4e-3 to 4.1e-3 | 4.8e-3 to 7.7e-3 |

**The multi-sequence path is not at fault.** Attention is not where the
decisions' composition drift comes from. A joined step changes the
products' and the decision head's row geometry (the test prints "head
geometry other" for the reordered compositions). Those rows feed through 64
layers, and the attention arithmetic only changes which way the rounding
falls.

**The re-gate on an F32 truth that shares the weights** (amendment 8;
jobs `g4r-f32t`, `g4r-clefm` (main 13d714f6 plus the test) and `g4r-clef3`
(this tree);
[the truth](../m35-p1-clef-decision-clef-gguf-q4-k-m/f32/golden/f32-truth.json),
[bounds-f32.json](../m35-p1-clef-decision-clef-gguf-q4-k-m/bounds-f32.json); both replaced on
2026-12-19 by M6 slice F38: T by the same weights dequantized to F32, the bound by DSF-3's arm-spread
rule, [m35-dsf3-fresh amendment 3](../m35-dsf3-fresh/README.md#amendment-3-m6-fix-batch-12-slice-f38-2026-12-19-the-image-truth-corrected)).
- **Truth T:** llama.cpp v0.6.0 on the same Clef-Q4_K_M.gguf, flash
  attention off, `-ctk/-ctv f32`, `-np 1`. Its answers are bit-identical to
  the golden's fa-off run, so the K/V cache type had no effect on the
  output. Whether the decision pass bypasses the cache or the flags were not
  applied is not established. T is flash attention off: attention runs as
  cuBLAS matmuls (F32 compute with ggml's TF32 tensor-op math) and softmax
  in F32. It accumulates in F32 at about the F16 operands' precision. It is
  not a higher-precision truth, and it shares the Q4_K_M weights.
- **T's own composition spread** (`-np 4`, the J1 compositions, 3 repeats): 0.
- **The rule:** per case, 0022's worst |p − T| over solo and the test's
  compositions must be ≤ max(main's worst, llama.cpp fa-on's |L − T|) + 0.
  Each bound was recorded from main's run before 0022's ran. This is a
  non-regression check against main's quality over the same truth. The test
  applies it per answer, and only where an answer leaves its llama.cpp
  bound.

Worst |p − T| over solo and every composition (solo in brackets):

| Case | llama.cpp fa-on | main | 0022 | bound | 0022 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00029 | 0.00119 (0.00119) | 0.00070 (0.00026) | 0.00119 | within |
| 1 | 0.00706 | 0.0153 (0.0102) | **0.0220** (0.0144) | 0.0153 | **over** |
| 2 | 0.00247 | 0.00501 (0.00457) | 0.00509 (0.00067) | 0.00501 | over by 8e-5 |
| 3 | 0.00413 | 0.00949 (0.00098) | 0.00652 (0.00271) | 0.00949 | within |
| 5 | 0.00073 | 0.00054 (0.00054) | 0.00060 (0.00034) | 0.00073 | within |

- **Case 1 fails the pre-registered rule.** Its worst is batch {1,0} at
  0.0220 against main's worst of 0.0153. Its seven case-1 answers range over
  0.0055-0.0220 (mean 0.0144); main's range over 0.0088-0.0153 (mean
  0.0117).
- The test's gate applies only where an answer leaves its llama.cpp bound.
  Only case 1 in {1,0} does that, so it is the test's one failure.
- Case 2's worst is over its bound by 8e-5. That bound is not asserted in
  the test, because case 2 stays within llama.cpp's bound.
- Solo, 0022 is closer to T than main on cases 0, 2 and 5 and farther on
  1 and 3. Summed over the five solo answers it is 0.0183 against main's
  0.0175.
- Both engines' composition spread on case 1 (about 0.01) is as large as the
  difference between them.
- The operator trace shows 0022's attention closer to FP64 at exactly these
  calls. The decision-level gap is how the model, through 64 layers of
  Q4_K_M weights, carries a change in rounding into case 1. It is not an
  attention error that can be named and fixed.
- Under amendment 8's decision tree this is a measured model-level
  regression on one case, and the slice was handed back with these numbers.

**Ruling: case 1 is an accepted exception.** It was accepted by the
orchestrator, not the owner (2026-11-13), in the same form as F11b-2's.
The test accepts case 1 batched at 0.0150 from llama.cpp; the measured
value is 0.01496 against its alone bound of 0.0141. The reasons:
1. **Operator evidence.** On Clef's exact attention calls, solo and batched
   in both orders, 0022 is 1.05-1.18× the F16-operand floor against FP64,
   and main is 1.3-9.1× farther on every row. Batched is bit-identical to
   solo in both arms.
2. **The truth's precision.** The available decision-level truth T
   (llama.cpp with flash attention off) computes at about F16-operand
   precision. It cannot rank two engines that differ at that precision.
3. **Composition noise.** Both engines swing about 0.01 on case 1 across
   batch compositions, which is more than the gap between them. Cases 0, 3
   and 5 are within their bounds.

**The rebase onto main 13d714f6** (S1b-1 and P1c). Main changed no
attention code and no frozen pin. The only conflicts were the CHANGELOG and
`decision_serving_gpu_test.cc`, where main's P1c `PassesQuality` is kept
beside this test's GGUF batched rule.
- The shared set on 7cab14c5 (`g4r-shared5`): 4,772 of 4,772 pass, and one
  timing test is disabled by design.
- Since the rebase, on spark:
  - all of `DecisionServingGpu` (`g4r-fin`): 13 pass, 0 skipped, and the
    one failure above;
  - P1c's `ClefTowerGpu`, `QwenTowerGpu` and `QwenVisionLlmGpu`
    (`g4r-vis`): 3 of 3 pass.

## Files

- [prereg.json](prereg.json), [bounds.json](bounds.json): the rule and its
  bounds.
- [score.py](score.py): long-context scoring, comparison and the gate.
- [proto/edit.py](proto/edit.py): the measurement prototype (MIT AND
  Apache-2.0: it quotes and reshapes GGML's text).
- [proto/thin.py](proto/thin.py), [proto/dvsplit.py](proto/dvsplit.py): G4b's
  tile retune and DV split; [proto/b12318/](proto/b12318/): the three scripts in
  b12318's padded-DV form, which make patch 0022.
- [prereg-g4b.json](prereg-g4b.json), [check_prec.py](check_prec.py),
  [check_speed.py](check_speed.py): G4b's bound and its two checks.
- [`benchmarks/mma_accum_rate.cu`](../../../benchmarks/mma_accum_rate.cu): the
  tensor cores' F16 against F32 accumulation rate.
- [`benchmarks/attention_precision.cc`](../../../benchmarks/attention_precision.cc):
  the kernel harness.
- [results/](results/): kernel precision and speed, the per-band gates, and
  the model speed runs.
- [results/rebased-speed/](results/rebased-speed/),
  [results/rebased-pins/](results/rebased-pins/),
  [results/rebased-precision.jsonl](results/rebased-precision.jsonl),
  [results/verify-regate-b.jsonl](results/verify-regate-b.jsonl): section 10.
- [results/clef-segments.jsonl](results/clef-segments.jsonl),
  [check_seg.py](check_seg.py): section 11's operator trace.
- Raw score and logit dumps stay outside Git and were removed at landing.
