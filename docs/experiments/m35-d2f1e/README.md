<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-1e: Gemma 4 31B EXL3 batched decode against ExLlamaV3

Bounds and decision tree: [prereg.json](prereg.json). Scripts: `run.sh` (modes in its header),
`exl3_ops.py` (ExLlamaV3's census), `census.py` (ours, from nsys).

## What ExLlamaV3 runs (v1.6.6 container, GB10, C4 after 1,024 tokens)

nsys records almost none of ExLlamaV3's kernel records on the GB10 (eager or graphed, CUPTI
flush flags; it dropped ~48k incomplete graph-node records), but torch.profiler (kineto) inside
the container does: `run.sh exl3-ops g31 1024 4 profile` brackets every block module with CUDA
events over the last 24 steps and then profiles 10 steps. Kernel time under the profiler is
inflated about 1.2x against the unprofiled step (90.1 ms of kernels a step against 75.2 ms of
wall), so the shares, not the absolute times, are what to read; the per-module event census
(no CUPTI) agrees with the unprofiled wall within its min.

Launches a step and kernel-time share at C4 (60 layers: 50 sliding, 10 global, k = v on the
global layers):

| Kernel | Launches / step | Share | What |
| --- | --- | --- | --- |
| `exl3_mgemm_kernel<3, ..., 16, 16, 512>` | 110 | 43.9% | sliding q/k/v (50) and gate/up (60) as one sliced multi-GEMM each, 16x16x512 tile, autotuned grid |
| `_paged_attn_decode_split_kernel` (AOT Triton) | 60 | 21.3% | one launch a layer for every request: GQA group as MMA rows, 4 warps, BLOCK_N 32, reads only [w_lo, total) of the window's ring |
| `exl3_gemm_kernel<3, false, true, 1, 16, 32, 256>` | 60 | 16.4% | down_proj, F32 out |
| `exl3_gemm_kernel<3, false, false, 1, 16, 32, 256>` | 60 | 7.7% | o_proj |
| `exl3_gemm_kernel<6, ..., 16, 16, 512>` | 1 | 5.8% | lm_head |
| `exl3_gemm_kernel<3, ..., 16, 16, 512>`, `<..., 16, 32, 128>` | 20 + 10 | 2.5% | global q, k; small products |
| `rms_norm_kernel` (4 forms), `rope_kernel`, `act_mul_kernel_h`, `_paged_kv_update_kernel`, combine, elementwise | 121 + 180 + 60 + 60 + 60 + 60 + 60 | 2.3% | norms (F16 weights, post-norm fused with the residual add), fused head norm + RoPE, GeGLU, cache append, split combine, layer scalar |
| sampling, softcap, copies | 2 a request, 1, 60 | <0.1% | |

Per-module (CUDA events, ms a step, C1 / C2 / C4): MLP graph 37.9 / 37.6 / 41.3; sliding
attention graph (q/k/v, head norm + RoPE, append, split, combine, o_proj) 16.8 / 20.2 / 30.4;
global attention graph 4.19 / 4.46 / 6.33; lm_head 4.76 / 4.68 / 5.72; the four eager norms a
layer 1.5 / 1.5 / 1.9. Step wall (min) 63.9 / 67.8 / 76.5.

Scaled to the unprofiled 75.2 ms C4 step: products about 57 ms, attention about 16.5 ms,
everything else about 1.5 ms. Ours at C4 (nsys, 83.8 ms): products 54.5 + lm_head 4.5, sliding
attention 18.2 (`flash_attn_owner_f16<256, 256, 4, 2>`, 363 us a layer) + global 2.0 + its
pre-pass, fixup and stores 0.45, small kernels 2.9 (of which 421 BF16-to-F32 norm converts 1.2),
inter-kernel gaps 1.3 (the EXL3 products are not graph-capturable). So the C4 gap (8.6 ms) is
attention 4.1, small kernels about 1.5, products about 1.5, host gaps about 1.3.

## Round 1-2 (2026-11-17, earlier builders): screens that found nothing

- Owner decode tile columns 4 / 8 / 16 / 32 on the bench (D256, GQA 2, 1,024 visible cells):
  4 columns best or tied (GB10 C2 118-128 us, C4 276-283 us = 228-256 GB/s). Not taken.
- Norm scales widened to F32 at import (`WeightRole::widen_to_f32`): bit-exact, end to end inside
  noise on g31 (the dense EXL3 and GGUF dialects never reached it). Dropped from this slice;
  the 421 converts a step (1.2 ms) stay an open lead.

## Round 3: the owner kernel reads only the visible range

The in-model owner kernel at C4 took 363 us a layer against 276-283 us on the bench at 1,024
visible cells. The bench reads 1,024 cells; the model's launch reads the whole 1,280-cell mask
span: GGML's `flash_attn_mask_to_KV_max` trims the tail only, at 256-cell granularity, while
the live window at position 1,024 + g is [g, 1,024 + g). 283 x 1,280 / 1,024 = 354 us: the gap
is the cells read (not clocks or L2, as round 2 guessed). ExLlamaV3's split kernel reads
[w_lo, total) at 32-cell granularity.

Change (shared components, every owner-root launch): a one-warp pre-pass
(`src/kernels/ggml/fattn_owner_range.cuh`, `owner_mask_range`) finds the first and last live
granule of the kernel's KV batch (64 cells for D256 and D512) in each (owner, query tile)'s
mask rows; the owner kernel (`fattn_owner_kernel.cuh`) starts each tile at the first live
granule and stops after the last (`KV_min` in a second bank after GGML's `KV_max`), and a block
whose whole share is hidden writes the all-masked partial (`empty_owner_tile`). Bit-identical:
hidden cells add exp(-inf) = 0 to every sum. At position 1,024 + g the kernel now reads
1,024 + 64..128 cells instead of 1,280 (sliding), and the global layers' padded tail at 64 instead
of 256 cells.

## Product plan screen (`d2f1e-screen2`, `llmp_exl3_decode_screen`, GB10, the next lever)

Every plan (tile shape x grid) a g31 product could launch at 1, 2 and 4 rows, medians of 5
batches of 40 launches, against the plan the generic source launches today (16x32x256 at 48
blocks; ExLlamaV3 autotunes tile and grid per shape and runs 16x16x512 for its multi-GEMMs):

| Product (k x n, mcg 3) | Rows | Today (us) | Best plan (us) | Today / best |
| --- | --- | --- | --- | --- |
| gate, up (5,376 x 21,504) | 1 / 2 / 4 | 206 / 226 / 220 | 16x16x512 at 44 / 46 / 42 blocks: 198 / 197 / 200 | 1.04 / 1.15 / 1.10 |
| down (21,504 x 5,376) | 1 / 2 / 4 | 214 / 204 / 215 | 16x32x256 at 44 / 42 / 44 blocks: 200 / 201 / 204 | 1.07 / 1.02 / 1.05 |
| q (5,376 x 8,192) | 1 / 2 / 4 | 81.5 / 82.6 / 82.2 | 16x16x512 at 48: 80.3 / 80.5 / (today) | 1.02 / 1.03 / 1.00 |
| o (8,192 x 5,376) | 1 / 2 / 4 | 83.0 / 84.3 / 84.9 | 16x32x256 at 46 / 44 / 44: 81.9 / 82.6 / 83.3 | 1.01 / 1.02 / 1.02 |
| k, v (5,376 x 4,096) | 1 / 2 / 4 | 46.8 / 46.7 / 48.0 | today / today / 44 blocks 47.3 | 1.00 / 1.00 / 1.01 |
| global q, o (5,376 x 16,384; 16,384 x 5,376) | 1-4 | 160 / 161-169 | 16x16x512 at 46-48: 150-155; 42 blocks: 156-158 | 1.04-1.05 / 1.03-1.07 |
| head (mcg 6, 5,376 x 262,144) | 1-4 | 4,558-4,581 | 16x16x512 at 32 blocks: 4,460-4,473 | 1.02-1.03 |

Weighted by launches, a per-shape tuned plan is worth about 2 ms of g31's 54.5 ms of products a
step (gate/up 1.0, down 0.8, the rest 0.3), under the 1.05x part threshold on most products on
their own; ExLlamaV3's products are about 1.5 ms faster a step than ours. A grid rule (42-46
blocks on the GB10) and 16x16x512 for the widest n need their own screen on the other EXL3
models (Muse mul1 4, Gemma 4 26B-A4B mcg 4) before a rule lands. Not taken here.

## Results (spark, 2026-11-17, `d2f1e-timed4`; final-tree repeats in `d2f1e-timed7`, below)

Part level (nsys census, `run.sh nsys-c`, us a layer after 1,024 tokens, main refbuild
d806e2c7 against this tree on the same shared-store artifact):

| Kernel | C2 main / new | C4 main / new | Gain |
| --- | --- | --- | --- |
| sliding owner `flash_attn_owner_f16<256, 256, 4, 2>` (50 layers) | 184.0 / 159.4 | 365.4 / 311.7 | 1.15x / 1.17x |
| global owner `flash_attn_owner_f16<512, 512, 1, 8>` (10 layers) | 104.0 / 88.0 | 199.1 / 173.3 | 1.18x / 1.15x |
| pre-pass (`flash_attn_mask_to_KV_max` / `owner_mask_range`) | 2.7 / 4.9 | 3.0 / 5.1 | one-granule scan; the landed 32-wide scan is in timed7 |
| step (wall / n) | 73.07 / 71.93 ms | 83.91 / 80.75 ms | 1.016x / 1.039x |

End to end (decode tok/s after 1,024-token prompts, 128 generated, one measurement a job,
jobs c and d an arm alternating main, new, ExLlamaV3, new, main; ExLlamaV3 v1.6.6 3 runs):

| Cell | main (c / d) | new (c / d) | ExLlamaV3 | new / ExLlamaV3 | main / ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| C1 | 15.08 / 14.86 | 14.80 / 14.86 | 15.85-15.90 | 0.931-0.937 | 0.935-0.951 |
| C2 | 27.49 / 27.03 | 27.48 / 27.59 | 29.78-29.81 | **0.922-0.926** | 0.907-0.923 |
| C4 | 47.92 / 47.33 | 49.15 / 49.19 | 52.68-52.89 | **0.929-0.934** | 0.895-0.910 |

C2 and C4 pass D-085's 0.909 (they were 0.903-0.908 and 0.886-0.890); C1 is unchanged (its
vector kernel already skipped hidden cells, D2f-1d) and inside main's range. Gemma 4 E4B Q8_0
GGUF (`g4e`, the other owner-root sliding-window model) at C2: main 74.07 / 73.98, new
73.99 / 74.06 tok/s: unchanged. Greedy outputs equal the solo ones in every cell (`greedy_ok`).

Quality (prompts-short.json teacher-forced against ExLlamaV3, new build, 1-row steps, same
artifact): mean |dNLL| 0.2694, PPL +3.28%, 47 hard, identical to the previous build of this
tree on this artifact (the kernel is bit-identical where no sinks are involved; owner tests
`GemmaMultirowOwnerRootsMatchPackedMma*` memcmp the packed path). The absolute level is the
known raw-text engine-parity gap of this IT model (D2f-1d's open note), not this change.

Checks: owner-root unit tests (`-R "Owner|owner|OwnerRootsTakeSinks"`, 177 on the GB10 in
`d2f1e-bt8`, final tree in `d2f1e-bt10`; 21 + the sinks test with 4 new early-position cases on
the RTX 3080 Ti under hostlock), the shared `-LE 'models|timing'` set on spark-b
(`d2f1e-shared4`, final tree), one adversarial review (opus, two rounds: a dropped sink term
on hidden dst-writing blocks, a missing PDL sync in the pre-pass and a signed packing limit,
all fixed; the sink case is now in `GptOssAttentionGpuTest.OwnerRootsTakeSinks`).

## Final tree (`d2f1e-timed7`, 3 jobs an arm alternating main / new, same session's ExLlamaV3 above)

| Cell | main (3 jobs) | new (3 jobs) | new / ExLlamaV3 | new / main |
| --- | --- | --- | --- | --- |
| C1 | 14.77-14.85 | 14.84-14.87 | 0.933-0.938 | 1.00-1.01 (overlapping) |
| C2 | 27.01-27.10 | 27.39-27.46 | **0.919-0.922** | 1.011-1.017 (disjoint) |
| C4 | 47.33-47.40 | 48.71-48.96 | **0.921-0.929** | 1.028-1.034 (disjoint) |

Gemma 4 E4B Q8_0 at C2, all three pairs (two in `timed4`, one here): main 72.88 / 73.98 /
74.07, new 72.19 / 73.99 / 74.06 tok/s: 0.99-1.00x, one repeat 0.9% under main's lowest
(the other two equal; no mechanism: the kernel reads the same or fewer cells), inside D-085.
Final nsys C4: sliding owner 314 us, global 174 us a layer; the landed pre-pass costs 7.8 us a
sliding layer (0.46 ms a step against GGML's 0.19): a one-granule-a-warp scan was 5 us, a
multi-warp block would be lower still (paper cut left open).


