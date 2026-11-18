<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-3: Llama 3.3 70B C4 decode against vLLM, per kernel

Slice F11-3 of M3.5 (2026-11-17): F11's open C4 item (AWQ 0.908, GPTQ 0.883 of vLLM after
[StepGap](../m35-stepgap/README.md); D-085 needs 0.909). StepGap left the host gap at ~0.13
ms, so the rest is inside the GPU step. Method (AGENTS.md rule 13): capture what vLLM
actually launches and diff it per kernel against ours. Runs: [run.sh](run.sh); bounds and
decision tree: [prereg.json](prereg.json).

## 1. What each engine launches (nsys, spark-b `--gpu`, `f11-3-nsys`)

`run.sh nsys` captures one C4 batch cell (1,024-token prompts, 64 tokens) of each engine
under the host's nsys 2025.3.2, CUDA only, graph nodes traced (vLLM: its pinned image,
v0.33.0 for AWQ and the pre-#54809 build for GPTQ, nsys mounted read-only). vLLM runs its
steps back to back, so its steps are cut at each step's first kernel (the fused embedding
and RMS norm) and only 4-row steps are kept (12 AWQ, 15 GPTQ); ours are the last 40 4-row
steps. ms a step (us a launch where one launch a layer):

| Op (a layer, x 80) | vLLM AWQ | Ours AWQ | vLLM GPTQ | Ours GPTQ |
| --- | ---: | ---: | ---: | ---: |
| q/k/v | 16.8 (one Marlin, N 10,240: 207 us) | 21.6 (q 174, k 44, v 44 us, 2 preparations) | 16.5 (206 us) | 21.6 |
| o_proj | 12.9 (157 us) | 14.2 (174 + 3 us) | 12.5 (156 us) | 14.4 (176 us) |
| gate_up + SiLU | 85.4 (Marlin N 57,344: 1,057 us; SiLU 3 us) | 87.5 (fused GLU 1,075 us + 16 us preparation) | 83.9 (1,047 us) | 92.6 (act-order GLU of two gathered inputs, 1,135 us) |
| down_proj | 43.9 (544 us) | 49.4 (615 us) | 43.0 (538 us) | 49.8 (621 us) |
| act-order input permutation | | | 1.7 (`permute_cols`, 4 a layer) | 1.6 (`GatherColumns`, 6 a layer) |
| lm_head | 8.1 to 8.8 (CUTLASS wmma) | 9.3 (`mul_mat_f`) | 9.0 | 9.3 |
| decode attention, KV store, combine | 5.9 (`flash_fwd_splitkv`, one launch a layer) | 8.5 (`flash_attn_owner_f16` 100 us + stores) | 6.2 | 8.5 |
| norms, rope, residual adds, sampling | ~1.5 (Inductor-fused) | ~2.0 | ~1.5 | ~2.0 |
| **step (start to start)** | **174.5** | **191.3** | **174.0** | **199.7** |

Every one of vLLM's quantized products is one Marlin launch of 48 blocks (one a GB10 SM,
256 threads, 101 KB shared memory), each a balanced stripe of the whole product; vLLM
merges q/k/v into one product and gate/up into another. Its products run at 217 to
228 GB/s (o, gate_up, down; q/k/v 203). Ours are one tile kernel of 128-thread blocks,
two resident an SM (96 slots): gate_up's 896 blocks fill 9.3 waves and run within 1.7%
of Marlin, but q, o and down launch 128 blocks (1.33 waves) and k and v 32 (a third of
the SMs), and those are 10% (o), 13% (down) and 2.4x (k, v) behind Marlin's bandwidth.
The forced warp splits (`llmp_decode_templates --splits`, `f11-3-split`, rows 4) do not
help: down at split 1/2/4 takes 617/764/740 us, because the split's input ring halves the
residency. In the trace the last third of a 128-block wave runs one block on 32 SMs at
about half the device's bandwidth.

GPTQ and compressed-tensors checkpoints give gate and up one act order (and q, k, v one),
in all 80 layers of both (`g_idx` compared in the archived safetensors): vLLM's merged
products permute one input; ours gather each weight's own (F11b-3's open item).

## 2. What changed: K split over a thread-block cluster

`AffineVectorKernel` (decode_affine.cu) can split each tile group's K over a cluster of
1, 2 or 4 blocks (sm_90 on, grid y). Block 0 adds the blocks' row sums in block order
through distributed shared memory and writes the outputs, so the result is reproducible
and row-invariant. The block's shared memory and residency are unchanged, unlike the warp
split. `AffineClusterOf` picks the size by N, K, format, warp split and device (never
rows): the power of two whose last wave wastes the fewest resident-block slots. A GLU over
groups of 32 keeps 1 (it did not gain). Clusters of 3 fill the waves exactly but measured
slower than 2 and 4 (`f11-3-bench3`, q_proj 167 against 159 us), so the rule never takes
them. Unit: `AffineClusterSplitMatchesTheUnsplitProduct` (passes on GB10 in `f11-3-t5`;
it skips on sm_86, where the local RTX 3080 Ti run passed the prepared-input test).

Product level (`f11-3-bench5`, spark-b `--gpu`, rows 4, us, median (low to high) of 7
batches): the device's choice against cluster 1 (the old kernel).

| Format | q_proj | v_proj | gate_up GLU | down_proj |
| --- | --- | --- | --- | --- |
| AWQ | 160.1 vs 171.1 (1.07) | 31.7 vs 42.2 (1.33) | 1,074 vs 1,150 (1.07) | 554 vs 612 (1.11) |
| GPTQ | 146.3 vs 158.1 (1.08) | 32.3 vs 42.8 (1.33) | 1,071 vs 1,161 (1.08) | 558 vs 618 (1.11) |
| GPTQ act-order | 149.8 vs 160.0 (1.07) | 35.2 vs 45.2 (1.29) | 1,129 vs 1,233 (1.09) | 559 vs 619 (1.11) |
| MLX groups of 64 | 174.5 vs 194.0 (1.11) | 35.2 vs 48.0 (1.37) | 1,308 vs 1,376 (1.05) | 638 vs 722 (1.13) |
| MLX groups of 32 | 218.7 vs 247.7 (1.13) | 43.7 vs 59.8 (1.37) | 2,158 vs 2,163 (1.00, overlapping: now cluster 1) | 744 vs 898 (1.21) |

Every other cell's ranges are disjoint. Rows 1 (`f11-3-bench3`) also gain, by 1.02 to 1.12.

## 3. End to end (spark-b `--gpu`, 2026-11-17)

`f11-3-e2e-{awq,gptq,ct}` and `f11-3-vllm-{awq,gptq,ct}` ran [prereg.json](prereg.json)'s
cells back to back on spark-b (new: this tree, spark-native; main: refbuild d806e2c7, the tip this tree was rebased onto after the prereg named 0da06c21; 3 runs
an arm in the order new, main, main, new, new, main; vLLM 2 batch runs and 1 speed run, the
same evening; page cache dropped before every server start). Decode tok/s (C1/C2/C4 aggregate,
1,024-token prompts, 128 tokens; 8K: one slot), medians (low to high); vLLM ratio = new / vLLM:

| Format | Cell | new | main | vLLM | new / main | new / vLLM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AWQ | C1 | 5.512 (5.503-5.558) | 5.437 (5.422-5.458) | 5.931 | 1.014 | 0.929 |
| AWQ | C2 | 11.011 (10.996-11.094) | 10.737 (10.699-10.791) | 11.700 | 1.026 | 0.941 |
| AWQ | C4 | **21.336** (21.211-21.445) | 20.360 (20.328-20.499) | 22.713 | 1.048 | **0.939** |
| AWQ | 8K decode | 5.246 (5.241-5.248) | 5.176 (5.170-5.184) | 5.586 | 1.014 | 0.939 |
| AWQ | 8K prefill | 411.8 (410.9-411.8) | 410.0 (408.2-410.8) | 394.5 | 1.004 | 1.044 |
| GPTQ | C1 | 5.501 (5.496-5.502) | 5.432 (5.430-5.441) | 5.895 | 1.013 | 0.933 |
| GPTQ | C2 | 11.001 (10.999-11.016) | 10.624 (10.612-10.647) | 11.634 | 1.035 | 0.946 |
| GPTQ | C4 | **20.784** (20.772-20.790) | 19.869 (19.834-19.934) | 22.574 | 1.046 | **0.921** |
| GPTQ | 8K decode | 5.200 (5.193-5.203) | 5.137 (5.136-5.140) | 5.571 | 1.012 | 0.933 |
| GPTQ | 8K prefill | 405.3 (404.4-405.4) | 404.8 (403.4-405.1) | 383.2 | 1.001 | 1.058 |
| CT | C1 | 5.520 (5.520-5.535) | 5.442 (5.440-5.452) | 5.892 | 1.014 | 0.937 |
| CT | C2 | 11.037 (11.015-11.058) | 10.658 (10.637-10.673) | 11.616 | 1.036 | 0.950 |
| CT | C4 | **20.832** (20.800-20.846) | 19.920 (19.823-19.921) | 22.574 | 1.046 | **0.923** |
| CT | 8K decode | 5.207 (5.205-5.211) | 5.141 (5.100-5.145) | 5.563 | 1.013 | 0.936 |
| CT | 8K prefill | 406.0 (403.1-407.5) | 405.4 (404.3-406.5) | 383.8 | 1.001 | 1.058 |

Every decode cell gains with disjoint ranges; prefill is unchanged (it runs the GEMM path).
No cell's median is below main's minimum, so the regression bound holds, and every greedy
check (solo against batched first tokens) passed in every run. C4 is 0.939 (AWQ), 0.921
(GPTQ) and 0.923 (compressed-tensors) of vLLM, above D-085's 0.909: decision-tree branch A,
F11's C4 item closes for the three formats. Lever B (one act-order gather for gate/up of
equal order) is not needed and is kept apart (the slice F11-3b patch, ~58 us a layer on
GPTQ/CT's GLU at rows 4, unmeasured end to end).

## 4. Qwen3.8 MLX neutrality (spark-b `--gpu`, 2026-11-18)

The cluster split also takes Qwen3.8 Flash Next MLX 4-bit's affine products (artifact
`ca723508…`, the resealed ID; tokenizer and template from its own `meta/`), so F11-2d's MLX
cells ran new against main (refbuild d806e2c7), `m35-f11-2d/run.sh mlx` with the
`MLX_ARTIFACT`/`MLX_ASSETS` overrides (jobs `f11-3-mlx2`, `f11-3-mlx3`; 4 batch runs an arm,
order new, main, main, new twice; 1 speed run an arm). Decode tok/s, median (low to high):

| Cell | new | main | new / main |
| --- | ---: | ---: | ---: |
| C1 | 24.38 (24.26-24.47) | 24.33 (24.26-24.44) | 1.00 |
| C2 | 36.90 (36.82-37.03) | 36.98 (36.90-37.07) | 1.00 |
| C4 | 51.31 (11.44-51.49) | 50.77 (50.47-50.92) | 1.01 |
| 8K decode | 23.75 | 23.74 | 1.00 |
| 8K prefill | 955.3 | 955.1 | 1.00 |

Neutral within D-085 (C1/C2 inside main's range, C4 1.01x). One new run's C4 cell (the first
run, `batch-new-1`) took 48.9 s instead of 14.4 s: a one-off stall of about 34 s inside its
decode, with the same page-in time, graph instantiation times, pool counters and greedy result
as the other runs; it did not recur in three further new runs (two of them the first run of
their job) or in four main runs, and is recorded unexplained. `greedy_ok` is false at C2/C4
in both arms alike, as in F11-2b (the artifact's norms; not gated).

The first attempt (`f11-3-mlx`) hung for its 80-minute timeout before the server started:
the page-cache drop opened a FIFO the shared test set leaves in the build tree (RE-081; the
drop now takes regular files only).
