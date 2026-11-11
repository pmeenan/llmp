<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G6b: expert MMQ products in one-expert column groups (M3.5, 2026-11-06)

G6a left gpt-oss-120b's MXFP4 prefill 17.1% / 15.8% behind FP4 activations
at 8K / 32K and placed the gap in the tile kernel's main loop, by inference:
its ncu runs were refused for lack of counter permission. G6b measured the
kernel with Nsight Compute as root (owner authorization, 2026-11-06, for
profiling only). The counters showed the expert products' largest cost
was neither the loop nor the MMA rate, but DRAM traffic from the tile
order: every row tile re-read every expert's activations. GGML patch
0016 gives expert (ids) products one expert per stream-k column group
(K1's mechanism, extended), which makes every measured expert product
faster at 512-8,192 rows, for MXFP4 under all three activation packings
and for Q4_K and Q8_0.

**Results.**

- **Product A/B.** Expert products take 0.65-0.96 of main's time at
  512-8,192 rows, and 0.65-0.83 at 4,096 (`g6b-ab1`, pre-registered).
- **gpt-oss-120b prefill** with the default MXFP8 activations:

  | Depth | Main (tok/s) | Patch 0016 (tok/s) | Change |
  | --- | ---: | ---: | ---: |
  | 8K | 2,091 | 2,525 | +20.7% |
  | 32K | 1,888 | 2,243 | +18.8% |

  It passes its gates with unchanged scores (`g6b-speed1`,
  `g6b-quality1`).
- **DeepSeek V4's scored passage** is unchanged.
- **Adopted** by the pre-registered rule.
- **Gap to FP4.** The default is now −10.0% / −9.2% against FP4
  activations on the same binary, down from −16.0% / −15.1% on main's
  binary in the same job (G6a had measured −17.1% / −15.8%).

## 1. Counter profile (Nsight Compute, as root)

[ncu.sh](ncu.sh) ran `ncu --set full --clock-control none` as root
(`sudo -n` inside `spark-job --gpu`, spark-b; reports chowned back) over
`mul_mat_q` in `llmp_fp4_activation_bench`: jobs `g6b-ncu1` (main's GGML,
binary `57a9a0d6…`) and `g6b-ncu2`–`ncu4` (main `9ad25801…` and the loop
variants below). Nsight Compute 2025.3.1. Each report holds three launches per arm,
which agree to within 7%; the tables show the first.

**gpt-oss-120b gate/up, M 4,096** (K = N = 2,880, 128 experts, 4 per token;
grid 94,208 blocks = 23 row tiles × 32 column tiles × 128 experts, one tile
each, J = 128, 256 threads):

| Arm | Time | Regs | Warps active | Tensor pipe | Issue active | Top stalls (cycles per issue) | L2 hit | DRAM read |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Q8_1 | 10.54 ms | 255 | 15.6% | 16.1% | 26.8% | long scoreboard 2.25, wait 0.85, LG throttle 0.71 | 51.8% | 1,876 MB |
| MXFP8 | 10.20 ms | 254 | 15.7% | 16.8% | 13.1% | long scoreboard 4.17, LG throttle 2.37, wait 2.02, barrier 1.57 | 39.6% | 1,875 MB |
| FP4 | 7.07 ms | 255 | 16.4% | 12.7% | 14.2% | long scoreboard 4.17, LG throttle 3.71, wait 2.25 | 40.7% | 1,218 MB |

**The dense control** (gpt-oss 2,880², M 4,096; grid 736 = 23 × 32):

| Arm | Time | Tensor pipe | Issue active | Top stalls | L2 hit | DRAM read |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Q8_1 | 1.096 ms | 29.1% | 39.4% | math pipe 0.77, long scoreboard 0.76 | 92.7% | 27 MB |
| MXFP8 | 0.971 ms | 30.3% | 15.5% | LG throttle 2.56, math pipe 2.20, long scoreboard 2.11 | 93.1% | 26 MB |
| FP4 | 0.676 ms | 20.8% | 10.3% | LG throttle 4.64, long scoreboard 3.09 | 93.4% | 13 MB |

"DRAM read" is the L2's read misses (`lts__t_sectors_srcunit_tex_op_read_lookup_miss`, all to
system memory on the GB10; ncu reports no `dram__` counters there), from
[ncu_summary.py](ncu_summary.py).

Qwen3.8-27B's dense Q4_K (K 5,120, N 17,408, M 4,096): 9.7-10.3 ms,
tensor pipe 29-31%, issue active 45-48%, L2 hit 92%, stalls under 1 cycle
per issue each.

- **Occupancy is one CTA per SM** in every arm: 8 of 48 warps (15-17%),
  254-255 registers per thread.
- **Bank conflicts are minor:** 15-18 M of 149-189 M shared wavefronts in
  the Q8_1/MXFP8 expert kernel (8-12%), 1.7 M of 70 M for FP4.
- **The expert kernel is DRAM-bound by its tile order.** Its weights are
  128 × 2,880 × 2,880 × 17/32 B = 564 MB and its Q8_1 activations 16,384
  slots × 2,880 × 144/128 B = 53 MB. It read 1,876 MB from DRAM, at about
  180 GB/s, with the L2 hitting 40-52% against the dense kernel's 93%.
  Upstream's stream-k order runs the column tiles (jt, then the expert)
  fastest under each row tile. Each of the 23 row tiles therefore sweeps
  all 128 experts' activations, 53 MB against a 24 MiB L2, so they come
  from DRAM 23 times: 23 × 53 ≈ 1,220 MB. The weights are read about once
  (564 MB). That sums to the measured traffic. FP4 activations are half
  the bytes (610 MB swept), and FP4 read 658 MB less, which is that
  difference.
- **Long scoreboard (global-load latency) leads every arm's stalls.** LG
  throttle (the LSU's global-load queue, from 4-byte loads) is second for
  FP4 and MXFP8. The dense kernels, whose loads hit L2, are the same
  1.44× apart (MXFP8 against FP4) as the expert kernels.

So two causes stack. Format-generic DRAM re-reads from the tile order make
the expert products about 2.4× less efficient than dense at the same
shape, in every arm. The loop's latency exposure at occupancy 1 is the
MXFP8/FP4 ratio, and it is also present in dense.

## 2. What was tried in the loop (iterations, not registered)

The first G6b agent wrote a software pipeline into a local GGML copy
(spark-b `~/src/llmp-wt/g6b-ggml`, built through
`LLMP_SOURCE_OVERRIDE_GGML`). It had two stages:

- `y_async`: a second src1 tile, so each activation half is copied with
  `cp.async` while the previous half multiplies;
- `x_stage`: the next iteration's MXFP4 weight rows are staged with
  `cp.async` and decoded from shared memory.

Five variants were built (`g6b-build1`–`5`) and compared with main's
binary in alternating runs (`g6b-qab1`–`5`, medians of 9). The sources of
a1, a2 and a4 were overwritten by later variants. a3 is `y_async` alone
(shared memory 57.9 → 76.3 KB) and a5 is both stages (96.8 KB).

| Variant | gate/up M 4,096, MXFP8 | DSv4 down, MXFP8 | dense MXFP8 | Q4_K dense | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| main | 10.8-11.2 ms | 18.1-18.9 | 1.20-1.22 | 10.5-10.9 | |
| a1 | 14.86 | 22.82 | 2.05 | 10.81 | long scoreboard 11.8 cycles/issue (ncu; report not kept); rejected |
| a2 | 10.95 | 18.81 | 1.17 | 10.26 | |
| a3 | 11.29 | 19.11 | 1.19 | 10.79 | ncu: MXFP8 10.62 ms, long scoreboard 6.1 |
| a4 | 11.52 | 19.49 | 1.20 | 11.20 | |
| a5 | 11.34 | 19.41 | 1.04 | 9.94 | ncu dense: Q8_1 −15%, MXFP8 −21%, FP4 −7% |

None of the variants moved the expert products, which are bound by the
DRAM re-reads above. a5 helped the dense products, whose operands hit L2.
That pointed at the tile order.

## 3. The tile order (iterations g6b-cg1, g6b-cg2)

K1 (patch 0014) already decodes the stream-k tile index in column groups,
but only for dense products. Its `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP`
override forces a group on expert launches too, so main's binary measured
the change before any code was written. In job `g6b-cg1` (M 4,096,
medians of 9), gate/up MXFP8 took 10.89 / 10.76 ms in upstream's order
(two runs), against 7.37 ms with groups of 32 (one expert's column tiles),
7.01 ms with 64, 7.50 ms with 16 and 7.45 ms with 8. Q8_1 and FP4 moved
the same way, and so did gpt-oss down and DSv4 down. A group of one
expert (32 tiles) was within 6% of the best on every shape. Job `g6b-cg2`
then forced one expert per group (rows / 128 tiles) at 512-8,192 rows.
It measured 0.62-0.95× of upstream's order on main's binary. On a5 it
measured another 0.80-0.99× for Q8_1 and MXFP8, and 0.92-1.08× for FP4,
which is slower at 512-1,024 rows.

## 4. The design: GGML patch 0016

[`0016-llmp-mmq-expert-column-groups.patch`](../../../third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch)
adds `mmq_llmp_expert_column_group_rule` to `mmq.cuh`. An expert (ids)
launch on the stream-k path takes groups of `ntx` tiles (one expert's
column tiles), so `mmq_llmp_tile_coords` runs the tiles in this order:
expert, then row tile, then the expert's column tiles. In-flight blocks
then share one expert's activation tiles through L2, and its weight tiles
across its column tiles. The rule has no L2 term: grouping by expert never
makes a tile's reuse distance longer than upstream's order, which reuses
an activation tile only after every expert's column tiles. It does not
make one expert's activations fit, though: one expert on all 8K tokens at
K 2,880 in Q8_1 is about 26.5 MB against the 24 MiB L2. It was measured at
512-8,192 rows. The override still wins (the A/B switch). Dense products
keep K1's rule and batched products upstream's order.

- **Each tile's arithmetic is unchanged.** Only the block that computes
  the tile changes, so whole-tile launches (stream-k tiling at 90% wave
  efficiency or more, every expert shape here) give the same bits.
  Launches below 90% split tiles across blocks, and the order moves the
  split points, so their bits change; the review's host simulation found
  a different set of split tiles in 123 of 754 such launches. The served
  shapes at 9-8,192 tokens were all whole-tile (worst efficiency 96%), but
  other devices and the override reach split launches.
  `SplitExpertTileProductsInOneExpertGroupsMatchTheReference` runs one
  (4 × 2 × 8 = 64 tiles on 48 blocks) against FP64 only, and checks that the
  launcher's choice is bit-identical to forcing `ntx` = 2 and differs from
  upstream's order and from groups of one, so the launcher's argument is
  pinned to `ntx`.
- **Where it applies.** Every expert MMQ product on the stream-k path,
  every weight type: MXFP4 and NVFP4 at every width (FP4 types never take
  the compact list), and the other types where `compact_experts` is off
  or below its row threshold (2,048; 1,024 for Gemma 4 26B-A4B's rules).
- **The compact list.** Patch 0004's compact launch already runs row tiles
  fastest over a list of non-empty tiles, so it is unchanged.

The loop pipeline (section 2) is not part of this slice. Its gain on top
of the grouping is real for Q8_1 and MXFP8 (section 3), but it is
MXFP4-specific in `x_stage`, regresses FP4 at small widths, and needs its
own correctness work. It is recorded as the next lead.

## 5. Product A/B (pre-registered: [prereg-product.json](prereg-product.json) `4a3a9d8c…`)

Job `g6b-ab1`, spark-b, [ab.sh](ab.sh) and [ab_table.py](ab_table.py).
The old binary is `fa2fef6d…` (main `57e71003` with G6b's benchmark
source as it was then) and the new one `12e18d6e…` (plus patch 0016).
The benchmark source was reformatted (whitespace only) after this job,
so these binaries are not byte-exact builds of the final source; see
the rerun below. The runs went
old, new, old, new; each value is the mean of a binary's two medians
of 9. A selection:

| Shape | Arm | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gpt-oss gate/up | Q8_1 | 0.928 | 0.843 | 0.739 | **0.704** | 0.713 |
| | FP4 | 0.895 | 0.847 | 0.755 | **0.750** | 0.793 |
| | MXFP8 | 0.941 | 0.769 | 0.693 | **0.654** | 0.674 |
| gpt-oss down | Q8_1 | 0.885 | 0.849 | 0.752 | **0.716** | 0.740 |
| | FP4 | 0.946 | 0.827 | 0.749 | **0.747** | 0.825 |
| | MXFP8 | 0.958 | 0.807 | 0.681 | **0.663** | 0.700 |
| DSv4 down | Q8_1 | 0.919 | 0.892 | 0.851 | **0.767** | 0.813 |
| | FP4 | 0.917 | 0.867 | 0.823 | **0.828** | 0.891 |
| | MXFP8 | 0.916 | 0.869 | 0.807 | **0.726** | 0.807 |
| Gemma 4 26B Q4_K gate (K 2,816, N 704, 8/token) | Q8_1 | 0.926 | 0.817 | 0.776 | 0.728 | 0.719 |
| Gemma 4 26B Q8_0 down (K 704, N 2,816) | Q8_1 | 0.956 | 0.848 | 0.765 | 0.766 | 0.820 |
| dense gpt-oss 2,880² (control) | 3 arms | 1.003-1.013 | 1.010-1.017 | 0.997-1.005 | 0.994-1.011 | 1.001-1.049 |
| dense Qwen3.8-27B Q4_K / Q8_0 (control) | Q8_1 | 1.006 | 1.001-1.005 | 0.978-1.001 | 1.002-1.009 | 1.002-1.018 |

New/old; the full table is in the job log. At 4,096 rows, gpt-oss gate/up
MXFP8 takes 7.08 ms against 10.82, and FP4 5.70 against 7.60.

**Rule met.** Every MXFP4 expert row at 4,096 rows is at most 0.828
(rule: ≤ 0.95), and every expert row at every width at most 0.958
(rule: ≤ 1.05). The dense controls stay within 0.95-1.05 (worst 1.049,
Q8_1 at 8,192), as the patch leaves them alone.

**Rerun on the final source** (job `g6b2-ab`, after review and the rebase
onto main `b0c2111f`). Both binaries were rebuilt from the final
benchmark source: old `92bf8ed2…` (main `b0c2111f`) and new `bda46b61…`
(this tree). The same rule holds. Expert rows are 0.648-0.966 at every
width, and 0.648-0.876 at 4,096 rows. The worst MXFP4 row at 4,096 is
DSv4 down under FP4, at 0.876. Dense controls are 0.977-1.020. At 4,096
rows, gpt-oss gate/up takes 7.05 ms against 10.89 under MXFP8, and 5.68
against 7.91 under FP4.

The CPU half of the first round's checks, job `g6b-cpu1`, failed with
rc 8, "No tests were found". Its `-LE gpu` excluded the
`GgmlMmqColumnGroup` tests, which carry the gpu label. They passed in
`g6b-gpu2`, and again in `g6b2-gpu4`.

## 6. Models (pre-registered: [prereg-model.json](prereg-model.json) `10a92971…`)

[run.sh](run.sh) on spark-b. The old runtime is `5b9e5b65…` (main
`57e71003`) and the new one `afde16d3…` (main plus G6b). After these
runs, patch 0016 changed only in a comment, a test was added, and the
tree was rebased onto main `b0c2111f`. That commit is G7's node-pool
refill gap, which does not touch MMQ. The runs under "Other models" use
the rebased final tree. Every
job printed the pre-registration's, the inputs' and both runtimes' hashes
first.

**gpt-oss-120b quality on the new runtime** (job `g6b-quality1`; chunk
4,096; depth phase; 9,215 targets):

| Arm | Truth: mean \|ΔNLL\| (≤ 0.250) | Hard | PPL | llama.cpp depth (≤ 0.563) |
| --- | ---: | ---: | ---: | ---: |
| default (MXFP8) | **0.2096, pass** | 384 | −0.70% | 0.481, pass |
| Q8_1 | 0.2069, pass | 380 | +6.53% | 0.522, pass |
| FP4 | 0.3881, FAIL (as before) | 1,079 | +11.78% | 0.538, pass |

These are G6a's scores to the last digit. Whole-tile launches give each
tile the same bits in either order, and the product test asserts it.

**gpt-oss-120b speed** (job `g6b-speed1`; [speed_table.py](speed_table.py);
slots 1, chunk 4,096; medians of valid repeats; each arm's cold first 8K
repeat is invalid by the rule):

| Arm | Depth | Main | Patch 0016 | Change | Decode main / new |
| --- | ---: | ---: | ---: | ---: | --- |
| **default (MXFP8)** | 8,192 | 2,091.5 | **2,525.4** | **+20.7%** | 50.68 / 51.14 |
| | 32,768 | 1,888.1 | **2,243.3** | **+18.8%** | 42.19 / 42.01 |
| Q8_1 | 8,192 | 2,008.5 | 2,393.1 | +19.1% | 51.03 / 50.94 |
| | 32,768 | 1,829.2 | 2,136.4 | +16.8% | 42.33 / 42.04 |
| FP4 | 8,192 | 2,490.7 | 2,807.2 | +12.7% | 50.83 / 50.96 |
| | 32,768 | 2,223.2 | 2,471.2 | +11.2% | 42.38 / 42.34 |

Decode at slots 1 is one row a step, which runs the vector kernels, so
this table's decode columns cannot move. Decode of more than eight rows
(C9-C12 waves) and speculative verify steps take the tile kernel's
expert products and so the new order (with one column tile per expert,
expert then row tile instead of row tile then every expert); they are
measured under "Other models" below.

**DeepSeek V4 Flash 0731** (job `g6b-dsv4`, `speed_gate.py quality`, the
default arm). The scored passage is 2.78305 nats on both runtimes (966
tokens), with identical scores (`89cf7028…`) and identical replies.
`Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences`
passes on the new tree (`g6b-models1`). DSv4 prefill speed was not
measured.

**Decision.** (a) The default and Q8_1 arms pass the truth gate, and
every arm passes the llama.cpp gate. (b) Default prefill is +20.7% /
+18.8%, against the required 2%. (c) DeepSeek's passage moved 0 nats and
FixedPrompt passes. **Adopted.**

### Other models (after review; [cross.sh](cross.sh), spark-b)

**Which served models change order.** Every approved MoE GGUF
(`src/runtime/approvals.cc`) runs some expert products on the stream-k
path, and those now take the new order:

- `gpt-oss-120b-mxfp4`;
- both DeepSeek V4 Flash 0731 GGUFs. Their MXFP4 `ffn_down_exps` change at
  every width, and their other experts below 2,048 rows;
- `qwen3.8-flash-next-ud-iq3_xxs`;
- `gemma-4-26b-a4b-it-ud-q4_k_m`, below 1,024 rows;
- `ornith-1.5-35b-a3b-q4_k_m` (qwen35moe) and `glm-4.7-flash-q8_0`
  (deepseek2 MoE), below 2,048 rows.

Decode steps of more than eight rows and speculative verify steps also
change order, at any of these widths. Unchanged: Qwen3.8 Flash Next
ModelOpt (llmpalooza's grouped GEMM), MLX (MLX kernels), and the dense
models (Qwen3.8-27B, Muse Glimmer).

**Runtimes.** Old is `1b9d275b…` (main `b0c2111f`). New is `97ecf54c…`
(this tree rebased onto `b0c2111f`, the final source). Every job printed
both hashes first.

**DeepSeek V4 Flash 0731 GGUF** (job `g6b2-dsv4`). This is
`speed_gate.py`'s deepseek family: DSpark speculation, chunk 4,096, an
8K-class prompt at C1. Two ABBA blocks after a priming run; the 8 runs
were all valid. Values are the means of each arm's four runs. Slowdown is
positive when new is slower:

| Metric | Old | New | Slowdown | sd over blocks |
| --- | ---: | ---: | ---: | ---: |
| C1 prefill (s) | 8.652 | 8.623 | −0.34% | 0.18% |
| C1 decode (tok/s) | 34.48 | 34.61 | −0.36% | 0.68% |
| C2 decode (tok/s) | 34.95 | 34.90 | +0.15% | 0.61% |
| C4 prefill (s) | 36.23 | 36.19 | −0.11% | 0.03% |
| C4 decode, speculative (tok/s) | 53.28 | 52.71 | **+1.08%** | 0.13% |

DSv4's prefill does not move. Its MXFP4 down products, the only experts
that change at chunk 4,096, are a small part of the step. C4 speculative
decode is 1.1% slower, and the difference is consistent across the two
blocks. That is within the coarse 10% check but not inside its own block
noise; two blocks give no gate verdict.

**Qwen3.8 Flash Next UD-IQ3_XXS** (job `g6b2-qwen`). This is
`speed_gate.py`'s qwen38-gguf family with `prefill_chunk = 1024` in both
arms (`$G6B2_DATA/qwen38-gguf-c1024.toml`, written by cross.sh), so a C1
prompt's routed products take the new order. Two ABBA blocks, all
valid:

| Metric | Old | New | Slowdown | sd over blocks |
| --- | ---: | ---: | ---: | ---: |
| C1 prefill (s) | 8.964 | 8.818 | **−1.64%** | 0.02% |
| C1 decode (tok/s) | 33.42 | 33.41 | +0.05% | 0.15% |
| C2 prefill (s) | 14.59 | 14.58 | −0.07% | 0.05% |
| C4 prefill (s) | 25.62 | 25.59 | −0.12% | 0.30% |
| C4 decode (tok/s) | 75.82 | 76.05 | −0.30% | 0.28% |

C1 prefill is 1.7% faster. C2 and C4 join their prompts' chunks past
2,048 rows, which take the compact list, and do not move.

**gpt-oss-120b C12** (job `g6b2-c12`). F1's `bench.py batch --cells 12`
at 12 slots, 12 prompts of 1,024 IDs, 128 tokens each. One block,
old/new/new/old:

| Run | Decode (tok/s) | Prefill wall (s) |
| --- | ---: | ---: |
| old | 100.19, 101.71 (mean 100.95) | 8.670, 8.654 |
| new | 101.88, 97.87 (mean 99.88) | 7.775, 7.616 |

- **Decode is −1.1%.** gpt-oss's own C12 run-to-run spread is about 8%
  (approvals.cc), so this is within noise.
- **The joined 12K-row prefill is 11% faster.**
- **Greedy agreement is the same in all four runs.** Request 11 parts at
  step 8 against its solo reply, and the other 11 are near ties. This is
  the C12 exception already accepted.

**GLM-4.7-Flash Q8_0 Q-gate** (job `g6b2-glm`, new runtime). F5's
pre-registered bounds `bounds-short.json` (`15362d53…`) and
`bounds-depth.json` (`8e5470d7…`), unchanged. The references are F5's,
copied from spark. The native dumps use 512-row chunks, all on the new
order. Every comparison against all five llama.cpp geometries passes:

| Phase | Mean \|ΔNLL\| (vs 512 / b8 / b64 / b2048 / faoff) | Hard mismatches | F5's final run |
| --- | --- | --- | --- |
| short (1,023 targets) | 0.0654 / 0.0662 / 0.0635 / 0.0637 / 0.0626 | 1 / 0 / 0 / 0 / 0 | 0.0668 / 0.0681 / 0.0655 / 0.0659 / 0.0631 |
| depth (9,215 targets) | 0.0697 / 0.0685 / 0.0690 / 0.0699 / 0.0679 | 8 / 7 / 9 / 14 / 6 | 0.0679 / 0.0702 / 0.0667 / 0.0686 / 0.0681 |

F5's final run is on an older runtime, so it gives context only and is
not an A/B.

**Not run.** Ornith's Q-gate and model prefill: GLM's Q-gate covers a
second order-changing GGUF family's quality. Gemma 4 26B's model
prefill: its threshold is 1,024 rows, so only partial last chunks
change. Qwen3.8-27B is dense.

## 7. The remaining gap to FP4

The default (MXFP8) is −10.0% / −9.2% against FP4 activations on the same
binary at 8K / 32K. Q8_1 is −14.8% / −13.5%. On main's binary in the same job
(`g6b-speed1`) they were −16.0% / −15.1% and −19.4% / −17.7% (G6a had
measured −17.1% / −15.8% and −19.3% / −18.0%).

At 4,096 rows, gpt-oss gate/up MXFP8 takes 7.08 ms against FP4's 5.70.
That 1.24× ratio is close to the dense kernels' 1.33-1.44×, which comes
from the loop: occupancy 1, 256 values per load round, and LG-throttled
4-byte loads.

- **Next lead.** The `cp.async` pipeline of section 2 (a5) is worth
  another 0.80-0.99× for Q8_1 and MXFP8 on grouped expert products. Its
  `x_stage` is MXFP4-only, and it regresses FP4 at 512-1,024 rows, so it
  needs a format-generic src0 stage and its own tests. Its source is kept
  on spark-b in `~/src/llmp-wt/g6b-ggml` until the orchestrator decides.
- **Not tried.** Packed FP4 weights at K 512 per round, and fewer
  registers for occupancy 2.
- **Also open.** Patch 0004's compact list for MXFP4/NVFP4, and the
  compact row thresholds of other types against the grouped stream-k
  order. Both were measured only against upstream's order.

## Files

| File | What |
| --- | --- |
| [ncu.sh](ncu.sh), [ncu_summary.py](ncu_summary.py) | The counter profile (root ncu under `spark-job --gpu`) and its summary (the tables of section 1) |
| [prereg-product.json](prereg-product.json), [ab.sh](ab.sh), [ab_table.py](ab_table.py) | The product A/B and its rule |
| [prereg-model.json](prereg-model.json), [run.sh](run.sh), [speed_table.py](speed_table.py) | The model runs and their rule |
| [cross.sh](cross.sh) | The runs after review: DSv4 and Qwen3.8 GGUF matched speed blocks, gpt-oss C12, and GLM-4.7-Flash's Q-gate |
| [cg_sweep.sh](cg_sweep.sh), [cg_ntx.sh](cg_ntx.sh) | The column-group iterations of section 3 (`g6b-cg1`, `g6b-cg2`), kept as they ran. They are not registered, and their `bench-base` binary is gone |
| `benchmarks/fp4_activation_bench.cc` | Gains the dense Qwen3.8-27B Q4_K / Q8_0 and Gemma 4 26B Q4_K / Q8_0 expert shapes |
| `third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch` | The change |
| `tests/unit/ggml_ext_ops_test.cc` | `ExpertTileProductsInOneExpertGroupsKeepUpstreamsBits` (FP64 reference, NaN-initialized output, bits equal to upstream's order) `SplitExpertTileProductsInOneExpertGroupsMatchTheReference` (a split stream-k launch against FP64; pins the launcher's group to `ntx`) and `TheExpertRuleTakesOneExpertsTilesPerGroup` |

Raw ncu reports, dumps and logs stayed on spark-b under
`~/.local/share/llmp/m35-g6b/` and `m35-g6b2/` until cleanup. Section 2's
a1 counter figure ("long scoreboard 11.8") has no surviving report, and
neither do the a1, a2 and a4 sources (iterations, not adopted).

## Accepted exception (orchestrator, 2026-11-07)

DSv4 GGUF C4 speculative decode is 1.08% slower under the new order. The result is consistent across both blocks (sd 0.13%) and sits inside D-085's coarse 10% check, with no gate verdict from 2 blocks. It is accepted because the slice's purpose is the expert-prefill win (+19–21% on gpt-oss), and DSv4's prefill and C1 decode are unchanged or faster. A follow-up check for G6: re-measure DSv4's speculative verify steps (9+ rows, MMQ ids) once the loop-pipeline lead (spark-b ~/src/llmp-wt/g6b-ggml) is tried.
