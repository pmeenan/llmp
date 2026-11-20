<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GDN86: GDNP's prefill fusions on sm_86 (M3.5, 2026-11-20)

GDNP2 and GDNP3 (`../m35-gdnp/README.md`, parts 3 and 4) selected `gdn_chunk`,
`gdn_chunk_gate` and `gdn_gate_products` on GB10 only. This slice screens them
on the workstation's RTX 3080 Ti (sm_86, 80 SMs, 12 GB) against their unfused
paths and enables each where it wins (rule 11: at least 1.05x, or a smaller
gain with disjoint ranges). GB10's policy is unchanged.

## Method

The existing benches (`llmp_gdn_chunk_bench`, `llmp_gdn_gate_products_bench`),
Qwen3.8-27B's shape, `native` preset (sm_121 + sm_86 SASS), under `hostlock
shared`; `screen.sh` runs 3 invocations of each form at 64, 256, 512, 1,024,
2,048, 4,096 and 8,192 rows (7 alternated samples of 10 launches each, 21 a
arm), `agg.py` tabulates. ms a launch, medians (min-max); ratio of medians,
worst pair (unfused min over fused max; above 1 means disjoint ranges).

## Resources at sm_86's limits

`GdnChunkedKernel<8>` takes 91,648 B of dynamic shared memory a CTA (the gated
form 2 KB more, never selected here) against sm_86's 99 KB opt-in: it launches
and passes its unit tests (below). With 100 KB of shared memory an SM holds one
CTA (8 warps), and the grid is one CTA a value head, 48 for Qwen3.8-27B on 80
SMs, so 60% of the SMs work and the time does not shrink with more rows per
head. A head split (the plan.md open item for M4's tensor parallelism) would
help here too; not done in this slice.

## Operator screens (RTX 3080 Ti, 3 x 7 samples)

`gdn_chunk` (conv and key repeats in the recurrence's loads) against
llmp.gdn.conv + chunked (the unfused arm has no repeat, a lower bound):

| Rows | F32 rows: conv + chunked | chunk | ratio (worst) | BF16 rows ratio (worst) | key-grouped ratio (worst) |
| --- | --- | --- | --- | --- | --- |
| 64 | 0.0613 | 0.0589 | 1.04 (0.94) | 0.94 (0.93) | 1.04 (1.00) |
| 256 | 0.1964 | 0.1880 | 1.04 (0.94) | 0.97 (0.96) | 1.04 (1.03) |
| 512 | 0.3766 | 0.3597 | 1.05 (0.94) | 0.97 (0.97) | 1.05 (1.04) |
| 1,024 | 0.7374 | 0.6991 | 1.05 (0.95) | 0.98 (0.97) | 1.06 (1.05) |
| 2,048 | 1.4716 | 1.3909 | 1.06 (1.04) | 0.98 (0.97) | 1.07 (1.06) |
| 4,096 | 2.9104 | 2.7289 | 1.07 (1.04) | 0.96 (0.96) | 1.07 (1.05) |
| 8,192 | 5.7823 | 5.4377 | 1.06 (1.05) | 0.96 (0.95) | 1.06 (1.05) |

`gdn_chunk_gate` (gated norm in the epilogue) against chunk + norm-gate:

| Rows | F32 z | BF16 z |
| --- | --- | --- |
| 64 | 0.98 (0.97) | 0.99 (0.98) |
| 256 | 0.98 (0.97) | 0.92 (0.92) |
| 512 | 0.97 (0.96) | 0.91 (0.90) |
| 1,024 | 0.96 (0.96) | 0.90 (0.89) |
| 2,048 | 0.96 (0.95) | 0.89 (0.89) |
| 4,096 | 0.95 (0.94) | 0.88 (0.88) |
| 8,192 | 0.95 (0.94) | 0.88 (0.88) |

`gdn_gate_products` against the unfused arm (BF16: BF16 conversion + 2 GEMMs +
gates; F16: GGML's own two F16 `mul_mat` + gates), ms medians, ratio (worst):

| Rows | BF16 unfused | fused | ratio | F16 unfused | fused | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 0.0198 | 0.1074 | 0.18 (0.18) | 0.0227 | 0.1077 | 0.21 (0.21) |
| 256 | 0.0304 | 0.1228 | 0.25 (0.24) | 0.0509 | 0.1229 | 0.41 (0.41) |
| 512 | 0.0452 | 0.1312 | 0.34 (0.34) | 0.0780 | 0.1315 | 0.59 (0.59) |
| 1,024 | 0.0830 | 0.1383 | 0.60 (0.60) | 0.1235 | 0.1383 | 0.89 (0.89) |
| 2,048 | 0.1736 | 0.1694 | 1.03 (1.02) | 0.2337 | 0.1699 | 1.38 (1.34) |
| 4,096 | 0.3378 | 0.1693 | 2.00 (1.95) | 0.4291 | 0.1689 | 2.54 (2.30) |
| 8,192 | 0.5365 | 0.3537 | 1.52 (1.47) | 0.8505 | 0.3590 | 2.37 (2.18) |

## Policy (capabilities.cc; GB10's unchanged)

| Fusion | sm_86 |
| --- | --- |
| `gdn_chunk`, F32 rows | selected from `kGdnChunkSm86Rows` = 2,048 rows (1.06-1.07x, disjoint from 2,048; 1,024 overlaps: worst 0.95) |
| `gdn_chunk`, BF16 rows | declined (0.94-0.98x at every count) |
| `gdn_chunk_gate` | declined (0.88-0.99x, F32 and BF16 z) |
| `gdn_gate_products`, F16 | selected from `kGdnGateProductsSm86Rows` = 2,048 rows (1.38x; 1,024 loses at 0.89x) |
| `gdn_gate_products`, BF16 | declined (arch-independent quality decline; its sm_86 speed also only wins from 4,096) |

`gdn_chunk` is one threshold for the tiled and the key-grouped forms (the
key-grouped screen would also pass from 512 at 1.05x, but the tiled form's
ranges overlap below 2,048 and the capability does not tell them apart; the
real graph's unfused arm also copies the repeats, so the bench's ratios are
lower bounds). The wins are paper cuts: operator-level 1.06-1.07x for the chunk
fusion; the products are the larger gain (1.4-2.5x at 2,048 rows and up).

## Correctness on sm_86

Unit tests on the RTX 3080 Ti (`qwen38_fused_test`: 22 passed, including
`GdnChunkIsTheConvolutionAndChunkedRecurrence` (NMSE 4.1-4.5e-11 attention and
state, 3.4e-11 gated, against FP64) and `GdnGateProductsAreTheProductsAndTheirGates`
(decay <= 9e-12, beta <= 2e-12 against FP64); `ggml_lower_qwen38_test` and
`planner_test` Gdn* passed). The bench's fused-against-unfused NMSE on sm_86 is
3e-12 for BF16 weights but 5e-7 to 5e-6 for F16: that is the unfused arm
(GGML's cuBLAS F16 path rounds its products to F16 on sm_86), not the fused
kernel, which matches FP64 to 1e-11.

## End to end

No Qwen3.5-family (GDN) artifact is imported on the workstation (its store
holds only Llama 3.2 1B imports); the one small archived GDN checkpoint,
Qwen3.5-4B NVFP4 GGUF (`4efc3adb...`), was imported on a Spark only, and
importing it plus a main refbuild for a 3-round A/B was not done. The operator
screen is the evidence; no end-to-end A/B was run, and none is claimed.
