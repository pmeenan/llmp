<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F7d: Llama 4 Scout NVFP4 batched decode and 8K prefill (2026-11-17)

[prereg.json](prereg.json) governs these runs. Builds are spark-native: this tree and main's
refbuild `d806e2c7`, on the same shared-store artifact `c646a9c3...`. The bench IDs were regenerated
because F7a's `ids2` had been deleted: the runtime's Scout tokenization of the first 200,000
characters of the M3 reference corpus, SHA-256 `8450287b86c9e6de...`.

## Per-op diagnosis (main, nsys node traces, spark-b, job f7d-prof)

**C4 decode.** A step took 126 ms against C1's 53 ms. Where the C4 time went:

| Part | C4 | C1 | Note |
| --- | --- | --- | --- |
| Routed experts, `llmp.moe.gemv` | 58.4 ms | 16.1 ms | Token-major at 2 to 4 tokens: each slot reads its expert's weights. |
| Dense NVFP4 vector kernels at 4 rows | 44 ms | 24.8 ms | The W4A4 GEMM started at 5 rows; at 4 rows it is 1.27-1.49x faster on every N >= 5120 shape (F7c's row-bands.json). |
| Owner attention, `flash_attn_owner_f16` | 12.3 ms | 1.7 ms (`ext_vec`) | GQA 5 takes the group-one tile, which reads K/V once per query head. |
| lm_head, BF16 | 9 ms | 8.8 ms | |

Cohort batching formed one wave. The shared expert's gate and up ran as two products, not a fused GLU.

**8K prefill.** There are two 4,096-row chunks, about 4.7 s in all:

| Part | Time |
| --- | --- |
| GGML `flash_attn_ext_f16`, GQA 5 group-one MMA | 1.69 s, about 20 TFLOPS |
| CUTLASS grouped and dense W4A4 GEMMs | 1.30 s |
| Per-call NVFP4 activation quantization (7 a layer; q/k/v and gate/up quantize the same input separately) | 0.34 s |
| Element-wise and norms | about 0.5 s |
| Gap between the chunks | 0.135 s |

## Changes

- **Dense W4A4 GEMM band by N** (`kernels/common/nvfp4_gemm_band.h`). The GEMM now starts at 4 rows
  from N 5120 and stays at 5 below.
  - Outside D-092 verify plans, the vector kernels refuse a declared weight inside that band, so a
    fused vector GLU can never keep its products from the GEMM.
- **Owner attention.** At D128, one row an owner, softcap 0 and a GQA ratio of 4 to 7, each owner
  keeps its own attention.
  - Second review: the first form refused every ratio that is not a multiple of 8, which also moved
    unmeasured ratios 2 and 3 (Gemma 3 27B's 32 over 16). It is now limited to the measured span: 5
    here, 4 and 7 in AttnSeg (D128 32 over 8: 0.26x to 0.48x joined). Ratio 6 lies between them.
  - Drafters with scale-1 attention at D128 and GQA 4 (EAGLE-3 shapes) fall in that span, where
    joining measured 2x to 4x slower. No EAGLE-3 artifact imports yet.
  - Part level, f7d-oa on spark, two runs: the joined node is 1.6x to 4.9x slower at 2 and 4 owners
    and 1,280 to 8,192 cells (prereg).

## Scout against main and vLLM v0.33.0 (spark, job f7d-g2s, tok/s)

Order: batch n, m, v, v, m, n, then speed n, v, v, n.

| Cell | this tree | main | vLLM | D-085 (>= vLLM / 1.10) |
| --- | --- | --- | --- | --- |
| C1 | 20.41 / 19.05 | 18.95 / 19.07 | 18.54 / 18.32 | pass |
| C2 | 27.70 / 28.41 | 27.17 / 27.49 | 30.50 / 29.56 | borderline (27.70 is just under 27.73) |
| C4 | 36.94 / 37.49 | 31.47 / 31.90 | 46.61 / 46.19 | fail (0.80) |
| 8K prefill | 1745-1761 | — | 2894-3064 | fail (0.57) |
| 8K decode | 18.68-18.76 | — | 18.16-18.80 | pass |

C4 gains 1.16-1.19x over main with disjoint ranges, and no cell regresses. **Scout NVFP4 is still not
served.**

## Regression cells (spark-b, job f7d-r2, `--gpu`, tok/s)

These cells ran on this tree's final form, with the narrowed owner predicate, against main's refbuild
`d806e2c7` (the tree's base). Arms alternate n, m, m, n, and the page cache is dropped before every
server start.

| Cell | this tree | main | Ratio |
| --- | --- | --- | --- |
| Qwen3.8 Flash Next `3d39c092`, C1 decode | 27.59 / 27.58 | 27.29 / 27.24 | 1.01 (no regression) |
| Llama 3.3 70B Instruct NVFP4 `75ad562e`, C4 decode | 15.57 / 15.57 | 11.05 / 11.03 | 1.41 |

Both cells pass the prereg bound (not below main beyond its run-to-run range). The ranges are
disjoint. Llama 3.3 70B's C4 gain comes from the band: its declared linears take the W4A4 GEMM at 4
rows, and its GLU splits into two GEMMs. Its attention (D128, GQA 8) keeps the grouped owner tile.

Open:
- C4: routed-expert reads at 2 to 4 tokens (expert-major from 2 tokens, untested) and the GEMM's
  roughly 65% bandwidth at 4 rows.
- C2: no margin.
- Prefill: GQA-5 prefill attention, about 1.1 s above an FA2-class kernel; activation quantization
  shared across same-input products.
