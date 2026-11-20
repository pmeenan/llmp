<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM5: per-shape tile choice by measurement (M3.5, 2026-11-19)

Slice XM5 looks for product-kernel selections that still use fixed
heuristics and measures them on the GB10 against their alternatives. Where an
alternative wins, a measured rule with provenance replaces the heuristic.
Bounds and the decision tree are in `prereg.json`, written before the
screens.

## 1. Census of fixed selections (main 851e66d9)

The census covers every place that picks a tile, split, rows per block or
kernel variant for a weight product without a measurement behind it. Rules
that are already measured are listed in section 2 and were left unchanged.
Paths are relative to `src/kernels/`.

| # | Where | Family | Fixed choice and its basis | XM5 |
| --- | --- | --- | --- | --- |
| 1 | `decode/fp8_gemm.cu` `kNarrowRows` | block-FP8 W8A8 GEMM (CUTLASS SM120) | 64-row ping-pong tile up to 256 rows, then the 128-row cooperative tile (vLLM's bound) | **screened; now a measured rule** (section 3) |
| 2 | `decode/fp8_gemm.cu` `kSwizzle` | same | swizzle 8 once N x K exceeds the L2 (vLLM's) | **screened; now a measured rule** (section 3) |
| 3 | `ggml/capabilities.cc` MmvqRouted, `ggml/mul_mat_q.cu` | GGUF MMVQ / MMQ / cuBLAS crossover | per-cc column bounds, copied from upstream llama.cpp | deferred: the reference's own tuning, already overlaid by measured ranks (section 2) |
| 4 | `ggml/mul_mat_q.cu` ChosenTile | GGUF MMQ tile width J | fewest column tiles (upstream `ggml_cuda_mmq_get_J_best`) | deferred: upstream rule; `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP` can screen it |
| 5 | `ggml/mmvq_rows.cu` RowsWarps | GGUF MMVQ warps and rows per block | llama.cpp v0.9.0's per-architecture table, which has a GB10 row | deferred: upstream's GB10 measurement |
| 6 | `ggml/mxfp8_cutlass.cu`, `ggml/nvfp4_cutlass.cu`, `ggml/moe_cutlass.cu` | MXFP8 / NVFP4 / grouped-MoE CUTLASS | one tile each; swizzle 8 along N past 4,096 rows | not screened. No second tile is instantiated. The swizzle only matters once the weight outgrows the L2, and the dense MXFP8 linears these GEMMs serve (Qwen3.8 Flash, e.g. 640 x 2,560) fit in it |
| 7 | `ggml/llmp_ops.h` kMxfp8VecWaveColumns, `ggml/capabilities.cc` AcceptsMxfp8Gemm | MXFP8 vector vs GEMM | vector up to 16 rows | not screened: 16 is the vector kernel's width cap, and below it the 128-row GEMM tile is mostly empty |
| 8 | `ggml/capabilities.cc` Mxfp8SchedulePriority | MXFP8 vector schedules | grid-size classes (4x and 16x SMs) | not screened: U7a's `qwen38_mxfp8_tune --selected-only` covers these schedules |
| 9 | `decode/products.cc` RunMatrix | decode matrix template | 16- or 64-row tile at 16 rows | not screened: the matrix template runs only past the 16 vector rows, so the 16-row branch is reached only when policy lowers `vector_rows` |
| 10 | `decode/i16_products.cu` | block32-i16 recipe (Q8_0) | rows class 1-9 | not screened: niche recipe |
| 11 | `exl3/validate.h` kGemvMaxRows | EXL3 GEMV vs GEMM | GEMV up to 8 rows (upstream's EXL3_GEMV_MAX_M) | already screened by D2f-1c (`exl3_decode_screen`) |
| 12 | `decode/templates.cuh` StagedAtomsOuts | NVFP4 scale-atom vectors | 4 output rows a warp | measured as a constant by F7f; left alone |

Selections in files other slices own were left out: `decode/nvfp4_w4a8*`
(XM8c) and `exl3/heavy_moe.*` (D2f-2e).

## 2. Already measured (unchanged)

- `ggml/measured_ranks.h`: MMVQ vs `llmp.vecq` by column (GB10, sm_86), XM7's
  routed ranks, fused-GLU ranks.
- `decode/affine_tiles.h`: affine tiles, prepared rows (XM8b), AffineWideRule.
- `common/nvfp4_gemm_band.h` and `decode/launch.h` Nvfp4VectorRows (F7c).
- `decode/products.h`: kDequantGemmMinRows (F11-2a), kFp8GemmMinRows (FP8P),
  kFp8FusedMinRows (XM4).
- `exl3/packed_tuning.cc` DefaultGemmPlan and frozen records (D2f-1c);
  `exl3/selected_source.h` grouped crossover (D2f-2b).
- `ggml/vecq.cu` kSchedules; `ggml/llmp_moe.cu` expert-major GEMV (F7e).
- `decode/templates.cuh` VectorOutsOf (Q35-C4).

None of the screens found a case for a shared table format. The measured
rules key on different things (encoding x columns, K x rows, N x rows, grid
fill), and each already lives next to the kernel it governs. XM5 keeps that
pattern.

## 3. Block-FP8 GEMM: tile and swizzle

Tool: `llmp_decode_templates --case fp8_tiles` (spark-native, spark-b,
`--gpu`, cache dropped). It covers 14 block-FP8 shapes: Qwen3.8-27B-FP8's
seven linears, MiMo-V2.6's and DeepSeek V3's. Rows run from 16 to 8,192,
plain and with the epilogue residual. Arms alternate per batch, 32 reps x
5 batches. Weight copies rotate so that at least 256 MiB of codes stream from
DRAM, and the input is quantized in every call. All 672 tile cells and
224 swizzle cells are bit-identical (relative RMS 0). Raw: `tiles*.jsonl`,
`swizzle.jsonl`, `confirm*.jsonl`.

**Tile (64 vs 128 rows).** From 512 rows the 128-row tile is 1.05-1.48x
faster on 12 of the 14 shapes. The exceptions are MiMo's shared_up (N 2,048),
where the 64-row tile is 1.14x at 512 rows, and DeepSeek's q_b_proj, which is
within noise. Both stay at 128 rows, as before: no generic rule separated
them. This is an open item. Up to 256 rows the 64-row
tile is as fast or faster: no disjoint loss beyond 1/1.05, and 1.23-1.36x
on N 1,024. Both confirm the fixed bound. Between those, at 320 and 384 rows,
the results are mixed. On most shapes the two tiles are within noise, and
Qwen3.8 down_proj's add form at 320 rows is 0.941x with the 64-row tile.
On Qwen3.8's kv_proj (N 1,024), where the 128-row grid fills at most half
the SMs, the 64-row tile is 1.23-1.29x faster. At 512 rows that grid fills
two thirds of the SMs and the 128-row tile wins again. Rule: 64 rows up to
256, and also up to 384 rows while ceil(N/128) x ceil(rows/128) <= SMs / 2.
The band's win rests on one measured shape: kv_proj is the only screened
shape whose grid falls inside it. The next screen should add a small-N shape
(DeepSeek's kv_a_proj, N 576).

**Swizzle (1, 2, 4, 8).** Nothing changes below 1,024 rows. At 4,096 and
8,192 rows a swizzle of 8 beats 4 by 1.06-1.17x and beats none by up to 3x.
The one exception is DeepSeek's q_b_proj (K 1,536), where a swizzle of 2 is
1.15x faster at 4,096 rows. It is left as an open item.
At 1,024 rows a swizzle of 2 is 1.01-1.15x faster on the 11 shapes with
K >= 4,096. On DeepSeek's q_b_proj (K 1,536) it is 0.95x. At 2,048 rows it
loses on the long-K shapes.

**Confirmation** (`confirm-*.jsonl`, `--confirm on`: the measured rule against
the fixed one, rows in between included). Tile: Qwen3.8's kv_proj is
1.23-1.28x faster at 288, 320, 352 and 384 rows, plain and with the add
(disjoint except add at 352). At 256 and 512 rows the two rules pick the same
tile. Swizzle: the win belongs to exactly eight 128-row tiles. At 960 and
1,024 rows a swizzle of 2 runs on 44 cells: every shape with K >= 4,096 whose
weight outgrows the L2, plain and with the add. On 36 of them it is
1.03-1.16x faster with disjoint ranges, and 31 of those are at least 1.05x. The rest are 0.994-1.03x, none
disjoint slower: MiMo q_proj (K 4,096, the shortest K) and Qwen3.8 gdn_z
are near 1.00x. At seven tiles (832 and
896 rows) it is 0.97-0.99x, with three disjoint cells at 0.975-0.984x. At nine
(1,088 rows) it is neutral.

**Noise floor.** The confirmation screen holds A/A cells, where both arms run
the same configuration (kv_proj and shared_up never swizzle, N x K below the
L2; every 768-row cell). They land 0.926-1.106 apart, some with disjoint
ranges. Disjoint ranges in this screen are therefore unreliable below about
3-5%: the 1.03x cells and the 0.97-0.99x at 832 and 896 rows that set the
band's lower edge are within that noise. The 1.11-1.16x cells and the
end-to-end 1.040 stand.

**Rules** (`decode/fp8_gemm.cu`, constants commented with this provenance):

- tile: 64 rows up to 256; 128 rows past 384; between them, 64 rows while
  ceil(N/128) x ceil(rows/128) <= SMs / 2;
- swizzle: 8 once N x K exceeds the L2 (as before), but 2 over 897-1,024 rows
  where K >= 4,096.

`Product::gemm_tile` and `gemm_swizzle` (benchmarks and tests) force either
choice. `Fp8GluTest.TilesAndSwizzlesGiveTheSameBits` checks that every
forced tile and swizzle gives the measured choice's bits.

## 4. End to end (`gate.sh`, `gate-summary.json`; job `xm5-gate2`, spark, `--gpu`)

Qwen3.8-27B-FP8 (import `d79f7cff...`, the same artifact for both arms). This
tree against main's refbuild 851e66d9, 3 rounds alternating the arm order, page
cache dropped for each arm. Each cell is the median (range) of the 3 rounds.

| Cell | main | XM5 | XM5 / main |
| --- | --- | --- | --- |
| Prefill 1,024 IDs (tok/s) | 1,685.6 (1,678-1,687) | 1,752.7 (1,746-1,776) | **1.040, disjoint** |
| Prefill 4,448 IDs (tok/s) | 1,716.9 (1,712-1,718) | 1,722.2 (1,719-1,723) | 1.003, disjoint |
| C1 prefill wall (s) | 0.636 (0.635-0.661) | 0.628 (0.625-0.633) | 1.013, disjoint |
| C2 prefill wall (s) | 1.283 (1.281-1.308) | 1.306 (1.287-1.307) | 0.982, overlap |
| C4 prefill wall (s) | 2.471 (2.467-2.475) | 2.471 (2.461-2.475) | 1.000, overlap |
| C1 / C2 / C4 decode (tok/s) | 7.975 / 15.657 / 27.75 | 7.987 / 15.652 / 27.707 | 1.001 / 1.000 / 0.998, overlap |

This passes the paper-cut rule (prereg `speed`). The operators gain
1.03-1.29x with disjoint ranges, and no end-to-end cell is worse with
disjoint ranges. The 1,024-ID prefill, whose products run in the swizzle band,
is 1.04x. Decode does not reach the FP8 GEMM (fewer than 32 rows) and is
unchanged.

## 5. Not done

- sm_86: the block-FP8 GEMM is sm_121a only, so nothing changes there.
- The census rows marked deferred stay fixed: upstream llama.cpp tuning that
  serves as the comparator (rows 3-5), plus the MXFP8/NVFP4 CUTLASS tiles
  (row 6). Measuring those tiles first needs a second tile instantiated.

