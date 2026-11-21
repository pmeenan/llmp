<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-MX: GLM-4.7-Flash MXFP4_MOE prefill against llama.cpp (2026-11-20)

Slice GLM-MX, worktree `m35/glm-mx` (begun off main `81d810bd`, final tree on `373d36f8`; the old arm is main `19f40361`'s refbuild `08b6420f`). GLM-F5 measured MXFP4_MOE prefill at 0.82x
(8K) and 0.86x (32K) of llama.cpp v0.6.0 at C1 (decode at parity, Q4_K_M within D-085). Pre-registration:
[prereg.json](prereg.json), written before every speed run here. Scripts: [env.sh](env.sh), [nsys.sh](nsys.sh)
+ [kernels.py](kernels.py) (per-kernel totals), [speed.sh](speed.sh) + [table.py](table.py). Artifact
`7553a485…` in the shared store on `spark`; on `spark-b` a slice-only copy of the checkpoint (stage
`--variant "*MXFP4_MOE*"`) and its import (same ID), both removed at cleanup.

## 1. Where the time goes (nsys, one pair, 8K, job `glmmx-nsys1` on spark-b)

Three 8,192-token prefills a capture (warm-up, 1-token, 1-token), GPU kernel time per prefill: native
4,742 ms, llama.cpp 3,922 ms.

| kernel class | native | llama.cpp |
| --- | ---: | ---: |
| flash attention (`flash_attn_ext_f16<576,512,…>`) | **2,158** | 1,281 |
| MMQ products (all) | 1,124 | 1,792 |
| copies (`Copy3dContigDim0Kernel`: MLA's permute + cont) | 445 | 50 (`cpy`) |
| activation quantization (MXFP8 / MXFP4, Q8_1) | 364 | 222 |
| concat | 160 | 144 |

The gap is attention. Native's per-layer kernel takes 15.5 ms on the first 4,096-row chunk and 30.8 ms on
the second: exactly the ratio of the full rectangles (1:2), not of the visible causal pairs (1:3).
GGML's launch_fattn splits stream-K work before the mask scan, so the blocks that cover visible tiles
set the time and the skipped tiles save nothing. Upstream already launches whole tiles on a DGX Spark,
but only for its two-stage (async preload) kernels; MLA's D576/512 (and D320/256, D512, every
`ncols2 == 1` kernel) has `nstages < 2`. llama.cpp's 512-row batches hide little of each rectangle, so
it does not pay this.

Expert products are not the gap: native's 4,096-row chunks run them at 0.37 of llama.cpp's MMQ time
in total even with MXFP8 activations (D-130), product bench below.

**Product bench** (`llmp_fp4_activation_bench --only glm`, job `glmmx-prod1`, spark-b, ms, median of 9):
4,096 rows: gate/up 2.58 (MXFP8) / 1.92 (FP4) / 2.70 (Q8_1); down 2.76 / 2.28 / 3.34; the MLA
`k_b` (K 192, N 512, 20 heads) 1.68 / 1.58 / 1.69 and `v_b` (K 512, N 256) 1.75 / 1.41 / 1.76, about
9.5-12 TFLOP/s whatever the activations (a small-K batched shape the tile kernel runs poorly).

## 2. Changes

- **GGML patch 0026** (`fattn-common.cuh`): on GB10, MLA's absorbed D576/512 kernel at `ncols2 == 4`
  (GLM-4.7-Flash's 20-head group; one-stage, no K/V preload) takes whole tiles when the mask scan runs,
  the chunk would hide at least 1/8 of a causal rectangle (4 rows >= cells), there are at least two
  waves of tiles and the visible share is at most the waves' efficiency; each tile then ends at its
  KV_max. Everything else keeps stream-K. The first form of the rule took every one-stage kernel
  (D576 at any `ncols2`, D512, D320/256, every `ncols2 == 1` kernel); Mistral Small 4's expanded
  prefill (`ncols2 == 1`) then took whole tiles at 1.000x / 1.001x (no win, rule 11), and the
  adversarial review found D512, D320/256 and D576 at `ncols2 == 16` unmeasured, so the rule was
  scoped to the measured cell (prereg revision 3). Bits change (no stream-K fixup).
- **MXFP4 k_b / v_b decode** (`llmp.kv_decode.f16` takes MXFP4; `attention.mla`'s expanded prompt form
  accepts MXFP4 split k_b/v_b): the MXFP4_MOE GGUF stores them MXFP4 (Q4_K_M and Q8_0 store Q8_0), which
  kept every chunk absorbed, outside the measured expanded bands (`kExpandedPrefill`, MLA-MHA2).

## 3. Speed (spark-b `--gpu` unless noted; prereg bounds; tok/s, medians of 3 runs an arm)

**Scoped build** (job `glmmx-sp5`: new, old = main's refbuild `08b6420f`, abs = new with
`LLMP_DIAGNOSTIC_MLA_PREFILL=absorbed`, alternated):

| cell | new | old | abs | new / old | new / abs | new / llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill 8K | 2,142.7 [2,141.3-2,160.5] | 1,680.7 [1,680.0-1,681.9] | 1,887.9 [1,887.8-1,889.1] | **1.275x** | 1.135x | 1.049x |
| prefill 32K | 922.2 [921.7-923.3] | 891.1 [890.6-891.1] | 909.5 [903.2-909.9] | 1.035x | 1.014x | **0.892x** |
| decode 8K / 32K (slope) | 54.76 / 41.20 | 54.57 / 41.12 | 54.69 / 41.18 | 1.003x / 1.002x | | 0.998x / 0.986x |

Ranges disjoint in every prefill cell; llama.cpp from `glmmx-sp4` (2,041.7 / 1,033.4, decode
54.89 / 41.78). Patch 0026 passes rule 11 (8K >= 1.05x; 32K a smaller gain, disjoint); abs / old
(1.123x / 1.021x) is the patch alone on the absorbed form. The Glm47Gb10(4096) band holds end to end
(new / abs 1.135x and 1.014x, disjoint). 32K misses D-085 parity (0.892x < 0.90): open. Mistral Small
4 on this build (`glmmx-sp5`, a no-change control now): 4,096 rows 2,405.9 / 2,403.3 (1.001x), 7,680
2,267.0 / 2,274.4 (0.997x), within the no-change band.

**First (unscoped) rule** (job `glmmx-sp4`, alternated with llama.cpp v0.6.0): 8K prefill new 2,141.8
[2,140.4-2,159.8], old 1,682.1 [1,676.9-1,685.2], llama.cpp 2,041.7 (1.273x old, 1.049x llama.cpp);
32K 922.2 [921.8-922.9] / 891.9 [891.5-892.2] / 1,033.4 (1.034x disjoint, **0.892x llama.cpp: fails
D-085 parity, open**); decode 8K/32K slope 54.63/41.03 against 54.81/41.05 (llama.cpp 54.89/41.78).
C1/C2/C4 decode (`glmmx-sp4`, `glmmx-bt2`, two runs an arm): new 61.8-62.1 / 87.8-88.4 / 114.0-115.7,
old 60.5-61.4 / 87.6-88.0 / 115.6-116.3, llama.cpp 59.1 / 87.8 / 118.8: within D-085. The C4 greedy
batch-against-solo cross-check flips at token 64 on new (old passes): batch-against-solo token
equality is agreement, not an invariant (rule 11); the quality gate below measures quality. A note,
not a failure. Decode does not reach 0026 (no mask scan below 1,024 rows), so these stand for the
scoped build.

**Other models** (`others.sh`, 3 runs an arm, new/old, first rule): Mistral Small 4 MXFP4 (spark-b,
expanded prefill, `ncols2 == 1`) 4,096 rows 2,417.1 / 2,417.6 (1.000x), 7,680 2,287.1 / 2,283.9
(1.001x): whole tiles without a win, so excluded (section 2). On spark (`glmmx-ot-a2`, 8K / 32K):
Gemma 4 26B-A4B (D512 global layers) 3,958.5 / 3,864.2 (1.024x, ranges disjoint) and 3,146.0 /
3,119.9 (1.008x, disjoint); DeepSeek V4 Flash (D512 dense) 856.1 / 856.6 (1.000x) and 828.4 /
829.3 (0.999x): no win; gpt-oss-120b MXFP4 (two-stage, control) 2,748.2 / 2,751.4 (0.999x) and
2,497.3 / 2,499.7 (0.999x), within the no-change band. Gemma's small disjoint gain was measured
with every one-stage kernel taking whole tiles and with text prompts only (its bidirectional media
spans hide less than a causal mask), so D512 is not in the scoped rule: it is the lead for widening
once D512 at Gemma's `ncols2` is measured alone, with a media prompt.

**Expanded-prefill bands** (`LLMP_DIAGNOSTIC_MLA_PREFILL=absorbed` against the default, one-chunk
prompts, 3 runs an arm, first rule; prereg `expanded_bands`): every measured band holds, disjoint.

| model (host) | 1,024 | 2,048 | 4,096 | 7,680 |
| --- | ---: | ---: | ---: | ---: |
| GLM-4.7-Flash Q8_0 (spark, `glmmx-bands-a`) | 1.197x | 1.285x | 1.392x | - |
| GLM-4.7-Flash MXFP4_MOE (spark, `glmmx-bands-a`) | 1.253x | 1.331x | 1.416x | - |
| Mistral Small 4 MXFP4 (spark-b, `glmmx-bands-b2`) | 1.095x | 1.149x | 1.246x | 1.289x |

The absorbed arm took whole tiles there and the expanded one did too (`ncols2 == 1`); the scoped
build returns the expanded form to stream-K, which Mistral measured as equal (1.000x), and the
GLM `abs` arm of `glmmx-sp5` checks the 8K/32K prompts end to end. Bands unchanged (`kExpandedPrefill`).

## 4. Quality, open items

- **Quality** (GLM-F5's quant-gate.sh, 4,096-row chunks, against the five llama.cpp v0.6.0
  geometries, short and depth phases): first rule `glmmx-qg1` passes 10 of 10, closer to truth than
  main; scoped build (`glmmx-fq`, suffix `-mx4096s`): passes all 10 comparisons (short against the 512-row reference 0.2518 / 58 hard / -1.96%, depth 0.2577 / 579 / -3.71%; the b8, b64, b2048 and FA-off arms also inside their bounds); `-L models -R "Glm|Mla"` 5/5.
- **Open:** 32K parity 0.89x of llama.cpp: MLA's absorbed layout plumbing (445 ms of copies and
  160 ms of concat per 8K prefill against llama.cpp's 50 + 144: `q_lat`'s permute/cont, `att_perm`,
  `v_out_perm`) and the k_b/v_b small-K products (about 300 ms of MMQ and 136 ms of their activation
  quantization per 8K prefill; F16 decode and a dense batched product, or a small-K tile). Patch
  0026 has no mask hint (the host cannot see the mask; a mask hiding less than a causal one could
  pay up to 1/efficiency): a causal hint from the graph would let it widen safely. The other
  one-stage kernels (D512: Gemma 4 global layers, DeepSeek V4 dense; D320/256: Mistral Small 4
  absorbed; D576 at `ncols2 == 16`) stay stream-K until measured. GLM MXFP4's BF16 quality gate
  (against the BF16 checkpoint, not archived) stays open.
