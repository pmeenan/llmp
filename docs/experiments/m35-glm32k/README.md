<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM32K: GLM-4.7-Flash 32K prefill against llama.cpp (2026-11-21)

Slice GLM32K, worktree `m35/glm32k` off main `a402bbb2` (old arm: its refbuild `e8e631a2`). GLM-MX left
MXFP4_MOE 32K prefill at 0.892x of llama.cpp v0.6.0 (922 against 1,033 tok/s). Pre-registration:
[prereg.json](prereg.json), written before every speed and quality run. Scripts: GLM-MX's
([env.sh](../m35-glm-mx/env.sh), [speed.sh](../m35-glm-mx/speed.sh), [nsys.sh](../m35-glm-mx/nsys.sh),
[others.sh](../m35-glm-mx/others.sh), [table.py](../m35-glm-mx/table.py)) with
`LLMP_QG_DATA=~/.local/share/llmp/m35-glm32k`; quality: GLM-F5's
[quant-gate.sh](../m35-glm-f5/quant-gate.sh) and [gate.sh](../m35-glm-4-7-flash/gate.sh) (Q8_0).

## 1. Census at 32K (nsys, spark, three 32,768-token prefills a capture, GPU ms per prefill)

| kernel class | main | llama.cpp | this tree, before the band |
| --- | ---: | ---: | ---: |
| total | 35,386 | 31,438 | 34,101 |
| flash attention (`flash_attn_ext_f16<576,512,16,4>`) | **25,174** | 20,882 | 25,235 |
| MMQ products (all) | 4,403 | 7,238 | 3,726 |
| copies (`Copy3dContigDim0Kernel` / `cpy`) | 1,538 | 207 | 240 |
| concat | 710 | 576 | 723 |
| activation quantization (MXFP8, Q8_1, MXFP4) | 1,373 | 900 | 895 |
| k_b / v_b decode, F16 conversions and dense GEMMs | - | - | 1,107 |

The gap is attention again. Main's 7 absorbed chunks run the same D576/512 kernel as llama.cpp at
0.96-0.98 M visible query-cell pairs per ms a layer in every chunk (whole tiles or stream-K alike), against
llama.cpp's 1.21 at 512-row batches: same registers (255 / 253) and shared memory (96.5 KB), but main's
kernel sums P·V in F32 on thin 8-column tiles (D-134, GGML patch 0022), upstream's in F16. D-134 keeps F32
(rule 11), so the absorbed kernel stays about 1.25x llama.cpp's per pair; the expanded form (per-head K/V
from kv_b, FA2 at D256, XM2) does the same attention at under half the absorbed form's FLOPs a pair and
runs at about 64 TFLOP/s against the absorbed kernel's about 42. MLA-MHA2 measured 4,096-row chunks reading
8,192 cells at 1.00x before the FA2 port existed, so the band stopped at 4,096 reads.

## 2. Changes (`attention.mla`, components/mla.cc)

- **Absorbed layout plumbing** (llama.cpp's deepseek2 graph): W_kb reads the query's nope columns
  through their strides and one concatenation writes the latent query (was: two Conts, a Permute+Cont of
  the rotary part, a concat and a Cont of the result); W_vb reads the attention output through its
  strides (was a Cont). Same products of the same values: copies 1,538 -> 240 ms a 32K prefill.
- **Dense absorbed products (measured, dropped):** a `kDenseAbsorbed` table decoded split k_b / v_b
  (Q8_0 or MXFP4) to F16 once a prompt step of 1,024-4,096 rows reading at most 36,864 cells and ran
  W_kb / W_vb as cuBLAS batched products instead of small-K MMQ. Its cells tied the layout arm
  (section 3: 0.999x / 1.000x), so it was removed (AGENTS.md rule 11); the census row above is that
  build's.
- **Expanded bands**: GLM's chunks of exactly 4,096 rows reading 8,192 to 32,768 cells take the
  expanded form; its byte budget is 1.5x the absorbed form's (`ExpandedBudget`; at 1x the deepest chunks
  of a 32K prompt stayed absorbed and the rest ran one or two heads a group). That allows about 1.75x the
  absorbed form's peak transient at GLM (about 1.65x at Mistral Small 4): a few hundred MB a step; the
  runs' whole-process peaks stay at 1.00-1.01x of main's (section 3), so the budget is not scoped.

## 3. Speed

Probe (spark-b, GLM Q8_0, before the band edit, one run an arm, `LLMP_DIAGNOSTIC_MLA_PREFILL=expanded`
against the measured default): 8K 2,659 / 2,172 (1.22x), 16K 2,029 / 1,499 (1.35x), 32K 1,104 / 945
(1.17x). Mistral Small 4 MXFP4 (spark-b, layout change only, 3 runs an arm): 4,096 tokens 2,419 / 2,427,
7,680 2,289 / 2,290 (0.997x, 1.000x).

Gates (prereg.json; spark-job `--gpu`, page cache dropped, 3 runs an arm alternated, medians; llama.cpp
v0.6.0 one run; tok/s; peak = bench.json `peak_gib`, median of the arm's runs):

| cell | main | layout | new | llama.cpp | new / main | new / llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXFP4_MOE 8K prefill (spark) | 2,137.1 | 3,000.5 | 2,998.8 | 2,032.1 | 1.403x | 1.476x |
| MXFP4_MOE 32K prefill | 910.3 | 1,519.7 | 1,528.8 | 1,025.4 | 1.679x | **1.491x** |
| MXFP4_MOE decode 8K / 32K | 54.45 / 40.21 | 54.17 / 40.59 | 54.85 / 41.01 | 53.57 / 41.69 | 1.01x / 1.02x | 1.02x / 0.98x |
| MXFP4_MOE C1 / C2 / C4 decode | 61.51 / 87.83 / 114.12 | - | 61.70 / 88.65 / 115.59 | 56.74 / 86.09 / 117.60 | 1.00x / 1.01x / 1.01x | 1.09x / 1.03x / 0.98x |
| Q4_K_M 8K prefill (spark) | 2,090.0 | - | 2,939.4 | 1,768.6 | 1.406x | 1.662x |
| Q4_K_M 32K prefill | 904.3 | - | 1,510.0 | 951.5 | 1.670x | 1.587x |
| Q4_K_M decode 8K / 32K | 58.39 / 43.18 | - | 59.12 / 43.43 | 56.82 / 42.92 | 1.01x / 1.01x | 1.04x / 1.01x |
| Q8_0 8K prefill (spark-b) | 2,059.4 | - | 2,860.7 | 1,526.5 | 1.389x | 1.874x |
| Q8_0 32K prefill | 907.4 | - | 1,488.0 | 876.7 | 1.640x | 1.697x |
| Q8_0 decode 8K / 32K | 43.96 / 34.42 | - | 44.40 / 34.67 | 44.21 / 35.33 | 1.01x / 1.01x | 1.00x / 0.98x |
| Mistral Small 4 MXFP4 4,096 / 7,680 prefill (spark-b) | 2,397.4 / 2,272.4 | - | 2,447.5 / 2,314.6 | - | 1.021x / 1.019x | - |

Dense absorbed cells (spark, layout against new, 3 runs each): 9,216 tokens 2,674.7 / 2,672.6 (0.999x,
ranges 2,670.7-2,681.0 and 2,672.4-2,677.4 overlap), 36,864 tokens 1,262.2 / 1,262.6 (1.000x): a tie, so
`kDenseAbsorbed` is removed and the final tree is the layout arm's code (its expanded band narrowed to
the reviewed 8,192-32,768 reads and 4,096 rows, which changes no measured cell).

Peak memory (GiB, main / new): MXFP4_MOE 39.24 / 39.49 (1.006x), Q4_K_M 41.93 / 42.05 (1.003x), Q8_0
67.79 / 67.95 (1.002x), Mistral Small 4 114.03 / 114.06 (1.000x; its pool-bound peak); dense cells
39.52 / 39.64. All within D-085's 1.1x, and Mistral at 1.02x clears the budget's 0.97x bound.

## 4. Quality and outcome

GLM-F5's quant-gate.sh compareall at 4,096-row chunks (short 1,023 and depth 9,215 targets, against all
five llama.cpp v0.6.0 geometries, GLM-F5's bounds files), on the final tree (spark, `-g32kf`):
MXFP4_MOE 10 of 10 (PPL delta -4.24..-0.20% short, -4.54..+0.32% depth; main the same arms 10 of 10,
-4.24..-0.20% and -4.59..+0.27%), Q4_K_M 10 of 10 (+0.11..+1.20%, -0.18..+0.23%), Q8_0 (gate.sh,
artifact `090a8926`) 10 of 10 (-0.00..+0.43%, -0.17..+0.08%). The pre-drop build (`-g32k`) also passed
MXFP4_MOE and Q4_K_M 10 of 10.

Outcome: GLM-4.7-Flash 32K prefill moves from 0.892x to 1.491x of llama.cpp v0.6.0 on MXFP4_MOE (1.587x
Q4_K_M, 1.697x Q8_0), 8K 1.476x / 1.662x / 1.874x, decode and C1/C2/C4 unchanged (C4 0.98x of llama.cpp, within
D-085). The expanded band clears its 1.05x bound on all three quants; the copy removal alone is 1.02x on
Mistral Small 4. Note: the expanded form's prefill also passes main's MLA-MHA2 FP32-truth GPU test
(`ComponentsCatalogGpuTest.MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads`).

Checks (final tree; rebased on main `d6f5b889`, then `849f1310`, then `927295df`, docs only): spark-b the shared `-LE 'models|timing'` set (5,154 of
5,154; one skip, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, a core-profile gate); spark
`components_test` and `components_catalog_gpu_test` `*Mla*`, and `-L models -R 'Glm|Mla|Mistral'` (6 of
6, no skips). On `849f1310` (spark-b): `*Mla*` unit and GPU tests, the 6 models tests and `-LE 'models|timing' -R
'Mla|Components|Glm|Mistral'` (245 of 245).
