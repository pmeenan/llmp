<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# nv4bias: Qwen3.8-27B NVFP4's chunk-size PPL "bias" (M3.5, 2026-11-21)

F10a ([report](../m35-f10a/README.md)) found Qwen3.8-27B NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`,
artifact `16271518…`) +3.161% / +3.667% PPL against the BF16 truth at 512-row prefill chunks (short / depth;
bounds 2.8222 / 3.4501) and +2.358% / +2.965% at 64-row chunks (pass), and named the large-M FP4 paths' activation
quantization as the lead. This slice looked for the op. Pre-registration: [prereg.json](prereg.json).

## Diagnosis: no chunk-size step, no defect found; the gap is within geometry noise

Native depth dumps (F10a's `gate.sh native`, main `f189cab3`, the same prompts and truth as F10a; spark,
`--gpu-functional`) at eight prefill chunks, each against the sdpa truth. "Short" is the same dump's first 1,023
targets (the short set is the depth set's first 1,024 IDs). SE: block bootstrap (256-target blocks) of the mean
dNLL, as PPL points.

| Chunk | depth PPL change | depth mean abs dNLL | short-set PPL change | sha256 |
| --- | --- | --- | --- | --- |
| 64 | +2.965% | 0.1998 | +2.404% | 586b5d81 |
| 128 | +3.335% | 0.2005 | +2.546% | 8da347dd |
| 192 | +3.478% | 0.2007 | +2.031% | 1996765b |
| 256 | +3.106% | 0.1954 | +2.168% | 0844a113 |
| 384 | +3.667% | 0.2008 | +3.152% | 848e9919 |
| 512 | +3.667% | 0.2008 | +3.152% | 848e9919 |
| 768 | +3.220% | 0.1998 | +2.599% | 6f9120ca |
| 1,024 | +2.957% | 0.2001 | +1.755% | 845d108a |
| vLLM v0.33.0, 8,192 / 1,024 tokens a step | +3.274% | 0.2108 | +2.772% (its short run +2.526%) | F17's |
| vLLM, 256 | +3.239% | 0.2110 | +4.047% (its short run +2.230%) | F17's |

- The 512-row and 64-row dumps reproduce F10a's numbers exactly (deterministic runs), and 384 rows give a dump
  byte-identical to 512 rows although 384 rows run the separate FP4 GEMM and add where 512 rows run the fused
  `fp4_gemm_add` (bit-equal forms, Fp4GemmTest): the pipeline is row- and chunk-invariant wherever the kernels'
  arithmetic is the same (per-row activation scales, causal attention), so no large-M path quantizes a row
  differently.
- Across geometries the PPL change scatters without a step at any path threshold (256 rows: the long-K down
  projection's switch to `llmp.nvfp4.gemm.cutlass`; 512: `fp4_gemm_add`; 1,024: the FP8 fused forms): 1,024 rows
  (every large-M path) is the closest to the truth on both sets, 192 rows (none of them) among the farthest on depth
  (second closest on the short set). Depth
  mean 3.25% (sd 0.27 points over seven distinct geometries) against vLLM's 3.27% / 3.24%; one geometry's block
  bootstrap SE is about 0.35 points of PPL on depth (sweep.txt; about 1 point on the 1,023 short targets, F17's dumps:
  vLLM's short runs 0.0108-0.0123 nats).
- vLLM scatters as much on the same 1,023 targets (+2.23% to +4.05% over its four runs), so its PPL bound term
  (two of its three geometries are bit-identical, b8192 = b1024, and the third differs by 0.29 / 0.03 points) is
  narrower than either engine's geometry noise. n512 is the farthest of native's draws; n64 is a closer one.
- The scatter is what accumulation order (kernel tiles change with the chunk; not isolated per kernel here)
  amplified by W4A4 and FP8 activation quantization predicts (a value near a rounding boundary flips; the mean |dNLL| between two native geometries,
  0.149 / 0.181, is vLLM's own 0.160 / 0.202). No native defect was found and none was fixed; F10a's bounds and
  verdict stand (NVFP4 misses PPL at 512 rows). The open item needs a pre-registered ruling on the PPL rule (for
  example a multi-geometry native mean, or a reference spread taken over geometries that differ), not a kernel fix.

Raw table: [sweep.txt](sweep.txt) ([pair.py](pair.py), [short.py](short.py)); the vLLM rows and the
between-geometry mean |dNLL| (native 0.149 / 0.181, vLLM 0.160 / 0.202) are F17's dumps and F10a's natvar
rows. short.py takes each dump's first 1,023 (document, position) keys: the depth set is one document.

## Speed: one-pass FP4 input quantization, GLU form declared (census item: the GLU's F32 round trip)

F10a's census put `unary_gated_op_kernel` (the SwiGLU's F32 output, 470 ms of an 8K prefill) and `QuantizeDenseRows`
(318 ms) next to the GEMMs. NV4P's GLU form (`fp4_glu_gemm`: the GLU folded into the down projection's input
quantization) was built and bit-checked but lost (0.87-0.99x) because its two-pass quantization read the GLU's
sources twice and computed each value twice; at long K the plain form's own quantization also lost to
`llmp.nvfp4.gemm.cutlass`'s.

- `fp4_quant.cu` `QuantizeRowsOnePass`: for an input row of 16,384 to 32,768 values each thread keeps four
  16-value blocks in registers (at most 512 threads a row, 98-100 registers, no spills), so the row max and the
  codes come from one read (a GLU source computes each value once). The same values, order-free max and block step:
  codes, scales and row scales bit-identical to the two-pass kernel and to `QuantizeDenseRows` (Fp4GemmTest at K
  12,288 / 17,408 / 36,864 among others). Shorter rows keep the two-pass kernel: there the one-pass form measured
  0.80-0.93x from 128 rows (K 5,120-8,192, first screen) because a row's second read hits the cache.
- Policy (`implementations.cc`, `products.h`; narrowed after the adversarial review and the first screen, before
  the final screen and gate, from "one pass at every K, GLU form at every K"): the GLU form is declared from 128 rows (`kFp4GluMinRows`) at K
  16,384-32,768 only; the plain form hands off to `llmp.nvfp4.gemm.cutlass` at K >= 16,384 only from 256 to 511 rows
  (and from 256 rows past 32,768, the two-pass kernel); `fp4_gemm_add` keeps NV4P's rule (unmeasured at long K).

Operator screen (`nv4bias-gs` steps 3-4, spark, `--gpu`, `llmp_decode_templates --case fp4_fused`, 7 ABBA batches
of 64 launches a cell, every cell's outputs equal, relative RMS 0; ratio = separate / fused, all ranges disjoint):

| Form | Shape | 4-32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLU form (residual), this tree | 27B down K 17,408 | 1.14-1.23 | 1.045 | 1.133 | 1.207 | 1.487 | 1.483 | 1.437 | 1.364 | 1.470 |
| GLU form (residual), this tree | 70B down K 28,672 | 1.09-1.15 | 1.066 | 1.137 | 1.270 | 1.471 | 1.477 | 1.388 | 1.289 | 1.406 |
| GLU form (residual), main | 27B down | 1.12-1.14 | 1.060 | 1.114 | 0.891 | 1.033 | 1.027 | 0.959 | 1.003 | 0.991 |
| GLU form (residual), main | 70B down | 1.08-1.10 | 1.079 | 1.085 | 0.957 | 1.073 | 1.011 | 0.999 | 0.998 | 1.001 |

The plain form against `llmp.nvfp4.gemm.cutlass` at long K (first screen, `nv4bias-scr`, the same harness): this
tree 27B down 1.035 (128) / 0.989 (256) / 1.08-1.14 (512-8,192), 70B down 1.036 / 1.061 / 1.10-1.22; main 0.92-0.97 from
256 rows on both. At K 5,120-8,192 this tree runs main's kernels: per-cell ratios this tree / main 0.96-1.07 except
the 27B o_proj at 4-64 rows (0.81-0.90), where the incumbent arm (unchanged code) moved as much between the two
processes (75-86 against 86-98 us); NV4P saw the same process-to-process spread.

Quality: Qwen3.8-27B NVFP4 dumps on this tree (`nv4bias-q3`, spark) are record-identical to main's at chunks 512
and 64, short and depth (records_equal.py), so F10a's verdict is unchanged (same numbers: +3.161 / +3.667 at 512,
+2.358 / +2.965 at 64); Llama 3.3 70B NVFP4 (`nv4bias-l70c`, spark-b, 4,095 positions of the F17 corpus IDs modulo
128,000, a bit probe, not a quality set) record-identical at chunks 512 and 2,048.

End to end (`nv4bias-gs` step 5, spark, `--gpu`, `m35-nv4p/gate.sh` ARMS="new main", 3 rounds alternated, page
cache dropped per arm; main = refbuild of `f189cab3`; min / median / max):

| Cell | new | main | new / main |
| --- | --- | --- | --- |
| 8K prefill tok/s | 2,102.3 / 2,110.6 / 2,112.1 | 1,890.9 / 1,894.1 / 1,901.0 | **1.114** (disjoint) |
| C1 tok/s | 12.04 / 12.05 / 12.05 | 12.03 / 12.07 / 12.10 | 0.998 |
| C2 | 22.94 / 22.95 / 23.00 | 22.91 / 22.93 / 23.01 | 1.001 |
| C4 | 39.79 / 39.96 / 40.09 | 39.90 / 40.00 / 40.03 | 0.999 |

Pre-registered bounds ([prereg.json](prereg.json)): prefill >= 1.05x disjoint, met; every decode median at least
main's minimum less main's range, met (C1 12.05 >= 11.96, C2 22.95 >= 22.81, C4 39.96 >= 39.77). Against F10a's vLLM
8K prefill median (3,215 tok/s, spark-b, not same-day) this is about 0.66, from F10a's 0.60; C4 stays 0.87 (decode rows take none of these forms).
