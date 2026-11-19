<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM7: routed-expert GEMV bandwidth (K-quants landed; open items below)

Goal (plan.md XM7): MoE decode at 1-8 tokens reads the routed experts' bytes at the
measured DRAM bandwidth (GPU streaming reads 240-243 GB/s on the GB10,
[host-vmm-diagnosis](../host-vmm-diagnosis/README.md)), per format.

## 1. Census (spark-b, `--gpu` job `xm7-census-b`, 2026-11-19)

`census.sh` serves each artifact under nsys with m35-xm3's driver (`client.py`: random
512-token prompts, 48 greedy tokens, C1/C2/C4 rounds, 4 slots); `kernels.py` sums each
decode step's kernels (the steps in 30-85% of each round). Binary: the refbuild of main
9a03813d (decode is unchanged by 901783a3, which moved prefill attention only). Time is ms
a decode step; nsys adds about 4% (XM3). Bytes a step at C1 are top-k experts x layers x
each tensor's stored bits; GB/s is bytes over the kernels' time.

Mistral Small 4 119B (36 layers, 128 experts, top-4, W 4096, F 2048):

| Format | Routed kernels | C1 ms | C2 ms (x C1) | C4 ms (x C1) | C1 GB/s |
| --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL gate/up Q4_K (35 layers) | GGML `mul_mat_vec_q(_moe)<Q4_K>` | 6.50 | 13.86 (2.13) | 26.23 (4.03) | 203 |
| UD-Q4_K_XL down Q5_K (33 layers) | GGML `mul_mat_vec_q(_moe)<Q5_K>` | 3.67 | 8.22 (2.24) | 15.35 (4.18) | 206 |
| MXFP4_MOE gate/up MXFP4 | `llmp.vecq.experts_glu` `VecQKernel<MXFP4>` | 5.89 | 9.56 (1.62) | - | 218 |
| MXFP4_MOE down Q5_K | GGML `mul_mat_vec_q(_moe)<Q5_K>` | 3.69 | 6.84 (1.85) | - | 206 |
| EXL3 2.03 | `exl3_moe_coop_a/b<2,2>` (ExLlamaV3's, parity per F8b) | 6.18 | 9.76 (1.58) | 17.30 (2.80) | 149 |

Qwen3.8 Flash Next UD-IQ3_XXS (routed IQ2_S gate/up and IQ4_NL down through
`llmp.vecq.experts`): 5.77 ms at C1, 18.84 at C4 (3.27x).

Findings:

- At one token every format's routed products run at 203-218 GB/s (85-90% of the
  streaming rate); EXL3's trellis decode is compute-bound at 149 GB/s in ExLlamaV3's own
  kernel too.
- **The gap is at 2-8 tokens for K-quants.** GGML's `mul_mat_vec_q_moe` reads every
  (token, slot) pair's expert separately and slower per pair: 2.13-2.24x the one-token
  time at C2 and 4.0-4.2x at C4, where `llmp.vecq.experts` (MXFP4, IQ types) shares each
  expert across the tokens that picked it: 1.62x at C2, 3.27x at C4.
- Why K-quants miss `llmp.vecq.experts`: the kernel's capability is type-agnostic
  (capabilities.cc `AcceptsVecQRouted`), but it takes prepared Q8_1 activations only
  (`kVecQExperts` rules), and the `vecq_inputs` pattern that prepares them is a numerical
  change (`kQ8VectorReduction`) granted only by `ComponentNumericalEvidence` records
  (runtime/numerical_evidence.cc). The selected-expert records cover Q6_K, Q8_0, IQ2_S,
  IQ4_NL, IQ3_S (qwen38-gguf) and IQ2_XS, IQ3_XXS, MXFP4 (m36-final), not Q4_K or Q5_K
  (nor Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K), so those fall to `ggml.mul_mat_id.mmvq`.

Census A (spark, `--gpu` job `xm7-census-a`, the same binary and method; busy ms a decode
step, all kernels; the routed kernels named):

| Model, format | Routed kernels | C1 | C2 | C4 |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B UD-Q4_K_M (gate_up Q4_K, down Q5_1) | GGML `mul_mat_vec_q_moe<Q4_K/Q5_1>`, `mul_mat_q` | 18.93 | 23.26 | 28.40 |
| Gemma 4 26B-A4B EXL3 2.54 | `exl3_moe_coop_ns` | 13.21 | 16.27 | 20.05 |
| Ornith-1.5-35B-A3B Q4_K_M (Qwen3.6-35B-A3B architecture; Q4_K, down Q4_K/Q6_K) | `VecQKernel<Q4_K/Q6_K>` (C1), `mul_mat_vec_q_moe<Q4_K>` | 11.50 | 15.63 | 22.37 |
| gpt-oss-20b MXFP4 | `VecQKernel<MXFP4>` | 12.17 | 16.67 | 23.89 |
| gpt-oss-120b MXFP4 | `VecQKernel<MXFP4>` | 19.42 | 25.65 | 42.70 |
| GLM-4.7-Flash Q8_0 | `VecQKernel<Q8_0>`, `mul_mat_vec_q<Q8_0>` | 20.20 | 30.10 | 46.39 |

The routed-kernel sums of this run undercount the `VecQKernel` models (`kernels.py --routed`
matches case-sensitively), so only the kernel names are read from it. The served MoE GGUFs whose
routed products take GGML's per-pair MMVQ at 2-8 tokens are the K-quant and legacy ones: Q4_K,
Q5_K (Mistral), Q4_K and Q5_1 (Gemma 26B), Q4_K (Ornith).

## 2. First lever: selected-expert Q8_1 evidence for Q4_K and Q5_K (2026-11-19)

Record `product.selected_block32_q8` ([report](selected-q8-quality-evidence.json), prereg
[quality](prereg-quality.json) and [speed](prereg-speed.json)): Q4_K and Q5_K routed products at
2-8 rows take `llmp.vecq.experts(_glu)` instead of `ggml.mul_mat_id.mmvq` (GGML's kernel also
quantizes the activations to Q8_1, so the arithmetic class is the same).

**Quality** (`qgate.sh`; llama.cpp on the same GGUF, six geometries, D3b bounds from its own
spread; turn-format text rows; each candidate chunk 1-8 rows against all six geometries):
Gemma 4 26B was not quality-gated: its Q4_K gate_up keeps GGML's MMVQ by the measured rank cell below and its Q5_1 down is not granted, so its plans are main's. Mistral Small 4 UD-Q4_K_XL (metadata arm, `mistral4-arm`) and Ornith-1.5-35B-A3B Q4_K_M: every
candidate chunk 1-8 passes every geometry. The candidate's text-row scores at chunks 1, 4 and 8
equal main's (the control arms) to the third decimal, differing in the fourth at chunks 4 and 8
(reduction order: the vecq kernels use GGML's own Q8_1 `vec_dot` per block but sum an expert's
blocks in another order), so the arithmetic class is MMVQ's and the gate is chiefly a
kernel-selection check. Mistral MXFP4_MOE's Q5_K down is the same encoding and shape
(2048 x 4096) as UD-Q4_K_XL's gated one; the record is per encoding. The plans moved: Ornith `--debug-plans` at 1 / 2 / 4 rows: the 1-row plans equal main's
(`ggml.mul_mat_id.mmvq` 596, `llmp.vecq.experts` 59); at 2 and 4 rows routed products move to
`llmp.vecq.experts` / `experts_glu` (`ggml.mul_mat_id.mmvq` 792 -> 400 at 4 rows; main 0d5c1aa8 against this tree).

Mistral `--debug-plans` (spark-b) at 1 / 2 / 4 rows: `ggml.mul_mat_id.mmvq` 674 / 272 / 136 and
`llmp.vecq.experts` 17 / 218 / 286 (the 17 at one row were not compared with a main plan run).

**Speed, round 0** (`ab.sh`, `--gpu`, 3 alternated pairs, ms a decode step, A median / B median,
B/A). Its A arm granted a superset of the landing record (Q4_K, Q5_K and Q5_1 at rows 1-8), so it
only motivated the record's scope (row 1: Mistral C1 0.999; Q5_1: no Gemma win); the landing
decision is round 1's.

| Model | C1 | C2 | C4 | C8 |
| --- | --- | --- | --- | --- |
| Mistral Small 4 UD-Q4_K_XL (spark-b, B = main 901783a3) | 23.91 / 23.88 (0.999) | 35.13 / 37.68 (1.073) | 56.60 / 64.13 (1.133) | 93.23 / 113.65 (1.219) |
| Ornith (spark, B = main 0d5c1aa8) | 11.00 / 11.03 (1.003) | 15.19 / 15.47 (1.018) | 21.40 / 22.06 (1.031) | 32.71 / 34.00 (1.039) |
| Gemma 4 26B, 8 slots (spark, B = main 0d5c1aa8) | 10.66 / 10.78 (1.011) | 24.39 / 24.55 (1.007) | 13.42 / 18.08 (bimodal) | 24.29 / 24.54 (1.010) |

**Affected checkpoints** (review round 1; every approved GGUF's routed `expert_arrays` in its
artifact index on both Sparks). Routed Q4_K or Q5_K: Mistral Small 4 UD-Q4_K_XL `95ca772e`
(gate_up Q4_K x35 + Q5_K x1, 4096 x 4096; down Q5_K x32 + Q6_K x4, 2048 x 4096), Mistral Small 4
MXFP4_MOE `017caadc` (gate_up MXFP4 x35 + Q5_K x1; down Q5_K x32 + Q6_K x4), Ornith Q4_K_M
`0c39b91b` (gate, up Q4_K x40, 2048 x 512; down Q4_K x20 + Q6_K x20, 512 x 2048), Gemma 4 26B-A4B
UD-Q4_K_M `8e1aed2b` (gate_up Q4_K x30, 2816 x 1408; down Q5_1 x29 + Q8_0 x1). Gemma 4 26B
MXFP4_MOE `b242725c` (not approved) has one Q5_K gate_up layer. None: gpt-oss-20b/120b (MXFP4),
GLM-4.7-Flash (Q8_0), Qwen3.8 Flash Next (IQ2_S/IQ3_S/IQ4_NL), DeepSeek V4 0731 UD-Q2_K_XL
(IQ2_XS/IQ3_XXS/MXFP4), DeepSeek V4 IQ2XXS (IQ2_XXS/Q2_K), DSpark (MXFP4); the other approved
GGUFs are dense.

**Speed, round 1** ([prereg](prereg-speed-landing.json), written before the run; per-run values
in [ab-landing-round1.json](ab-landing-round1.json)): A = this tree on main 86e906c4 (Q4_K, Q5_K
at rows 2-8), B = `tools/refbuild` of 86e906c4, both spark-native, jobs `xm7-ab-b` (spark-b) and
`xm7-ab-a` (spark), 3 alternated pairs, ms a generated token, A median [range] / B median [range]:

| Configuration | C1 | C2 | C4 | C8 |
| --- | --- | --- | --- | --- |
| Mistral 4 UD-Q4_K_XL, 8 slots | 23.91 [20.66-23.93] / 23.92 [23.84-24.25] (1.000) | 35.57 [34.97-35.68] / 37.71 [37.56-38.08] (**1.060**) | 57.00 [56.67-57.03] / 63.98 [63.96-64.09] (**1.123**) | 93.53 [93.27-95.00] / 114.16 [113.69-115.53] (**1.221**) |
| Mistral 4 MXFP4_MOE, 8 slots | 23.50 [23.24-23.80] / 23.17 [23.13-23.20] (0.986) | 32.85 [32.81-33.44] / 33.51 [33.43-33.52] (1.020) | 55.02 [54.98-55.10] / 57.48 [57.31-57.48] (1.045, disjoint) | 100.69 [100.57-100.84] / 107.32 [107.20-107.83] (**1.066**) |
| Ornith, 8 slots | 10.95 [10.94-11.01] / 10.98 [10.96-10.99] (1.003) | 15.17 [15.15-15.19] / 15.46 [15.42-15.53] (1.019, disjoint) | 21.40 [21.34-21.49] / 21.97 [21.93-22.09] (1.027, disjoint) | 32.65 [32.63-32.97] / 33.93 [33.80-34.03] (1.039, disjoint) |
| Gemma 26B, 4 slots, history-copy drafts (default) | 10.14 [10.12-10.15] / 10.21 [10.19-10.30] (1.007) | 14.87 [14.81-14.87] / 14.95 [14.94-14.96] (1.005) | 13.70 [12.11-21.23] / 15.93 [9.56-22.82] (bimodal) | - |
| Gemma 26B, 4 slots, assistant drafter | 9.45 [9.42-9.48] / 9.55 [9.49-9.57] (1.011) | 20.70 [20.66-20.77] / 17.62 [17.56-21.12] (**0.851**) | 27.88 [27.81-27.91] / 28.84 [28.75-28.87] (1.034) | - |
| Gemma 26B, 8 slots, history-copy drafts | 10.72 [10.71-10.73] / 10.81 [10.80-10.82] (1.009) | 24.61 [24.58-24.62] / 24.88 [24.56-24.92] (1.011) | 17.55 [12.92-19.68] / 18.63 [14.28-19.64] (bimodal) | 26.07 [24.86-26.83] / 24.98 [23.02-26.33] (0.958) |

Plans (`--debug-plans`, counts of plan lines naming each routed implementation over C1/C2/C4,
16 tokens): Gemma 4 slots `llmp.vecq.experts` 165 in A against 14 in main (the drafter: 377 against
15), so Gemma's Q4_K gate_up does move. Per installed plan: Gemma's 1-row plans equal main's; at 2, 4, 5, 7 and 8 rows a third of its
routed lines move to `llmp.vecq.experts` (its gate_up), none from 9 rows. Mistral MXFP4_MOE's
1-row plans equal main's (`llmp.vecq.experts` 156, `ggml.mul_mat_id.mmvq` 264, the MXFP4 gate_up
already on vecq); at 2 rows `ggml.mul_mat_id.mmvq` 132 -> 0.

Decisions (AGENTS.md rule 11: a speed-only feature runs only where it wins, at 1.05x or a smaller
gain with disjoint ranges over 3 runs an arm, or as a census-backed paper cut):
- **Row 1 is not granted** (round 0, Mistral C1 0.999). Mistral MXFP4_MOE's round-1 C1 (0.986, A
23.24-23.80 against B 23.13-23.20, which the prereg's paper-cut clause would count as a slower
cell) runs plans equal to main's, and every unchanged kernel was 2-3% slower in A's census C1
too (host state); re-run (job `xm7-ab-c1`, 3 pairs, [ab-landing-round2.json](ab-landing-round2.json)):
A 23.19 [23.18-23.33] against B 23.19 [23.14-23.22], 1.000.
- **Gemma 4 26B keeps GGML MMVQ**: its step times are bimodal run to run in both arms (the
  assistant drafter's C2 read 0.851 of main's median) and no cell reaches 1.05x outside that
  spread, so the feature has no shown win there. The new measured rank cell (below) keeps its
  Q4_K gate_up (2816 x 1408) on `ggml.mul_mat_id.mmvq` at rows 2-8. With it, Gemma's per-row plans equal main's at every row count,
  with and without the assistant (job `xm7-plans-a2`: `llmp.vecq.experts` only main's 0-4 lines a
  plan). Re-timed with the cell (job `xm7-ab-a2`, the same method, A's plans
  equal main's; [ab-landing-round2.json](ab-landing-round2.json)): 4 slots C1/C2/C4 0.983 /
  1.001 / 1.002, the assistant 0.984 / 0.837 / 1.004 (C2 again bimodal: A 17.60, 21.13, 21.16
  against B 17.51, 17.70, 21.03). Identical plans move ~1.5% at C1 and swing C2 between the
  modes, so these Gemma cells measure run-to-run spread, not the feature.
- **Mistral UD-Q4_K_XL**: wins at C2, C4, C8 (1.06-1.22x, disjoint).
- **Ornith**: C2, C4, C8 gain 1.019-1.039x with disjoint ranges (3 runs an arm), which the rule
  admits. The operator census (`census.sh` under nsys, job `xm7-census-a`,
  2 runs an arm alternated A B B A, [opcensus.py](opcensus.py): the kernels whose names differ
  between the arms plus activation quantization, ms a decode step;
  [census-landing.json](census-landing.json)) agrees: the changed routed products take
  6.29-6.34 ms against main's 6.61 at C2 (1.047x, disjoint) and 9.53 against 10.31-10.36 at C4
  (1.084x); C1 0.998 (the same kernels, row 1 not granted). C2's operator gain is just under the
  1.05x paper-cut line, so C2 rests on the end-to-end rule's disjoint-range clause.
- **Mistral MXFP4_MOE** (only its Q5_K down and one Q5_K gate_up layer change): C4 (1.045,
  disjoint) and C8 (1.066) win; C2 (1.020) misses disjointness by 0.01 ms. The operator census (job `xm7-census-b`, the same method) makes C2 a
  paper cut: the changed products (Q5_K `mul_mat_vec_q_moe` against `VecQKernel<Q5_K>`, with
  activation quantization) take 6.37-6.45 ms against main's 7.00-7.02 (1.093x, disjoint), and the
  end-to-end C2 is not slower than main (32.85 against 33.51); C1 0.995 (the same kernels).

**Selection mechanism** (generic, measured data): `measured_ranks.h` `MeasuredRoutedMmvqRanks()`
holds device rank rows for `kMatMulId` keyed by (device, encoding, weight k x n, rows), naming
`ggml.mul_mat_id.mmvq` first; `execution::DeviceRank` now matches routed queries (stacked
experts in the weight's ne[2], input `[k, slots, rows]`), and `vecq_inputs` / `vecq_glu`
(`planner/fusions.cc`, via `SelectionView::MeasuredIncumbent`) do not prepare or fuse a routed
product whose own selection is such a measured first choice. One row today: Q4_K 2816 x 1408 at
rows 2-8 (Gemma 4 26B's gate_up). Unit tests: `GgmlLowerTest.RoutedMmvqRankRowsKeepMeasuredProductsUnprepared`,
`GgmlMeasuredRanksTest.RoutedMmvqCellsMatchOnlyTheirShapeRowsAndDevice`.

**Checks** (spark-native builds on both Sparks): shared set `-LE 'models|timing'` on spark-b
(`xm7-shared`: 5,094 passed, one Skipped, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`,
a default-modules build) and on spark (5,092 passed; `GgmlPdlOrderTest.Q8VectorWaitsForProducedInputsAndWeightsInGraphsAndStreams`
and `I16EarlyPrepareWaitsForProducedInputsAndWeights` failed their "PDL is active" precondition,
old_words 0, beside other GPU jobs, and passed alone; both pass on spark-b); models subset on
spark (`xm7-models2`: gemma_4_26b_gguf agreement, Ornith GGUF trunk, gemma4_26b_mtp import,
Qwen35MtpGoldenGpu; 4 passed, none skipped); targeted planner/ranks/evidence tests on the final
tree (`xm7-final2`: 278 passed, PDL order tests included).

## 3. Open

- EXL3 shared-expert one-expert coop launch (`exl3_moe_coop_ns`, F8b section 5): shared experts
  still launch a one-expert coop kernel per product; fusing it with the routed launch is the
  remaining EXL3 decode item (D2f-2c).
- Expert-major reads, coalesced scales and the remaining formats (MXFP4, NVFP4, AWQ/GPTQ) are
  untouched by this lever.
