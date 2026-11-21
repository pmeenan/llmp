<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F10a / F11c: Qwen3.8-27B EXL3 4.0/3.0, FP8, NVFP4 and MLX 4-bit gates (M3.5, 2026-11-21)

Slice F10a/F11c gates the five Qwen3.8-27B artifacts of F17c in the shared stores as they are, on **main
f5849342** (spark-native build of this tree, no code change before or during the gates): EXL3 4.0 (`132ed6a0`) and
3.0 (`1eb70d53`) against ExLlamaV3 v1.6.6, FP8 (`d79f7cff`, content `440d1d7b`) and NVFP4 (`16271518`) against vLLM
v0.33.0, MLX 4-bit (`7a8d3e67`) against TensorFold `cb2ebf05`. [prereg.json](prereg.json) was written before the eager
truth dump, the bounds files and any native dump. Nothing was approved; the numbers follow.

## Quality (pre-registered truth-spread bounds)

Truth: transformers BF16 on `Qwen/Qwen3.8-27B@37561816`, sdpa (F17's dumps, governing) and eager (this slice, the truth's
own variance: mean |dNLL| 0.0204 / hard 0 / PPL -0.083% on short, 0.0248 / 1 / +0.025% on depth). References: F17's dumps at
three geometries each (reused; the references did not change). Prompts: F17's short (1,023 targets) and depth (9,215).
[bounds.sh](bounds.sh) writes bound = max(reference geometries vs truth, geometry pairs, eager vs sdpa) + the reference's
spread against the truth, per statistic ([truth_spread_bounds.py](truth_spread_bounds.py), G4-31's), into
`bounds-KEY-PHASE-truthspread.json`, never rewritten. Native at 512-row prefill chunks (governing) and 64-row chunks, F16
K/V. Cells are mean |dNLL| / hard mismatches / PPL change %; raw table in [quality.txt](quality.txt).

| Key | Phase | Bound | Native n512 | Native n64 | Verdict |
| --- | --- | --- | --- | --- | --- |
| EXL3 4.0 | short | 0.085 / 8 / 0.862 | 0.0842 / 8 / +0.869 | 0.0841 / 8 / +0.836 | **n512 PPL +0.007 over**; rest pass |
| EXL3 4.0 | depth | 0.106 / 68 / 0.6405 | 0.1049 / 64 / +0.642 | 0.1048 / 62 / +0.634 | **n512 PPL +0.0015 over**; rest pass |
| EXL3 3.0 | short | 0.174 / 32 / 1.892 | 0.1723 / 32 / +1.851 | 0.1722 / 32 / +1.872 | pass |
| EXL3 3.0 | depth | 0.207 / 380 / 3.6064 | 0.2067 / 378 / +3.615 | 0.2068 / 379 / +3.619 | **PPL +0.009 / +0.013 over** (both chunks); rest pass |
| FP8 | short | 0.069 / 1 / 0.6952 | 0.0574 / 0 / -0.350 | 0.0580 / 2 / -0.235 | n512 pass; **n64 hard 2 > 1** |
| FP8 | depth | 0.077 / 20 / 0.3133 | 0.0716 / 15 / +0.196 | 0.0724 / 11 / +0.260 | pass |
| NVFP4 | short | 0.188 / 44 / 2.8222 | 0.1738 / 33 / +3.161 | 0.1692 / 35 / +2.358 | **n512 PPL +0.34 over**; n64 pass |
| NVFP4 | depth | 0.214 / 442 / 3.4501 | 0.2008 / 382 / +3.667 | 0.1998 / 401 / +2.965 | **n512 PPL +0.22 over**; n64 pass |
| MLX 4-bit | short | 0.196 / 26 / 3.4332 | 0.1942 / 32 / +3.495 | 0.1941 / 31 / +3.508 | **hard +6, PPL +0.06 over** |
| MLX 4-bit | depth | 0.235 / 494 / 4.1599 | 0.2331 / 513 / +4.183 | 0.2331 / 509 / +4.206 | **hard +19, PPL +0.02 over** |

Reading. EXL3 (4.0 and 3.0) sits on ExLlamaV3's own distance to the truth: mean |dNLL| and hard mismatches pass
everywhere, and the three misses are PPL changes 0.0015-0.013 points above bounds whose margin is ExLlamaV3's own
geometry spread (0.003-0.03 points; the truth's eager-against-sdpa PPL variance is 0.025-0.083, which enters the rule only
as one candidate for the maximum). Native's n64/n512 self-variance on EXL3 4.0 is 0.0017-0.0020 mean |dNLL|, 0 hard,
0.008-0.033 points. MLX fails as in F17: TensorFold is batch-invariant (spread 0) so the bound is its own distance to the
truth, and native is closer on mean |dNLL| (0.194 against 0.195) and farther on hard rows (+6 / +19) and PPL (+0.06 / +0.02 points).
The FP8 miss is one hard row of 1,023 at 64-row chunks (bound 1: vLLM's own two geometries have 0 hard against the truth).

NVFP4 and FP8 have a native geometry spread as large as vLLM's own: n64 against n512, NVFP4 mean |dNLL| 0.149 / 0.181,
hard 27 / 335, PPL -0.78 / -0.68 points (vLLM's pairwise: 0.160 / 0.202, 28 / 398, 0.29 / 0.17); FP8 0.052 / 0.060, 0 / 5,
+0.12 / +0.06 (vLLM 0.055 / 0.067, 1 / 12, 0.69 / 0.09). The NVFP4 PPL, however, moves 0.7 points with the chunk, four
times vLLM's: n512 is the farther geometry on both sets and n64 is inside the bound. A lead for the open item (not
diagnosed here): n512 takes the large-M NVFP4 paths (the CUTLASS FP4 GEMM and, from 512 rows, the fused residual, NV4P) where
n64 takes the self-quantizing form; the PPL bias would then be the activation quantization of one of them. *Follow-up (nv4bias, [report](../m35-nv4bias/README.md)):*
not so; across eight chunk sizes native's PPL scatters without a step at any path threshold, and n512 is one draw of
that geometry noise (a bound narrower than the noise, not a native defect).

## Speed (3 rounds, arms alternated, page cache dropped per arm, `--gpu`; native / reference, medians)

Native: the tree's llmp-runtime, 8K cell 3 repeats a round after a warm-up (9 values), C cells one run a round (3 values);
references: ExLlamaV3's generator (3 measured repeats a call, 9 values a cell), vLLM's and TensorFold's servers (F17's
flags: BF16 K/V, no prefix cache or prompt cache, 4 slots). D-085: ratio >= 0.909. Raw: [speed.txt](speed.txt).

| Key (spark / spark-b) | 8K prefill tok/s | C1 decode after 8K | C1 | C2 | C4 |
| --- | --- | --- | --- | --- | --- |
| EXL3 4.0 (spark) | 1078 / 980 = 1.100 | 14.72 / 15.30 = 0.962 | 15.33 / 15.79 = 0.971 | 28.88 / 29.60 = 0.976 | 54.14 / 58.94 = 0.919 |
| EXL3 3.0 (spark-b) | 1132 / 861 = 1.315 | 18.92 / 17.33 = 1.092 | 19.79 / 17.91 = 1.105 | 37.04 / 34.86 = 1.062 | 68.59 / 75.43 = **0.9093** |
| FP8 (spark) | 1939 / 2195 = **0.883** | 7.77 / 7.65 = 1.016 | 7.91 / 7.76 = 1.019 | 15.56 / 15.57 = 0.999 | 27.65 / 30.06 = 0.920 |
| NVFP4 (spark-b) | 1925 / 3215 = **0.599** | 12.02 / 12.32 = 0.976 | 12.33 / 12.59 = 0.979 | 23.57 / 24.21 = 0.974 | 40.37 / 46.07 = **0.876** |
| MLX 4-bit (spark) | 1029 / 1437 = **0.716** | 12.86 / 35.88 = (invalid) | 13.25 / 15.41 = **0.860** | 24.58 / 28.88 = **0.851** | 45.49 / 54.89 = **0.829** |

EXL3 3.0 C4 is on the line (68.59 against 75.43, 0.9093 against 0.9091; native's three values 68.53-68.61, the reference's nine
75.13-75.55, disjoint). TensorFold's 8K decode cell is not a decode rate: its second request reuses the first's prefill
despite `--prompt-cache-gib 0` (the same bench's C1 cell after 1K is 15.4), so the cell is invalid and not counted.

## Per-kernel census of the prefill gaps (nsys, one 8,192-ID prefill, native on this tree; [census files](.))

- **FP8** (0.883): native busy 4,097 ms of 4,161 wall: GEMM 2,915 ms (the CUTLASS blockwise FP8 tiles, 252 calls at
  4.74 ms and 3.84 ms), quantization 550 ms (`GluQuantizeKernel` 355 ms, `QuantizeKernel` 193 ms), GDN 243 ms, FA2 158 ms,
  norms 184 ms. vLLM's census (`--enforce-eager`, nsys) captured one scheduler chunk (busy 1,300 ms; its blockwise GEMM
  733 ms, `per_token_group_quant` 30 ms, `act_and_mul` 56 ms), so it is not a whole-prefill comparison; the per-chunk
  mix says the same as XM4's: the activation quantization and SwiGLU rounds (0.55 s native) are the remaining lever beside GDN.
- **NVFP4** (0.599): native busy 4,217 ms: GEMM 2,467 ms, `unary_gated_op_kernel` silu 470 ms (the GLU's F32
  round trip, NV4P's open item), `QuantizeDenseRows` 318 ms, GDN 241 ms. The vLLM NVFP4 census did not complete a usable
  segment (72 s wall, TRT-LLM delay kernels), so there is no per-kernel diff; NV4P's census stands.
- **MLX** (0.716 prefill, 0.83-0.86 decode): no census was run in this slice; Q35-C6/C9-style decode censuses against
  TensorFold are the next step (the C1 gap at dense affine 4-bit is 14%).

No kernel fix was started in this slice.

## Decision and open items

- Not approved: no key passed quality and every speed cell. EXL3 4.0 and 3.0 pass speed on every cell (3.0 C4 on the line) and
  miss only PPL at 0.0015-0.013 points over ExLlamaV3's own distance + its geometry spread, the same shape as G4-31's control
  (a PPL bound narrower than one implementation's noise). A ruling in G4-31's manner (larger or fresh-row corpus with the
  eager-spread added to the PPL allowance, pre-registered) would approve both; this slice did not edit a bound.
- FP8: quality passes at the governing geometry; speed misses 8K prefill (0.883, was 0.748 at XM4); C1/C2/C4 pass.
- NVFP4: quality misses PPL at n512 (n64 passes); speed misses 8K prefill (0.599) and C4 (0.876); C1/C2 pass.
- MLX: quality and every speed cell miss.
- Plan items stay open (plan.md F10a/F11c). Checks: see below.

## Files

[prereg.json](prereg.json), [gate.sh](gate.sh), [keys.sh](keys.sh), [bounds.sh](bounds.sh), [quality_steps.sh](quality_steps.sh),
[natvar.py](natvar.py), [speed.sh](speed.sh), [speed_gate.sh](speed_gate.sh), [summarize.py](summarize.py),
`bounds-*-truthspread.json`, [quality.txt](quality.txt), [speed.txt](speed.txt), `census-*.txt`.
