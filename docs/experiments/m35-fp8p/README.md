<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8P: block-FP8 prefill on FP8 tensor cores (M3.5, 2026-11-18)

Qwen3.8-27B-FP8 (`Qwen/Qwen3.8-27B-FP8@017b9c7a`, 128 x 128 block FP8)
passed quality against vLLM in F17, but its 8K prefill ran at 0.14 of vLLM's.
This slice attributes the gap per kernel and closes most of it in the shared
decode module. Bounds and decision trees are in `prereg.json`, written before
the runs.

## Census (job `fp8p-census`, spark; `run.sh`, `prefill_census.py`)

This census covers one warm 8,192-ID prefill per engine. Native runs eager
at its own 4,096-row chunks; vLLM v0.33.0 runs eager (nsys loses graph
nodes) at 2,048-row chunks. The vLLM rows below are scaled to the four
chunks of 8K.

| Operation | Native main | vLLM | Native FP8P |
| --- | --- | --- | --- |
| Wall / busy | 26.17 / 26.05 s | (graphs: 3.74 s at 2,191 tok/s) | 5.49 / 5.36 s |
| Linear products | 23.94 s: `TileKernel<Fp8ScaledSplit>` (BF16 mma.sync, FP8 decoded per tile) | 2.94 s: CUTLASS `cutlass_3x_gemm_fp8_blockwise` (SM120, 1x128x128 scales) | 2.69 s: the same CUTLASS collective |
| Input quantization | - | 0.21 s (`per_token_group_quant_8bit`, BF16 in) | 0.54 s (`QuantizeKernel`, F32 in, once per product) |
| SwiGLU | 0.47 s (F32) | 0.23 s eager (BF16) | 0.48 s |
| Residual adds, norms | 0.46 s | eager torch, fused when compiled | 0.47 s |
| GDN (conv, lanes, norm-gate) | 0.55 s | 0.22 s (FlashInfer delta rule, Triton conv) | 0.55 s |
| Full attention (16 layers) | 0.31 s | 0.30 s | 0.31 s |

The gap was the product kernel: native ran block FP8 as W8A16 on the BF16
tile template at about 14 TFLOPS. vLLM quantizes each activation row per
128-value group to E4M3, which is what the checkpoint declares
(`activation_scheme: dynamic`). It then runs CUTLASS's blockwise-scaled FP8
MMA at about 140 TFLOPS.

## Change

- **Import.** HF FineGrainedFP8 records the declaration as the
  `fp8_scaled` format's `fp8_inputs` (artifact-format.md). A re-import
  changes the artifact.
- **Kernel.** The decode module's `llmp.decode.fp8_gemm.fp8_scaled.split`
  serves declared 128 x 128 weights on sm_121a from 32 rows. It quantizes
  the F32 input per row and group (vLLM's rule, without the BF16 step), then
  runs CUTLASS 4.8.1's SM120 blockwise GEMM. It uses vLLM's tiles (64-row
  ping-pong up to 256 rows, else 128-row cooperative) and the CTA swizzle of
  8 once the weight exceeds L2.
- **Unchanged paths.** The kernel is not row-invariant, so verify plans
  keep the tiles. Decode rows, sm_86 and undeclared weights keep W8A16.

## Operator screen (`screen1.jsonl`, `screen.py`; spark-b `--gpu`)

`decode_templates --case fp8_gemm` measured 14 shapes (Qwen3.8-27B's seven
linears, three of MiMo-V2.6 and four of DeepSeek V3) at 16 to 8,192 rows.
The tiles and the GEMM were alternated, with 8 reps x 5 batches.

- **Every cell wins.** All 140 cells are at least 1.05x with disjoint
  ranges, from 1.62x (DeepSeek q_b, 32 rows) to 11.0x (DeepSeek gate, 8,192
  rows).
- **Throughput.** At 4,096 rows the 27B's products reach 138-145 TFLOPS.
- **Minimum rows.** By the prereg rule it would be 16. Rows of 16 and fewer
  belong to the vector kernels, so the GEMM starts at the next measured
  count, 32.

No other 128 x 128 block-FP8 checkpoint fits one Spark: MiMo-V2.6-Flash-RL
is 173 GB, which is M4 work. Generalization is therefore shown at the
operator level on MiMo-V2.6's and DeepSeek V3's shapes.

## Quality (job `fp8p-quality`, spark; F17's gate, chunk 512)

The bounds are F17's, unchanged (vLLM's own spread over batched
8192/1024/256).

| Phase | PPL delta | mean \|dNLL\| (bound) | hard (bound) | Verdict |
| --- | --- | --- | --- | --- |
| short | 0.080% | 0.0504 (0.0687) | 0 (3) | **pass** |
| depth | 0.037% | 0.0636 (0.0836) | 14 (36) | **pass** |

Against the BF16 truth (`Qwen/Qwen3.8-27B@37561816`), mean |dNLL| / hard:

| Arm | short | depth |
| --- | --- | --- |
| Native FP8P (W8A8) | 0.0562 / 0 | 0.0734 / 11 |
| vLLM (W8A8) | 0.0630 / 0 | 0.0754 / 17 |
| Native main (W8A16) | 0.0463 / 1 | 0.0586 / 5 |

- **Against vLLM.** W8A8 is closer to the truth than the reference.
- **Against main.** It is farther from the truth than main's W8A16, the
  cost of the checkpoint's declared activation quantization.
- **Owner decision (2026-11-18).** "For fp8 activations, make it the
  default like you suggested." The D-130 amendment records this; the
  per-alias `fp8_activation_encoding = "bf16"` keeps W8A16.

## Speed (job `fp8p-gate`, spark; `gate.sh`, `summary.py`)

Rounds rotated the arm order. The arms were native FP8P (this tree, FP8P
import `ce36841e…`, since deleted), native main (refbuild `1e8611e9`, import `d79f7cff…`, since replaced by the FP8P import under the same ID, one copy per model)
and vLLM v0.33.0, each with its files dropped from the page cache. The job
hit its 3,600 s timeout during round 3, so two complete rounds per arm are
recorded (main has three). Run-to-run spread was under 0.5%, far below
every margin (`gate-summary.json`).

| Cell | Native FP8P | Native main | vLLM | FP8P / vLLM | FP8P / main |
| --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 1,494 (1,493-1,496) | 307.5 (306-309) | 2,190 (2,182-2,197) | **0.682** | **4.86** |
| C1 decode tok/s | 7.98 | 7.96 | 7.76 | 1.028 | 1.003 |
| C2 | 15.67 | 15.68 | 15.62 | 1.003 | 0.999 |
| C4 | 27.73 | 27.70 | 30.13 | 0.920 | 1.001 |

- **Prefill.** It is 4.86x main's but still short of D-085's 0.909.
- **Decode.** It does not change: decode plans keep their kernels.
- **C4.** It still meets the line, at 0.920 of vLLM.

## Open

- **Prefill parity.** Prefill is still short of D-085's line (0.682 of vLLM; 4.11 s per 8K needed, 5.49 s now).
  The census puts the rest outside the products:
  - SwiGLU in F32, plus a second quantization of its output: about 0.6 s.
    A GLU-into-quantization fusion is the lever.
  - One quantization per product rather than per input: about 0.3 s. Share
    it across q/k/v, qkv/z and gate/up (T04), or fuse it into RMSNorm.
  - Residual adds: about 0.28 s. These can move into the GEMM epilogue
    (`mul_mat_add`).
  - GDN prefill: 0.33 s over vLLM's FlashInfer kernel.
- **Other FP8 formats.** compressed-tensors block FP8 and ModelOpt
  per-tensor FP8 (Ornith/Muse attention projections) do not record the
  declaration yet, so they keep W8A16.

## Note 2026-11-20 (FP8DRIFT): the FP8 quality distance moved with this slice

GDNP's same-day controls put main `d9d91f90` at 0.0726 / 11 / 0.239 (depth
mean |dNLL| / hard / |PPL delta| % to the BF16 truth) against F17's archived
0.0586 / 5 / 0.107. The cause is this slice's W8A8 default, not a later
commit. Same artifact, chunk 512, F17's depth gate, spark
(`fp8drift-default`, `fp8drift-bf16c`; the native dump is deterministic):

| Arm (main `d9d91f90`) | mean / hard / \|PPL\| % | F17 bounds (0.0836 / 36 / 2.0) |
| --- | --- | --- |
| default (`fp8`, W8A8) | 0.0726 / 11 / 0.239 (reproduces GDNP's number exactly) | pass |
| `fp8_activation_encoding = "bf16"` (W8A16) | 0.0588 / 4 / 0.098 (F17 archive 0.0586 / 5 / 0.107) | pass |

The opt-out returns the pre-FP8P distance, and this README's own table above
already had W8A8 at 0.0734 / 11 vs W8A16 0.0586 / 5. No other commit between
`ce76723e` and `d9d91f90` moves it. Against vLLM's W8A8 (0.0754 / 17 / 0.131,
self-pair 0.0668 / 12 / 0.0909) W8A8 is closer on mean and hard, but the
truth re-gate (`truth_verdict.py`, distance <= vLLM's + its worst self-pair)
fails on |PPL delta|: 0.239 > 0.131 + 0.0909 = 0.222. The report above gated
mean and hard only, so this axis was not stated; short phase passes (GDNP).
