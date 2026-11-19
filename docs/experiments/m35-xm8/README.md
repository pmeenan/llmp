<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM8: W4A8 int8-activation GEMV, census (2026-11-19)

Plan item XM8: 4-bit weights with int8 activations (dp4a/IMMA) for decode products, a lossy
per-alias mode, off by default (D-108), running only where it wins. This is step one: which
served formats' decode products at 1-8 rows have room for cheaper activation arithmetic.
Bounds and decision tree: [prereg.json](prereg.json), written before the run.

**Scope.** In: 4-bit formats whose decode products take floating-point activations, i.e. affine
(AWQ, GPTQ, act-order GPTQ / compressed-tensors, MLX g64 and g32) and NVFP4's vector and tile
decode kernels. Out: GGUF K/legacy/IQ and MXFP4 products already quantize activations to Q8_1
(GGML MMVQ, `llmp.vecq`; XM7); EXL3's trellis decodes weights to F16 values (not 4-bit integers),
and its products are compute-bound in that decode (XM7: 149 GB/s at ExLlamaV3 parity), which
int8 activations do not shorten.

**Method.** [census.sh](census.sh): `llmp_decode_templates --case affine_decode --only
llama|qwen27|q38` and `--case nvfp4_dense --rows 1|2|4|8` (cross build of main 9c0c98f9, spark,
`--gpu` job `xm8-census`, page cache dropped, 64 reps x 7 batches, medians). Production kernel:
the `.rows` choice for affine; for NVFP4 the vector kernel to 7 rows (N >= 5120, else 15) and the
tiles past it (`Nvfp4VectorRows`). [census.py](census.py) gives, per shape and row count, GB/s and
`ceiling_act = t(r) / max(t(1), bytes / 220 GB/s)`: the most a W4A8 kernel reaching the best
measured 4-bit rate could gain on that product. Full table: [census-summary.txt](census-summary.txt).

## Results

Products (us, GB/s; `ceiling_act` in brackets):

| Product | r1 | r2 | r4 | r8 |
| --- | --- | --- | --- | --- |
| AWQ Llama 70B down (K 28672, N 8192) | 553, 221 | 545, 224 | 563, 217 (1.01) | 952, 128 (**1.72**) |
| AWQ Llama 70B gate_up (GLU) | 1054, 232 | 1086, 225 | 1091, 224 | 1172, 208 (**1.06**) |
| act-order GPTQ Llama 70B gate_up | 1068, 229 | 1082, 226 | 1126, 217 (1.02) | 1493, 164 (**1.35**) |
| MLX g32 Qwen3.8-27B gate_up | 526, 212 | 567, 196 (1.08) | 832, 134 (**1.58**) | 864, 129 (**1.64**) |
| NVFP4 K 8192 N 28672 | 572, 231 | 583, 226 | 722, 183 (**1.20**) | 1235, 107 (**2.06**) |
| NVFP4 GLU K 8192 N 28672 | 1170, 226 | 1201, 220 | 2100, 126 (**1.75**) | 2429, 109 (**2.02**) |
| NVFP4 GLU K 5120 N 17408 | 407, 247 | 453, 221 | 804, 125 (**1.76**) | 755, 133 (**1.66**) |

Byte-weighted over Llama 3.3 70B's decode linears (q, o, k, v, gate_up, down), the prereg's
`G(r)` (E with s = 1): AWQ 1.000 / 1.000 / 1.005 / **1.234** at rows 1 / 2 / 4 / 8; act-order
GPTQ 1.000 / 1.000 / 1.008 / **1.382**; NVFP4 on its vector and tile kernels 1.000 / **1.098** /
**1.749** / **2.194**. One-row products run at 221-247 GB/s in every format: at one row every
format is weight-bound, as expected.

## Findings

1. **Targets exist (prereg branch 3).** The gap grows with rows, so it is arithmetic, not grid
   or occupancy.
2. **NVFP4 is the W4A8 target.** Its vector kernels compute every row in F32 on CUDA cores;
   from 2 rows the products fall to 107-183 GB/s. NVFP4 codes times 2 are integers in [-12, 12],
   so a block of 16 codes is an exact int8 vector and dp4a against Q8_1-style int8 activations
   (one F32 scale for each 32 activations, the FP8 block scale and tensor scale applied per 16)
   is the natural kernel. It is lossy only in the activations. Declared-W4A4 checkpoints already
   run the CUTLASS W4A4 GEMM from 5 rows, but at 2-4 rows they take the same vector kernels (Llama
   70B G 1.10 at 2 rows, 1.75 at 4). There, FP4 activations (the checkpoint's declared
   arithmetic) would make the dp4a product exact, since FP4 x FP4 codes x 4 fit int8.
3. **Affine's gap is the input split, and int8 is not the cheapest fix.** The tensor-core form
   (`AffineVectorKernel`, F11-2b) feeds each F32 input row as two F16 parts (`Element2::kParts
   = 2`), two mma columns a row. At 8 rows that is 16 columns, two n-tiles: the r4-to-r8 doubling
   above (Llama down 563 to 952 us; the forced variants `.tiles`, `.tiles.prep` and `.tiles.global`
   at r8 run 921-934 us). One part a row (one F16 rounding of the input, what vLLM's Marlin
   W4A16 does) gives 8 rows the n-tile count that 4 rows have today, measured at 217-224 GB/s.
   That bound is inferred from the equal n-tile count; no one-part kernel was run. An int8 mode
   would also use one column a row, so on affine at 1-8 rows it could gain nothing beyond the
   one-part F16 mode while adding more error (8 bits against F16's 11). The affine lever is
   therefore a one-part F16 input mode, gated on quality like any arithmetic change. It is not
   W4A8.

## Status and next step (handed back for scheduling)

No code changed. The NVFP4 decode templates (`src/kernels/decode/templates.cuh`,
`nvfp4_gemm_band.h`) are F7f's files in flight, so the NVFP4 W4A8 kernel waits for F7f to land
or needs coordination. Then: the per-alias key, kernel, measured-rank selection, a quality prereg
against an FP32 forward of the same weights, and an A/B at C1/C2/C4/C8 against main, as
[prereg.json](prereg.json)'s branch 3 sets out.
