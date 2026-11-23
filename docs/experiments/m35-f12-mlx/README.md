<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F12-MLX-SPEED — Qwen3.8-27B MLX 4-bit Affine Speed & Numerical Evidence

This report records the D-126 numerical quality evidence and D-085 speed gate
for 4-bit bias-mode BF16 MLX affine execution on NVIDIA GB10 (`sm_121`, 48 SMs),
measured on `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f`
(artifact `7a8d3e672130a1ed2dfeffc0074887c5c4d851b1671a5733e1afea373c5fb4d3`,
store `spark-b:~/.local/share/llmp/m35-f12-mlx/store`).

## Scope of D-126 numerical contracts

1. `gdn.product_bf16_intermediates` (`NumericalChange::kBf16ProductInputAndResult`,
   `attention.gdn` roles `qkv`, `gate`, `Encoding::kAffine`, up to 4096 rows/owner x 4 owners):
   BF16 dense-pipe outputs fed directly into the chunked GDN recurrence.
2. `product.bf16_input_and_result` (`NumericalChange::kBf16ProductInputAndResult`,
   `ffn.glu` roles `gate`, `up`, `Encoding::kAffine`, up to 4096 rows/owner x 4 owners):
   BF16 dense-pipe SwiGLU inputs/outputs (`llmp.decode.dequant_gemm_glu.affine.split`).
3. `product.bf16_vector_input` (`NumericalChange::kBf16VectorProductInput`,
   `attention.dense` `q`/`k`/`v`/`qkv`/`output`, `attention.gdn` `qkv`/`gate`/`beta`/`alpha`/`output`,
   `ffn.glu` `gate`/`up`/`down`, `head.linear` `weight`, `Encoding::kAffine`, up to 16 rows/owner x 4 owners):
   single-part BF16 input rounding in `AffineVectorKernel<__nv_bfloat16>` on ordinary
   decode steps (`.rows` / `kAutoRows`; disabled on `row_invariant` D-092 verify plans).

## Quality gate (`f12-mlx-sp-qgate3b`, `spark-b`, `rc 0`)

References:
- Same-format comparator: TensorFold `cb2ebf05` (`llmp-tensorfold:cb2ebf0-m35-reference@sha256:1010df9519efb5fb2ca8a09c1504e95829206e4fff8c8e8f3b671b4d71a6737a`, `tensorfold==0.6.6`, `torch==2.13.0a0+9186a08b2c.nv26.07`).
- Full-precision truth: `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` (`transformers==5.22.1`, BF16, `llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b`).
- Registered bounds: `bounds-q38-27b-mlx-{short,depth}-{tf,truth}.json` in this directory (verbatim baseline F12 bounds).

| Geometry | Reference | Targets | PPL delta % | Mean \|dNLL\| | Hard mismatches | Top-1 | Top-20 | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short` (`chunk=512`, prefill) | TensorFold | 1,023 | +0.0595% (<= 0.5%) | 0.021026 (<= 0.035) | 0 (<= 3) | 0.9824 (>= 0.96) | 0.9849 (>= 0.96) | PASS |
| `short` (`chunk=512`, prefill) | BF16 truth | 1,023 | +3.4948% (<= 3.516%) | 0.194219 (<= 0.216) | 32 (<= 35) | 0.8993 | 0.8712 | PASS |
| `short` (`chunk=1`, 1,024 decode steps) | TensorFold | 1,023 | +0.0601% (<= 0.5%) | 0.020838 (<= 0.035) | 0 (<= 3) | 0.9824 (>= 0.96) | 0.9848 (>= 0.96) | PASS |
| `short` (`chunk=1`, 1,024 decode steps) | BF16 truth | 1,023 | +3.4954% (<= 3.516%) | 0.194484 (<= 0.216) | 32 (<= 35) | 0.8993 | 0.8708 | PASS |
| `depth` (`chunk=512`, prefill) | TensorFold | 9,215 | +0.0289% (<= 0.5%) | 0.024882 (<= 0.035) | 0 (<= 10) | 0.9776 (>= 0.96) | 0.9830 (>= 0.96) | PASS |
| `depth` (`chunk=512`, prefill) | BF16 truth | 9,215 | +4.1900% (<= 4.26%) | 0.233183 (<= 0.259) | 515 (<= 540) | 0.8724 | 0.8590 | PASS |
| `depth` (`chunk=4096`, `BM=256` prefill) | TensorFold | 9,215 | +0.0301% (<= 0.5%) | 0.024945 (<= 0.035) | 0 (<= 10) | 0.9783 (>= 0.96) | 0.9830 (>= 0.96) | PASS |
| `depth` (`chunk=4096`, `BM=256` prefill) | BF16 truth | 9,215 | +4.1913% (<= 4.26%) | 0.233044 (<= 0.259) | 518 (<= 540) | 0.8725 | 0.8592 | PASS |

## Speed gate (`f12-mlx-sp-gate4`, `spark-b`, 3-round folded `--gpu`, `ALL_GREEDY_OK: True`)

| Cell | llmpalooza median [min–max] (tok/s) | TensorFold `cb2ebf05` (tok/s) | Ratio | D-085 Gate (>= 0.909x) |
| --- | ---: | ---: | ---: | --- |
| 8K prefill | 1,380.05 [1,372.98–1,386.93] | 1,459.2 | 0.946x | PASS |
| 1K C1 decode | 14.22 [14.18–14.24] | 15.62 | 0.910x | PASS |
| 1K C2 decode | 27.27 [27.23–27.28] | 29.12 | 0.936x | PASS |
| 1K C4 decode | 50.97 [50.92–51.14] | 55.40 | 0.920x | PASS |
