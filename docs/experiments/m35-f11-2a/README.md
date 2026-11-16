<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-2a: affine tiles by the model's activation dtype, and an affine prefill GEMM

Slice F11-2a of M3.5 (2026-11-14), on F11's Llama 3.3 70B checkpoints
([F11 report](../m35-f11-llama33-70b/README.md), sections 5 and 7).
Pre-registration: [prereg.json](prereg.json), written before any measured run.

## What changed

1. **The model's activation dtype is recorded at import.** If config.json's
   `dtype` (transformers 5) or `torch_dtype` is `float16`, the importer sets
   the new `format::EncodingParams::f16_activations` on every affine tensor.
   It reads the root first, and `text_config` when the root names neither
   (`import/readers/safetensors.cc`, `MarkF16Activations`, for HF quantized
   and MLX checkpoints).
   - The artifact format JSON writes the key only when it is set, and every
     identity hash adds bytes only when it is set. A format without it hashes
     exactly as before.
   - GPTQ's and compressed-tensors' Llama 3.3 checkpoints are `bfloat16`
     models, although GPTQ's scales are F16. Their artifact IDs are
     unchanged, as is Qwen3.8 MLX's (its mapping requires `bfloat16`).
   - AWQ's checkpoint is a `float16` model. Its artifact ID moves:
     `490515f2…` becomes `0557d273…`. It is not approved or served.
2. **Affine tiles follow it.** The operand carries `kAffineF16Tiles`
   (`Operand::scale_type` bit 0x40). With it set, the affine `matrix` and
   `grouped` templates round inputs and decoded weights to F16
   (`AffineSplitF16`, `decode_affine.cu`); without it, to BF16 as before.
   This replaces the reverted F11 rule, which chose by the scales' dtype.
3. **Prefill uses `llmp.decode.dequant_gemm.affine.{split,permuted_split}`**
   (`Template::kDequantGemm`, `RunDequantGemm`). It covers AWQ, GPTQ,
   compressed-tensors and MLX affine, act-order included.
   - The input is rounded to the tile element, F16 or BF16. For act-order
     weights it is gathered by the input order first.
   - The output is then computed in slices of at most 64 MiB of weight rows.
     Each slice is decoded to the same element, then one `cublasGemmEx` runs
     with `CUBLAS_COMPUTE_32F` and F32 output.
   - The GEMM uses the step program's own cuBLAS handle
     (`kernels/ggml/cublas.h`, lent through
     `SelectedSource::LaunchWithBlas`), so there is no new cuBLAS owner.
   - Its scratch is the rounded input plus one slice
     (`DequantGemmScratch`).
   - The planner offers it at priority 4 from `kDequantGemmMinRows` = 512
     rows. It is a transient-workspace expansion, so it is never used at
     decode rows. It is not row-invariant, so verify plans keep the tiles.

## Threshold (`llmp_decode_templates --case affine`, spark-b, `--gpu`)

The table gives tile time over GEMM time, so a value above 1 means the GEMM
is faster. Shapes are Llama 3.3 70B's linears. AWQ is 4-bit, group 128, F16
scales, zero points and F16 activations; MLX is 4-bit, group 64, BF16 scales
and biases. Each cell is the median of 5 graphs of 16 launches, over 2 weight
copies. The relative RMS between the arms was at most 1e-5 in every cell.

| Format | Shape | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AWQ | q_proj 8192×8192 | 0.43 | 0.47 | 0.49 | 0.92 | 1.42 | 1.95 | 2.06 | 2.35 |
| AWQ | v_proj 8192×1024 | 2.42 | 2.21 | 2.04 | 1.62 | 1.44 | 1.30 | 1.42 | 1.46 |
| AWQ | gate_proj 8192×28672 | 0.33 | 0.36 | 0.64 | 1.13 | 1.81 | 2.60 | 2.90 | 3.28 |
| AWQ | down_proj 28672×8192 | 0.48 | 0.48 | 0.48 | 0.83 | 1.40 | 2.11 | 2.42 | 2.18 |
| MLX | q_proj | 0.46 | 0.48 | 0.51 | 0.93 | 1.50 | 1.99 | 2.10 | 2.40 |
| MLX | v_proj | 2.36 | 2.46 | 1.85 | 1.58 | 1.42 | 1.30 | 1.40 | 1.48 |
| MLX | gate_proj | 0.35 | 0.36 | 0.70 | 1.13 | 1.88 | 2.65 | 2.89 | 3.40 |
| MLX | down_proj | 0.49 | 0.50 | 0.48 | 0.87 | 1.46 | 2.10 | 2.45 | 2.30 |

- By the prereg's rule, the threshold is 512: the smallest measured count
  from which the GEMM is faster in every shape of both formats.
- At 256 rows, q_proj and down_proj are still 7–17% slower.
- Below 256 rows, v_proj is the exception: its tiles are slow at N 1024.
  That is F11-2b's territory (multi-row decode).

## Quality (F11's `gate.sh quality`, FP32 truth rule; spark-b job `f112-g1`)

Prefill chunk 512 and F16 K/V. The 2K-token plan ran all 5,550 matrix
products on `dequant_gemm` (`gate.sh plans`). Each cell gives native first,
then vLLM; vLLM's figure is its smallest mean and its largest PPL change and
hard mismatches over its three geometries.

| Format | Phase | Mean \|ΔNLL\| (native / vLLM) | \|PPL Δ\| % (native / vLLM) | Hard (native / vLLM) | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| AWQ | short | 0.00106 / 0.00270 | 0.0027 / 0.0181 | 0 / 0 | pass (failed on main: 0.0046) |
| AWQ | depth | 0.00141 / 0.00296 | 0.0018 / 0.0064 | 0 / 0 | pass (failed on main: 0.0051) |
| GPTQ | short | 0.00548 / 0.02129 | 0.0439 / 0.1645 | 0 / 0 | pass |
| GPTQ | depth | 0.00582 / 0.02337 | 0.0342 / 0.1348 | 0 / 0 | pass |
| compressed-tensors | short | 0.00462 / 0.02040 | 0.0226 / 0.0952 | 0 / 0 | pass |
| compressed-tensors | depth | 0.00515 / 0.02283 | 0.0142 / 0.0687 | 0 / 0 | pass |

AWQ is now quality-qualified. Its error is 2.1 to 2.5 times smaller than
vLLM's.

## Speed

F11's `gate.sh native-bench`, run as `speed` with a single slot, production
defaults and 128 generated tokens. Each cell is the median of 3 repeats, in
tok/s, written prefill / decode. Job `f112-g2` on spark-b compared this tree
with the main refbuild (`929d5682`) on the same host. Main's AWQ arm runs
F11's artifact `490515f2…`, since main cannot read the new key.

| Format | Arm | 512 | 1,024 | 2,048 | 4,096 | 8,192 | Peak GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AWQ | F11-2a | 253.5 / 5.11 | 348.9 / 5.09 | 392.3 / 5.05 | 413.0 / 4.99 | 404.4 / 4.85 | 86.8 |
| AWQ | main | 158.9 / 5.14 | 164.8 / 5.12 | 166.9 / 5.08 | 164.3 / 5.01 | 162.9 / 4.90 | 87.3 |
| GPTQ | F11-2a | 249.6 / 5.15 | 344.5 / 5.12 | 386.2 / 5.08 | 414.1 / 5.00 | 401.6 / 4.87 | 88.0 |
| GPTQ | main | 154.0 / 5.14 | 158.2 / 5.11 | 158.9 / 5.07 | 157.7 / 5.00 | 156.5 / 4.89 | 88.1 |

- **Prefill passes D-085 against vLLM.** At 8K, AWQ runs 404.4 tok/s
  against vLLM v0.33.0's 393.3 (+2.8%), and GPTQ 401.6 against the
  pre-#54809 build's 383.9 (+4.6%; F11 section 5 has both baselines).
  - Against main, prefill is 1.6× faster at 512 tokens and 2.5× at 8K.
  - compressed-tensors shares GPTQ's act-order decoder and path, and its
    product-level and quality results are the same as GPTQ's. Its end-to-end
    speed was not run.
- **Decode is unchanged:** within 1% of main in every cell (≤ 1.10× holds).
  It is still 12–13% behind vLLM, which is F11-2b's to fix (affine GEMV and
  multi-row decode, with C4).
- **MLX:** the benchmark above measures MLX's format at the product level.
  An end-to-end MLX affine run (TensorFold/Qwen3.8-27B-MLX-4bit, staged on
  `spark` only) was not run; it is listed as open.

## Files

- [prereg.json](prereg.json): the rules and decision tree above.
- The benchmark is `benchmarks/decode_templates.cc` (`--case affine`).
- Raw outputs stay on spark-b and are not committed.
