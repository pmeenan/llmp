<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM1: sibling products share one input quantization (first part: block-FP8 W8A8)

Plan item XM1 ([plan.md](../../plan.md)). Products that read one input
(gate|up, q|k|v, GDN qkv|z) each quantized that input again. This slice makes
every block-FP8 W8A8 product of one input share one quantization. The rest of
XM1 is still open (see Open below).

## Census (where sibling products stand, 2026-11-19, main `b66a0f18`)

| Format | Shared quantization today | Source |
| --- | --- | --- |
| GGUF decode (Q8_1, `llmp.vecq`/MMVQ prepared) | Yes: `vecq_inputs`, `prepared_inputs` (one `llmp.q8_1` per input) | `planner/fusions.cc` VecQInputsMatch |
| GGUF prefill (MMQ) | Pairs only: lowering pairs two same-type MMQ products of one input (`kMulMatQPairDense`). q+k share, v quantizes again; mixed types (Q4_K_M's Q6_K v) do not pair | `kernels/ggml/lower.cc`, `validate_ext.cc` MulMatQPairDenseFits |
| MXFP8 | Yes: `mxfp8_inputs` (one `llmp.mxfp8.quantize`) | `fusions.cc` Mxfp8InputsMatch |
| Block32 I16 (decode) | Yes: `shared_i16_inputs` | `planner/pattern.cc` SharedI16Match |
| NVFP4 W4A4 dense (`llmp.nvfp4.gemm.cutlass`) | No: each product quantizes inside its recipe | `recipe_entries.inc` |
| Block-FP8 W8A8 (`llmp.decode.fp8_gemm`) | No: each product quantizes into its scratch. **This slice.** | `kernels/decode/products.cc` RunFp8Gemm |

No checkpoint format concatenates gate|up or q|k|v for dense layers except
where the source already does (Phi-3 GGUF `attn_qkv`/fused `ffn_up`, GDN's
`in_proj_qkv`). The importer concatenates nothing for dense layers.

Why FP8 first: XM4's nsys census of Qwen3.8-27B-FP8 at 8K prefill
([XM4](../m35-xm4/README.md)) counts 666 `QuantizeKernel` launches, 387 ms of
4,865 ms busy. By the model's layout (48 GDN layers: qkv and z, gate and up;
16 full-attention layers: q, k and v, gate and up; all K = 5,120) 144 of the
333 launches per 4,096-row chunk quantize an input already quantized for a
sibling. The GGUF prefill gain is smaller, because MMQ already pairs: one extra
quantization per full-attention layer. It is left open and not measured.

## Change

- **IR.** `fused.prepare_fp8_rows` takes x (F32 [K, rows], K % 128 == 0) to a
  U8 payload of `ir::Fp8PreparedBytes(K, rows)` bytes: E4M3 codes [rows · K],
  then F32 scales [K / 128, rows] at the next 256-byte boundary. This is the
  layout `RunFp8Gemm` wrote into its own scratch.
  `fused.prepared_fp8_product` takes (w, raw x, payload) with default
  `ProductParams`. Neither op has a decomposition, following the explicit-I16
  precedent.
- **Kernels.** `llmp.decode.prepare_fp8_rows.fp8_scaled.split` is
  `fp8::Quantize` alone. `llmp.decode.prepared_fp8_gemm.fp8_scaled.split` is
  the CUTLASS GEMM over the payload, with the CUTLASS workspace as its only
  scratch. Both have `fp8_gemm`'s capability gates: sm_121a, the alias's
  declared FP8 inputs, 32 or more rows, K and N multiples of 128, not
  row-invariant.
- **Planner.** Pattern `shared_fp8_inputs` (round 2, after every product
  fusion) matches two or more plain products of one F32 input with nothing
  written in between. Each product's first choice must be the quantizing
  `fp8_gemm`; a product another implementation would take (a measured or
  preferred one) keeps its own path. The rewrite places one prepare at the
  first product and rewires each product. Products already fused (XM4's
  `fused.mul_mat_add`, `fused.glu_mul_mat`) keep their own quantization. They
  read inputs no sibling shares (o_proj, down_proj).
- **Numerics.** Bit-identical: the same `QuantizeKernel` runs on the same rows
  and the same GEMM on the same codes and scales. No quality gate is owed.

## Bit-identity and plan tests (spark-b, spark-native; job names xm1-test1..5)

- `fp8_glu_gpu_test` 5/5. `PreparedRowsAreEachProductsOwnQuantization`
  covers K 256, 1,024 and 5,120, rows 32, 129, 300 and 513, a strided x, and
  with or without a residual. The payload is byte-equal to the plain
  product's own scratch, and the outputs are memcmp-equal.
- `planner_test` 145/145 (`SharedFp8RequiresMultipleUnwrittenPreparedCandidates`).
- `decode_selected_products_test` 25/25
  (`Fp8SiblingProductsShareOneQuantization`, real registry). At 32, 512,
  1,024 and 4,096 rows a Qwen3.8 GDN + MLP block plans 2 prepares and 5
  prepared products. Nothing is shared at 16 rows, in a verify plan, or with
  the alias at `fp8_activation_encoding = "bf16"`.
- `ir_test` 67/67, `decode_gpu_test` 49/49, `execution_test` 28/28,
  `decode_selected_rows_test` 26/26. None was skipped.

## Operator screen (`screen.jsonl`, `summary.txt`; job xm1-screen1, spark-b `--gpu`)

`llmp_decode_templates --case fp8_shared`, 64 reps × 7 batches, alternated.
Arm 1 is each product's own `fp8_gemm` (main). Arm 2 is one prepare plus the
prepared GEMMs (XM1). Arm 3 is one `fp8_gemm` over the concatenated weights
(lever B, timing only). Arms 1 and 2 have relative RMS 0 in all 24 cells.
Each cell is the arm 1 / arm 2 median ratio ("ovl": the ranges overlap):

| Set (K 5,120) | 32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gate + up (N 17,408 ×2) | 1.005 | 1.009 ovl | 1.014 | 1.025 | 1.033 | 1.048 | 1.035 | 1.050 |
| GDN qkv + z (N 10,240 + 6,144) | 1.007 | 1.016 | 1.026 | 1.042 | 1.077 | 1.083 | 1.081 | 1.093 |
| q + k + v (N 12,288 + 1,024 + 1,024) | 1.012 ovl | 1.012 ovl | 1.016 ovl | 1.028 | 1.075 | 1.197 | 1.202 | 1.215 |

By the prereg ([prereg.json](prereg.json)), sharing removes work and adds
none. It ships at every row count, because arm 2 is never slower than arm 1.
At 4,096 rows (the prefill chunk) the products of one input run 1.05-1.22x.

**Concatenation (lever B).** Arm 2 / arm 3 reaches 1.05x with disjoint ranges
only for q + k + v at 32 rows (1.117) and 64 rows (1.084). Every other cell
is 0.98-1.04, and from 256 rows every cell is within 1.015. By the prereg, no
concatenation ships. A small-row q|k|v concatenation is a possible follow-up
for chunked short prompts.

## End-to-end gate (job xm1-gate, spark `--gpu`; `../m35-fp8p/gate.sh`, `gate-summary.json`)

Qwen3.8-27B FP8 (declared W8A8, import `d79f7cff...`), 3 rounds, arms rotating by round:
this tree, main (refbuild `8d608b8c4c43d774`) and vLLM v0.33.0 (`gate.sh`, `summary.py`;
`gate-summary.json`). Medians, (min-max) over rounds; 8K prefill tok/s, decode tok/s.

| cell | new | main | vLLM | new / main | new / vLLM |
| --- | --- | --- | --- | --- | --- |
| 8K prefill | 1726.7 (1719.8-1733.3) | 1672.5 (1670.4-1673.1) | 2195.0 (2192.8-2196.8) | 1.032 | 0.787 |
| C1 decode | 7.95 (7.94-7.96) | 7.93 (7.93-7.94) | 7.74 | 1.003 | 1.027 |
| C2 decode | 15.63 (15.62-15.65) | 15.63 (15.60-15.66) | 15.54 | 1.000 | 1.006 |
| C4 decode | 27.71 (27.69-27.78) | 27.67 (27.63-27.67) | 30.14 | 1.001 | 0.919 |

Prefill is 1.032x main with disjoint ranges; decode is unchanged (rows below the GEMM's
32-row floor take no shared quantization), no cell regresses beyond main's range. By the
paper-cut rule (the operator is at least 1.05x at q+k+v and GDN qkv+z, the end-to-end
cells do not regress) it lands. The C4 gap to vLLM (0.919) is not this slice's: decode
is unchanged and the cell was 0.92 of vLLM before.

Plan-level and execution checks (`fp8_shared_gpu_test`, sm_121a): the q/k/v + gate/up
graph through the real decode selected source and step program at 33 and 1,024 rows
plans 2 `prepare_fp8_rows` and 5 `prepared_fp8_gemm` and, with `shared_fp8_inputs`
disabled by policy, none; the outputs are byte-identical.

## Open (XM1 stays open)

- **NVFP4 W4A4 dense** (`llmp.nvfp4.gemm.cutlass`: Llama 3.3 70B NVFP4,
  Qwen3.8-27B NVFP4, Llama 4 Scout dense linears). The recipe quantizes
  per product. It needs a prepared NVFP4 row form (scale atoms plus the row
  scale) in the GGML module.
- **GGUF prefill.** Extend MMQ's pair to a group of every product of one
  input whose types share the Q8_1 MMQ layout (q+k+v, Q4_K_M's mixed v).
- **Concatenation.** Only small-row q|k|v measured a gain (above).
- **Selected-source coverage.** No unit test runs `selected_fp8_rows`'s
  Lower/Bind/Run on the GPU. The end-to-end gate exercises it.
