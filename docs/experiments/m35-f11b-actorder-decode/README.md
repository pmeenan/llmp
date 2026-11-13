<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11b: act-order GPTQ and compressed-tensors decode against GPTQModel

Slice F11b (M3.5) imports act-order affine checkpoints, GPTQ's `desc_act: true`
and compressed-tensors' `actorder: group`, whose `g_idx` is not static group
order, into `format::Layout::kPermutedSplit` (D-133): the codes' K axis is
sorted stably by group once at import and the order is stored as the
`input_order` part. This report checks that the import route and the CPU
reference decode reproduce the upstream dequantization on real weights.

## What is compared

- **Ours:** `M35RealWeightsTest.ActOrderGptqAndCompressedTensorsDecodeMatchesGptqModel`
  (`tests/unit/m35_format_and_kernel_qualification_test.cc`): the archived
  checkpoint read by `import::ReadCheckpoint`, each module's four parts run
  through the importer's own routes (`PartRoutePlan::AffineUnpack`: the
  permuted codes, the scales, the zero points and the `input_order` from
  `g_idx`), then `kernels::reference::DecodeRows` of 32 output features from
  the middle of the module, in source column order.
- **Reference:** GPTQModel 7.8.0's `TorchLinear.dequantize_weight`
  (`scales[g_idx] * (q - zeros[g_idx])`, every column taking its group from
  `g_idx`, no sort) in the pinned quant image, by
  [`tools/reference/actorder_decode_golden.py`](../../../tools/reference/actorder_decode_golden.py).
  The GPTQ checkpoint's tensors are loaded as stored and converted by
  GPTQModel's own `convert_gptq_v1_to_v2_format_module`. compressed-tensors
  0.20.1, the pinned library, removed act-order (its decompressor has no
  `g_idx` path and would decode these weights in static group order), so the
  truth for the compressed-tensors checkpoint is GPTQModel's `g_idx`
  semantics: compressed-tensors' own `unpack_from_int32` unpacks the signed
  codes and the generator repacks them, plus 8, into GPTQ's int32 layout with
  the symmetric zero point 8, for the same GPTQModel call. F16 and
  BF16 scales are widened exactly to F32 so upstream computes in F32.
- **Bound** ([bounds.json](golden/bounds.json), registered before the first
  run): bit equality of the F32 rows (SHA-256 of their bytes). q − z is a
  small integer and the scale an exactly widened F16 or BF16, so the product
  is exact in F32 on both sides and the reference has no variance of its own.

## Cases

| Case | Checkpoint | Module | K × N | Group |
| --- | --- | --- | --- | --- |
| `gptq_q_proj` | `shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d` (GPTQ v1, `desc_act`) | layer 0 `self_attn.q_proj` | 8192 × 8192 | 128 |
| `gptq_down_proj` | same | layer 0 `mlp.down_proj` | 28672 × 8192 | 128 |
| `gptq_l40_v_proj` | same | layer 40 `self_attn.v_proj` | 8192 × 1024 | 128 |
| `ct_q_proj` | `RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b` (`actorder: group`, symmetric) | layer 0 `self_attn.q_proj` | 8192 × 8192 | 128 |
| `ct_down_proj` | same | layer 0 `mlp.down_proj` | 28672 × 8192 | 128 |
| `ct_l40_v_proj` | same | layer 40 `self_attn.v_proj` | 8192 × 1024 | 128 |

The generator asserts that every case's `g_idx` is not static order and that
each group holds exactly 128 columns.

## Results

All six cases match the bound: the decoded F32 rows are bit-identical to
GPTQModel's (equal SHA-256), on spark-b, 2026-11-12 (`f11b-m2`, the
`models` tests of the touched areas: 6/6 passed, together with the archived
EXL3, AWQ/MLX and static pack-quantized checks the slice re-ran). The
shared CPU and GPU set of the touched targets passed beside it
(`f11b-b4`, 352/352, none skipped).

## Not covered

- Device products (F11b-2, the device decoder `affine.permuted_split`) are covered in
  [m35-f11b2-permuted-products](../m35-f11b2-permuted-products/README.md); at F11b-1 no device decoder took `permuted_split`, so products
  refuse such weights at operand binding and planning
  (`DecodeGpuTest`, `GgmlCublasTest.PermutedAffineWeightsHaveNoDeviceProductYet` at the time).
  Serving these checkpoints (F11) needs the products' input-order loads first.
- 8-bit act-order and act-order with asymmetric compressed-tensors zero points:
  the same routes and decode, covered by synthetic tests only (no archived
  checkpoint).
