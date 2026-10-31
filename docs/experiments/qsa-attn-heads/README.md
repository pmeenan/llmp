<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# QSA Sparse Attention Head-Size and GQA Generalization

This U7a slice removes the hardcoded `d == 256` (`kQsaAttnHead = 256`) and `heads / kv_heads <= 16`
whitelists from `AcceptsQsaAttention` (`src/kernels/ggml/capabilities.cc`), `CheckQsaAttn` and
`PlanQsaAttn` (`src/kernels/ggml/llmp_ops.{h,cc}`), and `RunQsaAttn` (`src/kernels/ggml/qsa_sparse.cu`),
admitting any checked positive head width `d >= 1` (`d % 32 == 0` when K/V caches are `Q8_0`) and any
positive integral GQA ratio `group = heads / kv_heads >= 1` (`heads % kv_heads == 0`) within launch
and 32-bit element bounds.

## Design and Legacy Preservation

- **Legacy `d == 256, group <= 16` MMA Path (`QsaAttnKernel` and `QsaAttnCombineKernel`):**
  The `16x8x16` MMA kernel over `kHead = 256` (`kAttnShared` double-buffered `cp.async` / `Q8_0`
  gathers, up to 16 query heads per KV head) and `QsaAttnCombineKernel` (`__launch_bounds__(256)`)
  are preserved byte-for-byte unchanged for `d == 256 && heads / kv_heads <= 16`.
- **Generic Warp-per-Item Path (`QsaAttnGenericKernel` and `QsaAttnCombineGenericKernel`):**
  - `QsaAttnGenericKernel<bool kQuantized>` assigns one warp of 32 threads per `(token, query_head, share)`
    item, performing online softmax over kept cells in `[c0 * 16, c1 * 16)` with scaled F16 query
    rounding matching `QsaAttnKernel` (`__float2half(q * scale)`), and accumulating unnormalized
    weighted values across `col = lane, lane + 32, ... < d`.
  - `QsaAttnPartial(group, d)` and `PlanQsaAttn(node)` fund `(2 + d)` floats per query head per share
    when `shares > 1` with 64-bit overflow protection.
  - `QsaAttnCombineGenericKernel` (`__launch_bounds__(256)`) combines multi-share partial maxima, sums,
    and unnormalized outputs across `col = threadIdx.x, threadIdx.x + 256, ... < d`.
- This is shared-operator capability qualification; no new-shape throughput or whole-model speed claim follows.

## Prospective Protocol and Verification

- Prospective protocol registered before measurement at `/tmp/protocol-u7a-qsa-attn.md`
  (SHA-256 `74a856448a0184a8de0b1fb0ad54e119f7c54d3b94640daead14fca25146795f`).
- Host: `spark-b` (`spark-56f5`, NVIDIA GB10 `sm_121`, driver 580.178.04, CUDA 13.4, AArch64 SDK
  `aarch64-8486b6bf58a61039`).
- Focused CPU and GPU unit tests built and passed on `spark-b` (`u7a-qsa-cand-bld-test5`):
  - `ggml_lower_qwen38_test`: **38/38 passed** (including `QsaAttentionAcceptsGeneralHeadSizesAndRatios`
    covering `d = 48, 64, 128, 192`, `group = 24`, `Q8_0` `d % 32 != 0` refusal, and output shape/alignment checks)
  - `qwen38_fast_test`: **37/37 passed** (including `QsaAttnGenericAcceptsDiverseHeadSizesAndGqa` across
    12 combinations of `d in {48, 64, 96, 128, 192}`, `group in {18, 20, 24, 32}`, `t in {1, 96}`, F16 and
    `Q8_0` KV caches, single-share and multi-share combine against FP64 scalar reference, bit-exact replay,
    and one-byte-short scratch refusal).

## Legacy Regression Screen (`spark-b`, GB10)

Identical collector (`benchmarks/qsa_indexer_bench.cc` with `attn` subcommand) built against baseline
`b42cc03c` (`/tmp/llmp_qsa_indexer_bench_baseline`, SHA-256 `84a800813323d2b7d9a43d83cdcd408b43039f84119b8853ddb5fbde24d09b71`)
and candidate (`/tmp/llmp_qsa_indexer_bench_candidate`, SHA-256 `041a252a45b3332a16eecb69182c9732d7a2269ca36fb6bf0d9f0d8a4ebb9b23`).
Each process runs 4 warmups and 7 timed samples of 16 captured nodes × 32 replays (`u7a-qsa-aba-screen`).
All 12 triplets across the 4 legacy `d = 256` shapes pass `ratio <= 1.10` (max `1.0307`), bookend drift
`<= 10%` (max `5.68%`), and bit-exact output SHA-256 parity:

| Case | Triplet | Baseline before (ns) | Candidate (ns) | Baseline after (ns) | Ratio | Drift | Output SHA-256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `attn f16 1 64` | 1 | 6,401.31 | 6,409.25 | 6,399.94 | 1.0013 | 0.02% | `e607a2f49b1f0efc06711b3059237395517f4452f5b190de29aa028116dfd981` |
| `attn f16 1 64` | 2 | 6,400.44 | 6,432.56 | 6,400.94 | 1.0050 | 0.01% | `e607a2f49b1f0efc06711b3059237395517f4452f5b190de29aa028116dfd981` |
| `attn f16 1 64` | 3 | 6,401.31 | 6,437.75 | 6,400.75 | 1.0057 | 0.01% | `e607a2f49b1f0efc06711b3059237395517f4452f5b190de29aa028116dfd981` |
| `attn f16 96 64` | 1 | 13,212.06 | 13,680.81 | 13,335.75 | 1.0307 | 0.93% | `3a79abeafd1a7eb58f04b8e3a91ad320dba1a37d6b3192970b4eb1830c84e9d5` |
| `attn f16 96 64` | 2 | 14,039.63 | 13,307.44 | 13,263.63 | 0.9748 | 5.68% | `3a79abeafd1a7eb58f04b8e3a91ad320dba1a37d6b3192970b4eb1830c84e9d5` |
| `attn f16 96 64` | 3 | 13,543.81 | 13,664.94 | 13,616.50 | 1.0062 | 0.54% | `3a79abeafd1a7eb58f04b8e3a91ad320dba1a37d6b3192970b4eb1830c84e9d5` |
| `attn q8 1 64` | 1 | 31,540.75 | 31,625.38 | 31,604.19 | 1.0017 | 0.20% | `95b59d43b2ceeff699266122314192a9fc7927235febca270e44a05d51babef1` |
| `attn q8 1 64` | 2 | 31,508.50 | 31,628.75 | 31,629.00 | 1.0019 | 0.38% | `95b59d43b2ceeff699266122314192a9fc7927235febca270e44a05d51babef1` |
| `attn q8 1 64` | 3 | 31,628.75 | 31,631.44 | 31,604.69 | 1.0005 | 0.08% | `95b59d43b2ceeff699266122314192a9fc7927235febca270e44a05d51babef1` |
| `attn q8 96 64` | 1 | 32,117.00 | 32,415.81 | 31,887.75 | 1.0129 | 0.72% | `5f9f4e65165565d07671d9971a7307935a64907cd6f323965547da47360fc099` |
| `attn q8 96 64` | 2 | 32,075.50 | 32,440.81 | 31,844.50 | 1.0150 | 0.72% | `5f9f4e65165565d07671d9971a7307935a64907cd6f323965547da47360fc099` |
| `attn q8 96 64` | 3 | 31,896.62 | 31,852.56 | 31,860.25 | 0.9992 | 0.11% | `5f9f4e65165565d07671d9971a7307935a64907cd6f323965547da47360fc099` |
