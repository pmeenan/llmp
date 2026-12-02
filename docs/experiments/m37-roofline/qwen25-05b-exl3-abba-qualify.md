<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W6 D-142 Qualification: `qwen2.5-0.5b-instruct-exl3-4.0bpw`

- **Date:** 2026-12-02
- **Commit:** `5d7df2d1` (cooperative HTTP micro-batch coalescing, plus M3.7 EXL3 decode/prefill improvements)
- **Provenance:** `runtime_sha256: 7a5d0c2b34308984c1de3392c990ffd2b3a836066bbbc44f47bbe2b154e07482`, `artifact: cc8cd68227f00ab6a633b23f24a27a969b5ef8b1f0909f65f52a70fdf157f04f`, `ids_sha256: 5dbdbcf89d5885b51237d446a1809f5584b3a4fa9c2343813482186c57e63f1d`
- **Reference:** `ExLlamaV3 v1.6.6` (`sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`)
- **Protocol:** `n=3` interleaved blocks, `tools/parity_gate.py --equiv-bound 0.01`, `greedy_ok=true`
- **Verdict:** **`QUALIFIED`** (`7 faster`, `1 parity`, `1 unresolved` non-blocking wall cross-check `1k_c4_wall`, `0 failing`)

## Background

`qwen2.5-0.5b-instruct-exl3-4.0bpw` was reverted to `PerformanceStatus::kSlower` in M3.5 review RV-4 pending a recorded `n>=3` ABBA report closing its prior `1k_c4_decode` (`0.9647×`) gap. On `5d7df2d1`, `1k_c4_decode` reaches **`1.0262×`** (`parity`, 1sLB `0.9933× >= 0.9900×`) and all 5 required prefill/decode phase cells pass (`4 faster`, `1 parity`), with `8k_c1_wall`, `1k_c1_wall`, and `1k_c2_wall` `faster` and `1k_c4_wall` `unresolved` (`0.9743×`, 95% CI `[0.9257, 1.0254]`, non-blocking under D-142).

## Results (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 38574.43 ± 285.47 | 35557.28 ± 133.33 | **1.0848×** | [1.0606, 1.1096] | 1.0683× | 0.0182 | `faster` |
| `8k_c1_decode` | decode | throughput | 301.26 ± 2.13 | 268.43 ± 0.85 | **1.1223×** | [1.0945, 1.1507] | 1.1034× | 0.0215 | `faster` |
| `8k_c1_wall` | wall | latency | 0.6273 ± 0.0037 s | 0.6963 ± 0.0007 s | **1.1100×** | [1.0912, 1.1291] | 1.0972× | 0.0151 | `faster` |
| `1k_c1_decode` | decode | throughput | 391.04 ± 14.04 | 299.82 ± 0.31 | **1.3037×** | [1.1914, 1.4265] | 1.2264× | 0.0867 | `faster` |
| `1k_c1_wall` | wall | latency | 0.3793 ± 0.0116 s | 0.4656 ± 0.0011 s | **1.2280×** | [1.1309, 1.3333] | 1.1612× | 0.0737 | `faster` |
| `1k_c2_decode` | decode | throughput | 656.21 ± 2.51 | 587.89 ± 0.85 | **1.1162×** | [1.1017, 1.1309] | 1.1063× | 0.0104 | `faster` |
| `1k_c2_wall` | wall | latency | 0.4537 ± 0.0024 s | 0.4849 ± 0.0011 s | **1.0688×** | [1.0547, 1.0831] | 1.0592× | 0.0106 | `faster` |
| `1k_c4_decode` | decode | throughput | 1149.65 ± 18.87 | 1120.19 ± 5.04 | **1.0262×** | [0.9782, 1.0766] | 0.9933× | 0.0363 | `parity` |
| `1k_c4_wall` | wall | latency | 0.5693 ± 0.0094 s | 0.5546 ± 0.0034 s | **0.9743×** | [0.9257, 1.0254] | 0.9410× | 0.0349 | `unresolved` (non-blocking) |

`qwen2.5-0.5b-instruct-exl3-4.0bpw` flips from `PerformanceStatus::kSlower` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
