<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2D: Mistral Small 4 119B EXL3 3.03/4.03 bpw D-142 Qualification (`c4662f74`)

Date: 2026-11-26  
Host: `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate binary: `main` `c4662f74` (`Track2D-Mistral4-JoinedPrefill`, `joined_prompt_rows = 4096`) `cross` AArch64 `/tmp/t2-mistral4-c4-wall/llmp-runtime` (`sha256: 0c716c40ff85be19e7bfe6cd87adcba9b5d13818b19a5a876748fd6752ac7660`)  
Reference: `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103`, `Cache(max_num_tokens=40960)`, `max_batch_size=4`)  
Job: `t2d-mistral4-abba-n5` (ticket `4521`, `--gpu --timeout 7200`, `done (rc 0)`, elapsed `2h07m`, log `/home/pmeenan/.local/share/llmp/jobs/t2d-mistral4-abba-n5/log`)

## Protocol & Controls (D-142 as amended 2026-11-26)

- **Interleaved ABBA:** `n=5` blocks (`A->B` on even blocks, `B->A` on odd blocks), `sudo -n /usr/local/sbin/llmp-drop-caches` before every arm.
- **Gate evaluation:** `tools/parity_gate.py --equiv-bound 0.01` (`ci_high >= 1.0000×` and 95% one-sided lower bound `>= 0.9900×` passes as `parity`; any reproducible loss `ci_high < 1.0000×` fails as `slower`).
- **Controls:** `greedy_ok=true` on 5/5 blocks for both models.

## Summary Verdict

| Model | Blocks | `greedy_ok` | `faster` | `parity` | `slower` | `unresolved` | D-142 Verdict (`--equiv-bound 0.01`) | `approvals.cc` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `mistral-small-4-119b-exl3-2.03bpw` | 5/5 | `true` | 7 | 2 (`8k_c1_prefill`, `1k_c2_wall`) | 0 | 0 | **`QUALIFIED`** | `kQualified` (was `kSlower`) |
| `mistral-small-4-119b-exl3-3.03bpw` | 5/5 | `true` | 8 | 1 (`1k_c4_decode`) | 0 | 0 | **`QUALIFIED`** | `kQualified` (was `kSlower`) |
| `mistral-small-4-119b-exl3-4.03bpw` | 5/5 | `true` | 8 | 1 (`8k_c1_prefill`) | 0 | 0 | **`QUALIFIED`** | `kQualified` (was `kSlower`) |

---

## 0. `mistral-small-4-119b-exl3-2.03bpw` — **`QUALIFIED`** (`n=5/5`, `spark`, `t2d-m4-203-abba-n5-r2` @ `92640f53`)

- **Binary:** `/tmp/llmp-main/92640f53/llmp-runtime` (`sha256: 50aba56bea31a4e4b5373709f61dce1722daceff803c8876c90d4b1dbff2b932`)
- **Job:** `spark` (`spark-c4e2`), `t2d-m4-203-abba-n5-r2` (ticket `4656`, `--gpu --timeout 5400`, `done (rc 0)`, log `/home/pmeenan/.local/share/llmp/jobs/t2d-m4-203-abba-n5-r2/log`)

| Cell | Phase | Metric | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 v1.6.6 (mean ± std) | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 2284.84 ± 8.15 | 2277.18 ± 11.93 | **1.0034×** | [0.9946, 1.0122] | 0.9966× | 0.0157 | `parity` |
| `8k_c1_decode` | decode | throughput | 57.30 ± 0.23 | 53.77 ± 0.13 | **1.0656×** | [1.0617, 1.0695] | 1.0626× | 0.0079 | `faster` |
| `8k_c1_wall` | wall | latency | 5.80 ± 0.02 | 5.96 ± 0.02 | **1.0271×** | [1.0204, 1.0339] | 1.0220× | 0.0117 | `faster` |
| `1k_c1_decode` | decode | throughput | 64.22 ± 0.10 | 57.46 ± 0.16 | **1.1177×** | [1.1138, 1.1215] | 1.1147× | 0.0079 | `faster` |
| `1k_c1_wall` | wall | latency | 2.63 ± 0.00 | 2.73 ± 0.00 | **1.0361×** | [1.0327, 1.0396] | 1.0335× | 0.0068 | `faster` |
| `1k_c2_decode` | decode | throughput | 89.91 ± 0.14 | 87.96 ± 0.31 | **1.0222×** | [1.0192, 1.0251] | 1.0199× | 0.0058 | `faster` |
| `1k_c2_wall` | wall | latency | 3.90 ± 0.01 | 3.91 ± 0.01 | **1.0035×** | [0.9998, 1.0073] | 1.0007× | 0.0076 | `parity` |
| `1k_c4_decode` | decode | throughput | 126.62 ± 0.30 | 124.64 ± 0.23 | **1.0159×** | [1.0110, 1.0209] | 1.0121× | 0.0099 | `faster` |
| `1k_c4_wall` | wall | latency | 5.89 ± 0.01 | 6.11 ± 0.01 | **1.0368×** | [1.0317, 1.0419] | 1.0329× | 0.0114 | `faster` |

---

## 1. `mistral-small-4-119b-exl3-3.03bpw` — **`QUALIFIED`** (`n=5/5`)

| Cell | Phase | Metric | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 v1.6.6 (mean ± std) | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 2163.33 ± 3.67 | 2153.67 ± 5.43 | **1.0045×** | [1.0029, 1.0061] | 1.0033× | 0.0033 | `faster` |
| `8k_c1_decode` | decode | throughput | 48.19 ± 0.15 | 44.05 ± 0.07 | **1.0938×** | [1.0900, 1.0977] | 1.0909× | 0.0084 | `faster` |
| `8k_c1_wall` | wall | latency | 6.42 ± 0.01 | 6.69 ± 0.01 | **1.0412×** | [1.0394, 1.0429] | 1.0398× | 0.0034 | `faster` |
| `1k_c1_decode` | decode | throughput | 52.79 ± 0.06 | 46.61 ± 0.05 | **1.1326×** | [1.1313, 1.1340] | 1.1316× | 0.0025 | `faster` |
| `1k_c1_wall` | wall | latency | 3.10 ± 0.00 | 3.29 ± 0.01 | **1.0607×** | [1.0586, 1.0628] | 1.0591× | 0.0047 | `faster` |
| `1k_c2_decode` | decode | throughput | 72.74 ± 0.11 | 69.69 ± 0.28 | **1.0437×** | [1.0392, 1.0483] | 1.0403× | 0.0087 | `faster` |
| `1k_c2_wall` | wall | latency | 4.62 ± 0.01 | 4.75 ± 0.02 | **1.0282×** | [1.0247, 1.0317] | 1.0255× | 0.0071 | `faster` |
| `1k_c4_decode` | decode | throughput | 98.24 ± 0.32 | 97.62 ± 1.16 | **1.0064×** | [0.9909, 1.0221] | 0.9945× | 0.0291 | `parity` |
| `1k_c4_wall` | wall | latency | 7.16 ± 0.02 | 7.39 ± 0.06 | **1.0319×** | [1.0210, 1.0429] | 1.0235× | 0.0202 | `faster` |

---

## 2. `mistral-small-4-119b-exl3-4.03bpw` — **`QUALIFIED`** (`n=5/5`)

| Cell | Phase | Metric | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 v1.6.6 (mean ± std) | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 2094.40 ± 3.76 | 2083.49 ± 24.34 | **1.0053×** | [0.9913, 1.0195] | 0.9945× | 0.0271 | `parity` |
| `8k_c1_decode` | decode | throughput | 44.49 ± 0.15 | 41.65 ± 0.08 | **1.0681×** | [1.0627, 1.0736] | 1.0640× | 0.0115 | `faster` |
| `8k_c1_wall` | wall | latency | 6.77 ± 0.01 | 6.98 ± 0.05 | **1.0318×** | [1.0234, 1.0403] | 1.0253× | 0.0177 | `faster` |
| `1k_c1_decode` | decode | throughput | 48.50 ± 0.08 | 43.86 ± 0.08 | **1.1058×** | [1.1013, 1.1103] | 1.1024× | 0.0090 | `faster` |
| `1k_c1_wall` | wall | latency | 3.34 ± 0.01 | 3.48 ± 0.01 | **1.0426×** | [1.0379, 1.0472] | 1.0390× | 0.0090 | `faster` |
| `1k_c2_decode` | decode | throughput | 66.46 ± 0.11 | 63.75 ± 0.24 | **1.0426×** | [1.0363, 1.0490] | 1.0378× | 0.0122 | `faster` |
| `1k_c2_wall` | wall | latency | 5.00 ± 0.01 | 5.15 ± 0.02 | **1.0299×** | [1.0245, 1.0354] | 1.0257× | 0.0102 | `faster` |
| `1k_c4_decode` | decode | throughput | 88.70 ± 0.43 | 86.60 ± 1.42 | **1.0243×** | [1.0055, 1.0435] | 1.0098× | 0.0424 | `faster` |
| `1k_c4_wall` | wall | latency | 7.80 ± 0.02 | 8.20 ± 0.14 | **1.0505×** | [1.0295, 1.0720] | 1.0343× | 0.0445 | `faster` |
