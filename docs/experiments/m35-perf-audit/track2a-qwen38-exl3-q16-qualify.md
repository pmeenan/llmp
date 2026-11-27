<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2A: Qwen3.8-27B EXL3 4.0/3.0 bpw D-142 Qualification (`70084ce6`, GDN `q16_0`)

Date: 2026-11-26  
Host: `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate binary: `main` `70084ce6` (`Track2A-GDN-Q16_0`, per-column block-scaled INT16 GDN recurrent state) `cross` AArch64 `/tmp/llmp-main/70084ce6/llmp-runtime` (`sha256: d3097009051e692be34e157e27705e4af7eccc886e41fdcd3ca22ae9142f86e9`)  
Reference: `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103`, `Cache(max_num_tokens=40960)`, `max_batch_size=4`, 1 warmup + 1 measured)  
Job: `t2a-qwen38-exl3-abba` (ticket `4526`, `--gpu --timeout 5400`, `rc 0`, 42.6 min, log `/home/pmeenan/.local/share/llmp/jobs/t2a-qwen38-exl3-abba/log`)

## Protocol & Controls (D-142 as amended 2026-11-26)

- **Interleaved ABBA:** `n=4` blocks (`A->B` on blocks `0,2`; `B->A` on blocks `1,3`), `sudo -n /usr/local/sbin/llmp-drop-caches` before every arm (`A` and `B`), `--ignore-eos` on native.
- **Gate evaluation:** `tools/parity_gate.py --equiv-bound 0.01` (`ci_high >= 1.0000×` and 95% one-sided lower bound `>= 0.9900×` passes as `parity`; any reproducible loss `ci_high < 1.0000×` fails as `slower`).
- **Controls:** `greedy_ok=true` on 4/4 blocks (C1/C2/C4) for both models.

## Summary Verdict

| Model | Blocks | `greedy_ok` | `faster` | `parity` | `slower` | `unresolved` | D-142 Verdict (`--equiv-bound 0.01`) | `approvals.cc` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `qwen3.8-27b-exl3-4.0bpw` | 4/4 | `true` | 7 | 2 (`8k_c1_decode`, `1k_c4_decode`) | 0 | 0 | **`QUALIFIED`** | `kQualified` (was `kSlower`) |
| `qwen3.8-27b-exl3-3.0bpw` | 4/4 | `true` | 8 | 0 | 1 (`1k_c4_decode`) | 0 | `NOT_QUALIFIED` | `kSlower` (unchanged; `1k_c4_decode` `0.9473× → 0.9886×`) |

---

## 1. `qwen3.8-27b-exl3-4.0bpw` — **`QUALIFIED`** (`n=4/4`, `greedy_ok=true`)

- **Artifact:** `132ed6a07837672c1f415cbf64cb3c155f801afcbcc2cad7fbeb0f15cdf04b55`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095`

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 1206.25 ± 5.07 | 1013.01 ± 1.61 | **1.1908×** | [1.1833, 1.1983] | 1.1852× | 0.0110 | `faster` |
| `8k_c1_decode` | decode | throughput | 15.38 ± 0.04 | 15.39 ± 0.01 | **0.9989×** | [0.9938, 1.0040] | 0.9951× | 0.0062 | `parity` |
| `8k_c1_wall` | wall | latency | 15.05 ± 0.01 | 16.34 ± 0.02 | **1.0855×** | [1.0834, 1.0875] | 1.0840× | 0.0028 | `faster` |
| `1k_c1_decode` | decode | throughput | 16.12 ± 0.06 | 15.86 ± 0.02 | **1.0160×** | [1.0101, 1.0219] | 1.0116× | 0.0089 | `faster` |
| `1k_c1_wall` | wall | latency | 9.14 ± 0.01 | 9.54 ± 0.02 | **1.0441×** | [1.0405, 1.0477] | 1.0414× | 0.0053 | `faster` |
| `1k_c2_decode` | decode | throughput | 30.50 ± 0.03 | 29.79 ± 0.04 | **1.0240×** | [1.0203, 1.0278] | 1.0213× | 0.0056 | `faster` |
| `1k_c2_wall` | wall | latency | 10.42 ± 0.01 | 11.54 ± 0.02 | **1.1077×** | [1.1026, 1.1129] | 1.1039× | 0.0077 | `faster` |
| `1k_c4_decode` | decode | throughput | 58.87 ± 0.04 | 59.04 ± 0.36 | **0.9971×** | [0.9877, 1.0065] | 0.9901× | 0.0132 | `parity` |
| `1k_c4_wall` | wall | latency | 12.60 ± 0.01 | 14.57 ± 0.07 | **1.1562×** | [1.1460, 1.1665] | 1.1487× | 0.0138 | `faster` |

---

## 2. `qwen3.8-27b-exl3-3.0bpw` — `NOT_QUALIFIED` (`8/9 faster`, `1 slower`, `n=4/4`, `greedy_ok=true`)

- **Artifact:** `1eb70d532733d9bdd1f5f36ba9ff2a7023b1302b4ca907a2fc9095f307cceab8`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/turboderp/Qwen3.8-27B-exl3@86b95530`

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 1212.90 ± 5.35 | 1018.26 ± 2.20 | **1.1911×** | [1.1827, 1.1997] | 1.1849× | 0.0119 | `faster` |
| `8k_c1_decode` | decode | throughput | 19.11 ± 0.03 | 16.98 ± 0.01 | **1.1251×** | [1.1219, 1.1283] | 1.1227× | 0.0050 | `faster` |
| `8k_c1_wall` | wall | latency | 13.40 ± 0.03 | 15.52 ± 0.02 | **1.1584×** | [1.1538, 1.1630] | 1.1550× | 0.0070 | `faster` |
| `1k_c1_decode` | decode | throughput | 20.20 ± 0.04 | 17.56 ± 0.02 | **1.1501×** | [1.1468, 1.1534] | 1.1477× | 0.0048 | `faster` |
| `1k_c1_wall` | wall | latency | 7.52 ± 0.01 | 8.75 ± 0.01 | **1.1630×** | [1.1608, 1.1652] | 1.1614× | 0.0029 | `faster` |
| `1k_c2_decode` | decode | throughput | 38.04 ± 0.07 | 34.09 ± 0.03 | **1.1158×** | [1.1131, 1.1185] | 1.1138× | 0.0040 | `faster` |
| `1k_c2_wall` | wall | latency | 8.76 ± 0.01 | 10.43 ± 0.01 | **1.1906×** | [1.1876, 1.1937] | 1.1884× | 0.0036 | `faster` |
| `1k_c4_decode` | decode | throughput | 72.64 ± 0.10 | 73.47 ± 0.14 | `0.9886×` | [0.9858, 0.9915] | 0.9866× | 0.0041 | `slower` |
| `1k_c4_wall` | wall | latency | 10.94 ± 0.00 | 12.81 ± 0.04 | **1.1702×** | [1.1641, 1.1764] | 1.1657× | 0.0083 | `faster` |

`1k_c4_decode` improved by **+4.36%** (`0.9473× → 0.9886×`), now `0.83 tok/s` (`1.14%`) shy of `1.000×`.
