<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2I/2J D-142 Qualification — `qwen3.8-27b-fp8` & `qwen3.8-27b-exl3-3.0bpw`

## Provenance

- **Host:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`)
- **Runtime:** `llmp-runtime` built from `main` `937a0e15` (Track 2H BF16 Vec256Pdl + Track 2I coalesced `GdnBlockQ16_0` SMEM staging + Track 2J FP8 prefill), `sha256: 30f5b1b550a78f4a9d428f55210caa6a104c536e81d585db0610eaf93ab29a28`
- **Jobs:**
  - `t1-fp8-exl30-937a0e15` (`--gpu` exclusive, ticket `4544`, `rc 0`): `qwen3.8-27b-fp8` (`n=4` dual vs `vLLM v0.33.0`, `--vllm-gpu-util 0.45`, `--equiv-bound 0.01`)
  - `t1-exl30-937a0e15` (`--gpu` exclusive, ticket `4546`, `rc 0`): `qwen3.8-27b-exl3-3.0bpw` (`n=4` interleaved ABBA vs `ExLlamaV3 v1.6.6`, `--equiv-bound 0.01`)

## 1. `qwen3.8-27b-fp8` vs `vLLM v0.33.0` — **`QUALIFIED`** (`8/8 faster`, `0 slower`)

- **Artifact:** `d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744`
- **Checkpoint:** `Qwen/Qwen3.8-27B-FP8@017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- **Controls:** `mode=dual`, `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 2314.95 ± 24.60 | 2301.42 ± 41.10 | **1.0060×** | [1.0049, 1.0070] | 1.0052× | 0.0016 | `faster` |
| `decode_8k` | decode | 8.28 ± 0.02 | 7.75 ± 0.01 | **1.0696×** | [1.0676, 1.0715] | 1.0681× | 0.0026 | `faster` |
| `c1_decode` | decode | 8.41 ± 0.06 | 7.85 ± 0.00 | **1.0706×** | [1.0612, 1.0801] | 1.0637× | 0.0137 | `faster` |
| `c2_decode` | decode | 16.20 ± 0.09 | 15.76 ± 0.01 | **1.0277×** | [1.0214, 1.0340] | 1.0230× | 0.0083 | `faster` |
| `c4_decode` | decode | 31.18 ± 0.09 | 30.58 ± 0.08 | **1.0196×** | [1.0129, 1.0265] | 1.0146× | 0.0102 | `faster` |
| `c1_wall_tok_s` | wall | 8.23 ± 0.05 | 7.69 ± 0.00 | **1.0695×** | [1.0612, 1.0778] | 1.0633× | 0.0113 | `faster` |
| `c2_wall_tok_s` | wall | 15.38 ± 0.08 | 15.03 ± 0.01 | **1.0230×** | [1.0169, 1.0291] | 1.0185× | 0.0085 | `faster` |
| `c4_wall_tok_s` | wall | 28.14 ± 0.04 | 27.82 ± 0.04 | **1.0114×** | [1.0087, 1.0141] | 1.0094× | 0.0041 | `faster` |

## 2. `qwen3.8-27b-exl3-3.0bpw` vs `ExLlamaV3 v1.6.6` — **`QUALIFIED`** (`8/9 faster`, `1k_c4_decode` `parity`)

- **Artifact:** `1eb70d532733d9bdd1f5f36ba9ff2a7023b1302b4ca907a2fc9095f307cceab8`
- **Checkpoint:** `turboderp/Qwen3.8-27B-exl3@86b95530`
- **Controls:** `blocks=4/4`, `greedy_ok=true`, cache drop before every arm

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 1190.70 ± 20.55 | 1013.02 ± 7.85 | **1.1753×** | [1.1429, 1.2086] | 1.1513× | 0.0463 | `faster` |
| `8k_c1_decode` | decode | throughput | 19.41 ± 0.09 | 17.10 ± 0.02 | **1.1352×** | [1.1254, 1.1451] | 1.1280× | 0.0136 | `faster` |
| `8k_c1_wall` | wall | latency | 13.42 ± 0.13 | 15.51 ± 0.07 | **1.1557×** | [1.1391, 1.1726] | 1.1434× | 0.0221 | `faster` |
| `1k_c1_decode` | decode | throughput | 20.36 ± 0.10 | 17.69 ± 0.05 | **1.1509×** | [1.1420, 1.1599] | 1.1443× | 0.0132 | `faster` |
| `1k_c1_wall` | wall | latency | 7.47 ± 0.03 | 8.69 ± 0.03 | **1.1643×** | [1.1563, 1.1723] | 1.1584× | 0.0110 | `faster` |
| `1k_c2_decode` | decode | throughput | 38.64 ± 0.13 | 34.41 ± 0.07 | **1.1228×** | [1.1151, 1.1307] | 1.1171× | 0.0106 | `faster` |
| `1k_c2_wall` | wall | latency | 8.66 ± 0.01 | 10.36 ± 0.03 | **1.1962×** | [1.1901, 1.2024] | 1.1917× | 0.0084 | `faster` |
| `1k_c4_decode` | decode | throughput | 73.81 ± 0.20 | 74.13 ± 0.16 | **0.9958×** | [0.9901, 1.0015] | 0.9916× | 0.0086 | `parity` |
| `1k_c4_wall` | wall | latency | 10.83 ± 0.02 | 12.74 ± 0.04 | **1.1764×** | [1.1685, 1.1843] | 1.1706× | 0.0119 | `faster` |
