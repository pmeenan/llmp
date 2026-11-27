<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2M D-142 Qualification — `gemma-4-31b-it-exl3-2.00bpw` & `gemma-4-31b-it-exl3-3.00bpw-mcg`

## Provenance

- **Host:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`)
- **Job:** `t1-g4-exl3-a4004083-r2` (`--gpu` exclusive, ticket `4552`, `rc 0`, `n=4` interleaved ABBA, `--equiv-bound 0.01`, `--ignore-eos`, cache drop before every arm)
- **Runtime:** `llmp-runtime` built from `main` `a4004083` (Track 2M 3-stage `D=512 GQA=8` `cp.async` + 1-warp `D=256 GQA=2` Split-K), `sha256: d0ec59b2cbc90287cc801df491cd9ed66c9862f9fc191e84fccab1a50d8597ec`
- **Comparator:** `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103`)

## 1. `gemma-4-31b-it-exl3-2.00bpw` — **`QUALIFIED`** (`9/9 faster`, `0 slower`)

- **Artifact:** `d1d8b9d52f1b2b7cacbec2dabf9c0a7ccd874a22eb9db1d6a96af9e740b8e640`
- **Checkpoint:** `turboderp/gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea`
- **Controls:** `blocks=4/4`, `greedy_ok=true`

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 962.71 ± 10.28 | 369.00 ± 23.83 | **2.6130×** | [2.3799, 2.8689] | 2.4386× | 0.3516 | `faster` |
| `8k_c1_decode` | decode | throughput | 19.72 ± 0.03 | 19.14 ± 0.04 | **1.0304×** | [1.0274, 1.0333] | 1.0282× | 0.0045 | `faster` |
| `8k_c1_wall` | wall | latency | 14.95 ± 0.09 | 28.91 ± 1.49 | **1.9319×** | [1.7922, 2.0825] | 1.8276× | 0.2047 | `faster` |
| `1k_c1_decode` | decode | throughput | 20.73 ± 0.03 | 19.95 ± 0.14 | **1.0392×** | [1.0291, 1.0494] | 1.0318× | 0.0140 | `faster` |
| `1k_c1_wall` | wall | latency | 8.71 ± 0.01 | 13.29 ± 0.59 | **1.5240×** | [1.4224, 1.6328] | 1.4482× | 0.1601 | `faster` |
| `1k_c2_decode` | decode | throughput | 37.89 ± 0.05 | 34.54 ± 0.20 | **1.0969×** | [1.0865, 1.1074] | 1.0892× | 0.0145 | `faster` |
| `1k_c2_wall` | wall | latency | 10.49 ± 0.01 | 16.18 ± 0.15 | **1.5418×** | [1.5181, 1.5658] | 1.5242× | 0.0325 | `faster` |
| `1k_c4_decode` | decode | throughput | 66.06 ± 0.22 | 58.79 ± 0.50 | **1.1237×** | [1.1086, 1.1390] | 1.1125× | 0.0221 | `faster` |
| `1k_c4_wall` | wall | latency | 13.47 ± 0.03 | 15.77 ± 0.16 | **1.1705×** | [1.1538, 1.1874] | 1.1581× | 0.0253 | `faster` |

## 2. `gemma-4-31b-it-exl3-3.00bpw-mcg` — **`QUALIFIED`** (`9/9 faster`, `0 slower`)

- **Artifact:** `08e9bc6dd4e6101f159e2d0a27900edddabfefe9a50007b354f891afc2a9756c`
- **Checkpoint:** `turboderp/gemma-4-31b-it-exl3@d27c062bce9ded8a4468524d987826a048c98a91`
- **Controls:** `blocks=4/4`, `greedy_ok=true`

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 957.81 ± 2.06 | 362.12 ± 7.30 | **2.6454×** | [2.5695, 2.7235] | 2.5891× | 0.1039 | `faster` |
| `8k_c1_decode` | decode | throughput | 15.41 ± 0.04 | 15.14 ± 0.07 | **1.0182×** | [1.0070, 1.0296] | 1.0099× | 0.0157 | `faster` |
| `8k_c1_wall` | wall | latency | 16.79 ± 0.02 | 31.02 ± 0.48 | **1.8470×** | [1.8015, 1.8937] | 1.8132× | 0.0624 | `faster` |
| `1k_c1_decode` | decode | throughput | 16.20 ± 0.04 | 15.76 ± 0.07 | **1.0282×** | [1.0207, 1.0357] | 1.0227× | 0.0105 | `faster` |
| `1k_c1_wall` | wall | latency | 10.49 ± 0.02 | 14.88 ± 0.09 | **1.4177×** | [1.4016, 1.4339] | 1.4058× | 0.0248 | `faster` |
| `1k_c2_decode` | decode | throughput | 30.09 ± 0.04 | 29.76 ± 0.17 | **1.0111×** | [1.0027, 1.0196] | 1.0048× | 0.0108 | `faster` |
| `1k_c2_wall` | wall | latency | 12.33 ± 0.02 | 17.22 ± 0.06 | **1.3972×** | [1.3887, 1.4057] | 1.3909× | 0.0113 | `faster` |
| `1k_c4_decode` | decode | throughput | 53.67 ± 0.02 | 52.71 ± 0.56 | **1.0183×** | [1.0012, 1.0356] | 1.0057× | 0.0239 | `faster` |
| `1k_c4_wall` | wall | latency | 15.31 ± 0.03 | 16.64 ± 0.11 | **1.0868×** | [1.0744, 1.0993] | 1.0776× | 0.0179 | `faster` |
