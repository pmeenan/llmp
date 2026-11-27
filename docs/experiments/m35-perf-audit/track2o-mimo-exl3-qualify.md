<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2O D-142 Qualification — `mimo-v2.6-flash-rl-exl3` (QUALIFIED) & `gpt-oss-120b-exl3` (8/9 faster)

## Provenance

- **Host:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`)
- **Job:** `t1-moe-exl3-c6502f19-2` (`--gpu` exclusive, `rc 0`, `n=4` interleaved ABBA, `--equiv-bound 0.01`, `--ignore-eos`, cache drop before every arm)
- **Runtime:** `llmp-runtime` built from `main` `c6502f19` (Track 2O EXL3 MoE Coop GB10 `PickWide`, `L2::evict_first`, barrier cleanup), `sha256: bcaba8b29935045afa282415805e2963c0f82ce68b6fb3600c3d120aed5e019a`
- **Comparator:** `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103@31246ea7c9a8`)

## 1. `mimo-v2.6-flash-rl-exl3` — **`QUALIFIED`** (`9/9 faster`, `0 slower`)

- **Artifact:** `24ee7041...`
- **Controls:** `blocks=4/4`, `greedy_ok=true`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `1053.60..1065.70` | `877.54..885.53` | **1.2004×** `[1.1876, 1.2135]` | 1.1909× | 0.0192 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `31.24..31.45` | `29.78..30.07` | **1.0456×** `[1.0383, 1.0529]` | 1.0402× | 0.0110 | `faster` |
| `8k_c1_wall` (s) | wall | `11.75..11.83` | `13.48..13.57` | **1.1473×** `[1.1367, 1.1579]` | 1.1394× | 0.0161 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `32.33..32.49` | `30.52..31.02` | **1.0504×** `[1.0354, 1.0656]` | 1.0393× | 0.0198 | `faster` |
| `1k_c1_wall` (s) | wall | `5.23..5.26` | `5.79..5.87` | **1.1092×** `[1.0964, 1.1221]` | 1.0997× | 0.0176 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `45.12..45.45` | `42.61..42.96` | **1.0595×** `[1.0564, 1.0626]` | 1.0572× | 0.0044 | `faster` |
| `1k_c2_wall` (s) | wall | `8.19..8.23` | `9.07..9.12` | **1.1083×** `[1.1057, 1.1108]` | 1.1064× | 0.0039 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `59.47..59.69` | `57.76..58.56` | **1.0226×** `[1.0147, 1.0306]` | 1.0168× | 0.0113 | `faster` |
| `1k_c4_wall` (s) | wall | `13.72..13.74` | `15.42..15.66` | **1.1324×** `[1.1205, 1.1443]` | 1.1236× | 0.0180 | `faster` |

## 2. `gpt-oss-120b-exl3` — `NOT_QUALIFIED` (`8/9 faster`, only `1k_c4_decode` `0.9831×` open)

- **Artifact:** `9395a084...`
- **Controls:** `blocks=4/4`, `greedy_ok=true`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `2383.12..2404.95` | `1538.60..1544.50` | **1.5535×** `[1.5404, 1.5667]` | 1.5438× | 0.0201 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `54.75..55.12` | `54.34..54.51` | **1.0081×** `[1.0043, 1.0120]` | 1.0053× | 0.0051 | `faster` |
| `8k_c1_wall` (s) | wall | `5.72..5.76` | `7.64..7.66` | **1.3334×** `[1.3252, 1.3416]` | 1.3274× | 0.0120 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `59.70..60.54` | `58.03..58.15` | **1.0326×** `[1.0215, 1.0438]` | 1.0244× | 0.0146 | `faster` |
| `1k_c1_wall` (s) | wall | `2.72..2.73` | `3.39..3.40` | **1.2462×** `[1.2438, 1.2485]` | 1.2444× | 0.0033 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `77.67..78.03` | `77.20..77.72` | **1.0043×** `[1.0018, 1.0067]` | 1.0024× | 0.0036 | `faster` |
| `1k_c2_wall` (s) | wall | `4.41..4.42` | `5.61..5.63` | **1.2719×** `[1.2701, 1.2738]` | 1.2706× | 0.0023 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `98.41..98.77` | `99.72..100.74` | `0.9831×` `[0.9770, 0.9891]` | 0.9786× | 0.0089 | `slower` |
| `1k_c4_wall` (s) | wall | `7.46..7.49` | `9.71..9.78` | **1.3034×** `[1.2966, 1.3102]` | 1.2984× | 0.0088 | `faster` |
