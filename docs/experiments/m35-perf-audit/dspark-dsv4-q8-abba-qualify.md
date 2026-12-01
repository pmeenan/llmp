<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `dspark-deepseek-v4-flash-0731-q8_0`

- **Date:** 2026-11-29
- **Commit:** `aba96c61` (`[M3.5] Replace scalar D=512 MQA split-K attention with FP16 MMA kernel`)
- **Runtime SHA-256:** `292e2a44b9ecffcd71c36523e0322b5fc30c4a816674c22fd2cf0672bacdefa3`
- **Host:** `spark` (`spark-c4e2`, NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `aba96c61-dspark-q8-abba4-r2` (`--gpu` exclusive, `n=4` `swap` ABBA vs `llama.cpp v1.0.0 --spec-type draft-dspark --spec-draft-n-max 3`, `--equiv-bound 0.01`, `repeats=1`, `gen=128`, `gen_long=256`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Model:** `101.00 GiB` combined footprint (`96.83 GB` weights: `6.68 GB` shared, `89.77 GB` experts, `E=256`, `top_k=6`, `13.27B` active params, `86.0 KiB/tok` KV `f16` across `43` layers) over target `deepseek-v4-flash-0731-ud-q2_k_xl`
- **Verdict:** **`QUALIFIED`** (`6/6 faster`, `0 parity`, `0 slower`, `0 unresolved`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `c1_decode` | decode | yes | `31.69 ± 0.13` | `27.99 ± 0.29` | **`1.1321×`** | `[1.1157, 1.1488]` | `0.0249` | `faster` |
| `c2_decode` | decode | yes | `44.56 ± 0.40` | `37.73 ± 0.27` | **`1.1810×`** | `[1.1715, 1.1905]` | `0.0139` | `faster` |
| `c4_decode` | decode | yes | `55.51 ± 1.16` | `49.86 ± 2.00` | **`1.1139×`** | `[1.0523, 1.1791]` | `0.0808` | `faster` |
| `c1_wall_tok_s` | wall | no | `22.13 ± 0.05` | `18.37 ± 0.13` | **`1.2050×`** | `[1.1928, 1.2173]` | `0.0184` | `faster` |
| `c2_wall_tok_s` | wall | no | `27.67 ± 0.18` | `22.22 ± 0.09` | **`1.2452×`** | `[1.2398, 1.2506]` | `0.0074` | `faster` |
| `c4_wall_tok_s` | wall | no | `31.48 ± 0.36` | `25.83 ± 0.62` | **`1.2190×`** | `[1.1790, 1.2604]` | `0.0484` | `faster` |

## Cumulative Block Convergence

- Block 1/4: `c1=1.1183×`, `c2=1.1889×`, `c4=1.1612×`, walls `1.1954× / 1.2502× / 1.2449×`
- Block 2/4 (`QUALIFIED`): `c1=1.1251×`, `c2=1.1820×`, `c4=1.1476×`, walls `1.1995× / 1.2465× / 1.2412×`
- Block 3/4 (`QUALIFIED`): `c1=1.1311×`, `c2=1.1819×`, `c4=1.1248×`, walls `1.2042× / 1.2456× / 1.2261×`
- Block 4/4 (`QUALIFIED`): `c1=1.1321×`, `c2=1.1810×`, `c4=1.1139×`, walls `1.2050× / 1.2452× / 1.2190×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained)

| Cell | Engine | Eff. BW | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c1_decode` | `llmp` | `278.7 GB/s` | `115.2% sust (102.1% pk)` | `93%` | `2439 MHz` | `74.6 W` | `78°C` |
| `c1_decode` | `ref` | `246.2 GB/s` | `101.7% sust (90.2% pk)` | `93%` | `2453 MHz` | `64.1 W` | `74°C` |
| `c2_decode` | `llmp` | `242.0 GB/s` | `100.0% sust (88.6% pk)` | `94%` | `2433 MHz` | `77.6 W` | `79°C` |
| `c2_decode` | `ref` | `204.9 GB/s` | `84.7% sust (75.0% pk)` | `93%` | `2449 MHz` | `67.2 W` | `76°C` |
| `c4_decode` | `llmp` | `206.1 GB/s` | `85.2% sust (75.5% pk)` | `93%` | `2430 MHz` | `75.0 W` | `80°C` |
| `c4_decode` | `ref` | `185.1 GB/s` | `76.5% sust (67.8% pk)` | `93%` | `2450 MHz` | `68.6 W` | `78°C` |
