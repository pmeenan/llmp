<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `nemotron-3.5-bolt-74b-a9b-24gb`

- **Date:** 2026-11-29
- **Commit:** `992159a7` (`[M3.5] Track 2CV fix: allow 1..kMaxLanes in GgmlBackend::Create`)
- **Runtime SHA-256:** `196ed91e6cc95ea9124bb52a22652d00054c8c18f4a1f195ab3baa58b6181eeb`
- **Prompt IDs SHA-256:** `df9b089c5b0b2dfef23f35515f1214d75ec3375a47b8418554a625cf0cfbd1a1`
- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `992159a7-bolt74b-abba5` (`--gpu` exclusive, `n=5` `swap` ABBA vs `vLLM v0.33.0`, `--equiv-bound 0.01`, `repeats=1`, `gen=128`, `gen_long=256`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Model:** `22.40 GB` weights (`22.46 GiB` stored: `4.27 GB` shared, `17.05 GB` experts, `E=496`, `top_k=9`, `8.56B` active params, `8.0 KiB/tok` KV `f16` across `8` KV layers)
- **Verdict:** **`QUALIFIED`** (`5/5` required cells passed: `4 faster`, `1 parity`; wall cells: `2 faster`, `1 unresolved` with `ci_high=1.0214 >= 1.000`, `0 slower`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | yes | `2185.38 ± 16.89` | `2004.85 ± 6.72` | **`1.0900×`** | `[1.0799, 1.1002]` | `0.0219` | `faster` |
| `decode_8k` | decode | yes | `42.21 ± 1.56` | `35.09 ± 0.22` | **`1.2023×`** | `[1.1702, 1.2353]` | `0.0738` | `faster` |
| `c1_decode` | decode | yes | `42.04 ± 0.27` | `35.18 ± 0.12` | **`1.1948×`** | `[1.1840, 1.2057]` | `0.0236` | `faster` |
| `c2_decode` | decode | yes | `72.48 ± 2.24` | `64.04 ± 0.26` | **`1.1314×`** | `[1.1084, 1.1548]` | `0.0464` | `faster` |
| `c4_decode` | decode | yes | `105.98 ± 1.37` | `105.44 ± 3.73` | **`1.0057×`** | `[0.9854, 1.0263]` | `0.0350` | `parity` |
| `c1_wall_tok_s` | wall | no | `34.48 ± 0.19` | `30.77 ± 0.10` | **`1.1206×`** | `[1.1121, 1.1292]` | `0.0185` | `faster` |
| `c2_wall_tok_s` | wall | no | `54.48 ± 0.32` | `51.41 ± 0.19` | **`1.0596×`** | `[1.0563, 1.0630]` | `0.0069` | `faster` |
| `c4_wall_tok_s` | wall | no | `74.84 ± 0.73` | `74.64 ± 1.93` | **`1.0031×`** | `[0.9850, 1.0214]` | `0.0318` | `unresolved` |

## Cumulative Block Convergence

- Block 1/5: `prefill_8k=1.0982×`, `decode_8k=1.2397×`, `c1=1.2081×`, `c2=1.1647×`, `c4=0.9892×`
- Block 2/5: `prefill_8k=1.0872×`, `decode_8k=1.2022×`, `c1=1.1962×`, `c2=1.1412×`, `c4=1.0018×`
- Block 3/5: `prefill_8k=1.0886×`, `decode_8k=1.2009×`, `c1=1.1960×`, `c2=1.1365×`, `c4=1.0066×`
- Block 4/5 (`QUALIFIED`): `prefill_8k=1.0893×`, `decode_8k=1.2023×`, `c1=1.1960×`, `c2=1.1338×`, `c4=1.0104×`
- Block 5/5 (`QUALIFIED`): `prefill_8k=1.0900×`, `decode_8k=1.2023×`, `c1=1.1948×`, `c2=1.1314×`, `c4=1.0057×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained, 100 TFLOPS BF16)

| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_8k` | `llmp` | `38.6 TFLOPS` | `38.6% BF16` | `91%` | `2462 MHz` | `71.1 W` | `70°C` |
| `prefill_8k` | `ref` | `35.4 TFLOPS` | `35.4% BF16` | `96%` | `2474 MHz` | `84.2 W` | `68°C` |
| `decode_8k` | `llmp` | `196.2 GB/s` | `81.1% sust (71.9% pk)` | `95%` | `2472 MHz` | `66.7 W` | `70°C` |
| `decode_8k` | `ref` | `163.0 GB/s` | `67.4% sust (59.7% pk)` | `96%` | `2480 MHz` | `67.7 W` | `67°C` |
| `c1_decode` | `llmp` | `192.9 GB/s` | `79.7% sust (70.7% pk)` | `94%` | `2475 MHz` | `62.6 W` | `71°C` |
| `c1_decode` | `ref` | `161.5 GB/s` | `66.7% sust (59.1% pk)` | `96%` | `2484 MHz` | `59.1 W` | `66°C` |
| `c2_decode` | `llmp` | `177.6 GB/s` | `73.4% sust (65.1% pk)` | `94%` | `2471 MHz` | `67.0 W` | `72°C` |
| `c2_decode` | `ref` | `156.9 GB/s` | `64.9% sust (57.5% pk)` | `96%` | `2474 MHz` | `66.4 W` | `67°C` |
| `c4_decode` | `llmp` | `146.0 GB/s` | `60.3% sust (53.5% pk)` | `95%` | `2465 MHz` | `72.1 W` | `73°C` |
| `c4_decode` | `ref` | `145.3 GB/s` | `60.0% sust (53.2% pk)` | `95%` | `2470 MHz` | `70.1 W` | `69°C` |
