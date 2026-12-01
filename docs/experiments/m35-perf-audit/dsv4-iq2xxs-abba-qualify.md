<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731`

- **Date:** 2026-11-29
- **Commit:** `46d1fdac` (`[M3.5] Track2BW-Ds4Iq2Xxs-RoutedGluVecQ-And-Iq2XxsR2Restore`)
- **Host:** `spark` (`spark-c4e2`, NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `46d1fdac-ds4-iq2xxs-abba4-r2` (`--gpu` exclusive, `n=4` `swap` ABBA vs `llama.cpp v1.0.0`, `--equiv-bound 0.01`, `--ignore-eos`, `--ref-context 36864`, `--depths 8192 --cells 1,2,4`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Artifact:** `a04551ce44d609fe577a8c1c7472cfc016b5e6251fd5be8b1a2b9bf7aa6b4935` (`80.77 GiB` stored, `86.71 GB` weights: `7.73 GB` shared, `77.91 GB` experts, `E=256`, `top_k=6`, `13.27B` active params, `86.0 KiB/tok` KV `f16` across `43` layers)
- **Verdict:** **`QUALIFIED`** (`7 faster`, `1 parity`, `0 slower`, `0 unresolved`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | yes | `985.46 ± 3.11` | `460.30 ± 2.20` | **`2.1409×`** | `[2.1299, 2.1519]` | `0.0125` | `faster` |
| `decode_8k` | decode | yes | `20.58 ± 0.18` | `18.35 ± 0.13` | **`1.1211×`** | `[1.1103, 1.1320]` | `0.0143` | `faster` |
| `c1_decode` | decode | yes | `20.20 ± 0.14` | `18.45 ± 0.15` | **`1.0949×`** | `[1.0804, 1.1096]` | `0.0199` | `faster` |
| `c2_decode` | decode | yes | `32.82 ± 0.14` | `31.64 ± 0.42` | **`1.0375×`** | `[1.0184, 1.0569]` | `0.0257` | `faster` |
| `c4_decode` | decode | yes | `49.52 ± 0.50` | `48.69 ± 0.92` | **`1.0172×`** | `[0.9820, 1.0537]` | `0.0513` | `parity` |
| `c1_wall_tok_s` | wall | no | `16.21 ± 0.07` | `14.01 ± 0.08` | **`1.1571×`** | `[1.1442, 1.1701]` | `0.0154` | `faster` |
| `c2_wall_tok_s` | wall | no | `23.54 ± 0.11` | `20.48 ± 0.13` | **`1.1491×`** | `[1.1416, 1.1566]` | `0.0112` | `faster` |
| `c4_wall_tok_s` | wall | no | `30.94 ± 0.25` | `26.40 ± 0.22` | **`1.1721×`** | `[1.1472, 1.1975]` | `0.0374` | `faster` |

## Cumulative Block Convergence

- Block 1/4: `prefill_8k=2.1351×`, `decode_8k=1.1236×`, `c1=1.0920×`, `c2=1.0380×`, `c4=1.0045×`
- Block 2/4: `prefill_8k=2.1409×`, `decode_8k=1.1172×`, `c1=1.0876×`, `c2=1.0292×`, `c4=1.0002×`
- Block 3/4: `prefill_8k=2.1388×`, `decode_8k=1.1199×`, `c1=1.0928×`, `c2=1.0346×`, `c4=1.0156×`
- Block 4/4 (`QUALIFIED`): `prefill_8k=2.1409×`, `decode_8k=1.1211×`, `c1=1.0949×`, `c2=1.0375×`, `c4=1.0172×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained, 100 TFLOPS BF16)

| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_8k` | `llmp` | `26.5 TFLOPS` | `26.5% BF16` | `93%` | `2429 MHz` | `79.2 W` | `75°C` |
| `prefill_8k` | `ref` | `12.4 TFLOPS` | `12.4% BF16` | `95%` | `2451 MHz` | `73.2 W` | `76°C` |
| `decode_8k` | `llmp` | `196.9 GB/s` | `81.4% sust (72.1% pk)` | `95%` | `2444 MHz` | `67.7 W` | `74°C` |
| `decode_8k` | `ref` | `175.7 GB/s` | `72.6% sust (64.3% pk)` | `95%` | `2449 MHz` | `66.4 W` | `77°C` |
| `c1_decode` | `llmp` | `193.4 GB/s` | `79.9% sust (70.8% pk)` | `95%` | `2460 MHz` | `59.1 W` | `72°C` |
| `c1_decode` | `ref` | `176.6 GB/s` | `73.0% sust (64.7% pk)` | `94%` | `2459 MHz` | `56.6 W` | `74°C` |
| `c2_decode` | `llmp` | `186.5 GB/s` | `77.1% sust (68.3% pk)` | `94%` | `2453 MHz` | `63.1 W` | `73°C` |
| `c2_decode` | `ref` | `179.8 GB/s` | `74.3% sust (65.8% pk)` | `94%` | `2457 MHz` | `58.0 W` | `74°C` |
| `c4_decode` | `llmp` | `183.6 GB/s` | `75.9% sust (67.2% pk)` | `95%` | `2448 MHz` | `70.3 W` | `74°C` |
| `c4_decode` | `ref` | `180.5 GB/s` | `74.6% sust (66.1% pk)` | `94%` | `2452 MHz` | `63.5 W` | `76°C` |
