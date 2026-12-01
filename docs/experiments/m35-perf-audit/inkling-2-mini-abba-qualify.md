<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `inkling-2-mini`

- **Date:** 2026-11-29
- **Commit:** `33d7ea1a` (`[M3.5] Add 1-step-ahead pipelined conditional CUDA-graph decode`)
- **Runtime SHA-256:** `7272c16217954a0c08a3e51713cab65c360f5730c48aa6a9d4a2e2db6ffa3b1b`
- **Prompt IDs SHA-256:** `4d9961f06e3291ef82c547551317e7337a8885a4e57f3a72692db8ca9d19b0ca`
- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `33d7ea1a-ink-abba4` (`--gpu` exclusive, `n=4` `dual` ABBA vs `vllm-ink` (`llmp-vllm-ink-reference:20261120`), `--equiv-bound 0.01`, `repeats=1`, `gen=128`, `gen_long=256`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Model:** `18.92 GB` weights (`18.80 GiB` stored: `2.32 GB` shared, `15.67 GB` experts, `E=128`, `top_k=8`, `2.67B` active params, `192.0 KiB/tok` KV `f16` across `48` layers)
- **Verdict:** **`QUALIFIED`** (`5/5` required cells passed: `4 faster`, `1 parity`; wall cells: `1 faster`, `1 parity`, `1 unresolved` with `ci_high=1.0014 >= 1.000`, `0 slower`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `vllm-ink` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | yes | `3104.96 ± 8.43` | `2827.74 ± 20.64` | **`1.0981×`** | `[1.0884, 1.1078]` | `0.0130` | `faster` |
| `decode_8k` | decode | yes | `35.70 ± 0.21` | `35.38 ± 0.60` | **`1.0091×`** | `[0.9842, 1.0345]` | `0.0355` | `parity` |
| `c1_decode` | decode | yes | `36.67 ± 0.28` | `36.43 ± 0.29` | **`1.0068×`** | `[1.0031, 1.0105]` | `0.0054` | `faster` |
| `c2_decode` | decode | yes | `57.36 ± 0.10` | `54.98 ± 0.35` | **`1.0434×`** | `[1.0357, 1.0512]` | `0.0118` | `faster` |
| `c4_decode` | decode | yes | `83.21 ± 0.62` | `81.84 ± 0.32` | **`1.0167×`** | `[1.0059, 1.0276]` | `0.0145` | `faster` |
| `c1_wall_tok_s` | wall | no | `33.21 ± 0.22` | `33.17 ± 0.26` | **`1.0012×`** | `[0.9971, 1.0053]` | `0.0057` | `parity` |
| `c2_wall_tok_s` | wall | no | `49.07 ± 0.07` | `48.03 ± 0.29` | **`1.0217×`** | `[1.0154, 1.0280]` | `0.0083` | `faster` |
| `c4_wall_tok_s` | wall | no | `66.71 ± 0.46` | `67.20 ± 0.16` | **`0.9926×`** | `[0.9840, 1.0014]` | `0.0111` | `unresolved` |

## Cumulative Block Convergence

- Block 1/4: `prefill_8k=1.0968×`, `decode_8k=1.0005×`, `c1=1.0034×`, `c2=1.0379×`, `c4=1.0109×`
- Block 2/4: `prefill_8k=1.0955×`, `decode_8k=0.9986×`, `c1=1.0054×`, `c2=1.0401×`, `c4=1.0149×`
- Block 3/4: `prefill_8k=1.0993×`, `decode_8k=1.0096×`, `c1=1.0061×`, `c2=1.0433×`, `c4=1.0138×`
- Block 4/4 (`QUALIFIED`): `prefill_8k=1.0981×`, `decode_8k=1.0091×`, `c1=1.0068×`, `c2=1.0434×`, `c4=1.0167×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained, 400 TFLOPS FP4)

| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_8k` | `llmp` | `18.6 TFLOPS` | `4.7% FP4` | `73%` | `2465 MHz` | `46.5 W` | `68°C` |
| `prefill_8k` | `ref` | `17.0 TFLOPS` | `4.2% FP4` | `90%` | `2474 MHz` | `47.9 W` | `70°C` |
| `decode_8k` | `llmp` | `133.4 GB/s` | `55.1% sust (48.9% pk)` | `95%` | `2483 MHz` | `45.8 W` | `68°C` |
| `decode_8k` | `ref` | `132.3 GB/s` | `54.7% sust (48.4% pk)` | `96%` | `2488 MHz` | `44.1 W` | `69°C` |
| `c1_decode` | `llmp` | `128.5 GB/s` | `53.1% sust (47.1% pk)` | `95%` | `2485 MHz` | `41.9 W` | `68°C` |
| `c1_decode` | `ref` | `127.7 GB/s` | `52.8% sust (46.8% pk)` | `96%` | `2493 MHz` | `39.1 W` | `67°C` |
| `c2_decode` | `llmp` | `132.7 GB/s` | `54.8% sust (48.6% pk)` | `95%` | `2494 MHz` | `44.8 W` | `68°C` |
| `c2_decode` | `ref` | `127.2 GB/s` | `52.6% sust (46.6% pk)` | `96%` | `2493 MHz` | `40.1 W` | `68°C` |
| `c4_decode` | `llmp` | `139.4 GB/s` | `57.6% sust (51.1% pk)` | `95%` | `2489 MHz` | `48.9 W` | `69°C` |
| `c4_decode` | `ref` | `137.1 GB/s` | `56.7% sust (50.2% pk)` | `96%` | `2492 MHz` | `41.9 W` | `68°C` |
