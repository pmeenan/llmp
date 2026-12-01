<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `qwen3.8-27b-mlx`

- **Date:** 2026-11-29
- **Commit:** `22187d14` (`[M3.5] Optimize MLX 4-bit affine prefill kernels and overlap PLE chunk NVMe prefetch`)
- **Host:** `spark` (`spark-c4e2`, NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `22187d14-q27b-mlx-abba4-r4` (`--gpu` exclusive, `n=4` `dual` ABBA vs `TensorFold (llmp-tensorfold:cb2ebf0-m35-reference)`, `--equiv-bound 0.01`, `repeats=1`, `gen=128`, `gen_long=256`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Model:** `15.13 GB` weights (dense, `14.98 GiB` artifact), `25.62B` active params, `64.0 KiB/tok` KV (`f16`, `16` KV layers)
- **Verdict:** **`QUALIFIED`** (`8/8 faster`, `0 parity`, `0 slower`, `0 unresolved`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `TensorFold` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | yes | `1447.04 ± 2.87` | `1433.44 ± 2.05` | **`1.0095×`** | `[1.0046, 1.0144]` | `0.0064` | `faster` |
| `decode_8k` | decode | yes | `14.42 ± 0.02` | `14.14 ± 0.01` | **`1.0200×`** | `[1.0192, 1.0208]` | `0.0012` | `faster` |
| `c1_decode` | decode | yes | `14.81 ± 0.01` | `14.51 ± 0.02` | **`1.0207×`** | `[1.0186, 1.0228]` | `0.0029` | `faster` |
| `c2_decode` | decode | yes | `28.28 ± 0.06` | `27.78 ± 0.32` | **`1.0183×`** | `[1.0034, 1.0334]` | `0.0208` | `faster` |
| `c4_decode` | decode | yes | `54.48 ± 0.14` | `51.69 ± 0.08` | **`1.0540×`** | `[1.0490, 1.0589]` | `0.0066` | `faster` |
| `c1_wall_tok_s` | wall | no | `13.73 ± 0.01` | `13.46 ± 0.01` | **`1.0206×`** | `[1.0190, 1.0223]` | `0.0022` | `faster` |
| `c2_wall_tok_s` | wall | no | `24.53 ± 0.02` | `24.01 ± 0.23` | **`1.0217×`** | `[1.0102, 1.0333]` | `0.0158` | `faster` |
| `c4_wall_tok_s` | wall | no | `42.00 ± 0.02` | `39.86 ± 0.06` | **`1.0535×`** | `[1.0513, 1.0556]` | `0.0028` | `faster` |

## Cumulative Block Convergence

- Block 1/4: `prefill_8k=1.0141×`, `decode_8k=1.0193×`, `c1=1.0198×`, `c2=1.0323×`, `c4=1.0581×`
- Block 2/4: `prefill_8k=1.0110×`, `decode_8k=1.0199×`, `c1=1.0199×`, `c2=1.0218×`, `c4=1.0548×`
- Block 3/4 (`QUALIFIED`): `prefill_8k=1.0099×`, `decode_8k=1.0200×`, `c1=1.0200×`, `c2=1.0198×`, `c4=1.0547×`
- Block 4/4 (`QUALIFIED`): `prefill_8k=1.0095×`, `decode_8k=1.0200×`, `c1=1.0207×`, `c2=1.0183×`, `c4=1.0540×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained, 100 TFLOPS BF16)

| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_8k` | `llmp` | `76.5 TFLOPS` | `76.5% BF16` | `92%` | `2386 MHz` | `87.3 W` | `76°C` |
| `prefill_8k` | `ref` | `75.8 TFLOPS` | `75.8% BF16` | `95%` | `2295 MHz` | `85.2 W` | `76°C` |
| `decode_8k` | `llmp` | `215.7 GB/s` | `89.1% sust (79.0% pk)` | `96%` | `2441 MHz` | `65.5 W` | `72°C` |
| `decode_8k` | `ref` | `211.5 GB/s` | `87.4% sust (77.5% pk)` | `96%` | `2408 MHz` | `61.7 W` | `72°C` |
| `c1_decode` | `llmp` | `214.6 GB/s` | `88.7% sust (78.6% pk)` | `96%` | `2467 MHz` | `57.7 W` | `70°C` |
| `c1_decode` | `ref` | `210.3 GB/s` | `86.9% sust (77.0% pk)` | `95%` | `2453 MHz` | `54.1 W` | `70°C` |
| `c2_decode` | `llmp` | `205.9 GB/s` | `85.1% sust (75.4% pk)` | `96%` | `2456 MHz` | `60.0 W` | `70°C` |
| `c2_decode` | `ref` | `202.2 GB/s` | `83.6% sust (74.1% pk)` | `95%` | `2441 MHz` | `57.1 W` | `71°C` |
| `c4_decode` | `llmp` | `200.3 GB/s` | `82.8% sust (73.4% pk)` | `96%` | `2449 MHz` | `64.1 W` | `72°C` |
| `c4_decode` | `ref` | `190.0 GB/s` | `78.5% sust (69.6% pk)` | `93%` | `2422 MHz` | `60.2 W` | `71°C` |
