<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `qwen3.8-27b-nvfp4`

- **Date:** 2026-11-29
- **Commit:** `67c38871` (`[M3.5] Track 2CT: BF16 stacked sibling prefill, disable slow RmsNormBf16Projs, and 32B v8.b32 kRows=4 Mxfp8Gemv`)
- **Runtime SHA-256:** `b9a203ca0e22df69a8dc8adbffd90fac5ddc08e174c0057b10142b6e9d3a59b0`
- **Prompt IDs SHA-256:** `f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b`
- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `67c38871-q38nv-abba4` (`--gpu` exclusive, `n=4` `swap` ABBA vs `vLLM v0.33.0`, `--equiv-bound 0.01`, `repeats=1`, `gen=128`, `gen_long=256`, `greedy_ok=true`, `cache_n_violations=0`, page cache dropped before run)
- **Model:** `20.15 GB` weights (`20.44 GiB` stored, dense), `25.62B` active params, `64.0 KiB/tok` KV (`f16`, `16` KV layers)
- **Verdict:** **`QUALIFIED`** (`6 faster`, `2 parity`, `0 slower`, `0 unresolved`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | yes | `3198.76 ± 24.49` | `2775.96 ± 84.09` | **`1.1527×`** | `[1.0914, 1.2176]` | `0.0854` | `faster` |
| `decode_8k` | decode | yes | `12.02 ± 0.05` | `11.91 ± 0.02` | **`1.0095×`** | `[1.0067, 1.0122]` | `0.0040` | `faster` |
| `c1_decode` | decode | yes | `12.29 ± 0.07` | `12.17 ± 0.02` | **`1.0098×`** | `[1.0048, 1.0148]` | `0.0070` | `faster` |
| `c2_decode` | decode | yes | `24.06 ± 0.12` | `23.39 ± 0.11` | **`1.0285×`** | `[1.0259, 1.0311]` | `0.0039` | `faster` |
| `c4_decode` | decode | yes | `45.35 ± 0.10` | `44.89 ± 0.37` | **`1.0103×`** | `[0.9995, 1.0211]` | `0.0135` | `parity` |
| `c1_wall_tok_s` | wall | no | `11.98 ± 0.06` | `11.92 ± 0.02` | **`1.0055×`** | `[1.0012, 1.0098]` | `0.0059` | `faster` |
| `c2_wall_tok_s` | wall | no | `22.73 ± 0.10` | `22.31 ± 0.09` | **`1.0190×`** | `[1.0158, 1.0223]` | `0.0045` | `faster` |
| `c4_wall_tok_s` | wall | no | `40.78 ± 0.10` | `40.71 ± 0.25` | **`1.0019×`** | `[0.9933, 1.0106]` | `0.0115` | `parity` |

## Cumulative Block Convergence

- Block 1/4: `prefill_8k=1.1384×`, `decode_8k=1.0102×`, `c1=1.0132×`, `c2=1.0291×`, `c4=1.0166×`
- Block 2/4 (`QUALIFIED`): `prefill_8k=1.1358×`, `decode_8k=1.0086×`, `c1=1.0108×`, `c2=1.0278×`, `c4=1.0161×`
- Block 3/4 (`QUALIFIED`): `prefill_8k=1.1611×`, `decode_8k=1.0094×`, `c1=1.0110×`, `c2=1.0287×`, `c4=1.0127×`
- Block 4/4 (`QUALIFIED`): `prefill_8k=1.1527×`, `decode_8k=1.0095×`, `c1=1.0098×`, `c2=1.0285×`, `c4=1.0103×`

## Roofline & Telemetry (NVIDIA GB10: 273 GB/s peak, 242 GB/s sustained, 400 TFLOPS FP4)

| Cell | Engine | Eff. BW / Compute | % Ceiling | GPU Util | SM Clock | Power | Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_8k` | `llmp` | `169.1 TFLOPS` | `42.3% FP4` | `96%` | `2386 MHz` | `84.0 W` | `73°C` |
| `prefill_8k` | `ref` | `146.7 TFLOPS` | `36.7% FP4` | `90%` | `2441 MHz` | `77.9 W` | `71°C` |
| `decode_8k` | `llmp` | `218.2 GB/s` | `90.2% sust (79.9% pk)` | `96%` | `2477 MHz` | `53.8 W` | `69°C` |
| `decode_8k` | `ref` | `216.1 GB/s` | `89.3% sust (79.2% pk)` | `96%` | `2486 MHz` | `46.4 W` | `67°C` |
| `c1_decode` | `llmp` | `217.3 GB/s` | `89.8% sust (79.6% pk)` | `96%` | `2489 MHz` | `49.6 W` | `69°C` |
| `c1_decode` | `ref` | `215.2 GB/s` | `88.9% sust (78.8% pk)` | `96%` | `2491 MHz` | `40.0 W` | `64°C` |
| `c2_decode` | `llmp` | `213.5 GB/s` | `88.2% sust (78.2% pk)` | `94%` | `2486 MHz` | `55.4 W` | `70°C` |
| `c2_decode` | `ref` | `207.6 GB/s` | `85.8% sust (76.0% pk)` | `96%` | `2489 MHz` | `42.0 W` | `65°C` |
| `c4_decode` | `llmp` | `202.9 GB/s` | `83.8% sust (74.3% pk)` | `95%` | `2467 MHz` | `68.3 W` | `73°C` |
| `c4_decode` | `ref` | `200.8 GB/s` | `83.0% sust (73.6% pk)` | `96%` | `2485 MHz` | `44.9 W` | `66°C` |
