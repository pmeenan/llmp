<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `dflash2-qwen3.8-27b-q4_0`

- **Date:** 2026-11-28
- **Commit:** `56f9b8ef` (`[M3.5] Track2CA-DFlash2C1-FinalRows8-ForeignStageGrant-And-GroupedSetRowsF32I32`)
- **Runtime SHA-256:** `837acb23d3fb2210a1ce5f9e7d677169f3970a2d8d0a3be86a71e5824a6a901e`
- **Host:** `spark` (`spark-c4e2`, NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `56f9b8ef-dflash2-abba4-r2` (`--gpu` exclusive, `n=4` interleaved ABBA `A/B, B/A, A/B, B/A` vs `llama.cpp v1.0.0`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`, `wall_s=2774.14`, page cache dropped before run)
- **Drafter Artifact:** `2b7473e3b12a…` over target `qwen3.8-27b-q4_k_m` (`1492` tokens across prompt suite)
- **Verdict:** **`QUALIFIED`** (`6/6 faster`, `0 parity`, `0 slower`, `0 unresolved`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Required | Ratio (`llmp/ref`) | 95% CI | 1-Sided 95% LB | Spread | `llmp` range (tok/s) | `llama.cpp` range (tok/s) | Status |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `c1_decode` | decode | yes | **`1.0118×`** | `[1.0055, 1.0181]` | `1.0072×` | `0.0093` | `28.64–28.72` | `28.16–28.49` | `faster` |
| `c1_wall_tok_s` | wall | no | **`1.0816×`** | `[1.0768, 1.0865]` | `1.0781×` | `0.0072` | `21.64–21.69` | `19.93–20.09` | `faster` |
| `c2_decode` | decode | yes | **`1.2220×`** | `[1.1846, 1.2605]` | `1.1942×` | `0.0481` | `44.80–44.98` | `36.07–37.59` | `faster` |
| `c2_wall_tok_s` | wall | no | **`1.2601×`** | `[1.2325, 1.2882]` | `1.2397×` | `0.0357` | `29.89–29.97` | `23.45–24.11` | `faster` |
| `c4_decode` | decode | yes | **`1.4881×`** | `[1.3682, 1.6184]` | `1.3985×` | `0.1668` | `75.39–75.55` | `48.53–54.35` | `faster` |
| `c4_wall_tok_s` | wall | no | **`1.4196×`** | `[1.3517, 1.4910]` | `1.3690×` | `0.0954` | `40.94–41.08` | `28.19–30.08` | `faster` |

## Per-Block Measurements (`1492` output tokens per cell)

| Block | Order | Engine | C1 decode / wall (tok/s) | C2 decode / wall (tok/s) | C4 decode / wall (tok/s) | Verifies (C1/C2/C4) |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `A → B` | `llmp` | `28.72 / 21.69` | `44.89 / 29.97` | `75.52 / 41.08` | `474 / 481 / 474` |
| 1 | `A → B` | `llama.cpp` | `28.43 / 20.07` | `36.07 / 23.45` | `51.30 / 29.05` | `483 / 479 / 486` |
| 2 | `B → A` | `llama.cpp` | `28.29 / 20.00` | `36.13 / 23.50` | `48.53 / 28.19` | `483 / 479 / 493` |
| 2 | `B → A` | `llmp` | `28.64 / 21.65` | `44.80 / 29.91` | `75.42 / 41.06` | `474 / 481 / 474` |
| 3 | `A → B` | `llmp` | `28.64 / 21.64` | `44.92 / 29.89` | `75.55 / 40.96` | `474 / 481 / 474` |
| 3 | `A → B` | `llama.cpp` | `28.16 / 19.93` | `37.21 / 23.94` | `48.89 / 28.28` | `483 / 453 / 494` |
| 4 | `B → A` | `llama.cpp` | `28.49 / 20.09` | `37.59 / 24.11` | `54.35 / 30.08` | `483 / 452 / 473` |
| 4 | `B → A` | `llmp` | `28.71 / 21.67` | `44.98 / 29.94` | `75.39 / 40.94` | `474 / 481 / 474` |
