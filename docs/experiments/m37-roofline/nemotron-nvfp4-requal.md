<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W3/W6 Re-Qualification Screen: Nemotron NVFP4 (`Super-120B` & `Lightning-30B`)

- **Date:** 2026-12-01
- **Reference:** `vLLM v0.33.0`
- **Protocol:** `tools/fast_abba.py`, `n=3` interleaved blocks (`repeats=1`, `gen=128`, `gen_long=256`), `tools/parity_gate.py --equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`
- **Status:** Both models remain **`NOT_QUALIFIED`** (`PerformanceStatus::kSlower` retained in `src/runtime/approvals.cc` per Rule 11)

## 1. `nemotron-3-super-120b-a12b-nvfp4` (`swap` mode, `74.85 GiB`)

Post-W3 (`75de59bf`) and W6 (`606e41e8`) re-qualification eliminates all `slower` cells (0 `slower` across all 8 cells). `c4_decode` improved to `1.0094×` (`209.2 GB/s`, `86.4%` sustained LPDDR5X), but its one-sided 95% lower bound (`0.9877×`) fell `0.0023×` short of the `0.9900×` parity floor at `n=3` (`unresolved`), so it stays `kSlower` until closed by a wider `n>=5` run or further C4 optimization.

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 2428.39 ± 11.31 | 2270.12 ± 6.42 | **1.0697×** | [1.0586, 1.0810] | 0.0089 | 60.7 TFLOPS (15.2% FP4) | `faster` |
| `decode_8k` | decode | 17.17 ± 0.05 | 15.58 ± 0.02 | **1.1018×** | [1.0966, 1.1071] | 0.0041 | 218.3 GB/s (90.2% sust) | `faster` |
| `c1_decode` | decode | 17.24 ± 0.02 | 15.60 ± 0.01 | **1.1056×** | [1.1039, 1.1074] | 0.0014 | 218.3 GB/s (90.2% sust) | `faster` |
| `c2_decode` | decode | 27.88 ± 0.06 | 26.74 ± 0.80 | **1.0429×** | [0.9896, 1.0991] | 0.0385 | 212.9 GB/s (88.0% sust) | `parity` |
| `c4_decode` | decode | 41.47 ± 0.06 | 41.09 ± 0.66 | **1.0094×** | [0.9776, 1.0422] | 0.0258 | 209.2 GB/s (86.4% sust) | `unresolved` (1sLB `0.9877×`) |
| `c1_wall_tok_s` | wall | 15.96 ± 0.02 | 14.64 ± 0.01 | **1.0899×** | [1.0893, 1.0905] | 0.0004 | — | `faster` |
| `c2_wall_tok_s` | wall | 25.16 ± 0.03 | 24.66 ± 0.68 | **1.0206×** | [0.9711, 1.0725] | 0.0364 | — | `unresolved` |
| `c4_wall_tok_s` | wall | 36.16 ± 0.08 | 35.99 ± 0.64 | **1.0047×** | [0.9737, 1.0366] | 0.0228 | — | `unresolved` |

- **Blocking finding (D-142):** `c4_decode (decode): unresolved — inconclusive: one-sided 95% lower bound 0.9877x < 0.9900x (equiv_bound=0.0100)`.

## 2. `nemotron-3.5-lightning-30b-a3b-nvfp4` (`dual` mode, `20.10 GiB`)

`c2_decode` reached `parity` (`1.0046×`), and `decode_8k`/`c1_decode` remain `faster` (`1.0553×`/`1.0724×`), but `c4_decode` remains `slower` at `0.9681×`, and the matched run surfaced a pre-M3.7 `prefill_8k` regression (`4864.25` vs `6784.30 tok/s`, **`0.7170×`** `slower`) that also drags all three wall cross-checks.

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 4864.25 ± 6.30 | 6784.30 ± 29.86 | **0.7170×** | [0.7103, 0.7237] | 0.0054 | 33.4 TFLOPS (33.4% BF16) | `slower` |
| `decode_8k` | decode | 81.92 ± 0.93 | 77.62 ± 0.21 | **1.0553×** | [1.0369, 1.0741] | 0.0147 | 203.7 GB/s (84.2% sust) | `faster` |
| `c1_decode` | decode | 83.35 ± 0.39 | 77.73 ± 0.11 | **1.0724×** | [1.0563, 1.0886] | 0.0127 | 203.6 GB/s (84.1% sust) | `faster` |
| `c2_decode` | decode | 124.26 ± 0.24 | 123.69 ± 0.23 | **1.0046×** | [0.9968, 1.0125] | 0.0061 | 198.1 GB/s (81.8% sust) | `parity` |
| `c4_decode` | decode | 172.35 ± 0.44 | 178.03 ± 1.89 | **0.9681×** | [0.9572, 0.9791] | 0.0083 | 197.1 GB/s (81.5% sust) | `slower` |
| `c1_wall_tok_s` | wall | 69.79 ± 0.20 | 70.56 ± 0.07 | **0.9890×** | [0.9796, 0.9985] | 0.0075 | — | `slower` |
| `c2_wall_tok_s` | wall | 100.98 ± 0.37 | 108.90 ± 0.20 | **0.9272×** | [0.9174, 0.9372] | 0.0073 | — | `slower` |
| `c4_wall_tok_s` | wall | 133.16 ± 0.29 | 148.10 ± 0.78 | **0.8991×** | [0.8909, 0.9074] | 0.0066 | — | `slower` |

- **Blocking findings (D-142):** `prefill_8k` (`0.7170×`), `c4_decode` (`0.9681×`), and `c1`/`c2`/`c4_wall_tok_s` (`0.9890×`/`0.9272×`/`0.8991×`). Both Nemotron entries stay `PerformanceStatus::kSlower` in `src/runtime/approvals.cc` for follow-up in M3.7 W1/W3.
