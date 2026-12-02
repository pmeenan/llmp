<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 Re-Qualification: Nemotron NVFP4 (`Super-120B` & `Lightning-30B`)

- **Date:** 2026-12-01 (Super-120B), 2026-12-02 (Lightning-30B)
- **Reference:** `vLLM v0.33.0` (`llmp-vllm-reference:20261103`)
- **Protocol:** `tools/fast_abba.py`, `n=3` interleaved blocks (`repeats=1`, `gen=128`, `gen_long=256`), `tools/parity_gate.py --equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`
- **Latest Status:**
  - `nemotron-3-super-120b-a12b-nvfp4` (post-`d26015f3`): **`QUALIFIED`** (`PerformanceStatus::kQualified` in `src/runtime/approvals.cc`; `6 faster`, `2 parity`, `0 failing`)
  - `nemotron-3.5-lightning-30b-a3b-nvfp4` (post-`5d7df2d1`): **`QUALIFIED`** (`PerformanceStatus::kQualified` in `src/runtime/approvals.cc`; `7 faster`, `1 parity`, `0 failing`)

---

## Post-`5d7df2d1` Re-Qualification: `nemotron-3.5-lightning-30b-a3b-nvfp4` — **`QUALIFIED`**

- **Date:** 2026-12-02
- **Commit:** `5d7df2d1` (cooperative HTTP micro-batch coalescing, balanced binary-tree Mamba-2 joined-prefill `Concat` + zero-copy `dt`/`gate` slices, fused NVFP4 MoE GEMV `prequant_out`/`prequant_in`)
- **Provenance:** `runtime_sha256: 7a5d0c2b34308984c1de3392c990ffd2b3a836066bbbc44f47bbe2b154e07482`, `artifact: e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (`seal: b9516a48c789f32bceb5210ea3345f48ff734dd1aeb8cac999571000089971ec`), `ids_sha256: 114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2`, `mode: dual` (`20.10 GiB`), `n=3`, `greedy_ok=true`, `cache_n_violations=0`

With `5d7df2d1`, `c2_wall_tok_s` flips from `0.9823×` (`slower`) to **`1.0124×`** (`parity`, 1sLB `0.9933× >= 0.9900×`), `c4_wall_tok_s` flips from `0.9924×` (`slower`) to **`1.0186×`** (`faster`), and `c4_decode` climbs from `178.66` (`1.0016×`) to **`184.71 tok/s`** (**`1.0282×`** `faster`, `211.3 GB/s` / `87.3%` sustained LPDDR5X). All 8 cells pass (`7 faster`, `1 parity`, `0 failing`).

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `prefill_8k` | prefill | 7227.34 ± 23.55 | 6773.51 ± 22.80 | **1.0670×** | [1.0598, 1.0743] | 1.0621× | 0.0051 | 49.6 TFLOPS (49.6% BF16) | `faster` |
| `decode_8k` | decode | 86.92 ± 0.62 | 77.96 ± 0.29 | **1.1148×** | [1.1050, 1.1247] | 1.1082× | 0.0072 | 216.1 GB/s (89.3% sust) | `faster` |
| `c1_decode` | decode | 87.91 ± 0.59 | 77.95 ± 0.03 | **1.1277×** | [1.1132, 1.1424] | 1.1179× | 0.0106 | 214.7 GB/s (88.7% sust) | `faster` |
| `c2_decode` | decode | 130.46 ± 0.33 | 125.17 ± 2.10 | **1.0424×** | [1.0322, 1.0527] | 1.0354× | 0.0073 | 207.9 GB/s (85.9% sust) | `faster` |
| `c4_decode` | decode | 184.71 ± 0.27 | 179.65 ± 1.35 | **1.0282×** | [1.0091, 1.0477] | 1.0152× | 0.0144 | 211.3 GB/s (87.3% sust) | `faster` |
| `c1_wall_tok_s` | wall | 75.94 ± 0.51 | 70.75 ± 0.07 | **1.0733×** | [1.0572, 1.0896] | 1.0624× | 0.0116 | — | `faster` |
| `c2_wall_tok_s` | wall | 110.98 ± 0.57 | 109.62 ± 1.14 | **1.0124×** | [0.9844, 1.0412] | 0.9933× | 0.0229 | — | `parity` |
| `c4_wall_tok_s` | wall | 152.36 ± 0.55 | 149.58 ± 0.53 | **1.0186×** | [1.0095, 1.0278] | 1.0124× | 0.0072 | — | `faster` |

`nemotron-3.5-lightning-30b-a3b-nvfp4` flips from `PerformanceStatus::kSlower` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.

---

## Post-`d26015f3` Re-Qualification (`27d32518` FP8 `ScaleGranularityN=16` + `d26015f3` Mamba-2 `q16_0`)

- **Jobs:** `m37-nem-super-qual2` / `m37-nem-super-qual2-r` (`nemotron-3-super-120b-a12b-nvfp4`), `nemotron-requal-v2/lightning` (`nemotron-3.5-lightning-30b-a3b-nvfp4`) @ `d26015f3` (`runtime_sha256: 726a2fadfb5add664b103543410b05c6aa419b25b036aaccdec13f2d9291d50e`)

### 1. `nemotron-3-super-120b-a12b-nvfp4` (`swap` mode, `74.85 GiB`) — **`QUALIFIED`**

With `d26015f3` (shared Mamba-2 `q16_0` `ssm_state`, zero re-import), `c4_decode` climbs from `41.47` to `42.53 tok/s` (**`1.0399×`**, 95% CI `[1.0167, 1.0636]`, one-sided 95% LB `1.0241×`, `214.5 GB/s` / `88.7%` sustained LPDDR5X) and `c2_decode` climbs to **`1.0704×`** (`faster`). All 8 cells pass (`6 faster`, `2 parity`, `0 failing`, `greedy_ok=true`, `cache_n_violations=0`).

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `prefill_8k` | prefill | 2421.23 ± 7.62 | 2265.27 ± 11.37 | **1.0689×** | [1.0506, 1.0874] | 1.0564× | 0.0148 | 60.5 TFLOPS (15.1% FP4) | `faster` |
| `decode_8k` | decode | 17.37 ± 0.04 | 15.83 ± 0.01 | **1.0977×** | [1.0918, 1.1036] | 1.0937× | 0.0047 | 220.9 GB/s (91.3% sust) | `faster` |
| `c1_decode` | decode | 17.46 ± 0.02 | 15.84 ± 0.01 | **1.1025×** | [1.0989, 1.1060] | 1.1001× | 0.0027 | 221.0 GB/s (91.3% sust) | `faster` |
| `c2_decode` | decode | 28.41 ± 0.03 | 26.56 ± 1.05 | **1.0704×** | [1.0050, 1.1400] | 1.0256× | 0.0534 | 217.0 GB/s (89.7% sust) | `faster` |
| `c4_decode` | decode | 42.53 ± 0.09 | 40.91 ± 0.96 | **1.0399×** | [1.0167, 1.0636] | 1.0241× | 0.0182 | 214.5 GB/s (88.7% sust) | `faster` |
| `c1_wall_tok_s` | wall | 16.15 ± 0.02 | 14.86 ± 0.01 | **1.0867×** | [1.0839, 1.0896] | 1.0848× | 0.0023 | — | `faster` |
| `c2_wall_tok_s` | wall | 25.59 ± 0.05 | 24.48 ± 0.88 | **1.0460×** | [0.9901, 1.1052] | 1.0077× | 0.0451 | — | `parity` |
| `c4_wall_tok_s` | wall | 36.97 ± 0.08 | 35.84 ± 0.87 | **1.0319×** | [0.9831, 1.0832] | 0.9986× | 0.0395 | — | `parity` |

### 2. `nemotron-3.5-lightning-30b-a3b-nvfp4` (`dual` mode, `20.10 GiB`) — **`NOT_QUALIFIED`**

`27d32518` (`ScaleGranularityN=16`) lifts `prefill_8k` from `4864.25` (`0.7170×`) to **`7150.84 tok/s`** (**`1.0498×`** `faster`), and `d26015f3` (`q16_0` `ssm_state`) lifts `c4_decode` from `172.35` (`0.9681×`) to **`178.66 tok/s`** (**`1.0016×`** `parity`, 1sLB `0.9913× >= 0.9900×`). All 5 prefill/decode phase cells now pass (`4 faster`, `1 parity`), and `c1_wall_tok_s` flips to `faster` (`1.0311×`); only the `c2_wall_tok_s` (`0.9823×`) and `c4_wall_tok_s` (`0.9924×`) wall cross-checks remain `slower` (short 1K-prompt prefill overhead in batched cells), so `nemotron-3.5-lightning-30b-a3b-nvfp4` is retained as `PerformanceStatus::kSlower`.

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `prefill_8k` | prefill | 7150.84 ± 24.93 | 6811.63 ± 22.99 | **1.0498×** | [1.0448, 1.0548] | 1.0464× | 0.0038 | 49.0 TFLOPS (49.0% BF16) | `faster` |
| `decode_8k` | decode | 83.14 ± 0.59 | 78.41 ± 0.20 | **1.0603×** | [1.0402, 1.0808] | 1.0466× | 0.0161 | 206.7 GB/s (85.4% sust) | `faster` |
| `c1_decode` | decode | 84.55 ± 0.34 | 78.60 ± 0.08 | **1.0757×** | [1.0671, 1.0842] | 1.0699× | 0.0064 | 206.5 GB/s (85.3% sust) | `faster` |
| `c2_decode` | decode | 126.43 ± 0.14 | 125.03 ± 0.31 | **1.0113×** | [1.0090, 1.0135] | 1.0098× | 0.0017 | 201.5 GB/s (83.3% sust) | `faster` |
| `c4_decode` | decode | 178.66 ± 0.29 | 178.37 ± 1.53 | **1.0016×** | [0.9865, 1.0171] | 0.9913× | 0.0119 | 204.4 GB/s (84.4% sust) | `parity` |
| `c1_wall_tok_s` | wall | 73.52 ± 0.23 | 71.31 ± 0.09 | **1.0311×** | [1.0234, 1.0389] | 1.0259× | 0.0057 | — | `faster` |
| `c2_wall_tok_s` | wall | 107.98 ± 0.26 | 109.92 ± 0.17 | **0.9823×** | [0.9763, 0.9883] | 0.9782× | 0.0048 | — | `slower` |
| `c4_wall_tok_s` | wall | 147.62 ± 0.32 | 148.75 ± 0.39 | **0.9924×** | [0.9869, 0.9979] | 0.9887× | 0.0044 | — | `slower` |

- **Blocking findings (D-142):** `c2_wall_tok_s (wall cross-check): slower — reproducible loss: 95% CI [0.9763x, 0.9883x] < 1.0000x`; `c4_wall_tok_s (wall cross-check): slower — reproducible loss: 95% CI [0.9869x, 0.9979x] < 1.0000x`.

---

## Prior Screen: Post-W3/W6 (`75de59bf` + `606e41e8`, before `27d32518`/`d26015f3`)

### 1. `nemotron-3-super-120b-a12b-nvfp4` (`swap` mode, `74.85 GiB`)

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

### 2. `nemotron-3.5-lightning-30b-a3b-nvfp4` (`dual` mode, `20.10 GiB`)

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
