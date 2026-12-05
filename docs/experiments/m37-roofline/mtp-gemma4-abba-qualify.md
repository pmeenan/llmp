<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 D-142 Qualification: Gemma-4 MTP Drafters (`26B-A4B` & `31B`)

- **Date:** 2026-12-04 (updated with full 8-cell ABBA including `prefill_8k` & `decode_8k`; supersedes 2026-12-02 6-cell batch-only run at `e3cce838`)
- **Commit:** `b55b3c84` (`w40d-mtp-gemma4-abba3b`, `spark-b`, NVIDIA GB10 `sm_121a`)
- **Runtime:** `llmp-runtime` (`runtime_sha256: c0a1a7ab73ae42cae9efb5980b907506c2150aa1b9d3d6e0d93c27e4c38198fe`)
- **Reference:** `llama.cpp v1.0.0 (--spec-type draft-mtp --spec-draft-n-max 3)`
- **Protocol:** `n=3` interleaved dual split-phase ABBA (`depths=8192`, `cells=1,2,4`, `prompt=1024`, `gen=128`, `gen_long=256`), `tools/parity_gate.py --equiv-bound 0.01`, `cache_n_violations=0`
- **Verdict:**
  - `mtp-gemma-4-26b-a4b-it`: **`NOT_QUALIFIED` (`PerformanceStatus::kUnresolved`)** (`4/8 faster`, `1/8 parity`, `3/8 unresolved`, `0 slower`; `prefill_8k 1.5387×` and `decode_8k 1.2759×` both `faster`, but batch decode cells `c1/c2/c4_decode` are `unresolved` at `b55b3c84` with `c4_decode 0.9660×`; `c1 greedy_ok=true`, diagnostic batched-MoE `greedy_ok=false` at C2/C4 non-blocking under D-085/D-142)
  - `mtp-gemma-4-31b-it`: **`QUALIFIED` (`PerformanceStatus::kQualified`)** (`7/8 faster`, `1/8 parity`, `0 failing`, `greedy_ok=true`, `cache_n_violations=0`, including `prefill_8k 1.3887×` `faster` and `decode_8k 1.0950×` `faster`)

## Background

The original 2026-12-02 `e3cce838` run recorded only the 6 batch cells (`c1/c2/c4_decode` and `c1/c2/c4_wall_tok_s`) and omitted `prefill_8k` (required by D-142 for `kQualified`). On 2026-12-04 (`w40d-mtp-gemma4-abba3b`), both drafters were re-run on `spark-b` at `b55b3c84` with the full 8-cell ABBA schedule (`prefill_8k`, `decode_8k`, and `c1/c2/c4` decode & wall). `mtp-gemma-4-31b-it` passed all 8 cells (`QUALIFIED`); `mtp-gemma-4-26b-a4b-it` passed `prefill_8k` (`1.5387×`), `decode_8k` (`1.2759×`), and all 3 wall cells, but its batch decode cells were `unresolved` (`c4_decode` point estimate `0.9660×`), so it is honestly recorded as `PerformanceStatus::kUnresolved` in `src/runtime/approvals.cc`.

---

## 1. `mtp-gemma-4-26b-a4b-it` — **`NOT_QUALIFIED` (`kUnresolved`)**

- **Target Artifact:** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8` (`gemma-4-26b-a4b-it-ud-q4_k_m`)
- **Drafter Artifact:** `92337d4e37de0030644b9a29749172b7d040c7a66d2cf2efaf8973c43c3419ad`
- **Controls:** `cache_n_violations=0`; `c1 greedy_ok=true`; diagnostic batched-MoE `greedy_ok=false` at C2/C4 (12 arm-cell entries, non-blocking under D-085/D-142)

| Cell | Phase | `llmp` mean ± std | `llama.cpp` MTP mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 4543.24 ± 27.89 | 2952.74 ± 19.18 | **1.5387×** | [1.5082, 1.5698] | 1.5179× | 0.0240 | `faster` |
| `decode_8k` | decode | 108.17 ± 0.72 | 84.80 ± 2.35 | **1.2759×** | [1.2519, 1.3004] | 1.2596× | 0.0181 | `faster` |
| `c1_decode` | decode | 91.13 ± 2.58 | 87.81 ± 3.02 | 1.0379× | [0.9675, 1.1134] | 0.9896× | 0.0521 | `unresolved` |
| `c2_decode` | decode | 135.43 ± 2.44 | 121.97 ± 12.33 | 1.1156× | [0.9255, 1.3447] | 0.9827× | 0.1581 | `unresolved` |
| `c4_decode` | decode | 177.54 ± 11.84 | 183.53 ± 6.25 | 0.9660× | [0.7662, 1.2180] | 0.8254× | 0.1800 | `unresolved` |
| `c1_wall_tok_s` | wall | 76.05 ± 1.79 | 68.16 ± 1.46 | **1.1157×** | [1.0688, 1.1647] | 1.0836× | 0.0361 | `faster` |
| `c2_wall_tok_s` | wall | 104.80 ± 1.14 | 88.58 ± 6.68 | **1.1860×** | [1.0388, 1.3541] | 1.0840× | 0.1228 | `faster` |
| `c4_wall_tok_s` | wall | 128.91 ± 6.11 | 116.18 ± 2.40 | **1.1087×** | [0.9476, 1.2972] | 0.9967× | 0.1371 | `parity` |

---

## 2. `mtp-gemma-4-31b-it` — **`QUALIFIED`**

- **Target Artifact:** `3b451704a2c0b43317a8176833a8c8f9ef11e2689ce060296748c994c1859b64` (`gemma-4-31b-it-ud-q4_k_xl`)
- **Drafter Artifact:** `fe3cd242d732cf81d502840a45b0a447fb1c40029ca72ba2525c6665a898455e`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std | `llama.cpp` MTP mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 1048.46 ± 2.06 | 755.00 ± 5.41 | **1.3887×** | [1.3720, 1.4056] | 1.3774× | 0.0131 | `faster` |
| `decode_8k` | decode | 38.68 ± 0.12 | 35.33 ± 0.18 | **1.0950×** | [1.0881, 1.1019] | 1.0903× | 0.0053 | `faster` |
| `c1_decode` | decode | 32.12 ± 0.09 | 31.38 ± 0.29 | **1.0236×** | [0.9921, 1.0561] | 1.0021× | 0.0228 | `parity` |
| `c2_decode` | decode | 57.90 ± 0.08 | 44.65 ± 1.70 | **1.2975×** | [1.2369, 1.3612] | 1.2560× | 0.0446 | `faster` |
| `c4_decode` | decode | 90.65 ± 0.25 | 80.62 ± 3.19 | **1.1251×** | [1.0113, 1.2518] | 1.0465× | 0.0881 | `faster` |
| `c1_wall_tok_s` | wall | 25.95 ± 0.05 | 22.04 ± 0.15 | **1.1773×** | [1.1530, 1.2022] | 1.1608× | 0.0173 | `faster` |
| `c2_wall_tok_s` | wall | 40.57 ± 0.05 | 28.98 ± 0.74 | **1.4005×** | [1.3270, 1.4779] | 1.3502× | 0.0590 | `faster` |
| `c4_wall_tok_s` | wall | 54.39 ± 0.08 | 40.31 ± 0.74 | **1.3496×** | [1.2849, 1.4176] | 1.3053× | 0.0525 | `faster` |

`mtp-gemma-4-31b-it` remains `PerformanceStatus::kQualified` (now with full 8-cell prefill + decode D-142 evidence), while `mtp-gemma-4-26b-a4b-it` is recorded honestly as `PerformanceStatus::kUnresolved` in `src/runtime/approvals.cc` pending resolution of its batch decode variance/regression at `b55b3c84`.
