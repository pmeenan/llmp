<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W6 D-142 Qualification: Gemma-4 MTP Drafters (`26B-A4B` & `31B`)

- **Date:** 2026-12-02
- **Commit:** `e3cce838` (scoped Q8_0 8-row I16/vector override to `Phase::kScore`, capped `ffn.moe` parallel-branch overlap at `rows <= 4`, removed dead `MmvqPreparedExtended` gate re-enabling fused MMQ at `rows=16`)
- **Runtime:** `llmp-runtime` (`runtime_sha256: 97b2812e737991130c7ef807136a274101e8ca409a0e87b37158da9670cff94d`)
- **Reference:** `llama.cpp v1.0.0 (--spec-type draft-mtp --spec-draft-n-max 3)`
- **Protocol:** `n=3` interleaved blocks, `tools/parity_gate.py --equiv-bound 0.01`, `cache_n_violations=0`
- **Verdict:**
  - `mtp-gemma-4-26b-a4b-it`: **`QUALIFIED`** (`6/6 faster`, `0 failing`; `c1 greedy_ok=true`, diagnostic batched-MoE `greedy_ok=false` at C2/C4 under D-085/D-142)
  - `mtp-gemma-4-31b-it`: **`QUALIFIED`** (`5/6 faster`, `1/6 parity`, `0 failing`, `greedy_ok=true`)

## Background

Both Gemma-4 MTP drafters were reverted to `PerformanceStatus::kSlower` in M3.5 review RV-4 pending recorded `n>=3` ABBA reports under `docs/`. Commit `e3cce838` resolved the batched-MTP C2/C4 verify bottlenecks (`+88.4%` Gemma-4 26B C2, `+3.99%` Gemma-4 31B C4), enabling both drafters to pass all 6 D-142 cells against `llama.cpp v1.0.0 --spec-type draft-mtp`.

---

## 1. `mtp-gemma-4-26b-a4b-it` — **`QUALIFIED`**

- **Target Artifact:** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8` (`gemma-4-26b-a4b-it-ud-q4_k_m`)
- **Drafter Artifact:** `92337d4e37de0030644b9a29749172b7d040c7a66d2cf2efaf8973c43c3419ad`
- **Controls:** `cache_n_violations=0`; `c1 greedy_ok=true`; diagnostic batched-MoE `greedy_ok=false` at C2/C4 (12 arm-cell entries across `corpus-0`/`corpus-6`, non-blocking under D-085/D-142)

| Cell | Phase | `llmp` mean ± std | `llama.cpp` MTP mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `c1_decode` | decode | 97.60 ± 0.24 | 79.20 ± 1.61 | **1.2325×** | [1.1890, 1.2776] | 1.2028× | 0.0328 | `faster` |
| `c2_decode` | decode | 138.77 ± 0.47 | 111.72 ± 1.26 | **1.2421×** | [1.2023, 1.2833] | 1.2150× | 0.0292 | `faster` |
| `c4_decode` | decode | 194.84 ± 1.00 | 163.84 ± 6.74 | **1.1900×** | [1.1421, 1.2400] | 1.1573× | 0.0352 | `faster` |
| `c1_wall_tok_s` | wall | 75.15 ± 0.15 | 57.69 ± 0.83 | **1.3029×** | [1.2701, 1.3365] | 1.2806× | 0.0251 | `faster` |
| `c2_wall_tok_s` | wall | 97.98 ± 0.19 | 71.80 ± 0.60 | **1.3647×** | [1.3326, 1.3974] | 1.3428× | 0.0228 | `faster` |
| `c4_wall_tok_s` | wall | 122.84 ± 0.42 | 89.59 ± 1.93 | **1.3714×** | [1.3399, 1.4037] | 1.3499× | 0.0256 | `faster` |

---

## 2. `mtp-gemma-4-31b-it` — **`QUALIFIED`**

- **Target Artifact:** `3b451704a2c0b43317a8176833a8c8f9ef11e2689ce060296748c994c1859b64` (`gemma-4-31b-it-ud-q4_k_xl`)
- **Drafter Artifact:** `fe3cd242d732cf81d502840a45b0a447fb1c40029ca72ba2525c6665a898455e`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std | `llama.cpp` MTP mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `c1_decode` | decode | 32.62 ± 0.04 | 29.22 ± 0.27 | **1.1167×** | [1.1140, 1.1194] | 1.1149× | 0.0021 | `faster` |
| `c2_decode` | decode | 52.79 ± 0.11 | 49.77 ± 0.92 | **1.0610×** | [1.0326, 1.0901] | 1.0416× | 0.0231 | `faster` |
| `c4_decode` | decode | 82.88 ± 0.27 | 78.90 ± 1.91 | **1.0507×** | [0.9768, 1.1303] | 1.0000× | 0.0590 | `parity` |
| `c1_wall_tok_s` | wall | 23.73 ± 0.02 | 18.97 ± 0.12 | **1.2515×** | [1.2482, 1.2547] | 1.2493× | 0.0025 | `faster` |
| `c2_wall_tok_s` | wall | 32.86 ± 0.06 | 25.95 ± 0.31 | **1.2662×** | [1.2451, 1.2876] | 1.2519× | 0.0171 | `faster` |
| `c4_wall_tok_s` | wall | 42.38 ± 0.08 | 32.30 ± 0.37 | **1.3124×** | [1.2692, 1.3572] | 1.2829× | 0.0345 | `faster` |

Both `mtp-gemma-4-26b-a4b-it` and `mtp-gemma-4-31b-it` flip from `PerformanceStatus::kSlower` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
