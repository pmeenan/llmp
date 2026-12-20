<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 Acceptance Results (M1, D-055 as amended 2026-12-19)

Executed against [preregistration.md](preregistration.md) (`520b4b467`) on
2026-12-20, split across both Sparks (`--gpu` exclusive):
- **`spark` (`o1`, `A = fp16`, `B = exl3`):** job `m6-m1-o1` (8m46s total, 48 trials)
- **`spark-b` (`o2`, `A = exl3`, `B = fp16`):** job `m6-m1-o2` (10m26s total, 48 trials)

## Overall verdict

**PASS** under the pre-registered D-055 lean acceptance rule:
- **Correctness failures:** `0 / 96` (`outward_zero_reuse`, `return_reused`,
  `cold_files_stayed_cold`, `history_caps_ok`, `outward_cap_ok`,
  `return_cap_ok`, `displacement_ok`, `spill_ok` all passed on every trial).
- **Rejected attempts:** `0 / 96`.
- **Median floor gate (`n = 6`, exact 97.5% binomial order-statistic bound:
  `llmp max <= fastest valid reference min`):** **16 / 16 PASS** (`0` fail,
  `0` inconclusive).
- **Descriptive p95 (sample max at `n = 6`):** every `llmp` sample max is
  below the fastest valid reference sample min by **2.4× to 15.4×**.

## Results table (`first_token_s`, seconds)

| Orientation | Direction | Cache | Arm | Median (s) | Sample [min, max] (s) | Fastest ref median (s) | Ref min (s) | Ref arm | Speedup (median) | Median gate |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| `o1` (`spark`) | outward | cold | `J-partial` | 0.490 | [0.488, 0.501] | 2.191 | 2.170 | `ref-recompute-matched` | 4.47× | **pass** |
| `o1` (`spark`) | outward | cold | `J-spill` | 0.434 | [0.430, 0.442] | 2.191 | 2.170 | `ref-recompute-matched` | 5.05× | **pass** |
| `o1` (`spark`) | outward | warm | `J-partial` | 0.507 | [0.491, 0.536] | 1.860 | 1.854 | `ref-recompute-matched` | 3.67× | **pass** |
| `o1` (`spark`) | outward | warm | `J-spill` | 0.434 | [0.427, 0.471] | 1.860 | 1.854 | `ref-recompute-matched` | 4.28× | **pass** |
| `o1` (`spark`) | return | cold | `J-partial` | 0.168 | [0.164, 0.192] | 2.369 | 2.288 | `ref-restore-matched` | 14.12× | **pass** |
| `o1` (`spark`) | return | cold | `J-spill` | 0.142 | [0.137, 0.148] | 2.369 | 2.288 | `ref-restore-matched` | 16.64× | **pass** |
| `o1` (`spark`) | return | warm | `J-partial` | 0.166 | [0.163, 0.183] | 0.966 | 0.965 | `ref-restore-matched` | 5.82× | **pass** |
| `o1` (`spark`) | return | warm | `J-spill` | 0.147 | [0.139, 0.156] | 0.966 | 0.965 | `ref-restore-matched` | 6.58× | **pass** |
| `o2` (`spark-b`) | outward | cold | `J-partial` | 0.364 | [0.359, 0.423] | 2.006 | 1.983 | `ref-recompute-matched` | 5.51× | **pass** |
| `o2` (`spark-b`) | outward | cold | `J-spill` | 0.281 | [0.272, 0.293] | 2.006 | 1.983 | `ref-recompute-matched` | 7.13× | **pass** |
| `o2` (`spark-b`) | outward | warm | `J-partial` | 0.368 | [0.363, 0.375] | 0.917 | 0.913 | `ref-recompute-matched` | 2.49× | **pass** |
| `o2` (`spark-b`) | outward | warm | `J-spill` | 0.284 | [0.278, 0.317] | 0.917 | 0.913 | `ref-recompute-matched` | 3.23× | **pass** |
| `o2` (`spark-b`) | return | cold | `J-partial` | 0.341 | [0.334, 0.352] | 1.180 | 1.129 | `ref-recompute-matched` | 3.46× | **pass** |
| `o2` (`spark-b`) | return | cold | `J-spill` | 0.335 | [0.326, 0.356] | 1.180 | 1.129 | `ref-recompute-matched` | 3.52× | **pass** |
| `o2` (`spark-b`) | return | warm | `J-partial` | 0.343 | [0.338, 0.366] | 0.880 | 0.808 | `ref-recompute-matched` | 2.57× | **pass** |
| `o2` (`spark-b`) | return | warm | `J-spill` | 0.331 | [0.325, 0.340] | 0.880 | 0.808 | `ref-recompute-matched` | 2.66× | **pass** |

## Derived `check:spark` regression thresholds (for M2)

From the measured `J-partial` and `J-spill` sample maxima above (with ~2×
headroom while staying well below the fastest matched reference min):
- `o1` outward `<= 1.0 s`, return `<= 0.5 s` (vs reference min `1.85 s` / `0.97 s`)
- `o2` outward `<= 0.8 s`, return `<= 0.7 s` (vs reference min `0.91 s` / `0.81 s`)
