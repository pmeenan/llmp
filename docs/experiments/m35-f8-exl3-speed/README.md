<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F8-EXL3-SPEED: Mistral Small 4 119B EXL3 Speed Parity vs ExLlamaV3 v1.6.6

## Summary

- **Models:** `turboderp/Mistral-Small-4-119B-2603-exl3` across all three bit rates (`2.03` bpw `@2a11afcd`, artifact `c6936380…`; `3.03` bpw `@0c2fc726`, artifact `40f14dee…`; `4.03` bpw `@1aabb209`, artifact `b322f515…`).
- **Comparator:** ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`), matched single-load runs on the same hosts and sessions (`f8sp-opt-spark` on `spark` for 2.03 bpw; `f8sp-opt-b` on `spark-b` for 2.03 / 3.03 / 4.03 bpw).
- **Runtime binaries:**
  - `spark` (`f8sp-build-opt`): `llmp-runtime` sha256 `53c6842ca42f2f410799da8b594a9fae40370692b2785d5c1c11822f3fddf969`
  - `spark-b` (`f8sp-build-opt-b`): `llmp-runtime` sha256 `f68a9853589111f0a49776d18fbe725fa28e1c615d38a46a845454f5c87766f6`
- **Diagnosis of baseline `main` (`79176c9f`, jobs `f8sp-base-spark` & `f8sp-base-b3`):**
  - Prior shared slices (`F8b` fused EXL3 MoE prefill, `MLA-MHA`/`MLA-MHA2` expanded MLA prefill, `KVB` import-time `kv_b` split, `XM2` FA2 port, `X3K2`, `F4b`, `GO-EXL3-SPEED`) had already brought **7,680 prefill** (`0.980x–0.986x`), **7,680/8,192 decode** (`0.988x–1.045x`), and **1K C1/C2/C4 batch decode** (`0.979x–1.069x`) to parity across all three bit rates.
  - The sole remaining failure was **8,192-token (8K) prefill**, which dropped **12–15%** (`0.844x–0.854x` of ExLlamaV3 across all three bit rates) because `kExpandedPrefill` in `src/components/mla.cc` capped `Mistral4Gb10(3584, 4097, 7680)` at `max_read = 7680`, forcing the second 4,096-row chunk (`rows = 4096, read = 8192`) back to the absorbed latent form.
- **Generic Change (`src/components/mla.cc`, `tests/unit/components_test.cc`):**
  - Extended `kExpandedPrefill`'s `Mistral4Gb10(3584, 4097, 7680)` upper read bound to `8192` (`Mistral4Gb10(3584, 4097, 8192)`), which runs the second 4,096-row chunk of an 8,192-token prompt in the expanded form at head group `g = 16` (`459 MiB <= 528 MiB` `ExpandedBudget`, zero budget increase). Deeper reads (`> 8192`) remain absorbed until measured.
- **Result:** **PASS** on **every cell across all three bit rates (`0.979x–1.069x` decode/prefill vs ExLlamaV3 v1.6.6; `0.960x–1.024x` 1K whole-run wall; `greedy_ok: true` at C1/C2/C4)**, with 8,192 prefill improving **+12.1% to +15.4%** (disjoint 3-repeat ranges on every bpw).
- **Quality gate verification (`spark`, job `f8sp-qgate-spark2`, default `chunk = 0` exercising the 8,192 expanded band):** **8/8 PASS** on 2.03 bpw `short` (1,023 targets) and `depth` (8,191 targets) against all four ExLlamaV3 v1.6.6 geometries under F8's unchanged bounds (`docs/experiments/m35-f8-mistral-small-4/bounds-{short,depth}-exl3-2.json`).

## Before / After Speed Comparison vs ExLlamaV3 v1.6.6 (D-085 `>= 0.909x`)

Medians of 3 repeats after warmup (`gen = 128`), page cache dropped before each server start. `batch` C1/C2/C4 runs `bench.py batch --cells 1,2,4 --prompt 1024 --gen 128` with `greedy_ok: true` verified in every cell.

### 1. Mistral Small 4 119B EXL3 2.03 bpw (`spark`, matched jobs `f8sp-base-spark` & `f8sp-opt-spark`)

| Cell | Baseline `main` (`79176c9f`) | After (`f8sp-opt-spark`) | ExLlamaV3 v1.6.6 (`f8sp-opt-spark`) | Ratio (after / EXL3) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | --- |
| 7,680 prefill (C1) | 2,244.1 tok/s (3.422 s) | **2,231.4 tok/s** (3.442 s) | 2,275.6 tok/s (3.375 s) | **0.981x** | **PASS** |
| 7,680 decode (C1, 128 tok) | 54.39 tok/s | **54.19 tok/s** | 54.99 tok/s | **0.986x** | **PASS** |
| **8,192 prefill (C1)** | 1,931.4 tok/s (4.241 s, `0.844x`) | **2,229.5 tok/s** (3.674 s, **+15.4%**) | 2,269.5 tok/s (3.610 s) | **0.982x** | **PASS** |
| 8,192 decode (C1, 128 tok) | 53.93 tok/s | **54.15 tok/s** | 53.76 tok/s | **1.007x** | **PASS** |
| 1K C1 decode (`greedy_ok`) | 58.52 tok/s (wall 2.776 s) | **58.90 tok/s** (wall 2.768 s) | 57.52 tok/s (wall 2.727 s) | **1.024x** (wall **0.985x**) | **PASS** |
| 1K C2 decode (`greedy_ok`) | 87.13 tok/s (wall 4.046 s) | **86.96 tok/s** (wall 4.052 s) | 87.77 tok/s (wall 3.924 s) | **0.991x** (wall **0.969x**) | **PASS** |
| 1K C4 decode (`greedy_ok`) | 123.89 tok/s (wall 6.357 s) | **124.18 tok/s** (wall 6.353 s) | 124.63 tok/s (wall 6.102 s) | **0.996x** (wall **0.960x**) | **PASS** |

*(On `spark-b`, `f8sp-base-b3` -> `f8sp-opt-b` also moved 2.03 bpw 8,192 prefill from `1,926.7` to `2,159.3 tok/s`, **+12.1%**.)*

### 2. Mistral Small 4 119B EXL3 3.03 bpw (`spark-b`, matched jobs `f8sp-base-b3` & `f8sp-opt-b`)

| Cell | Baseline `main` (`79176c9f`) | After (`f8sp-opt-b`) | ExLlamaV3 v1.6.6 (`f8sp-opt-b`) | Ratio (after / EXL3) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | --- |
| 7,680 prefill (C1) | 2,110.0 tok/s (3.640 s) | **2,109.9 tok/s** (3.640 s) | 2,148.7 tok/s (3.574 s) | **0.982x** | **PASS** |
| 7,680 decode (C1, 128 tok) | 45.85 tok/s | **46.13 tok/s** | 44.70 tok/s | **1.032x** | **PASS** |
| **8,192 prefill (C1)** | 1,835.4 tok/s (4.463 s, `0.852x`) | **2,107.8 tok/s** (3.887 s, **+14.8%**) | 2,153.0 tok/s (3.805 s) | **0.979x** | **PASS** |
| 8,192 decode (C1, 128 tok) | 45.73 tok/s | **45.85 tok/s** | 43.88 tok/s | **1.045x** | **PASS** |
| 1K C1 decode (`greedy_ok`) | 49.43 tok/s (wall 3.221 s) | **49.54 tok/s** (wall 3.222 s) | 46.36 tok/s (wall 3.299 s) | **1.069x** (wall **1.024x**) | **PASS** |
| 1K C2 decode (`greedy_ok`) | 71.07 tok/s (wall 4.799 s) | **71.55 tok/s** (wall 4.778 s) | 69.83 tok/s (wall 4.747 s) | **1.025x** (wall **0.994x**) | **PASS** |
| 1K C4 decode (`greedy_ok`) | 97.16 tok/s (wall 7.670 s) | **97.91 tok/s** (wall 7.656 s) | 97.04 tok/s (wall 7.422 s) | **1.009x** (wall **0.969x**) | **PASS** |

### 3. Mistral Small 4 119B EXL3 4.03 bpw (`spark-b`, matched jobs `f8sp-base-b3` & `f8sp-opt-b`)

| Cell | Baseline `main` (`79176c9f`) | After (`f8sp-opt-b`) | ExLlamaV3 v1.6.6 (`f8sp-opt-b`) | Ratio (after / EXL3) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | --- |
| 7,680 prefill (C1) | 2,027.1 tok/s (3.789 s) | **2,033.8 tok/s** (3.776 s) | 2,065.7 tok/s (3.718 s) | **0.985x** | **PASS** |
| 7,680 decode (C1, 128 tok) | 42.12 tok/s | **42.34 tok/s** | 42.20 tok/s | **1.003x** | **PASS** |
| **8,192 prefill (C1)** | 1,771.7 tok/s (4.624 s, `0.854x`) | **2,030.8 tok/s** (4.034 s, **+14.6%**) | 2,074.2 tok/s (3.949 s) | **0.979x** | **PASS** |
| 8,192 decode (C1, 128 tok) | 42.24 tok/s | **42.06 tok/s** | 41.46 tok/s | **1.014x** | **PASS** |
| 1K C1 decode (`greedy_ok`) | 44.98 tok/s (wall 3.511 s) | **44.95 tok/s** (wall 3.515 s) | 43.63 tok/s (wall 3.505 s) | **1.030x** (wall **0.997x**) | **PASS** |
| 1K C2 decode (`greedy_ok`) | 63.69 tok/s (wall 5.282 s) | **64.35 tok/s** (wall 5.240 s) | 63.33 tok/s (wall 5.188 s) | **1.016x** (wall **0.990x**) | **PASS** |
| 1K C4 decode (`greedy_ok`) | 86.57 tok/s (wall 8.453 s) | **85.43 tok/s** (wall 8.535 s) | 85.91 tok/s (wall 8.238 s) | **0.994x** (wall **0.965x**) | **PASS** |

## Quality Gate Verification (`spark`, `--gpu-functional --mem 48G`, job `f8sp-qgate-spark2`)

Scored 2.03 bpw (`c6936380…`) at default `chunk = 0` (4,096-row chunks, exercising the expanded 8,192 band on chunk 2 of `depth`) against F8's committed ExLlamaV3 v1.6.6 reference dumps (`~/.local/share/llmp/m35-f8/qg-exl3-2/exl3-{short,depth}-c{0,512,64,8}.jsonl`) under unchanged F8 bounds (`bounds-short-exl3-2.json`: PPL `<= 1.0%`, mean `|dNLL| <= 0.095`, hard `<= 7`; `bounds-depth-exl3-2.json`: PPL `<= 1.0%`, mean `|dNLL| <= 0.069`, hard `<= 14`):

| Phase | Reference | Targets | PPL delta % | mean \|dNLL\| | Hard (0.5 nat) | Near-tie | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `short` (`chunk = 0`) | `exl3-short-c0` | 1,023 | -0.1613% | 0.06625 | 2 | 21 | **PASS** |
| `short` (`chunk = 0`) | `exl3-short-c512` | 1,023 | +0.0738% | 0.05905 | 0 | 28 | **PASS** |
| `short` (`chunk = 0`) | `exl3-short-c64` | 1,023 | -0.1620% | 0.06810 | 3 | 24 | **PASS** |
| `short` (`chunk = 0`) | `exl3-short-c8` | 1,023 | -0.1433% | 0.06559 | 0 | 27 | **PASS** |
| `depth` (`chunk = 0`) | `exl3-depth-c0` | 8,191 | -0.0833% | 0.05217 | 11 | 213 | **PASS** |
| `depth` (`chunk = 0`) | `exl3-depth-c512` | 8,191 | +0.0933% | 0.05264 | 5 | 242 | **PASS** |
| `depth` (`chunk = 0`) | `exl3-depth-c64` | 8,191 | -0.0052% | 0.05371 | 7 | 219 | **PASS** |
| `depth` (`chunk = 0`) | `exl3-depth-c8` | 8,191 | +0.1609% | 0.05514 | 6 | 237 | **PASS** |

## Unit Tests & Checks

- **Workstation (`cpu`):** `components_test --gtest_filter="*Mla*"` — **17/17 PASS**, including updated `MlaMeasuredPrefillFollowsTheTable` (`Seg(0, 4096, 4096, 8192, 4096)` expanded, `Seg(0, 4096, 8192, 12288, 4096)` absorbed).
- **Workstation (`native`, RTX 3080 Ti):** `exl3_selected_test` — **20/20 PASS** (1 expected GB10-only skip: `AutomaticPairedProductsNeedQualificationAcrossTheCompleteRegistry`).
- **Lint:** `python3 tools/llmp_headers.py`, `python3 tools/llmp_boundaries.py`, and `git diff --check` — all clean.

## Commands & Provenance

- **Spark builds:** `spark-job start --name f8sp-build-opt --shared --owner f8sp` (`spark:~/src/llmp-f8sp`) and `f8sp-build-opt-b` (`spark-b:~/src/llmp-f8sp`): `mise run build -- spark-native --target llmp-runtime`.
- **Spark exclusive timing:** `f8sp-opt-spark` (`spark`, `--gpu --owner f8sp`, 2.03 bpw native + single-load ExLlamaV3 v1.6.6) and `f8sp-opt-b` (`spark-b`, `--gpu --owner f8sp`, 2.03/3.03/4.03 bpw native + single-load ExLlamaV3 v1.6.6 3.03/4.03 bpw).
- **Spark Q-gate:** `f8sp-qgate-spark2` (`spark`, `--gpu-functional --mem 48G --owner f8sp`), scoring `prompts-{short,depth}.json` with `chunk = 0` via `native.py serve` + `tools/reference/logits.py openai` and comparing via `tools/reference/logits.py compare`.
