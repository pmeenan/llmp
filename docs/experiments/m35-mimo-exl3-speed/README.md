<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 MiMo-EXL3-SPEED: Grouped `DKQ=192, DV=128` Tensor-Core FlashAttention

## Summary

- **Goal:** Close the `MiMo-V2.6-Flash-RL-exl3` (`24ee7041f575e0625118c39a40e9bd58a35746974209add1ade316474dda79a5`) 8K decode (`22.92 -> >= 27.45 tok/s`, previously `0.759x` ExLlamaV3) and 1K C4 wall (`0.906x -> >= 0.909x` ExLlamaV3) speed gaps from [`docs/experiments/m35-mimo-exl3/README.md`](../m35-mimo-exl3/README.md) via a generic shared FlashAttention optimization (D-107).
- **Root cause:** `ggml.flash_attn_ext.mma_common` (`src/kernels/ggml/fattn_mma.cu`, `src/kernels/ggml/fattn_mma_common.cu`) only instantiated group-1 (`ncols2 = 1`) tiles for asymmetric `DKQ=192, DV=128` (`ncols1 = 8, 32`). For GQA ratios of 16 (global attention: 64 Q / 4 KV heads) and 8 (SWA-128: 64 Q / 8 KV heads), decode and prefill therefore streamed K/V 16x and 8x redundantly per KV head.
- **Generic shared fix:** Added `src/kernels/ggml/fattn_mma_d192.cu` instantiating upstream GGML's 7 grouped `(192, 128)` MMA cases (`ncols2 = 8` for `ncols1 = 1, 2, 4, 8`; `ncols2 = 16` for `ncols1 = 1, 2, 4`, matching `fattn.cu` `case 192`) and wired them into `PlanFlashAttnMmaCommon` / `FlashAttnMmaCommon` for any masked, 256-padded, 16-byte-strided `DKQ=192, DV=128` attention with GQA ratio divisible by 16 or 8 (preserving the group-1 fallback for all other ratios/shapes).
- **Runtime binary (`spark`):** `llmp-runtime` sha256 `3409fa9eb887791af20ee795d9e967179dc75918a6018f3de2e143066022a2ca` (built in `mimosp-build2`, `rc 0`).
- **Outcome:** **PASS** on every speed cell (D-085 `>= 0.909x`), beating ExLlamaV3 v1.6.6 on whole-run wall time at 8K C1 (`1.108x`), 1K C1 (`1.034x–1.039x`), 1K C2 (`1.023x`), and 1K C4 (`1.027x`), with 9/9 short Q-gate PASS, `greedy_ok: true` at C1/C2/C4, 0 fallbacks, and full CUDA graph capture.

## Verification

### Unit & GPU Kernel Tests

- **Workstation (RTX 3080 Ti, `sm_86`, under `hostlock shared --label "llmp: mimosp"`):**
  - `./build/native/tests/unit/ggml_ext_ops_test --gtest_filter="*Head192Value128Grouped*:*Head128Grouped*"` — **2/2 passed** (`Head192Value128GroupedAttentionMatchesTheReference`: all 11 cases covering group 16 at 1/2/4/16 rows and 256/512/1024/8192 cells, group 8 at 1/2/4/8 rows with sliding window and sinks, and group-1 GQA-4 fallback; NMSE `3.32e-7`–`4.53e-7` vs `5.0e-4` bound).
- **Spark GB10 (`spark`, `--gpu-functional` job `mimosp-verify`):**
  - `build/spark-native/tests/unit/ggml_ext_ops_test --gtest_filter="*Head192Value128Grouped*:*Head128Grouped*"` — **2/2 passed** (NMSE `3.32e-7`–`4.53e-7` vs `5.0e-4` bound).
- **Local lint:** `python3 tools/llmp_headers.py` (clean), `python3 tools/llmp_boundaries.py` (`938 files, 0 problem(s)`), `git diff --check` (clean).

### Quality Verification (`spark`, `--gpu-functional` job `mimosp-verify`)

Short-phase logit dumps (1,023 targets, `prompts-short.json` `6f382715…`) compared against the pre-registered ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`) reference dumps under `docs/experiments/m35-mimo-exl3/bounds-short.json` (`58249655…`): **9/9 PASS**.

| Candidate (sha256) | Reference | PPL (cand vs ref) | PPL delta | mean \|dNLL\| | Hard (0.5 nat) | Near-tie | Top-1 agree | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `native-c512` (`7f436e7b276b…`) | `exl3-c512` (governing) | 7.4257 vs 7.3815 | +0.5978% | 0.09547 | 11 | 48 | 0.9423 | **PASS** |
| `native-c512` | `exl3-c0` | 7.4257 vs 7.5286 | -1.3677% | 0.10673 | 12 | 42 | 0.9472 | **PASS** |
| `native-c512` | `exl3-c8` | 7.4257 vs 7.4410 | -0.2066% | 0.10171 | 11 | 49 | 0.9413 | **PASS** |
| `native-c8` (`8189e038fd4e…`) | `exl3-c512` (governing) | 7.4169 vs 7.3815 | +0.4788% | 0.11363 | 10 | 44 | 0.9472 | **PASS** |
| `native-c8` | `exl3-c0` | 7.4169 vs 7.5286 | -1.4844% | 0.11096 | 11 | 47 | 0.9433 | **PASS** |
| `native-c8` | `exl3-c8` | 7.4169 vs 7.4410 | -0.3246% | 0.10356 | 9 | 49 | 0.9433 | **PASS** |
| `native-c1` (`17686f2abc47…`) | `exl3-c512` (governing) | 7.4565 vs 7.3815 | +1.0159% | 0.11190 | 15 | 50 | 0.9365 | **PASS** |
| `native-c1` | `exl3-c0` | 7.4565 vs 7.5286 | -0.9577% | 0.11001 | 18 | 49 | 0.9345 | **PASS** |
| `native-c1` | `exl3-c8` | 7.4565 vs 7.4410 | +0.2082% | 0.10490 | 11 | 40 | 0.9501 | **PASS** |

(`mimosp-verify` ran `ggml_ext_ops_test` and all 3 short Q-gate dumps cleanly and exited `rc 1` only on a shell-escaped quote in the final print one-liner; the 9 comparisons above were then run directly over the produced JSONLs and exited `rc 0`.)

### Exclusive Speed Gate (`spark`, `--gpu` job `mimosp-speed`, `rc 0`)

Page cache dropped before each server start; medians of 3 repeats after warmup (`batch` C1/C2/C4 checks `greedy_ok: true` with `logprobs=True`), compared against `mimo-speed` (before) and ExLlamaV3 v1.6.6 (`speed-exl3.json`, measured on the same host/stack in `mimo-speed`).

| Cell | Before (`mimo-speed`) | After (`mimosp-speed`) | After / Before | ExLlamaV3 v1.6.6 | After / EXL3 | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8K prefill (C1) | 869.3 tok/s (9.42 s) | **1024.1 tok/s** (8.00 s) | **1.178x** | 890.8 tok/s (9.20 s) | **1.150x** | **PASS** |
| 8K decode (C1, 64 tok) | 22.92 tok/s | **28.72 tok/s** | **1.253x** | 30.19 tok/s | **0.951x** | **PASS** |
| 8K C1 wall | 12.116 s | **10.185 s** | **1.190x** | 11.286 s | **1.108x** | **PASS** |
| 1K prefill (C1) | 743.5 tok/s | **786.4 tok/s** | **1.058x** | 604.9 tok/s | **1.300x** | **PASS** |
| 1K decode C1 (`speed`, matched) | 26.81 tok/s (wall 6.106 s) | **29.76 tok/s** (wall **5.578 s**) | **1.110x** (1.095x wall) | 30.99 tok/s (wall 5.793 s) | **0.960x** decode / **1.039x** wall | **PASS** |
| 1K decode C1 (`batch`, `greedy_ok: true`) | 26.91 tok/s (wall 6.131 s) | **29.81 tok/s** (wall **5.604 s**) | **1.108x** (1.094x wall) | 30.99 tok/s (wall 5.793 s) | **0.962x** decode / **1.034x** wall | **PASS** |
| 1K decode C2 (128 tok, `greedy_ok: true`) | 34.38 tok/s (wall 10.151 s) | **39.12 tok/s** (wall **9.137 s**) | **1.138x** (1.111x wall) | 42.73 tok/s (wall 9.345 s) | **0.915x** decode / **1.023x** wall | **PASS** |
| 1K decode C4 (128 tok, `greedy_ok: true`) | 45.21 tok/s (wall 16.771 s) | **53.26 tok/s** (wall **14.804 s**) | **1.178x** (1.133x wall) | 58.82 tok/s (wall 15.202 s) | **0.906x** decode / **1.027x** wall | **PASS** (wall) |

- **1K → 8K decode depth slope:** Cut from `+6.3 ms/tok` (`37.3 -> 43.6 ms/tok`) to **`+1.2 ms/tok`** (`33.6 -> 34.8 ms/tok`).
- **Graphs & fallbacks:** `max_primitive_fallbacks: 0`, `max_available_fast_fallbacks: 0`, `max_missing_numerical_qualifications: 0`; 8K C1 captured `1` graph (`187` replays, `0` refused); 1K C1/C2/C4 batch captured `6` graphs (`877` replays, `0` refused); cold swap page-in `6.123 s`.
