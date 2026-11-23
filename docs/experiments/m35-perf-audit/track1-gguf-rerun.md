<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Interleaved ABBA D-142 Qualification Reruns (GGUF vs `llama.cpp v1.0.0`)

Date: 2026-11-23  
Host: `spark` (NVIDIA GB10, `spark-c4e2`, `--gpu` exclusive folded jobs, `--owner track1-gguf`)  
Comparator: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `version: 1.0.0-dev (build 12359, commit b1b770d90)`), `-ngl 999 -fa on -ctk f16 -ctv f16`  
Candidate: `llmp-runtime` (`spark-native` build from `~/src/llmp-track1-gguf` at `main` `0ae37a53`, job `track1-build`, `rc 0`; note: `src/kernels/ggml/lower.cc` required adding `.sign_bits = {}` to four `InputSlot` designated initializers on `spark` to satisfy `-Werror,-Wmissing-designated-field-initializers`), `kv_cache_encoding = "f16"`, model default `prefill_chunk`  

## Protocol & Controls (D-142)

- **Interleaving:** 2 ABBA blocks (`native`, `llama`, `llama`, `native`, `native`, `llama`, `llama`, `native` = 4 arms per engine, 8 arms total) folded into a single `--gpu` exclusive `spark-job` per model.
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every `speed` and `batch` arm. Fresh `data_dir` per native arm. `llama-server` `bench.py` requests pass `"cache_prompt": false`; verified `timings.cache_n == 0` across every `llama-server` `speed.json` row (0 violations across all 4 models).
- **Prompts & lengths:** Exact GGUF token IDs (`collect_reference prepare` on `m3-reference-corpus.txt`, SHA-256 `55381941…`, no BOS, 12,000 IDs).
  - `speed` (`--slots 1 --context 16384`): `--depths 8192 --gen 128 --gen-long 512 --warmup`, `--repeats 2` for `kimi-linear` (8 observations/engine) and `--repeats 3` for `phi35`, `gemma-e2b`, `go20b` (12 observations/engine). `decode_8k` uses the `128 -> 512` slope (`decode_slope_tok_s`).
  - `batch` (`--slots 4 --context 4096` native, `-c 6144 -np 4` llama): `--cells 1,2,4 --prompt 1024 --gen 128` (4 observations/cell/engine). Whole-request wall throughput is reported as `wall_tok_s = total_generated_tokens / wall_s` alongside `wall_s`.
- **Uncertainty & status rule:** Mean, sample std, min–max range, and 95% Student-t CI (`n-1` df) per engine; geometric-mean ratio (`llmp / ref`) with log-space 95% CI.
  - `faster`: 95% CI lower bound `> 1.000×`
  - `parity`: 95% CI overlaps `1.000×` (with mean `>= 1.000×`)
  - `slower`: 95% CI upper bound `< 1.000×` or ratio mean `< 1.000×`
  - `unresolved`: invalid/failed/missing or `greedy_ok=false` blocking qualification.

## Summary Verdict

| Model | Raw Job ID | `greedy_ok` | Cells `faster` | Cells `< 1.000×` / `parity` | D-142 Qualification |
| --- | --- | --- | --- | --- | --- |
| `kimi-linear-48b-a3b-instruct-q8_0` | `track1-kimi` (`rc 0`) | `true` | **8/8** (`1.047×–2.069×`) | 0 | **QUALIFIED** |
| `phi35-mini-instruct-q8_0` | `track1-phi35-r2` (`rc 0`) | `true` | 2/8 (`prefill_8k`, `decode_8k`) | `c4_decode` `0.972×`, `c4_wall_tok_s` `0.947×`, `c1_decode` `0.986×`, `c1_wall` `0.998×`, `c2_wall` `0.981×`, `c2_decode` `1.002×` | **NOT QUALIFIED** |
| `gemma-4-e2b-it-q8_0` | `track1-e2b` (`rc 0`) | **`false`** (C4 req 2 in 2/4 arms) | 3/8 (`decode_8k`, `c1_decode`, `c1_wall`) | `prefill_8k` `0.857×` (`slower`), C2/C4 `parity` | **NOT QUALIFIED** |
| `gpt-oss-20b-mxfp4` | `track1-go20b` (`rc 0`) | **`false`** (C4 req 0 in 4/4 arms) | **8/8** (`1.060×–1.257×`) | 0 speed misses, but `greedy_ok=false` | **NOT QUALIFIED** |

> Note: `track1-phi35` (`--timeout 900`) timed out on Arm 8/8 and was re-run cleanly from scratch as `track1-phi35-r2` (`--timeout 1200`, `rc 0`).

---

## 1. `kimi-linear-48b-a3b-instruct-q8_0` (`track1-kimi`, `rc 0`)

- **Artifact:** `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07`
- **GGUF:** `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf`
- **Schedule:** 2 ABBA blocks, 2 `speed` repeats/arm (`n=8` speed, `n=4` batch)
- **Batch tokens:** `{C1: 128, C2: 256, C4: 512}` identical on both engines; `greedy_ok = true`.

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 2657.07 ± 6.46 [2648.16–2666.08] | 1284.36 ± 10.80 [1261.34–1296.16] | **2.069×** [2.056, 2.082] | `faster` |
| `decode_8k` (tok/s) | 56.77 ± 0.31 [56.38–57.13] | 54.26 ± 1.20 [53.16–56.13] | **1.047×** [1.028, 1.066] | `faster` |
| `c1_decode` (tok/s) | 57.16 ± 0.03 [57.14–57.20] | 54.26 ± 1.05 [53.11–55.62] | **1.054×** [1.022, 1.086] | `faster` |
| `c2_decode` (tok/s) | 74.76 ± 0.11 [74.64–74.89] | 70.12 ± 1.81 [68.31–72.54] | **1.066×** [1.023, 1.112] | `faster` |
| `c4_decode` (tok/s) | 89.60 ± 0.24 [89.31–89.89] | 85.60 ± 1.54 [84.51–87.88] | **1.047×** [1.018, 1.076] | `faster` |
| `c1_wall_tok_s` (tok/s) | 45.89 ± 0.05 [45.84–45.96] | 40.40 ± 0.54 [39.81–41.11] | **1.136×** [1.113, 1.159] | `faster` |
| `c2_wall_tok_s` (tok/s) | 56.91 ± 0.09 [56.84–57.04] | 48.27 ± 0.58 [47.77–49.12] | **1.179×** [1.159, 1.200] | `faster` |
| `c4_wall_tok_s` (tok/s) | 65.06 ± 0.12 [64.92–65.17] | 55.52 ± 0.61 [55.08–56.41] | **1.172×** [1.154, 1.190] | `faster` |

Wall times (`wall_s`): C1 `2.790s` vs `3.169s`, C2 `4.498s` vs `5.304s`, C4 `7.869s` vs `9.222s`.

---

## 2. `phi35-mini-instruct-q8_0` (`track1-phi35-r2`, `rc 0`)

- **Artifact:** `4f47e455caf572075471729934375caf9b187b153440a280ca4fc78fa7f14665` (imported from staged GGUF)
- **GGUF:** `bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17/Phi-3.5-mini-instruct-Q8_0.gguf`
- **Schedule:** 2 ABBA blocks, 3 `speed` repeats/arm (`n=12` speed, `n=4` batch)
- **Batch tokens:** `{C1: 128, C2: 256, C4: 512}` identical on both engines; `greedy_ok = true`.

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 4823.09 ± 19.57 [4792.38–4853.44] | 2820.21 ± 76.57 [2695.54–2884.58] | **1.711×** [1.679, 1.743] | `faster` |
| `decode_8k` (tok/s) | 29.21 ± 0.04 [29.14–29.27] | 28.51 ± 0.27 [28.08–28.75] | **1.024×** [1.018, 1.031] | `faster` |
| `c1_decode` (tok/s) | 48.35 ± 0.12 [48.19–48.48] | 49.05 ± 0.86 [48.20–50.04] | **0.986×** [0.956, 1.017] | `slower` |
| `c2_decode` (tok/s) | 84.24 ± 0.22 [84.05–84.45] | 84.12 ± 1.37 [82.91–85.72] | **1.002×** [0.980, 1.024] | `parity` |
| `c4_decode` (tok/s) | 130.71 ± 0.69 [129.70–131.27] | 134.49 ± 2.28 [131.78–137.12] | **0.972×** [0.951, 0.994] | `slower` |
| `c1_wall_tok_s` (tok/s) | 45.06 ± 0.09 [44.97–45.16] | 45.16 ± 0.75 [44.40–46.04] | **0.998×** [0.972, 1.024] | `slower` |
| `c2_wall_tok_s` (tok/s) | 75.03 ± 0.19 [74.84–75.21] | 76.46 ± 1.16 [75.43–77.85] | **0.981×** [0.962, 1.002] | `slower` |
| `c4_wall_tok_s` (tok/s) | 109.51 ± 0.46 [108.84–109.84] | 115.62 ± 1.65 [113.67–117.53] | **0.947×** [0.930, 0.965] | `slower` |

Wall times (`wall_s`): C1 `2.841s` vs `2.835s`, C2 `3.412s` vs `3.349s`, C4 `4.675s` vs `4.429s`.

---

## 3. `gemma-4-e2b-it-q8_0` (`track1-e2b`, `rc 0`)

- **Artifact:** `9054be0758c91fedbb83d4747d8bf257d8d5fb81a16e3f7fdb4f1067b5e73c21` (imported from staged GGUF)
- **GGUF:** `unsloth/gemma-4-E2B-it-GGUF@0314792d/gemma-4-E2B-it-Q8_0.gguf`
- **Schedule:** 2 ABBA blocks, 3 `speed` repeats/arm (`n=12` speed, `n=4` batch)
- **Batch tokens & greedy check:** `C1: 128`, `C2: 192` (EOS early stop on both), `C4: 345` (`native`) vs `448` (`llama`). **`greedy_ok = false`**: in `arm_03_native` and `arm_04_native`, C4 request 2 parted at token 0 (`solo_margin = 0.7978 > 0.5`, `first_delta = 0.3132`).

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 20086.26 ± 315.73 [19197.46–20352.25] | 23436.19 ± 184.12 [23182.80–23814.10] | **0.857×** [0.849, 0.865] | `slower` |
| `decode_8k` (tok/s) | 76.63 ± 0.18 [76.36–76.90] | 73.21 ± 2.18 [70.69–75.50] | **1.047×** [1.027, 1.068] | `faster` |
| `c1_decode` (tok/s) | 78.68 ± 0.45 [78.37–79.34] | 72.86 ± 2.16 [70.35–74.80] | **1.080×** [1.023, 1.141] | `faster` |
| `c2_decode` (tok/s) | 103.99 ± 0.65 [103.36–104.80] | 103.26 ± 3.22 [99.49–107.08] | **1.007×** [0.951, 1.067] | `parity` |
| `c4_decode` (tok/s) | 153.33 ± 6.63 [147.36–159.54] | 145.53 ± 1.12 [144.22–146.94] | **1.053×** [0.992, 1.117] | `parity` (with `greedy_ok=false`) |
| `c1_wall_tok_s` (tok/s) | 75.11 ± 0.40 [74.88–75.71] | 68.76 ± 1.91 [66.54–70.52] | **1.093×** [1.038, 1.150] | `faster` |
| `c2_wall_tok_s` (tok/s) | 95.43 ± 0.55 [94.86–96.10] | 92.32 ± 2.32 [90.03–94.73] | **1.034×** [0.988, 1.082] | `parity` |
| `c4_wall_tok_s` (tok/s) | 131.60 ± 6.13 [126.19–137.18] | 127.56 ± 0.85 [126.61–128.64] | **1.031×** [0.966, 1.100] | `parity` (with `greedy_ok=false`) |

Wall times (`wall_s`): C1 `1.704s` vs `1.863s`, C2 `2.012s` vs `2.081s`, C4 `2.452s` (345 tokens) vs `3.512s` (448 tokens).

---

## 4. `gpt-oss-20b-mxfp4` (`track1-go20b`, `rc 0`)

- **Artifact:** `c6e2d930fe69a23fc0e8d53f7c9be98a7924c7380c1ddf280f06b6f71c964465`
- **GGUF:** `ggml-org/gpt-oss-20b-GGUF@ef9b12f2/gpt-oss-20b-MXFP4.gguf`
- **Schedule:** 2 ABBA blocks, 3 `speed` repeats/arm (`n=12` speed, `n=4` batch)
- **Batch tokens & greedy check:** `{C1: 128, C2: 256, C4: 512}` identical on both engines, **but `greedy_ok = false`**: in all 4/4 native arms (`arm_00_native`, `arm_03_native`, `arm_04_native`, `arm_07_native`), C4 request 0 parted at token 68 (`solo_margin = 1.3460 > 0.5`, `first_delta = 0.0`).

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] | D-142 Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 5075.77 ± 15.30 [5042.55–5103.57] | 4360.18 ± 29.33 [4317.11–4402.62] | **1.164×** [1.160, 1.168] | `faster` |
| `decode_8k` (tok/s) | 75.17 ± 0.29 [74.75–75.68] | 70.96 ± 1.78 [68.49–74.32] | **1.060×** [1.043, 1.077] | `faster` |
| `c1_decode` (tok/s) | 79.02 ± 0.14 [78.89–79.18] | 73.63 ± 2.21 [72.24–76.93] | **1.073×** [1.025, 1.125] | `faster` |
| `c2_decode` (tok/s) | 110.34 ± 0.55 [109.63–110.96] | 98.11 ± 1.78 [96.40–99.76] | **1.125×** [1.086, 1.164] | `faster` |
| `c4_decode` (tok/s) | 157.59 ± 0.79 [156.59–158.48] | 125.38 ± 1.90 [123.23–127.84] | **1.257×** [1.223, 1.291] | `faster` (`greedy_ok=false`) |
| `c1_wall_tok_s` (tok/s) | 68.92 ± 0.09 [68.84–69.04] | 63.92 ± 1.77 [62.80–66.55] | **1.079×** [1.034, 1.125] | `faster` |
| `c2_wall_tok_s` (tok/s) | 92.17 ± 0.41 [91.64–92.60] | 82.47 ± 1.08 [81.55–84.00] | **1.118×** [1.093, 1.143] | `faster` |
| `c4_wall_tok_s` (tok/s) | 122.80 ± 0.53 [122.08–123.35] | 99.68 ± 1.87 [98.32–102.41] | **1.232×** [1.196, 1.269] | `faster` (`greedy_ok=false`) |

Wall times (`wall_s`): C1 `1.857s` vs `2.004s`, C2 `2.777s` vs `3.104s`, C4 `4.169s` vs `5.138s`.
