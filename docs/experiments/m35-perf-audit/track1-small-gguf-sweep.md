<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Small GGUF D-142 Sweep (`24cc4c27`)

Date: 2026-11-25  
Host: `spark-b` (`spark-56f5`), `--gpu` exclusive job `track1-sgguf-swp3` (ticket `4379`, `--timeout 5400`, GPU acquired `09:49:04`, end `10:41:33`, `rc 0`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track1-sgguf-swp3/log`  
Candidate: `llmp-runtime` (workstation `cross` build on `24cc4c27`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for Phase 1 `speed` and `-np 4` for Phase 2 `batch`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96`, with `--blocks 9` for `command-r7b-12-2024-q8_0` (`--max-context 8192`) and `gemma-3-4b-it-qat-q4_0`, and `--blocks 5` for `llama-3.2-1b-instruct-q4_k_m`. Page cache dropped before the job by `spark-job --gpu` (`MemFree 106.6G -> 117.6G`, `Cached 11.2G -> 0.2G`).
- **Prompts & lengths:** Exact GGUF token IDs (`/app/llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model), `depth=8192` (`7936` via `--max-context 8192` for `command-r7b-12-2024-q8_0`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Controls:** `cache_n_violations = 0` and `greedy_ok = true` on all 3 models across all completed blocks.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `command-r7b-12-2024-q8_0` | `track1-sgguf-swp3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-sgguf-swp3/log` | `9/9` | **`true`** | `0` | `7 / 0 / 1` | `decode_7936` (`1.0029×` `[0.9947, 1.0113]`, `unresolved`) | **`NOT_QUALIFIED`** | `kUnresolved` |
| `gemma-3-4b-it-qat-q4_0` | `track1-sgguf-swp3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-sgguf-swp3/log` | `1/9` | **`true`** | `0` | `2 / 0 / 6` | `c4_decode` Block 1 `0.9066× < 0.9600×` (`early_stop_block1`) | **`NOT_QUALIFIED (early_stop_block1)`** | `kUnresolved` |
| `llama-3.2-1b-instruct-q4_k_m` | `track1-sgguf-swp3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-sgguf-swp3/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `prefill_8k` (`0.9975×` `[0.9697, 1.0262]`, `unresolved`) | **`NOT_QUALIFIED`** | `kSlower` → **`kUnresolved`** |

---

## 1. `command-r7b-12-2024-q8_0` — **`NOT_QUALIFIED`** (`7/8 faster`, `decode_7936` `unresolved`, `n=9`)

- **Artifact:** `05a9ea5c1ffd9400069916bc4ee43dab73b8d06a9a0b51a50755d4ee1de1b992`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f/c4ai-command-r7b-12-2024-Q8_0.gguf` (`7.95 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 3700.30 ± 16.57 | 2746.91 ± 13.72 | **1.3471×** | [1.3410, 1.3532] | 0.0269 | `faster` |
| `decode_7936` | decode | 23.80 ± 0.03 | 23.73 ± 0.26 | **1.0029×** | [0.9947, 1.0113] | 0.0284 | `unresolved` |
| `c1_decode` | decode | 25.89 ± 0.03 | 25.27 ± 0.21 | **1.0248×** | [1.0186, 1.0310] | 0.0244 | `faster` |
| `c2_decode` | decode | 50.30 ± 0.27 | 48.57 ± 0.64 | **1.0357×** | [1.0258, 1.0458] | 0.0384 | `faster` |
| `c4_decode` | decode | 92.56 ± 0.42 | 88.47 ± 1.43 | **1.0464×** | [1.0386, 1.0542] | 0.0336 | `faster` |
| `c1_wall_tok_s` | wall | 24.44 ± 0.04 | 23.58 ± 0.19 | **1.0368×** | [1.0307, 1.0428] | 0.0239 | `faster` |
| `c2_wall_tok_s` | wall | 44.90 ± 0.21 | 42.65 ± 0.39 | **1.0526×** | [1.0452, 1.0602] | 0.0282 | `faster` |
| `c4_wall_tok_s` | wall | 75.47 ± 0.34 | 70.50 ± 0.89 | **1.0706×** | [1.0636, 1.0776] | 0.0292 | `faster` |

---

## 2. `gemma-3-4b-it-qat-q4_0` — **`NOT_QUALIFIED (early_stop_block1)`** (`1/9` blocks)

- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/gemma-3-4b-it-qat-Q4_0.gguf` (`2.35 GiB`)
- **Early-stop reason:** `c4_decode` Block 1 ratio `0.9066× < fail_fast 0.9600×` (`185.02 ± 8.12` vs `204.13 ± 11.07` tok/s).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 6659.16 ± 22.20 | 6414.42 ± 40.07 | **1.0382×** | [1.0355, 1.0408] | 0.0114 | `faster` |
| `decode_8k` | decode | 121.07 ± 29.07 | 71.49 ± 1.21 | **1.6642×** | [1.5217, 1.8200] | 0.6856 | `faster` |
| `c1_decode` | decode | 91.55 ± 0.56 | 74.14 ± 0.52 | **1.2347×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 145.09 ± 3.95 | 126.38 ± 2.64 | **1.1479×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 185.02 ± 8.12 | 204.13 ± 11.07 | **0.9066×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 82.88 ± 0.37 | 66.31 ± 0.06 | **1.2498×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 122.47 ± 3.43 | 106.28 ± 1.37 | **1.1522×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 151.60 ± 4.68 | 155.29 ± 6.33 | **0.9764×** | - | 0.0000 | `unresolved` |

---

## 3. `llama-3.2-1b-instruct-q4_k_m` — **`NOT_QUALIFIED`** (`7/8 faster`, `0 slower`, `prefill_8k` `unresolved`, `n=5`)

- **Artifact:** `5f39b0ad2b9bc76c5bb3dd63a80e67a485f7a4b16540f34dc82ce4af212611d2`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (`0.75 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 19880.63 ± 49.34 | 19939.62 ± 649.46 | **0.9975×** | [0.9697, 1.0262] | 0.0544 | `unresolved` |
| `decode_8k` | decode | 347.89 ± 16.55 | 172.40 ± 6.97 | **2.0176×** | [1.9181, 2.1222] | 0.1956 | `faster` |
| `c1_decode` | decode | 315.86 ± 5.11 | 190.40 ± 9.75 | **1.6607×** | [1.5864, 1.7385] | 0.1420 | `faster` |
| `c2_decode` | decode | 477.54 ± 18.05 | 343.97 ± 13.10 | **1.3883×** | [1.3445, 1.4335] | 0.0874 | `faster` |
| `c4_decode` | decode | 618.57 ± 33.23 | 545.18 ± 20.11 | **1.1338×** | [1.0652, 1.2067] | 0.1404 | `faster` |
| `c1_wall_tok_s` | wall | 283.02 ± 4.01 | 178.64 ± 8.97 | **1.5860×** | [1.5131, 1.6623] | 0.1406 | `faster` |
| `c2_wall_tok_s` | wall | 406.14 ± 13.77 | 307.80 ± 10.48 | **1.3195×** | [1.2835, 1.3565] | 0.0715 | `faster` |
| `c4_wall_tok_s` | wall | 504.34 ± 22.44 | 459.55 ± 14.41 | **1.0969×** | [1.0426, 1.1541] | 0.1111 | `faster` |
