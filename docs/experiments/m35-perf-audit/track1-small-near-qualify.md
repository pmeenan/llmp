<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Small Near-Qualify D-142 Sweep (`d947a6cf`)

Date: 2026-11-26  
Host: `spark` (`spark-c4e2`), `--gpu` exclusive job `track1-small-near-qual1` (ticket `4615`, `--timeout 10800`, start `06:25:31-05:00`, end `07:25:55-05:00`, `rc 0`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track1-small-near-qual1/log`  
Candidate: prebuilt AArch64 `cross` `llmp-runtime` (`/tmp/llmp-main/cf7e8d91/llmp-runtime`, `sha256: c9f60245e4dddc428b02adb36d48337fccf0343f7149ccb4d68e34848c1d41e2`, identical C++/CUDA runtime code to HEAD `d947a6cfb049faaf14db446b5df8f69a3d92afd2`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for Phase 1 `speed` and `-np 4` for Phase 2 `batch`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96 --ignore-eos`, with `--blocks 9 --context 8192 --ref-context 8192 --max-context 8192` for `command-r7b-12-2024-q8_0`, `--blocks 5` for `gemma-3-4b-it-qat-q4_0`, and `--blocks 4` for `gemma-4-12b-it-q4_k_m`. Page cache dropped before the job by `spark-job --gpu` (`MemFree 116.4G -> 118.0G`, `Cached 1.8G -> 0.2G`) and via `sudo -n /usr/local/sbin/llmp-drop-caches` before each model.
- **Prompts & lengths:** Exact GGUF token IDs (`/app/llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `corpus-1facc957.md`, 16,384 IDs per model), `depth=8192` (`7936` via `--max-context 8192` for `command-r7b-12-2024-q8_0`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Controls:** `cache_n_violations = 0` on all 3 models; `greedy_ok = true` on `command-r7b-12-2024-q8_0` and `gemma-3-4b-it-qat-q4_0`, and `greedy_ok = false` on `gemma-4-12b-it-q4_k_m` (`batch_b1_llmp_1 c2`, `batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2`, `batch_b1_llmp_4 c4`).

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Findings (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `command-r7b-12-2024-q8_0` | `track1-small-near-qual1` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-near-qual1/log` | `9/9` | **`true`** | `0` | `8 / 0 / 0` | None | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `gemma-3-4b-it-qat-q4_0` | `track1-small-near-qual1` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-near-qual1/log` | `5/5` | **`true`** | `0` | `6 / 0 / 2` | `c4_decode` (`0.9749×` `[0.9072, 1.0476]`, `unresolved`); `c4_wall_tok_s` (`1.0364×` `[0.9782, 1.0981]`, `unresolved`) | **`NOT_QUALIFIED`** | `kUnresolved` |
| `gemma-4-12b-it-q4_k_m` | `track1-small-near-qual1` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-near-qual1/log` | `1/4` | `false` | `0` | `2 / 0 / 6` | `c4_decode` Block 1 `0.9291× < 0.9600×` (`early_stop_block1`); `greedy_ok=false` on `b1_llmp_{1,4}` `c2`/`c4` | **`NOT_QUALIFIED (early_stop_block1)`** | `kUnresolved` |

---

## 1. `command-r7b-12-2024-q8_0` — **`QUALIFIED`** (`8/8 faster`, `0 slower`, `0 unresolved`, `n=9`)

- **Artifact:** `05a9ea5c1ffd9400069916bc4ee43dab73b8d06a9a0b51a50755d4ee1de1b992`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f/c4ai-command-r7b-12-2024-Q8_0.gguf` (`7.95 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 3738.93 ± 18.02 | 2767.73 ± 13.92 | **1.3509×** | [1.3443, 1.3575] | 0.0294 | `faster` |
| `decode_7936` | decode | 24.82 ± 0.04 | 23.93 ± 0.22 | **1.0372×** | [1.0308, 1.0437] | 0.0263 | `faster` |
| `c1_decode` | decode | 26.94 ± 0.03 | 25.83 ± 0.20 | **1.0428×** | [1.0375, 1.0480] | 0.0215 | `faster` |
| `c2_decode` | decode | 51.94 ± 0.10 | 49.95 ± 0.62 | **1.0399×** | [1.0330, 1.0468] | 0.0238 | `faster` |
| `c4_decode` | decode | 95.37 ± 0.16 | 90.54 ± 1.31 | **1.0534×** | [1.0446, 1.0623] | 0.0383 | `faster` |
| `c1_wall_tok_s` | wall | 25.38 ± 0.02 | 24.09 ± 0.18 | **1.0536×** | [1.0483, 1.0590] | 0.0229 | `faster` |
| `c2_wall_tok_s` | wall | 46.20 ± 0.08 | 43.87 ± 0.38 | **1.0532×** | [1.0483, 1.0581] | 0.0194 | `faster` |
| `c4_wall_tok_s` | wall | 77.41 ± 0.11 | 72.13 ± 0.79 | **1.0733×** | [1.0666, 1.0799] | 0.0252 | `faster` |

---

## 2. `gemma-3-4b-it-qat-q4_0` — **`NOT_QUALIFIED`** (`6/8 faster`, `0 slower`, `2 unresolved`, `n=5`)

- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/gemma-3-4b-it-qat-Q4_0.gguf` (`2.35 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 6601.37 ± 26.77 | 6484.64 ± 56.53 | **1.0180×** | [1.0094, 1.0267] | 0.0166 | `faster` |
| `decode_8k` | decode | 508.78 ± 34.68 | 76.78 ± 0.28 | **6.6134×** | [6.2852, 6.9586] | 0.7018 | `faster` |
| `c1_decode` | decode | 134.03 ± 3.84 | 72.50 ± 1.48 | **1.8482×** | [1.7935, 1.9046] | 0.1048 | `faster` |
| `c2_decode` | decode | 147.13 ± 10.69 | 124.41 ± 2.17 | **1.1798×** | [1.0882, 1.2791] | 0.1739 | `faster` |
| `c4_decode` | decode | 198.84 ± 14.53 | 203.47 ± 3.02 | **0.9749×** | [0.9072, 1.0476] | 0.1244 | `unresolved` |
| `c1_wall_tok_s` | wall | 115.76 ± 2.89 | 65.19 ± 1.23 | **1.7754×** | [1.7307, 1.8213] | 0.0837 | `faster` |
| `c2_wall_tok_s` | wall | 124.27 ± 7.88 | 104.88 ± 1.52 | **1.1828×** | [1.1008, 1.2709] | 0.1550 | `faster` |
| `c4_wall_tok_s` | wall | 161.33 ± 9.64 | 155.41 ± 1.96 | **1.0364×** | [0.9782, 1.0981] | 0.1033 | `unresolved` |

---

## 3. `gemma-4-12b-it-q4_k_m` — **`NOT_QUALIFIED (early_stop_block1)`** (`1/4` blocks)

- **Artifact:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf` (`6.63 GiB`)
- **Early-stop reasons:** `c4_decode` Block 1 ratio `0.9291× < fail_fast 0.9600×` (`77.00 ± 3.40` vs `82.84 ± 0.61` tok/s), and `greedy_ok=false` on `batch_b1_llmp_1 c2`, `batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2`, `batch_b1_llmp_4 c4`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2241.97 ± 12.79 | 1998.59 ± 12.16 | **1.1218×** | [1.1064, 1.1374] | 0.0208 | `faster` |
| `decode_8k` | decode | 80.53 ± 3.51 | 27.28 ± 0.48 | **2.9496×** | [2.7920, 3.1160] | 0.2471 | `faster` |
| `c1_decode` | decode | 45.41 ± 0.22 | 27.98 ± 0.18 | **1.6227×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 74.39 ± 3.90 | 48.49 ± 0.52 | **1.5332×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 77.00 ± 3.40 | 82.84 ± 0.61 | **0.9291×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 39.17 ± 0.15 | 24.77 ± 0.01 | **1.5814×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 58.48 ± 2.54 | 39.82 ± 0.19 | **1.4681×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 61.27 ± 2.16 | 60.23 ± 0.55 | **1.0170×** | - | 0.0000 | `unresolved` |
