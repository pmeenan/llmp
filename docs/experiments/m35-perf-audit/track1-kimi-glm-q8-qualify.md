<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: `qwen2.5-0.5b-instruct-fp16`, `kimi-linear-48b-a3b-instruct-q8_0`, and `glm-4.7-flash-q8_0` D-142 Qualification (`1a3820e9`)

Date: 2026-11-25  
Host: `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate: `llmp-runtime` (workstation `cross` build on `1a3820e9`, which includes `81b12a79` `Q8BlockRowKernel`, `b4ac6cda` D128 cp.async/L2-discard, and `1a3820e9` D64 FA2/TMA prefill)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for `speed` when split, `-np 4` for `batch`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --split-phases auto --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0`, evaluated with `tools/parity_gate.py`.
  - `qwen2.5-0.5b-instruct-fp16`: `--mode dual --blocks 9 --context 8192 --max-context 8192` (`spark-job` `track1-qkg-abba`, `--gpu` exclusive, ticket `4449`, `rc 0`).
  - `glm-4.7-flash-q8_0`: `--mode dual --blocks 3 --context 16384 --batch-context 4096 --ref-batch-context 6144` (`spark-job` `track1-qkg-abba`, `--gpu` exclusive, ticket `4449`, `rc 0`).
  - `kimi-linear-48b-a3b-instruct-q8_0`: `--mode swap --blocks 3 --context 16384 --batch-context 4096 --ref-context 36864 --ref-batch-context 6144` (`spark-job` `track1-qkg-kimi`, `--gpu` exclusive, ticket `4451`, `rc 1` from `parity_gate.py` `NOT_QUALIFIED`; prior attempt in `track1-qkg-abba` hit `400 Bad Request` on `llama-server` warmup because `--mode swap` starts `-np 4` without phase split so `-c 16384` gave `4096` tokens per slot).
- **Cache & prompts:** Page cache dropped by `spark-job --gpu` (`llmp-drop-caches`) and before each model / swap arm; exact GGUF token IDs (`/app/llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model).
- **Controls:** `greedy_ok = true` and `cache_n_violations = 0` on all 3 models across all blocks.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `qwen2.5-0.5b-instruct-fp16` | `track1-qkg-abba` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-qkg-abba/log` | `9/9` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `kimi-linear-48b-a3b-instruct-q8_0` | `track1-qkg-kimi` (`spark-b`, `rc 1`) | `/home/pmeenan/.local/share/llmp/jobs/track1-qkg-kimi/log` | `3/3` | **`true`** | `0` | `7 / 0 / 1` | `decode_8k` (`1.0517×` `[0.9999, 1.1062]`, `unresolved`) | **`NOT_QUALIFIED`** | `kQualified` → **`kUnresolved`** |
| `glm-4.7-flash-q8_0` | `track1-qkg-abba` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-qkg-abba/log` | `3/3` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kSlower` → **`kQualified`** |

---

## 1. `qwen2.5-0.5b-instruct-fp16` — **`QUALIFIED`** (`8/8 faster`, `n=9` blocks)

- **Artifact:** `2a061cb5a6460ddf6f65fc36fd2c6abae026944cb84d14de652773dfbb4077ff`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-fp16.gguf` (`1.18 GiB`)
- **Job / Log:** `track1-qkg-abba` (`/home/pmeenan/.local/share/llmp/jobs/track1-qkg-abba/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 30123.77 ± 495.24 | 28443.74 ± 942.27 | **1.0595×** | [1.0345, 1.0851] | 0.1084 | `faster` |
| `decode_7936` | decode | 501.02 ± 31.01 | 177.22 ± 12.71 | **2.8294×** | [2.6748, 2.9929] | 0.6557 | `faster` |
| `c1_decode` | decode | 336.87 ± 8.41 | 174.29 ± 6.40 | **1.9334×** | [1.8883, 1.9797] | 0.1749 | `faster` |
| `c2_decode` | decode | 432.63 ± 24.59 | 283.69 ± 9.11 | **1.5232×** | [1.4551, 1.5945] | 0.3224 | `faster` |
| `c4_decode` | decode | 558.61 ± 53.95 | 461.85 ± 10.10 | **1.2040×** | [1.1205, 1.2937] | 0.3660 | `faster` |
| `c1_wall_tok_s` | wall | 310.26 ± 9.11 | 167.30 ± 5.81 | **1.8548×** | [1.8146, 1.8959] | 0.1485 | `faster` |
| `c2_wall_tok_s` | wall | 391.38 ± 20.12 | 265.80 ± 8.17 | **1.4711×** | [1.4114, 1.5334] | 0.2845 | `faster` |
| `c4_wall_tok_s` | wall | 492.00 ± 43.14 | 415.56 ± 8.23 | **1.1795×** | [1.1057, 1.2582] | 0.3224 | `faster` |

---

## 2. `kimi-linear-48b-a3b-instruct-q8_0` — **`NOT_QUALIFIED`** (`7/8 faster`, `decode_8k` `unresolved` at `n=3`)

- **Artifact:** `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe476e5a02091624a19068f4c962caa8a1c5/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf` (`48.69 GiB`)
- **Job / Log:** `track1-qkg-kimi` (`/home/pmeenan/.local/share/llmp/jobs/track1-qkg-kimi/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2677.09 ± 6.44 | 1283.81 ± 1.28 | **2.0853×** | [2.0764, 2.0942] | 0.0070 | `faster` |
| `decode_8k` | decode | 58.50 ± 0.30 | 55.63 ± 1.07 | **1.0517×** | [0.9999, 1.1062] | 0.0420 | `unresolved` |
| `c1_decode` | decode | 57.86 ± 0.19 | 54.52 ± 0.97 | **1.0615×** | [1.0067, 1.1192] | 0.0435 | `faster` |
| `c2_decode` | decode | 76.78 ± 0.13 | 70.05 ± 1.01 | **1.0961×** | [1.0536, 1.1403] | 0.0323 | `faster` |
| `c4_decode` | decode | 91.84 ± 0.18 | 85.72 ± 1.58 | **1.0715×** | [1.0589, 1.0843] | 0.0089 | `faster` |
| `c1_wall_tok_s` | wall | 46.28 ± 0.05 | 40.54 ± 0.49 | **1.1417×** | [1.1049, 1.1798] | 0.0283 | `faster` |
| `c2_wall_tok_s` | wall | 58.11 ± 0.06 | 48.56 ± 0.45 | **1.1967×** | [1.1659, 1.2283] | 0.0229 | `faster` |
| `c4_wall_tok_s` | wall | 66.30 ± 0.09 | 55.51 ± 0.65 | **1.1944×** | [1.1869, 1.2018] | 0.0053 | `faster` |

---

## 3. `glm-4.7-flash-q8_0` — **`QUALIFIED`** (`8/8 faster`, `n=3` blocks)

- **Artifact:** `090a892668098932e4159e3fd34795cf25e689d16bc57c4a153714ef9cd7fcbf`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q8_0.gguf` (`29.66 GiB`)
- **Job / Log:** `track1-qkg-abba` (`/home/pmeenan/.local/share/llmp/jobs/track1-qkg-abba/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2924.27 ± 14.12 | 1597.50 ± 8.48 | **1.8305×** | [1.8076, 1.8537] | 0.0166 | `faster` |
| `decode_8k` | decode | 45.65 ± 0.57 | 44.89 ± 0.25 | **1.0169×** | [1.0023, 1.0317] | 0.0110 | `faster` |
| `c1_decode` | decode | 49.29 ± 0.09 | 46.34 ± 0.56 | **1.0639×** | [1.0502, 1.0777] | 0.0108 | `faster` |
| `c2_decode` | decode | 68.11 ± 0.31 | 63.32 ± 0.16 | **1.0756×** | [1.0613, 1.0900] | 0.0108 | `faster` |
| `c4_decode` | decode | 85.61 ± 0.32 | 80.06 ± 0.25 | **1.0693×** | [1.0640, 1.0747] | 0.0038 | `faster` |
| `c1_wall_tok_s` | wall | 42.58 ± 0.07 | 39.34 ± 0.35 | **1.0824×** | [1.0720, 1.0929] | 0.0079 | `faster` |
| `c2_wall_tok_s` | wall | 55.85 ± 0.13 | 50.98 ± 0.12 | **1.0955×** | [1.0855, 1.1055] | 0.0074 | `faster` |
| `c4_wall_tok_s` | wall | 67.05 ± 0.12 | 61.23 ± 0.09 | **1.0950×** | [1.0917, 1.0982] | 0.0025 | `faster` |
