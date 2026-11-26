<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: `glm-4.7-flash-mxfp4_moe`, `gemma-4-31b-it-ud-q4_k_xl`, and `gpt-oss-120b-mxfp4` D-142 Qualification Sweep (`1108f64e`)

Date: 2026-11-26  
Host: `spark` (`spark-c4e2`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate: `/tmp/llmp-main/6dc2dc93/llmp-runtime` (`sha256: e2cd54dca31b24955ad446042864eea9b7cf6bf2e236e9b88fd8fbfdbfd67f1d`, workstation `cross` build from `6dc2dc93`, identical C++/CUDA runtime code to `1108f64e35966a8fbf1dcac9dff59cf36518ba28`, including `81b12a79`, `b4ac6cda`, `1a3820e9`, and `706879cb`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for `speed` when split, `-np 4` for `batch`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --split-phases auto --blocks 4 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0`, evaluated with `tools/parity_gate.py`.
  - `glm-4.7-flash-mxfp4_moe`: `--mode dual --context 16384 --batch-context 4096 --ref-batch-context 6144` (`spark-job` `track1-gguf-sweep-1`, `--gpu` exclusive, ticket `4591`, `rc 0`).
  - `gemma-4-31b-it-ud-q4_k_xl`: `--mode dual --context 16384 --batch-context 4096 --ref-batch-context 6144` (`spark-job` `track1-gguf-sweep-1`, `--gpu` exclusive, ticket `4591`, `rc 0`).
  - `gpt-oss-120b-mxfp4`: `--mode swap --context 16384 --batch-context 4096 --ref-context 36864 --ref-batch-context 6144 --ignore-eos` (`spark-job` `track1-gptoss-abba-2`, `--gpu` exclusive, ticket `4599`, `rc 0`). (An initial run in `track1-gguf-sweep-1` without `--ignore-eos` hit EOS at 90 tokens in both the 128- and 256-token `llmp` speed runs, triggering the zero-denominator `decode_slope_tok_s` `1e9` sentinel on `decode_8k`; re-run with `--ignore-eos` produced clean 128/256-token runs across all 4 blocks.)
- **Cache & prompts:** Page cache dropped by `spark-job --gpu` (`llmp-drop-caches`) and before each model / swap arm; exact GGUF token IDs (`/app/llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `/home/pmeenan/.local/share/llmp/m36-baselines/inputs/corpus-1facc957.md`).
- **Controls:** `cache_n_violations = 0` on all 3 models; `greedy_ok = true` on `glm-4.7-flash-mxfp4_moe` and `gpt-oss-120b-mxfp4`; `greedy_ok = false` on `gemma-4-31b-it-ud-q4_k_xl` (C2/C4 solo-vs-batch greedy drift on both `llmp` and `llama.cpp`).

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells / Notes (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `glm-4.7-flash-mxfp4_moe` | `track1-gguf-sweep-1` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-gguf-sweep-1/log` | `4/4` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kSlower` → **`kQualified`** |
| `gemma-4-31b-it-ud-q4_k_xl` | `track1-gguf-sweep-1` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-gguf-sweep-1/log` | `4/4` | **`false`** | `0` | **`8 / 0 / 0`** | `greedy_ok=false` (C2/C4 on both `llmp` and `ref`) | **`NOT_QUALIFIED`** | `kSlower` → **`kUnresolved`** |
| `gpt-oss-120b-mxfp4` | `track1-gptoss-abba-2` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-gptoss-abba-2/log` | `4/4` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kSlower` → **`kQualified`** |

---

## 1. `glm-4.7-flash-mxfp4_moe` — **`QUALIFIED`** (`8/8 faster`, `n=4` blocks)

- **Artifact:** `7553a485a352007ae435fce22103aefef499f33e2653949811b38a9ece1f8d86`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-MXFP4_MOE.gguf` (`15.80 GiB`)
- **Job / Log:** `track1-gguf-sweep-1` (`/home/pmeenan/.local/share/llmp/jobs/track1-gguf-sweep-1/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 3089.20 ± 7.82 | 2029.21 ± 8.67 | **1.5224×** | [1.5123, 1.5325] | 0.0134 | `faster` |
| `decode_8k` | decode | 57.11 ± 0.87 | 54.93 ± 0.46 | **1.0397×** | [1.0180, 1.0619] | 0.0331 | `faster` |
| `c1_decode` | decode | 62.91 ± 0.16 | 58.86 ± 0.97 | **1.0690×** | [1.0543, 1.0838] | 0.0196 | `faster` |
| `c2_decode` | decode | 92.56 ± 0.56 | 88.13 ± 1.16 | **1.0504×** | [1.0241, 1.0773] | 0.0405 | `faster` |
| `c4_decode` | decode | 123.47 ± 0.74 | 122.59 ± 1.43 | **1.0072×** | [1.0001, 1.0144] | 0.0106 | `faster` |
| `c1_wall_tok_s` | wall | 54.49 ± 0.12 | 50.50 ± 0.65 | **1.0791×** | [1.0672, 1.0911] | 0.0159 | `faster` |
| `c2_wall_tok_s` | wall | 75.22 ± 0.32 | 70.79 ± 0.82 | **1.0626×** | [1.0410, 1.0847] | 0.0332 | `faster` |
| `c4_wall_tok_s` | wall | 94.41 ± 0.36 | 91.26 ± 0.72 | **1.0345×** | [1.0297, 1.0393] | 0.0071 | `faster` |

---

## 2. `gemma-4-31b-it-ud-q4_k_xl` — **`NOT_QUALIFIED`** (`8/8 faster`, `greedy_ok=false` at `n=4`)

- **Artifact:** `3b451704a2c0b43317a8176833a8c8f9ef11e2689ce060296748c994c1859b64`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-UD-Q4_K_XL.gguf` (`17.53 GiB`)
- **Job / Log:** `track1-gguf-sweep-1` (`/home/pmeenan/.local/share/llmp/jobs/track1-gguf-sweep-1/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 901.71 ± 5.05 | 749.79 ± 5.14 | **1.2026×** | [1.1902, 1.2152] | 0.0170 | `faster` |
| `decode_8k` | decode | 56.30 ± 2.79 | 10.08 ± 0.03 | **5.5812×** | [5.2773, 5.9027] | 0.4342 | `faster` |
| `c1_decode` | decode | 24.26 ± 0.03 | 10.57 ± 0.03 | **2.2939×** | [2.2877, 2.3002] | 0.0094 | `faster` |
| `c2_decode` | decode | 40.89 ± 2.40 | 18.54 ± 0.26 | **2.2019×** | [2.0631, 2.3501] | 0.1891 | `faster` |
| `c4_decode` | decode | 63.07 ± 2.13 | 33.58 ± 0.50 | **1.8772×** | [1.7910, 1.9677] | 0.1307 | `faster` |
| `c1_wall_tok_s` | wall | 19.87 ± 0.03 | 9.27 ± 0.03 | **2.1432×** | [2.1323, 2.1542] | 0.0144 | `faster` |
| `c2_wall_tok_s` | wall | 29.44 ± 1.25 | 15.20 ± 0.17 | **1.9347×** | [1.8388, 2.0356] | 0.1354 | `faster` |
| `c4_wall_tok_s` | wall | 41.01 ± 0.90 | 23.79 ± 0.25 | **1.7231×** | [1.6679, 1.7802] | 0.0806 | `faster` |

---

## 3. `gpt-oss-120b-mxfp4` — **`QUALIFIED`** (`8/8 faster`, `n=4` blocks)

- **Artifact:** `86c33c0c49bdae66c9f9cfc1f689b03619176b6bf72858cc85c280597f6574dd`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091/gpt-oss-120b-MXFP4.gguf` (`59.03 GiB`)
- **Job / Log:** `track1-gptoss-abba-2` (`/home/pmeenan/.local/share/llmp/jobs/track1-gptoss-abba-2/log`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2796.65 ± 8.90 | 1447.94 ± 17.25 | **1.9316×** | [1.9266, 1.9366] | 0.0075 | `faster` |
| `decode_8k` | decode | 54.16 ± 0.16 | 51.28 ± 0.98 | **1.0562×** | [1.0248, 1.0885] | 0.0458 | `faster` |
| `c1_decode` | decode | 57.27 ± 0.13 | 54.33 ± 1.09 | **1.0543×** | [1.0189, 1.0909] | 0.0507 | `faster` |
| `c2_decode` | decode | 75.71 ± 0.17 | 67.81 ± 1.59 | **1.1168×** | [1.0806, 1.1542] | 0.0545 | `faster` |
| `c4_decode` | decode | 91.63 ± 0.22 | 82.64 ± 0.81 | **1.1088×** | [1.0954, 1.1224] | 0.0193 | `faster` |
| `c1_wall_tok_s` | wall | 44.66 ± 0.08 | 40.72 ± 0.55 | **1.0969×** | [1.0727, 1.1218] | 0.0357 | `faster` |
| `c2_wall_tok_s` | wall | 55.51 ± 0.08 | 48.24 ± 0.60 | **1.1508×** | [1.1290, 1.1729] | 0.0317 | `faster` |
| `c4_wall_tok_s` | wall | 63.71 ± 0.10 | 55.22 ± 0.39 | **1.1537×** | [1.1468, 1.1607] | 0.0102 | `faster` |
