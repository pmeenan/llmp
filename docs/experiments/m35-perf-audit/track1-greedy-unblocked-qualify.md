<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Greedy-Unblocked D-142 ABBA Qualification Runs

Date: 2026-11-26  
Host: `spark` (NVIDIA GB10 `sm_121`, `--gpu` exclusive jobs, `--owner track1-greedy-unblocked`)  
Worktree HEAD: `5ca35d57`  
Candidate Binary: prebuilt `main` (`cf7e8d91`, identical C++/CUDA runtime code to `5ca35d57`) staged at `/tmp/llmp-main/cf7e8d91/llmp-runtime` (`sha256: c9f60245e4dddc428b02adb36d48337fccf0343f7149ccb4d68e34848c1d41e2`), with `LD_LIBRARY_PATH=/tmp/llmp-main/cf7e8d91/lib`.  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`).  
Policy Basis: Per D-085/D-142 (owner 2026-11-26), `tools/fast_abba.py` on `5ca35d57` uses `--equiv-bound 0.01` by default and records `greedy_ok` as diagnostic-only (4-slot contamination is gated separately by the Q-gate).

## Summary Verdict

| Model | Job ID | Mode & Blocks | `cache_n == 0` | Cells `faster` / `parity` / `slower` | `greedy_ok` (diag) | `parity_gate.py` Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-12b-it-q8_0` | `track1-greedy-unblocked` (ticket `4617`) | `dual` (`3/3`) | `0` violations | `7 / 1 / 0` (`1.1278×–1.8058×`) | `false` (`c2`, `b2_llmp_4 c4`) | **`QUALIFIED`** |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `track1-greedy-unblocked` (ticket `4617`) | `dual` (`3/3`) | `0` violations | `7 / 1 / 0` (`1.1906×–2.3064×`) | `false` (`c2`, `c4`) | **`QUALIFIED`** |
| `qwen3.8-flash-next-ud-iq3_xxs` | `track1-greedy-unblocked-qwen` (ticket `4621`) | `swap` (`3/3`) | `0` violations | `8 / 0 / 0` (`1.0419×–1.5294×`) | `false` (`c2`) | **`QUALIFIED`** |

All three models qualify under D-142 (`0` slower cells, `cache_n_violations=0`) and are promoted from `PerformanceStatus::kUnresolved` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.

---

## 1. `gemma-4-12b-it-q8_0`

- **Job ID & Log:** `track1-greedy-unblocked` (ticket `4617`, `rc 0`), `/home/pmeenan/.local/share/llmp/jobs/track1-greedy-unblocked/log`
- **Artifact:** `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q8_0.gguf` (`11.80 GiB`)
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ignore-eos --equiv-bound 0.01` with `gemma4_31b.i32` (`sha256: 67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`); `llmp-drop-caches` executed before start.
- **Controls:** `cache_n_violations = 0`, `split_phases = true` (`-np 1` speed, `-np 4` batch), diagnostic `greedy_ok = false` (`batch_b1_llmp_1 c2`, `batch_b1_llmp_4 c2`, `batch_b2_llmp_1 c2`, `batch_b2_llmp_4 c2`, `batch_b2_llmp_4 c4`, `batch_b3_llmp_1 c2`, `batch_b3_llmp_4 c2`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2393.04 ± 19.58 | 1830.14 ± 5.39 | **1.3075×** | [1.2825, 1.3331] | 0.0180 | `faster` |
| `decode_8k` | decode | 29.68 ± 0.32 | 16.44 ± 0.05 | **1.8058×** | [1.7659, 1.8465] | 0.0289 | `faster` |
| `c1_decode` | decode | 21.35 ± 0.08 | 16.47 ± 0.06 | **1.2959×** | [1.2937, 1.2981] | 0.0018 | `faster` |
| `c2_decode` | decode | 55.44 ± 0.76 | 30.71 ± 0.25 | **1.8050×** | [1.7649, 1.8460] | 0.0325 | `faster` |
| `c4_decode` | decode | 64.56 ± 10.55 | 56.63 ± 0.96 | **1.1278×** | [0.9963, 1.2767] | 0.1113 | `parity` |
| `c1_wall_tok_s` | wall | 19.65 ± 0.05 | 15.19 ± 0.03 | **1.2937×** | [1.2924, 1.2950] | 0.0010 | `faster` |
| `c2_wall_tok_s` | wall | 45.48 ± 0.56 | 26.77 ± 0.18 | **1.6986×** | [1.6614, 1.7368] | 0.0298 | `faster` |
| `c4_wall_tok_s` | wall | 53.56 ± 7.18 | 44.07 ± 0.52 | **1.2065×** | [1.0760, 1.3530] | 0.1105 | `faster` |

Verdict: **`QUALIFIED`**.

---

## 2. `gemma-4-26b-a4b-it-ud-q4_k_m`

- **Job ID & Log:** `track1-greedy-unblocked` (ticket `4617`, `rc 0`), `/home/pmeenan/.local/share/llmp/jobs/track1-greedy-unblocked/log`
- **Artifact:** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`15.79 GiB`)
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ignore-eos --equiv-bound 0.01` with `gemma4_31b.i32`; `llmp-drop-caches` executed before start.
- **Controls:** `cache_n_violations = 0`, `split_phases = true` (`-np 1` speed, `-np 4` batch), diagnostic `greedy_ok = false` (`batch_b{1,2,3}_llmp_{1,4} c2`, `c4`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 4378.47 ± 12.84 | 2943.66 ± 18.69 | **1.4874×** | [1.4753, 1.4996] | 0.0098 | `faster` |
| `decode_8k` | decode | 117.15 ± 11.09 | 50.63 ± 1.14 | **2.3064×** | [1.9969, 2.6639] | 0.2616 | `faster` |
| `c1_decode` | decode | 85.15 ± 1.16 | 50.82 ± 0.40 | **1.6753×** | [1.6222, 1.7302] | 0.0396 | `faster` |
| `c2_decode` | decode | 118.33 ± 9.45 | 77.94 ± 0.92 | **1.5143×** | [1.3350, 1.7176] | 0.1506 | `faster` |
| `c4_decode` | decode | 131.10 ± 9.70 | 109.89 ± 2.45 | **1.1906×** | [0.9234, 1.5350] | 0.2070 | `parity` |
| `c1_wall_tok_s` | wall | 72.25 ± 0.85 | 43.67 ± 0.48 | **1.6546×** | [1.6071, 1.7034] | 0.0370 | `faster` |
| `c2_wall_tok_s` | wall | 96.20 ± 6.19 | 62.88 ± 0.55 | **1.5274×** | [1.3829, 1.6869] | 0.1197 | `faster` |
| `c4_wall_tok_s` | wall | 106.44 ± 6.48 | 81.67 ± 1.10 | **1.3013×** | [1.0711, 1.5809] | 0.1767 | `faster` |

Verdict: **`QUALIFIED`**.

---

## 3. `qwen3.8-flash-next-ud-iq3_xxs`

- **Job ID & Log:** `track1-greedy-unblocked-qwen` (ticket `4621`, `rc 0`), `/home/pmeenan/.local/share/llmp/jobs/track1-greedy-unblocked-qwen/log`  
  *(Initial `track1-greedy-unblocked` attempt hit the 600s `llama-server` startup timeout loading 82 GB over NAS after `llmp-drop-caches`; re-run in `track1-greedy-unblocked-qwen` with `ready_timeout_s = 1800.0`.)*
- **Artifact:** `f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf` (`76.30 GiB`)
- **Token IDs:** `/home/pmeenan/.local/share/llmp/m35-f7e/ids-q/ids.i32` (`sha256: 7d33a5e585f61614a96783d8ed6185ec96bd1181e7def6299e07f3f5e96900d7`)
- **Protocol:** `fast_abba.py --mode swap --model-size-gib 76.3 --blocks 3 --depths 8192 --cells 1,2,4 --prompt 1024 --gen 128 --gen-long 512 --repeats 2 --context 16384 --slots 4 --ref-context 36864 --fail-fast 0.96 --equiv-bound 0.01`; `llmp-drop-caches` executed before every engine switch.
- **Controls:** `cache_n_violations = 0`, diagnostic `greedy_ok = false` (`b{1,2,3}_llmp_{1,4} c2`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1442.02 ± 3.21 | 942.87 ± 3.23 | **1.5294×** | [1.5277, 1.5311] | 0.0014 | `faster` |
| `decode_8k` | decode | 34.61 ± 0.16 | 30.68 ± 0.41 | **1.1281×** | [1.0967, 1.1605] | 0.0242 | `faster` |
| `c1_decode` | decode | 35.53 ± 0.08 | 30.43 ± 0.36 | **1.1676×** | [1.1306, 1.2058] | 0.0283 | `faster` |
| `c2_decode` | decode | 54.43 ± 0.23 | 50.43 ± 0.60 | **1.0793×** | [1.0609, 1.0980] | 0.0144 | `faster` |
| `c4_decode` | decode | 75.76 ± 0.04 | 72.72 ± 1.23 | **1.0419×** | [1.0078, 1.0772] | 0.0245 | `faster` |
| `c1_wall_tok_s` | wall | 28.29 ± 0.07 | 23.87 ± 0.22 | **1.1848×** | [1.1586, 1.2116] | 0.0191 | `faster` |
| `c2_wall_tok_s` | wall | 40.41 ± 0.05 | 34.86 ± 0.28 | **1.1595×** | [1.1379, 1.1815] | 0.0173 | `faster` |
| `c4_wall_tok_s` | wall | 52.80 ± 0.03 | 44.22 ± 0.46 | **1.1940×** | [1.1716, 1.2168] | 0.0159 | `faster` |

Verdict: **`QUALIFIED`**.
