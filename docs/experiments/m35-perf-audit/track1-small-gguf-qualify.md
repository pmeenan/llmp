<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Small Dense GGUF: 5-Block Dual-Resident ABBA D-142 Qualification (`a1f573a8`)

Date: 2026-11-24  
Host: `spark-b`, `--gpu` exclusive job `track1-small-gguf-qual` (ticket `4312`, `--owner track1-small-gguf`, `--timeout 3600`, start `21:16:15`, end `21:49:17`, `rc 0`; `spark` had only 138 MiB free on `/`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track1-small-gguf-qual/log`  
Candidate: `llmp-runtime` (workstation `cross` build from `main` `a1f573a8`, `Track2-Small-GGUF-C4`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` in **2-phase dual-resident mode** (`--mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96`). Phase 1 (`speed`, `slots=1` / `-np 1`) and Phase 2 (`batch`, `slots=4` / `-np 4`) each keep both engines resident in 128 GiB RAM and execute strictly sequentially (`A -> B -> B -> A × 5`, `n=10` observations per engine per cell) with zero GPU overlap. Page cache was dropped before the job by `spark-job`.
- **Prompts & lengths:** Exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model), `depth=8192` (`7680` for `gemma-2-2b-it-q8_0`, `max_context=8192`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Cache & correctness controls:** `cache_prompt: false` passed to `llama-server` and `timings.cache_n == 0` verified on every speed row (`cache_n_violations = 0` across all 3 models). `greedy_ok = true` on all native batch arms across all 5 blocks.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | D-142 Qualification |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| `gemma-3-4b-it-qat-q4_0` | `track1-small-gguf-qual` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-gguf-qual/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `c4_decode` (`1.0389×` `[0.9818, 1.0992]`, `unresolved`) | **`NOT_QUALIFIED`** |
| `gemma-2-2b-it-q8_0` | `track1-small-gguf-qual` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-gguf-qual/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `decode_7680` (`1.0219×` `[0.9770, 1.0688]`, `unresolved`) | **`NOT_QUALIFIED`** |
| `phi35-mini-instruct-q8_0` | `track1-small-gguf-qual` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-small-gguf-qual/log` | `5/5` | **`true`** | `0` | `4 / 2 / 2` | `c1_decode` (`0.9890×`, `slower`), `c1_wall_tok_s` (`0.9793×`, `slower`), `c2_wall_tok_s` / `c4_wall_tok_s` (`unresolved`) | **`NOT_QUALIFIED`** |

---

## 1. `gemma-3-4b-it-qat-q4_0`

- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/gemma-3-4b-it-qat-Q4_0.gguf` (`2.35 GiB`)
- **Config:** `mode=dual`, `split_phases=true`, `context=16384`, `slots=4`, `blocks=5/5`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 6630.72 ± 73.54 | 6347.47 ± 82.03 | **1.0446×** | [1.0345, 1.0549] | 0.0185 | `faster` |
| `decode_8k` | decode | 146.99 ± 7.86 | 71.80 ± 1.91 | **2.0453×** | [1.9606, 2.1336] | 0.1867 | `faster` |
| `c1_decode` | decode | 91.21 ± 1.36 | 73.80 ± 1.74 | **1.2361×** | [1.1959, 1.2776] | 0.0787 | `faster` |
| `c2_decode` | decode | 145.65 ± 8.04 | 126.35 ± 2.77 | **1.1513×** | [1.0642, 1.2456] | 0.1747 | `faster` |
| `c4_decode` | decode | 213.58 ± 10.56 | 205.38 ± 3.14 | **1.0389×** | [0.9818, 1.0992] | 0.1076 | `unresolved` |
| `c1_wall_tok_s` | wall | 82.49 ± 1.10 | 66.28 ± 1.36 | **1.2446×** | [1.2105, 1.2797] | 0.0667 | `faster` |
| `c2_wall_tok_s` | wall | 123.14 ± 6.41 | 106.31 ± 1.90 | **1.1570×** | [1.0752, 1.2451] | 0.1657 | `faster` |
| `c4_wall_tok_s` | wall | 170.65 ± 7.20 | 156.61 ± 1.90 | **1.0889×** | [1.0344, 1.1462] | 0.1071 | `faster` |

Verdict: **`NOT_QUALIFIED`** (0 `slower` cells; blocked by `c4_decode` `unresolved`; `approvals.cc` updated from `kSlower` to `kUnresolved`).

---

## 2. `gemma-2-2b-it-q8_0`

- **Artifact:** `d80f1ad808b10fd3a55009352832fce22752b91956cccbab1c1070ec59d6481a`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883/gemma-2-2b-it-Q8_0.gguf` (`2.59 GiB`)
- **Config:** `mode=dual`, `split_phases=true`, `context=8192`, `max_context=8192`, `depth=7680`, `slots=4`, `blocks=5/5`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7680` | prefill | 11268.49 ± 41.51 | 8505.71 ± 240.66 | **1.3253×** | [1.2976, 1.3536] | 0.0551 | `faster` |
| `decode_7680` | decode | 62.99 ± 0.14 | 61.68 ± 2.10 | **1.0219×** | [0.9770, 1.0688] | 0.0793 | `unresolved` |
| `c1_decode` | decode | 73.80 ± 0.07 | 68.51 ± 0.71 | **1.0772×** | [1.0715, 1.0830] | 0.0122 | `faster` |
| `c2_decode` | decode | 137.96 ± 0.65 | 118.80 ± 1.87 | **1.1614×** | [1.1495, 1.1734] | 0.0261 | `faster` |
| `c4_decode` | decode | 235.69 ± 12.14 | 191.84 ± 6.02 | **1.2277×** | [1.1716, 1.2864] | 0.1211 | `faster` |
| `c1_wall_tok_s` | wall | 70.48 ± 0.08 | 64.49 ± 0.63 | **1.0929×** | [1.0854, 1.1004] | 0.0152 | `faster` |
| `c2_wall_tok_s` | wall | 124.20 ± 0.83 | 107.39 ± 0.99 | **1.1565×** | [1.1485, 1.1646] | 0.0159 | `faster` |
| `c4_wall_tok_s` | wall | 202.03 ± 10.52 | 162.20 ± 5.56 | **1.2447×** | [1.1861, 1.3062] | 0.1279 | `faster` |

Verdict: **`NOT_QUALIFIED`** (C4 decode improved to `1.2277×` `faster`, 0 `slower` cells; blocked by `decode_7680` `unresolved`; `approvals.cc` remains `kUnresolved`).

---

## 3. `phi35-mini-instruct-q8_0`

- **Artifact:** `4f47e455caf572075471729934375caf9b187b153440a280ca4fc78fa7f14665`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3/Phi-3.5-mini-instruct-Q8_0.gguf` (`3.78 GiB`)
- **Config:** `mode=dual`, `split_phases=true`, `context=10240`, `max_context=10240`, `depth=8192`, `slots=4`, `blocks=5/5`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 4806.34 ± 14.45 | 3532.45 ± 213.85 | **1.3631×** | [1.2841, 1.4470] | 0.1523 | `faster` |
| `decode_8k` | decode | 30.23 ± 0.07 | 29.22 ± 0.18 | **1.0346×** | [1.0263, 1.0429] | 0.0176 | `faster` |
| `c1_decode` | decode | 49.45 ± 0.07 | 50.00 ± 0.68 | **0.9890×** | [0.9826, 0.9955] | 0.0117 | `slower` |
| `c2_decode` | decode | 89.21 ± 0.25 | 87.30 ± 0.66 | **1.0220×** | [1.0132, 1.0309] | 0.0185 | `faster` |
| `c4_decode` | decode | 144.46 ± 0.45 | 138.96 ± 1.64 | **1.0397×** | [1.0282, 1.0513] | 0.0248 | `faster` |
| `c1_wall_tok_s` | wall | 46.20 ± 0.05 | 47.18 ± 0.39 | **0.9793×** | [0.9714, 0.9873] | 0.0176 | `slower` |
| `c2_wall_tok_s` | wall | 78.86 ± 0.18 | 79.13 ± 0.52 | **0.9967×** | [0.9899, 1.0035] | 0.0145 | `unresolved` |
| `c4_wall_tok_s` | wall | 118.85 ± 0.30 | 118.80 ± 0.84 | **1.0004×** | [0.9954, 1.0054] | 0.0108 | `unresolved` |

Verdict: **`NOT_QUALIFIED`** (C4 decode improved from `0.8761×` to `1.0397×` `faster`; blocked by `c1_decode` `0.9890×` `slower` and `c1_wall_tok_s` `0.9793×` `slower`; `approvals.cc` remains `kSlower`).
