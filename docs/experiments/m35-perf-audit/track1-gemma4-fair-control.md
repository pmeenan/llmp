<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Gemma 4 Fair-Control: Two-Phase Dual-Resident ABBA (`n=3`)

Date: 2026-11-24  
Host: `spark-b` (`spark-56f5`), `--gpu --owner track1-g4fair --timeout 2400`  
Job ID: `track1-g4fair-abba2`  
Log Path: `/home/pmeenan/.local/share/llmp/jobs/track1-g4fair-abba2/log`  
Candidate: `llmp-runtime` (workstation `cross` build from `t3/track1-gemma4-fair-control` / `main` `233969de`, including `6ca64861` fused dense MMQ+GLU, D-126 PLE TF32, FA2 D256 GQA-8, and `GluF32Vec4`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142 Two-Phase Dual-Resident ABBA)

- **Runner:** `tools/fast_abba.py` (`233969de`) with `--mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96`.
  - **Phase 1 (`speed`):** Both `llmp-runtime --slots 1 --context 16384` and `llama-server -np 1 -c 16384` run at full single-stream prefill speed (eliminating the `-np 4` `kv_unified` handicap on Gemma 4).
  - **Phase 2 (`batch`):** Both `llmp-runtime --slots 4 --context 4096` and `llama-server -np 4 -c 6144` run concurrent `C1/C2/C4` + solo `greedy_ok` cross-checks (`--prompt 1024 --gen 128`).
- **Prompts:** Exact Gemma 4 GGUF token IDs (`gemma4_31b.i32` / `gemma4.i32`, 16,384 `int32` tokens, SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`).
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed at job start; `llama-server` requests pass `"cache_prompt": false`; `timings.cache_n == 0` verified across every row (`cache_n_violations=0`).
- **Gate evaluation:** `tools/parity_gate.py` on the paired ABBA blocks per cell (`n=3`, `df=2`, `t_0.975=4.303`).

## Summary Verdict

| Model | Job ID (Host, Blocks) | Log Path | `greedy_ok` | `timings.cache_n == 0` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-e4b-it-q4_k_m` | `track1-g4fair-abba2` (`spark-b`, `3/3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-g4fair-abba2/log` | **`true`** | `0` violations | **7/8** (`1.0475×–1.2986×`) | `decode_8k` `1.0383×` `[0.9788, 1.1014]` (`unresolved`) | **`NOT_QUALIFIED`** |
| `gemma-4-e2b-it-q8_0` | `track1-g4fair-abba2` (`spark-b`, `3/3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-g4fair-abba2/log` | **`true`** | `0` violations | **8/8** (`1.0615×–1.2053×`) | `0` | **`QUALIFIED`** |
| `gemma-4-12b-it-q8_0` | `track1-g4fair-abba2` (`spark-b`, `speed 3/3`, `batch 1/3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-g4fair-abba2/log` | **`false`** (`batch_b1_llmp_4 c4`) | `0` violations | `2/2` speed (`1.2876×–1.7231×`) | `c1/c2/c4` batch `unresolved` (early stop at block 1), `greedy_ok=false` | **`NOT_QUALIFIED (early_stop_block1)`** |

---

## 1. `gemma-4-e4b-it-q4_k_m` (`track1-g4fair-abba2`, `spark-b`, `3/3` blocks)

- **Artifact:** `58aa4f53fe0083987156c9e8ea3cf6c59d5be709ad1b4713473cf69f808c4d11`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf` (`4.64 GiB`)
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 9049.76 ± 23.73 | 8640.03 ± 101.07 | **1.0475×** | [1.0280, 1.0674] | 0.0144 | `faster` |
| `decode_8k` | decode | 60.34 ± 0.17 | 58.13 ± 1.54 | **1.0383×** | [0.9788, 1.1014] | 0.0491 | `unresolved` |
| `c1_decode` | decode | 63.03 ± 0.21 | 58.83 ± 0.89 | **1.0714×** | [1.0311, 1.1133] | 0.0329 | `faster` |
| `c2_decode` | decode | 115.89 ± 0.46 | 110.38 ± 0.50 | **1.0499×** | [1.0351, 1.0649] | 0.0116 | `faster` |
| `c4_decode` | decode | 239.82 ± 2.25 | 185.85 ± 5.37 | **1.2908×** | [1.2333, 1.3510] | 0.0419 | `faster` |
| `c1_wall_tok_s` | wall | 59.08 ± 0.19 | 54.00 ± 0.80 | **1.0941×** | [1.0533, 1.1365] | 0.0335 | `faster` |
| `c2_wall_tok_s` | wall | 102.57 ± 0.77 | 94.52 ± 0.44 | **1.0851×** | [1.0626, 1.1081] | 0.0178 | `faster` |
| `c4_wall_tok_s` | wall | 188.09 ± 0.35 | 144.86 ± 2.40 | **1.2986×** | [1.2673, 1.3306] | 0.0247 | `faster` |

Wall times (`wall_s`, `n=6`): C1 `2.166 ± 0.007 [2.155–2.174]s` vs `2.371 ± 0.035 [2.336–2.404]s`, C2 `2.496 ± 0.019 [2.485–2.534]s` vs `2.708 ± 0.013 [2.691–2.722]s`, C4 `2.722 ± 0.005 [2.716–2.730]s` vs `3.535 ± 0.058 [3.454–3.588]s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked at `n=3` by `decode_8k` `1.0383×` `[0.9788, 1.1014]` `unresolved` due to `llama.cpp` variance `±1.54`; `prefill_8k` cleanly beats `-np 1 -c 16384` at `1.0475×`).

---

## 2. `gemma-4-e2b-it-q8_0` (`track1-g4fair-abba2`, `spark-b`, `3/3` blocks)

- **Artifact:** `9054be0758c91fedbb83d4747d8bf257d8d5fb81a16e3f7fdb4f1067b5e73c21`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q8_0.gguf` (`4.70 GiB`)
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 25693.57 ± 245.37 | 24054.41 ± 373.48 | **1.0682×** | [1.0339, 1.1037] | 0.0275 | `faster` |
| `decode_8k` | decode | 77.96 ± 0.40 | 73.45 ± 0.73 | **1.0615×** | [1.0477, 1.0754] | 0.0110 | `faster` |
| `c1_decode` | decode | 80.54 ± 0.27 | 72.65 ± 0.23 | **1.1086×** | [1.1016, 1.1156] | 0.0053 | `faster` |
| `c2_decode` | decode | 107.70 ± 0.40 | 101.39 ± 1.23 | **1.0623×** | [1.0551, 1.0696] | 0.0057 | `faster` |
| `c4_decode` | decode | 165.37 ± 1.09 | 138.57 ± 10.56 | **1.1966×** | [1.0602, 1.3506] | 0.1056 | `faster` |
| `c1_wall_tok_s` | wall | 77.72 ± 0.27 | 68.68 ± 0.22 | **1.1316×** | [1.1239, 1.1393] | 0.0057 | `faster` |
| `c2_wall_tok_s` | wall | 100.90 ± 0.84 | 91.99 ± 1.17 | **1.0969×** | [1.0910, 1.1028] | 0.0041 | `faster` |
| `c4_wall_tok_s` | wall | 147.65 ± 1.49 | 122.85 ± 9.84 | **1.2053×** | [1.0579, 1.3733] | 0.1164 | `faster` |

Wall times (`wall_s`, `n=6`): C1 `1.647 ± 0.006 [1.638–1.654]s` vs `1.864 ± 0.006 [1.857–1.871]s`, C2 `1.903 ± 0.016 [1.889–1.933]s` vs `2.088 ± 0.027 [2.059–2.118]s`, C4 `2.337 ± 0.024 [2.319–2.383]s` vs `3.502 ± 0.076 [3.355–3.567]s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster` under the fair `-np 1 -c 16384` Phase 1 control).

---

## 3. `gemma-4-12b-it-q8_0` (`track1-g4fair-abba2`, `spark-b`, `speed 3/3`, `batch 1/3`)

- **Artifact:** `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q8_0.gguf` (`11.80 GiB`)
- **Controls:** `cache_n_violations = 0`, `split_phases = true`. `greedy_ok = false` in `batch_b1_llmp_4 c4` (request 3 diverged at `parts_at=45`, `solo_margin=4.5975`, `near_tie=false`), triggering early stop after Block 1 (`llama-server` also had `greedy_ok = false` in `batch_b1_ref_2` C2/C4 and `batch_b1_ref_3` C2/C4).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2360.76 ± 13.70 | 1833.45 ± 7.02 | **1.2876×** | [1.2703, 1.3051] | 0.0124 | `faster` |
| `decode_8k` | decode | 28.16 ± 0.40 | 16.34 ± 0.04 | **1.7231×** | [1.6785, 1.7689] | 0.0354 | `faster` |
| `c1_decode` | decode | 24.09 ± 0.41 | 16.50 ± 0.03 | **1.4600×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 38.73 ± 0.02 | 30.66 ± 0.41 | **1.2633×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 52.39 ± 4.83 | 51.60 ± 7.41 | **1.0185×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 21.97 ± 0.36 | 15.24 ± 0.03 | **1.4409×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 33.58 ± 0.06 | 26.75 ± 0.25 | **1.2553×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 44.90 ± 3.71 | 40.27 ± 5.11 | **1.1176×** | - | 0.0000 | `unresolved` |

Wall times (`wall_s`, `n=2`): C1 `5.828 ± 0.095 [5.761–5.895]s` vs `8.397 ± 0.016 [8.386–8.408]s`, C2 `7.624 ± 0.013 [7.615–7.633]s` vs `9.570 ± 0.090 [9.506–9.634]s`, C4 `11.077 ± 0.426 [10.775–11.378]s` vs `11.864 ± 0.277 [11.668–12.060]s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (Phase 1 `speed` passed `2/2` at `1.2876×` prefill / `1.7231×` decode; Phase 2 stopped after Block 1 on `batch_b1_llmp_4 c4 greedy_ok=false`).
