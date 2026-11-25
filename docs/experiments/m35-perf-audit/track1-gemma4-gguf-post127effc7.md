<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Gemma 4 GGUF Post-`127effc7` ABBA Qualification Runs (D-142)

Date: 2026-11-25  
Host: `spark` (`--gpu --owner track1-g4-post127effc7`, job `track1-g4-post127effc7`, ticket `4525`, `rc 0`, page cache dropped before start)  
Log: `/home/pmeenan/.local/share/llmp/jobs/track1-g4-post127effc7/log`  
Candidate: cross-built `llmp-runtime` from `main` `127effc7` (`build/cross/src/runtime/llmp-runtime`; includes `81b12a79` `Q8BlockRowKernel`, `b20c42b8` C1..C4 parity, and `127effc7` unified `D=256 GQA=2` F32-Q Split-K)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)  
Protocol: `tools/fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ignore-eos` using `gemma4_31b.i32` (SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`).

## Summary Verdict

| Model | Phase 1 Blocks | Phase 2 Blocks | `greedy_ok` | `cache_n == 0` | Cells `faster` | Blocking / Unresolved Cells | `parity_gate.py` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-12b-it-q4_k_m` | `3/3` | `1/3` (early-stop) | **`false`** (`b1_llmp_1` & `b1_llmp_4` C2, C4) | `0` violations | 2/8 (`1.1274×`, `3.6143×`) | `c1_decode`, `c2_decode`, `c4_decode`, `c1..c4_wall_tok_s` (`1` block) | **`NOT_QUALIFIED`** |
| `gemma-4-12b-it-q8_0` | `3/3` | `1/3` (early-stop) | **`false`** (`b1_llmp_1` C1/C2/C4, `b1_llmp_4` C2) | `0` violations | 2/8 (`1.2896×`, `1.8719×`) | `c1_decode`, `c2_decode`, `c4_decode`, `c1..c4_wall_tok_s` (`1` block) | **`NOT_QUALIFIED`** |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `3/3` | `1/3` (early-stop) | **`false`** (`b1_llmp_1` & `b1_llmp_4` C2, C4) | `0` violations | 2/8 (`1.4982×`, `2.1676×`) | `c1_decode`, `c2_decode`, `c4_decode`, `c1..c4_wall_tok_s` (`1` block) | **`NOT_QUALIFIED`** |

All three models were decisively faster than `llama.cpp v1.0.0` in every measured cell (`1.1082×–3.6143×`, `0` slower cells), but all three early-stopped Phase 2 after Block 1 on `greedy_ok=false` in the batched greedy consistency check (`batch_b1_llmp_1` / `batch_b1_llmp_4`). None is promoted to `kQualified`; `gemma-4-12b-it-q4_k_m` moves from `kSlower` to `kUnresolved`, while `gemma-4-12b-it-q8_0` and `gemma-4-26b-a4b-it-ud-q4_k_m` remain `kUnresolved`.

---

## 1. `gemma-4-12b-it-q4_k_m`

- **Artifact:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf` (`6.63 GiB`)
- **Controls:** `cache_n_violations = 0`, `split_phases = true`, `greedy_ok = false` (`batch_b1_llmp_1 c2`, `batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2`, `batch_b1_llmp_4 c4`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2268.97 ± 20.39 | 2012.53 ± 7.34 | **1.1274×** | [1.1105, 1.1445] | 0.0123 | `faster` |
| `decode_8k` | decode | 99.86 ± 20.92 | 27.21 ± 0.10 | **3.6143×** | [2.6605, 4.9099] | 0.8030 | `faster` |
| `c1_decode` | decode | 49.71 ± 0.32 | 26.87 ± 0.10 | **1.8498×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 73.14 ± 1.17 | 45.52 ± 0.53 | **1.6068×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 103.79 ± 5.35 | 79.14 ± 1.12 | **1.3106×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 42.43 ± 0.11 | 23.90 ± 0.03 | **1.7756×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 57.81 ± 0.47 | 37.96 ± 0.28 | **1.5230×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 76.97 ± 2.85 | 58.25 ± 0.80 | **1.3210×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.

---

## 2. `gemma-4-12b-it-q8_0`

- **Artifact:** `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q8_0.gguf` (`11.80 GiB`)
- **Controls:** `cache_n_violations = 0`, `split_phases = true`, `greedy_ok = false` (`batch_b1_llmp_1 c1`, `batch_b1_llmp_1 c2`, `batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2354.53 ± 18.50 | 1825.80 ± 6.03 | **1.2896×** | [1.2598, 1.3201] | 0.0236 | `faster` |
| `decode_8k` | decode | 30.40 ± 0.50 | 16.24 ± 0.11 | **1.8719×** | [1.7952, 1.9518] | 0.0588 | `faster` |
| `c1_decode` | decode | 28.32 ± 0.08 | 16.23 ± 0.05 | **1.7450×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 44.60 ± 1.54 | 30.30 ± 0.04 | **1.4712×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 62.33 ± 9.66 | 55.90 ± 0.19 | **1.1082×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 25.39 ± 0.07 | 14.99 ± 0.01 | **1.6938×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 37.91 ± 1.15 | 26.43 ± 0.01 | **1.4338×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 52.06 ± 6.78 | 43.33 ± 0.53 | **1.1966×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.

---

## 3. `gemma-4-26b-a4b-it-ud-q4_k_m`

- **Artifact:** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (`15.79 GiB`)
- **Controls:** `cache_n_violations = 0`, `split_phases = true`, `greedy_ok = false` (`batch_b1_llmp_1 c2`, `batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2`, `batch_b1_llmp_4 c4`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 4381.82 ± 14.75 | 2924.70 ± 12.60 | **1.4982×** | [1.4819, 1.5147] | 0.0116 | `faster` |
| `decode_8k` | decode | 108.65 ± 8.35 | 50.01 ± 0.68 | **2.1676×** | [1.8652, 2.5191] | 0.2353 | `faster` |
| `c1_decode` | decode | 96.13 ± 1.18 | 49.55 ± 0.37 | **1.9400×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 113.59 ± 8.16 | 76.71 ± 0.80 | **1.4789×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 134.64 ± 18.14 | 107.40 ± 0.08 | **1.2479×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 79.97 ± 0.68 | 42.70 ± 0.01 | **1.8726×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 93.02 ± 5.90 | 61.76 ± 0.07 | **1.5047×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 108.50 ± 12.21 | 80.39 ± 0.11 | **1.3455×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.
