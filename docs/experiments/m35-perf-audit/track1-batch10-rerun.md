<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 10: Fair-Control ABBA Reruns (D-142)

Date: 2026-11-24  
Host: `spark-b` (`spark-56f5`, `--gpu --owner track1-b10`; spilled from `spark` which was running `track1-b9-g2` / `track1-b9-l33` while `spark-b` had no running/queued `--gpu` jobs)  
Candidate: cross-built `llmp-runtime` from `main` `3909e2b6` (`build/cross/src/runtime/llmp-runtime`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Summary Verdict

| Model | Job ID (Host, Status) | Log Path | Blocks | `greedy_ok` | `timings.cache_n == 0` | `split_phases` | Cells `faster` | Blocking / Non-`faster` Cells | `parity_gate.py` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-e4b-it-q8_0` | `track1-b10-g4-r3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b10-g4-r3/log` | `3/3` | **`true`** | `0` violations | `true` | 5/8 (`1.0287×–1.0906×`) | `decode_8k` `0.9969×` (`unresolved`), `c1_decode` `1.0175×` (`unresolved`), `c4_decode` `1.0276×` (`unresolved`) | **`NOT_QUALIFIED`** |
| `gemma-4-12b-it-q4_k_m` | `track1-b10-p2` (`spark-b`, `rc 0`, `--ignore-eos`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b10-p2/log` | `speed 3/3`, `batch 1/3` | **`false`** (`c4` in `b1_llmp_1` & `b1_llmp_4`) | `0` violations | `true` | 2/8 (`prefill_8k` `1.1153×`, `decode_8k` `4.3966×`) | Phase 2 early-stopped at Block 1 on `c4 greedy_ok=false` | **`NOT_QUALIFIED (early_stop_block1)`** |
| `mtp-gemma-4-26b-a4b-it` | `track1-b10-p2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b10-p2/log` | `3/3` | **`false`** (C1 `corpus-0`/`5`/`6`) | `0` violations | N/A (speculative `-np 4`) | 0/6 | `c1_decode` `0.8240×` (`slower`), `c2_decode` `0.8912×` (`unresolved`), `c4_decode` `0.7473×` (`slower`), `c1_wall_tok_s` `0.9634×` (`slower`), `greedy_ok=false` | **`NOT_QUALIFIED`** |
| `mtp-gemma-4-31b-it` | `track1-b10-mtp31` (B1–B2) + `track1-b10-mtp31-r2` (B3, `spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b10-mtp31/log`, `/home/pmeenan/.local/share/llmp/jobs/track1-b10-mtp31-r2/log` | `3/3` | **`false`** (B3 C1 `corpus-0` tok 46, `margin=0.5216`) | `0` violations | N/A (speculative `-np 4`) | 2/6 (`c1_wall_tok_s` `1.0812×`, `c4_wall_tok_s` `1.0849×`) | `c1_decode` `0.9292×` (`slower`), `c2_decode` `0.9959×` (`unresolved`), `c4_decode` `0.7911×` (`slower`), `greedy_ok=false` | **`NOT_QUALIFIED`** |

---

## 1. `gemma-4-e4b-it-q8_0` (`track1-b10-g4-r3`, `spark-b`, `3/3` blocks)

- **Artifact:** `84a194338fa50cb3d592a585007368b2fd1df50b37f7783269f8bd040e78c327`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q8_0.gguf`
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96` (`gemma4_31b.i32`, SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`).
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 8126.31 ± 42.44 | 7899.83 ± 74.38 | **1.0287×** | [1.0074, 1.0504] | 0.0171 | `faster` |
| `decode_8k` | decode | 39.45 ± 0.19 | 39.58 ± 0.60 | **0.9969×** | [0.9821, 1.0120] | 0.0120 | `unresolved` |
| `c1_decode` | decode | 40.67 ± 0.09 | 39.97 ± 0.37 | **1.0175×** | [0.9976, 1.0378] | 0.0156 | `unresolved` |
| `c2_decode` | decode | 78.02 ± 0.35 | 75.63 ± 0.96 | **1.0316×** | [1.0233, 1.0400] | 0.0065 | `faster` |
| `c4_decode` | decode | 138.08 ± 1.30 | 134.39 ± 2.11 | **1.0276×** | [0.9900, 1.0665] | 0.0301 | `unresolved` |
| `c1_wall_tok_s` | wall | 38.89 ± 0.08 | 37.52 ± 0.35 | **1.0366×** | [1.0146, 1.0592] | 0.0176 | `faster` |
| `c2_wall_tok_s` | wall | 71.36 ± 0.25 | 67.38 ± 0.71 | **1.0591×** | [1.0509, 1.0673] | 0.0061 | `faster` |
| `c4_wall_tok_s` | wall | 119.83 ± 0.28 | 109.88 ± 1.33 | **1.0906×** | [1.0733, 1.1082] | 0.0132 | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.

---

## 2. `gemma-4-12b-it-q4_k_m` (`track1-b10-p2`, `spark-b`, `speed 3/3`, `batch 1/3`)

- **Artifact:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf`
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ignore-eos` (`gemma4_31b.i32`). (An initial run in `track1-b10-g4-r3` without `--ignore-eos` hit EOS at 10 tokens on `llama-server` in Block 1; rerun with `--ignore-eos` in `track1-b10-p2`.)
- **Controls:** `cache_n_violations = 0`, `split_phases = true`. Early-stopped Phase 2 after Block 1 on `greedy_ok = false` (`batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c4`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2256.20 ± 13.78 | 2022.95 ± 9.60 | **1.1153×** | [1.1035, 1.1272] | 0.0092 | `faster` |
| `decode_8k` | decode | 119.84 ± 3.16 | 27.25 ± 0.22 | **4.3966×** | [4.2262, 4.5738] | 0.1387 | `faster` |
| `c1_decode` | decode | 49.17 ± 1.24 | 27.08 ± 0.15 | **1.8152×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 71.77 ± 1.89 | 46.24 ± 0.10 | **1.5519×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 98.33 ± 4.39 | 81.18 ± 0.19 | **1.2106×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 42.13 ± 0.91 | 24.07 ± 0.02 | **1.7501×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 56.96 ± 1.37 | 38.47 ± 0.02 | **1.4804×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 74.10 ± 2.24 | 59.13 ± 0.19 | **1.2527×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`**.

---

## 3. `mtp-gemma-4-26b-a4b-it` (`track1-b10-p2`, `spark-b`, `3/3` blocks)

- **Target Artifact (`gemma-4-26b-a4b-it-ud-q4_k_m`):** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8`
- **Drafter Artifact (`mtp-gemma-4-26b-a4b-it`):** `92337d4e37de0030644b9a29749172b7d040c7a66d2cf2efaf8973c43c3419ad`
- **Checkpoints:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/{gemma-4-26B-A4B-it-UD-Q4_K_M.gguf,mtp-gemma-4-26B-A4B-it.gguf}`
- **Protocol:** `n=3` dual-resident interleaved ABBA blocks (`llmp_a1, llama_b1, llama_b2, llmp_a2` × 3), 8 corpus 1024-tok windows from `gemma4_31b.i32` + 4 agentic prompts from `agentic_prompts.json`, `gen=128`, `context=16384`, `slots=4`, `kv_cache_encoding=f16`; reference flags `-m /model/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf -md /model/mtp-gemma-4-26B-A4B-it.gguf -ngl 999 -ngld 999 --spec-type draft-mtp --spec-draft-n-max 3 -fa on -ctk f16 -ctv f16 -c 16384 -np 4`.
- **Controls:** `cache_n_violations = 0` (`timings.cache_n == 0` on every `llama-server` request). `greedy_ok = false` (C1 `corpus-0` parts at 126 `margin=0.8547`, `corpus-5` parts at 5 `margin=3.5344`, `corpus-6` parts at 22 `margin=5.2204` vs plain `llmp` C1 under 0.5-nat near-tie rule).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` MTP mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `c1_decode` | decode | 70.73 ± 0.34 | 85.85 ± 1.36 | **0.8240×** | [0.8128, 0.8353] | 0.0087 | `slower` |
| `c2_decode` | decode | 102.00 ± 0.62 | 115.60 ± 16.92 | **0.8912×** | [0.6708, 1.1840] | 0.2047 | `unresolved` |
| `c4_decode` | decode | 145.21 ± 2.86 | 194.46 ± 9.40 | **0.7473×** | [0.6801, 0.8212] | 0.0508 | `slower` |
| `c1_wall_tok_s` | wall | 58.42 ± 0.22 | 60.64 ± 0.59 | **0.9634×** | [0.9603, 0.9666] | 0.0025 | `slower` |
| `c2_wall_tok_s` | wall | 77.97 ± 0.29 | 73.14 ± 7.16 | **1.0705×** | [0.8932, 1.2831] | 0.1563 | `unresolved` |
| `c4_wall_tok_s` | wall | 101.01 ± 1.49 | 98.42 ± 2.67 | **1.0266×** | [0.9703, 1.0861] | 0.0412 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.

---

## 4. `mtp-gemma-4-31b-it` (`track1-b10-mtp31` + `track1-b10-mtp31-r2`, `spark-b`, `3/3` blocks)

- **Target Artifact (`gemma-4-31b-it-ud-q4_k_xl`):** `3b451704a2c0b43317a8176833a8c8f9ef11e2689ce060296748c994c1859b64`
- **Drafter Artifact (`mtp-gemma-4-31b-it`):** `fe3cd242d732cf81d502840a45b0a447fb1c40029ca72ba2525c6665a898455e`
- **Checkpoints:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/{gemma-4-31B-it-UD-Q4_K_XL.gguf,mtp-gemma-4-31B-it.gguf}`
- **Protocol:** Same as `mtp-gemma-4-26b-a4b-it` above (`n=3` interleaved ABBA blocks; Blocks 1–2 in `track1-b10-mtp31` before 3600s timeout, Block 3 resumed cleanly in `track1-b10-mtp31-r2`).
- **Controls:** `cache_n_violations = 0` (`timings.cache_n == 0` on every `llama-server` request). `greedy_ok = true` in Blocks 1–2, `false` in Block 3 (C1 `corpus-0` parts at token 46, `margin=0.5216` > `0.5` near-tie threshold).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` MTP mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `c1_decode` | decode | 28.91 ± 0.24 | 31.12 ± 0.49 | **0.9292×** | [0.9011, 0.9582] | 0.0212 | `slower` |
| `c2_decode` | decode | 48.19 ± 0.56 | 49.36 ± 9.50 | **0.9959×** | [0.6747, 1.4699] | 0.2897 | `unresolved` |
| `c4_decode` | decode | 67.78 ± 0.86 | 85.71 ± 2.61 | **0.7911×** | [0.7545, 0.8295] | 0.0300 | `slower` |
| `c1_wall_tok_s` | wall | 21.18 ± 0.12 | 19.59 ± 0.16 | **1.0812×** | [1.0626, 1.1001] | 0.0139 | `faster` |
| `c2_wall_tok_s` | wall | 29.82 ± 0.22 | 25.61 ± 3.10 | **1.1726×** | [0.9382, 1.4656] | 0.1952 | `unresolved` |
| `c4_wall_tok_s` | wall | 36.33 ± 0.27 | 33.48 ± 0.37 | **1.0849×** | [1.0596, 1.1109] | 0.0204 | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`**.
