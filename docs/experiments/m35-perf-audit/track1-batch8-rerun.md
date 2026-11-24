<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 8: Fair-Control ABBA Reruns (D-142)

Date: 2026-11-24  
Hosts: `spark` (`spark-c4e2`: `gemma-4-e4b-it-q4_k_m`, `mtp-qwen3.8-27b-q4_0`) and `spark-b` (`spark-56f5`: `bonsai-27b-q1_0`, `ternary-bonsai-27b-pq2_0`, where `llmp-prism-cuda-reference:20261122` is resident and `/` has 83 GiB free vs 18 GiB on `spark`), `--gpu --owner track1-b8`  
Candidate: cross-built `llmp-runtime` from `HEAD` `89d4fabc` (`build/cross/src/runtime/llmp-runtime`, including `b38727c2` `Encoding::kQ8_0` `<= 4` cap)  
References:
- `gemma-4-e4b-it-q4_k_m` and `mtp-qwen3.8-27b-q4_0`: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)
- `bonsai-27b-q1_0` and `ternary-bonsai-27b-pq2_0`: PrismML `llama.cpp` (`llmp-prism-cuda-reference:20261122`, `sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`, `/app/llama-server -ngl 999 -fa on -ctk f16 -ctv f16`)

## Summary Verdict

| Model | Job ID (Host, Status) | Log Path | `greedy_ok` | `timings.cache_n == 0` | `split_phases` | Cells `faster` | Blocking / Non-`faster` Cells | `parity_gate.py` Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-e4b-it-q4_k_m` | `track1-b8-g4-mtp` (`spark`, `rc 0`, `5/5`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b8-g4-mtp/log` | **`true`** | `0` violations | `true` | **8/8** (`1.0474×–1.3400×`) | `0` | **`QUALIFIED`** |
| `mtp-qwen3.8-27b-q4_0` | `track1-b8-mtp-r2` (`spark`, `4/4` blocks; `rc 1` on `NOT_QUALIFIED`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b8-mtp-r2/log` | **`true`** | `0` violations | N/A (speculative `-np 4`) | 3/6 (`1.1254×–1.2474×`) | `c1_decode` `0.8923×` (`slower`), `c1_wall_tok_s` `0.9747×` (`slower`), `c4_decode` `0.9798×` (`unresolved`) | **`NOT_QUALIFIED`** |
| `bonsai-27b-q1_0` | `track1-b8-bonsai-r2` (`spark-b`, `rc 0`, `speed 3/3`, `batch 1/3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b8-bonsai-r2/log` | **`true`** | `0` violations | `true` | 0/8 | `prefill_8k` `0.9804×` (`slower`), `c2_decode` `0.9513× < 0.96` (`early_stop_block1`) | **`NOT_QUALIFIED (early_stop_block1)`** |
| `ternary-bonsai-27b-pq2_0` | `track1-b8-bonsai-r2` (`spark-b`, `rc 0`, `speed 3/3`, `batch 1/3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b8-bonsai-r2/log` | **`true`** | `0` violations | `true` | 0/8 | `decode_8k` `0.9611×` (`slower`), `c1_decode` `0.9544× < 0.96`, `c2_decode` `0.9576× < 0.96` (`early_stop_block1`) | **`NOT_QUALIFIED (early_stop_block1)`** |

---

## 1. `gemma-4-e4b-it-q4_k_m` (`track1-b8-g4-mtp`, `spark`, `5/5` blocks)

- **Artifact:** `58aa4f53fe0083987156c9e8ea3cf6c59d5be709ad1b4713473cf69f808c4d11`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf`
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96` (`gemma4_31b.i32`, SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`).
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 8860.61 ± 66.35 | 8464.09 ± 291.38 | **1.0474×** | [1.0209, 1.0746] | 0.0529 | `faster` |
| `decode_8k` | decode | 58.72 ± 0.40 | 55.68 ± 1.26 | **1.0550×** | [1.0381, 1.0721] | 0.0357 | `faster` |
| `c1_decode` | decode | 63.92 ± 0.50 | 58.06 ± 0.85 | **1.1009×** | [1.0827, 1.1195] | 0.0344 | `faster` |
| `c2_decode` | decode | 117.70 ± 1.25 | 110.28 ± 1.84 | **1.0673×** | [1.0519, 1.0830] | 0.0312 | `faster` |
| `c4_decode` | decode | 242.90 ± 2.08 | 181.30 ± 3.60 | **1.3400×** | [1.3065, 1.3743] | 0.0722 | `faster` |
| `c1_wall_tok_s` | wall | 59.75 ± 0.47 | 53.35 ± 0.67 | **1.1202×** | [1.1050, 1.1355] | 0.0299 | `faster` |
| `c2_wall_tok_s` | wall | 103.93 ± 1.00 | 94.70 ± 0.98 | **1.0975×** | [1.0864, 1.1087] | 0.0239 | `faster` |
| `c4_wall_tok_s` | wall | 190.20 ± 0.76 | 142.23 ± 1.99 | **1.3374×** | [1.3144, 1.3609] | 0.0436 | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`; `decode_8k` resolved cleanly at `n=5` from `1.0383× [0.9788, 1.1014]` to `1.0550× [1.0381, 1.0721]`).

---

## 2. `mtp-qwen3.8-27b-q4_0` (`track1-b8-mtp-r2`, `spark`, `4/4` blocks)

- **Target Artifact (`qwen3.8-27b-q4_k_m`):** `8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b`
- **Drafter Artifact (`mtp-qwen3.8-27b-q4_0`):** `87f5882099d0c2a98cdc1d054002b9c6afab02d379bce11dede17df70c6d2970`
- **Checkpoints:** `/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747/{Qwen3.8-27B-Q4_K_M.gguf,mtp-Qwen3.8-27B-Q4_0.gguf}`
- **Protocol:** `n=4` interleaved ABBA blocks (`llmp_a1, llama_b1, llama_b2, llmp_a2` × 4) using `docs/experiments/m35-qwen38-27b-mtp/spec.py` prompts (8 corpus 1024-tok windows from `m35-f17/ids/ids.i32` + 4 agentic prompts from `agentic_prompts.json`), `gen=128`, `context=16384`, `slots=4`, `kv_cache_encoding=f16`, reference flags `-m /model/Qwen3.8-27B-Q4_K_M.gguf -md /model/mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngl 999 -fa on -ctk f16 -ctv f16 -c 16384 -np 4`.
- **Controls:** `greedy_ok = true` (all 4 blocks × 3 cells vs plain `llmp` C1 under 0.5-nat near-tie rule), `cache_n_violations = 0` (`timings.cache_n == 0` on every `llama-server` request).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` MTP mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `c1_decode` | decode | 22.61 ± 0.05 | 25.33 ± 0.20 | **0.8923×** | [0.8887, 0.8960] | 0.0055 | `slower` |
| `c2_decode` | decode | 41.74 ± 0.31 | 34.53 ± 0.48 | **1.2090×** | [1.1896, 1.2287] | 0.0264 | `faster` |
| `c4_decode` | decode | 63.72 ± 0.45 | 65.04 ± 1.54 | **0.9798×** | [0.9594, 1.0006] | 0.0270 | `unresolved` |
| `c1_wall_tok_s` | wall | 18.05 ± 0.03 | 18.52 ± 0.11 | **0.9747×** | [0.9714, 0.9782] | 0.0052 | `slower` |
| `c2_wall_tok_s` | wall | 28.53 ± 0.16 | 22.87 ± 0.21 | **1.2474×** | [1.2309, 1.2643] | 0.0226 | `faster` |
| `c4_wall_tok_s` | wall | 37.40 ± 0.16 | 33.23 ± 0.41 | **1.1254×** | [1.1165, 1.1343] | 0.0125 | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c1_decode` `0.8923×` `slower`, `c1_wall_tok_s` `0.9747×` `slower`, and `c4_decode` `0.9798×` `unresolved` under `b38727c2`'s `Encoding::kQ8_0` `<= 4` cap).

---

## 3. `bonsai-27b-q1_0` (`track1-b8-bonsai-r2`, `spark-b`, `speed 3/3`, `batch 1/3`)

- **Artifact:** `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/prism-ml/Bonsai-27B-gguf@f10afb355f104535e3e3e98cf7ab7795c72bd292/Bonsai-27B-Q1_0.gguf` (`3.54 GiB`)
- **Protocol:** `fast_abba.py --mode dual --split-phases auto --blocks 3 --repeats 1 --gen 128 --gen-long 256 --context 10240 --max-context 10240 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96` (`m35-f17/ids/ids.i32`), `--ref-image llmp-prism-cuda-reference:20261122`.
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`. Early-stopped Phase 2 after Block 1 (`c2_decode` Block 1 `0.9513× < 0.9600×`).

| Cell | Phase | `llmp` mean ± std (tok/s) | PrismML `llama.cpp` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1178.65 ± 5.83 | 1202.27 ± 8.94 | **0.9804×** | [0.9729, 0.9878] | 0.0058 | `slower` |
| `decode_8k` | decode | 47.47 ± 0.65 | 46.91 ± 0.53 | **1.0118×** | [0.9972, 1.0266] | 0.0118 | `unresolved` |
| `c1_decode` | decode | 51.25 ± 0.17 | 51.48 ± 1.78 | **0.9958×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 79.45 ± 0.44 | 83.52 ± 1.21 | **0.9513×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 129.81 ± 1.44 | 113.41 ± 1.98 | **1.1446×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 37.70 ± 0.10 | 37.61 ± 0.18 | **1.0024×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 51.16 ± 0.40 | 52.27 ± 0.07 | **0.9788×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 68.32 ± 0.40 | 62.45 ± 0.16 | **1.0940×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`**.

---

## 4. `ternary-bonsai-27b-pq2_0` (`track1-b8-bonsai-r2`, `spark-b`, `speed 3/3`, `batch 1/3`)

- **Artifact:** `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d/Ternary-Bonsai-27B-PQ2_0.gguf` (`6.67 GiB`)
- **Protocol:** Same as `bonsai-27b-q1_0` above.
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`, `split_phases = true`. Early-stopped Phase 2 after Block 1 (`c1_decode` `0.9544×` and `c2_decode` `0.9576× < 0.9600×`).

| Cell | Phase | `llmp` mean ± std (tok/s) | PrismML `llama.cpp` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1099.89 ± 1.61 | 1104.86 ± 9.84 | **0.9955×** | [0.9742, 1.0173] | 0.0156 | `unresolved` |
| `decode_8k` | decode | 28.30 ± 0.08 | 29.45 ± 0.56 | **0.9611×** | [0.9456, 0.9769] | 0.0117 | `slower` |
| `c1_decode` | decode | 29.89 ± 0.05 | 31.31 ± 0.22 | **0.9544×** | - | 0.0000 | `unresolved` |
| `c2_decode` | decode | 51.68 ± 0.12 | 53.97 ± 0.47 | **0.9576×** | - | 0.0000 | `unresolved` |
| `c4_decode` | decode | 91.52 ± 0.19 | 91.40 ± 0.05 | **1.0013×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 24.14 ± 0.01 | 25.27 ± 0.22 | **0.9551×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 36.24 ± 0.25 | 38.18 ± 0.15 | **0.9491×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 52.07 ± 0.19 | 52.89 ± 0.26 | **0.9845×** | - | 0.0000 | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`**.
