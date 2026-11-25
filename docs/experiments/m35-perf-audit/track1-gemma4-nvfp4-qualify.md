<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Gemma 4 NVFP4 D-142 Qualification Rerun (`b20c42b8`)

Date: 2026-11-25  
Host: `spark-b` (`spark-56f5`), `--gpu` exclusive job `track1-g4-nvfp4-qual2` (`rc 0`, `--owner track1-g4-qual`, ticket 4344, `--timeout 5400`)  
Log: `/home/pmeenan/.local/share/llmp/jobs/track1-g4-nvfp4-qual2/log`  
Candidate: `llmp-runtime` (workstation `cross` build from `b20c42b8`, including `ab996875` `Track2-D256-GQA2-Attn` and `b20c42b8` `Track2-Gemma4-C2C4-Greedy`, binary sha256 `7970750a9527fa14f58981847bdae32a8120d236cb363af51ae87aebba4d500f`)  
Reference: `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `--dtype bfloat16 --kv-cache-dtype bfloat16 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-batched-tokens 8192`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` (`--repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384`).
- **Models & Modes:**
  - `gemma-4-26b-a4b-nvfp4`: `--mode dual --vllm-gpu-util 0.40 --blocks 5`
  - `gemma-4-31b-it-nvfp4`: `--mode swap --vllm-gpu-util 0.65 --blocks 3`
- **Cache state:** `spark-job` dropped page cache before job start (`MemFree 117.1G -> 117.2G`); `fast_abba.py` dropped page cache before each `swap` arm; `cache_n_violations=0` on both runs.
- **Gate evaluation:** `tools/parity_gate.py`. Under D-142, `QUALIFIED` requires every required cell to be `faster` (`n >= 2` blocks with CI above 1.0), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Job ID (Host, Status) | Log Path | Blocks | `greedy_ok` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Verdict |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `gemma-4-26b-a4b-nvfp4` | `track1-g4-nvfp4-qual2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-g4-nvfp4-qual2/log` | 1/5 | **`false`** (`c4` in `b1_llmp_1`, `b1_llmp_4`; `c2` now `true`) | 0/8 (`n=1` `unresolved`, 0 `slower`) | 5/5 required `unresolved` (`n=1`) | **`NOT_QUALIFIED (early_stop_block1)`** |
| `gemma-4-31b-it-nvfp4` | `track1-g4-nvfp4-qual2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-g4-nvfp4-qual2/log` | 1/3 | **`false`** (`c2`, `c4` in `b1_llmp_1`, `b1_llmp_4`) | 0/8 (`n=1` `unresolved`, 0 `slower`) | 5/5 required `unresolved` (`n=1`) | **`NOT_QUALIFIED (early_stop_block1)`** |

---

## 1. `gemma-4-26b-a4b-nvfp4` (`track1-g4-nvfp4-qual2`, `spark-b`)

- **Artifact:** `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` (`17.53 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6`
- **Controls:** `mode=dual` (`--vllm-gpu-util 0.40`), `blocks=1/5` (early-stopped after Block 1), `greedy_ok=false` (`b1_llmp_1 c4`, `b1_llmp_4 c4`; `c2` now passes), `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 7465.58 ± 52.53 | 6681.62 ± 14.64 | **1.1173×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 35.62 ± 0.12 | 28.93 ± 0.04 | **1.2313×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 37.19 ± 0.17 | 29.49 ± 0.02 | **1.2612×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 66.71 ± 3.02 | 61.50 ± 0.37 | **1.0842×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 104.93 ± 0.58 | 103.94 ± 0.64 | **1.0095×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 35.57 ± 0.03 | 28.62 ± 0.02 | **1.2429×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 60.29 ± 0.22 | 58.06 ± 0.34 | **1.0384×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 94.91 ± 0.86 | 94.77 ± 0.03 | **1.0014×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (early-stopped at Block 1 due to `greedy_ok=false` at `c4` in `b1_llmp_1` and `b1_llmp_4`; `c2` greedy parity is now resolved, and all 8 Block 1 speed & wall cells are `>= 1.0014×`).

---

## 2. `gemma-4-31b-it-nvfp4` (`track1-g4-nvfp4-qual2`, `spark-b`)

- **Artifact:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (`30.42 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
- **Controls:** `mode=swap` (`--vllm-gpu-util 0.65`), `blocks=1/3` (early-stopped after Block 1), `greedy_ok=false` (`b1_llmp_1 c2/c4`, `b1_llmp_4 c2/c4`), `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1786.58 ± 7.82 | 1404.41 ± 5.32 | **1.2721×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 6.69 ± 0.00 | 6.59 ± 0.00 | **1.0148×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 6.91 ± 0.00 | 6.71 ± 0.00 | **1.0301×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 14.01 ± 0.01 | 11.96 ± 0.02 | **1.1719×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 25.13 ± 0.01 | 24.95 ± 0.12 | **1.0072×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 6.75 ± 0.00 | 6.57 ± 0.00 | **1.0276×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 12.77 ± 0.00 | 11.50 ± 0.02 | **1.1109×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 22.80 ± 0.00 | 22.82 ± 0.08 | **0.9995×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (early-stopped at Block 1 due to `greedy_ok=false` at `c2` and `c4` in `b1_llmp_1` and `b1_llmp_4`; all 5 required Block 1 speed cells are `>= 1.0072×`, with `c4_wall_tok_s` at `0.9995×`).
