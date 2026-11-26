<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Nemotron NVFP4 D-142 Qualification Sweep (`cf7e8d91`)

Date: 2026-11-26  
Host: `spark-b` (`spark-56f5`), `--gpu` exclusive jobs `track1-nemotron-nvfp4-sweep2` (`rc 0`, `--owner nemotron-nvfp4`, ticket `4494`) and `track1-nemotron-super-abba` (`rc 0`, `--owner nemotron-nvfp4`, ticket `4496`)  
Logs:
- `/home/pmeenan/.local/share/llmp/jobs/track1-nemotron-nvfp4-sweep2/log` (`nemotron-3.5-lightning-30b-a3b-nvfp4`, `nemotron-3.5-bolt-74b-a9b-24gb`)
- `/home/pmeenan/.local/share/llmp/jobs/track1-nemotron-super-abba/log` (`nemotron-3-super-120b-a12b-nvfp4`)

Candidate: `llmp-runtime` (prebuilt `main` AArch64 `cross` build from `cf7e8d91`, post-`b4ac6cda`/`1a3820e9`/`706879cb`/`15b34eb1`, binary `/tmp/llmp-main/cf7e8d91/llmp-runtime`, SHA-256 `c9f60245e4dddc428b02adb36d48337fccf0343f7149ccb4d68e34848c1d41e2`)  
Reference: `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `--dtype bfloat16 --kv-cache-dtype bfloat16 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' --trust-remote-code`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` (`--blocks 4 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384`).
- **Token IDs:** `ids.i32` generated from `m3-reference-corpus.txt` (`55381941...`), SHA-256 `114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2`.
- **Models & Modes:**
  - `nemotron-3.5-lightning-30b-a3b-nvfp4`: `--mode dual --vllm-gpu-util 0.40 --blocks 4`
  - `nemotron-3.5-bolt-74b-a9b-24gb`: `--mode dual --vllm-gpu-util 0.40 --blocks 4`
  - `nemotron-3-super-120b-a12b-nvfp4`: `--mode swap --vllm-gpu-util 0.65 --blocks 4`
- **Cache state:** `llmp-drop-caches` executed before each model and before every `swap` arm; `cache_n_violations=0` on all three runs.
- **Gate evaluation:** `tools/parity_gate.py`. Under D-142, `QUALIFIED` requires every required cell to be `faster` (`n >= 2` blocks with 95% CI strictly above `1.000×`), no wall cross-check `slower`, and `greedy_ok=true` on all native arms.

## Summary Verdict

| Model | Job ID (Host, Status) | Log Path | Blocks | `greedy_ok` | `cache_n_violations` | Blocking / Early-Stop Cells | D-142 Verdict |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| `nemotron-3.5-lightning-30b-a3b-nvfp4` | `track1-nemotron-nvfp4-sweep2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-nemotron-nvfp4-sweep2/log` | 1/4 | `true` | 0 | `prefill_8k` (`0.9264×`), `c4_decode` (`0.9305×`) | **`NOT_QUALIFIED (early_stop_block1)`** |
| `nemotron-3.5-bolt-74b-a9b-24gb` | `track1-nemotron-nvfp4-sweep2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-nemotron-nvfp4-sweep2/log` | 1/4 | `true` | 0 | `prefill_8k` (`0.9436×`) | **`NOT_QUALIFIED (early_stop_block1)`** |
| `nemotron-3-super-120b-a12b-nvfp4` | `track1-nemotron-super-abba` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-nemotron-super-abba/log` | 1/4 | `true` | 0 | `c4_decode` (`0.9311×`) | **`NOT_QUALIFIED (early_stop_block1)`** |

---

## 1. `nemotron-3.5-lightning-30b-a3b-nvfp4` (`track1-nemotron-nvfp4-sweep2`, `spark-b`)

- **Artifact:** `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (`20.10 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8`
- **Controls:** `mode=dual` (`--vllm-gpu-util 0.40`), `blocks=1/4` (early-stopped after Block 1), `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 6299.01 ± 20.10 | 6799.15 ± 8.65 | **0.9264×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 81.92 ± 2.03 | 78.17 ± 0.34 | **1.0479×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 81.38 ± 0.32 | 78.51 ± 0.31 | **1.0365×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 124.03 ± 4.70 | 124.99 ± 0.01 | **0.9920×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 166.89 ± 0.51 | 179.36 ± 0.42 | **0.9305×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 69.85 ± 0.50 | 71.15 ± 0.10 | **0.9817×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 101.85 ± 0.52 | 109.87 ± 0.01 | **0.9270×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 136.18 ± 0.84 | 149.70 ± 0.33 | **0.9097×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (`prefill_8k` `0.9264×` and `c4_decode` `0.9305×` below `--fail-fast 0.96`; `c2_decode` `0.9920×` also below `1.000×`; `decode_8k` `1.0479×` and `c1_decode` `1.0365×` are above `1.000×`; `greedy_ok=true`).

---

## 2. `nemotron-3.5-bolt-74b-a9b-24gb` (`track1-nemotron-nvfp4-sweep2`, `spark-b`)

- **Artifact:** `34b5d1ed6d869ebff66d404d86402c006b1bc80b3617e02f05f39f0af1f7fd0a` (`22.46 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a`
- **Controls:** `mode=dual` (`--vllm-gpu-util 0.40`), `blocks=1/4` (early-stopped after Block 1), `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1874.20 ± 4.08 | 1986.12 ± 0.25 | **0.9436×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 40.98 ± 0.96 | 33.86 ± 0.03 | **1.2099×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 41.10 ± 0.20 | 34.14 ± 0.04 | **1.2040×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 69.43 ± 2.36 | 62.58 ± 0.12 | **1.1092×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 103.54 ± 0.66 | 101.16 ± 5.47 | **1.0243×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 33.84 ± 0.00 | 29.93 ± 0.04 | **1.1307×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 51.27 ± 0.31 | 50.41 ± 0.05 | **1.0171×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 70.41 ± 0.49 | 72.45 ± 2.72 | **0.9723×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (`prefill_8k` `0.9436×` below `--fail-fast 0.96`; all 4 decode cells are `1.0243×–1.2099×`, `greedy_ok=true`).

---

## 3. `nemotron-3-super-120b-a12b-nvfp4` (`track1-nemotron-super-abba`, `spark-b`)

- **Artifact:** `ba2b995112049d36d2f8703dee9c56e8d17aba60ac61c77c491012963232e0bb` (`74.85 GiB`)
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54`
- **Controls:** `mode=swap` (`--vllm-gpu-util 0.65`), `blocks=1/4` (early-stopped after Block 1), `greedy_ok=true`, `cache_n_violations=0`.
- **Note:** Initial attempt in `track1-nemotron-nvfp4-sweep2` timed out at 900s waiting for vLLM to load the 69 GiB checkpoint from `/mnt/llm` after `llmp-drop-caches`; `track1-nemotron-super-abba` used the locally staged checkpoint on `spark-b`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2376.67 ± 9.23 | 2281.62 ± 45.22 | **1.0418×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 16.81 ± 0.07 | 15.78 ± 0.02 | **1.0652×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 16.73 ± 0.05 | 15.81 ± 0.05 | **1.0581×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 28.05 ± 0.07 | 27.18 ± 0.19 | **1.0320×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 38.85 ± 0.01 | 41.73 ± 0.69 | **0.9311×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 15.47 ± 0.02 | 14.80 ± 0.01 | **1.0448×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 24.05 ± 0.03 | 25.05 ± 0.17 | **0.9603×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 34.01 ± 0.01 | 36.37 ± 0.07 | **0.9351×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (`c4_decode` `0.9311×` below `--fail-fast 0.96`; `prefill_8k` `1.0418×`, `decode_8k` `1.0652×`, `c1_decode` `1.0581×`, and `c2_decode` `1.0320×` are above `1.000×`; `greedy_ok=true`).
