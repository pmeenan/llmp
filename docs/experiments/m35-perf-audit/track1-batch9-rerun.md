<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 9: Interleaved ABBA (`n=3`) D-142 Qualification Reruns vs `vLLM v0.33.0`

Date: 2026-11-24  
Host: `spark` (`spark-c4e2`), `--gpu` exclusive jobs, `--owner track1-b9`  
Candidate: `llmp-runtime` (workstation `cross` build from `fecefa1a`, including `0fac614d` `Track2-Decode-Attn-LMHead` and `ed534347` `Track2-NVFP4-FP8-Part2`)  
Reference: `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `--dtype bfloat16 --kv-cache-dtype bfloat16 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}'`, plus `--max-num-batched-tokens 8192` for Gemma 4 NVFP4)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` (`--blocks 3 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024`).
- **Interleaving:** Paired ABBA blocks (`llmp -> vllm -> vllm -> llmp`, up to 3 blocks).
  - `gemma-2-27b-it-bf16` (`--mode swap`, `depth=7680`, `context=8192`, `max_context=8192`, `--vllm-gpu-util 0.65`).
  - `llama-3.3-70b-instruct-awq` (`--mode swap`, `depth=8192`, `context=16384`, `--vllm-gpu-util 0.65`).
  - `gemma-4-31b-it-nvfp4` (`--mode swap`, `depth=8192`, `context=16384`, `--vllm-gpu-util 0.65`).
  - `gemma-4-26b-a4b-nvfp4` (`--mode dual`, `depth=8192`, `context=16384`, `--vllm-gpu-util 0.40`).
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm in `swap` mode; fresh `data_dir` per native arm.
- **Gate evaluation:** `tools/parity_gate.py` (`evaluate_gate`). Under D-142, `QUALIFIED` requires every required cell to be `faster` (no offsetting across phases), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Job ID (Host, Status) | Log Path | Blocks | `greedy_ok` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Verdict |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `gemma-2-27b-it-bf16` | `track1-b9-g2` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b9-g2/log` | 3/3 | **`true`** | **8/8** (`1.0070×–1.2430×`) | 0 | **`QUALIFIED`** |
| `llama-3.3-70b-instruct-awq` | `track1-b9-l33-r2` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b9-l33-r2/log` | 3/3 | **`true`** | 1/8 (`prefill_8k` `1.0440×`) | 7/8 `slower` (`0.9345×–0.9849×`) | **`NOT_QUALIFIED`** |
| `gemma-4-31b-it-nvfp4` | `track1-b9-g4` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b9-g4/log` | 1/3 | **`false`** (`c4` in `b1_llmp_1`, `b1_llmp_4`) | 0/8 (n=1 `unresolved`) | Early-stop Block 1 (`greedy_ok=false`); Block 1 speed `1.0014×–1.2898×` (wall `c4` `0.9939×`) | **`NOT_QUALIFIED (early_stop_block1)`** |
| `gemma-4-26b-a4b-nvfp4` | `track1-b9-g4` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b9-g4/log` | 1/3 | **`false`** (`c2`, `c4` in `b1_llmp_1`, `b1_llmp_4`) | 0/8 (n=1 `unresolved`) | Early-stop Block 1 (`greedy_ok=false`); Block 1 speed `1.0010×–1.2934×` | **`NOT_QUALIFIED (early_stop_block1)`** |

---

## 1. `gemma-2-27b-it-bf16` (`track1-b9-g2`, `spark`, `rc 0`)

- **Artifact:** `06a4ca767e9fc547dfed0ac5e28e987ee0ea87d32265a116b276489be06da15d` (`50.74 GiB`)
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/google/gemma-2-27b-it@aaf20e6b`
- **Controls:** `mode=swap`, `blocks=3/3`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7680` | prefill | 1450.60 ± 10.74 | 1391.00 ± 11.12 | **1.0429×** | [1.0196, 1.0667] | 0.0168 | `faster` |
| `decode_7680` | decode | 4.08 ± 0.00 | 3.28 ± 0.00 | **1.2430×** | [1.2420, 1.2441] | 0.0008 | `faster` |
| `c1_decode` | decode | 4.21 ± 0.02 | 3.40 ± 0.00 | **1.2370×** | [1.2273, 1.2468] | 0.0073 | `faster` |
| `c2_decode` | decode | 8.39 ± 0.03 | 8.11 ± 0.02 | **1.0345×** | [1.0312, 1.0378] | 0.0027 | `faster` |
| `c4_decode` | decode | 15.88 ± 0.04 | 15.77 ± 0.11 | **1.0070×** | [1.0002, 1.0139] | 0.0053 | `faster` |
| `c1_wall_tok_s` | wall | 4.14 ± 0.02 | 3.36 ± 0.00 | **1.2322×** | [1.2214, 1.2431] | 0.0082 | `faster` |
| `c2_wall_tok_s` | wall | 7.98 ± 0.03 | 7.82 ± 0.00 | **1.0206×** | [1.0154, 1.0259] | 0.0037 | `faster` |
| `c4_wall_tok_s` | wall | 14.71 ± 0.02 | 14.61 ± 0.11 | **1.0073×** | [1.0009, 1.0136] | 0.0051 | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`, `c4_decode` improved from `1.0000×` `[0.9879, 1.0122]` in Batch 6 to **`1.0070×`** `[1.0002, 1.0139]`).

---

## 2. `llama-3.3-70b-instruct-awq` (`track1-b9-l33-r2`, `spark`, `rc 0`)

- **Artifact:** `951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a` (`37.06 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`
- **Controls:** `mode=swap`, `blocks=3/3`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 412.41 ± 1.79 | 395.02 ± 0.55 | **1.0440×** | [1.0426, 1.0454] | 0.0010 | `faster` |
| `decode_8k` | decode | 5.41 ± 0.01 | 5.49 ± 0.03 | **0.9849×** | [0.9764, 0.9935] | 0.0066 | `slower` |
| `c1_decode` | decode | 5.65 ± 0.04 | 5.87 ± 0.00 | **0.9636×** | [0.9523, 0.9750] | 0.0082 | `slower` |
| `c2_decode` | decode | 11.19 ± 0.04 | 11.53 ± 0.04 | **0.9709×** | [0.9614, 0.9805] | 0.0077 | `slower` |
| `c4_decode` | decode | 21.91 ± 0.04 | 22.46 ± 0.03 | **0.9753×** | [0.9695, 0.9811] | 0.0045 | `slower` |
| `c1_wall_tok_s` | wall | 5.04 ± 0.03 | 5.30 ± 0.00 | **0.9516×** | [0.9417, 0.9617] | 0.0075 | `slower` |
| `c2_wall_tok_s` | wall | 8.99 ± 0.04 | 9.48 ± 0.03 | **0.9481×** | [0.9383, 0.9580] | 0.0080 | `slower` |
| `c4_wall_tok_s` | wall | 14.73 ± 0.03 | 15.76 ± 0.01 | **0.9345×** | [0.9310, 0.9380] | 0.0025 | `slower` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (`prefill_8k` `1.0440×` `faster`, all decode/wall cells `0.9345×–0.9849×` `slower`).

---

## 3. `gemma-4-31b-it-nvfp4` (`track1-b9-g4`, `spark`, `rc 0`)

- **Artifact:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (`30.42 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
- **Controls:** `mode=swap`, `blocks=1/3` (early-stopped after Block 1), `greedy_ok=false` (`b1_llmp_1 c4`, `b1_llmp_4 c4`), `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1791.21 ± 8.83 | 1388.72 ± 5.79 | **1.2898×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 6.91 ± 0.00 | 6.62 ± 0.01 | **1.0429×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 7.03 ± 0.00 | 6.74 ± 0.00 | **1.0424×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 13.80 ± 0.01 | 13.28 ± 0.03 | **1.0393×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 25.10 ± 0.04 | 25.07 ± 0.02 | **1.0014×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 6.86 ± 0.00 | 6.61 ± 0.00 | **1.0388×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 12.96 ± 0.01 | 12.69 ± 0.03 | **1.0210×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 22.78 ± 0.04 | 22.92 ± 0.00 | **0.9939×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (blocked by `greedy_ok=false` at `c4`; all Block 1 speed cells `>= 1.0014×`, up from `0.930×–1.024×` in `m35-g4-31b-nvfp4`).

---

## 4. `gemma-4-26b-a4b-nvfp4` (`track1-b9-g4`, `spark`, `rc 0`)

- **Artifact:** `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` (`17.53 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6`
- **Controls:** `mode=dual` (`--vllm-gpu-util 0.40`), `blocks=1/3` (early-stopped after Block 1), `greedy_ok=false` (`b1_llmp_1 c2/c4`, `b1_llmp_4 c2/c4`), `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 7487.63 ± 28.37 | 6624.38 ± 3.24 | **1.1303×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 37.21 ± 0.17 | 28.90 ± 0.02 | **1.2873×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 38.08 ± 0.18 | 29.45 ± 0.00 | **1.2934×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 65.89 ± 0.88 | 61.99 ± 0.07 | **1.0629×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 105.30 ± 0.73 | 104.54 ± 0.78 | **1.0073×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 36.30 ± 0.09 | 28.58 ± 0.00 | **1.2702×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 60.78 ± 0.35 | 58.55 ± 0.07 | **1.0381×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 95.26 ± 1.02 | 95.17 ± 0.04 | **1.0010×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (blocked by `greedy_ok=false` at `c2`/`c4`; all Block 1 speed & wall cells `>= 1.0010×`, up from `0.912×–1.308×` in `m35-g4nv26`).
