<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Post-`706879cb` NVFP4/FP8 D-142 Qualification Sweep (`n=4`)

Date: 2026-11-26  
HEAD SHA: `94e7f12d` (post-`b4ac6cda` / `1a3820e9` / `706879cb`)  
Candidate binary: prebuilt `main` `6dc2dc93` `cross` AArch64 `/tmp/llmp-main/6dc2dc93/llmp-runtime` (`sha256` `e2cd54dca31b24955ad446042864eea9b7cf6bf2e236e9b88fd8fbfdbfd67f1d`, identical C++/CUDA runtime code to `94e7f12d`)  
Reference: `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `--dtype bfloat16 --kv-cache-dtype bfloat16 --gpu-memory-utilization 0.65 --max-model-len 16384 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-batched-tokens 8192`)

## Protocol & Controls (D-142 as amended 2026-11-26)

- **Runner:** `tools/fast_abba.py --mode swap --vllm-gpu-util 0.65 --blocks 4 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384 --ref-extra-arg=--max-num-batched-tokens --ref-extra-arg=8192`.
- **Gate evaluation:** `tools/parity_gate.py --equiv-bound 0.01` (D-142 1% parity bound: `ci_high >= 1.0000×` and 95% one-sided lower bound `>= 0.9900×` passes as `parity`; any reproducible loss `ci_high < 1.0000×` fails as `slower`; `greedy_ok` is diagnostic-only).
- **Cache state:** `spark-job --gpu` dropped page cache before job start, and `fast_abba.py` ran `sudo -n /usr/local/sbin/llmp-drop-caches` before every `swap` arm (`cache_n_violations=0` across all 3 models).
- **Jobs:**
  - `spark-b` (`spark-56f5`), `--gpu` exclusive `track1-nvfp4-fp8-sweep` (ticket `4488`, log `/home/pmeenan/.local/share/llmp/jobs/track1-nvfp4-fp8-sweep/log`): completed `gemma-4-31b-it-nvfp4` (`4/4` blocks) and `qwen3.8-27b-nvfp4` (`4/4` blocks), then hit the `14400 s` timeout during `qwen3.8-27b-fp8`.
  - `spark` (`spark-c4e2`), `--gpu` exclusive `track1-qwen38-fp8-sweep` (ticket `4618`, log `/home/pmeenan/.local/share/llmp/jobs/track1-qwen38-fp8-sweep/log`): dedicated `4/4` blocks run for `qwen3.8-27b-fp8`.

## Summary Verdict

| Model | Job ID (Host) | Blocks | `greedy_ok` | `cache_n_violations` | `faster` / `parity` | `slower` | `unresolved` | D-142 Verdict (`--equiv-bound 0.01`) | `approvals.cc` Status |
| --- | --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `gemma-4-31b-it-nvfp4` | `track1-nvfp4-fp8-sweep` (`spark-b`) | 4/4 | `true` | 0 | 6 `faster`, 1 `parity` (`c4_decode`) | 1 (`c4_wall_tok_s`) | 0 | **`NOT_QUALIFIED`** | `kSlower` (was `kUnresolved`) |
| `qwen3.8-27b-nvfp4` | `track1-nvfp4-fp8-sweep` (`spark-b`) | 4/4 | `true` | 0 | 1 `faster` (`prefill_8k`) | 3 (`c4_decode`, `c2_wall`, `c4_wall`) | 4 (`decode_8k`, `c1`, `c2`, `c1_wall`) | **`NOT_QUALIFIED`** | `kSlower` |
| `qwen3.8-27b-fp8` | `track1-qwen38-fp8-sweep` (`spark`) | 4/4 | `true` | 0 | 5 `faster` | 3 (`prefill_8k`, `c4_decode`, `c4_wall`) | 0 | **`NOT_QUALIFIED`** | `kSlower` |

---

## 1. `gemma-4-31b-it-nvfp4` (`track1-nvfp4-fp8-sweep`, `spark-b`)

- **Artifact:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (`30.42 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
- **Controls:** `mode=swap`, `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Block Ratios | Spread | `parity_gate.py` (`--equiv-bound 0.01`) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 1778.07 ± 8.53 | 1402.68 ± 13.59 | **1.2677×** | [1.2552, 1.2802] | [1.2638, 1.2662, 1.2616, 1.2792] | 0.0176 | `faster` |
| `decode_8k` | decode | 6.69 ± 0.09 | 6.57 ± 0.01 | **1.0186×** | [1.0016, 1.0359] | [1.0187, 1.0282, 1.0037, 1.0240] | 0.0245 | `faster` |
| `c1_decode` | decode | 6.89 ± 0.02 | 6.68 ± 0.01 | **1.0315×** | [1.0298, 1.0331] | [1.0300, 1.0316, 1.0318, 1.0325] | 0.0025 | `faster` |
| `c2_decode` | decode | 13.91 ± 0.08 | 12.68 ± 0.63 | **1.0985×** | [1.0491, 1.1501] | [1.0519, 1.1161, 1.1137, 1.1136] | 0.0642 | `faster` |
| `c4_decode` | decode | 24.87 ± 0.12 | 24.92 ± 0.04 | **0.9980×** | [0.9918, 1.0043] | [0.9923, 0.9992, 0.9997, 1.0010] | 0.0087 | `parity` |
| `c1_wall_tok_s` | wall | 6.73 ± 0.01 | 6.55 ± 0.00 | **1.0284×** | [1.0268, 1.0299] | [1.0271, 1.0281, 1.0292, 1.0290] | 0.0021 | `faster` |
| `c2_wall_tok_s` | wall | 12.69 ± 0.07 | 12.15 ± 0.57 | **1.0451×** | [1.0002, 1.0919] | [1.0028, 1.0607, 1.0593, 1.0586] | 0.0579 | `faster` |
| `c4_wall_tok_s` | wall | 22.57 ± 0.12 | 22.79 ± 0.03 | **0.9904×** | [0.9826, 0.9982] | [0.9831, 0.9920, 0.9928, 0.9936] | 0.0105 | `slower` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (all 5 required speed cells pass — 4 `faster`, `c4_decode` `parity` — but `c4_wall_tok_s` is `slower` at `0.9904×` `[0.9826, 0.9982]`).

---

## 2. `qwen3.8-27b-nvfp4` (`track1-nvfp4-fp8-sweep`, `spark-b`)

- **Artifact:** `16271518fbee003a58da5fa316ba83d44358af29b8b1f87d864b19d02a397532` (`20.44 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80`
- **Controls:** `mode=swap`, `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Block Ratios | Spread | `parity_gate.py` (`--equiv-bound 0.01`) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 3037.37 ± 16.79 | 2773.98 ± 54.19 | **1.0951×** | [1.0649, 1.1262] | [1.0888, 1.0821, 1.1240, 1.0861] | 0.0420 | `faster` |
| `decode_8k` | decode | 11.69 ± 0.08 | 11.77 ± 0.20 | **0.9929×** | [0.9740, 1.0122] | [0.9955, 1.0020, 0.9988, 0.9755] | 0.0265 | `unresolved` |
| `c1_decode` | decode | 11.93 ± 0.07 | 12.03 ± 0.20 | **0.9926×** | [0.9741, 1.0114] | [0.9948, 0.9995, 1.0005, 0.9755] | 0.0250 | `unresolved` |
| `c2_decode` | decode | 22.84 ± 0.14 | 23.15 ± 0.34 | **0.9870×** | [0.9705, 1.0038] | [0.9926, 0.9925, 0.9916, 0.9714] | 0.0212 | `unresolved` |
| `c4_decode` | decode | 42.29 ± 0.24 | 44.40 ± 0.72 | **0.9526×** | [0.9323, 0.9733] | [0.9623, 0.9563, 0.9581, 0.9338] | 0.0285 | `slower` |
| `c1_wall_tok_s` | wall | 11.61 ± 0.07 | 11.78 ± 0.19 | **0.9862×** | [0.9679, 1.0048] | [0.9892, 0.9940, 0.9925, 0.9692] | 0.0248 | `unresolved` |
| `c2_wall_tok_s` | wall | 21.47 ± 0.13 | 22.09 ± 0.31 | **0.9720×** | [0.9571, 0.9873] | [0.9775, 0.9767, 0.9762, 0.9579] | 0.0195 | `slower` |
| `c4_wall_tok_s` | wall | 37.86 ± 0.22 | 40.34 ± 0.59 | **0.9386×** | [0.9214, 0.9560] | [0.9453, 0.9413, 0.9452, 0.9226] | 0.0227 | `slower` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (`c4_decode`, `c2_wall_tok_s`, `c4_wall_tok_s` `slower`; `decode_8k`, `c1_decode`, `c2_decode`, `c1_wall_tok_s` `unresolved` with one-sided 95% lower bounds `0.9747–0.9789× < 0.9900×`).

---

## 3. `qwen3.8-27b-fp8` (`track1-qwen38-fp8-sweep`, `spark`)

- **Artifact:** `d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744` (`28.77 GiB`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/Qwen/Qwen3.8-27B-FP8@017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- **Controls:** `mode=swap`, `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM v0.33.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Block Ratios | Spread | `parity_gate.py` (`--equiv-bound 0.01`) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `prefill_8k` | prefill | 2160.18 ± 6.69 | 2322.49 ± 8.16 | **0.9301×** | [0.9283, 0.9319] | [0.9310, 0.9309, 0.9299, 0.9286] | 0.0024 | `slower` |
| `decode_8k` | decode | 8.19 ± 0.03 | 7.70 ± 0.03 | **1.0630×** | [1.0574, 1.0685] | [1.0673, 1.0630, 1.0627, 1.0588] | 0.0085 | `faster` |
| `c1_decode` | decode | 8.32 ± 0.03 | 7.79 ± 0.05 | **1.0671×** | [1.0605, 1.0739] | [1.0727, 1.0667, 1.0668, 1.0624] | 0.0103 | `faster` |
| `c2_decode` | decode | 16.10 ± 0.05 | 15.66 ± 0.08 | **1.0278×** | [1.0228, 1.0328] | [1.0287, 1.0275, 1.0313, 1.0237] | 0.0076 | `faster` |
| `c4_decode` | decode | 29.07 ± 0.07 | 30.44 ± 0.13 | **0.9550×** | [0.9509, 0.9592] | [0.9521, 0.9538, 0.9581, 0.9561] | 0.0060 | `slower` |
| `c1_wall_tok_s` | wall | 8.11 ± 0.03 | 7.64 ± 0.05 | **1.0617×** | [1.0550, 1.0684] | [1.0675, 1.0611, 1.0607, 1.0574] | 0.0101 | `faster` |
| `c2_wall_tok_s` | wall | 15.18 ± 0.04 | 14.95 ± 0.08 | **1.0156×** | [1.0107, 1.0204] | [1.0166, 1.0148, 1.0191, 1.0118] | 0.0073 | `faster` |
| `c4_wall_tok_s` | wall | 26.20 ± 0.06 | 27.72 ± 0.15 | **0.9451×** | [0.9397, 0.9505] | [0.9415, 0.9442, 0.9497, 0.9450] | 0.0082 | `slower` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (`prefill_8k` `0.9301×`, `c4_decode` `0.9550×`, `c4_wall_tok_s` `0.9451×` `slower`).
