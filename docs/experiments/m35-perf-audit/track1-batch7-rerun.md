<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 7: Fast Dual-Resident ABBA (`n=3`) D-142 Qualification Reruns

Date: 2026-11-24  
Host: `spark` (`spark-c4e2`), `--gpu` exclusive job `track1-b7-all5-r3` (ticket `4407`, `--owner track1-b7`, `--timeout 3600`, wall time `13:13:19`–`13:40:10`, `rc 0`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log`  
Candidate: `llmp-runtime` (workstation `cross` build from `main` `b5bdcfa4`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16 -np 4`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py` in **dual-resident mode** (`--mode dual --blocks 3 --repeats 1 --gen-long 256 --fail-fast 0.96 --slots 4`). Both `llmp-runtime` and `llama-server` stay resident in 128 GiB RAM simultaneously (2 server loads per model, strictly sequential `A -> B -> B -> A × N`, zero GPU overlap).
- **Reference context:** `--ref-context` set to `4 × context` (`65536` for `16384`, `40960` for `10240`, `32768` for `8192`) so `llama-server` with `-np 4` has full per-slot context (`>= context`).
- **Prompts & lengths:** Exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model), `depth=8192` (`command-r7b-12-2024-q8_0` auto-capped to `7936` via `--max-context 8192`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Cache & correctness controls:** `cache_prompt: false` passed to `llama-server` and `timings.cache_n == 0` verified on every row (`cache_n_violations = 0` across all 5 models). Block-1 fail-fast (`--fail-fast 0.96` or `greedy_ok == false`) stopped all 5 models after Block 1 (`1/3` blocks completed, `n=2` observations per engine per cell).
- **Note on Command-R 7B:** The batch list named `command-r-7b-q4_k_m`; the archived and approved Command-R 7B checkpoint in `src/runtime/approvals.cc` and `v1-ids.json` is `command-r7b-12-2024-q8_0` (`c4ai-command-r7b-12-2024-Q8_0.gguf`, 7.95 GiB), which was run here.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | Early-Stop Reason (Block 1) | D-142 Qualification |
| --- | --- | --- | :---: | :---: | :---: | --- | --- |
| `gemma-3-4b-it-qat-q4_0` | `track1-b7-all5-r3` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log` | `1/3` | **`true`** | `0` | `c4_decode` Block 1 ratio `0.9074× < 0.9600×` | **`NOT_QUALIFIED (early_stop_block1)`** |
| `phi35-mini-q8_0` | `track1-b7-all5-r3` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log` | `1/3` | **`true`** | `0` | `c4_decode` Block 1 ratio `0.8761× < 0.9600×` | **`NOT_QUALIFIED (early_stop_block1)`** |
| `command-r7b-12-2024-q8_0` | `track1-b7-all5-r3` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log` | `1/3` | **`true`** | `0` | `c4_decode` Block 1 ratio `0.9219× < 0.9600×` | **`NOT_QUALIFIED (early_stop_block1)`** |
| `gemma-4-31b-it-ud-q4_k_xl` | `track1-b7-all5-r3` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log` | `1/3` | **`false`** (`c4`) | `0` | `b1_llmp_1 c4 greedy_ok=false`, `b1_llmp_4 c4 greedy_ok=false` | **`NOT_QUALIFIED (early_stop_block1)`** |
| `qwen3.5-4b-nvfp4-gguf` | `track1-b7-all5-r3` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b7-all5-r3/log` | `1/3` | **`true`** | `0` | `prefill_8k` Block 1 ratio `0.8188× < 0.9600×` | **`NOT_QUALIFIED (early_stop_block1)`** |

*(Note: Because all 5 models triggered Block-1 fail-fast at `1/3` blocks, `parity_gate.py` reports `95% CI = -`, `spread = 0.0000`, and per-cell status `unresolved` since `>= 2` interleaved blocks are required for Student-t uncertainty.)*

---

## 1. `gemma-3-4b-it-qat-q4_0`

- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/gemma-3-4b-it-qat-Q4_0.gguf` (`2.35 GiB`)
- **Config:** `mode=dual`, `context=16384`, `ref_context=65536`, `slots=4`, `blocks=1/3`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reason:** `c4_decode Block 1 ratio 0.9074x < fail_fast 0.9600x`

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | --- | ---: | --- | ---: | --- |
| `prefill_8k` | 6787.37 ± 3.75 [6784.72–6790.03] | 6366.48 ± 36.31 [6340.80–6392.15] | **1.0661×** | - | 0.0000 | `unresolved` |
| `decode_8k` | 209.52 ± 9.13 [203.07–215.98] | 72.59 ± 0.53 [72.21–72.96] | **2.8852×** | - | 0.0000 | `unresolved` |
| `c1_decode` | 92.22 ± 1.84 [90.92–93.52] | 74.34 ± 1.23 [73.47–75.21] | **1.2405×** | - | 0.0000 | `unresolved` |
| `c2_decode` | 131.47 ± 10.68 [123.92–139.02] | 125.93 ± 0.33 [125.70–126.17] | **1.0423×** | - | 0.0000 | `unresolved` |
| `c4_decode` | 192.26 ± 0.55 [191.87–192.64] | 211.89 ± 1.03 [211.16–212.62] | **0.9074×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | 83.01 ± 1.14 [82.20–83.81] | 66.58 ± 0.52 [66.21–66.94] | **1.2467×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | 112.13 ± 6.33 [107.65–116.61] | 106.51 ± 0.02 [106.50–106.52] | **1.0519×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | 156.96 ± 1.01 [156.24–157.67] | 160.67 ± 0.15 [160.57–160.78] | **0.9769×** | - | 0.0000 | `unresolved` |

Verdict: **`NOT_QUALIFIED (early_stop_block1)`**.

---

## 2. `phi35-mini-q8_0`

- **Artifact:** `4f47e455caf572075471729934375caf9b187b153440a280ca4fc78fa7f14665`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3/Phi-3.5-mini-instruct-Q8_0.gguf` (`3.78 GiB`)
- **Config:** `mode=dual`, `context=10240`, `ref_context=40960`, `max_context=10240`, `slots=4`, `blocks=1/3`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reason:** `c4_decode Block 1 ratio 0.8761x < fail_fast 0.9600x`

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | --- | ---: | --- | ---: | --- |
| `prefill_8k` | 4822.74 ± 109.66 [4745.20–4900.28] | 3109.52 ± 324.51 [2880.05–3338.98] | **1.5550×** | - | 0.0000 | `unresolved` |
| `decode_8k` | 29.54 ± 0.96 [28.87–30.22] | 29.64 ± 0.83 [29.05–30.22] | **0.9967×** | - | 0.0000 | `unresolved` |
| `c1_decode` | 50.05 ± 0.29 [49.85–50.25] | 50.96 ± 1.57 [49.85–52.07] | **0.9823×** | - | 0.0000 | `unresolved` |
| `c2_decode` | 87.65 ± 0.30 [87.44–87.87] | 88.17 ± 0.42 [87.87–88.47] | **0.9941×** | - | 0.0000 | `unresolved` |
| `c4_decode` | 129.32 ± 0.04 [129.29–129.35] | 147.78 ± 9.97 [140.73–154.83] | **0.8761×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | 46.67 ± 0.32 [46.44–46.90] | 47.51 ± 0.37 [47.25–47.77] | **0.9824×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | 77.69 ± 0.20 [77.55–77.83] | 79.85 ± 0.39 [79.58–80.13] | **0.9729×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | 108.68 ± 0.16 [108.56–108.79] | 120.59 ± 1.39 [119.61–121.57] | **0.9012×** | - | 0.0000 | `unresolved` |

Verdict: **`NOT_QUALIFIED (early_stop_block1)`**.

---

## 3. `command-r7b-12-2024-q8_0`

- **Artifact:** `05a9ea5c1ffd9400069916bc4ee43dab73b8d06a9a0b51a50755d4ee1de1b992`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f/c4ai-command-r7b-12-2024-Q8_0.gguf` (`7.95 GiB`)
- **Config:** `mode=dual`, `context=8192`, `ref_context=32768`, `max_context=8192` (auto-capped depth `7936`), `slots=4`, `blocks=1/3`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reason:** `c4_decode Block 1 ratio 0.9219x < fail_fast 0.9600x`

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | --- | ---: | --- | ---: | --- |
| `prefill_7936` | 3428.85 ± 3.31 [3426.51–3431.19] | 2755.68 ± 32.03 [2733.02–2778.33] | **1.2443×** | - | 0.0000 | `unresolved` |
| `decode_7936` | 24.10 ± 0.04 [24.07–24.13] | 24.32 ± 0.35 [24.07–24.57] | **0.9909×** | - | 0.0000 | `unresolved` |
| `c1_decode` | 25.82 ± 0.00 [25.82–25.82] | 25.82 ± 0.05 [25.78–25.85] | **1.0001×** | - | 0.0000 | `unresolved` |
| `c2_decode` | 48.97 ± 0.05 [48.94–49.00] | 49.68 ± 0.33 [49.44–49.91] | **0.9858×** | - | 0.0000 | `unresolved` |
| `c4_decode` | 83.47 ± 0.02 [83.45–83.48] | 90.53 ± 0.73 [90.02–91.05] | **0.9219×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | 24.23 ± 0.03 [24.20–24.25] | 24.06 ± 0.10 [23.99–24.14] | **1.0068×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | 43.39 ± 0.04 [43.36–43.41] | 43.81 ± 0.23 [43.65–43.97] | **0.9904×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | 68.20 ± 0.03 [68.18–68.22] | 72.66 ± 0.27 [72.47–72.85] | **0.9386×** | - | 0.0000 | `unresolved` |

Verdict: **`NOT_QUALIFIED (early_stop_block1)`**.

---

## 4. `gemma-4-31b-it-ud-q4_k_xl`

- **Artifact:** `3b451704a2c0b43317a8176833a8c8f9ef11e2689ce060296748c994c1859b64`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-UD-Q4_K_XL.gguf` (`17.53 GiB`)
- **Config:** `mode=dual`, `context=16384`, `ref_context=65536`, `slots=4`, `blocks=1/3`
- **Controls:** `greedy_ok=false` (`b1_llmp_1 c4`, `b1_llmp_4 c4`), `cache_n_violations=0`
- **Early-stop reason:** `b1_llmp_1 c4 greedy_ok=false`, `b1_llmp_4 c4 greedy_ok=false`

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | --- | ---: | --- | ---: | --- |
| `prefill_8k` | 692.74 ± 231.02 [529.38–856.10] | 623.69 ± 109.47 [546.28–701.10] | **1.0878×** | - | 0.0000 | `unresolved` |
| `decode_8k` | 64.42 ± 4.46 [61.27–67.57] | 10.43 ± 0.23 [10.27–10.60] | **6.1673×** | - | 0.0000 | `unresolved` |
| `c1_decode` | 24.68 ± 0.01 [24.67–24.69] | 10.88 ± 0.21 [10.74–11.03] | **2.2680×** | - | 0.0000 | `unresolved` |
| `c2_decode` | 35.29 ± 10.30 [28.00–42.57] | 19.52 ± 0.52 [19.15–19.89] | **1.7690×** | - | 0.0000 | `unresolved` |
| `c4_decode` | 54.28 ± 1.00 [53.58–54.98] | 32.90 ± 0.65 [32.45–33.36] | **1.6497×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | 20.26 ± 0.03 [20.24–20.29] | 9.38 ± 0.04 [9.35–9.41] | **2.1608×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | 26.52 ± 5.95 [22.31–30.72] | 15.59 ± 0.05 [15.55–15.63] | **1.6795×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | 36.25 ± 0.51 [35.89–36.60] | 23.61 ± 0.18 [23.48–23.74] | **1.5349×** | - | 0.0000 | `unresolved` |

Verdict: **`NOT_QUALIFIED (early_stop_block1)`** (blocked by `greedy_ok=false` at C4 despite `1.0878×–6.1673×` throughput ratios).

---

## 5. `qwen3.5-4b-nvfp4-gguf`

- **Artifact:** `d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9ec432e38872ec9d9707183642cf885ad6/qwen3.5-4b-nvfp4.gguf` (`2.37 GiB`)
- **Config:** `mode=dual`, `context=10240`, `ref_context=40960`, `max_context=10240`, `slots=4`, `blocks=1/3`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reason:** `prefill_8k Block 1 ratio 0.8188x < fail_fast 0.9600x`

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | --- | ---: | --- | ---: | --- |
| `prefill_8k` | 5884.05 ± 44.14 [5852.84–5915.27] | 7186.09 ± 13.43 [7176.59–7195.58] | **0.8188×** | - | 0.0000 | `unresolved` |
| `decode_8k` | 71.19 ± 0.03 [71.17–71.22] | 71.05 ± 1.73 [69.83–72.27] | **1.0022×** | - | 0.0000 | `unresolved` |
| `c1_decode` | 76.13 ± 0.05 [76.09–76.16] | 74.00 ± 0.40 [73.72–74.29] | **1.0287×** | - | 0.0000 | `unresolved` |
| `c2_decode` | 136.13 ± 0.11 [136.05–136.21] | 132.83 ± 1.21 [131.97–133.68] | **1.0249×** | - | 0.0000 | `unresolved` |
| `c4_decode` | 225.78 ± 2.67 [223.90–227.67] | 206.17 ± 2.33 [204.53–207.82] | **1.0951×** | - | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | 68.50 ± 0.36 [68.24–68.76] | 67.55 ± 0.06 [67.51–67.59] | **1.0140×** | - | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | 112.76 ± 0.96 [112.08–113.44] | 113.87 ± 0.30 [113.66–114.08] | **0.9903×** | - | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | 169.47 ± 1.16 [168.66–170.29] | 163.27 ± 1.57 [162.16–164.38] | **1.0380×** | - | 0.0000 | `unresolved` |

Verdict: **`NOT_QUALIFIED (early_stop_block1)`**.
