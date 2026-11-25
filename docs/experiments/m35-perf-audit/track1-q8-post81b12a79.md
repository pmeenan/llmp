<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Small `Q8_0` GGUF D-142 Qualification Post-`81b12a79` (`Q8BlockRowKernel`)

Date: 2026-11-25  
Host: `spark-b`, `--gpu` exclusive job `track1-q8-qual3` (ticket `4367`, `--owner track1-q8-qual`, `--timeout 3600`, start `08:05:40`, end `08:46:12`, `rc 0`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track1-q8-qual3/log`  
Candidate: `llmp-runtime` (workstation `cross` build on `81b12a79`, which includes `Q8BlockRowKernel` in `src/kernels/decode/decode_q8_0.cu`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96`, with `--blocks 5` for `command-r7b-12-2024-q8_0` and `llama-3.2-1b-instruct-q8_0`, and `--blocks 7` for `gemma-2-2b-it-q8_0` (which previously missed `QUALIFIED` by `0.0008` CI bound at `n=5` in [track2-small-gguf-c1-qualify.md](track2-small-gguf-c1-qualify.md)). Page cache dropped before the job by `spark-job --gpu` (`Cached 0.4G -> 0.2G`).
- **Prompts & lengths:** Exact GGUF token IDs (`/app/llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model), `depth=8192` (`7936` via `--max-context 8192` for `command-r7b-12-2024-q8_0` and `gemma-2-2b-it-q8_0`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Controls:** `cache_n_violations = 0` and `greedy_ok = true` on all 3 models across all blocks.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `command-r7b-12-2024-q8_0` | `track1-q8-qual3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-q8-qual3/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `decode_7936` (`1.0055×` `[0.9987, 1.0122]`, `unresolved`) | **`NOT_QUALIFIED`** | `kSlower` → **`kUnresolved`** |
| `llama-3.2-1b-instruct-q8_0` | `track1-q8-qual3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-q8-qual3/log` | `5/5` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kSlower` → **`kQualified`** |
| `gemma-2-2b-it-q8_0` | `track1-q8-qual3` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-q8-qual3/log` | `7/7` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |

---

## 1. `command-r7b-12-2024-q8_0` — **`NOT_QUALIFIED`** (`7/8 faster`, `decode_7936` `unresolved`)

- **Artifact:** `05a9ea5c1ffd9400069916bc4ee43dab73b8d06a9a0b51a50755d4ee1de1b992`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f/c4ai-command-r7b-12-2024-Q8_0.gguf` (`7.95 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 3773.21 ± 26.07 | 2750.93 ± 18.03 | **1.3716×** | [1.3597, 1.3836] | 0.0229 | `faster` |
| `decode_7936` | decode | 23.91 ± 0.06 | 23.78 ± 0.20 | **1.0055×** | [0.9987, 1.0122] | 0.0137 | `unresolved` |
| `c1_decode` | decode | 25.87 ± 0.11 | 25.11 ± 0.20 | **1.0303×** | [1.0208, 1.0400] | 0.0188 | `faster` |
| `c2_decode` | decode | 50.30 ± 0.24 | 48.24 ± 0.58 | **1.0427×** | [1.0338, 1.0516] | 0.0184 | `faster` |
| `c4_decode` | decode | 92.39 ± 0.73 | 86.99 ± 1.30 | **1.0621×** | [1.0403, 1.0844] | 0.0417 | `faster` |
| `c1_wall_tok_s` | wall | 24.44 ± 0.09 | 23.45 ± 0.18 | **1.0422×** | [1.0339, 1.0505] | 0.0152 | `faster` |
| `c2_wall_tok_s` | wall | 44.89 ± 0.20 | 42.41 ± 0.39 | **1.0583×** | [1.0508, 1.0659] | 0.0147 | `faster` |
| `c4_wall_tok_s` | wall | 75.31 ± 0.62 | 69.55 ± 1.11 | **1.0828×** | [1.0575, 1.1088] | 0.0425 | `faster` |

---

## 2. `llama-3.2-1b-instruct-q8_0` — **`QUALIFIED`** (`8/8 faster`)

- **Artifact:** `b91cf5c02fdca757ae9593d80c1b689ea1c4c08db8124f9e64e9a79fd7494573`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-Q8_0.gguf` (`1.23 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 20773.03 ± 136.47 | 19074.73 ± 663.02 | **1.0896×** | [1.0538, 1.1267] | 0.0735 | `faster` |
| `decode_8k` | decode | 256.87 ± 2.14 | 121.72 ± 1.70 | **2.1105×** | [2.0794, 2.1421] | 0.0624 | `faster` |
| `c1_decode` | decode | 334.15 ± 2.25 | 140.24 ± 6.10 | **2.3847×** | [2.3059, 2.4662] | 0.1671 | `faster` |
| `c2_decode` | decode | 351.52 ± 14.86 | 249.33 ± 8.34 | **1.4094×** | [1.3561, 1.4648] | 0.0923 | `faster` |
| `c4_decode` | decode | 507.13 ± 20.86 | 419.17 ± 8.42 | **1.2091×** | [1.1460, 1.2757] | 0.1154 | `faster` |
| `c1_wall_tok_s` | wall | 296.90 ± 1.43 | 133.67 ± 5.62 | **2.2230×** | [2.1428, 2.3062] | 0.1709 | `faster` |
| `c2_wall_tok_s` | wall | 311.47 ± 11.91 | 229.12 ± 7.20 | **1.3590×** | [1.3154, 1.4041] | 0.0772 | `faster` |
| `c4_wall_tok_s` | wall | 427.54 ± 14.33 | 364.32 ± 6.51 | **1.1731×** | [1.1226, 1.2259] | 0.0877 | `faster` |

---

## 3. `gemma-2-2b-it-q8_0` — **`QUALIFIED`** (`8/8 faster`, 7 blocks)

- **Artifact:** `d80f1ad808b10fd3a55009352832fce22752b91956cccbab1c1070ec59d6481a`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883/gemma-2-2b-it-Q8_0.gguf` (`2.59 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 11077.68 ± 40.71 | 8490.52 ± 195.32 | **1.3050×** | [1.2856, 1.3248] | 0.0596 | `faster` |
| `decode_7936` | decode | 63.39 ± 0.18 | 60.55 ± 1.81 | **1.0474×** | [1.0259, 1.0693] | 0.0546 | `faster` |
| `c1_decode` | decode | 75.09 ± 0.22 | 68.50 ± 1.31 | **1.0965×** | [1.0812, 1.1119] | 0.0402 | `faster` |
| `c2_decode` | decode | 147.96 ± 0.60 | 118.60 ± 1.58 | **1.2476×** | [1.2304, 1.2650] | 0.0503 | `faster` |
| `c4_decode` | decode | 245.67 ± 11.59 | 190.20 ± 7.98 | **1.2914×** | [1.2206, 1.3663] | 0.2394 | `faster` |
| `c1_wall_tok_s` | wall | 71.60 ± 0.15 | 64.46 ± 1.15 | **1.1109×** | [1.0953, 1.1268] | 0.0420 | `faster` |
| `c2_wall_tok_s` | wall | 132.12 ± 0.78 | 107.18 ± 1.36 | **1.2328×** | [1.2182, 1.2475] | 0.0407 | `faster` |
| `c4_wall_tok_s` | wall | 208.54 ± 10.25 | 160.36 ± 7.28 | **1.3002×** | [1.2270, 1.3778] | 0.2431 | `faster` |
