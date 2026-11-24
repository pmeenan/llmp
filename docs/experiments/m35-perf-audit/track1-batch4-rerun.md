<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 4: Interleaved ABBA (`n=3`) D-142 Qualification Reruns

Date: 2026-11-23  
Hosts: `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`), `--gpu` exclusive folded jobs, `--owner track1-b4`  
Candidate: `llmp-runtime` (workstation `cross` build from `main` `33248c62`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142)

- **Interleaving:** 3 ABBA blocks (`native`, `llama`, `llama`, `native` × 3 = 6 arms per engine, 12 arms total) folded into a single `--gpu` exclusive `spark-job` per model (`n=3`, `df=2`, `t_0.975=4.303`).
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every `speed` and `batch` arm; fresh `data_dir` per native arm. `llama-server` `bench.py` requests pass `"cache_prompt": false`; `timings.cache_n == 0` verified across every `llama-server` `speed.json` row (0 violations across all 4 models).
- **Prompts & lengths:** Exact GGUF token IDs (`collect_reference prepare` on `m3-reference-corpus.txt`, no BOS, 16,384 IDs: `gemma4.i32` SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`; `glm47.i32` SHA-256 `7eb6bd9b864e5dd99b5cd97d507eb23ef905552154625167f6ab9b8393b8632e`).
  - `speed` (`--slots 1 --context 16384`): `--depths 8192 --gen 128 --gen-long 512 --repeats 2 --warmup` (`n=12` observations/engine across 6 arms). `decode_8k` uses the `128 -> 512` slope (`decode_slope_tok_s`).
  - `batch` (`--slots 4 --context 4096` native, `-c 6144 -np 4` `llama-server`): `--cells 1,2,4 --prompt 1024 --gen 128` (`n=6` observations/cell/engine). Whole-request wall throughput is reported as `wall_tok_s = total_generated_tokens / wall_s` alongside `wall_s`.
- **Gate evaluation:** `python3 tools/parity_gate.py --json` on the 3 paired ABBA blocks per cell. Under D-142, `QUALIFIED` requires every required cell to be `faster` (or `parity` with a predeclared `--equiv-bound`), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Raw Job ID (Host, Status) | Log Path | `greedy_ok` | `timings.cache_n == 0` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Qualification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-12b-it-q8_0` | `track1-b4-g4-12b-q8-r2` (`spark`, 12/12 arms done; `rc 1` at `parity_gate` on `-0.0` EOS repeat) | `/home/pmeenan/.local/share/llmp/jobs/track1-b4-g4-12b-q8-r2/log` | **`false`** (C2/C4 in 6/6 native arms) | Verified (0 violations) | 6/8 (`1.1021×–1.6275×`) | `c4_decode` `1.5164×` `[0.5753, 3.9969]` (`unresolved`), `c4_wall_tok_s` `1.5330×` (`unresolved`), `greedy_ok=false` | **NOT QUALIFIED** |
| `glm-4.7-flash-q4_k_m` | `track1-b4-glm47-q4km-r2` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b4-glm47-q4km-r2/log` | **`true`** (all native arms) | Verified (0 violations) | **8/8** (`1.0656×–1.5394×`) | 0 | **QUALIFIED** |
| `gemma-4-e4b-it-q4_k_m` | `track1-b4-g4-e4b-q4km` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b4-g4-e4b-q4km/log` | **`true`** (all native arms) | Verified (0 violations) | 5/8 (`1.0384×–1.2323×`) | `prefill_8k` `0.8766×` (`slower`), `decode_8k` `1.0425×` (`unresolved`), `c2_decode` `1.0295×` (`unresolved`) | **NOT QUALIFIED** |
| `gemma-4-e4b-it-qat-ud-q4_k_xl` | `track1-b4-g4-e4b-qat-q4kxl` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b4-g4-e4b-qat-q4kxl/log` | **`true`** (all native arms) | Verified (0 violations) | **8/8** (`1.0366×–1.3040×`) | 0 | **QUALIFIED** |

---

## 1. `gemma-4-12b-it-q8_0` (`track1-b4-g4-12b-q8-r2`, `spark`)

- **Artifact:** `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q8_0.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations). `greedy_ok = false` on C2 and C4 in all 6 native arms (`llama-server` also had `greedy_ok = false` in 11/12 C2/C4 cells). In `speed`, `llama-server` repeat 1 hit EOS at 6 tokens on both `gen=128` and `gen_long=512`, yielding `decode_slope_tok_s = -0.0`; `parity_gate.py` below evaluates `decode_8k` on the positive `llama-server` repeat 0 `128 -> 512` slope (`n=6` ref observations) vs all `n=12` native observations across the 3 ABBA blocks.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 2078.76 ± 6.37 [2069.73–2088.22] | 1805.89 ± 5.00 [1800.42–1813.53] | **1.1511×** [1.1491, 1.1531] (0.0015) | `faster` |
| `decode_8k` | 23.17 ± 7.12 [16.33–30.02] | 16.21 ± 0.12 [16.05–16.31] | **1.3656×** [1.3500, 1.3812] (0.0119) | `faster` |
| `c1_decode` | 26.55 ± 0.04 [26.48–26.60] | 16.31 ± 0.06 [16.24–16.39] | **1.6275×** [1.6099, 1.6454] (0.0143) | `faster` |
| `c2_decode` | 33.56 ± 1.05 [32.18–34.28] | 30.44 ± 0.12 [30.31–30.64] | **1.1021×** [1.0608, 1.1450] (0.0308) | `faster` |
| `c4_decode` | 44.80 ± 3.37 [41.24–49.87] | 30.66 ± 9.84 [24.22–43.51] | **1.5164×** [0.5753, 3.9969] (0.9714) | `unresolved` |
| `c1_wall_tok_s` | 23.77 ± 0.04 [23.71–23.83] | 15.04 ± 0.05 [14.97–15.11] | **1.5812×** [1.5642, 1.5983] (0.0137) | `faster` |
| `c2_wall_tok_s` | 29.32 ± 0.80 [28.28–29.86] | 26.54 ± 0.14 [26.32–26.74] | **1.1042×** [1.0606, 1.1497] (0.0326) | `faster` |
| `c4_wall_tok_s` | 38.43 ± 2.29 [35.98–41.89] | 25.81 ± 7.31 [21.03–35.34] | **1.5330×** [0.6592, 3.5650] (0.8534) | `unresolved` |

Wall times (`wall_s`): C1 `5.384 ± 0.009s` vs `8.514 ± 0.030s`, C2 `8.737 ± 0.241s` vs `9.644 ± 0.052s`, C4 `12.950 ± 1.162s` vs `16.908 ± 2.528s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c4_decode` `unresolved` and `greedy_ok = false`).

---

## 2. `glm-4.7-flash-q4_k_m` (`track1-b4-glm47-q4km-r2`, `spark-b`, `rc 0`)

- **Artifact:** `9e694681c83c3e3cf0e86f1c2d951a34362947f1c9b47119ec64ad3330fac5ba`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 2976.63 ± 8.70 [2960.45–2990.31] | 1933.63 ± 6.06 [1922.78–1942.70] | **1.5394×** [1.5320, 1.5468] (0.0058) | `faster` |
| `decode_8k` | 60.99 ± 0.26 [60.64–61.39] | 56.18 ± 0.97 [55.10–57.57] | **1.0858×** [1.0722, 1.0996] (0.0104) | `faster` |
| `c1_decode` | 68.67 ± 0.31 [68.43–69.27] | 60.95 ± 1.01 [59.89–62.32] | **1.1269×** [1.0888, 1.1662] (0.0294) | `faster` |
| `c2_decode` | 93.46 ± 0.32 [92.99–93.84] | 87.15 ± 0.81 [86.09–88.21] | **1.0725×** [1.0496, 1.0958] (0.0169) | `faster` |
| `c4_decode` | 121.55 ± 0.17 [121.32–121.83] | 114.07 ± 1.38 [113.07–116.66] | **1.0656×** [1.0434, 1.0884] (0.0181) | `faster` |
| `c1_wall_tok_s` | 57.15 ± 0.07 [57.08–57.25] | 51.38 ± 0.69 [50.68–52.35] | **1.1123×** [1.0799, 1.1458] (0.0231) | `faster` |
| `c2_wall_tok_s` | 74.49 ± 0.18 [74.31–74.73] | 69.33 ± 0.50 [68.61–69.93] | **1.0745×** [1.0548, 1.0945] (0.0142) | `faster` |
| `c4_wall_tok_s` | 91.32 ± 0.12 [91.17–91.50] | 85.25 ± 0.82 [84.63–86.75] | **1.0712×** [1.0533, 1.0895] (0.0144) | `faster` |

Wall times (`wall_s`): C1 `2.240 ± 0.003s` vs `2.492 ± 0.033s`, C2 `3.437 ± 0.009s` vs `3.693 ± 0.027s`, C4 `5.607 ± 0.007s` vs `6.006 ± 0.057s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).

---

## 3. `gemma-4-e4b-it-q4_k_m` (`track1-b4-g4-e4b-q4km`, `spark`, `rc 0`)

- **Artifact:** `58aa4f53fe0083987156c9e8ea3cf6c59d5be709ad1b4713473cf69f808c4d11`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/unsloth/gemma-4-E4B-it-GGUF@bfc15c38/gemma-4-E4B-it-Q4_K_M.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 7312.46 ± 22.60 [7282.94–7356.82] | 8341.84 ± 35.71 [8262.77–8385.78] | **0.8766×** [0.8734, 0.8798] (0.0025) | `slower` |
| `decode_8k` | 58.44 ± 0.31 [57.91–59.03] | 56.06 ± 0.90 [54.63–57.34] | **1.0425×** [0.9947, 1.0926] (0.0388) | `unresolved` |
| `c1_decode` | 60.79 ± 0.73 [59.96–61.81] | 56.50 ± 1.01 [55.22–57.83] | **1.0761×** [1.0288, 1.1255] (0.0341) | `faster` |
| `c2_decode` | 111.16 ± 0.19 [111.02–111.53] | 107.99 ± 1.89 [105.88–110.50] | **1.0295×** [0.9960, 1.0640] (0.0267) | `unresolved` |
| `c4_decode` | 221.71 ± 0.67 [221.11–222.75] | 179.99 ± 5.50 [171.77–186.40] | **1.2323×** [1.1916, 1.2744] (0.0296) | `faster` |
| `c1_wall_tok_s` | 56.19 ± 0.56 [55.59–56.96] | 51.80 ± 0.85 [50.70–52.90] | **1.0848×** [1.0437, 1.1276] (0.0294) | `faster` |
| `c2_wall_tok_s` | 95.65 ± 0.14 [95.43–95.82] | 92.12 ± 1.37 [90.46–93.83] | **1.0384×** [1.0013, 1.0769] (0.0276) | `faster` |
| `c4_wall_tok_s` | 167.95 ± 0.55 [167.21–168.73] | 140.37 ± 2.35 [136.77–142.57] | **1.1966×** [1.1690, 1.2248] (0.0210) | `faster` |

Wall times (`wall_s`): C1 `2.278 ± 0.023s` vs `2.472 ± 0.041s`, C2 `2.676 ± 0.004s` vs `2.780 ± 0.041s`, C4 `3.049 ± 0.010s` vs `3.648 ± 0.061s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `prefill_8k` `slower`, `decode_8k` `unresolved`, `c2_decode` `unresolved`).

---

## 4. `gemma-4-e4b-it-qat-ud-q4_k_xl` (`track1-b4-g4-e4b-qat-q4kxl`, `spark-b`, `rc 0`)

- **Artifact:** `640e9d190dd327e32618a5053354d29389961b534f3b32bf46fb2868b11afade`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 8249.78 ± 46.28 [8175.47–8355.87] | 7958.49 ± 44.40 [7890.16–8035.06] | **1.0366×** [1.0232, 1.0501] (0.0108) | `faster` |
| `decode_8k` | 70.53 ± 0.32 [69.95–70.92] | 66.35 ± 1.52 [64.35–67.94] | **1.0632×** [1.0099, 1.1194] (0.0431) | `faster` |
| `c1_decode` | 74.29 ± 0.80 [73.40–75.35] | 66.63 ± 0.78 [65.48–67.55] | **1.1150×** [1.0894, 1.1411] (0.0208) | `faster` |
| `c2_decode` | 137.00 ± 1.32 [134.48–138.30] | 115.75 ± 1.85 [112.59–117.81] | **1.1837×** [1.1289, 1.2412] (0.0399) | `faster` |
| `c4_decode` | 255.81 ± 1.18 [254.11–257.28] | 196.20 ± 3.77 [193.30–202.58] | **1.3040×** [1.2549, 1.3551] (0.0389) | `faster` |
| `c1_wall_tok_s` | 68.41 ± 0.68 [67.65–69.30] | 59.88 ± 0.63 [58.96–60.63] | **1.1424×** [1.1172, 1.1682] (0.0205) | `faster` |
| `c2_wall_tok_s` | 116.32 ± 1.04 [114.34–117.29] | 97.41 ± 1.08 [95.48–98.65] | **1.1942×** [1.1576, 1.2319] (0.0277) | `faster` |
| `c4_wall_tok_s` | 191.25 ± 0.62 [190.43–191.95] | 148.49 ± 2.58 [146.40–153.02] | **1.2882×** [1.2324, 1.3464] (0.0430) | `faster` |

Wall times (`wall_s`): C1 `1.871 ± 0.019s` vs `2.138 ± 0.022s`, C2 `2.201 ± 0.020s` vs `2.628 ± 0.029s`, C4 `2.677 ± 0.009s` vs `3.449 ± 0.059s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).
