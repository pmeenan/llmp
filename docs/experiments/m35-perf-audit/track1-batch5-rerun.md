<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 5: Interleaved ABBA (`n=3`) D-142 Qualification Reruns

Date: 2026-11-24  
Host: `spark` (`spark-c4e2`), `--gpu` exclusive folded jobs, `--owner track1-b5`  
Candidate: `llmp-runtime` (workstation `cross` build from `main` `ca7e6338`, including `47694c4e` GGUF MoE/quant and `61e2716d` split-K FA2 & `norm_add_norm_f32`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142)

- **Interleaving:** 3 ABBA blocks (`native`, `llama`, `llama`, `native` × 3 = 6 arms per engine, 12 arms total) folded into a single `--gpu` exclusive `spark-job` per model (`n=3`, `df=2`, `t_0.975=4.303`).
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every `speed` and `batch` arm; fresh `data_dir` per native arm. `llama-server` `bench.py` requests pass `"cache_prompt": false`; `timings.cache_n == 0` verified across every `llama-server` `speed.json` row (0 violations across all 4 models).
- **Prompts & lengths:** Exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs: `gemma4.i32` SHA-256 `67b2b361a262102224bbabd68d9dde4ff8f0330a3dce598a87476e2dabf839c9`; `gemma2.i32` SHA-256 `043f6e0450cd223ce459b027f823567cd0f73442393f2870cdcfc4972b4e8a5a`).
  - `speed`: `--slots 1 --context 16384 --depths 8192` for the Gemma 4 models (`--slots 1 --context 8192 --depths 7680` for `gemma-2-2b-it-q8_0`, whose `max_context` is 8192), `--gen 128 --gen-long 512 --repeats 2 --warmup` (`n=12` observations/engine across 6 arms). `decode_8k` / `decode_7680` uses the `128 -> 512` slope (`decode_slope_tok_s`).
  - `batch` (`--slots 4 --context 4096` native, `-c 6144 -np 4` `llama-server`): `--cells 1,2,4 --prompt 1024 --gen 128` (`n=6` observations/cell/engine). Whole-request wall throughput is reported as `wall_tok_s = total_generated_tokens / wall_s` alongside `wall_s`.
- **Gate evaluation:** `python3 tools/parity_gate.py --json` on the 3 paired ABBA blocks per cell. Under D-142, `QUALIFIED` requires every required cell to be `faster` (or `parity` with a predeclared `--equiv-bound`), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Raw Job ID (Host, Status) | Log Path | `greedy_ok` | `timings.cache_n == 0` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Qualification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `track1-b5-g4-26b-q4km` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b5-g4-26b-q4km/log` | **`false`** (C4 in 6/6 native arms) | Verified (0 violations) | 6/8 (`1.0779×–1.5331×`) | `c4_decode` `0.9239×` `[0.8333, 1.0244]` (`unresolved`), `c4_wall_tok_s` `1.0521×` (`unresolved`), `greedy_ok=false` | **NOT QUALIFIED** |
| `gemma-4-e4b-it-bf16` | `track1-b5-g4-e4b-bf16` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b5-g4-e4b-bf16/log` | **`true`** (all native arms) | Verified (0 violations) | **8/8** (`1.0139×–1.3619×`) | 0 | **QUALIFIED** |
| `gemma-4-e4b-it-qat-q4_0` | `track1-b5-g4-e4b-qat-q40` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b5-g4-e4b-qat-q40/log` | **`true`** (all native arms) | Verified (0 violations) | **8/8** (`1.0750×–1.3758×`) | 0 | **QUALIFIED** |
| `gemma-2-2b-it-q8_0` | `track1-b5-g2-2b-q8-r2` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b5-g2-2b-q8-r2/log` | **`true`** (all native arms) | Verified (0 violations) | 6/8 (`1.0466×–1.2233×`) | `c4_decode` `1.1263×` `[0.9530, 1.3312]` (`unresolved`), `c4_wall_tok_s` `1.1328×` (`unresolved`) | **NOT QUALIFIED** |

---

## 1. `gemma-4-26b-a4b-it-ud-q4_k_m` (`track1-b5-g4-26b-q4km`, `spark`, `rc 0`)

- **Artifact:** `8e1aed2b63d8dde0a4ae9a8ccb4c911f702110d648bc7d254c1faf9c8ef905c8`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations). `greedy_ok = true` on C1/C2 in all 6 native arms, `greedy_ok = false` on C4 in all 6 native arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 4387.63 ± 9.63 [4372.78–4396.41] | 2862.05 ± 19.50 [2816.23–2885.17] | **1.5331×** [1.5103, 1.5562] (0.0181) | `faster` |
| `decode_8k` | 52.78 ± 0.21 [52.47–53.04] | 48.97 ± 0.77 [47.69–50.01] | **1.0779×** [1.0324, 1.1254] (0.0352) | `faster` |
| `c1_decode` | 66.41 ± 0.23 [66.23–66.83] | 50.44 ± 0.74 [49.05–51.15] | **1.3168×** [1.2768, 1.3580] (0.0316) | `faster` |
| `c2_decode` | 84.48 ± 1.49 [82.22–85.57] | 76.04 ± 1.09 [74.48–77.28] | **1.1109×** [1.0608, 1.1634] (0.0410) | `faster` |
| `c4_decode` | 100.87 ± 4.79 [94.66–105.78] | 109.08 ± 1.09 [107.84–111.00] | **0.9239×** [0.8333, 1.0244] (0.0681) | `unresolved` |
| `c1_wall_tok_s` | 57.92 ± 0.20 [57.66–58.24] | 43.11 ± 0.55 [42.06–43.60] | **1.3438×** [1.3063, 1.3824] (0.0297) | `faster` |
| `c2_wall_tok_s` | 72.32 ± 1.07 [70.70–73.21] | 61.52 ± 0.66 [60.68–62.31] | **1.1755×** [1.1284, 1.2245] (0.0385) | `faster` |
| `c4_wall_tok_s` | 85.31 ± 3.39 [80.86–88.76] | 81.03 ± 0.56 [80.50–81.81] | **1.0521×** [0.9698, 1.1414] (0.0603) | `unresolved` |

Wall times (`wall_s`): C1 `2.210 ± 0.008s` vs `2.970 ± 0.039s`, C2 `3.540 ± 0.053s` vs `4.161 ± 0.045s`, C4 `6.010 ± 0.241s` vs `6.319 ± 0.043s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c4_decode` `unresolved` and `greedy_ok = false` on C4).

---

## 2. `gemma-4-e4b-it-bf16` (`track1-b5-g4-e4b-bf16`, `spark`, `rc 0`)

- **Artifact:** `ce3c9ee5ea970b71cd1657ca75efe242e47786f58425b4d6eb70246442dfe66f`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/unsloth/gemma-4-E4B-it-GGUF@bfc15c38/gemma-4-E4B-it-BF16.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 10963.91 ± 65.22 [10821.58–11062.85] | 8050.28 ± 38.19 [7996.13–8106.84] | **1.3619×** [1.3405, 1.3836] (0.0167) | `faster` |
| `decode_8k` | 23.16 ± 0.03 [23.12–23.21] | 22.85 ± 0.22 [22.56–23.12] | **1.0139×** [1.0058, 1.0219] (0.0065) | `faster` |
| `c1_decode` | 23.58 ± 0.02 [23.56–23.61] | 22.96 ± 0.16 [22.83–23.27] | **1.0274×** [1.0185, 1.0364] (0.0072) | `faster` |
| `c2_decode` | 46.04 ± 0.10 [45.89–46.14] | 41.84 ± 0.59 [41.14–42.69] | **1.1005×** [1.0705, 1.1314] (0.0232) | `faster` |
| `c4_decode` | 87.67 ± 0.29 [87.18–87.98] | 78.48 ± 1.83 [76.38–80.31] | **1.1173×** [1.1098, 1.1247] (0.0054) | `faster` |
| `c1_wall_tok_s` | 23.20 ± 0.02 [23.16–23.23] | 22.11 ± 0.15 [21.99–22.40] | **1.0489×** [1.0407, 1.0573] (0.0067) | `faster` |
| `c2_wall_tok_s` | 44.35 ± 0.11 [44.22–44.47] | 39.23 ± 0.51 [38.62–39.98] | **1.1308×** [1.0998, 1.1627] (0.0240) | `faster` |
| `c4_wall_tok_s` | 80.94 ± 0.19 [80.63–81.15] | 69.03 ± 1.41 [67.46–70.33] | **1.1728×** [1.1674, 1.1782] (0.0043) | `faster` |

Wall times (`wall_s`): C1 `5.518 ± 0.005s` vs `5.788 ± 0.040s`, C2 `5.772 ± 0.014s` vs `6.527 ± 0.085s`, C4 `6.326 ± 0.015s` vs `7.420 ± 0.151s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).

---

## 3. `gemma-4-e4b-it-qat-q4_0` (`track1-b5-g4-e4b-qat-q40`, `spark`, `rc 0`)

- **Artifact:** `3b0c7a4c0a76f283fa3fefd941abf42e7f6367f2000f722526b4fa0370a2efa6`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d/gemma-4-E4B_q4_0-it.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms.

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` | 8432.91 ± 68.50 [8279.19–8554.36] | 7844.81 ± 46.09 [7765.81–7921.93] | **1.0750×** [1.0556, 1.0946] (0.0153) | `faster` |
| `decode_8k` | 67.96 ± 0.32 [67.64–68.70] | 61.42 ± 1.34 [59.70–62.90] | **1.1065×** [1.0950, 1.1182] (0.0091) | `faster` |
| `c1_decode` | 72.07 ± 0.21 [71.92–72.49] | 61.52 ± 1.66 [59.80–63.55] | **1.1719×** [1.0926, 1.2569] (0.0579) | `faster` |
| `c2_decode` | 135.13 ± 0.36 [134.73–135.73] | 110.37 ± 3.89 [107.17–116.88] | **1.2249×** [1.1184, 1.3416] (0.0816) | `faster` |
| `c4_decode` | 251.99 ± 2.58 [250.42–257.22] | 183.21 ± 4.99 [176.17–188.56] | **1.3758×** [1.3106, 1.4441] (0.0504) | `faster` |
| `c1_wall_tok_s` | 66.56 ± 0.20 [66.43–66.97] | 55.51 ± 1.37 [54.05–57.18] | **1.1994×** [1.1241, 1.2797] (0.0549) | `faster` |
| `c2_wall_tok_s` | 115.25 ± 0.22 [114.97–115.63] | 92.72 ± 2.46 [90.85–96.47] | **1.2434×** [1.1577, 1.3354] (0.0628) | `faster` |
| `c4_wall_tok_s` | 191.06 ± 1.22 [190.32–193.51] | 140.73 ± 2.74 [136.99–143.89] | **1.3578×** [1.3142, 1.4027] (0.0334) | `faster` |

Wall times (`wall_s`): C1 `1.923 ± 0.006s` vs `2.307 ± 0.057s`, C2 `2.221 ± 0.004s` vs `2.763 ± 0.072s`, C4 `2.680 ± 0.017s` vs `3.639 ± 0.071s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).

---

## 4. `gemma-2-2b-it-q8_0` (`track1-b5-g2-2b-q8-r2`, `spark`, `rc 0`)

- **Artifact:** `d80f1ad808b10fd3a55009352832fce22752b91956cccbab1c1070ec59d6481a`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883/gemma-2-2b-it-Q8_0.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all native batch arms. Note: `speed` ran at `depth=7680` (`context=8192`) to respect the model's `max_context = 8192` (`7680 + 512 = 8192`).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_7680` | 9505.48 ± 41.82 [9450.35–9574.77] | 7770.23 ± 43.73 [7707.60–7836.59] | **1.2233×** [1.2149, 1.2318] (0.0062) | `faster` |
| `decode_7680` | 63.24 ± 0.16 [62.98–63.60] | 60.42 ± 0.94 [58.59–61.49] | **1.0466×** [1.0404, 1.0529] (0.0049) | `faster` |
| `c1_decode` | 74.06 ± 0.23 [73.65–74.35] | 68.04 ± 1.43 [65.93–69.24] | **1.0886×** [1.0489, 1.1299] (0.0302) | `faster` |
| `c2_decode` | 135.12 ± 0.63 [134.48–136.30] | 115.61 ± 2.20 [113.22–118.67] | **1.1689×** [1.1323, 1.2067] (0.0299) | `faster` |
| `c4_decode` | 209.54 ± 8.14 [199.08–215.78] | 186.11 ± 9.19 [174.86–196.59] | **1.1263×** [0.9530, 1.3312] (0.1448) | `unresolved` |
| `c1_wall_tok_s` | 69.78 ± 0.21 [69.52–70.10] | 63.45 ± 1.25 [61.63–64.48] | **1.0999×** [1.0648, 1.1362] (0.0269) | `faster` |
| `c2_wall_tok_s` | 119.58 ± 0.67 [118.70–120.74] | 104.68 ± 2.10 [103.05–107.63] | **1.1425×** [1.1101, 1.1759] (0.0263) | `faster` |
| `c4_wall_tok_s` | 177.04 ± 7.51 [167.19–182.62] | 156.34 ± 8.08 [147.69–165.74] | **1.1328×** [0.9586, 1.3387] (0.1438) | `unresolved` |

Wall times (`wall_s`): C1 `1.834 ± 0.006s` vs `2.018 ± 0.040s`, C2 `2.141 ± 0.012s` vs `2.446 ± 0.048s`, C4 `2.785 ± 0.049s` vs `3.053 ± 0.053s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c4_decode` `unresolved`).
