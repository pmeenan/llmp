<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 6: Interleaved ABBA (`n=3`) D-142 Qualification Reruns

Date: 2026-11-24  
Hosts: `spark` (`spark-c4e2`: `gemma-2-27b-it-bf16`, `ornith-1.5-35b-a3b-q4_k_m`) and `spark-b` (`spark-56f5`: `qwen3.8-flash-next-ud-iq3_xxs`, `deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731`), `--gpu` exclusive jobs, `--owner track1-b6`  
Candidate: `llmp-runtime` (workstation `cross` build from `main` `9f46398b`, including `185b65fa` BF16 cuBLASLt TMA autotune / `bf16_vec` / `rms_norm_mul_rope_scale` and `47694c4e` GGUF MoE/quant optimizations)  
References:
- BF16 Dense (`gemma-2-27b-it-bf16`): `vLLM v0.33.0` (`llmp-vllm-reference:20261103`, `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8`, `--max-model-len 8192 --dtype bfloat16 --kv-cache-dtype bfloat16 --gpu-memory-utilization 0.65 --max-num-seqs 4 --no-enable-prefix-caching --generation-config vllm`)
- GGUF (`ornith-1.5-35b-a3b-q4_k_m`, `qwen3.8-flash-next-ud-iq3_xxs`, `deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731`): `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Protocol & Controls (D-142)

- **Interleaving:** 3 ABBA blocks (`n=3`, `df=2`, `t_0.975=4.303`).
  - `gemma-2-27b-it-bf16` (vs `vLLM`): `a1, b1, b2, a2, a3, b3` (6 arms total, `speed` + `batch` per arm), `depth=7680` (`context=8192`, `max_context=8192`), `repeats=3`, `gen=128`, `gen-long=512`. `vllm_b3` timed out during `batch.json` in `track1-b6-g2-b3-r2` (`5400s`) and was completed cleanly via `--skip-existing` in `track1-b6-g2-b3-cont`.
  - GGUF models (vs `llama.cpp`): `(native, llama, llama, native) × 3` (12 arms total, separate `speed` and `batch` servers per arm), `depth=8192` (`context=16384`), `repeats=2`, `gen=128`, `gen-long=512` (`n=12` observations/engine for `speed`, `n=6` observations/cell/engine for `batch`). Continuation jobs with `--skip-existing` resumed from completed arm directories when the initial `--timeout` was reached.
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm; fresh `data_dir` per native arm. `llama-server` `bench.py` requests pass `"cache_prompt": false`; `timings.cache_n == 0` verified across every `llama-server` `speed.json` row (`0` violations across all 3 GGUF models, 12/12 rows each).
- **Gate evaluation:** `python3 tools/parity_gate.py --json` on the 3 paired ABBA blocks per cell. Under D-142, `QUALIFIED` requires every required cell to be `faster` (no offsetting across phases), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Raw Job ID(s) (Host, Status) | Log Path(s) | `greedy_ok` | `timings.cache_n == 0` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Qualification |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-2-27b-it-bf16` | `track1-b6-g2-27b-bf16-r2` (`spark`, `timed-out` after `a1,b1,b2,a2,a3`), `track1-b6-g2-b3-cont` (`spark`, `rc 0` for `b3`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b6-g2-27b-bf16-r2/log`, `/home/pmeenan/.local/share/llmp/jobs/track1-b6-g2-b3-cont/log` | **`true`** (all 9 native observations) | N/A (`vLLM`) | 7/9 (`1.0144×–1.2430×`) | `1K_C4_decode` `1.0000×` `[0.9879, 1.0122]` (`unresolved`), `1K_C4_wall` `1.0007×` (`unresolved`) | **NOT QUALIFIED** |
| `ornith-1.5-35b-a3b-q4_k_m` | `track1-b6-ornith-35b-q4km` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b6-ornith-35b-q4km/log` | **`true`** (all 18 native observations) | Verified (12/12, 0 violations) | **8/8** (`1.1703×–1.7563×`) | 0 | **QUALIFIED** |
| `qwen3.8-flash-next-ud-iq3_xxs` | `track1-b6-qwen38-iq3xxs-r3` (`spark-b`, `timed-out`), `track1-b6-qwen38-cont` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b6-qwen38-iq3xxs-r3/log`, `/home/pmeenan/.local/share/llmp/jobs/track1-b6-qwen38-cont/log` | **`false`** (C2 1/6, C4 3/6) | Verified (12/12, 0 violations) | 7/8 (`1.0621×–1.5093×`) | `c4_decode` `1.0356×` `[0.9944, 1.0785]` (`unresolved`), `greedy_ok=false` | **NOT QUALIFIED** |
| `deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731` | `track1-b6-dsv4-iq2xxs-r2` (`spark-b`, `timed-out`), `track1-b6-dsv4-cont` (`spark-b`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track1-b6-dsv4-iq2xxs-r2/log`, `/home/pmeenan/.local/share/llmp/jobs/track1-b6-dsv4-cont/log` | **`true`** (all 18 native observations) | Verified (12/12, 0 violations) | 6/8 (`1.0505×–2.1782×`) | `c2_decode` `0.9902×` `[0.9346, 1.0491]` (`unresolved`), `c4_decode` `0.8931×` `[0.8662, 0.9208]` (`slower`) | **NOT QUALIFIED** |

---

## 1. `gemma-2-27b-it-bf16` (`track1-b6-g2-27b-bf16-r2` + `track1-b6-g2-b3-cont`, `spark`)

- **Artifact:** `06a4ca767e9fc547dfed0ac5e28e987ee0ea87d32265a116b276489be06da15d`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/google/gemma-2-27b-it@aaf20e6b`
- **Controls:** `greedy_ok = true` on all 9 native observations (`1, 2, 4` × 3).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `vLLM v0.33.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `8K_prefill` | 1459.40 ± 4.28 [1455.76–1464.12] | 1400.78 ± 5.03 [1394.99–1404.06] | **1.0419×** [1.0317, 1.0521] (0.0080) | `faster` |
| `8K_decode` | 4.07 ± 0.01 [4.06–4.08] | 3.27 ± 0.02 [3.25–3.28] | **1.2430×** [1.2298, 1.2563] (0.0106) | `faster` |
| `1K_C1_prefill` | 1388.05 ± 9.22 [1377.67–1395.28] | 1332.58 ± 14.71 [1321.59–1349.29] | **1.0417×** [1.0238, 1.0598] (0.0144) | `faster` |
| `1K_C1_decode` | 4.21 ± 0.01 [4.20–4.22] | 3.40 ± 0.00 [3.40–3.40] | **1.2368×** [1.2282, 1.2453] (0.0066) | `faster` |
| `1K_C1_wall` | 30.94 ± 0.08 [30.85–31.00] | 38.12 ± 0.00 [38.12–38.12] | **1.2321×** [1.2242, 1.2401] (0.0061) | `faster` |
| `1K_C2_decode` | 8.31 ± 0.03 [8.29–8.35] | 8.08 ± 0.01 [8.06–8.09] | **1.0285×** [1.0213, 1.0357] (0.0058) | `faster` |
| `1K_C2_wall` | 32.36 ± 0.11 [32.23–32.43] | 32.82 ± 0.06 [32.77–32.89] | **1.0144×** [1.0082, 1.0205] (0.0049) | `faster` |
| `1K_C4_decode` | 15.76 ± 0.03 [15.74–15.79] | 15.76 ± 0.06 [15.72–15.83] | **1.0000×** [0.9879, 1.0122] (0.0094) | `unresolved` |
| `1K_C4_wall` | 35.03 ± 0.05 [34.98–35.08] | 35.05 ± 0.03 [35.02–35.08] | **1.0007×** [0.9952, 1.0062] (0.0041) | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `1K_C4_decode` `1.0000×` `unresolved`).

---

## 2. `ornith-1.5-35b-a3b-q4_k_m` (`track1-b6-ornith-35b-q4km`, `spark`, `rc 0`)

- **Artifact:** `0c39b91bff172fa311a800b54e0829244e34bca8105facb3c9af9b5566233c2e`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612/Ornith-1.5-35B-Q4_K_M.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all 18 native batch observations (`1, 2, 4` × 6).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8192` | 4431.58 ± 17.67 [4408.84–4465.90] | 2523.30 ± 11.56 [2503.91–2536.39] | **1.7563×** [1.7508, 1.7618] (0.0044) | `faster` |
| `decode_8192` | 85.80 ± 0.21 [85.51–86.24] | 72.42 ± 1.79 [69.75–74.89] | **1.1848×** [1.1464, 1.2246] (0.0294) | `faster` |
| `c1_decode` | 90.44 ± 0.35 [89.96–90.99] | 71.95 ± 2.13 [69.24–73.96] | **1.2569×** [1.2260, 1.2887] (0.0248) | `faster` |
| `c2_decode` | 128.08 ± 0.41 [127.68–128.81] | 109.45 ± 1.75 [106.71–111.54] | **1.1703×** [1.1467, 1.1944] (0.0189) | `faster` |
| `c4_decode` | 177.98 ± 0.39 [177.47–178.52] | 141.70 ± 2.51 [137.47–144.48] | **1.2560×** [1.2391, 1.2731] (0.0133) | `faster` |
| `c1_wall_tok_s` | 72.74 ± 0.16 [72.56–73.03] | 57.11 ± 1.40 [55.28–58.52] | **1.2737×** [1.2477, 1.3002] (0.0204) | `faster` |
| `c2_wall_tok_s` | 97.37 ± 0.21 [97.04–97.60] | 78.96 ± 1.02 [78.00–80.33] | **1.2331×** [1.2238, 1.2425] (0.0075) | `faster` |
| `c4_wall_tok_s` | 124.12 ± 0.27 [123.69–124.46] | 95.18 ± 1.19 [93.26–96.49] | **1.3041×** [1.2912, 1.3172] (0.0105) | `faster` |

Wall times (`wall_s`): C1 `1.746 ± 0.004 [1.739–1.750]s` vs `2.225 ± 0.055 [2.170–2.298]s`, C2 `2.609 ± 0.006 [2.602–2.617]s` vs `3.217 ± 0.041 [3.162–3.256]s`, C4 `4.093 ± 0.009 [4.082–4.107]s` vs `5.338 ± 0.067 [5.265–5.447]s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).

---

## 3. `qwen3.8-flash-next-ud-iq3_xxs` (`track1-b6-qwen38-iq3xxs-r3` + `track1-b6-qwen38-cont`, `spark-b`)

- **Artifact:** `f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations). `greedy_ok = true` on C1 (6/6), C2 (5/6; `false` in `native_b2_a1`), C4 (3/6; `false` in `native_b0_a1`, `native_b0_a2`, `native_b1_a1`).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8192` | 1441.34 ± 13.99 [1400.61–1452.33] | 954.98 ± 5.62 [939.38–959.99] | **1.5093×** [1.4662, 1.5536] (0.0350) | `faster` |
| `decode_8192` | 34.70 ± 0.36 [33.84–35.01] | 30.99 ± 0.24 [30.79–31.49] | **1.1195×** [1.0875, 1.1525] (0.0226) | `faster` |
| `c1_decode` | 36.04 ± 0.10 [35.93–36.20] | 30.94 ± 0.35 [30.48–31.31] | **1.1648×** [1.1286, 1.2022] (0.0295) | `faster` |
| `c2_decode` | 54.74 ± 0.15 [54.49–54.93] | 51.54 ± 0.25 [51.25–51.91] | **1.0621×** [1.0537, 1.0706] (0.0067) | `faster` |
| `c4_decode` | 75.98 ± 0.27 [75.67–76.38] | 73.37 ± 1.01 [71.85–74.12] | **1.0356×** [0.9944, 1.0785] (0.0313) | `unresolved` |
| `c1_wall_tok_s` | 28.43 ± 0.06 [28.36–28.51] | 24.07 ± 0.21 [23.79–24.30] | **1.1811×** [1.1516, 1.2114] (0.0239) | `faster` |
| `c2_wall_tok_s` | 40.48 ± 0.05 [40.41–40.53] | 35.20 ± 0.12 [35.04–35.32] | **1.1499×** [1.1453, 1.1545] (0.0036) | `faster` |
| `c4_wall_tok_s` | 52.50 ± 0.18 [52.21–52.73] | 44.28 ± 0.37 [43.78–44.57] | **1.1855×** [1.1601, 1.2115] (0.0183) | `faster` |

Wall times (`wall_s`): C1 `4.467 ± 0.010 [4.454–4.478]s` vs `5.276 ± 0.046 [5.225–5.338]s`, C2 `6.274 ± 0.008 [6.266–6.285]s` vs `7.215 ± 0.026 [7.191–7.249]s`, C4 `9.677 ± 0.033 [9.634–9.730]s` vs `11.473 ± 0.096 [11.397–11.604]s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c4_decode` `unresolved` and `greedy_ok = false` on C2/C4).

---

## 4. `deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731` (`track1-b6-dsv4-iq2xxs-r2` + `track1-b6-dsv4-cont`, `spark-b`)

- **Artifact:** `a04551ce44d609fe577a8c1c7472cfc016b5e6251fd5be8b1a2b9bf7aa6b4935`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/antirez/deepseek-v4-gguf@f71f23d552d664e523b422157b2befbf74040380/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf`
- **Controls:** `timings.cache_n == 0` verified across all 12 `llama-server` speed rows (`0` violations); `greedy_ok = true` on all 18 native batch observations (`1, 2, 4` × 6).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8192` | 994.10 ± 2.35 [989.09–997.80] | 456.42 ± 6.27 [445.63–464.49] | **2.1782×** [2.0936, 2.2662] (0.0678) | `faster` |
| `decode_8192` | 19.99 ± 0.04 [19.92–20.05] | 18.53 ± 0.31 [17.78–18.79] | **1.0787×** [1.0462, 1.1122] (0.0250) | `faster` |
| `c1_decode` | 19.73 ± 0.05 [19.66–19.80] | 18.79 ± 0.13 [18.57–18.91] | **1.0505×** [1.0372, 1.0640] (0.0103) | `faster` |
| `c2_decode` | 30.86 ± 0.07 [30.74–30.95] | 31.17 ± 0.75 [29.93–32.10] | **0.9902×** [0.9346, 1.0491] (0.0426) | `unresolved` |
| `c4_decode` | 43.34 ± 0.13 [43.19–43.50] | 48.53 ± 0.76 [47.64–49.46] | **0.8931×** [0.8662, 0.9208] (0.0203) | `slower` |
| `c1_wall_tok_s` | 15.75 ± 0.03 [15.70–15.78] | 14.13 ± 0.07 [14.00–14.20] | **1.1145×** [1.1040, 1.1252] (0.0085) | `faster` |
| `c2_wall_tok_s` | 22.36 ± 0.05 [22.30–22.43] | 20.15 ± 0.34 [19.61–20.63] | **1.1101×** [1.0653, 1.1569] (0.0359) | `faster` |
| `c4_wall_tok_s` | 28.27 ± 0.05 [28.21–28.34] | 26.26 ± 0.19 [26.08–26.54] | **1.0764×** [1.0633, 1.0896] (0.0106) | `faster` |

Wall times (`wall_s`): C1 `8.066 ± 0.016 [8.049–8.087]s` vs `8.990 ± 0.047 [8.946–9.070]s`, C2 `11.359 ± 0.026 [11.323–11.391]s` vs `12.611 ± 0.212 [12.312–12.956]s`, C4 `17.970 ± 0.032 [17.924–18.007]s` vs `19.343 ± 0.141 [19.139–19.480]s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocked by `c4_decode` `slower` and `c2_decode` `unresolved`, despite `c4_wall_tok_s` being `1.0764×` `faster` due to prefill).
