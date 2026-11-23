<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 2: Interleaved ABBA D-142 Qualification Reruns

Date: 2026-11-23  
Hosts: `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`, for `mistral-small-4-119b-mxfp4_moe` whose 70 GB artifact is staged there), `--gpu` exclusive folded jobs, `--owner track1-b2`  
LLM Comparator: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`), `-ngl 999 -fa on -ctk f16 -ctv f16`  
TTS Comparator: PyTorch `kokoro 0.9.4` (`llmp-tts-reference:20261103`)  
Candidate: `llmp-runtime` (`spark-native` build from `~/src/llmp-track1-b2` at `main` `3ce4a71d`, job `track1-b2-build3`, `rc 0`), `kv_cache_encoding = "f16"`, model default `prefill_chunk`  

## Protocol & Controls (D-142)

- **Interleaving:** 2 ABBA blocks (`native`, `ref`, `ref`, `native` × 2 = 4 arms per engine, 8 arms total) folded into a single `--gpu` exclusive `spark-job` per model.
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every `speed` and `batch` arm (and before every `kokoro-82m` arm). Fresh `data_dir` (or `spill`/`state` dir for Kokoro) per native arm. `llama-server` `bench.py` requests pass `"cache_prompt": false`; verified `timings.cache_n == 0` across every `llama-server` `speed.json` row.
- **Prompts & lengths (LLMs):** Exact GGUF token IDs (`collect_reference prepare` on `m3-reference-corpus.txt`, 12,000 IDs).
  - `speed`: `--depths 7680` (`--context 8192`) for `mistral-small-4-119b-mxfp4_moe`, `--depths 8192` (`--context 16384`) for `gemma-4-e4b-it-qat-ud-q2_k_xl` and `qwen3.8-27b-q4_k_m`; `--gen 128 --gen-long 512 --warmup`. `decode_7680` / `decode_8k` uses the `128 -> 512` slope (`decode_slope_tok_s`).
  - `batch` (`--slots 4 --context 4096` native, `-c 6144 -np 4` llama): `--cells 1,2,4 --prompt 1024 --gen 128`. Whole-request wall throughput is reported as `wall_tok_s = total_generated_tokens / wall_s` alongside `wall_s`.
- **Prompts & lengths (Kokoro-82M):** `"The quick brown fox jumps over the lazy dog."`, `voice="af_heart"`, `speed=1.0`, `seed=12345`. C1: 2 warmups + 5 timed runs; C2 and C4: 1 warmup + 3 timed concurrent batches (`ThreadPoolExecutor`). Latency (`wall_s`, `rtf = wall_s / total_audio_s`) evaluated with `parity_gate.py` (`metric="latency"` so `ref / llmp > 1.000×` means `llmp` is faster).
- **Gate evaluation:** `python3 tools/parity_gate.py --json` on the 2 paired ABBA blocks per cell (`n=2`, `df=1`, `t_0.975=12.706`). Under D-142, `QUALIFIED` requires every required cell to be `faster` (or `parity` with a predeclared `--equiv-bound`), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Raw Job ID (Host) | `greedy_ok` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Qualification |
| --- | --- | --- | --- | --- | --- |
| `mistral-small-4-119b-mxfp4_moe` | `track1-b2-mistral4-r6` (`spark-b`, `rc 0`) | `true` | 7/8 (`1.0545×–2.6235×`) | `decode_7680` `1.0751×` `[0.9777, 1.1822]` (`unresolved`) | **NOT QUALIFIED** |
| `gemma-4-e4b-it-qat-ud-q2_k_xl` | `track1-b2-e4b` (`spark`, `rc 0`) | `true` | **8/8** (`1.1190×–1.6972×`) | 0 | **QUALIFIED** |
| `qwen3.8-27b-q4_k_m` | `track1-b2-qwen27b-r3` (`spark`, `rc 0`) | **`false`** (C4 in 3/4 arms) | **8/8** (`1.5063×–3.2455×`) | `greedy_ok=false` in C4 (`arm_00`, `arm_03`, `arm_04`) | **NOT QUALIFIED** |
| `kokoro-82m` | `track1-b2-kokoro` (`spark`, `rc 0`) | N/A | 0/6 | All 6 cells `unresolved` (C1 `1.0051×`, C2 `0.9622×`, C4 `1.1155×`) | **NOT QUALIFIED** |

---

## 1. `mistral-small-4-119b-mxfp4_moe` (`track1-b2-mistral4-r6`, `spark-b`, `rc 0`)

- **Artifact:** `017caadcbf5c75b47c012fb2bec03438ce5bfa1855b46197766d27bcc8736689`
- **GGUF:** `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/MXFP4_MOE/Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf`
- **Schedule:** 2 ABBA blocks, 2 `speed` repeats/arm (`n=8` speed, `n=4` batch); `greedy_ok = true`.

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_7680` (tok/s) | 2357.35 ± 8.43 [2345.61–2368.43] | 898.55 ± 3.20 [892.57–903.30] | **2.6235×** [2.5949, 2.6524] (0.0045) | `faster` |
| `decode_7680` (tok/s) | 40.08 ± 0.17 [39.81–40.32] | 37.28 ± 0.49 [36.47–37.87] | **1.0751×** [0.9777, 1.1822] (0.0161) | `unresolved` |
| `c1_decode` (tok/s) | 42.03 ± 0.10 [41.94–42.14] | 38.93 ± 0.05 [38.86–38.97] | **1.0795×** [1.0567, 1.1028] (0.0036) | `faster` |
| `c2_decode` (tok/s) | 56.10 ± 0.13 [55.94–56.26] | 52.50 ± 0.19 [52.27–52.69] | **1.0685×** [1.0304, 1.1081] (0.0061) | `faster` |
| `c4_decode` (tok/s) | 68.49 ± 0.23 [68.28–68.82] | 64.95 ± 0.09 [64.88–65.09] | **1.0545×** [1.0195, 1.0908] (0.0056) | `faster` |
| `c1_wall_tok_s` (tok/s) | 33.92 ± 0.06 [33.87–34.01] | 29.73 ± 0.03 [29.69–29.76] | **1.1408×** [1.1264, 1.1554] (0.0023) | `faster` |
| `c2_wall_tok_s` (tok/s) | 42.77 ± 0.09 [42.68–42.90] | 37.04 ± 0.09 [36.95–37.13] | **1.1547×** [1.1306, 1.1793] (0.0038) | `faster` |
| `c4_wall_tok_s` (tok/s) | 49.57 ± 0.13 [49.44–49.76] | 42.77 ± 0.04 [42.72–42.80] | **1.1591×** [1.1342, 1.1847] (0.0040) | `faster` |

Wall times (`wall_s`): C1 `3.774s` vs `4.305s`, C2 `5.985s` vs `6.911s`, C4 `10.328s` vs `11.972s`.  
`parity_gate.py` verdict: **`NOT_QUALIFIED`** (blocking: `decode_7680` `unresolved`).

---

## 2. `gemma-4-e4b-it-qat-ud-q2_k_xl` (`track1-b2-e4b`, `spark`, `rc 0`)

- **Artifact:** `714c33a9389dbb3cce84755c3c5122ab5aea3d584c0cd23be28a66357a31558e`
- **GGUF:** `unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4f/gemma-4-E4B-it-qat-UD-Q2_K_XL.gguf`
- **Schedule:** 2 ABBA blocks, 3 `speed` repeats/arm (`n=12` speed, `n=4` batch); `greedy_ok = true`.

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 8179.15 ± 49.26 [8114.13–8274.46] | 7309.38 ± 36.68 [7259.81–7381.77] | **1.1190×** [1.1135, 1.1245] (0.0009) | `faster` |
| `decode_8k` (tok/s) | 72.03 ± 0.23 [71.76–72.55] | 48.81 ± 0.34 [48.49–49.59] | **1.4758×** [1.4602, 1.4915] (0.0025) | `faster` |
| `c1_decode` (tok/s) | 75.21 ± 0.88 [74.41–76.00] | 49.27 ± 0.15 [49.07–49.39] | **1.5263×** [1.5017, 1.5514] (0.0039) | `faster` |
| `c2_decode` (tok/s) | 133.60 ± 0.87 [132.41–134.41] | 80.43 ± 0.65 [79.48–80.88] | **1.6611×** [1.5282, 1.8055] (0.0218) | `faster` |
| `c4_decode` (tok/s) | 226.17 ± 0.87 [224.87–226.72] | 133.29 ± 2.98 [130.18–136.40] | **1.6972×** [1.6506, 1.7450] (0.0074) | `faster` |
| `c1_wall_tok_s` (tok/s) | 69.11 ± 0.73 [68.43–69.74] | 45.35 ± 0.13 [45.17–45.46] | **1.5238×** [1.5005, 1.5474] (0.0037) | `faster` |
| `c2_wall_tok_s` (tok/s) | 113.60 ± 0.91 [112.29–114.32] | 70.67 ± 0.51 [69.90–70.98] | **1.6075×** [1.4712, 1.7564] (0.0224) | `faster` |
| `c4_wall_tok_s` (tok/s) | 174.25 ± 0.56 [173.40–174.56] | 108.30 ± 1.59 [106.62–109.91] | **1.6091×** [1.5684, 1.6508] (0.0065) | `faster` |

Wall times (`wall_s`): C1 `1.852s` vs `2.822s`, C2 `2.254s` vs `3.623s`, C4 `2.938s` vs `4.728s`.  
`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`, `greedy_ok = true`).

---

## 3. `qwen3.8-27b-q4_k_m` (`track1-b2-qwen27b-r3`, `spark`, `rc 0`)

- **Artifact:** `f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01`
- **GGUF:** `/mnt/llm/checkpoints/hf/ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747/Qwen3.8-27B-Q4_K_M.gguf`
- **Schedule:** 2 ABBA blocks, 2 `speed` repeats/arm (`n=8` speed, `n=4` batch).
- **Greedy check:** **`greedy_ok = false`** — C1 and C2 passed in 4/4 native arms, but C4 failed `greedy_ok` in 3/4 native arms (`arm_00_native`, `arm_03_native`, `arm_04_native`).

| Cell | `llmp` mean ± std [min–max] | `llama.cpp v1.0.0` mean ± std [min–max] | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_8k` (tok/s) | 1440.10 ± 3.95 [1432.38–1446.19] | 956.09 ± 4.60 [949.33–960.82] | **1.5063×** [1.5021, 1.5104] (0.0007) | `faster` |
| `decode_8k` (tok/s) | 34.89 ± 0.14 [34.72–35.11] | 10.92 ± 0.03 [10.86–10.95] | **3.1933×** [3.1054, 3.2837] (0.0140) | `faster` |
| `c1_decode` (tok/s) | 36.08 ± 0.19 [35.91–36.31] | 11.12 ± 0.05 [11.04–11.15] | **3.2455×** [3.1154, 3.3810] (0.0209) | `faster` |
| `c2_decode` (tok/s) | 54.85 ± 0.09 [54.73–54.95] | 22.41 ± 0.21 [22.14–22.64] | **2.4481×** [2.4282, 2.4682] (0.0032) | `faster` |
| `c4_decode` (tok/s) | 75.79 ± 0.16 [75.63–75.97] | 40.22 ± 0.43 [39.77–40.80] | **1.8847×** [1.8479, 1.9221] (0.0058) | `faster` (`greedy_ok=false`) |
| `c1_wall_tok_s` (tok/s) | 28.61 ± 0.05 [28.55–28.68] | 10.14 ± 0.04 [10.07–10.16] | **2.8231×** [2.7767, 2.8702] (0.0074) | `faster` |
| `c2_wall_tok_s` (tok/s) | 40.80 ± 0.02 [40.78–40.82] | 18.78 ± 0.17 [18.64–18.99] | **2.1731×** [2.1026, 2.2460] (0.0113) | `faster` |
| `c4_wall_tok_s` (tok/s) | 52.85 ± 0.07 [52.79–52.92] | 29.83 ± 0.23 [29.57–30.13] | **1.7719×** [1.7647, 1.7791] (0.0011) | `faster` (`greedy_ok=false`) |

Wall times (`wall_s`): C1 `4.474s` vs `12.629s`, C2 `6.274s` vs `13.634s`, C4 `9.687s` vs `17.165s`.  
`parity_gate.py` throughput verdict: `QUALIFIED` (`8/8` `faster`), **overall D-142 verdict: `NOT_QUALIFIED`** (blocked by `greedy_ok = false` in C4).

---

## 4. `kokoro-82m` (`track1-b2-kokoro`, `spark`, `rc 0`)

- **Composition:** `fb4c2405a16a884b737efd54086d89e4c5da519929e6c469c24e134911e59cc5`
- **Reference:** `llmp-tts-reference:20261103` (`kokoro 0.9.4`, PyTorch) on `/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`
- **Schedule:** 2 ABBA blocks (`n=20` C1 runs/engine, `n=12` C2 batches/engine, `n=12` C4 batches/engine). Ratio is `ref / llmp` (`> 1.000×` means `llmp` is faster).

| Cell | `llmp` mean ± std [min–max] | `kokoro 0.9.4` mean ± std [min–max] | Ratio (`ref/llmp`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `c1_wall_s` (s) | 0.0426 ± 0.0010 [0.0409–0.0441] | 0.0429 ± 0.0015 [0.0408–0.0458] | **1.0051×** [0.9050, 1.1163] (0.0166) | `unresolved` |
| `c1_rtf` | 0.0131 ± 0.0003 [0.0126–0.0136] | 0.0132 ± 0.0005 [0.0125–0.0141] | **1.0051×** [0.9050, 1.1163] (0.0166) | `unresolved` |
| `c2_wall_s` (s) | 0.0838 ± 0.0021 [0.0811–0.0870] | 0.0807 ± 0.0036 [0.0764–0.0879] | **0.9622×** [0.7705, 1.2017] (0.0337) | `unresolved` |
| `c2_rtf` | 0.0129 ± 0.0003 [0.0125–0.0134] | 0.0124 ± 0.0006 [0.0117–0.0135] | **0.9622×** [0.7705, 1.2017] (0.0337) | `unresolved` |
| `c4_wall_s` (s) | 0.1684 ± 0.0028 [0.1643–0.1733] | 0.1882 ± 0.0123 [0.1699–0.2073] | **1.1155×** [0.9691, 1.2841] (0.0247) | `unresolved` |
| `c4_rtf` | 0.0130 ± 0.0002 [0.0126–0.0133] | 0.0145 ± 0.0009 [0.0131–0.0159] | **1.1155×** [0.9691, 1.2841] (0.0247) | `unresolved` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (all 6 cells `unresolved` across 2 ABBA blocks; C2 mean `0.9622×` is `< 1.000×`).
