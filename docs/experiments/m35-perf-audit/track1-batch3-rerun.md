<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Batch 3: Interleaved ABBA (`n=3`) D-142 Qualification Reruns

Date: 2026-11-23  
Hosts: `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`), `--gpu` exclusive folded jobs, `--owner track1-b3`  
Candidate: `llmp-runtime` (`spark-native` build on `spark`, workstation `cross` build on `spark-b`, both from `main` `ad1d89ae`)  

## Protocol & Controls (D-142)

- **Interleaving:** 3 ABBA blocks (`native`, `ref`, `ref`, `native` × 3 = 6 arms per engine, 12 arms total) folded into a single `--gpu` exclusive `spark-job` per model (`n=3`, `df=2`, `t_0.975=4.303`).
- **Cache state:** `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm; fresh `data_dir` per native arm.
- **Gate evaluation:** `python3 tools/parity_gate.py --json` on the 3 paired ABBA blocks per cell. Under D-142, `QUALIFIED` requires every required cell to be `faster` (or `parity` with a predeclared `--equiv-bound`), no wall cross-check `slower`, and `greedy_ok=true` on all native LLM arms.

## Summary Verdict

| Model | Raw Job ID (Host) | `greedy_ok` | Cells `faster` | Blocking / Non-`faster` Cells | D-142 Qualification |
| --- | --- | --- | --- | --- | --- |
| `mistral-small-4-119b-mxfp4_moe` | `track1-b3-mistral4-r4` (`spark-b`, `rc 0`) | `true` (all native arms) | **8/8** (`1.0656×–2.6182×`) | 0 | **QUALIFIED** |
| `embeddinggemma-2` | `track1-b3-emb-r2` (`spark`, `rc 0`) | N/A | **4/4** (`2.0642×–3.1761×`) | 0 | **QUALIFIED** |
| `qwen-image-2.1` | `track1-b3-image-r2` (`spark`, `rc 0`) | N/A | **6/6** (`1.4565×–1.6557×`) | 0 | **QUALIFIED** |
| `breeze-tts-2` | `track1-b3-breeze-r3` (`spark`, `rc 1` at gate) | N/A | **5/6** (`1.5698×–3.3955×`) | `c4_wall_s` `0.8412×` `[0.6147, 1.1512]` (`unresolved`) | **NOT QUALIFIED** |

---

## 1. `mistral-small-4-119b-mxfp4_moe` (`track1-b3-mistral4-r4`, `spark-b`, `rc 0`)

- **Artifact:** `017caadcbf5c75b47c012fb2bec03438ce5bfa1855b46197766d27bcc8736689`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721/MXFP4_MOE/Mistral-Small-4-119B-2603-MXFP4_MOE-00001-of-00003.gguf`
- **Reference:** `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)
- **Schedule:** 3 ABBA blocks (`n=6` arms/engine; speed: `depth=7680`, `gen=128`, `gen-long=512`, `repeats=2`, `warmup`, `slots=1`, `context=8192`; batch: `C1/C2/C4`, `prompt=1024`, `gen=128`, `slots=4`, `context=4096` native / `6144` llama.cpp). Ratio is `llmp / ref` (`metric="throughput"`).
- **Controls:** `timings.cache_n == 0` verified on all `llama.cpp` speed rows; `greedy_ok == true` verified on all native batch arms (`llama.cpp` had `greedy_ok: false` in 8/18 C2/C4 batch cells).

| Cell | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `prefill_7680` | 2357.23 ± 7.30 [2346.10–2368.43] | 900.34 ± 3.03 [897.34–905.86] | **2.6182×** [2.6128, 2.6235] (0.0043) | `faster` |
| `decode_7680` | 40.00 ± 0.02 [39.98–40.02] | 36.94 ± 0.34 [36.64–37.59] | **1.0828×** [1.0645, 1.1014] (0.0147) | `faster` |
| `c1_decode` | 41.90 ± 0.17 [41.73–42.16] | 38.41 ± 0.47 [37.78–38.92] | **1.0909×** [1.0542, 1.1289] (0.0293) | `faster` |
| `c2_decode` | 56.09 ± 0.09 [56.01–56.22] | 51.57 ± 0.84 [50.66–52.70] | **1.0878×** [1.0421, 1.1356] (0.0325) | `faster` |
| `c4_decode` | 68.40 ± 0.13 [68.17–68.54] | 64.19 ± 0.89 [63.00–65.04] | **1.0656×** [1.0364, 1.0956] (0.0221) | `faster` |
| `c1_wall_tok_s` | 33.57 ± 0.04 [33.50–33.62] | 29.18 ± 0.27 [28.86–29.46] | **1.1504×** [1.1220, 1.1794] (0.0228) | `faster` |
| `c2_wall_tok_s` | 42.42 ± 0.07 [42.29–42.49] | 36.25 ± 0.43 [35.81–36.84] | **1.1702×** [1.1347, 1.2067] (0.0260) | `faster` |
| `c4_wall_tok_s` | 49.08 ± 0.08 [48.97–49.16] | 42.10 ± 0.36 [41.65–42.50] | **1.1659×** [1.1455, 1.1867] (0.0160) | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (`8/8` `faster`).

---

## 2. `embeddinggemma-2` (`track1-b3-emb-r2`, `spark`, `rc 0`)

- **Artifact:** `8a0a721ff16faf3db28f7b723414d3aaddeeb8118a59dac9a8fa97e75652c1fb`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b`
- **Reference:** `llmp-hf-reference:20261103` (`transformers 5.22.1` BF16 on CUDA)
- **Schedule:** 3 ABBA blocks (`n=6` arms/engine, 3 warmup + 5 timed requests per batch size per arm on `/v1/embeddings`, `context = 2048`, `max_slots = 16`). Ratio is `ref / llmp` (`metric="latency"`).

| Cell | `llmp` mean ± std [min–max] (ms) | `transformers 5.22.1` BF16 mean ± std [min–max] (ms) | Ratio (`ref/llmp`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `emb_B1_ms` | 3.642 ± 0.232 [3.400–4.005] | 11.021 ± 0.150 [10.851–11.293] | **3.0305×** [2.7617, 3.3255] (0.2170) | `faster` |
| `emb_B8_ms` | 4.874 ± 0.268 [4.629–5.360] | 15.482 ± 0.872 [13.992–16.556] | **3.1761×** [3.0318, 3.3274] (0.1189) | `faster` |
| `emb_B16_ms` | 6.118 ± 0.276 [5.841–6.633] | 16.056 ± 1.501 [13.788–18.295] | **2.6167×** [2.1377, 3.2031] (0.4025) | `faster` |
| `emb_B32_ms` | 9.621 ± 0.383 [9.263–10.173] | 19.850 ± 0.363 [19.340–20.314] | **2.0642×** [2.0009, 2.1295] (0.0507) | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (`4/4` `faster`).

---

## 3. `qwen-image-2.1` (`track1-b3-image-r2`, `spark`, `rc 0`)

- **Artifact:** `ba6ea6c3222e9549c24fd4a933e900357f21e8cb92b0e6eb903c4e2a6f8f45be`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/Qwen/Qwen-Image-2512@ea491015b4f7825a7c0584569a74c67a0d23650f`
- **Reference:** `llmp-image-reference:20260922` (`diffusers` BF16)
- **Schedule:** 3 ABBA blocks (`n=6` arms/engine; `1024x1024` & `512x512`, `1x1`, `2x1`, `4x1`, `steps=20`, `cfg=4.0`, 1 warmup + 2 timed runs per shape/arm). Ratio is `llmp / ref` (`metric="throughput"`, images/s).

| Cell | `llmp` mean ± std [min–max] (img/s) | `diffusers` BF16 mean ± std [min–max] (img/s) | Ratio (`llmp/ref`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `1024x1024_1x1_img_s` | 0.0549 ± 0.0002 [0.0546–0.0553] | 0.0368 ± 0.0003 [0.0364–0.0370] | **1.4934×** [1.4758, 1.5112] (0.0142) | `faster` |
| `1024x1024_2x1_img_s` | 0.0547 ± 0.0001 [0.0545–0.0549] | 0.0375 ± 0.0002 [0.0374–0.0379] | **1.4565×** [1.4542, 1.4589] (0.0019) | `faster` |
| `1024x1024_4x1_img_s` | 0.0546 ± 0.0002 [0.0543–0.0547] | 0.0330 ± 0.0001 [0.0328–0.0331] | **1.6557×** [1.6410, 1.6705] (0.0119) | `faster` |
| `512x512_1x1_img_s` | 0.2426 ± 0.0006 [0.2417–0.2433] | 0.1661 ± 0.0011 [0.1646–0.1672] | **1.4607×** [1.4336, 1.4882] (0.0193) | `faster` |
| `512x512_2x1_img_s` | 0.2422 ± 0.0009 [0.2411–0.2437] | 0.1505 ± 0.0009 [0.1494–0.1516] | **1.6092×** [1.5981, 1.6204] (0.0086) | `faster` |
| `512x512_4x1_img_s` | 0.2382 ± 0.0013 [0.2364–0.2398] | 0.1475 ± 0.0008 [0.1459–0.1480] | **1.6146×** [1.5841, 1.6457] (0.0222) | `faster` |

`parity_gate.py` verdict: **`QUALIFIED`** (`6/6` `faster`).

---

## 4. `breeze-tts-2` (`track1-b3-breeze-r3`, `spark`)

- **Composition:** `a3a1d35b67fd386190ec30cce41f2f5ff6ef88fad67245db28232d1169be747f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4`
- **Reference:** `llmp-tts-reference:20261103` (PyTorch `attn_implementation="eager"`, `speaker="S0"`, greedy `do_sample=False`, `depth_decoder_do_sample=False`, `repetition_penalty=1.1`, `seed=42`)
- **Schedule:** 3 ABBA blocks (`n=6` arms/engine; C1: 2 warmups + 5 timed runs; C2, C4: 1 warmup + 3 timed batches). Ratio is `ref / llmp` (`metric="latency"`). Note: `track1-b3-breeze-r3` exited `rc 1` at the final `parity_gate.py` step because `parity_gate.py` returns exit code 1 on `NOT_QUALIFIED`; all 12 arms completed cleanly.

| Cell | `llmp` mean ± std [min–max] | `llmp-tts-reference` PyTorch mean ± std [min–max] | Ratio (`ref/llmp`) [95% CI] (Spread) | `parity_gate.py` Status |
| --- | --- | --- | --- | --- |
| `c1_wall_s` (s) | 3.2795 ± 0.0193 [3.2508–3.2994] | 9.2887 ± 0.0317 [9.2484–9.3458] | **2.8324×** [2.7849, 2.8807] (0.0375) | `faster` |
| `c1_rtf` | 0.8912 ± 0.0052 [0.8834–0.8966] | 1.3989 ± 0.0048 [1.3928–1.4075] | **1.5698×** [1.5434, 1.5965] (0.0208) | `faster` |
| `c2_wall_s` (s) | 6.3237 ± 0.1741 [6.0818–6.4704] | 18.5936 ± 0.0928 [18.4968–18.7682] | **2.9412×** [2.8139, 3.0743] (0.0940) | `faster` |
| `c2_rtf` | 0.6032 ± 0.1044 [0.4812–0.7539] | 1.4001 ± 0.0070 [1.3928–1.4133] | **2.3510×** [1.9670, 2.8100] (0.3350) | `faster` |
| `c4_wall_s` (s) | 44.7106 ± 7.0414 [30.3499–47.9621] | 37.1355 ± 0.0798 [36.9962–37.2375] | **0.8412×** [0.6147, 1.1512] (0.1916) | `unresolved` |
| `c4_rtf` | 0.4122 ± 0.0207 [0.4006–0.4543] | 1.3982 ± 0.0030 [1.3929–1.4020] | **3.3955×** [3.0948, 3.7254] (0.2203) | `faster` |

`parity_gate.py` verdict: **`NOT_QUALIFIED`** (5/6 `faster`; blocked by `c4_wall_s` `unresolved` where `llmp` C4 generated longer audio ~110s total vs ~26.5s ref, despite `c4_rtf` being `3.3955×` faster).
