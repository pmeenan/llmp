<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G4-NV-26B: `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` against vLLM and transformers BF16 truth (M3.5, 2026-11-22)

Slice G4-NV-26B staged, imported, and gated `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6`
(ModelOpt `0.43.0rc2.dev91+gc79ebc014`, `NVFP4` group size 16, `FP8` KV scales; per-expert `experts.{0..127}.{gate,up,down}_proj` in NVFP4, attention/dense MLP/router/`lm_head`/vision in BF16, vision excluded by the text-only mapping) on **main `e2d73800`** on `spark-b` (`spark-56f5`).

| Format | Import | Greedy smoke | Quality (5,115 turn rows) | Speed vs vLLM v0.33.0 | Status |
| --- | --- | --- | --- | --- | --- |
| ModelOpt NVFP4 | **ok** (`de8e5b24…`) | **pass** ("The capital of France is Paris.") | **PASS** (n512, n8, n1 all inside truth-spread bounds; closer to BF16 truth than vLLM; 4-slot contamination PASS) | **PF2 (`g4nv26-pf2-spd6`, `spark`):** 8K prefill **7,574 tok/s (0.912x)**, 8K decode **36.8**, C1 **38.0**, C2 **62.4**, C4 **103.4** | **PASS** (all D-085 & Q-gate cells) |

## 1. Staging, build, and import

- **Host:** `spark-b` (`spark-56f5`), synced worktree in `~/src/llmp-g4nv26` (`e2d73800`).
- **Staging:** `g4nv26-stage` (`--shared`, rc 0) staged `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` to `~/.local/share/llmp/models/nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`.
- **Build:** `g4nv26-build` (`--shared`, rc 0) built `spark-native` `--locked --target llmp llmp-runtime`:
  - `llmp`: `59a4fba0082af64a0179872288c55ab18ed1eb2b6f43ee55ab91ea86b712c222`
  - `llmp-runtime`: `06c617082a4af693ce90bf831d8e43c9460f8ff00e98aaa5cdacaaf4fb279e31`
- **Import & greedy smoke:** imported into `~/.local/share/llmp/m35-g4nv26/store` using the built `llmp` (`59a4fba0…`) producing artifact `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52` (earlier `g4nv26-import` with warm `~/src/llmp` produced `1d20ce87…`, unused), and `g4nv26-smoke` (`--gpu-functional --mem 32G`, rc 0) served greedy chat (`temperature=0`, `context=4096`): `"The capital of France is Paris."` (ready in 2.0 s).

## 2. Pre-registered quality gate (`g4nv26-ref`, `g4nv26-vllm`, `g4nv26-natq`; `--gpu-functional`, `spark-b`)

Pre-registration: [prereg.json](prereg.json) (`a12d7edc7e23ba1027d27a1c6cd281d3738b94a8a1e16c257dbdc260d91e80b4`), written before any vLLM or native dump (amended at `04:03` after `g4nv26-ref` completed the BF16 truth dumps and vLLM rejected `--max-num-batched-tokens 512` due to `max_tokens_per_mm_item=2496`, updating only the vLLM batch geometries to `2560, 3072, 4096` with the bounds rule unchanged); scripts: [run.sh](run.sh).
Prompts: `prompts-short-turn.json` (`1d6cf4cf9a590cc94490d3145df066298e4f480370f8580eeb1ea04069350567`), 5 texts (F16's short prompt + 4 corpus texts at offsets 2,048, 6,144, 10,240, 14,336) wrapped in `<bos>` + `GEMMA4_TURN` (5,115 scored text rows).

- **Truth (`transformers` 5.22.1 BF16, `google/gemma-4-26B-A4B-it@4d7ae498`):**
  - `sdpa` (`491445b6ae96443b0b549971ce75ea5dea51566e0df4968d05cbcde14a67cc4b`): PPL `43.7915`
  - `eager` (`4f1a06bed676d140923878bcd93f40a6be9f46df9cdd8ada458517507f705c51`): mean |dNLL| `0.1062`, hard `10`, PPL `+0.283%` vs `sdpa`
- **vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `--max-num-seqs 1 --enforce-eager --kv-cache-dtype auto`):**
  vLLM requires `max_num_batched_tokens >= max_tokens_per_mm_item (2496)`, so geometries `2560`, `3072`, and `4096` were run:
  - `vllm-b2560` (`c8767cc19ff2766be2fb719aa7f8c20d8ca278fdc5bb8eb6a9f2f667d7662e90`): PPL `43.8664` (`+0.171%`), mean |dNLL| `0.3094`, hard `265` vs `sdpa`
  - `vllm-b3072` (`38900ce2c757352077724eefa2a56d591412fc1942909b6b02685730567db4db`): PPL `44.1609` (`+0.844%`), mean |dNLL| `0.3168`, hard `248` vs `sdpa`
  - `vllm-b4096` (`7a7bfef8d050fd9c1174f2b39ddb59a3a8872011fa5c96aac1f16d5828f51e12`): PPL `44.2515` (`+1.051%`), mean |dNLL| `0.3185`, hard `267` vs `sdpa`
  - vLLM pairwise max: `0.2842 / 228 / 0.878%`
- **Pre-registered bounds ([bounds-nvfp4-truthspread-turn-text.json](bounds-nvfp4-truthspread-turn-text.json), `0d72a2fa54415393aeb2238bcadc825eaf317624412807204bb71fd130b6bf32`), written before any native dump:**
  `max_mean_abs_nll_diff = 0.328`, `max_hard_mismatches = 286`, `max_abs_ppl_delta_pct = 1.9301%`.

| Native chunk (sha256) | vs BF16 `sdpa` truth (mean \|dNLL\| / hard / PPL) | vs `vllm-b2560` | vs `vllm-b3072` | vs `vllm-b4096` | Verdict |
| --- | --- | --- | --- | --- | --- |
| `n512` (`6bf5b601…`) | **0.2178 / 108 / +1.1420%** (PPL 44.2916) | 0.2513 / 175 / +0.969% | 0.2577 / 182 / +0.296% | 0.2559 / 183 / +0.091% | **PASS** |
| `n8` (`6f5810d2…`) | **0.2194 / 118 / +1.1866%** (PPL 44.3111) | 0.2529 / 180 / +1.014% | 0.2598 / 186 / +0.340% | 0.2570 / 191 / +0.135% | **PASS** |
| `n1` (`c57f209b…`) | **0.2200 / 122 / +1.0192%** (PPL 44.2378) | 0.2517 / 182 / +0.847% | 0.2582 / 187 / +0.174% | 0.2532 / 193 / -0.031% | **PASS** |

Every native prefill chunk passes every bound against both BF16 truth and all three vLLM dumps, and sits closer to BF16 truth than vLLM on both mean |dNLL| (`0.218–0.220` vs `0.309–0.319`) and hard mismatches (`108–122` vs `248–267`).

## 3. Speed (`g4nv26-speed`; `--gpu` exclusive, `spark-b`, engines alternated `native a -> vllm a -> vllm b -> native b`, page cache dropped per native arm)

IDs: `ids.i32` (`998150fd75d8f0ebe097865b68fee08e5855816198306e43498fd432717edf89`).
Native: production defaults, F16 K/V, context `16,384`.
vLLM v0.33.0: `--max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs 4 --max-num-batched-tokens 8192 --kv-cache-dtype auto --no-enable-prefix-caching` (CUDA graphs on).

| Cell | Native a / b (medians) | vLLM a / b (medians) | Ratio (native / vLLM) | D-085 (`>= 0.909x`) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s) | 2,282.6 / 2,302.0 (2,292.3) | 8,279.4 / 8,327.4 (8,303.4) | **0.276x** (-72.4%) | **FAIL** |
| 8K decode (tok/s, 128 tok) | 31.42 / 31.57 (31.50) | 28.39 / 28.93 (28.66) | **1.099x** (+9.9%) | **PASS** |
| C1 decode (1K prompt, 128 tok) | 32.26 / 32.45 (32.36) | 28.76 / 29.27 (29.02) | **1.115x** (+11.5%) | **PASS** |
| C2 decode (1K prompt, 128 tok) | 53.29 / 53.20 (53.25) | 62.95 / 63.74 (63.35) | **0.841x** (-15.9%) | **FAIL** |
| C4 decode (1K prompt, 128 tok) | 84.50 / 84.69 (84.60) | 109.65 / 109.56 (109.60) | **0.772x** (-22.8%) | **FAIL** |

Peak `MemAvailable` drop: native `37.6–38.4 GiB` (8K C1) / `44.2 GiB` (1K C1/C2/C4); vLLM `77.8–78.6 GiB`.
Note on greedy consistency in `batch`: native `C1` `greedy_ok=true`; native `C2`/`C4` `greedy_ok=false` with `near_tie=false` (C2 req 0: `parts_at=91`, `solo_margin=1.4365`, `first_delta=0.00210`; C4 req 0: `parts_at=91`, `solo_margin=1.4365`, `first_delta=0.00210`; C4 req 2: `parts_at=16`, `solo_margin=0.8342`, `first_delta=0.00065`; reqs 1 and 3 matched solo); vLLM `C1`/`C2`/`C4` all `greedy_ok=false` (`first_delta=0.066–4.90` nats).

## 4. Prefill & concurrency follow-up (G4-NV-26B-PF2, 2026-11-22, `spark`)

Slice G4-NV-26B-PF2 closed the remaining 8K prefill gap on `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` (artifact `de8e5b24c4e01cc9b8a1c6bc1e9ac443bbeaf66791ce123d5e93762654a19a52`, NVIDIA GB10 `sm_121`, 48 SMs) via generic shared-kernel optimizations: D=512 Warp-Split-D FA2 prefill (`ForwardSplitD`), GB10 cuBLASLt heuristic for BF16 GEMMs, `ffn.moe` shared dense GLU `gate`/`up` BF16-in/BF16-out (`product.bf16_input_and_result`, `rows_per_owner = 4096`, `owners = 4`), and fused elementwise/norm/quantize/RoPE passes (`llmp.concat_bf16`, `llmp.norm_add_dual_norm_bf16`, `llmp.parallel_post_norm`, `llmp.rms_norm_mul_moe_quantize`, `llmp.rms_norm_mul_rope_scaled`).

### Speed (`g4nv26-pf2-spd6`, `--gpu` exclusive, 2 arms, `spark`)

| Cell | Arm A (`pf2w6-a`) | Arm B (`pf2w6-b`) | Median | vLLM ref | Ratio | D-085 (`>= 0.909x`) |
| --- | --- | --- | --- | --- | --- | --- |
| 8K prefill (tok/s) | 7,566.4 / 7,596.3 | 7,542.1 / 7,581.7 | **7,574.0** (`1,081.6 ms`) | 8,303.4 | **0.912x** | **PASS** |
| 8K decode (tok/s) | 36.69 / 36.82 | 36.86 / 36.70 | **36.76** | 28.66 | **1.283x** | **PASS** |
| C1 decode (tok/s) | 37.99 | 37.94 | **37.96** | 29.02 | **1.308x** | **PASS** |
| C2 decode (tok/s) | 62.56 | 62.30 | **62.43** | 63.35 | **0.985x** | **PASS** |
| C4 decode (tok/s) | 103.28 | 103.48 | **103.38** | 109.60 | **0.943x** | **PASS** |

Peak `MemAvailable` drop: `19.97–20.56 GiB` (8K C1), `25.77–25.91 GiB` (C4 batch).

### Quality & 4-slot contamination (`g4nv26-pf2-qual`, `--gpu-functional --mem 48G`, `spark`)

Evaluated with `ffn.moe` shared dense GLU `gate`/`up` BF16-in/BF16-out (`format::Encoding::kBF16`) enabled against the pre-registered bounds ([bounds-nvfp4-truthspread-turn-text.json](bounds-nvfp4-truthspread-turn-text.json)):

| Native chunk (sha256) | vs BF16 `sdpa` truth (`43.7915` PPL) | vs `vllm-b2560` | vs `vllm-b3072` | vs `vllm-b4096` | Verdict |
| --- | --- | --- | --- | --- | --- |
| `n512` (`16db80b9…`) | **0.2817 / 205 / +0.3352%** (PPL 43.9383) | 0.2806 / 231 / +0.164% | 0.2887 / 209 / -0.504% | 0.2833 / 232 / -0.708% | **PASS** |
| `n8` (`128e3a2a…`) | **0.2159 / 108 / +1.0222%** (PPL 44.2391) | 0.2563 / 191 / +0.850% | 0.2599 / 182 / +0.177% | 0.2543 / 187 / -0.028% | **PASS** |
| `n1` (`38820fa4…`) | **0.2165 / 112 / +1.1325%** (PPL 44.2874) | 0.2527 / 183 / +0.960% | 0.2618 / 193 / +0.287% | 0.2569 / 185 / +0.081% | **PASS** |

- **4-slot contamination (`--slots 4 --context 16384 --chunk 0`):** `order` 4/4 `identical=true`, `same_prompt_identical=true`, `teacher_forced_solo_vs_batched` 4/4 `mean_abs_nll_diff=0.0`, `max_abs_nll_diff=0.0`, `identical=true` (**PASS**).
