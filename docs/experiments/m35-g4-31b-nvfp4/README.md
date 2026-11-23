<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G4-31B-NVFP4: `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a` against vLLM and transformers BF16 truth (M3.5, 2026-11-22)

Slice G4-31B-NVFP4 brought up, imported, Q-gated, 4-slot contamination-checked, and D-085 speed-gated `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
(ModelOpt `0.37.0`, `NVFP4` group size 16, `FP8` KV scales; dense MLP `mlp.{gate,up,down}_proj` in NVFP4 across all 60 layers, attention/`lm_head`/`embed_tokens`/norms/`layer_scalar`/vision in BF16, vision excluded by the text-only mapping) on **main `f02ec684`** (plus generic dense/attention/lm_head `.input_scale` ignored-tensor patterns in `src/spec/mappings/gemma4.cc` and `published_ids()` fallback in `tools/speed_gate.py`) on `spark` (`spark-c4e2`).

| Format | Import | Greedy smoke | Quality (5,115 turn rows) | 4-slot contamination | Speed vs vLLM v0.33.0 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| ModelOpt NVFP4 | **ok** (`52782f78…`) | **pass** ("The capital of France is Paris.") | **PASS** (`n512`, `n8`, `n1` all inside truth-spread bounds; closer to BF16 truth than vLLM) | **PASS** (4/4 order-identical, 4/4 same-prompt identical, `0.0` solo-vs-batched \|dNLL\|) | **ALL PASS** (`0.930x–1.024x`: 8K prefill `0.931x`, 8K decode `1.010x`, C1 `1.024x`, C2 `0.979x`, C4 `0.930x`) | **quality & speed qualified** (ready for `approvals.cc`) |

## 1. Mapping fix, build, and import

- **Host:** `spark` (`spark-c4e2`), synced worktree in `~/src/llmp-g4-31b-nvfp4` (`f02ec684` + `src/spec/mappings/gemma4.cc` dense MLP / `self_attn` / `lm_head` `.input_scale` patterns in `kGemma4IgnoredTensors`, and `tools/speed_gate.py` `published_ids()` `.get(key, key)` fallback).
- **Build & import:** `g4-31b-nv-import2` (`--shared`, rc 0) built `spark-native` `--locked --target llmp llmp-runtime` and imported `/mnt/llm/checkpoints/hf/nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac` directly from NAS into `~/.local/share/llmp/m35-g4-31b-nvfp4/store`:
  - `llmp`: `1418cf95d78869b50503a4fc1f5e228d776763711dd400bba49af350d93f31ab`
  - `llmp-runtime`: `aaeb09f44c7ab5a2fbfaf15b9cd910cc434508c934daee8377f405af2d6c4ec3`
  - **Artifact ID:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (30 GiB on disk).
- **Greedy smoke (`g4-31b-nv-qref2`, `--gpu-functional --mem 88G`):** served greedy chat (`temperature=0`, `context=4096`): `"The capital of France is Paris."` (ready in 2.8 s).

## 2. Pre-registered quality gate (`g4-31b-nv-qref2`, `g4-31b-nv-qref3`, `g4-31b-nv-qref4`, `g4-31b-nv-natq`, `g4-31b-nv-natq2`; `--gpu-functional`, `spark`)

Pre-registration: [prereg.json](prereg.json) (`a035ffcaa87732222462015ef03e24cf4fffab691879eb0c3fac54aab3c51b70`), written before any reference, truth, contamination, or native logit/speed run; scripts: [run.sh](run.sh).
Prompts: `prompts-short-turn.json` (`1d6cf4cf9a590cc94490d3145df066298e4f480370f8580eeb1ea04069350567`), 5 texts (F16's short prompt + 4 corpus texts at offsets 2,048, 6,144, 10,240, 14,336) wrapped in `<bos>` + `GEMMA4_TURN` (5,115 scored text rows).

- **Truth (`transformers` BF16, `llmp-hf-reference:20261103`, `google/gemma-4-31B-it@842da379`):**
  - `sdpa` (`f22c7e0d8ca3f14a692d0752cc58d8e5fb6142ec55ef366cbd90c9ff5cd68407`): PPL `54.9023`
  - `eager` (`3b03998306a6f35bc672b2bdcb3e7987350eec15c83a7ac6e597728fba097660`): mean |dNLL| `0.0511`, hard `1`, PPL `-0.062%` vs `sdpa`
- **vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `--max-num-seqs 1 --enforce-eager --kv-cache-dtype auto`):**
  - `vllm-b2560` (`02001bf7fd9555c19798abfa037401444c2da47c18bb34a4f8b71c397698923e`): PPL `59.7609` (`+8.849%`), mean |dNLL| `0.4368`, hard `312` vs `sdpa`
  - `vllm-b3072` (`feb45d377935a5256f9c642bd5658d2a19dbfd005d53dead34a2013f6d33b385`): PPL `59.7609` (`+8.849%`), mean |dNLL| `0.4368`, hard `312` vs `sdpa`
  - `vllm-b4096` (`4c98c43224f66a676dbcc9c369050cbf127c97b437223eec2bf4584cdc119815`): PPL `58.5314` (`+6.610%`), mean |dNLL| `0.4228`, hard `283` vs `sdpa`
  - vLLM pairwise max: `0.3756 / 238 / 2.101%`
- **Pre-registered bounds ([bounds-nvfp4-truthspread-turn-text.json](bounds-nvfp4-truthspread-turn-text.json), `791ec99ae4fe863d6042ef765fb2bbaef516b7bdb38eb4004bf696fa4dd9d612`), written before any native dump:**
  `max_mean_abs_nll_diff = 0.451`, `max_hard_mismatches = 341`, `max_abs_ppl_delta_pct = 11.089%`.

| Native chunk (sha256) | vs BF16 `sdpa` truth (mean \|dNLL\| / hard / PPL) | vs `vllm-b2560` | vs `vllm-b3072` | vs `vllm-b4096` | Verdict |
| --- | --- | --- | --- | --- | --- |
| `n512` (`7d4f0ba0…`) | **0.3824 / 256 / +5.1219%** (PPL 57.7144) | 0.3789 / 246 / -3.4245% | 0.3789 / 246 / -3.4245% | 0.3650 / 238 / -1.3958% | **PASS** |
| `n8` (`da67dbe6…`) | **0.3838 / 243 / +6.7639%** (PPL 58.6159) | 0.3773 / 245 / -1.9160% | 0.3773 / 245 / -1.9160% | 0.3773 / 247 / +0.1444% | **PASS** |
| `n1` (`1fe97a52…`) | **0.2868 / 135 / +1.3267%** (PPL 55.6307) | 0.3381 / 182 / -6.9112% | 0.3381 / 182 / -6.9112% | 0.3174 / 159 / -4.9557% | **PASS** |

Every native prefill chunk passes every bound against both BF16 truth and all three vLLM dumps, and sits closer to BF16 truth than vLLM on mean |dNLL| (`0.287–0.384` vs `0.423–0.437`) and hard mismatches (`135–256` vs `283–312`).

## 3. 4-slot contamination check (`g4-31b-nv-natq2`, `--gpu-functional --mem 48G`, `spark`)

F5's `contamination.py` on `llmp-runtime` (`--slots 4 --context 4096 --chunk 4096`):
- **Arrival-order invariance** `(0,1,2,3)` vs `(3,1,0,2)`: **4/4 identical** (`true`, `true`, `true`, `true`)
- **4x same-prompt batch**: **4/4 identical** (`same_prompt_identical: true`)
- **Teacher-forced solo vs batched**: **0.0** mean and **0.0** max `|dNLL|` across all 4 prompts (`identical: true`)
- **Verdict:** **PASS** (zero cross-request contamination).

## 4. Speed gate (`g4-31b-nv-speed`; `--gpu` exclusive, `spark`, ABBA order `native a -> vllm a -> vllm b -> native b`, page cache dropped per native arm)

IDs: `ids.i32` (`998150fd75d8f0ebe097865b68fee08e5855816198306e43498fd432717edf89`).
Native: production defaults, F16 K/V, context `16,384`.
vLLM v0.33.0: `--max-model-len 16384 --gpu-memory-utilization 0.65 --max-num-seqs 4 --max-num-batched-tokens 8192 --kv-cache-dtype auto --no-enable-prefix-caching` (CUDA graphs on).

| Cell | Native a / b (mean of medians) | vLLM a / b (mean of medians) | Ratio (native / vLLM) | Wall ratio (vLLM / native) | D-085 (`>= 0.909x`) |
| --- | --- | --- | --- | --- | --- |
| 8K prefill (tok/s) | 1,556.9 / 1,562.1 (**1,559.5**) | 1,648.8 / 1,700.8 (**1,674.8**) | **0.931x** (-6.9%) | — | **PASS** |
| 8K decode (tok/s, 128 tok) | 6.809 / 6.778 (**6.793**) | 6.776 / 6.675 (**6.725**) | **1.010x** (+1.0%) | — | **PASS** |
| C1 decode (1K prompt, 128 tok) | 6.991 / 6.973 (**6.982**) | 6.826 / 6.804 (**6.815**) | **1.024x** (+2.4%) | **1.018x** (18.792 s vs 19.136 s) | **PASS** |
| C2 decode (1K prompt, 128 tok) | 13.304 / 13.276 (**13.290**) | 13.609 / 13.529 (**13.569**) | **0.979x** (-2.1%) | **0.964x** (20.395 s vs 19.659 s) | **PASS** |
| C4 decode (1K prompt, 128 tok) | 24.502 / 24.535 (**24.518**) | 26.405 / 26.349 (**26.377**) | **0.930x** (-7.0%) | **0.911x** (23.256 s vs 21.193 s) | **PASS** |

- **Peak `MemAvailable` drop:** native `35.92–35.99 GiB` (8K C1) / `47.75–47.78 GiB` (1K batch C1/C2/C4) vs vLLM `84.01–84.36 GiB`.
- **Batch greedy consistency note:** Native `C1` and `C2` have `greedy_ok=true` in both arms. At `C4`, req 1 matches solo exactly, reqs 0 and 2 part at near-ties (`parts_at=27`, `solo_margin=0.043`; `parts_at=1`, `solo_margin=0.278`), and req 3 parts at token 94 (`solo_margin=1.544`, `first_delta=0.121`) — a batched-vs-solo rounding divergence (vLLM arm `a` likewise records `greedy_ok=false`), not cross-request contamination (confirmed `0.0` drift by `contamination.py` above).
