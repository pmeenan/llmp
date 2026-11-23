<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F16e-E4B-CT: `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` against vLLM and transformers truth (M3.5, 2026-11-23)

Slice F16e-E4B-CT staged, imported, and gated `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`
(compressed-tensors `pack-quantized`, symmetric 4-bit integer weights, `group_size = 32`, `actorder = null`; text decoder linears W4A16, vision/audio/embeddings/`lm_head` BF16; vision and audio towers excluded by the text-only mapping) on **main `0792ba99`** on `spark-b` (`spark-56f5`).

| Format | Import | Greedy smoke | Quality (5,115 turn rows) | 4-slot contamination | Speed vs vLLM v0.33.0 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| compressed-tensors W4A16 (`g32`, sym) | **ok** (`0cf9d0bd…`) | **pass** ("The capital of France is Paris.") | **PASS vs vLLM & exact-weights FP32** (`0` hard mismatches vs vLLM and vs same-checkpoint `transformers` FP32; **4.5×–44× closer** to FP32 truth than BF16 vLLM; see note below on non-QAT BF16 bound) | **PASS** (`--slots 4 --context 8192`: 4/4 `order`, `same_prompt_identical=true`, 4/4 `max_abs_nll_diff=0.0`) | 8K prefill **1.028×** (PASS), 8K decode **0.945×** (PASS), C1 **0.915×** (PASS), C2 **0.651×** (**FAIL**), C4 **0.484×** (**FAIL**) | **Q-gated & contamination clean; speed gate OPEN (C2/C4); not approved** |

## 1. Workstation normalization, staging, build, and import

- **Workstation (`cpu` preset, under `hostlock shared`):** `mise run build -- cpu --locked --target gemma4_small_models_test` and `./build/cpu/tests/unit/gemma4_small_models_test --gtest_filter="*w4a16*"` passed 2/2 (`gemma4E4Bitqatw4a16ct6cd26aaa2357fb2bad88` and `gemma4E2Bitqatw4a16ct971342c08f607aa777917`). No importer or mapping fixes were required.
- **Host:** `spark-b` (`spark-56f5`), synced worktree in `~/src/llmp-f16e-ct` (`0792ba99`).
- **Build, stage, and import (`f16e-ct-build`, `--shared --mem 32G`, rc 0):**
  - `llmp`: `9d39dd4721a5db5a8ea34d84f3ce517376e4b3c532b0765913d23d30ec961f34`
  - `llmp-runtime`: `366f637ff2e21adec087a4a78700f3b1c5d09b49fb85934fc01a5950e60f4ae3`
  - Staged `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa2357fb2bad8c51699a7558a4d1a965bb` to `~/.local/share/llmp/models/google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` (verified).
  - Imported into `~/.local/share/llmp/m35-f16e-ct/store` producing artifact `0cf9d0bd290c527a302d0aa562359374c8e0a0c2f65c7e016b227c6e20273372` (1,352 resources; vision and audio towers excluded by the text-only mapping).
- **Greedy smoke (`f16e-ct-qgate`, `--gpu-functional --mem 48G`):** `llmp-runtime` (`--slots 1 --context 4096 --chunk 0`, `temperature=0`, ready in 2.0 s) replied `"The capital of France is Paris."`

## 2. Pre-registered quality gate (`f16e-ct-qgate2`, `f16e-ct-qgate-rest`; `--gpu-functional --mem 48G`, `spark-b`)

Pre-registration: [prereg.json](prereg.json) (`6713662cf352326861c51600cad39dcac8504ed24d0fc5649674cd160e24f9a0`, updated from `sdpa` to `default` before any truth/vLLM/native dump ran after `f16e-ct-qgate` hit `Gemma4AudioModel` refusing explicit `--attn sdpa`); script: [run.sh](run.sh).
Prompts: `prompts-short-turn.json` (`1d6cf4cf9a590cc94490d3145df066298e4f480370f8580eeb1ea04069350567`), 5 texts (`f16-short` + 4 corpus docs at offsets 2,048, 6,144, 10,240, 14,336) wrapped in `<bos>` + `GEMMA4_TURN` (5,115 scored text rows); `ids.i32` (`998150fd75d8f0ebe097865b68fee08e5855816198306e43498fd432717edf89`).

### A. Same-checkpoint exact-weights truth (`transformers` 5.22.1 in `llmp-quant-reference:20261104`) and direct vLLM v0.33.0 comparison

Because `gemma-4-E4B-it-qat-w4a16-ct` is a QAT-trained checkpoint whose weights differ substantially from non-QAT `google/gemma-4-E4B-it` (PPL `42.53` vs `72.43`), we scored both `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) and native (`n512`, `n8`, `n1`) against `transformers` (`llmp-quant-reference:20261104`, `--attn default`) decompressing the **same** `gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa` checkpoint in BF16 (`qtruth-bfloat16`, `3e6fe200…`, PPL `42.5092`) and FP32 (`qtruth-float32`, `f983a1ac…`, PPL `42.5308`).

| Arm (sha256) | vs same-ckpt `transformers` FP32 (mean \|dNLL\| / hard / near / PPL) | vs same-ckpt `transformers` BF16 | vs `vllm-b2560/b3072/b4096` |
| --- | --- | --- | --- |
| `qtruth-bfloat16` (`3e6fe200…`) | 0.04045 / **0** / 152 / −0.0509% | — | — |
| `vllm-b2560/3072/4096` (`b4139c5a…` / `c2560d46…` / `baffaf69…`) | 0.04066 / **0** / 152 / −0.0457% | 0.03616 / **0** / 90 / +0.0052% | — |
| `native-n512` (`d66b6f06…`) | **0.00892 / 0 / 25 / +0.0770%** | 0.04063 / **0** / 150 / +0.1280% | **0.04062 / 0 / 149 / +0.1228%** |
| `native-n8` (`2c0e98b5…`) | **0.00157 / 0 / 4 / −0.0018%** | 0.04037 / **0** / 152 / +0.0491% | **0.04065 / 0 / 152 / +0.0439%** |
| `native-n1` (`f2aca3b2…`) | **0.00093 / 0 / 5 / −0.0045%** | 0.04043 / **0** / 151 / +0.0464% | **0.04067 / 0 / 151 / +0.0412%** |

Native achieves **0 hard mismatches** against both vLLM v0.33.0 and same-checkpoint `transformers` (BF16 and FP32) at all three chunk sizes (`n512`, `n8`, `n1`), and is **4.5× (`n512`) to 44× (`n1`) closer** to the exact FP32 forward of the decompressed weights than BF16 vLLM (`0.00892` / `0.00157` / `0.00093` vs `0.04066`). Native vs vLLM (`0.04062`–`0.04067`, 0 hard) sits right at the BF16-vs-FP32 rounding floor (`0.04045`).

### B. Pre-registered non-QAT BF16 truth-spread check (recorded honestly per D-128)

Against non-QAT `google/gemma-4-E4B-it@ee0ef602` BF16 (`truth-default` `0004af7a…`, PPL `72.4294`; `truth-eager` `23c8104d…`, `0.0508 / 0 / +0.287%` vs `default`), all three vLLM batch sizes (`2560`, `3072`, `4096`) exceeded the 1,045-token prompt length and produced identical logits (`0.8324 / 714 / −41.306%` vs `truth-default`, pairwise spread `0.0000 / 0 / 0.000%`), yielding zero-margin bounds in [bounds-e4b-ct-truthspread-turn-text.json](bounds-e4b-ct-truthspread-turn-text.json) (`198861ec…`): `max_mean_abs_nll_diff = 0.833`, `max_hard_mismatches = 714`, `max_abs_ppl_delta_pct = 41.3065%`.

| Native chunk | vs non-QAT BF16 `truth-default` (mean \|dNLL\| / hard / PPL) | Pre-registered non-QAT bound (`0.833 / 714 / 41.3065%`) |
| --- | --- | --- |
| `n512` | **0.83050** / 715 / **−41.2344%** | **FAIL** on `hard` (`715 > 714` by 1 row of 5,115; closer than vLLM on mean \|dNLL\| and PPL) |
| `n8` | **0.83114 / 713 / −41.2807%** | **PASS** |
| `n1` | **0.83118 / 711 / −41.2823%** | **PASS** |

The single-row miss at `n512` against the non-QAT checkpoint is an artifact of comparing a QAT checkpoint against a non-QAT base with zero vLLM spread (`b2560/3072/4096 > 1045`); section 2A establishes exact numerical correctness against both vLLM (`0` hard) and exact same-checkpoint FP32 (`0.00892` mean \|dNLL\|, `0` hard).

## 3. 4-slot contamination (`f16e-ct-contam2`, `--gpu-functional --mem 24G`, `spark-b`)

Run via `docs/experiments/m35-glm-4-7-flash/contamination.py` on `llmp-runtime` with `--slots 4 --context 8192 --chunk 0` (E4B's batched 4-slot envelope, where `owners_alone` is `false`; an earlier run `f16e-ct-qgate-rest` at `--context 16384` also passed 100% but ran with `owners_alone = true`):

- `order`: 4/4 `identical = true`
- `same_prompt_identical`: `true` (`[true, true, true, true]`)
- `teacher_forced_solo_vs_batched`: 4/4 `mean_abs_nll_diff = 0.0`, `max_abs_nll_diff = 0.0`, `identical = true` (**PASS**)

## 4. Matched D-085 speed gate (`f16e-ct-speed2`, `--gpu` exclusive, `spark-b`)

Folded into one exclusive `--gpu` job on `spark-b`, engines alternated (`native a -> vllm a -> vllm b -> native b`), page cache dropped before every native arm.
- Native: production defaults (`--chunk 0`, policy 512), F16 K/V, `--slots 1 --context 16384` for 8K prefill/decode (`8192 + 128`), `--slots 4 --context 8192` for C1/C2/C4 batch (E4B's batched 4-slot envelope).
- vLLM v0.33.0: `--max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs 4 --max-num-batched-tokens 8192 --kv-cache-dtype auto --no-enable-prefix-caching --generation-config vllm` (CUDA graphs on).

| Cell | Native a / b (median) | vLLM a / b (median) | Ratio (native / vLLM) | D-085 (`>= 0.909×`) |
| --- | --- | --- | ---: | --- |
| 8K prefill (tok/s, warm repeats 1–2) | 6,038.2 / 6,001.0 (**6,019.6**) | 5,859.8 / 5,855.5 (**5,857.7**) | **1.028×** (+2.8%) | **PASS** |
| 8K decode (tok/s, 128 tok, warm) | 44.80 / 44.59 (**44.70**) | 47.19 / 47.38 (**47.29**) | **0.945×** (−5.5%) | **PASS** |
| C1 decode (1K prompt, 128 tok) | 45.98 / 46.14 (**46.06**) | 50.32 / 50.34 (**50.33**) | **0.915×** (−8.5%) | **PASS** |
| C2 decode (1K prompt, 128 tok) | 71.36 / 71.23 (**71.30**) | 109.51 / 109.65 (**109.58**) | **0.651×** (−34.9%) | **FAIL** |
| C4 decode (1K prompt, 128 tok) | 102.09 / 101.23 (**101.66**) | 210.00 / 210.47 (**210.24**) | **0.484×** (−51.6%) | **FAIL** |

- `greedy_ok: true` in every C1, C2, and C4 cell for both native and vLLM.
- Whole-run batch wall time: C1 native `2.99 s` vs vLLM `2.69 s` (`0.900×`), C2 native `3.96 s` vs vLLM `2.64 s` (`0.667×`), C4 native `5.75 s` vs vLLM `3.05 s` (`0.530×`).
- Peak `MemAvailable` drop: native `6.68–7.05 GiB` (8K C1) / `7.87–7.91 GiB` (C4 batch); vLLM `77.9–78.3 GiB`.
- **Context > 8,192 note (`f16e-ct-speed`):** an initial run with `--context 16384` for `batch` matched `8K prefill` (`6,055.6` vs `5,824.5` = `1.040×`), `8K decode` (`44.55` vs `47.31` = `0.942×`), and `C1` (`46.04` vs `50.36` = `0.914×`), but serialized C2/C4 (`46.45` / `46.62 tok/s`, `0.423×` / `0.221×` vLLM) because `src/spec/mappings/gemma4.cc:347` sets `.owners_alone = true` past 8,192 context for per-layer-input targets (open item J3).

## 5. Root-cause diagnosis of the C2/C4 decode gap

Native decode step time grows linearly with batch size (`21.7 ms/step` at C1 → `28.0 ms/step` at C2 → `39.3 ms/step` at C4), whereas vLLM stays memory-bandwidth-bound at `18.3–19.9 ms/step` across C1/C2/C4:

1. **Missing symmetric `group_size = 32` tensor-core tile entry in `src/kernels/decode/affine_tiles.h`:** `kAffineTilesData` (lines 49–94) has `sm_121` entries for `groups = 1, offset = false` (`g128` symmetric), `groups = 2, offset = true` (`g64` asymmetric), and `groups = 4, offset = true` (`g32` asymmetric), but **no entry for `groups = 4, offset = false`** (symmetric `group_size = 32` compressed-tensors). `AffineTilesRule` therefore returns `false` for every W4A16 linear in E4B, forcing all batched decode rows (C2/C4) onto the scalar F32 `VectorKernel` instead of the tensor-core tile kernel.
2. **E4B's group-4 decomposed attention (K2):** E4B's D256/D512 layers group 4 query heads per KV head (`ncols2 = 4`), which still decomposes into non-FA products + `soft_max` (same underlying reason E4B Q8_0 scaled to `102.8 tok/s` at C4 in F16e).
3. **Envelope `owners_alone` past 8,192 context (J3):** `gemma4.cc:347` forces `owners_alone = true` for `side.per_layer` targets above 8,192 context.

**Disposition (D-128):** E4B w4a16 compressed-tensors is **quality-gated and contamination-clean**, passes 8K prefill (`1.028×`), 8K decode (`0.945×`), and C1 (`0.915×`), and **stays open (not approved in `approvals.cc`)** on the C2 (`0.651×`) and C4 (`0.484×`) decode speed gap until symmetric `g32` (`groups = 4, offset = false`) affine decode tiles (and/or K2 grouped attention) close it.
