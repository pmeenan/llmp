<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gemma 4 12B family bring-up (M3.5 slice G4-12, 2026-11-22)

Mapping, native import, unit tests, greedy coherence, pre-registered teacher-forced
Q-gate, and speed bring-up for the **Gemma 4 12B** family on `spark-b` (`spark-56f5`),
built through the shared `gemma4` component mapping (D-107).

## 1. Checkpoint inspection and mapping changes

Archived checkpoints inspected under `/mnt/llm/checkpoints/hf/`:

- **GGUF (`unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606`,
  `google/gemma-4-12B-it-qat-q4_0-gguf@29d097773436b69ff9feafd636ab4cf873786537`):**
  `general.architecture = "gemma4"`, 48 layers (`lllllg` x 8), `embedding_length = 3840`,
  `feed_forward_length = 15360`, 16 query heads, 8 sliding KV heads (`head_dim = 256`,
  `sliding_window = 1024`), 1 global KV head (`head_dim = 512`, `kv_tie = true`),
  `shared_kv_layers = 0`, `embedding_length_per_layer_input = 0`, `final_logit_softcapping = 30.0`,
  `rope_freqs.weight` `[256]`. Already covered directly by `src/spec/mappings/gemma4.cc`.
- **MTP assistant drafter (`mtp-gemma-4-12b-it.gguf`):**
  `general.architecture = "gemma4-assistant"`, 4 layers (`lllg`), `embedding_length = 1024`,
  `embedding_length_out = 3840`, `head_count = 16`, `head_count_kv = [8, 8, 8, 1]`,
  `shared_kv_layers = 4`, `nextn_predict_layers = 4`. Already covered by `Gemma4AssistantMapping()`.
- **Safetensors (`google/gemma-4-12B-it@707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`,
  `google/gemma-4-12B-it-qat-w4a16-ct@1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee`):**
  Declare top-level `model_type: "gemma4_unified"` and `text_config.model_type: "gemma4_unified_text"`
  (instead of `"gemma4"` / `"gemma4_text"`), store language weights under `model.language_model.*`,
  and carry unified patch-embed vision tensors under `model.vision_embedder.*`.
- **Vision mmproj (`mmproj-BF16.gguf`):**
  `clip.vision.projector_type = "gemma4uv"`, `clip.audio.projector_type = "gemma4ua"`,
  `block_count = 0` (11 patch-embed/norm/projection tensors; distinct from 26B/31B's SigLIP
  `gemma4v` vision tower; left for dedicated unified-vision work).

Changes in [`src/spec/mappings/gemma4.cc`](../../../src/spec/mappings/gemma4.cc):

- Added `"gemma4_unified"` and `"gemma4_unified_text"` native source aliases and dialects
  (`safetensors`, `mlx`, `exl3`) to the single canonical `gemma4` mapping, with a dialect-specific
  `Require("text_model_type", "gemma4_unified_text", true)` so both `gemma4` and `gemma4_unified`
  remain fail-closed on mismatched `text_config.model_type`.
- Added `"model.vision_embedder."` to `kGemma4IgnoredPrefixes` (8 entries total, within
  `source_mapping.cc`'s 8-prefix bound).

## 2. Unit tests and local checks

- `tests/unit/spec_test.cc`: extended `Gemma4AndQwen38UseOneCanonicalMappingWithMoveStableDialects`
  to verify `FindMapping` and move-stable dialect validation for `gemma4_unified` and
  `gemma4_unified_text` across `safetensors`, `mlx`, and `exl3`.
- `tests/unit/import_normalize_test.cc`: added
  `ImportNormalizeSafetensorsTest.Gemma4Unified12BConfigAndVisionEmbedderNormalize` covering
  `gemma4_unified` / `gemma4_unified_text`, `model.language_model.*`, `model.vision_embedder.*`
  exclusion, `kv_tie = true`, dense FFN, and fail-closed `text_config.model_type` mismatch checks.
- `spark-b` (`g412-utest-imp4`): `ctest --preset spark-native -R "^unit\.(SpecTest|MappingTest|ImportNormalize)" -LE models` — **129/129 passed** (1.78 s).
- Local: `python3 tools/llmp_boundaries.py` — **923 files, 0 problem(s)**;
  SDK `clang-format --dry-run --Werror` on all modified files — **clean**.

## 3. Native imports (`spark-b`, jobs `g412-import` & `g412-import2`)

Store: `$HOME/.local/share/llmp/m35-g4-12/store`.

| Checkpoint | Format | Published artifact ID |
| --- | --- | --- |
| `unsloth/gemma-4-12b-it-GGUF@fc034cff/gemma-4-12b-it-Q8_0.gguf` | GGUF Q8_0 | `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193` |
| `unsloth/gemma-4-12b-it-GGUF@fc034cff/gemma-4-12b-it-Q4_K_M.gguf` | GGUF Q4_K_M | `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea` |
| `google/gemma-4-12B-it-qat-q4_0-gguf@29d09777/gemma-4-12b-it-qat-q4_0.gguf` | GGUF QAT Q4_0 | `15707aa01fcbdfb42644f542c196544811328aa891be3961992abcf5418326df` |
| `unsloth/gemma-4-12b-it-GGUF@fc034cff/mtp-gemma-4-12b-it.gguf` (`--target` Q8_0) | GGUF MTP drafter | `3d28d6bb23174abea742d07b5104c045e9d88b6b1f4bf720be60168d67c4ffc9` |
| `google/gemma-4-12B-it-qat-w4a16-ct@1d2c2d7f` | Safetensors compressed-tensors w4a16 | `544315e076f215dddbcb50fc04cf705c2fd24a321cb1d2259978330410ac7a6d` |
| `google/gemma-4-12B-it@707f0a3b` | Safetensors BF16 | `517722f653afcf3baa672b8468f4fb0dfaa9c6eefee9de2b240a7f05649949f6` |

## 4. Pre-registered quality gate & greedy coherence (`spark-b`, jobs `g412-ref-rest` & `g412-native-q2`)

- Pre-registration: [`prereg.json`](prereg.json) (written before any reference or native run).
- Reference: `llmp-llamacpp-reference:20261107-v090` (`llama.cpp v0.9.0 cd959bae`, b12110),
  short phase (1,024 Gemma 4 corpus IDs, 1,023 scored targets).
- `llama.cpp v0.9.0` 5-geometry self-variance on `gemma-4-12b-it-Q8_0.gguf` (20 ordered pairs):
  worst mean |ΔNLL| `0.89008`, worst hard mismatches `181`, worst |ΔPPL| `28.8188%`.
- Derived bounds ([`bounds-short.json`](bounds-short.json), SHA-256
  `8e30b74d7df34c94c5846f9209769b7dcd253798316974905167a4cf516613c4`, written before any native run):
  `max_mean_abs_nll_diff = 1.113`, `max_hard_mismatches = 543`, `max_abs_ppl_delta_pct = 57.6376%`.
- Native runtime binary SHA-256: `9da33ee926a44372c245351d95a0c7261b6f960aee6cd9e74d6c8aecf51f0754`.

| Candidate | Reference geometry | Verdict | Mean \|ΔNLL\| | Hard mismatches | Near-tie | ΔPPL (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Q8_0 native (512-row) | `llama.cpp` 512 FA on | **PASS** | 0.58383 | 128 | 29 | +5.3222% |
| Q8_0 native (512-row) | `llama.cpp` b8 FA on | **PASS** | 0.72263 | 139 | 27 | +11.7539% |
| Q8_0 native (512-row) | `llama.cpp` b64 FA on | **PASS** | 0.73450 | 133 | 29 | +21.3643% |
| Q8_0 native (512-row) | `llama.cpp` b2048 FA on | **PASS** | 0.66083 | 133 | 28 | +5.5628% |
| Q8_0 native (512-row) | `llama.cpp` 512 FA off | **PASS** | 0.62190 | 113 | 29 | -5.7868% |
| Q4_K_M native (512-row) | `llama.cpp` 512 FA on | **PASS** | 0.50307 | 90 | 36 | +4.8841% |

Every native comparison falls well inside even `llama.cpp`'s own raw self-variance.

- **Greedy coherence (`temperature = 0`, `max_tokens = 64`):**
  Both Q8_0 (ready in 2.0 s) and Q4_K_M (ready in 3.6 s) returned the exact same coherent 55-token
  reply (`finish_reason: "stop"`):
  > "The Pythagorean theorem states that in a right-angled triangle, the square of the hypotenuse is equal to the sum of the squares of the other two sides. This relationship is expressed by the mathematical formula $a^2 + b^2 = c^2$."

## 5. Speed gate (`spark-b`, job `g412-speed`, exclusive `--gpu`)

Folded single-job timing of `gemma-4-12b-it-Q4_K_M.gguf` (`llmp-runtime` with default dense Gemma 4
policy, `--slots 4 --context 10240 --chunk 0`, vs `llama-server` from
`llmp-llamacpp-reference:20261107-v090`, `-ngl 999 -fa on -c 40960 -np 4 -ctk f16 -ctv f16`),
using `docs/experiments/m35-qwen38-27b/bench.py` on the Gemma 4 corpus IDs:

| Metric | Native `llmp-runtime` | `llama-server v0.9.0` | Native / llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill (rep 0 / rep 1 warm) | 1,692.4 / **1,936.1 tok/s** | 2,056.9 / **1,957.6 tok/s** | 0.989x (warm) / 0.904x (mean) |
| 8K decode (128 tok, rep 0 / rep 1) | 71.81 / 47.62 tok/s | 26.24 tok/s (rep 0) | 1.81x–2.74x |
| C1 decode (1,024 prompt, 128 tok) | **50.59 tok/s** (3.007 s wall) | **27.34 tok/s** (5.381 s wall) | **1.850x** (wall 1.790x) |
| C2 decode (1,024 prompt, 128 tok) | **70.62 tok/s** (4.610 s wall) | **44.67 tok/s** (6.852 s wall) | **1.581x** (wall 1.486x) |
| C4 decode (1,024 prompt, 128 tok) | **79.22 tok/s** (8.485 s wall) | **79.75 tok/s** (9.134 s wall) | **0.993x** (wall **1.077x**) |

Notes:
- Peak node memory drop: native 26.24–26.74 GiB (`--slots 4 --context 10240`), `llama-server`
  12.78–19.26 GiB.
- At C2/C4 on raw unformatted corpus prompts, both native and `llama-server` part from their solo
  greedy trajectories (`greedy_ok: false` on both engines, consistent with Gemma 4's raw-corpus
  sensitivity; solo agreement is not an invariant).
- `llama-server` repeat 1 of 8K speed hit a negative wall-difference decode (`-5.85 tok/s`) from
  prefill wall jitter between the 1-token and 128-token requests; repeat 0 (`26.24 tok/s`) is
  reported above.

## 6. Open items (remaining for full G4-12 closeout)

- Full Q-gate against `transformers` BF16 truth (for BF16 safetensors, w4a16-ct, Q6_K, QAT Q4_0, and
  Gemma 4 turn-format quality).
- Depth phase (9,216 IDs) Q-gate and 4-slot cross-request contamination check.
- Unified vision embedder (`mmproj-BF16.gguf` `gemma4uv` / `model.vision_embedder.*`) mapping and
  runtime support.
- MTP assistant drafter (`mtp-gemma-4-12b-it.gguf`, already imported and composed with Q8_0 as
  `3d28d6bb...`) throughput/acceptance gate through P2d.

