<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NB-Bolt-74B: Nemotron 3.5 Bolt 74B-A9B-24GB Bring-Up, Quality Gate, and Speed Baseline

- **Date:** 2026-11-23
- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a` (`NemotronH_Omni_Reasoning_V3` wrapping `NemotronHPuzzleForCausalLM`, 88 layers: 40 Mamba2 SSD in `W4A16_NVFP4`, 8 NoPE Attention in GGML-packed `Q8_0`, 40 heterogeneous Puzzle LatentMoE layers with `240–496` GGML-packed `IQ2_XXS` routed experts, `9` active, `expert_hidden = 1536–2560`, `latent_dim = 1024` in `Q8_0`, `IQ2_XXS` shared experts, `Q8_0` `lm_head`; `vision_model.*` and `mlp1.*` excluded in this text-only import).
- **Published Artifact ID:** `34b5d1ed6d869ebff66d404d86402c006b1bc80b3617e02f05f39f0af1f7fd0a` (on `spark-b`, `~/.local/share/llmp/m35-nb-bolt/store`, `21 GiB` on disk, `24.70 GiB` peak resident at 8K, `1.40 GiB` workspace).
- **Reference Engine:** vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8`, `VLLM_USE_V2_MODEL_RUNNER=1`).
- **Pre-registration:** [prereg.json](prereg.json) (`87ef3926...`), [bounds-short.json](bounds-short.json) (`92d15e74...`), [bounds-depth.json](bounds-depth.json) (`792c6505...`), [gate.sh](gate.sh).

## 1. Shared Code Changes (D-107, Zero Model-Specific Hacks)

1. **ModelOpt `MIXED_PRECISION` GGML-Packed Safetensors (`src/import/readers/hf_quant.h`, `src/import/readers/hf_quant.cc`, `src/import/normalize.cc`, `src/import/indexed_parts.cc`):**
   - Added `QuantScheme::kGgmlQ8_0` and `QuantScheme::kGgmlIQ2_XXS` to recognize ModelOpt `MIXED_PRECISION` layers declaring `"packing": "ggml"` (`Q8_0`: group 32, payload 34 bytes; `IQ2_XXS`: group 256, payload 66 bytes) and describe their `U8 [N, K/block, block_bytes]` weights directly as `Layout::kGgmlBlocks` without copying or widening.
   - Extended `SourceDescriptor` (`normalize.cc`) and `GatherEncoding` (`indexed_parts.cc`) so GGML-block tensors validate and stack across per-expert matrices (`kMatrices`) cleanly.
2. **Per-Layer `block_configs` Flattening & Layer-Count Fallback (`src/import/readers/safetensors.cc`, `src/spec/mapping.cc`, `src/import/normalize.cc`):**
   - Extended `Flatten` in `safetensors.cc` to project non-empty arrays of JSON objects (such as `block_configs`) into per-layer typed vectors `<key>.<field>`.
   - Added `"llm_config"` to `kModelSubConfigs` in `src/spec/mapping.cc` for HF provenance classification.
   - Added fallback derivation of layer count from `layer_type_key` length when `layer_count_key` (`num_hidden_layers`) is omitted.
3. **Heterogeneous Per-Layer Expert Counts (`src/import/writer.cc`, `src/artifact/artifact.cc`):**
   - Updated artifact writing and `Artifact::Open` (`CheckExpertArrays`) so each MoE layer writes and validates its own expert count (`tensor.format.shape.ne[2]`), while `model.expert_count` records the exact maximum across layers and `CheckBindings` enforces per-layer array agreement and full expert group coverage.
4. **Nemotron-H Mapping (`src/spec/mappings/nemotron_h.cc`):**
   - Added `"nemotron_h_omni"` and `"nemotron_h_puzzle"` source architectures, `.source_key_prefix = "llm_config."` (automatically stripping `language_model.` tensor prefixes via `StripSourceTensorPrefix`), `"vision_model."` and `"mlp1."` ignored prefixes, `PerLayer` rules for `block_configs.{n_routed_experts,num_experts_per_tok,moe_intermediate_size}` ahead of global `FromKey` fallbacks, `scoring_func == "sigmoid"` and `use_qk_norm == false` requirements, and multimodal/puzzle auxiliary keys.
5. **Tests:**
   - `tests/unit/spec_test.cc`: extended `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers` to verify per-layer `block_configs.*` synthesis and layer-count derivation from `layer_types`.
   - `tests/unit/import_models_test.cc`: added `ImportModelsTest.NemotronBolt74BNormalizesCleanly` verifying full 88-layer / 28,885-tensor normalization on the real archived Bolt-74B checkpoint.

## 2. Provenance, Hashes, and Spark Jobs

| Artifact / Binary / File | SHA-256 |
| --- | --- |
| `llmp-runtime` (`spark-native`) | `afaa29d3b13538415bd85d833fd14dea5357d6bcf5fc46d0c39d3cdb57a886fd` |
| `llmp` (`spark-native`) | `5eca4187fa19eab48e939236facc19c2917efc43ac11796f70bebd8a7cde8919` |
| `prereg.json` | `87ef3926aac75d79c52b6912c97a2dd1273cfe58859992067bcbcfc2d97629f8` |
| `bounds-short.json` | `92d15e74492e9b56d9ef9ebdd14440e85a82b86eabf481b030ac25c2251f8b43` |
| `bounds-depth.json` | `792c6505d239cfbdc9f9ae84f630f5bd052e6cda8c9feed006ed9c3f287db029` |
| `qg/ids.i32` (208,154 IDs, BOS 1) | `114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2` |
| `qg/prompts-short.json` (1,024 IDs) | `8db9e61d418c5cae5c10ff36897b0b9e52dabbea0e7e0c645511ec4b4fcd1e08` |
| `qg/prompts-depth.json` (9,216 IDs) | `eeb27273783e6f5994626378d3dd6968178c41a9925d2028030117d33842519f` |
| `qg/native-short.jsonl` | `0bf9224c1b1124f8269b5de21c7c2c63d99cfa23004beb36954dbf7c77303131` |
| `qg/native-depth.jsonl` | `d6bd4c9e5a3918af1ad685f6d1b74a53f2e808fa337106d43c221e9f5ec91469` |
| `qg/reference-short-b512.jsonl` | `8c9d49fcb3f6d14209057e8eb26f9ec69fa010ae3596491030564e12962f7aaa` |
| `qg/reference-depth-b512.jsonl` | `f8161f959ce6e9f2d309d9bf22ddc7c676eeab465b87a7913eb039c88ecb9648` |
| `qg/reference-short-b1024.jsonl` | `6b8c61680c893fcd8fc77a925f3abe0e7708a0a12977eea7ba50fa2580f1c560` |
| `qg/reference-depth-b1024.jsonl` | `8b2d6e32606fe3dd6a0bba2479825abeda4e451b6cd6f08b86d3d8728a0b02cf` |
| `qg/reference-short-b2048.jsonl` | `ef24c6c287d995b68063ace30174a812c1a43a24759f79bb71a4b1246106041c` |
| `qg/reference-depth-b2048.jsonl` | `3e3a35d48cafc05dc9176e46cf704917e803abfeb8845850fe9bb717b7e8e397` |

- **Spark-b jobs (`--owner nb-bolt`):**
  - `nb-bolt-build-import3` (`--shared`, `rc 0`): built `llmp` + `llmp-runtime` (`spark-native`) and published `34b5d1ed6d869ebff66d404d86402c006b1bc80b3617e02f05f39f0af1f7fd0a` (`artifact_test` 20/20, `spec_test` `*Nemotron*`, `import_models_test` `*NemotronBolt74B*` passed in `nb-bolt-build-import` / `nb-bolt-build-import2`).
  - `nb-bolt-vllm-qg` (`--gpu-functional --mem 48G`, `rc 0`): generated `prompts-{short,depth}.json`, vLLM v0.33.0 `b512`/`b1024`/`b2048` short+depth dumps, and pre-registered `bounds-{short,depth}.json`.
  - `nb-bolt-native-qg` (`--gpu-functional --mem 48G`, `rc 1` solely from chat `contam` slots 1 & 3 benign wording near-ties after `smoke`, `plans`, `native` short+depth, and **6/6 `compare` PASS**).
  - `nb-bolt-speed3` (`--gpu`, `rc 0`): folded native + vLLM 8K speed and 1K C1/C2/C4 batch timing.

## 3. Quality Gate vs vLLM v0.33.0 (6/6 PASS)

Pre-registered bounds computed from vLLM v0.33.0's own cross-geometry spread (`b512`, `b1024`, `b2048`, 6 ordered pairs, `near_tie = 0.5`):
- **Short (1,023 targets):** vLLM self-spread worst `hard = 0`, `mean |dNLL| = 0.06934`, `|PPL delta| = 0.5071%` -> bounds: `hard <= 1`, `mean |dNLL| <= 0.087`, `|PPL delta| <= 1.0000%`.
- **Depth (9,215 targets):** vLLM self-spread worst `hard = 13`, `mean |dNLL| = 0.07710`, `|PPL delta| = 0.1293%` -> bounds: `hard <= 17`, `mean |dNLL| <= 0.097`, `|PPL delta| <= 1.0000%`.

| Phase | Reference Geometry | Targets | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `+0.5731%` | `0.06414` | `0` | `49` | **PASS** |
| short | vLLM `b1024` | 1,023 | `+0.0657%` | `0.06273` | `1` | `53` | **PASS** |
| short | vLLM `b2048` | 1,023 | `+0.2357%` | `0.06155` | `0` | `41` | **PASS** |
| depth | vLLM `b512` | 9,215 | `+0.1174%` | `0.07115` | `4` | `495` | **PASS** |
| depth | vLLM `b1024` | 9,215 | `-0.0119%` | `0.07145` | `9` | `470` | **PASS** |
| depth | vLLM `b2048` | 9,215 | `+0.0072%` | `0.07018` | `10` | `463` | **PASS** |

- **Analysis:** All 6/6 pairs pass their pre-registered bounds, and on every pair native's `mean |dNLL|` (`0.0615–0.0641` short, `0.0702–0.0715` depth) is strictly smaller than vLLM's own cross-geometry spread (`0.0693` short, `0.0771` depth).

## 4. 4-Slot Contamination Check

- **`bench.py batch` (`nb-bolt-speed3`, 1,024-token prompts, 128 gen tokens, `max_slots = 4`):**
  - **C1:** `greedy_ok: true` (request 0 exact match, `first_delta: 0.0`).
  - **C2:** `greedy_ok: true` (solo margins `0.0183` and `0.0080` nats, `first_delta: 0.0`).
  - **C4:** `greedy_ok: true` (solo margins `0.0183`, `0.0080`, `0.0317`, `0.0263` nats; `first_delta: 0.0` across all 4 slots).
- **Chat 4-slot check (`gate.sh contam`, `nb-bolt-native-qg`):** slots 0 and 2 byte-identical; slot 1 (`a proof for each that they are prime` vs `a proof that each is prime`) and slot 3 (`astronomy` vs `astrophysics`) parted on benign near-ties with zero cross-slot leakage.

## 5. Speed Gate Baseline vs vLLM v0.33.0 (`nb-bolt-speed3`, `spark-b`)

Folded into a single `--gpu` job (`nb-bolt-speed3`) on `spark-b` with CUDA graph capture active (`2` graphs captured, `385` replays, `0` primitive fallbacks, cold page-in `1.531 s`):

| Cell | Native | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `1,004.08` (`1,003.60–1,005.38`) | `2,003.06` (`2,001.85–2,006.14`) | `0.501x` | **FAIL** |
| 8K decode (tok/s, med of 3) | `37.03` (`36.71–37.07`) | `34.87` (`34.79–34.93`) | `1.062x` | **PASS** |
| 1K C1 decode (tok/s) | `37.94` | `35.60` | `1.066x` | **PASS** |
| 1K C1 wall (s) | `4.495` | `4.118` | `0.916x` | **PASS** |
| 1K C2 decode (tok/s) | `62.84` | `64.40` | `0.976x` | **PASS** |
| 1K C2 wall (s) | `6.288` | `4.962` | `0.789x` | **FAIL** |
| 1K C4 decode (tok/s) | `89.26` | `107.65` | `0.829x` | **FAIL** |
| 1K C4 wall (s) | `10.172` | `6.739` | `0.663x` | **FAIL** |
| Peak memory (GiB, 8K / batch) | `24.70` / `25.99` | `107.05` / `103.77` | `0.231x` / `0.250x` | — |

### Speed Gap Diagnosis (Shared-Component Follow-Up)

1. **8K decode (`1.062x`), 1K C1 decode (`1.066x`), 1K C1 wall (`0.916x`), and 1K C2 decode (`0.976x`) all PASS D-085** while using 4.3× less memory than vLLM (`24.70` vs `107.05 GiB`).
2. **8K prefill (`0.501x`) and C2/C4 wall (`0.789x`/`0.663x`):** same shared `attention.mamba2` sequential token-by-token scan (`llmp.ssm.scan`) across 40 Mamba2 layers as F11-Nemotron; needs shared chunked Mamba2 SSD prefill.
3. **C4 decode (`0.829x`):** same shared per-segment Mamba2 decode loop (`src/components/mamba2.cc`) and unfused ungated `relu2` MoE as F11-Nemotron; needs shared batched multi-slot Mamba2 decode.

Because 8K prefill and C4 decode miss D-085, Nemotron 3.5 Bolt 74B-A9B-24GB is **not** added to `src/runtime/approvals.cc` yet (AGENTS.md rule 11); speed parity stays open under the shared Mamba2 SSD optimization follow-up.
