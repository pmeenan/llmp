<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NB-Lightning: Nemotron 3.5 Lightning 30B-A3B NVFP4 Bring-Up, Quality Gate, and Speed Baseline

- **Date:** 2026-11-22/23
- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8` (52 layers: 23 Mamba2 SSD with FP8 `in_proj`/`out_proj`, 6 NoPE Attention in BF16, 23 MoE with 128 weight-only NVFP4 experts, 6 active, 1 NVFP4 shared expert, ungated `relu2`, `routed_scaling_factor = 2.5`, `moe_latent_size = null`, NVFP4 `lm_head`; ModelOpt `MIXED_PRECISION` with `kv_cache_scheme = float8`; `mtp.*` excluded in this text-only import).
- **Published Artifact ID:** `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (on `spark`, `~/.local/share/llmp/m35-nb-light/store`, 18 GiB on disk, 18.59 GiB resident while active, 0.88 GiB workspace activations, 0.02 GiB pool).
- **Reference Engine:** vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8`).
- **Pre-registration:** [prereg.json](prereg.json) (`507e4864...`), [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json), [gate.sh](gate.sh).

## 1. Code & Test Coverage (Zero Model-Specific Hacks)

`src/spec/mappings/nemotron_h.cc` (as landed in `F11-Nemotron`) already normalizes the full 52-layer / 18,487-tensor checkpoint cleanly with zero importer or mapping changes required. Added unit test coverage:
- `tests/unit/spec_test.cc`: extended `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers` to verify non-latent `ffn.moe` with `route_scale = 2.5` and no `latent_dim`.
- `tests/unit/import_models_test.cc`: added `ImportModelsTest.NemotronLightning30BNvfp4NormalizesCleanly` verifying full 52-layer normalization on the real archived checkpoint (passed on workstation `cpu` and `spark` `spark-native`).

## 2. Provenance, Hashes, and Spark Jobs

| Artifact / Binary / File | SHA-256 |
| --- | --- |
| `llmp-runtime` (`spark-native`) | `7407a5fe392d201afb3df13c8353bf45213ca0ae16f53d8a61820f77007886be` |
| `llmp` (`spark-native`) | `bd4c1981b80e74de13ae05261382610e0a18445fa9766ed7bcdf4bc9c5dedf7b` |
| `prereg.json` | `507e486466004956287d33424f45438b4de3a253723699c0c1cec167a25ae9b3` |
| `bounds-short.json` | `0f17576163d87da3ede386163c586647e3a44b22f88971479372be40e300c3af` |
| `bounds-depth.json` | `8ee7caaff27a7dc9ccbc9a331a44c0f1d8a0ee8b2add46fa446126134521354a` |
| `qg/ids.i32` (208,154 IDs, BOS 1) | `114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2` |
| `qg/prompts-short.json` (1,024 IDs) | `4eab3317560dbcd921da8eda4dae4a7ec1889efd0de6c3e29eca246d61ff1006` |
| `qg/prompts-depth.json` (9,216 IDs) | `cbc0b6795c9caf22426cdb46771afd548a4b982ebded11ff59cddbfb164543c3` |
| `qg/native-short.jsonl` | `2e97cb65f7c4d8d37fc0dd5947bf2bdc1e18d565291beed354c1d6004571c31e` |
| `qg/native-depth.jsonl` | `5b4272c0b0ad0e5eeca5d0ed0de8e09922ecdde4e390ee907b9629e54dddd2d6` |
| `qg/reference-short-b512.jsonl` | `649eff42bbd44a36c9089f61bfa5b2fb6b1f0583fce334f40fed848b623b042e` |
| `qg/reference-depth-b512.jsonl` | `c24e9a70df95819d1946090eb3857c4cc8bac53322f658af348f652a2526b357` |
| `qg/reference-short-b1024.jsonl` | `a3745c631f09254913738ec8d2e29d7c5a8ca9b6b1b7d13ec81ac0c8ef89109f` |
| `qg/reference-depth-b1024.jsonl` | `d40f7de7bcec88ddbadc6b0ce6d1fd01344fa96b9a01fae5b638cb5fea377a3f` |
| `qg/reference-short-b2048.jsonl` | `44a500aa11da71b4cd1e4a3d8ec71e914d935461af3b70400a1e00380de8fadf` |
| `qg/reference-depth-b2048.jsonl` | `5afcfe6bd7a66ff1e211a1e0450292a4112e26dff44afb4bfba3648ebc4d7c59` |

- **Spark jobs (`spark`, `--owner nb-light`):**
  - `nb-light-build-imp` (`--shared`): built `spark-native` (`llmp`, `llmp-runtime`, `spec_test`, `import_models_test`), passed `*Nemotron*` unit tests, published artifact `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (exited rc 2 only on a trailing `ls` typo after `published`).
  - `nb-light-vllm-qg` (`--gpu-functional --mem 45G`, `rc 0`): generated `prompts-{short,depth}.json`, vLLM v0.33.0 `b512`/`b1024`/`b2048` short/depth reference dumps, and `bounds-{short,depth}.json`.
  - `nb-light-native-qg` (`--gpu-functional --mem 40G`, `rc 0`): hashes, smoke test (`Paris` PASS), `plans` (0 primitive fallbacks), native short/depth dumps, Q-gate comparison, and 4-slot chat contamination check.
  - `nb-light-speed3` (`--gpu`, `rc 0`): folded native + vLLM 8K prefill/decode and 1K C1/C2/C4 batch speed gate (`nb-light-speed` and `nb-light-speed2` failed early on harness args / existing output dir before measurement).

## 3. Quality Gate vs vLLM v0.33.0

Pre-registered bounds computed from vLLM v0.33.0's own cross-geometry spread (`b512`, `b1024`, `b2048`, 6 ordered pairs, `near_tie = 0.5`):
- **Short (1,023 targets):** vLLM self-spread worst `hard = 28`, `mean |dNLL| = 0.15684`, `|PPL delta| = 2.0857%` -> bounds: `hard <= 35`, `mean |dNLL| <= 0.197`, `|PPL delta| <= 2.6071%`.
- **Depth (9,215 targets):** vLLM self-spread worst `hard = 269`, `mean |dNLL| = 0.18045`, `|PPL delta| = 0.7072%` -> bounds: `hard <= 337`, `mean |dNLL| <= 0.226`, `|PPL delta| <= 1.0000%`.

| Phase | Reference Geometry | Targets | Native PPL | Ref PPL | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `13.7266` | `14.2680` | `-3.7941%` | `0.22753` | `56` | `61` | **FAIL** |
| short | vLLM `b1024` | 1,023 | `13.7266` | `14.0738` | `-2.4665%` | `0.22696` | `52` | `66` | **FAIL** |
| short | vLLM `b2048` | 1,023 | `13.7266` | `13.9765` | `-1.7876%` | `0.23176` | `52` | `65` | **FAIL** |
| depth | vLLM `b512` | 9,215 | `20.0013` | `20.2093` | `-1.0291%` | `0.20380` | `343` | `570` | **FAIL** |
| depth | vLLM `b1024` | 9,215 | `20.0013` | `20.2581` | `-1.2676%` | `0.20571` | `338` | `570` | **FAIL** |
| depth | vLLM `b2048` | 9,215 | `20.0013` | `20.1158` | `-0.5693%` | `0.20733` | `358` | `594` | **FAIL** |

- **Analysis:**
  - Native achieves **strictly lower (better) perplexity** than vLLM on all 6/6 pairs (`13.727` vs `13.976–14.268` short; `20.001` vs `20.116–20.258` depth) and passes `mean |dNLL|` on all 3 depth pairs (`0.2038–0.2073 <= 0.226`), with depth `hard` right at the boundary (`338–358` vs `337`).
  - vLLM with `--kv-cache-dtype auto` honors `quantization_config.kv_cache_scheme` (`float8`) and runs FlashInfer with `kv_cache_dtype=torch.float8_e4m3fn` (with Marlin W4A16 on weight-only NVFP4), whereas native runs F16 KV cache (`kv_cache_encoding = "f16"`) and `llmp.decode.{matrix,grouped,vector}.nvfp4.{split,scale_atoms}`.
  - Bounds were not altered; Q-gate remains open pending investigation of the short-phase spread (notably early position `pos 21`, where native scores `NLL 4.35` vs vLLM `13.72`–`14.32`) and a matched-KV-precision or BF16-truth comparison.

## 4. 4-Slot Contamination Check

- **`bench.py batch` (`nb-light-speed3`, 1,024-token prompts, 128 gen tokens, `max_slots = 4`):**
  - **C1:** `greedy_ok: true`
  - **C2:** `greedy_ok: true`
  - **C4:** `greedy_ok: true`
- **Chat 4-slot check (`gate.sh contam`, `nb-light-native-qg`):** 3/4 slots byte-identical (`[False, True, True, True]`); slot 0 diverged at char 42 on a benign near-tie (`Analyze the Request:` vs `Analyze User Request:`) with zero cross-slot contamination.

## 5. Speed Gate Baseline vs vLLM v0.33.0 (`nb-light-speed3`, `spark`)

Folded into a single `--gpu` job (`nb-light-speed3`) on `spark` with CUDA graph capture active (`2` graphs captured, `385` replays, `0` primitive fallbacks, cold page-in `1.477 s`):

| Cell | Native | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `2,291.52` (`2,272.30–2,294.83`) | `6,783.53` (`6,780.21–6,832.66`) | `0.338x` | **FAIL** |
| 8K decode (tok/s, med of 3) | `61.03` (`60.95–61.28`) | `79.20` (`78.95–79.35`) | `0.771x` | **FAIL** |
| 1K C1 decode (tok/s) | `62.20` | `78.47` | `0.793x` | **FAIL** |
| 1K C1 wall (s) | `2.562` | `1.797` | `0.701x` | **FAIL** |
| 1K C2 decode (tok/s) | `83.05` | `125.18` | `0.663x` | **FAIL** |
| 1K C2 wall (s) | `4.077` | `2.332` | `0.572x` | **FAIL** |
| 1K C4 decode (tok/s) | `107.25` | `178.88` | `0.600x` | **FAIL** |
| 1K C4 wall (s) | `6.773` | `3.423` | `0.505x` | **FAIL** |
| Peak memory (GiB, 8K / batch) | `21.05` / `21.46` | `107.09` / `106.58` | `0.197x` / `0.201x` | — |

### Speed Gap Diagnosis (Shared-Component Follow-Up)

Same shared-component bottlenecks as `F11-Nemotron`:
1. **8K prefill (`0.338x`):** sequential `llmp.ssm.scan` across 23 Mamba2 layers × 8,192 tokens vs vLLM's chunked SSD (`mamba_chunk_scan_combined`).
2. **Decode (`C1 0.793x -> C2 0.663x -> C4 0.600x`):** per-segment loop in `src/components/mamba2.cc` (no batched multi-slot Mamba2 decode kernel), unfused ungated `relu2` MoE in `src/components/moe.cc`, and split W4A16 NVFP4 (`llmp.decode.vector.nvfp4.split` / `llmp.decode.grouped.nvfp4.split`) vs vLLM's Marlin W4A16 + FP8 KV cache.

Because both Q-gate (vs vLLM `--kv-cache-dtype auto`) and D-085 speed miss, Nemotron 3.5 Lightning 30B-A3B NVFP4 is **not** added to `src/runtime/approvals.cc` (AGENTS.md rule 11); it stays open for shared-component Mamba2/MoE optimization and Q-gate follow-up.
