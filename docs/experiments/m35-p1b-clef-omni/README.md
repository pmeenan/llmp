<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P1b: Clef-Omni thinker and `/v1/systemone` bring-up

Slice P1b brings up `Cloudflare/clef-omni@0db1cd2607d76a7bdb2a382f659e7b313079f84b`
(`Qwen3OmniMoeForConditionalGeneration` thinker + `JointSchemaHead`) on `/v1/systemone`.
All jobs ran on `spark-b` (GB10); status lines report only what a job measured.

## What landed

- **Declarative thinker mapping (`src/spec/mappings/clef.{h,cc}`, registered in `src/spec/mapping.cc`):**
  `Qwen3OmniMoeMapping` (`architecture = "qwen3_omni_moe"`, `safetensors` dialect with
  `tensor_prefix = "thinker."` and `source_key_prefix = "thinker_config.text_config."`).
  Maps the 48-layer Qwen3-MoE text thinker (pre-RMSNorm, per-head QK RMSNorm, interleaved
  M-RoPE `[24, 20, 20]`, 128 routed SiLU experts top-8 with `norm_topk_prob`, no shared expert,
  `hidden_size = 2048`, `moe_intermediate_size = 768`, `max_position_embeddings = 65536`)
  over shared `attention.dense`, `ffn.moe`, `norm.rms`, `embedding.token`, and `head.linear`
  components, with joined prompt chunks (`joined_prompt_rows = 2048`). Excludes `talker.`,
  `code2wav.`, `thinker.visual.`, and `thinker.audio_tower.` from the text-backbone import.
  Added `"thinker_config"` to `kModelSubConfigs` in `src/spec/mapping.cc`.
- **Clef-Omni decision template & importer (`src/spec/decision.h`, `src/spec/mappings/clef.{h,cc}`,
  `src/import/decision_pipeline.cc`, `src/cli/import.cc`, `src/runtime/decision_record.cc`,
  `src/runtime/component_build_pipeline.cc`):**
  - Pinned Clef-Omni's `joint_schema_model.py` SHA-256 (`21d05ebb8cbea26a26af65eca3d16cf4b69bf80a320e2d5b203e86f0d632a670`)
    as `kClefOmniScriptSha256` (`clef_omni_joint_head` → composition architecture
    `clef_omni_decision`).
  - Added `ClefOmniRecordTemplate()` (`max_length = 64000`, `media_after_each = true` to match
    upstream's `IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>\n"`).
  - Capped default decision token-stage context `2 * max_length` to `facts->trained_context`
    (65,536 for Clef-Omni, leaving Clef/Clef-Flash's 32,768 unchanged).
  - Refused non-empty `"audio"` on `/v1/systemone` (`400`, `param = "audio"`,
    `unsupported_media`) in `src/runtime/api_systemone.cc` rather than ignoring it (D-128).
    Non-empty `"images"` refuses honestly with `400` because no DeepStack vision encoder is
    configured; `"videos"` refuses with `400`.
- **Reference & tests (`tools/reference/clef_decision_golden.{py,sh}`,
  `tests/unit/decision_head_test.cc`, `tests/unit/api_test.cc`,
  `tests/unit/decision_serving_gpu_test.cc`):**
  - Added `omni` mode to `clef_decision_golden.{py,sh}` using upstream `load_release_model`.
  - Unit tests: `DecisionHeadTest.Qwen3OmniMoeMappingAndClefOmniTemplateValidate`,
    `DecisionHeadTest.RealClefOmniCheckpointNormalizesAndReadsDecisionHead`,
    `DecisionRecord.OptionsFollowUpstreamAndRefuseLevelsOnlyScores` (Clef-Omni template + audio
    refusal), and `DecisionServingGpu.ClefOmniBf16AgainstUpstream`.

## Artifacts (store `/mnt/llm/.llmp-m35-p1b-clef-store2`, `spark-b`)

Root NVMe on both Sparks had 16–25 GB free, so the ~60 GiB BF16 artifact store was placed on
`/mnt/llm/.llmp-m35-p1b-clef-store2`.

| Component | Architecture | Artifact ID | Import job |
| --- | --- | --- | --- |
| Thinker backbone | `qwen3_omni_moe` | `adf42f4cc035c3b476d985bfef60270ebae13ca68fb3c09351b3baaaf4149cd9` | `p1b-clef-imp3` |
| Joint schema head | `clef_omni_joint_head` | `b5473a25c6603d17d9b1c0c3d2f8ccd70b9a2359d06f376590d9d62e5fad7d61` | `p1b-clef-head` |
| Decision composition | `clef_omni_decision` | `c8b33a3cc5e620deddf292023564ce1adf8dfc72e4c49e1e9d0c7768d36ae539` | `p1b-clef-head` |

## Upstream reference & pre-registered bounds

- **Reference job `p1b-clef-ref3`** (`--gpu-functional --mem 80G`, `spark-b`):
  `./tools/reference/clef_decision_golden.sh omni ~/.local/share/llmp/m35-p1b-clef/ref`
  (pinned `llmp-hf-reference:20261103`, `Qwen3OmniMoeForConditionalGeneration` BF16 via
  `joint_schema_model.py`'s `load_release_model`). Committed in [golden/](golden/).
  Because Clef-Omni's `ClefModel.forward` scores each record unpadded, `bf16_batched_vs_bf16`
  and `bf16_order_vs_bf16` are `0.0`; float32 does not fit a 128 GB Spark.
- **Bounds (`bounds.json`, sha256 `63bbd8fc5d3fe0bf3a94ece0adc7249a24436b9a63c439bd6a1caba0da2b6f49`):**
  pre-registered at `0.015` per-option probability delta before any native GB10 run (same scale
  as Clef 27B BF16's `0.0137` bound) and never loosened after the run.

## Native GB10 results (`p1b-clef-gpu3`, `--gpu` exclusive, `spark-b`)

Command:
```bash
LLMP_TEST_V1_STORE=/mnt/llm/.llmp-m35-p1b-clef-store2 \
LLMP_TEST_CLEF_OMNI_BACKBONE=adf42f4cc035c3b476d985bfef60270ebae13ca68fb3c09351b3baaaf4149cd9 \
./build/spark-native/tests/unit/decision_serving_gpu_test \
  --gtest_filter="DecisionServingGpu.ClefOmniBf16AgainstUpstream"
```
(88 GiB execution cap, 16,384 context so all ~60 GiB weights and 4 batch slots stay resident.)

### Quality & invariants

| Check | Result |
| --- | --- |
| Record tokens & spans vs upstream `encode_record` (6 requests) | **Exact match** (166, 254, 223, 434, 1,269, 139 tokens) |
| Top-1 decisions across all 6 requests (12 questions) | **Exact match** |
| Repeatability across 8 ragged batch compositions (same & changed head geometry) | **Bit-equal** (`\|p − first\| = 0`) |
| Contamination (altered peer moved own answers by `0.7489`) | **Bit-equal** (no cross-owner leak) |
| Live state retained / branch histories | **Zero retained live state**, all branches empty |
| Peer-length sensitivity (case 0 beside 4 vs beside 5) | `0.00276` / `0.00267` (`\|beside 4 − beside 5\| = 9.77e-5`) |

Per-request worst per-option `|p − truth|` against upstream BF16 (`bounds.json` = `0.015`):

| Case (tokens) | Solo worst `\|p − truth\|` | Batched worst `\|p − truth\|` | `\|batched − solo\|` | vs 0.015 bound |
| --- | --- | --- | --- | --- |
| 0 (166) | 0.00033 | 0.00276 | 0.00243 | pass |
| 1 (254) | **0.01917** | **0.02098** | 0.01403 | **miss** (`sentiment`) |
| 2 (223) | 0.00832 | 0.01436 | 0.00604 | pass |
| 3 (434) | **0.06086** | **0.03502** (C4) / **0.06086** | 0.02583 | **miss** (`escalate` 0.805/0.195, `priority`) |
| 4 (1,269) | **0.02856** | **0.02856** | 0 | **miss** (`top_category`, near-uniform 5-way) |
| 5 (139) | 0.00151 | 0.00171 | 0.00021 | pass |

Notice that changing batch row count alone (solo 434 rows vs batch of 4) shifts case 3's
`escalate` probability by `0.0258` inside native BF16 (consistent with 128-expert top-8 MoE
router-boundary sensitivity in BF16). Upstream's own BF16 numerical variance (e.g. TF32 on vs
off, eager vs SDPA attention) has not yet been measured to establish a per-request variance
basis.

### Speed (`p1b-clef-gpu3` exclusive `--gpu` vs `p1b-clef-ref3` upstream PyTorch BF16)

| Case (tokens) | Native BF16 (median of 5, s) | Upstream PyTorch BF16 (1 run, s) | Native / Upstream |
| --- | --- | --- | --- |
| 0 (166) | 0.3809 | 0.3194 | 1.19× |
| 1 (254) | 0.4202 | 0.3345 | 1.26× |
| 2 (223) | 0.4070 | 0.3392 | 1.20× |
| 3 (434) | 0.4942 | 0.3603 | 1.37× |
| 4 (1,269) | 0.9815 | 0.5396 | 1.82× |
| 5 (139) | 0.3636 | 0.3062 | 1.19× |

**Joined batching (cases 0–3, 1,077 tokens):**
- Alone in turn: **1.6642 s** (647 tok/s)
- One joined batch of 4: **0.8751 s** (1,231 tok/s) — **1.90× faster than native alone** and
  **1.55× faster than upstream's unbatched sum** (1.3534 s)
- 1 then 3: **1.3348 s**
- Case 4 alone (1,269 tokens): **0.9664 s** (1,313 tok/s)

## Open items (P1b remains open)

1. **BF16 MoE quality basis:** cases 1, 3, and 4 exceed the pre-registered `0.015` bound
   (`0.0192`, `0.0609`, `0.0286`); measure upstream's own BF16 numerical spread (TF32/attention
   variants) and/or diagnose any router/attention BF16 drift.
2. **Solo BF16 MoE prefill speed:** native solo is 1.19–1.82× slower than upstream PyTorch
   BF16 (though 1.55× faster batched at C4).
3. **Multimodal encoders:** `thinker.visual.*` (DeepStack layers `[8, 16, 24]` into thinker
   layers 0–2) and `thinker.audio_tower.*` (and video tracks) are not yet wired; `/v1/systemone`
   honestly refuses `images`, `audio`, and `videos` with `400`.
