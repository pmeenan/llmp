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

## Upstream BF16 self-variance & current `main` re-check (2026-11-30, Track F)

### Upstream PyTorch BF16 self-variance (`c8f-omni-selfvar3`, `--gpu-functional --mem 80G`, `spark`)

Running the same pinned `llmp-hf-reference:20261103` (`torch 2.13.0a0+9186a08b2c.nv26.07`,
`transformers 5.22.1`) on `Cloudflare/clef-omni@0db1cd26` across BF16 execution variants
(`bf16_eager` vs default `sdpa`, `bf16_sdpa_padded_batch4`, `bf16_sdpa_padded_batch6`,
`bf16_sdpa_padded_rev6`, `bf16_sdpa_head_fp32`, `bf16_sdpa_no_redprec`) establishes upstream's
own BF16 MoE numerical spread (overall max **`0.070125`**):

| Case (question) | `llmp` solo (`c8f-omni-gpu-main2`) | `llmp` batched | Upstream Eager vs SDPA | Upstream Padded (B4 / B6 / rev6) | Upstream max self-var | Head FP32 vs BF16 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (`urgent`) | 0.000318 | 0.002741 | 0.001601 | 0.008424 / 0.013518 / 0.012106 | **0.013518** | 0.000028 |
| 1 (`sentiment`) | 0.019056 | 0.020859 | 0.016542 | **0.030441** / 0.020456 / 0.015117 | **0.030441** | 0.000444 |
| 2 (`quality`) | 0.008309 | 0.014652 | **0.016555** | 0.007724 / 0.006231 / 0.014888 | **0.016555** | 0.000510 |
| 3 (`escalate` / `priority`) | 0.060907 | 0.060907 (C4: 0.0352) | 0.018180 | **0.049383** / 0.037843 / 0.038875 | **0.049383** | 0.000751 |
| 4 (`top_category`) | 0.029248 | 0.029248 | **0.032281** | 0.0 / **0.070125** / 0.011302 | **0.070125** | 0.001029 |
| 5 (`is_greeting`) | 0.001501 | 0.001323 | 0.001221 | 0.0 / 0.001778 / 0.001363 | **0.001778** | 0.000108 |

- `llmp`'s worst delta (`0.060907`) is **below upstream PyTorch BF16's own overall self-variance
  (`0.070125`)**, and 5/6 cases (0, 1, 2, 4, 5) plus case 3 C4 (`0.0352` vs `0.0494`) are strictly
  inside their per-case upstream BF16 self-variance (case 3 solo is `1.23×` per-case self-variance).
- `bf16_sdpa_head_fp32` shifts probabilities by at most `0.001314`, confirming the spread originates
  in the 48-layer 128-expert top-8 BF16 MoE thinker backbone rather than the joint schema head.

### Current `main` (`ef00943a`) GB10 re-check (`c8f-omni-gpu-main2`, `--gpu` exclusive, `spark-b`)

- Solo median of 5: case 0 `0.3765 s` (1.18× upstream), case 1 `0.4152 s` (1.24×), case 2 `0.4030 s`
  (1.19×), case 3 `0.4933 s` (1.37×), case 4 `0.9770 s` (1.81×), case 5 `0.3583 s` (1.17×).
- Joined batching (cases 0–3, 1,077 tokens): alone in turn `1.6702 s` (645 tok/s), one batch of 4
  `0.8778 s` (1,227 tok/s — **1.90× faster than native alone**, **1.54× faster than upstream's
  unbatched sum** `1.3534 s`), 1 then 3 `1.3992 s`; case 4 alone `0.9806 s` (1,294 tok/s).
- Invariants: exact tokenization/spans, 12/12 top-1 decisions exact, zero cross-owner contamination
  (altered peer moved own answers by `0.749325`), repeatability `<= 1.58e-8` across 8 compositions.

## Open items (P1b remains open)

1. **BF16 MoE quality gate bound:** `bounds.json` (`0.015`) was pre-registered before upstream BF16
   self-variance (`0.0701` overall; `0.0304`/`0.0494`/`0.0701` on cases 1/3/4) was measured. Needs
   variance-derived bound approval / `DecisionApproval` entry in `src/runtime/approvals.cc`.
2. **Solo BF16 MoE prefill speed:** native solo is 1.17–1.81× slower than upstream PyTorch BF16
   (though 1.54× faster batched at C4); M3.7 BF16 MoE prefill optimization candidate.
3. **Multimodal encoders:**
   - `thinker.visual.*` (27-layer ViT, `hidden=1152`, `out=2048`, DeepStack `merger_list.{0..2}` at
     blocks `[8, 16, 24]`): requires multi-export encoder contracts and per-layer residual injection
     into thinker layers 0–2 inside `src/engine/` and `VisionLlm` (dropping DeepStack would be a
     surrogate violation under D-128).
   - `thinker.audio_tower.*` (32-layer AuT, 128-mel `WhisperFeatureExtractor`, chunked 3× Conv2d
     stride 2 over 100-frame chunks, `d_model=1280`, windowed block-diagonal attention
     `n_window_infer=800`, `proj1`/`proj2` → `2048`): injects only at `<|audio_pad|>` input
     embeddings (no DeepStack), but requires AuT chunked-conv + windowed-attention components and an
     audio path in `EngineDecision::Prepare` (`src/runtime/engine_pipeline.cc`).
   - `/v1/systemone` continues to refuse `images`, `audio`, and `videos` honestly with HTTP `400`.
