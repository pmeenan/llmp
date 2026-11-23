<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice WH — Whisper-large-v3-turbo Real-Weight Transcription

## Provenance

| Item | Value |
| --- | --- |
| Checkpoint | `openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` (587 F16 tensors, 128 mel bins, 32 encoder layers, 4 decoder layers, 1280 hidden, 20 heads, 51866 vocab, tied `lm_head`) |
| Published artifacts (`llmp import`) | Encoder `b87f61a33e23cac21d7fdfeb84475446731df7de33b554502918de17ba161f41`, Decoder `ba02eb1ad302141a18ef56830e82aec3e43497ca87dd02fe03613cf760ee0cd8`, Composition `57e7a09c4c007e2096661bb273d468aa57dc8593ada1c04baf2368874b1abea8` |
| Host | `spark-b` (`spark-56f5`, NVIDIA GB10, Ubuntu 24.04.5, NVIDIA 580.178.04) |
| HF reference container | `llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b` (`transformers=5.22.1`, `torch=2.13.0a0+9186a08b2c.nv26.07`) |
| HF reference job | `wh-hf-ref3` (ticket 3056, `--gpu-functional --mem 8G`, `rc 0`, 2026-11-22) running [`hf_whisper_ref.py`](hf_whisper_ref.py) |
| Native GPU job | `wh-gpu-test8` (ticket 3107, `--gpu-functional --mem 8G`, `rc 0`, `42.11 s`, 2026-11-22) running `ctest --test-dir build/spark-native -R '^unit\.WhisperGpuTest$' --no-tests=error --output-on-failure -V` |
| Native CPU unit job | `wh-cpu-test3` (ticket 3101, `--shared`, `rc 0`, 2026-11-22) running `ctest -R '^unit\.(WhisperTest|SpecStoredTest)\.' --no-tests=error` (`20/20` passed) |
| Audio corpus | `docs/experiments/m35-p4-audio/inputs/` (6 real speech WAV clips, 3.8 s to 41.5 s, 16 kHz and 48 kHz) |

## Real-Weight Comparison vs `transformers` (`WhisperForConditionalGeneration`, F16, greedy)

All 6 real speech clips were transcribed greedily (`temperature=0`, `task=transcribe`, `language="en"`, 30-second windowing) by both Hugging Face `transformers` (`wh-hf-ref3`) and native `llmpalooza` (`wh-gpu-test8`). Every clip produced **character-for-character identical** text between `llmpalooza` and `transformers` (0.0000 WER vs reference across all 6 clips):

| Clip | Audio | Mode | HF `transformers` (`wh-hf-ref3`) | Native `llmp` (`wh-gpu-test8`) | WER vs HF ref | WER vs ground truth | Exact match |
| --- | ---: | --- | --- | --- | ---: | ---: | :---: |
| `lights.wav` | 3.80 s (16 kHz) | `lang=en` | `Please turn off the kitchen lights before you go to bed tonight.` | `Please turn off the kitchen lights before you go to bed tonight.` | `0.0000` | `0.0000` | Yes |
| `lights.wav` | 3.80 s (16 kHz) | `lang=auto` | — | `Please turn off the kitchen lights before you go to bed tonight.` (detected `en`) | `0.0000` | `0.0000` | Yes |
| `library.wav` | 9.18 s (16 kHz) | `lang=en` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `0.0000` | `0.0370` | Yes |
| `library.48k.wav` | 9.18 s (48 kHz -> 16 kHz) | `lang=en` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `The library opens at 9 in the morning on weekdays. Visitors can borrow up to five books at a time, and returns are due within three weeks.` | `0.0000` | `0.0370` | Yes |
| `forecast.wav` | 14.68 s (16 kHz) | `lang=en` | `Tomorrow will start cloudy with a light breeze from the west. By the afternoon, the sun should break through, and temperatures will reach about 22 degrees. Expect a few showers in the evening, so keep an umbrella close if you plan to walk home.` | `Tomorrow will start cloudy with a light breeze from the west. By the afternoon, the sun should break through, and temperatures will reach about 22 degrees. Expect a few showers in the evening, so keep an umbrella close if you plan to walk home.` | `0.0000` | `0.0444` | Yes |
| `garden.wav` | 26.32 s (16 kHz) | `lang=en` | `Every spring my grandmother planted tomatoes, beans, and sunflowers along the back fence. She kept a small notebook where she wrote down the date of each planting, how much rain had fallen that week, and which seeds had come up first. Years later, when we found the notebook in a drawer, it read like a diary of the weather and of her patients. We still plant the same three crops in the same order, and we still argue about whether the sunflowers should go on the left or the right of the gate.` | `Every spring my grandmother planted tomatoes, beans, and sunflowers along the back fence. She kept a small notebook where she wrote down the date of each planting, how much rain had fallen that week, and which seeds had come up first. Years later, when we found the notebook in a drawer, it read like a diary of the weather and of her patients. We still plant the same three crops in the same order, and we still argue about whether the sunflowers should go on the left or the right of the gate.` | `0.0000` | `0.0108` | Yes |
| `garden+forecast.wav` | 41.50 s (16 kHz, 2 windows) | `lang=en` | `Every spring, my grandmother planted tomatoes, beans, and sunflowers along the back fence. ... Tomorrow, we'll start cloudy with a light breeze from the west. ...` | Identical to HF `transformers` | `0.0000` | `0.0290` | Yes |

### Batched Execution (C2), Cold-Start Activation & Isolation

- **Cold-start C2 concurrent batch (`lights.wav` + `library.wav`)** through `NodeBackend::TranscribeAudioBatch`: activates the Whisper model on demand without pre-calling `Server::Activate`, runs both requests together (`1.767 s` functional wall on `spark-b`), and returns transcripts identical to their C1 runs.
- **Per-request error, cancellation, and memory isolation**:
  - Invalid peer (`xx_invalid_lang` -> `400`, corrupt WAV -> `400`) and cancelled peer (`499 cancelled`) run alongside a healthy peer (`language="<|en|>"` normalized to `"en"`) without failing the healthy peer.
  - Host PCM, mel, and chunk encoder buffers are bounded to `<= kMaxSpatialOwners` active windows and charged against `RequestMemory` (`413` when exceeding total capacity, `503` when exceeding currently free budget).
- **API route (`/v1/audio/transcriptions`)**:
  - `NodeBackend::TranscriptionBatchCapacity` exposes the Whisper batch limit (`kMaxSpatialOwners`), and `api::Server` coalesces concurrent `/v1/audio/transcriptions` requests into `TranscribeAudioBatch` (verified in `ServerTest.AudioTranscriptionsBatchConcurrentRequests`).
  - `stream=true` and `timestamp_granularities` are explicitly refused with HTTP `400` (`unsupported_parameter`) in `src/runtime/api_media.cc`.

### Functional Wall Times (Non-Exclusive, Informational Only)

Both `wh-hf-ref3` and native runs used `--gpu-functional` mode (shared host, not exclusive D-085 timing):

- `wh-hf-ref3` (`transformers`, with decoder KV cache): `lights.wav` `1.365 s` (cold), `library.wav` `0.187 s`, `library.48k.wav` `0.198 s`, `forecast.wav` `0.269 s`, `garden.wav` `0.792 s`, `garden+forecast.wav` `1.255 s`.
- Native `llmp` (`wh-gpu-test8`, bucketed full-prefix decoder without KV cache, zero-copy encoder port reuse): `lights.wav` `0.578 s` (`0.590 s` `auto`), `library.wav` `0.755 s`, `library.48k.wav` `0.901 s`, `forecast.wav` `0.817 s`, `garden.wav` `1.438 s`, `garden+forecast.wav` `2.575 s`; cold-start C2 (`lights.wav` + `library.wav`) `1.767 s`.
- Workstation `native` RTX 3080 Ti (`unit.WhisperGpuTest`, `45.37 s` total): cold-start C2 `1.294 s`, clips `0.347 s`–`1.605 s`, identical transcripts and `0.0000` WER vs HF ref.

Note: Adding decoder self-attention/cross-attention KV caching is the clear next step for an exclusive D-085 speed gate against `transformers`.

---

## M3.5 Slice WH-KV-SPEED — 3-Stage KV-Cached Decoder, Exact-F32 D=64 FlashAttention & Matched Exclusive Speed Gate

### Architecture & Shared Optimizations

1. **3-stage encoder-decoder KV caching** (`src/spec/mappings/whisper.cc`, `src/components/spatial_blocks.cc`, `src/components/vision_blocks.cc`, `src/kernels/ggml/lower.cc`):
   - Split Whisper into 3 typed stages (`encoder`, `cross_kv`, `decoder`) executed in one combined `StagedExecution` geometry (`EnginePipeline::RunCombinedLoop` + `StagedExecution::RunLoop`) with persistent device ports (`mel`, `enc_out`, `cross_kv`, `self_kv`).
   - Added generic `cache.kv_update` (`Op::kCacheStore` into caller-managed persistent ports), indexed `embedding.position`, and multi-layer `attention.cross` (`kv_head_major` and direct layer-indexed `cross_kv` without per-token `slice.spatial` or `b.Cont`).
   - Marked persistent decoder inputs (`cross_kv`, `self_kv`) in `StagedProgram::invariant` so `PlacePhysical()` preserves them across warm held-lease decode loop iterations (zero per-token `ReplaceRequest`, lease churn, or `98.1 MB/tok` D2D copies) and captures/replays a dedicated CUDA graph (`runs[2]`).
   - Kept `owners = 1` for single-request multi-window transcription (`garden+forecast.wav`) to reuse the installed C1 geometry and CUDA graphs without a `ReplaceGeometry`.
2. **Exact-F32 D=64 FlashAttention (`llmp.flash_attn.f32_d64`)** (`src/kernels/ggml/attention_f32.{h,cc,cu}`, `capabilities.cc`, `lower.cc`, `recipe_entries.inc`):
   - 2D-register-blocked online-softmax exact-FP32 forward kernel (`nq > 1`) + coalesced normal/transposed single-query decode kernels (`nq == 1`), zero workspace, 100% exact FP32 (no D-126 numerical change).
3. **Generic `cancel_transpose` planner pattern** (`src/planner/pattern.cc`):
   - Eliminates redundant `FromChannelRows` -> optional `Unary` -> `ChannelRows` `Transpose2dKernel` round-trips between consecutive spatial transformer components (bit-for-bit identical).
4. **Fast log-mel & single-pass greedy argmax** (`src/chat/audio.cc`, `src/runtime/engine_speech.cc`).

### Provenance (WH-KV-SPEED)

| Item | Value |
| --- | --- |
| Published artifacts (`llmp import`) | Encoder `b87f61a33e23cac21d7fdfeb84475446731df7de33b554502918de17ba161f41`, Cross-KV `2545719c4382aa8b51cece74b96a647cb67d6f26822f9e32f4420554d16c599d`, Decoder `ba02eb1ad302141a18ef56830e82aec3e43497ca87dd02fe03613cf760ee0cd8`, Composition `795c93a173174e23196867538ccf8c89a721ed1b3d7695e56bccb92c3693f0f3` |
| Host | `spark-b` (`spark-56f5`, NVIDIA GB10, Ubuntu 24.04.5, NVIDIA 580.178.04) |
| Build job | `wh-kv-build19` (ticket 3653, `--shared`, `rc 0`, 2026-11-23) |
| Matched exclusive `--gpu` speed gate | `wh-kv-speed3` (ticket 3654, `--gpu`, `rc 0`, 2026-11-23): Arm A warmed HF `transformers` (`hf_whisper_ref.py --warmup`) + Arm B native `llmp` (`whisper_gpu_test`, warmed C1) in one folded exclusive job |

### Matched Exclusive `--gpu` Speed Gate (`wh-kv-speed3`, ticket 3654) & Quality Parity

Every clip produced **character-for-character identical** text to HF `transformers` (**0.0000 WER vs HF ref across all 6 clips**), plus C2 batch parity, consecutive zero-state-leak check (`lights.wav` repeated after 41.5 s `garden+forecast.wav`), mixed-batch isolation, and `RequestMemory` accounting:

| Clip | Audio | Prior native (`wh-gpu-test8`, func) | Native KV-cached (`wh-kv-speed3`, excl) | HF `transformers` (`wh-kv-speed3`, excl, warmed) | Speedup vs prior native | Ratio vs HF (`llmp / HF`) | WER vs HF ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lights.wav` (`lang=en`) | 3.80 s | `0.578 s` | `0.265 s` | `0.116 s` | `2.18x` | `2.28x` | `0.0000` |
| `lights.wav` (`lang=auto`) | 3.80 s | `0.590 s` | `0.258 s` | — | `2.29x` | — | `0.0000` |
| `library.wav` | 9.18 s | `0.755 s` | `0.334 s` | `0.158 s` | `2.26x` | `2.11x` | `0.0000` |
| `library.48k.wav` | 9.18 s (48 kHz) | `0.901 s` | `0.397 s` | `0.439 s` | `2.27x` | **`0.90x` (faster)** | `0.0000` |
| `forecast.wav` | 14.68 s | `0.817 s` | `0.404 s` | `0.211 s` | `2.02x` | `1.91x` | `0.0000` |
| `garden.wav` | 26.32 s | `1.438 s` | `0.631 s` | `0.379 s` | `2.28x` | `1.66x` | `0.0000` |
| `garden+forecast.wav` | 41.50 s (2 win) | `2.575 s` | `1.048 s` | `0.599 s` | `2.46x` | `1.75x` | `0.0000` |
| Cold-start C2 (`lights`+`library`) | 2 reqs | `1.767 s` | `1.304 s` | — | `1.36x` | — | `0.0000` |

### Remaining Gap vs HF `transformers` (Exact-F32 vs F16 Compute)

Native `llmp` is **2.0x–2.5x faster** than the pre-KV baseline and beats HF `transformers` on `library.48k.wav` (`0.397 s` vs `0.439 s`), but remains **1.66x–2.28x slower** than HF `transformers` on the 16 kHz clips (`step0 ≈ 190 ms` vs HF `~83 ms`, `dec_avg ≈ 3.83 ms/tok` vs HF `~2.5 ms/tok`; per-stage breakdown measured in functional profiling job `wh-kv-prof6`, ticket `3650`, `rc 0`):

1. **Encoder (`~190 ms` vs HF `~83 ms`)**: Per D-126 / VEncFA (`NoTowerRecordIsAccepted`), `SpatialGraph` runs encoder attention and activations in exact FP32 (32 layers x 1500 frames on FP32 ALUs + 4-byte F32 elementwise/transpose traffic), whereas HF `transformers` runs the entire encoder in `torch.float16` (200 TFLOPS F16 Tensor Core SDPA + 2-byte F16 activations). Closing this gap requires an accepted F16/VEncFA-2 encoder flash path and/or F16 spatial activations under D-126.
2. **Decoder (`~3.83 ms/tok` vs HF `~2.5 ms/tok`)**: `cross_kv` (61.4 MB) and `self_kv` (18.3 MB) are stored and attended in exact F32 (2x bandwidth vs HF's F16 KV cache), and `SpatialGraph` decoder activations remain F32. Closing this gap requires F16 KV cache storage/attention for `attention.cross` / `cache.kv_update`.

---

## M3.5 Slice WH-FP16-SPEED — D-126 Speech F16 Tensor Core Attention, Transformer Fusions & D-085 Speed Gate Pass

### Architecture & Shared Optimizations

1. **D-126 Speech F16 Tensor Core Attention & Tanh-GELU (`kF16AttentionIntermediates`, `kGeluTanhApprox` + `NumericalPipeline::kSpeech`)**:
   - Added `NumericalChange::kF16AttentionIntermediates` and `NumericalChange::kGeluTanhApprox` (`src/ir/numerics.{h,cc}`, `src/planner/policy.cc`), `attention.f16_intermediates` on `attention.spatial` (`src/components/spatial_blocks.cc`), and `activation.gelu_tanh_approx` on `activation.elementwise` (`src/components/conditioning_blocks.cc`), keeping VEncFA's `attention.f16_operands` and `NoTowerRecordIsAccepted` untouched.
   - Added planner patterns `gelu_tanh_approx` (round 0, before `cancel_transpose`: `kGeluErf` -> `kGeluTanh`, enabling `CUBLASLT_EPILOGUE_GELU_BIAS` strictly where D-126 grants it) and `f16_attention_intermediates` (round 2: `nq >= 16`, maskless F32 `kAttention` -> F16 K/V -> `ggml.flash_attn_ext.mma_common`, 13.8× faster) (`src/planner/pattern.cc`).
   - Added `NumericalPipeline::kSpeech` (`src/runtime/numerical_evidence.{h,cc}`, `src/runtime/component_admission.{h,cc}`, `src/runtime/component_build_pipeline.cc`) granting both sites on GB10 (`sm_121`, 48 MPs) only, backed by this report's `0.0000` WER parity across all 6 real speech clips.
2. **Generic Q/K/V & Decoder Optimizations**:
   - `cancel_qkv_concat` planner pattern (`src/planner/pattern.cc`): eliminates 3 `FromChannelRows` transposes and 2 channel concats per spatial attention layer (bit-for-bit identical).
   - Decoder `ProjectionTokenEmit` (`src/components/spatial_blocks.cc`) and `Affine` (`src/components/decision_head.cc`) widen 1D biases/scales before `MatMul`/`LayerNorm`, unlocking `ggml.mul_mat_add.mmvf_fused` on all 28 decoder projections; `CrossAttentionEmit` skips `b.Cont` when `auxiliary` is already contiguous.
   - `engine_speech.cc` causal mask uses `-INFINITY` and `FlashDecodeF32D64Kernel` skips `-INFINITY` masked keys before loading K/V (`self_attn` `22 us/layer`); `FlashDecodeF32D64TransposedKernel` 4-way unrolled V-reduction. Decoder now runs at `~2.65 ms/tok` (faster than HF `transformers` `~2.8–3.0 ms/tok`).
3. **Generic Post-Plan Fusions (`src/kernels/ggml/{lower.cc,llmp_fused.cu,mul_mat_cublas.cu,validate_ext.cc,recipe_entries.inc,executor.cc}`)**:
   - `llmp.layer_norm_affine`: single-pass float4 `LayerNorm * w + b`.
   - `llmp.mul_mat_cublas_bias` + `LaunchHeuristicF16`: cuBLASLt `CUBLASLT_EPILOGUE_BIAS` preferring SM121 TMA kernels (`algo_id == 67`) over Ampere `cutlass_80`.
   - `llmp.mlp_gelu_f16` (strictly for D-126-granted `GGML_UNARY_OP_GELU` tanh-approx, with tanh-approx vec4 fallback) and `llmp.bias_gelu_mul_mat_bias` (exact `erff` bias+GELU fused with `fc2 + bias`).
   - `llmp.copy3d_f16`: fused 3D dim0-contiguous F32 `Cont` + RN F16 conversion for attention K/V.
   - `llmp.transpose_add_transpose`: 32×32 shared-memory tiled 2D transpose + residual add + 2D transpose writing both live residual and next-layer transposed rows in one pass.
   - `llmp.add_vec4`: float4-vectorized packed F32 residual add.

### Provenance (WH-FP16-SPEED)

| Item | Value |
| --- | --- |
| Published artifacts (`llmp import`) | Encoder `b87f61a33e23cac21d7fdfeb84475446731df7de33b554502918de17ba161f41`, Cross-KV `2545719c4382aa8b51cece74b96a647cb67d6f26822f9e32f4420554d16c599d`, Decoder `ba02eb1ad302141a18ef56830e82aec3e43497ca87dd02fe03613cf760ee0cd8`, Composition `795c93a173174e23196867538ccf8c89a721ed1b3d7695e56bccb92c3693f0f3` |
| Host | `spark-b` (`spark-56f5`, NVIDIA GB10, Ubuntu 24.04.5, NVIDIA 580.178.04) |
| Build & unit test jobs | `wh-fp16-verify7` (ticket 3799, `--gpu-functional`, `414/414` passed, 2026-11-23), `wh-fp16-b22` (ticket 3804, `--shared`, `rc 0`, 2026-11-23) |
| Matched exclusive `--gpu` speed gate | `wh-fp16-speed9` (ticket 3806, `--gpu`, `rc 0`, page cache dropped, 2026-11-23): Arm A warmed HF `transformers` (`hf_whisper_ref.py --warmup`) + Arm B warmed native `llmp` (`whisper_gpu_test`) in one folded exclusive job |

### Matched Exclusive `--gpu` Speed Gate (`wh-fp16-speed9`, ticket 3806) & Quality Parity

Every clip produced **character-for-character identical** text to HF `transformers` (**`0.0000` WER vs HF ref across all 6 clips**) and **ALL 6 clips pass D-085 (`<= 1.10x` HF latency / `>= 0.909x` throughput)**:

| Clip | Audio | Prior KV-cached (`wh-kv-speed3`, excl) | Native `llmp` (`wh-fp16-speed9`, excl) | HF `transformers` (`wh-fp16-speed9`, excl, warmed) | Speedup vs `WH-KV-SPEED` | Ratio vs HF (`llmp / HF`, gate `<= 1.10x`) | WER vs HF ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lights.wav` (`lang=en`) | 3.80 s | `0.265 s` | `0.115 s` | `0.114 s` | `2.30x` | **`1.009x` (PASS)** | `0.0000` |
| `lights.wav` (`lang=auto`) | 3.80 s | `0.258 s` | `0.114 s` | — | `2.26x` | — | `0.0000` |
| `library.wav` | 9.18 s | `0.334 s` | `0.167 s` | `0.159 s` | `2.00x` | **`1.050x` (PASS)** | `0.0000` |
| `library.48k.wav` | 9.18 s (48 kHz) | `0.397 s` | `0.229 s` | `0.443 s` | `1.73x` | **`0.517x` (PASS, 1.93× faster)** | `0.0000` |
| `forecast.wav` | 14.68 s | `0.404 s` | `0.216 s` | `0.209 s` | `1.87x` | **`1.033x` (PASS)** | `0.0000` |
| `garden.wav` | 26.32 s | `0.631 s` | `0.371 s` | `0.376 s` | `1.70x` | **`0.987x` (PASS, faster)** | `0.0000` |
| `garden+forecast.wav` | 41.50 s (2 win) | `1.048 s` | `0.602 s` | `0.593 s` | `1.74x` | **`1.015x` (PASS)** | `0.0000` |
| Cold-start C2 (`lights`+`library`) | 2 reqs | `1.304 s` | `1.050 s` | — | `1.24x` | — | `0.0000` |
