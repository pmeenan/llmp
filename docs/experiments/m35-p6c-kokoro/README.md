<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice P6c — Kokoro-82M (`/v1/audio/speech`)

Real-weight support for `hexgrad/Kokoro-82M` on `/v1/audio/speech` over the shared component and graph IR skeleton (4 typed `StageRole::kEncoder` stages: `predictor`, `acoustic`, `source`, `generator`).

## Provenance

- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987` (`kokoro-v1_0.pth`, 548 F32 tensors; 54 `voices/*.pt` packs)
- **Reference container:** `llmp-tts-reference:20261103` (`kokoro 0.9.4`, PyTorch)
- **ASR verifier:** `/mnt/llm/checkpoints/hf/openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` via `transformers` in `llmp-tts-reference:20261103`
- **Build preset:** `spark-native` (`~/src/llmp-p6c/build/spark-native`)

## Verification Jobs (`spark-b`)

| Job | Mode | Scope | Outcome |
| --- | --- | --- | --- |
| `p6c-ref2` | `--gpu-functional` | Upstream `kokoro 0.9.4` synthesis (`af_heart`, `speed=1.0`, `seed=12345`) of `"The quick brown fox jumps over the lazy dog."` | `done (rc 0)` |
| `p6c-build19` | `--shared` | Incremental build of `kokoro_gpu_test` | `done (rc 0)` |
| `p6c-gpu19` | `--gpu-functional --mem 16G` | `ctest --no-tests=error -V -R "KokoroGpuTest"` (`LLMP_KOKORO_DUMP_WAV=.../llmp_af_heart.wav`) | `done (rc 0)` — 1/1 passed (10.53 s) |
| `p6c-asr3` | `--gpu-functional --mem 16G` | Waveform + log-STFT comparison and Whisper `whisper-large-v3-turbo` ASR on both `llmp_af_heart.wav` and `ref_af_heart.wav` | `done (rc 0)` |
| `p6c-cpu-final` | `--shared` | `ctest --no-tests=error -R "(unit\.(ComponentsTest|KokoroG2pTest|SpeechPromptTest)|PytorchZipTest)"` (initial pass) | `done (rc 0)` — 122/122 passed (2.41 s) |
| `p6c-rev-cpu3` | `--shared` | `ctest --no-tests=error -R "(unit\.(ComponentsTest|KokoroG2pTest|SpeechPromptTest)|PytorchZipTest)"` (post-review fixes) | `done (rc 0)` — 123/123 passed (3.44 s) |
| `p6c-rev-gpu3` | `--gpu-functional --mem 16G` | `ctest --no-tests=error -V -R "KokoroGpuTest"` (post-review fixes: mid-run 499 cancel, unknown voice, bad speed, bad language) | `done (rc 0)` — 1/1 passed (14.21 s) |

## Real-Weight Quality & ASR Comparison vs `kokoro 0.9.4`

Prompt: `"The quick brown fox jumps over the lazy dog."` (`voice="af_heart"`, `speed=1.0`, 24 kHz 16-bit PCM WAV).

| Metric | `kokoro 0.9.4` (`p6c-ref2`) | llmpalooza (`p6c-gpu19`) |
| --- | --- | --- |
| Sample rate | 24000 Hz | 24000 Hz |
| Samples | 78000 | 78000 |
| Duration | 3.250 s | 3.250 s |
| RMS | 0.04714 | 0.04579 |
| Peak | 0.33466 | 0.32291 |
| Synthesis wall time (`speed=1.0`) | 1.376 s (load 3.985 s) | 0.582 s (first request incl. graph compile) |
| Synthesis wall time (`speed=1.5`) | — | 0.248 s (51600 samples, 2.150 s audio) |
| Log-STFT cosine similarity (n_fft=1024, hop=256) | — | **0.98317** (L1 = 0.66725) |
| Whisper `whisper-large-v3-turbo` transcript (`p6c-asr3`) | `" The quick brown fox jumps over the lazy dog."` | `" The quick brown fox jumps over the lazy dog."` |
| Word Error Rate (WER) | 0.0% | **0.0%** |

## Coverage Verified in `KokoroGpuTest`

- Cold-start activation of the 4-stage `KokoroModel` composition imported from `hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`.
- Synthesis with `af_heart` at `speed=1.0` and `speed=1.5` (verifying shorter duration at higher speed and non-silent finite waveform).
- Voice selection across multiple packaged `.pt` voices (`af_heart`, `bm_george`).
- Honest HTTP 400 refusal of non-English language (`"fr"`), unknown voice (`"nonexistent_voice"`), and out-of-range speed (`5.0`).
- Per-request batch error and mid-execution HTTP 499 cancellation isolation (failing and mid-run-cancelled peers do not fail healthy peers in the same batch).

## Exclusive `--gpu` Speed Gate (`APPR-TTS`, 2026-11-23 — FAIL, Held Out of `approvals.cc`)

Folded exclusive `--gpu` timing job `appr-tts-speed2` (ticket 3836, `spark`, page cache dropped before start) comparing `llmp-runtime` `/v1/audio/speech` against upstream `kokoro 0.9.4` in `llmp-tts-reference:20261103` (`af_heart`, `speed=1.0`, `seed=12345`) on `"The quick brown fox jumps over the lazy dog."` (2 warmups + 5 timed runs):

| Metric | Upstream (`kokoro 0.9.4`) | `llmp-runtime` `/v1/audio/speech` | Ratio (`llmp / ref`) |
| --- | --- | --- | --- |
| Load / ready time | 4.285 s | 1.311 s | — |
| Cold call 0 (incl. autotune / compile) | 1.172 s | 0.543 s | 0.463× |
| Warmup call 1 | 0.0453 s | 0.2985 s | 6.594× |
| Steady-state median wall (5 runs, 3.250 s audio) | **0.0407 s** (40.7 ms) | **0.2878 s** (287.8 ms) | **7.063× slower** (**0.142×** throughput) |
| Steady-state median RTF | **0.01254** | **0.08854** | **7.063×** |

**D-085 FAIL** (`7.063× > 1.10×`). The earlier P6c functional comparison (`p6c-ref2` 1.376 s vs `p6c-gpu19` 0.582 s) measured only the cold first call, where PyTorch paid ~1.13 s of cuDNN autotuning. Under warmed exclusive `--gpu` execution, `llmp-runtime` is 7.06× slower than upstream. Published as composition `fb4c2405a16a884b737efd54086d89e4c5da519929e6c469c24e134911e59cc5` on `spark` and `spark-b`, and **held out of `src/runtime/approvals.cc`** until a follow-up `P6c-SPEED` slice closes the steady-state latency gap.

## Shared-Path Speed Pass (`P6c-SPEED`, 2026-11-23 — 6.21× Faster, Held Out at `1.159×` per D-128)

Shared-path, exact-FP32 optimizations landed across `StagedExecution`, `EnginePipeline`, `ir`, `components`, `kernels/ggml`, and `chat`:

1. **Multi-segment geometry retention & CUDA graph reuse** (`src/engine/staged_execution.{h,cc}`, `src/runtime/engine_pipeline.cc`): retained per-segment `State` cache (LRU with OOM eviction; default `retained_geometries = 0` preserves `EngineImage` single-geometry retirement semantics) so all 4 Kokoro segments capture and replay CUDA graphs instead of re-planning and thrashing VMM backing 4× per request (~175 ms/req eliminated).
2. **Multi-block cooperative LSTM** (`LstmCoopKernel` in `src/kernels/ggml/media_ops.cu`): distributes hidden units across SMs via `cudaLaunchCooperativeKernel` + `cg::this_grid().sync()` with `float4` contiguous F32 `w_hh` loads (26.8 ms → 2.62 ms, 10.2× faster).
3. **Fused `llmp.instance_norm_affine`, `llmp.snake_alpha`, and `llmp.weight_norm`** (`src/ir/`, `src/components/codec_blocks.cc`, `src/kernels/ggml/`): 2-pass `double`-accumulator `InstanceNormAffineKernel`, row-parallel `float4` `SnakeAlphaKernel`, and `float4` `WeightNormKernel`.
4. **Improved exact-FP32 `ConvGemmKernel` and `sm_121` gates** (`src/kernels/ggml/media_ops.cu`, `measured_ranks.h`, `capabilities.cc`): `128×128` (256-thread, 8-warp) and `64×128` (128-thread) `8×8`-per-thread tiles with inner-loop divmod elimination, direct F32 weight pointer path, and hoisted in-bounds checks; extended `sm_121` gates (`max_field = 3840, max_group_outputs = 256, min_tiles_per_sm = 1` and `max_field = 7168, min_tiles_per_sm = 3`, measured via `media_ops_gpu_test` `p6c-sp-convt` / `p6c-sp-convt2`).
5. **Persistent worker pool & fast DSP** (`src/chat/kokoro_g2p.cc`): `DspPool` eliminating per-request thread spawn overhead, Marsaglia-polar Gaussian + phasor recurrence in `KokoroSineGen`, and DC/Nyquist + 4-wide unrolled `n_fft == 20` dot product in `KokoroForwardStft`.

### Quality Re-Verification (`p6c-sp-qval4`, ticket 3968, `--gpu-functional --mem 12G`, `spark`)

- `media_ops_gpu_test`: 5/5 passed (`p6c-sp-rev-gpu2`, including direct GPU coverage of `llmp.instance_norm_affine`, `llmp.snake_alpha`, `llmp.weight_norm`, and `LstmCoopKernel`); `kokoro_gpu_test`: 1/1 passed (`samples=78000`, `rms=0.04691` vs ref `0.04715`).
- Log-STFT (`log(|stft| + 1e-5)`, `n_fft=1024`, `hop=256`) cosine similarity vs `kokoro 0.9.4`: **0.98351** (`L1 = 0.64553`).
- Whisper `whisper-large-v3-turbo` ASR: **0.0% WER** (`" The quick brown fox jumps over the lazy dog."`).
- CPU unit tests (`p6c-sp-rev5`, ticket 4000): `ir_test` (72/72, including `EveryFusedKindAndCompositeDecomposes`), `components_test` (121/121 excluding pre-existing `ComponentCatalogTest.ImportTransformsAreConsistentWithTheirComponents` `squeezed=15` vs `14U` from base commit `15bd11e6`), `engine_image_test` (31/31), `kokoro_g2p_test` (4/4).

### Folded Exclusive `--gpu` Speed Gate (`p6c-sp-speed5`, ticket 3967, `spark`, page cache dropped)

| Metric | Upstream (`kokoro 0.9.4`) | `llmp-runtime` `/v1/audio/speech` | Ratio (`llmp / ref`) |
| --- | --- | --- | --- |
| Load / ready time | 4.480 s | 1.593 s | — |
| Cold call 0 | 1.4287 s | 0.4145 s | 0.290× |
| Warmup call 1 | 0.0445 s | 0.0594 s | 1.335× |
| Steady-state median wall (5 runs, 3.250 s audio) | **0.04000 s** (40.00 ms) | **0.04636 s** (46.36 ms; min 45.55 ms) | **1.159×** (**0.863×** throughput) |
| Steady-state median RTF | **0.01231** | **0.01426** | **1.159×** |

**Status:** Warmed steady-state latency dropped **6.21×** (`287.8 ms → 46.36 ms`, closing 97.4% of the original 247 ms gap), leaving **2.36 ms** (`1.159×` vs `1.10×` / `44.00 ms`). Per D-128, `kokoro-82m` remains **held out of `src/runtime/approvals.cc`** until the remaining 2.36 ms gap is closed by: (a) folding static `ApplyWeightNorm(v, g)` weights at import time (~1.84 ms at 100% GB10 DRAM bandwidth, requires re-importing the published artifact), and/or (b) qualifying TF32 Conv1d under D-135 (matching PyTorch/cuDNN's default `allow_tf32 = True` on GB10, where exact-FP32 SIMT `ConvGemmKernel` currently spends ~17 ms on ~155 GFLOPs at ~9–11 TFLOP/s vs CUTLASS SIMT's 8.15 TFLOP/s).
