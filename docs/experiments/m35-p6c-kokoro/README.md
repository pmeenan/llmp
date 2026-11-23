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
