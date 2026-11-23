<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice P6b — Breeze-TTS-2 (`/v1/audio/speech`)

Real-weight support for `BreezeBlue/Breeze-TTS-2` on `/v1/audio/speech` over the shared component and graph IR skeleton (4-stage `BreezeTTSSpeechPipeline` composition: `talker` 28-layer Qwen3 backbone, `predictor` 12-layer Llama depth decoder, `codec` bundled `Qwen3TTSTokenizerV2Model` 12 Hz / 24 kHz 16-quantizer vocoder, and `text_encoder` 26-layer bidirectional T5Gemma2 text encoder).

## Provenance

- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4` (2 top-level BF16 safetensors shards: `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` + bundled `audio_tokenizer/model.safetensors`, `GemmaTokenizerFast`)
- **Reference container:** `llmp-tts-reference:20261103` (Breeze-TTS inference `daa6cb2e`, PyTorch)
- **ASR verifier:** `/mnt/llm/checkpoints/hf/openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9` via `transformers` in `llmp-tts-reference:20261103`
- **Build preset:** `spark-native` (`~/src/llmp-p6b/build/spark-native`) and local workstation `cpu` (`build/cpu`)

## Verification Jobs (`spark-b`)

| Job | Mode | Scope | Outcome |
| --- | --- | --- | --- |
| `p6b-ref1` | `--gpu-functional --mem 16G` | Upstream `llmp-tts-reference:20261103` synthesis (`speaker="S0"`, greedy `do_sample=False`, `depth_decoder_do_sample=False`, `repetition_penalty=1.1`) of `"The quick brown fox jumps over the lazy dog."` | `done (rc 0)` |
| `p6b-bld2` | `--shared` | Build `breeze_tts_gpu_test`, `components_test`, `speech_prompt_test` + `ctest --no-tests=error -R "^(unit\.ComponentsTest\|unit\.SpeechPrompt)"` | `done (rc 0)` — 116/116 passed (2.41 s) |
| `p6b-bld6` | `--shared` | Incremental build of `breeze_tts_gpu_test` after BF16 transposed-slice widen and `text_encoder` `stream_width = 1` fixes | `done (rc 0)` |
| `p6b-gpu5` | `--gpu-functional --mem 32G` | `ctest --no-tests=error -V -R "BreezeTtsGpuTest"` (`LLMP_BREEZE_DUMP_WAV=.../llmp_s0_greedy.wav`) | `done (rc 0)` — 1/1 passed (213.05 s incl. fresh 4-stage import) |
| `p6b-asr1` | `--gpu-functional --mem 16G` | Waveform + log-STFT comparison and Whisper `whisper-large-v3-turbo` ASR on both `ref_s0_greedy.wav` and `llmp_s0_greedy.wav` | `done (rc 0)` |

Local workstation verification (`hostlock shared --label "llmp: p6b"`):
- `build/cpu`: `ctest --no-tests=error -R "^(unit\.ComponentsTest|unit\.SpeechPrompt)"` — **116/116 passed** (including `unit.ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested` with 7 new catalog test cases covering `embedding.sum` `table_groups`, `norm.rms` `per-head-zero-centered`, `rope.spatial` `sequence-linear-scale` & `sequence-llama3-blocked`, `lookup.codebook` `scaled`, `lookup.chosen` `offset`, `mask.causal` `bidirectional-window`, and `projection.spatial` `sliced-transposed`).
- Static checks: `python3 tools/llmp_headers.py`, `python3 tools/llmp_boundaries.py`, and `git diff --check` — **0 problems**.

## Real-Weight Quality & ASR Comparison vs `llmp-tts-reference:20261103`

Prompt: `"The quick brown fox jumps over the lazy dog."` (`voice="s0"`, greedy `temperature=0.0`, `repetition_penalty=1.1`, 24 kHz 16-bit PCM WAV).

| Metric | `llmp-tts-reference:20261103` (`p6b-ref1`) | llmpalooza (`p6b-gpu5`) |
| --- | --- | --- |
| Sample rate | 24000 Hz | 24000 Hz |
| Samples | 159360 | 142080 |
| Duration | 6.640 s | 5.920 s |
| RMS | 0.02956 | 0.03491 |
| Peak | 0.29681 | 0.29675 |
| Synthesis wall time | 16.201 s (load 105.454 s) | **7.038 s** (first cold-start request incl. graph compile) |
| Log-STFT cosine similarity (n_fft=1024, hop=256, 556 frames) | — | **0.90698** (L1 = 2.39447) |
| Whisper `whisper-large-v3-turbo` transcript (`p6b-asr1`) | `" The quick brown fox jumps over the lazy dog."` | `" The quick brown fox jumps over the lazy dog."` |
| Word Error Rate (WER) | 0.0% | **0.0%** |

## Coverage Verified in `BreezeTtsGpuTest`

- Cold-start activation of the 4-stage `BreezeTTSSpeechPipeline` composition imported from `BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4`.
- Greedy synthesis with voice `s0` (`"The quick brown fox jumps over the lazy dog."`), producing a valid non-silent 24 kHz 16-bit PCM WAV verified at 0.0% WER by Whisper.
- Style-instruction synthesis (`instructions` wrapped in `<ins_bos>...<ins_eos>` with voice `s0`).
- Honest HTTP 400 refusal of unknown voice, `speed != 1.0`, `stream = true`, and non-auto `language`.
- Honest HTTP 413 `RequestMemory` refusal when the per-request memory budget cannot cover the prompt embeddings.
- Per-request batch isolation across mixed C2 requests (200 + 400 + 499 + 200).
