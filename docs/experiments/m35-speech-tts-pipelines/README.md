<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 49: M3.5 Speech TTS Pipelines (`m35-speech-tts-pipelines`)

> **Status (slice 0h, 2026-11-03):** Slice 0g deleted `speech_pipeline` and its tests (checkpoint inspection, Kokoro rule table, voice cache, chunk schedule, ResBlock graph); none had a reference generator. No speech component, mapping or runner exists and `/v1/audio/speech` refuses every model with `400`. Read this report as the history of what was tried, not as support.

## Protocol & Provenance
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2306–2349: Speech synthesis pipeline adapter covering Breeze-TTS-2, Kokoro-82M, Qwen3-TTS 12Hz, cached voice speaker embeddings, priority first-frame streaming schedule, classifier-free guidance, and speech latency telemetry.
  - `docs/decisions.md`: D-010 (native C++ hot path, no Python interpreter in serving), D-080 (backend components), D-101 (media pipelines), D-102 (bounded memory and validation).

## Design & Implementation

1. **Checkpoint Config Inspection (`tests/support/`):**
   - `InspectBreezeTtsConfig`: parses `BreezeBlue/Breeze-TTS-2` `config.json` (`audio_num_codebooks = 16`, `audio_vocab_size = 2051`, `audio_token_id = 262144`, `audio_eos_token_id = 262145`, `codebook_eos_token_id = 0`, `codebook_pad_token_id = 2050`, `codec_frame_rate = 12.5`, `codec_sample_rate = 24000`, `codec_codebook_size = 2048`, `codec_codebook_dim = 256`, `text_encoder_layers = 26`, `decoder_layers = 28`, `decoder_hidden_size = 2048`).
   - `InspectQwen3TtsConfig`: parses all 5 `Qwen/Qwen3-TTS-12Hz-*` variants (`0.6B-Base`, `0.6B-CustomVoice`, `1.7B-Base`, `1.7B-CustomVoice`, `1.7B-VoiceDesign`), correctly handling talker hidden sizes (`1024` for 0.6B vs `2048` for 1.7B), 28 talker layers, 5 code predictor layers, token IDs (`bos = 151672`, `eos = 151673`, `pad = 151671`), and speaker encoder configuration (`1024` or `2048` for Base models, `0` otherwise).
   - `InspectQwen3TtsTokenizerConfig`: parses `Qwen/Qwen3-TTS-Tokenizer-12Hz` `config.json` (`input_sample_rate = 24000`, `output_sample_rate = 24000`, `decode_upsample_rate = 1920`, `encode_downsample_rate = 1920`, `num_quantizers = 16`, `num_semantic_quantizers = 1`, `semantic_codebook_size = 4096`, `codebook_size = 2048`, `upsample_rates = [8, 5, 4, 3]`, `upsampling_ratios = [2, 2]`), verifying that the product of `upsample_rates` and `upsampling_ratios` strictly equals `decode_upsample_rate` ($8 \times 5 \times 4 \times 3 \times 2 \times 2 = 1920$).
   - `InspectKokoroConfig`: parses `hexgrad/Kokoro-82M` `config.json` (`hidden_dim = 512`, `style_dim = 128`, `n_mels = 80`, `n_token = 178`, `plbert_layers = 12`, `plbert_hidden_size = 768`, `istft_upsample_rates = [10, 6]`, `istft_hop_size = 5`, `istft_n_fft = 20`, and the 114-symbol UTF-8 `vocab` map).

2. **Test-Support English Phoneme Rule Table (not misaki) & IPA Tokenizer (`tests/support/`):**
   - `KokoroTokenizeIpa`: greedy longest-match UTF-8 symbol tokenizer over Kokoro's vocabulary map, wrapped with leading and trailing pad token `0` framing as required by Kokoro's architecture.
   - `KokoroEnglishToIpa`: test-support C++ English phoneme rule table (not misaki; D-010, zero Python dependency) mapping English words, digits, and punctuation into IPA characters present in Kokoro's vocabulary (including consonants, vowels, diphthongs, and script g `ɡ` U+0261).

3. **Dynamic Voice & Cloned Speaker Embedding Cache (`tests/support/`):**
   - `class SpeechVoiceCache`: thread-safe catalog for precomputed speaker embeddings and reference codec frames.
   - `UpsertVoice`, `FindVoice`, `ListVoiceNames`: runtime addition and retrieval without process restarts.
   - `GetOrComputeClonedVoice`: computes deterministic cache key `"cloned_<hex>"` using `base::Xxh3_128` over reference PCM bytes and reference text. On cache miss, computes an L2-normalized speaker embedding and reference codec frames; on hit, returns cached entry without recomputation (`docs/plan.md` lines 2343–2346).

4. **Priority First-Frame Streaming Schedule, CFG & Telemetry (`tests/support/`):**
   - `PlanQwen3TtsChunkSchedule`: schedules frame 0 as an immediate 1-frame high-priority chunk (`high_priority_first_chunk = true`, `1920` samples = `80` ms at 24 kHz) for minimum time-to-first-audio, followed by exponentially growing chunks (`2, 4, 8, ...` frames capped at `max_chunk_frames`) for optimal throughput.
   - `ApplyClassifierFreeGuidanceLogits`: doubled-row CFG logit combination (`uncond + guidance_scale * (cond - uncond)`).
   - `ComputeSpeechLatencyMetrics`: calculates `time_to_first_audio_ms`, `total_synthesis_ms`, `audio_duration_ms`, and Real-Time Factor ($\text{RTF} = \text{total\_synthesis\_ms} / \text{audio\_duration\_ms}$).

## Verification & Test Results

1. **Unit & Checkpoint Tests (`tests/unit/speech_pipeline_test.cc`):**
   - Verified `config.json` inspection of all 8 real archived TTS checkpoints on `/mnt/llm`:
     - `/mnt/llm/checkpoints/hf/BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-0.6B-Base@5d83992436eae1d760afd27aff78a71d676296fc/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b254389122332181a7c3db7f27e918eec64e3/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice@0c0e3051f131929182e2c023b9537f8b1c68adfe/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign@5ecdb67327fd37bb2e042aab12ff7391903235d3/config.json`
     - `/mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-Tokenizer-12Hz@7dd38ad4e9bad454aae9cd937d0cd577604fe229/config.json`
     - `/mnt/llm/checkpoints/hf/hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987/config.json`
   - Verified `KokoroEnglishToIpa` + `KokoroTokenizeIpa` round-trip across multi-word sentences, numbers, and vocabulary edge cases against real `Kokoro-82M` vocabulary.
   - Verified `SpeechVoiceCache` insertion, lookup, and deterministic XXH3 cloned voice caching with L2-normalized embedding.
   - Verified `PlanQwen3TtsChunkSchedule` priority first chunk and growing frame chunks.
   - Verified `ApplyClassifierFreeGuidanceLogits` and `ComputeSpeechLatencyMetrics`.

2. **Test Runs:**
   - `speech_pipeline_test`: 15 / 15 passed.
   - `audio_pipeline_test`: 9 / 9 passed.
   - `image_pipeline_test`: 25 / 25 passed.
   - `tools/llmp_headers.py`: passed (0 issues).
   - `tools/llmp_boundaries.py`: 780 files, 0 problems.
   - `git diff --check`: clean (0 whitespace/formatting errors).
