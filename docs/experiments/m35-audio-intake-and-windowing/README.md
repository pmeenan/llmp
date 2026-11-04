<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 33: M3.5 Audio Intake Header Bounds, 30-Second Window Splitting, Log-Mel Filterbank & 24 kHz WAV Encoding (`m35-audio-intake-and-windowing`)

> **Status (slice 0h, 2026-11-03):** `src/model/audio_pipeline.{h,cc}` moved to `tests/support/audio_pipeline.{h,cc}` in slice 0g and is test support only: the WAV windowing, resampling and log-mel code is not wired to any route and the log-mel is not checked against HF's feature extractor (its golden had no generator and was deleted). `InspectWavHeader` and `EncodeWavPcm16` used by the routes are in `src/base/media.{h,cc}`. Native host preprocessing checked against the reference processor is owed (`C8`).

## Protocol & Provenance
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2213–2218: Audio intake for Gemma 4 / multimodal carrier: 16 kHz, 128 mels, 30 s per encoder window. Longer audio is split into windows, not refused (D-102).
  - `docs/plan.md` lines 2219–2226 & 2404–2406: Pre-decode bounds checking for media intake; inputs past byte or duration bounds are refused before any decode.
  - `docs/plan.md` lines 2290–2300: `/v1/audio/speech` response generation at 24 kHz.

## Design & Implementation

1. **Pre-Decode Audio Header Inspection (`InspectWavHeader`):**
   - Implemented in `src/model/audio_pipeline.h` and `src/model/audio_pipeline.cc`.
   - `AudioHeaderInfo`: captures `format` (`"wav"`), `sample_rate`, `channels`, `bits_per_sample`, `audio_format` (1 = PCM, 3 = IEEE Float), `num_frames`, `data_offset`, `data_bytes`, and helper `duration_seconds()`.
   - Validates RIFF `WAVE` structure, scanning `fmt ` and `data` chunks with 2-byte RIFF word alignment and overflow-safe bounds checks (`std::size_t{chunk_len} > bytes.size() - payload`).
   - Supports PCM 16-bit, 24-bit, 32-bit (`audio_format == 1`), WAVE_FORMAT_EXTENSIBLE (`0xFFFE`), and IEEE float 32-bit (`audio_format == 3`).
   - Refuses zero sample rate, zero channels, zero frames, truncated headers, or inputs exceeding `max_bytes` or `max_duration_seconds` **before decoding any audio samples**.

2. **WAV Decoding, Downmixing, Resampling & 30s Window Splitting (`DecodeAndWindowWav`):**
   - Calls `InspectWavHeader` first to enforce pre-decode bounds.
   - Decodes PCM16 (`val / 32768.0f`), PCM24 (sign-extended `val / 8388608.0f`), PCM32 (`val / 2147483648.0f`), or Float32 samples, clamping to $[-1.0, 1.0]$.
   - Multi-channel audio is downmixed to mono by averaging channel samples across each frame.
   - Resamples linearly to `config.target_sample_rate` (16 kHz default) when source sample rate differs.
   - Splits the mono sample stream into contiguous windows of `window_samples = llround(target_sample_rate * window_seconds)` (480,000 samples for 30 s at 16 kHz), keeping the final partial window without refusal per D-102.

3. **128-Bin Slaney Log-Mel Spectrogram Feature Extraction (`BuildMelFilterbank` & `ComputeLogMelSpectrogram`):**
   - `MelConfig`: `sample_rate = 16000`, `n_fft = 400`, `hop_length = 160`, `win_length = 400`, `n_mels = 128`, `f_min = 0.0f`, `f_max = 8000.0f`, `log_floor = 1e-10f`.
   - `BuildMelFilterbank`: generates an $[n\_mels \times (n\_fft / 2 + 1)]$ ($128 \times 201$) triangular filterbank in Slaney scale with area normalization ($enorm = 2.0 / (f_{m+2} - f_m)$).
   - `ComputeLogMelSpectrogram`: applies a periodic Hann window, computes the DFT power spectrum using precomputed twiddle factor tables, applies the mel filterbank, and computes $\log_{10}(\max(energy, log\_floor))$, yielding $[num\_frames \times n\_mels]$ features.

4. **24 kHz 16-Bit PCM WAV Encoder (`EncodeWavPcm16`):**
   - Clamps float samples in $[-1.0, 1.0]$ to signed 16-bit PCM little-endian values.
   - Wraps audio in a canonical 44-byte RIFF `WAVE` header at configured `sample_rate` (default 24 kHz) and `channels` (default 1) for `/v1/audio/speech` responses.

## Verification & Test Results

The suite in `tests/unit/audio_pipeline_test.cc` validates 9 tests across all spike specifications:
- `EncodeInspectDecodeRoundTrip16kHz` and `EncodeInspectDecodeRoundTrip24kHz`: end-to-end PCM16 encoding, header inspection, and decoding round-trip within float quantization precision ($\le 10^{-4}$).
- `RefusesPastMaxBytesBoundBeforeDecode` and `RefusesPastMaxDurationBoundBeforeDecode`: verified that inputs exceeding configured limits are rejected before sample decode.
- `RefusesCorruptOrTruncatedHeaders`: verified rejection of truncated RIFF headers, non-WAVE identifiers, and truncated chunk payloads.
- `SplitsLongAudioInto30SecondWindowsPreservingPartial`: a 75-second audio clip at 16 kHz splits into 3 contiguous windows ($[0..30\text{s}]$, $[30..60\text{s}]$, $[60..75\text{s}]$, sizes 480000, 480000, 240000 samples) without refusal.
- `DownmixesStereoToMonoAndResamples`: 2-channel 24 kHz audio downmixed and linearly resampled to 16 kHz mono.
- `BuildMelFilterbankProduces128x201Bins`: filterbank geometry ($128 \times 201$), non-negative weights, and positive band energies verified.
- `LogMelSpectrogramCaptures440HzPeak`: 440 Hz sine wave spectrogram verified with peak energy concentrated in mel bins 18–19.

Test command output:
```
[==========] Running 9 tests from 1 test suite ran. (22 ms total)
[  PASSED  ] 9 tests.
boundary check: 765 files, 0 problem(s)
```
Existing `image_pipeline_test` passed 25 of 25 tests without regression.
