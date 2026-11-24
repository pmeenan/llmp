<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (Speech & TTS): Shared Latency Optimization & D-142 Qualification Report (2026-11-23)

This report records the shared-component/kernel optimizations, targeted before/after probes, and folded interleaved ABBA qualification gates under [D-142](../../decisions.md) on `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs, Ubuntu 24.04.5, NVIDIA 580.178.04) for:

1. **`qwen3-tts-12hz-0.6b-customvoice`** (`078430fb…`, `Qwen3TTSSpeechPipeline`) vs `qwen-tts 0.1.1` BF16 (`llmp-tts-reference:20261103@sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437`).
2. **`whisper-large-v3-turbo`** (`795c93a1…`, `WhisperForConditionalGeneration`) vs HF `transformers 5.22.1` F16 (`llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b`).

## 1. Shared Code Changes (D-107, Zero Model-Specific Hacks)

1. **Fused `llmp.snake_beta` activation kernel** (`src/ir/op_traits.inc`, `src/ir/decompose.cc`, `src/components/codec_blocks.cc`, `src/kernels/ggml/{llmp_ops.{h,cc},media_ops.cu,lower.cc,capabilities.cc,recipe_entries.inc}`):
   - Replaced the 5-pass unfused `snake.beta` chain (`exp(alpha)`, `exp(beta)`, `mul`, `sin`, `sqr`, `div`, `add` — 40.6% of codec GPU time in `p6a1-nsys2`) with a single `ir::FusedKind::kSnakeBeta` op lowered to `SnakeBetaKernel` (float4-vectorized along contiguous `plane`, computing `x + sin^2(exp(alpha)*x) / (exp(beta) + 1e-9)` in one memory pass) with `DecomposeSnakeBeta` fallback for CPU/non-CUDA backends.
   - Speeds up Qwen3-TTS codec decode by **1.20×–1.57×** (`C4` decode `0.226 s -> 0.150 s`, `medium` `0.066 s -> 0.043 s`, `long` `0.101 s -> 0.065 s`) while preserving exact SNR/log-mel parity (`Qwen3TtsCodecGpu.DecodesTheClipsWithinTheReferencesPrecisionSpread`).
2. **Removed redundant `b.Cont(k)` in `CrossAttentionEmit`** (`src/components/spatial_blocks.cc`, `src/ir/decompose.cc`):
   - Commit `298d5c28` had wrapped transposed `k` in `b.Cont(...)` inside `CrossAttentionEmit`, forcing a 30.7 MB/token transpose copy and disabling the `kv_transposed` path in `AttentionF32D64` (+0.75 ms/token regression on Whisper).
   - Moved `d.Packed(f32(d.s(1)))` into `Attention()` (`src/ir/decompose.cc`) so decomposed `Op::kAttention` still satisfies `!ggml_is_transposed(a)` without penalizing FlashAttention.
3. **Zero-copy persistent `self_kv` device port** (`src/runtime/engine_speech.cc`):
   - Eliminated per-window allocation, zero-fill, and 18.35 MB H2D upload of `port_bytes[6]` (`self_kv`) in the Whisper transcription loop; `cache.kv_update` writes `cur_pos` before self-attention and `FlashDecodeF32D64Kernel` skips `-INFINITY`-masked keys before reading K/V.
4. **Cached Whisper log-mel plan + contiguous Stage-1 DFT** (`src/chat/audio.cc`):
   - Added thread-safe `GetWhisperMelPlan` caching Hann window, sparse Slaney filterbank, and 2D Cooley-Tukey twiddle tables, and transposed the `x` matrix to `[m_fac, n_fac]` for unit-stride Stage-1 dot products (cutting log-mel host overhead to `1.9–14.2 ms` across 3.8 s–41.5 s clips).
5. **Higher occupancy for `FlashDecodeF32D64TransposedKernel`** (`src/kernels/ggml/attention_f32.cu`):
   - Increased `kWarps` from 8 (256 threads) to 16 (512 threads) per head block (4.5 KB shared memory) for cross-attention decode.
6. **Zero-copy single-row `ChannelRows`/`FromChannelRows` & joined single-row multi-owner `projection.spatial`** (`src/components/spatial.cc`):
   - Uses zero-cost `b.Reshape` when `width == 1 && height == 1 && images == 1` and the tensor is dense and owner-local (`layout == kDense && segment != kJoinedSegment`), eliminating 58 `Cont` kernels per decoder step at C1.
   - In `BuildSpatialStep`, when `owners.size() > 1` and all owners are single-row (`{1, 1, C, 1}`), steps component-by-component and joins identical-shape `projection.spatial` ops into one shared-weight `MatMul` across owners (cutting Whisper C2 decode from `~4.80 ms/step` to `3.58 ms/step` while keeping multi-pixel encoder stages owner-by-owner so encoder post-plan fusions stay intact).

## 2. Targeted Before/After Probes (`spark-b`, GB10)

### A. Qwen3-TTS Codec & End-to-End Probe (`track2-speech-base3` vs `track2-speech-opt1`, `--gpu`)

| Cell | Baseline RTF (`base3`, ticket 4041) | Baseline Decode | After `llmp.snake_beta` RTF (`opt1`, ticket 4048) | After Decode | Codec Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C1 tiny` | `0.3082` (`0.3205 s`) | `0.018 s` | **`0.2901`** (`0.3017 s`) | **`0.015 s`** | **`1.20×`** |
| `C1 short` | `0.2928` (`0.6325 s`) | `0.034 s` | **`0.2743`** (`0.5924 s`) | **`0.024 s`** | **`1.42×`** |
| `C1 medium` | `0.2875` (`1.2880 s`) | `0.066 s` | **`0.2685`** (`1.2030 s`) | **`0.043 s`** | **`1.53×`** |
| `C1 long` | `0.2762` (`1.8780 s`) | `0.101 s` | **`0.2836`** (`1.9285 s`) | **`0.065 s`** | **`1.55×`** |
| `C2 tiny+short` | `0.2173` (`0.7997 s`) | `0.059 s` | **`0.2216`** (`0.8154 s`) | **`0.044 s`** | **`1.34×`** |
| `C2 medium+long` | `0.1917` (`1.9480 s`) | `0.149 s` | **`0.1747`** (`1.7754 s`) | **`0.095 s`** | **`1.57×`** |
| `C4 all four` | `0.1479` (`2.2127 s`) | `0.226 s` | **`0.1365`** (`2.0419 s`) | **`0.150 s`** | **`1.51×`** |

### B. Whisper Per-Stage & Clip Progression (`track2-speech-base3` -> `opt1` -> `opt4`, `--gpu`)

| Clip | Baseline (`base3`, excl) | After `CrossAttn` + `self_kv` + `mel` (`opt1`, excl) | After `FlashDecode` + `ChannelRows` + C2 join (`opt4`, excl) | `opt4` Breakdown (`mel` / `step0` / `dec`) | Speedup (`base3 -> opt4`) |
| --- | ---: | ---: | ---: | --- | ---: |
| `lights.wav` (`lang=en`) | `0.129 s` | `0.110 s` | **`0.106 s`** | `2.46 / 64.40 / 39.18 ms` (`2.449 ms/step`) | **`1.22×`** |
| `library.wav` | `0.196 s` | `0.159 s` | **`0.151 s`** | `4.55 / 62.51 / 83.82 ms` (`2.395 ms/step`) | **`1.30×`** |
| `library.48k.wav` | `0.256 s` | `0.222 s` | **`0.214 s`** | `4.41 / 63.13 / 84.52 ms` (`2.415 ms/step`) | **`1.20×`** |
| `forecast.wav` | `0.256 s` | `0.207 s` | **`0.198 s`** | `7.27 / 62.85 / 127.81 ms` (`2.411 ms/step`) | **`1.29×`** |
| `garden.wav` | `0.451 s` | `0.358 s` | **`0.344 s`** | `12.82 / 63.88 / 266.31 ms` (`2.399 ms/step`) | **`1.31×`** |
| `garden+forecast.wav` | `0.712 s` | `0.575 s` | **`0.550 s`** | `14.24+5.54 / 64.24+63.44 / 301.04+100.08 ms` | **`1.29×`** |
| `c2_lights+library` | — | — | `0.317 s` (`opt5b` func: `0.292 s`) | `opt4`: `18.20 / 172.47 / 125.41 ms` (`3.583 ms/step`) | — |

## 3. End-to-End Interleaved ABBA Verification (`track2-speech-abba1`, `tools/parity_gate.py`)

Folded exclusive `--gpu` job **`track2-speech-abba1`** (ticket `4094`, `rc 0`, page cache dropped, `spark-b`, 2026-11-23) ran both models in interleaved paired blocks:

- **Qwen3-TTS (2 paired blocks: `A1 -> B1 -> B2 -> A2`)**: `qwen3_tts_talker_golden.sh time` (`qwen-tts 0.1.1` BF16) vs `qwen3_tts_speech_gpu_test --gtest_filter=Qwen3TtsSpeechGpu.SpeechTimes`.
- **Whisper (3 paired blocks: `A1 -> B1 -> B2 -> A2 -> A3 -> B3`)**: `hf_whisper_ref.py --warmup --c2` (`transformers 5.22.1` F16) vs `whisper_gpu_test --gtest_filter=WhisperGpuTest.TranscribesRealSpeechAndBatches`.

Ratio convention (`tools/parity_gate.py`, `metric=latency`): `ref / llmp`, so `> 1.000×` means `llmpalooza` is faster.

### A. `qwen3-tts-12hz-0.6b-customvoice` — **D-142 `QUALIFIED`** (`PerformanceStatus::kQualified`)

| Cell | Phase | Native RTF (b1 / b2) | Codec Decode (b1 / b2) | Ref RTF (a1 / a2) | Ratio (geomean) | 95% CI | Spread | D-142 Status |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `C1_tiny` | `c1` | `0.2920 / 0.3010` | `0.015 / 0.015 s` | `0.5521 / 0.5496` | **`1.8581×`** | `[1.4882, 2.3201]` | `0.0649` | **`faster`** |
| `C1_short` | `c1` | `0.2763 / 0.2874` | `0.024 / 0.024 s` | `0.5416 / 0.5394` | **`1.9179×`** | `[1.4552, 2.5278]` | `0.0834` | **`faster`** |
| `C1_medium` | `c1` | `0.2704 / 0.2737` | `0.043 / 0.042 s` | `0.5374 / 0.5345` | **`1.9701×`** | `[1.7612, 2.2037]` | `0.0347` | **`faster`** |
| `C1_long` | `c1` | `0.2722 / 0.2723` | `0.064 / 0.064 s` | `0.5363 / 0.5333` | **`1.9644×`** | `[1.8916, 2.0400]` | `0.0117` | **`faster`** |
| `C2_tiny+short` | `c2` | `0.2126 / 0.2127` | `0.043 / 0.043 s` | `0.3562 / 0.3535` | **`1.6687×`** | `[1.5833, 1.7588]` | `0.0138` | **`faster`** |
| `C2_medium+long` | `c2` | `0.1750 / 0.1753` | `0.095 / 0.095 s` | `0.3092 / 0.3070` | **`1.7591×`** | `[1.6653, 1.8581]` | `0.0152` | **`faster`** |
| `C4_all_four` | `c4` | `0.1369 / 0.1470` | `0.151 / 0.151 s` | `0.2383 / 0.2367` | **`1.6742×`** | `[1.0205, 2.7466]` | `0.1305` | **`faster`** |

- **`tools/parity_gate.py` verdict:** **`QUALIFIED`** (`7/7` cells `faster`, 95% two-sided CI lower bound `> 1.000×` on every cell). Updated `qwen3-tts-12hz-0.6b-customvoice` in `src/runtime/approvals.cc` to `PerformanceStatus::kQualified`.

### B. `whisper-large-v3-turbo` — **D-142 `NOT_QUALIFIED`** (remains `PerformanceStatus::kSlower`)

All 6 clips and C2 batch produced character-for-character identical transcripts to HF `transformers` (`0.0000` WER vs HF reference across every arm).

| Cell | Phase | Native wall (b1 / b2 / b3) | Ref wall (a1 / a2 / a3) | Ratio (geomean) | 95% CI | Spread | D-142 Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `lights.wav` | `c1_wall` | `0.106 / 0.107 / 0.107 s` | `0.1151 / 0.1072 / 0.1048 s` | `1.0214×` | `[0.8927, 1.1686]` | `0.1064` | `unresolved` |
| `library.wav` | `c1_wall` | `0.155 / 0.155 / 0.157 s` | `0.1584 / 0.1573 / 0.1613 s` | **`1.0214×`** | `[1.0059, 1.0371]` | `0.0125` | **`faster`** |
| `library.48k.wav` | `c1_wall` | `0.218 / 0.217 / 0.218 s` | `0.4571 / 0.3565 / 0.3544 s` | **`1.7758×`** | `[1.2418, 2.5394]` | `0.4711` | **`faster`** |
| `forecast.wav` | `c1_wall` | `0.201 / 0.202 / 0.205 s` | `0.2151 / 0.2089 / 0.2131 s` | **`1.0478×`** | `[1.0009, 1.0969]` | `0.0360` | **`faster`** |
| `garden.wav` | `c1_wall` | `0.349 / 0.350 / 0.351 s` | `0.3762 / 0.3737 / 0.3742 s` | **`1.0706×`** | `[1.0548, 1.0866]` | `0.0118` | **`faster`** |
| `garden+forecast.wav` | `c1_wall` | `0.559 / 0.559 / 0.562 s` | `0.5987 / 0.5976 / 0.5976 s` | **`1.0678×`** | `[1.0579, 1.0778]` | `0.0077` | **`faster`** |
| `c2_lights+library` | `c2_wall` | `0.265 / 0.259 / 0.268 s` | `0.2067 / 0.2019 / 0.1991 s` | `0.7673×` | `[0.7158, 0.8225]` | `0.0371` | `slower` |

- **Progress vs baseline:** Every single C1 clip now has a geometric mean ratio `>= 1.0214×` (5 of 6 strictly `faster` with 95% CI > `1.000×`, `lights.wav` `1.0214×` `unresolved` due to HF a1 variance).
- **Remaining blocker (`c2_lights+library`, `0.7673×`):** At C2, `BuildSpatialStep` runs the 32-layer Whisper encoder owner-by-owner (reading 1.27 GB of encoder weights twice across 384 GEMMs, `~125 ms`) because component-by-component joining on multi-pixel stages currently breaks `next_real(i)` encoder fusions (`llmp.mlp_gelu_f16`, `llmp.transpose_add_transpose`, `llmp.layer_norm_affine`), whereas HF batches `[2, 1500, 1280]` (`~95 ms`, 192 GEMMs). Closing Whisper C2 requires batch-dimension (`images=2`) preservation through encoder fusions plus F16 `cross_kv` / multi-row `mmvf_fused` decode. Per D-142, `whisper-large-v3-turbo` remains `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.

## 4. Verification & Static Checks

- **Functional tests (`spark-b`, `cross` binaries):**
  - `whisper_test` (`8/8` passed), `approvals_test` (`7/7` passed, re-verified after `approvals.cc` update), `qwen3_tts_codec_gpu_test` (`6/6` passed, including SNR/log-mel parity and batch identity), `qwen3_tts_speech_gpu_test` (`9/9` passed: 5/8 in `track2-speech-verify1`, `ControlTokenTextInTheInputStaysText` in `track2-speech-verify2`, `TheRoutesBatchAnswersEachMember` in `track2-speech-verify3`, `CodesPastOneCodecChunkDecodeInChunks` in `track2-speech-verify4`, and `SpeechTimes` in `track2-speech-abba1`).
  - `whisper_gpu_test`: passed in `track2-speech-opt5b` and all 3 ABBA arms of `track2-speech-abba1` (`0.0000` WER vs HF ref on all 6 clips + C2 batch parity).
- **Static checks (workstation):** `git diff --check`, `python3 tools/llmp_boundaries.py` (`952 files, 0 problem(s)`), `python3 tools/llmp_headers.py`, and SDK `clang-format --dry-run --Werror` on all touched hunks (clean).
