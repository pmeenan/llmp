<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4.1 record — Universal backend API, model support & scheduling

## Summary of outcomes

M4.1 closed 2026-12-25. It closed the protocol, endpoint, audio/realtime,
retrieval/moderation, and local-scheduling gaps needed to operate llmpalooza
as a universal local AI backend across agentic, coding, voice, RAG, desktop,
and creative clients.

## Landed streams and evidence

- **Part A — Agentic, coding & evaluation completeness:**
  - Tool-result images (`input_image`) on `/v1/responses`, assistant
    prefill/continuation turns, and `POST /tokenize` + `POST /detokenize`
    (`0a61df0b5`).
  - Sampling penalties (`presence_penalty`, `frequency_penalty`,
    `repetition_penalty`), `logit_bias`, `typical_p`, `dry_multiplier`, and
    xgrammar `regex`/`choice`/`grammar` structured outputs (`7c9ad1051`).
  - OpenAI Predicted Outputs (`prediction` wired into M3.9 history-copy
    verification), `n > 1` shared-prefix batching, and `pi` / `hermes`
    client-config presets (`4e43a4226`).
  - Persistent `WS /v1/responses` multi-turn WebSockets (`1aab4c05b`).
- **Part B — Local ecosystem, files, batches, retrieval & moderation:**
  - Full Ollama inference subset: `POST /api/chat`, `POST /api/generate`,
    `POST /api/embed`, `GET /api/ps` (`1aab4c05b`).
  - Files API (`/v1/files` + `file_id` across Chat, Responses, Messages,
    Batches), OpenAI Batch API (`/v1/batches`, background-scheduled), and
    extended `/sdapi/v1/{samplers,schedulers,progress,interrupt,interrogate}`
    (`d4de376e8`).
  - Rerank & moderation wire routes (`/v1/rerank`, TEI `/embed` & `/rerank`,
    Cohere `/v2/embed` & `/v2/rerank`, `/v1/moderations`) (`708559023`).
  - ComfyUI custom-node bridge (`tools/comfyui_llmp/`), separate-process
    Wyoming adapter (`tools/llmp_wyoming.py`), and opt-in LAN mDNS
    (`client.mdns`, off by default) (`dbcfbad9f`).
  - Native `Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-v2-m3`, and
    `Qwen3Guard-Gen-0.6B` serving (`2990a6ad4`, `497b50c70`, `ee6e6d65a`):
    real-weight `spark` parity (`3/3` ranking & flag agreement, `39/39`
    moderation category indicators, max `|Δscore|` `0.00565` Qwen3 /
    `0.000428` BGE vs FP32 Transformers), native SentencePiece Unigram
    tokenization & declarative XLM-RoBERTa mapping, selected-label `lm_head`
    (`5.72×` Qwen3 speedup; `1.12×–1.62×` vs Transformers), cross-request
    batching, hang recovery, `capacity_refused()` relieve/retry/split,
    document-only truncation, and 8,192-token approvals. Both rerankers are
    honestly marked `kSlower` against `vLLM` under D-142
    ([model-support.md](model-support.md)).
  - Multimodal `/v1/embeddings` protocol, multi-vector MaxSim, single
    prepared `SigLIP` dual-encoder artifact, and native `ColQwen2.5-v0.2`
    text + image embeddings (`08c732539`, `0fe66fd75`, `35dba479b`):
    production HTTP dispatch for inline data URLs, `/v1/files` `file_id`,
    and mixed text+image batches across `/v1/embeddings`, TEI `/embed`, and
    Cohere `/v2/embed`, truthful `/v1/models` modality discovery, and
    real-weight `spark-b` HTTP parity (`SigLIP`: `0.999999959` text /
    `0.99999999996` image cosine, `0.0000127` cross-modal error, `1.3695×`
    image ABBA; `ColQwen2.5`: `0.999430`–`0.999502` query /
    `0.984894`–`0.984911` image cosine, `0.000194`–`0.002059` MaxSim error,
    max excess cosine loss `0.000870 <= 0.005` under D-151). Both are
    honestly marked `kSlower` overall pending D-142 tuning.
- **Part C — Voice, audio codecs & Realtime:**
  - Streaming TTS (`stream: true`), playback `speed`, STT `word`/`segment`
    timestamps, `srt`/`vtt`, streaming transcription, and
    `POST /v1/audio/translations` (`b456d8174`).
  - OpenAI `WS /v1/realtime` duplex protocol with composed ASR→LLM→TTS,
    tool calling, and barge-in (`cef976b7a`).
  - Native `Silero VAD v5.1.2` C++23 evaluator (`2eda60ed5`, MIT weights
    archived on NAS): `2.44e-06` max error across 1,923 real-speech/silence
    frames vs official Python wrapper (`5.66e-07` on 167-frame golden),
    bounded per-tick I/O evaluation, automatic commits, and barge-in.
  - Native audio codecs via LGPL-only FFmpeg 9.1 + owner-approved LAME 3.100
    in optional `media` (`46790f4e7`, `eba1f3ef4`): `mp3`, `flac`, Ogg
    `opus`, ADTS `aac`, and `m4a` speech encoding + compressed decode
    (`mp3`/`opus`/`flac`/`ogg`/`aac`/`m4a`/`wav`) across audio routes, plus
    incremental sentence-level low-TTFA streaming TTS for PCM, MP3, ADTS AAC,
    and chained Ogg Opus (WAV/FLAC/M4A remain whole-file buffered).
  - Realtime top-priority scheduling (`RequestClass::kRealtime`, same-model
    & cross-model preemption) and connected-session residency priority
    (ref-counted `{llm, asr, tts}` protection across idle release, memory
    pressure, co-resident placement, and optional work, with last-resort
    D-007 reclaim fallback, hardware-verified on `spark` in `497b50c70`:
    evicted 373 ordinary weight extents / 746 MiB while retaining connected
    Realtime weights) (`2cae43f98`, `497b50c70`).
- **Part D — Fast-mode exploration → `service_tier` scheduling & `detail: "low"`:**
  - [Cross-GPU fast-mode exploration](experiments/m41-fast-mode-exploration.md)
    (`4338e323c`) across `sm_86`, `sm_89`, and `sm_121a` (10 models, 8
    families, 1K–32K, C1 & C4) showed W4A4 already runs by default on GB10
    and no runtime precision/KV/recurrent/indexer knob delivered a consistent
    cross-phase win.
  - Per owner direction (2026-12-25), removed fast-mode plumbing, wired
    OpenAI `service_tier` (`priority`/`scale`/`default`/`auto`/`flex`) into
    scheduler queue ordering, cohort admission, and starvation aging, and
    added `detail: "low"` for both images (auto-enabling JPEG
    `reduced_decode`) and videos (halving FPS + per-frame pixel cap)
    (`72d2114f7`).

## Closeout verification (2026-12-25)

- **Live Spark client & feature acceptance (`c9036c719`, [report](experiments/m41-live-acceptance.md)):**
  `36 / 36` live probes passed on `spark` across Pi/Hermes wire loops,
  Ollama endpoints, OpenAI Responses WS / Chat / files / batches / tokenize,
  live `Qwen3-Reranker-0.6B` & `Qwen3Guard-Gen-0.6B`, Realtime Silero VAD,
  audio codecs, and ComfyUI / Wyoming bridges.
- **Workstation `cpu` preset (`ec02699ea`):** `6,265 / 6,265` passed, `0`
  failed (`7` expected skips: core-only media refusal, absent Qwen-Image
  composition, 5 GPU-only format groups; Silero VAD passed).
- **`spark` (`spark-native`, `ec02699ea`):** `6,354` non-GPU passed (`3`
  verified skips) and `1,175` GPU passed (`2` verified skips, `6` disabled
  timing benchmarks), `0` failed (Silero VAD passed; `7,529` total).
- **`spark-b` (`spark-native`, `ec02699ea`):** `6,354` non-GPU passed (`3`
  verified skips) and `1,175` GPU passed (`2` verified skips, `6` disabled
  timing benchmarks), `0` failed (Silero VAD passed; `7,529` total).

## Open follow-ups (non-blocking)

- D-142 performance optimization for cross-encoder rerankers (`Qwen3-Reranker`
  and `BGE-reranker-v2-m3` vs `vLLM`: concurrent prefill, BGE TF32/F16 under
  D-151, shape bucketing) and multimodal retrieval encoders (`SigLIP` text
  and `ColQwen2.5` vs in-process Transformers; multi-resolution real-image
  and concurrent-batch HTTP parity).
- Native `pi` and `hermes` binary CLI runs (wire contracts verified live
  6/6; upstream packages were not installed on the test hosts).
- **Owner license notes:**
  - `vidore/colqwen2.5-v0.2` card README notes a Qwen RESEARCH LICENSE
    AGREEMENT conflict against the base card's Apache-2.0 tag (recorded in
    [licensing.md](licensing.md)).
  - `LAME 3.100` (`LGPL-2.0-or-later AND LGPL-2.1-or-later`, with `fft.c`
    provenance note) approved by owner on 2026-12-25 for the optional `media`
    module (recorded in [licensing.md](licensing.md)).
