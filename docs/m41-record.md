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
  - Native `Qwen3-Reranker-0.6B` & `Qwen3Guard-Gen-0.6B` serving (`2990a6ad4`):
    real-weight `spark` parity (`3/3` ranking & flag agreement, `39/39`
    moderation category indicators, max rerank `|Δscore| = 0.00565`,
    moderation `2.387×` faster than Transformers; rerank `0.204×`, no D-142
    claim), cross-request batching, hang recovery, reclaim/503, 8,192-token
    approvals, and structural template role detection.
  - Multimodal `/v1/embeddings` protocol, multi-vector MaxSim & native
    `ColQwen2.5-v0.2` text query embeddings (`08c732539`): real-weight
    `spark-b` parity (`0.999430` min cosine, `0.0232` MaxSim error, H3 query
    speed `0.952×` vs Transformers including tokenization), response memory
    admission, per-request cancellation, disposable KV cleanup, and
    protocol-aware default selection.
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
  - Native audio codecs via LGPL-only FFmpeg 9.1 (`46790f4e7`): `flac`,
    Ogg `opus`, ADTS `aac`, and `m4a` speech encoding + compressed decode
    (`mp3`/`opus`/`flac`/`ogg`/`aac`/`m4a`/`wav`) across audio routes;
    `mp3` encoding honestly refused with HTTP 400.
  - Realtime top-priority scheduling (`RequestClass::kRealtime`, same-model
    & cross-model preemption) and connected-session residency priority
    (ref-counted `{llm, asr, tts}` protection across idle release, memory
    pressure, co-resident placement, and optional work, with last-resort
    D-007 reclaim fallback) (`2cae43f98`).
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
- **Workstation `cpu` preset (`08c732539`):** `6,251 / 6,251` passed, `0`
  failed (`7` expected skips: core-only media refusal, absent Qwen-Image
  composition, 5 GPU-only format groups).
- **`spark` (`spark-native`, `08c732539`):** `6,325` non-GPU passed (`9`
  verified skips) and `1,175` GPU passed (`2` verified skips, `6` disabled
  timing benchmarks), `0` failed.
- **`spark-b` (`spark-native`, `08c732539`):** `6,325` non-GPU passed (`9`
  verified skips) and `1,175` GPU passed (`2` verified skips, `6` disabled
  timing benchmarks), `0` failed.
- **M4.1-F5 (`2cae43f98`):** `546 / 546` workstation unit tests passed
  (`0` skipped, `0` failed), pinned Clang syntax checks passed on all
  modified CUDA serving TUs, `llmp_boundaries.py` (`1,309` files) and
  `llmp_literals.py` (`603` files) passed with `0` problems.

## Carried forward

- `mp3` speech encoding (requires bundling an external MP3 encoder; decode
  works natively, encode returns honest HTTP 400).
- True low-TTFA incremental compressed audio encoding during TTS synthesis
  (current streaming delivers chunks after full waveform encode).
- Native `ColQwen2.5` image encoder (needs Qwen2.5-VL windowed vision
  attention) and standalone `SigLIP` text encoder + learned-query pooling;
  `BAAI/bge-reranker-v2-m3` (XLM-RoBERTa encoder); `Qwen3-Reranker-0.6B`
  D-142 speed qualification (selected-logit head optimization).
- Native `pi` and `hermes` binary CLI runs (wire contracts verified live;
  upstream packages were not installed on the test hosts) and hardware GPU
  residency verification of `2cae43f98`.
- **Owner license note:** `vidore/colqwen2.5-v0.2` card README notes a
  Qwen RESEARCH LICENSE AGREEMENT conflict against the base card's
  Apache-2.0 tag (recorded in [licensing.md](licensing.md)).
