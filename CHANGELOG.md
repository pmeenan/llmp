<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

All notable changes to llmpalooza are recorded here, in the format of
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/). Llmpalooza
follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) and
stays at 0.x, where a minor release may break compatibility, until 1.0
(D-062). A change to a public surface names its version bump here.

## [Unreleased]

- Inference v1 accepts mixed text and image embedding batches with inline
  image data or uploaded file IDs. Model discovery lists embedding modalities.
  SigLIP now imports both encoders and its tokenizer together (minor release).

- BGE Reranker v2 M3 now scores query/document pairs on the OpenAI-compatible,
  TEI and Cohere rerank routes, with batched requests and document truncation.

- Qwen3 reranking projects only the requested labels and reuses short-prompt
  execution plans across requests.

- Inference v1 schedules Realtime turns ahead of HTTP priority work and
  favors keeping connected sessions’ models in memory (minor release).

- Inference v1 Realtime supports optional Silero v5.1.2 server VAD,
  automatic speech commits and barge-in via `LLMP_VAD_MODEL`.
- Inference v1 adds compressed file input for transcription, translation and
  Realtime, and FLAC, Ogg Opus, ADTS AAC and M4A speech output with the media
  module (minor release). The media module also encodes MP3. Streaming PCM,
  MP3, ADTS AAC and Ogg Opus deliver the first sentence while later sentences
  are still pending.
- Added native Qwen3 pair reranking and single-user Qwen3Guard moderation on
  the existing inference routes.
- Inference v1 accepts structured `{"text":"…"}` items on `/v1/embeddings`;
  text-only models reject image references with HTTP 400, and ColQwen2.5 text
  queries return one normalized float vector per token as nested rows in
  `data[].embedding` (minor release).

Inference v1 uses OpenAI `service_tier` for local scheduling and reports
the effective tier in Chat and Responses. Both routes support low-detail
image and video input, including file IDs. Removed fast-mode aliases and
the Anthropic speed extension (minor release).

Inference v1 adds speech voice names and native sample rates to model listings.
ComfyUI custom nodes and a separate Wyoming adapter use the HTTP API.
Node configuration v2 adds opt-in IPv4 LAN discovery with `client.mdns`.

Inference v1 adds `WS /v1/realtime` for stateful text and function calls,
manual audio turns with configured ASR and TTS, and barge-in cancellation.

Inference v1 adds chunked WAV/PCM speech, playback speed, transcription SSE,
backend-supplied timestamps and a capability-gated multipart route for English translation at
`POST /v1/audio/translations` (minor release).

Inference v1 adds TEI and Cohere v2 text embeddings, rerank routes for
Jina/vLLM, TEI and Cohere, and OpenAI text moderation. Rerank and moderation
require compatible backends. Native model qualification remains pending.

Inference v1 adds private Files uploads and media references, background
JSONL Batches, and SD WebUI discovery, progress, interrupt and captioning.

Inference v1 adds persistent stateless Responses WebSockets and Ollama
chat, generation, embedding and active-model routes.

Inference v1 adds Chat Completions text predictions with token usage,
indexed multi-choice responses and streams, and Pi and Hermes client presets.


Inference v1 adds generated-token penalties, logit bias, typical and DRY
sampling, and regex, choice and GBNF constraints to Chat Completions and Responses.

Inference v1 adds Responses tool-result images, assistant text continuation
on native Qwen 3.8 and Gemma 3/4 chat templates, and prompt inspection via
`POST /tokenize` and `POST /detokenize`.

Model settings now list the requested device placement and whether it came
from configuration or the automatic default.

The development pair now fuses shifted DeepSeek HC normalization,
overlaps worker preparation for paged rows and fuses GLM NVFP4
stacked, per-expert-scaled SwiGLU. [Wave 7G measurements](docs/experiments/m4-wave7-roofline.md#throughput)
show shorter DeepSeek chunk pauses and higher GLM prefill rates.
DeepSeek throughput varied across runs.

The development pair now partitions shifted Sinkhorn layers and measures
short-prefill plan storage at startup. This fixes DeepSeek-V4.1 startup
and a DSpark refusal on the next prompt after warmup
([Wave 7E](docs/experiments/m4-wave7-roofline.md#wave-7e-verification)).

The development pair now keeps merged latent MLA KV-B weights whole on
each rank and slices them for local heads. GLM-5.3 NVFP4 completes four
concurrent 8K prompts with default MLA and 1,024-row chunks
([Wave 7C measurements](docs/experiments/m4-wave7-roofline.md)).

Documented [two-Spark verification](docs/experiments/m4-wave6-exit.md)
for the opt-in development pair, including the distinction between flexible
imports and the earlier rank-specific EXL3 results.

Fixed flexible imports of packed projections with shared signs and paired
startup when the pipeline comes from a runtime placement. Chat rendering
now accounts for separators between images and text in its memory budget.
Hyper-connections convert BF16 mixing parameters before taking F32 views.
TP placement keeps weights borrowed by another stage whole so a replicated
drafter can use the target output head.

Imports now use a flexible cell index. Use `--shard tp2|ep2|pp2|hybrid`
with `--rank R|all` to publish subsets. Model aliases accept a `placement`
setting. Expert pages can span multiple shards. External Engram head
ranges use `segments`. Re-import older sliced rank artifacts.

New `--tp` imports prefer column shards when MoE splits tie on traffic.
The experimental pair can also load the earlier expert-first assignments.
EXL3 routed matrix products now support CUDA graph replay.

The experimental `dev_pair` protocol now coordinates speculative drafts,
verification and rollback. Both ranks lower steps concurrently and compare
schedules before execution. Both ranks must use `llmp-dev-pair/4`.

Added experimental per-alias `indexer_precision = "fp4"` for sparse index
scoring. The default remains `"f16"`.

Added import mappings for GLM-5.3 Flash NextN and vision, DeepSeek-V4.1
EXL3 vision, the DeepSeek 1214 GGUF backbone, projector and DSpark drafter,
and parsing for the 1214 DSML tool template.

Added optional per-model `yoco_keep_rows` for approximate YOCO prompt
truncation (minor configuration addition). Exact pruning remains the default.

Added the optional, disabled-by-default `[dev_pair]` configuration for M4
development on a trusted direct link (unencrypted control protocol).
Protocol v2 supports experimental two-rank RoCE text generation and
coordinated conversation spill and restore for tensor-parallel artifacts.

Fixed paired EXL3 execution for grouped attention and expert routing.
DeepSeek-V4.1 EXL3 imports can resolve omitted external Engram tables from
the pinned archive and serve each rank's hash heads on the development pair.

Added optional `llmp import --tp N` or `--topology FILE` with `--rank all|R`
for independently verifiable rank artifacts (minor CLI addition).

**Pre-M4 B6, Muse Glimmer 1.5 BF16 roofline & joined prefill (2026-12-23).**
Retiled compact BF16 MMA through `M = 64` with horizontal sibling projections,
multi-row grouped `D = 128` owner attention (`ratio = 16`, `rows <= 16`),
fused unweighted `RMSNorm + NeoX RoPE (+ Scale)`, two-stage small TopK, and
cancellation-safe 1-pass logit softcap. Fixed joined-prefill setup sizing and
shared activation growth inside VA reservations, added multi-slot tail-drain
graph prewarm, and scoped full-block anchor-drafter scheduling to
half-precision dense targets (`<= 64` verify rows). Against
`llmp-sglang-reference:20261207` (`n = 5` swap ABBA, `256` tokens), Muse 1.5
BF16 + DFlash-2 closed all slower cells (`4 faster, 2 parity, 6 unresolved,
0 slower`; `c4_1k_prefill 1.0343×`, `c4_8k_decode 1.0327×`, `c1_1k_decode
1.1392×`; remains `NOT_QUALIFIED` with `approvals.cc` unchanged). See
`docs/experiments/prem4-muse15-b6/README.md`.

**Conversation restore and EXL3 batching (2026-12-23).** Small drafter
states can spill into a whole block. Restarting a conversation restores
the feature positions needed for speculative decoding. Older spill records
without feature positions are discarded and recomputed. EXL3 split-K GEMM
now sums partial results in the same order across batch sizes. Qwen3.8
again uses its fused PLE gate with a value of 0.5 at zero.

**Pre-M4 E7, routed decode (2026-12-23).** TFQ6 now reuses quantized
activations across routed projections. Low-rate EXL3 experts use a smaller
mixed-rate kernel. [GB10 measurements](docs/experiments/prem4-dsv41-e7/README.md)
show faster routed decode for both formats at one, two and four tokens.
TFQ6 generated different greedy sequences from the baseline on both
DeepSeek-V4.1 Flash prompts.

**Pre-M4 A5, speculative decode (2026-12-23).** Explicit `speculation = false`
and `--plain` now disable history copies even without a drafter. Omitting the
setting preserves automatic history proposals. Cold MoE verify probes
prefer balanced waves and periodically try partial matches. History-only
models prewarm short-context batch graphs and joined prefill plans.
[Nano FP8 and NVFP4 qualified](docs/experiments/prem4-nemotron-a5/README.md)
against vLLM 0.35.0rc1 with C4 decode at 1.0190× and 1.0142× respectively.
Both reached C4 wall parity. Two NVFP4 greedy checks differed from solo.

**Pre-M4 B5, Muse Glimmer 1.5 30B (`Q4_K` + DFlash-2) serving qualification, vectorized multi-row `fractional_q4` W4A8/W4A16 kernels, and long-context 4-bit GQA verify routing (2026-12-23).** Qualified and approved `Muse-Glimmer-1.5-30B-GGUF` (`Q4_K` target `muse-glimmer-1.5-30b-q4_k` + `Q4_K` 5-layer DFlash-2 drafter `dflash2-muse-glimmer-1.5-30b-q4_k`, `max_context = 16,384`, `max_slots = 4`, `kQualified` in `src/runtime/approvals.cc`: `18/18 faster`, `1.3590–3.0500×` vs `llmp-llamacpp-reference:20261207` + DFlash-2 across C1 `n=3` and C2/C4 `n=5` interleaved ABBA on GB10, `greedy_ok=true`, `cache_n_violations=0`). Added capability-gated multi-row `fractional_q4` (`group = 256`) W4A8 kernels (`QuantizeFracQ4G256A8Kernel`, single-row `FracQ4G256W4A8GemvKernel`, narrow-projection 16-way K-split `FracQ4G256W4A8SplitKKernel`, sub-warp `dp4a` `FracQ4G256W4A8VecKernel` / `FracQ4G256W4A8VecMultiKernel`, and SM80+ 3-stage `cp.async` + `m16n8k32.s8` `FracQ4G256W4A8MmaKernel` with fused SwiGLU/GeGLU and `0.0F` bit-for-bit D-092 row invariance, reaching `93.84 TFLOPS` on GB10 and speeding up `muse15-int4 + DFlash-2` by `1.19–1.37×` prefill and `1.72–3.17×` decode in `n=3` ABBA vs baseline), vectorized W4A16 `fractional_offset` `FracQ4G256W4A16F32VecKernel` / `VecMultiKernel` + BF16/F16-scale `AffineDensePipe` support, and non-prefill `QuantVerifyGqaKernel` routing at `read >= 32,768` (`2..16` decode/verify rows, `gqa >= 8`, `!biased_scores`). Additive model approval and kernel optimizations; no public API change.

**Pre-M4 Stream E6: DeepSeek-V4.1-Flash-1214 single-Spark GB10 bring-up (unqualified, 2026-12-23).** Brings up live single-Spark GB10 import, `llmp verify`, and generation smoke (`kUncountedMargin = 6.0 GiB` intact) for `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-{1.15bpw,1.00bpw}` and `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c7` with shared shard-less external Engram tables (`O_DIRECT` row paging). Adds `.tffp6` and `.tfq6` to `IsWeightSourceName` so TFQ6 MoE shards participate in artifact `StableId` (preventing `1.15bpw`/`1.00bpw` ID collision); supports pitched routing `ids`/`weights` in TFQ6 MoE with span extent validation and corrected launch count; guards `ComponentStepSource::SideRows` for `side.ngram`; falls back from sealed `kMxfp8F32` to F16 prompt MoE on mixed-K2 EXL3 experts; makes Engram map synthesis fail closed (accepting `engram_pad_token_id == 0` and rejecting conflicting duplicate token IDs); fixes Jinja `**mapping` macro `kwargs` trust escalation and charges `**mapping` duplicate-key/allocation work; renames `engram_nfkd_data.inc` to guarded `engram_nfkd_data.h` with updated `NOTICE` / `tools/llmp_package.py` provenance; and preserves `1.5–3 bpw` `5120×5120` wide GEMV in `DeviceGemvPlan` where it beats dispatched `gemm3`. D-151/D-142 qualification remains open (no `approvals.cc` `kQualified` entries; `tensorfold-native 1.4.0` refuses `deepseek_v41`, and `llmp-exl3-reference:20261207` lacks a mixed-K2 fast path). See `docs/experiments/prem4-dsv41-e6/README.md`.

**Pre-M4 Stream A4, Nemotron-3-Nano approvals, NVFP4 zero-scale F64 short-circuit & multi-wave skew guard (2026-12-23).** Registers `nvidia-nemotron-3-nano-30b-a3b-{bf16,fp8,nvfp4}` in `src/runtime/approvals.cc` (and fixes `nemotron-labs-cascade-3-30b-a3b`'s `fold_tensors`/`tensors`/`inventory` digest pins to match `CheckInventory`/`SourceOf`/`StoredSpec`, verified live via `llmp-runtime settings --json` with no overrides). Adds scale-byte `zero_w` tracking and a NaN/Inf-safe `ts_bad` guard to `Nvfp4StagedAtomsSafeKernel` and `Nvfp4SplitOutsSafeKernel` (`src/kernels/decode/decode_nvfp4.cu`, `REG:73 STACK:0` on `Nvfp4StagedAtomsSafeKernel<4,4,2,1,2,true,true>`), eliminating cold exact-FP64 fallbacks on all-zero `weight_scale` rows. Replaces single-wave `p=-2` speculation damping with a variance-debiased `kMemberWindow = 16` per-member multiplicative ratio (`AdaptiveWaveMode::SkewRatio` in `src/execution/adaptive_wave_mode.h`, with order-sensitive `member_sig` in `src/runtime/llm_execution.cc`), drops the `HasAnyObserved` precondition on `need_history_plain_baseline`, adds `--atoms-band` to `benchmarks/decode_templates.cc` (13-shape GB10 screen confirming `Nvfp4GemmMinRows = 5U`), fixes pre-existing `DecodeGpuTest.RowsGatherExactly` (`tests/unit/decode_gpu_test.cc`), and adds `DecodeGpuTest.Nvfp4StagedAtomsZeroScaleAndExtremeActivations`, `MultiWaveMemberSkewIgnoresNoiseAndCatchesPersistentSkew`, and `BalancedNoisyWavesMatchNoMembersPlainShare`. Under `--unique-prompts` D-142 ABBA (`a4-abba-b8`, `n=5`, `--equiv-bound 0.01`), `nano-bf16` is `kQualified` (`c4_decode 1.0317×`, `greedy_ok=true`), while `nano-fp8` (`c4_decode 0.9948×`, `greedy_ok=true`) and `nano-nvfp4` (`c4_decode 0.9951×`, `greedy_ok=false`) remain `kUnresolved`. No public API or configuration change.

**Pre-M4 C5, FITQ 1.0 and 2.0 (2026-12-22).** Faster dense and routed prefill and single-token expert decode on GB10. Re-import TP2 FITQ 1.0 checkpoints written by `pkg-abbf4e7018b1` with asymmetric packed gate/up rotations to recover the correct up projection. [GB10 measurements and quality checks](docs/experiments/prem4-fitq-c5/README.md).

**Pre-M4 B4, opt-in 4-bit global-only hybrid KV (`kv_cache_encoding = "q4_1"` / `"nvfp4"`) & Muse 1.5 ViT-G/14 windowed TF32 attention (2026-12-22).** Added native unrotated 4-bit global-only hybrid KV FlashAttention kernels (`ggml.flash_attn_ext.vec_q4_1` / `_nvfp4`, `fattn_vec_quant.cu`) for `D=64/128` (`softcap=0`) single-row decode and row-invariant verify past the measured GB10 crossover (`read <= 5120`, multi-row prefill, and default multi-row DFlash-2 verify expand via `llmp.kv_decode.f16`; `QuantVerifyGqaKernel` is tested/benchmarked directly and not yet wired from `attention.cc`; `Q4_0` keeps its original reused-`smem.kv` `kBc=64` kernel body, while `Q8_0` uses the transposed-V `kBc=64` body for a `1.75×` win at `32K gqa=16`), plus dedicated `window.spatial` TF32 encoder attention evidence (`kEncoderWindowScope`, `src/runtime/numerical_evidence.cc`) and pinned Muse 1.5 `swap_hw`/`order = "unfold"` vision mapping assertions. Both 4-bit KV encodings remain opt-in and lossy by design. Additive; no breaking API change.

**Upstream dependency refresh (2026-12-21).** Updated ten source-locked upstream dependencies in `third_party/sources.lock.json` to their latest releases (keeping OpenSSL on 3.5.10 LTS per D-065): `ggml` (`b13046` -> `b13581`, GGML 1.3.0; all 29 patches rebased, preserving `D2S6` for exact `Q2_K` INT8 MMA and D2R, and updating `ExpertTileEntries` / `BoundsFromTileList` for column-ordered `mm_ids_helper` tiles), `exllamav3` (`1.7.0` -> `1.7.5`; all 37 patches rebased, doubled `EXL3_SLOT_ROWS`/`EXL3_SLOT_FLOATS` `kLockBytes`), `xgrammar` (`0.1-614ab01` -> `0.2.9`; dropped upstream-fixed `ParseRegexToIR` `json_string` propagation hunks), `dlpack` (`1.0-bbd2f4d` -> `1.4`), `humming` (`0.1.19+git20261105` -> `0.1.21.post1`; dropped upstream-fixed `#pragma` hunk), `libjpeg-turbo` (`3.2.1` -> `3.2.2`), `stb` (`2.30+git20240531` -> `2.31+git20261119`), `pdfium` (`1f02bc7d` -> `f318eb2d`), `libyuv` (`4f559b66` -> `21e4fed9`), and `fast-float` (`8.3.3` -> `9.0.1`). No public API or configuration change.

**M3.11 Wave 5, web root discovery, OpenAPI/catalog/archive APIs, `llmp run`/`llmp mcp`/`llmp describe`/`llmp skill`, and tarball manpage (2026-12-21).** Adds unauthenticated content-negotiated root discovery (`GET`/`HEAD /` supporting `?format=json|html|markdown` and `Accept`, defaulting to Markdown), `GET`/`HEAD /llms.txt`, and OpenAPI 3.1.0 (`GET /llmp/v1/openapi.json`); optional-auth `GET /llmp/v1/models[/{id}]` (active + imported store inventory), `GET /llmp/v1/catalog[/{id}]`, and `GET /llmp/v1/archive[/{repo...}]`; enriched `GET /v1/models` entries (`default`, `aliases`, `format`, `max_slots`, `capabilities`, `source_repo`, `huggingface_url`); and `"model": "default"` resolution to `client.default_model` (or first compatible installed model). Adds CLI prompting/batch/serverless execution (`llmp run` supporting one-shot, `@file`, `--batch`, `--stdin`, `--keepalive[=SEC]`, `--json-schema`, `--output-dir`, `--dry-run`, `--fail-fast`, `--standalone`, daemon-first auto-routing, exclusive `flock` GPU mutex at `$XDG_RUNTIME_DIR/llmp-gpu.lock` / `/tmp/llmp-gpu-<uid>.lock`, NDJSON stdout framing with stderr logs, and exit codes `0`–`5`: `kExitOk`, `kExitFailure`, `kExitUsage`, `kExitLockBusy`, `kExitNotFound`, `kExitAuth`), full-capability stdio MCP (`llmp mcp` reusing `llmp_mcp_lib` with 21 default tools including `get_model_info`, `list_archive`, `get_archive_info`, plus `--admin` for `remove_model`), `llmp describe [--json]`, `llmp skill [cli|http]`, and `llmp archive ls|info`. Bundles `share/man/man1/llmp.1` in relocatable `.tar.gz` archives (`tools/llmp_package.py`), expands `packaging/llmp.1`, updates `llmp help` (new `run`/`batch` topics, updated `mcp`/`clients`/`exit-codes`) and bash/zsh/fish completions, and refreshes `README.md`, `docs/cli-reference.md`, `docs/install.md`, and `docs/client-api-baseline.md`. Minor additive public surface (0.x-beta, D-062).

**M3.11 single-node CLI beta release — Wave 1–3 foundations, `/mcp`, packaging & docs (D-152, 2026-12-21).** Adds additive schema-v2 config keys (`[client]` `default_model`/`aliases`/`allowed_hosts`, `[models.<name>].enabled`, `[tls].extra_names`, `[tailscale]`, `[service]`), drop-in-aware atomic config editing (`config_edit.{h,cc}`), role-scoped `inference`/`admin` API keys (`api_keys.{h,cc}`, fail-closed empty keyfile), expanded `local_ca` SAN/`NameConstraints` coverage with `GET /.well-known/llmp-ca.pem` and SHA-256-verified `llmp tls ca-install`, live `SIGHUP` reload, full `/llmp/v1/*` HTTPS parity (admin-only `DELETE /llmp/v1/models/{id}`, loopback-only `/llmp/v1/memory/release`), supervised separate-process Streamable HTTP `/mcp` server (`llmp-mcp` on an ephemeral loopback port, or `LLMP_MCP_UPSTREAM`, with proxy-injected `X-Llmp-Auth-Scope`, 18 default tools + admin-only `remove_model`, `llmp://{models,status,guide}`), `/.well-known/mcp/server-card.json`, `GET /llmp/v1/skill.md`, `GET /llmp/v1/client-config`, Claude Code `claude-local-<id>` aliasing, OpenCode chat-only `/v1/models` filtering (`X-Llmp-Models-Filter: chat`), new CLI commands (`init`, `chat`, `bench`, `top`, `service`, `client`, `completion`, `help`, `doctor --json`, `--version --json`, `catalog`, `auth`, `config`, `model`, `install`/`download`/`archive`, `ls`, `info`, `prune`, `warm`, `unload`, `ps`, `tls ca-install`), `llmp(1)` manpage (`packaging/llmp.1`), tag-triggered GitHub Actions release pipeline (`.github/workflows/release.yml`), signed `apt` repo builder (`tools/build_apt_repo.py`), `scripts/install.sh` relocatable tarball installer, multi-arch OCI image (`packaging/oci/` with `llmp-seccomp.json`), idle-only `llmp-update.{service,timer}`, rewritten beta quickstart `README.md`, `docs/install.md`, and `docs/cli-reference.md`. Wave 3B/3C review fixes separate non-root user data (`~/.local/state/llmp`) from replaceable tarball binaries (`~/.local/share/llmp`), make `llmp init` respect existing `llmp.toml` storage/token settings, pass `--init-root`, and skip unconsented non-interactive downloads; make `llmp chat` omit `llmp-retain` on REPL turns for real continuation reuse, close handles on `/exit`/`/quit`/`/reset`/`/model`, fix `/model ` prefix parsing, cap the SSE buffer at 4 MiB, and surface SSE `{"error": ...}`/incomplete streams; add per-repeat nonces and SSE error/completion checks to `llmp bench`; and restrict `llmp top` to `http`/`https` while honoring `[management] port`. Minor additive public surface (0.x-beta, D-062).

**M3.11 step 0, `NVIDIA-Nemotron-3.5-Decision-8B` (BF16 & NVFP4) support & roofline qualification (2026-12-20).** Added native import, declarative `ministral3` / `NemotronForDecision` mapping (YaRN RoPE + `llama_4_scaling_beta=0.1` fused query scaling, `SpecialTokens::kNone` pure-BPE sanitization via `Tokenizer::AddedTokenSpans`), zero-dense-mask `MaskKind::kDecision` non-causal attention (analytical FA2 tile classification shared across layers, `llmp.decision.mask` GPU fallback), selected candidate-label `lm_head` gathers (`kLabelIds`), and standalone `LlmDecisionModel` serving on `/v1/systemone` supporting `state_sees_no_questions` (opt-in per request with LRU shared-state KV reuse and `750 µs` idle micro-wait within the `50 ms` coalescing window), `state_sees_own_question` (checkpoint `decision.json` default), and `state_sees_all_questions`. Shared capability-gated roofline optimizations unlock 1-pass `kFp4GluGemm` for `K=14336`, unify `kFp8FusedMinRows=16` / `kFp8W8A8MinRows=128`, narrow final-layer attention queries while preserving KV stores, and fix discrete-GPU warm-hit history and idle LRU eviction. Qualified (`kQualified` in `src/runtime/approvals.cc`, `max_context = 25,344`; BF16 GB10 `0/69` flips, `worst |dp| = 0.0143`; NVFP4 GB10 `W4A4+W8A8` `0` `noul`/`choice` flips and `1` `score` flip on bimodal `q09_financial_risk` vs `nvfp4_fp32`, NVFP4-only on `sm_89` `W4A16+W8A8` & `sm_86` `W4A16+W8A16`) via `n=3` 3-block D-142 ABBA (`m311-b3b-abba2`, `--equiv-bound 0.01`, 55/55 `faster`): BF16 `1.1355–5.8725×` e2e (`1.1038–5.7907×` vs ref `model_ms`), NVFP4 `1.6282–10.6890×` e2e (`1.6218–10.5401×` vs ref `model_ms`) and `1.4310–2.1222×` vs `llmp` BF16; non-interleaved head-to-head vs `clef-flash-q8_0` (`m311-b3b-clef3` on `spark` vs `m311-b3b-abba2` on `spark-b`), NVFP4 under explicit `state_sees_no_questions` is `2.00×` faster cold 1K, `9.20×` warm 4K, and `3.84×` `c4_shared` with full 20K context (no 16K truncation). Additive model support; `/v1/systemone` accepts optional `decision_attention_layout`.

**Discrete host/VRAM accounting separation, solo capacity refusal statuses, and verify-row clamping (2026-12-20).** On discrete GPUs (`!unified_memory`), host-RAM runtime charges (plans, token histories, request buffers) and device-side CUDA graph charges now account and reclaim within their own domains (`host_domain_` vs `domain_`), with an explicit `host_budget_set_` flag (so `0` means zero headroom) and pre-existing host occupancy preserved in `host_budget_`, while `DeviceUncountedMargin` scales for smaller GPUs and `ModelRunner::PrewarmHotPlans` checks host and device graph floors separately without overflow. Solo capacity refusals on chat, literal completions, and cohorts now return `400` when the request's required state exceeds the active model's solo state room and `503` otherwise (`"capacity_refused"`), never `500`. Speculative MQA compressor position rings size to at least 32 cells, derived default `draft_rows` clamp to `VerifyRowsBound - 1` (while explicit overrides fail fast at startup), and valid-UTF-8 byte-BPE vocabularies may omit the 13 impossible UTF-8 bytes while still rejecting them if encoded. No public API or configuration change.

**M6 R5b2f3, unified entry spill store; retires per-slot spill files, `StateKeeper`, and D-105's kept record (D-055, D-105 as amended, D-146, 2026-12-19).** Closes M6 R5 with one durable spill format (`entries/`), re-adopted at startup when `keep_across_restart` is true and deleted otherwise. Remaining conversation spills — snapshot-contract (Qwen3.8 hybrid, DeepSeek V4), past-/no-entry, paused-request, and swap/eviction write-backs (`Server::SpillBranchesToStore` in `serving_swap.cc`) — move onto the entry store; `EvictPaged` spills outlived entries before outgoing branches so older idle conversations dropped for `S_spill` room are never written or charged, and `KeepOutgoingAfterFailedUndo` handles store-evicted outgoing models cleanly. `EntryMeta` is unified onto non-empty `stages` (dropping redundant top-level `count`/`blocks`/`packed` and adding strict-validated `conversation`, `slot`, and `decoding` fields). `RestoreEntryFor`'s read-ring loops are deduplicated into `Llm::ReadStoreEntryInto`, and skipped/partial drafter restores set per-stage cursors (`min(positions, st.count)`) via `DecodingOrchestrator::SetStageCursor`. Deleted `src/runtime/state_keeper.{h,cc}`, `src/runtime/kept_record.{h,cc}`, and `tests/unit/kept_state_test.cc` (`platform/kept_files.{h,cc}`, `conversations/.reasoning_sig_key`, and `engine::LiveState::RegisterSpill` remain; in-process fallback per-slot spills remain only when `entry_store_` is absent). No public API or configuration change.

**M6 R5b2f2, multi-stage entries on the entry store, shared-block reclaim group credit, and R5b2f1 review residuals (D-055, D-146, 2026-12-19).** Multi-stage retained entries (target plus drafter stages, including packed snapshot drafters) now spill to and restore digest-checked from the entry spill store with per-stage metadata (`EntryMeta::stages`), startup adoption validation, and `MovesOntoStore` support for multi-stage per-position conversations. Plan-time reclaim (`memory::SharedBlockRef`, `Reclamation::AddSharedBlockGroups`) now credits a resident unleased block shared by two or more candidate holders (idle branches via home/alias or detached `kRetainedEntry` candidates) when all holders are selected together, including branches whose own `sizes.frees` was zero. R5b2f1 review residuals closed: forks mapping blocks of a file-spilled source move onto the store with `orphaned_writes` reserved and charged before `ReleaseOrphanedHomes`; `Server::ConversationOntoStore` excludes the mover's own kept spill file from `S_spill` room-making (`view.spilling = &branch`); cohort-room spills pass `may_delete = false` so store moves never delete older spills or checkpoints (`RelieveRoom`); and `EntrySpillGpu.AFileRestoredConversationMovesOntoTheStoreBoundedByFileWrites` verifies the file-restored store-move bound on GB10. Final retirement of per-slot spill files, `StateKeeper`, and D-105's kept record (plus non-entry/past-entry/paused conversations and `serving_swap.cc` commit-point write-backs) splits cleanly to R5b2f3. No API or configuration change.

**M6 P4g, lower prefix-fork TTFT and polling overhead (2026-12-19).** Three shared-pipeline fixes reduce host overhead on both default time-sliced and overlapped serving: `DirectStep`/`AwaitDirectJob` space out on-core fence queries (`kSpinQueryInterval = 5 µs`, capping queries to `<= ~200` per 1 ms spin window instead of back-to-back calls), `RebindPlansOf` defers `Ensure`/`TakeTensors`/`BindPrepared` lazily until a plan's next use (`SlotProgram::needs_rebind_`), and dead graphs retired by `RebindPlansOf` destroy one at a time while the current step's GPU fence is pending (offered as zero-restore-cost `kGraph` reclaim candidates, and drained on charge pressure/DropPlans/Release; RE-159 resolved under the combined change). On GB10 ABBA `n = 12`: Qwen2.5 C4 wall `-32.5/-34.8 ms` (`1.026x`/`1.029x` `faster`), `a_ttft` `1.138x`/`1.164x` `faster`; Gemma 26B + Llama 1B C2/C4 `a_ttft` `1.084x–1.144x` `faster` (`-4.7` to `-20.0 ms`); Command R7B + Phi-3.5 0 `slower` cells. No API or configuration change.

**M6 R5b6, drafted-model entries and shared-prefix entries over blocks (D-055, D-146, 2026-12-19).** Drafted models (such as Qwen3.8 with its MTP drafter) now claim and fork every stage at its own settled count (a catch-up drafter's `min(n, cursor)`, 0 while a reset is pending) under one retention claim (`LiveState::Publish` over `PublishPart`, multi-stage `SlotLifecycle::SnapshotEntry` and `ForkEntry`, `Llm::PublishBlocks`); multi-stage store spill stays with R5b2f2. Shared-prefix boundaries of at least `min_prefix_tokens` (256 by default) on text requests that did not continue a branch now publish at the prefix boundary as detached block-backed `kPrefix` entries (`RetentionIndex::PublishPrefix`, `Server::PublishPrefixEntry`, also with `spill_budget_ == 0`, falling back to host-file checkpoints when capture cannot publish) instead of host-file checkpoints, cross caller scopes, refresh in place without copying (including shorter spilled prefixes covered by a longer hit), and outlive a conversation's move onto the store independently. Packed per-position prefix entries spill and restore digest-checked on the entry store (`EntryExtent::packed`, `EntryRestorePlan`'s `force_packed`). On GB10, `Qwen38MtpForkGpu.AnEntrySnapshotAtTheInputsEndForksExactly` snapshots target + MTP in 32.03 ms (414 MiB private, 60 extents mapped) and forks bit-identically; `DenseDecoderRetentionGpu.SharedPrefixPublishedOverBlocksCrossesScopesAndSurvivesClear` verifies cross-scope hits with 0 host-file checkpoints. No API or configuration change.

**M6 R5b5, hybrid and DeepSeek snapshot entries spill to the entry store (D-055, D-146, 2026-12-19).** Under memory pressure, retained snapshot entries (single-stage snapshot contracts: Qwen3.8 hybrid models, and DeepSeek V4, whose store round trip is not yet tested on GB10) now spill their shared whole blocks and packed private extents to the entry store under the D-055 value, write-budget and `S_spill` gates instead of being dropped (writing each shared block at most once and re-binding unchanged restored blocks), and restore digest-checked at their exact sealed count on hit and across restarts with `keep_across_restart`. On GB10, `EntrySpillGpu.Qwen38` spills 226 MiB for 226 MiB claimed (66.1 ms driver stall, 300 ms/GiB). Drafter stages and shared-prefix entries split to R5b6. No API or configuration change.

**M6 P4f, batched `SetAccess` when growing VMM regions (2026-12-19).** Growing a contiguous range of VMM extents (`CarryRegion` in `src/scheduler/services.cc`) now maps all extents first and grants read/write access in one `SetAccess` call instead of one `cuMemSetAccess` per 2 MiB extent (GB10 ABBA `n = 12`: Qwen2.5 C1/C2 time-sliced `1.010x`/`1.011x` `faster`, 0 `slower` cells across 36). No API or configuration change.

**M6 P5b2, a swap's prewarm runs while the node is idle (2026-12-19).** Changed: after a switch between models, the incoming model's canonical plans and graphs are built once the node is idle, not before the request's first token; a request that arrives meanwhile waits at most for the one plan lowering or graph capture under way (up to 0.15 s measured). On GB10, a new conversation whose plans had to be rebuilt after a switch reaches its first token up to 4.1x sooner; no measured case is slower beyond run-to-run spread. `LLMP_DIAGNOSTIC_DEFERRED_PREWARM=0` restores the old order for measurement. A trace capture's `plans` track adds a `prewarm` span per idle-time call. Additive; no interface change.

**M6 R5b4, smaller conversation snapshots; swaps no longer refused over one (D-146, 2026-12-19).** On Qwen3.8's hybrid models and DeepSeek V4, a kept conversation's snapshot now copies only the state it uses, packed together with other snapshots' into shared memory regions, instead of a whole 2 MiB block per tensor tail: a 5,000-token Qwen3.8 snapshot's private part holds 90 MiB instead of 146 MiB, a 20,005-token DeepSeek V4 one 244 MiB instead of 342 MiB; the extra delay before the second token falls from about 17 ms to about 13.5 ms on Qwen3.8 and stays about 23 ms on DeepSeek V4. Fixed: a model swap, or a scoring batch's request for memory, could fail with 503 while another model's running turn held a not yet published snapshot; such snapshots are now dropped first, as for other requests short of memory. No API or configuration change.

**M6 P5b1, a model switch no longer refused beside reclaimable memory (RE-155, 2026-12-19).** Fixed: switching models could answer `503` ("the incoming closure cannot fit without held extents", tens of MiB short) while the outgoing model's idle weights, tens of GiB of them, could still have been displaced; it followed a turn that built plans and graphs, and with some pairs (Gemma 4 31B and Qwen3.8 NVFP4 on GB10) at the same early switch of every run. Plans and graphs below the startup's plan allowance free no budget, but the reclaim order offered them anyway: it now offers them only up to what they hold past that allowance, so such switches displace weights instead, and plans and graphs are no longer dropped (and planned again later) for room they could not give. No API or configuration change.

**M6 R5b3, hybrid and DeepSeek conversations' state outlives their slot (D-146, 2026-12-19).** On Qwen3.8's hybrid models and DeepSeek V4 (one model, no drafter), whose state is not a paged KV cache alone, a turn whose conversation the retention policy keeps now snapshots its state at the end of its input, after its first token is sent and before the next is computed, so the first token is not delayed: the KV blocks already shared stay in place and the rest (the partial last block, the recurrent or compressed state) is copied once (on GB10 the first token is not delayed; the next token comes about 17 ms later after a 5,000-token Qwen3.8 input, 23 ms after a 20,000-token DeepSeek V4 one). The snapshot is skipped when it would not fit the retained-state limit, dropped when the turn is preempted or yields to another model after it, and dropped first when memory is short for running requests; a client that leaves at its first token costs no copy. A new conversation whose prompt starts with that turn's input forks from the snapshot instead of prefilling it again (`retained entry` in the reuse log), also after the first conversation moved on, was cleared or was replaced; a shorter prefix is still prefilled, as such state is exact only at its snapshot. Under memory pressure these entries are dropped (they are not yet written to the spill store). A fork of a conversation that was itself forked from an entry, at a shorter prefix, now forks instead of prefilling on models whose state tensors differ in cell size. No API or configuration change.

**M6 F77, `spark-job` counts a job's measured GPU memory on unified-memory hosts (RE-154, 2026-12-19).** Fixed: on GB10 a `--shared` or `--gpu-functional` job could grow past its `--mem` with GPU allocations (outside its memory scope), and later jobs were admitted against its declaration, so GPU tests beside it failed creating a CUDA context. Where nvidia-smi gives no `memory.total` (or `$LLMP_JOBS_UNIFIED_MEMORY=1`), each running job's supervisor records its own measured use, GPU memory included, in `usage.json`, and admission and the backfill models count the job at the larger of its declaration and that measured peak; `busy` and refusals say so. Hosts with their own GPU memory are unchanged; nothing is killed for it; the CLI is unchanged (`tools/spark-job`, `tools/tests/test_spark_job.py`, `docs/workflow-reference.md`).

**M6 W2, explicit warm jobs (D-041, D-150 as amended, 2026-12-19).** Added: the management API can warm a model ahead of its use: `POST /llmp/v1/node/warm` with `{"model": NAME}` reads the model's absent weights into the node's free memory, so its next activation reads less; `GET /llmp/v1/node/warm[/{id}]` reports each job's progress (weight bytes and extents resident against all of them), status (`queued`, `running`, `done`, `failed`, `cancelled`) and the reason it stopped, and `POST /llmp/v1/node/warm/{id}/cancel` and `/retry` stop or restart it. A warm job uses only free room (it never evicts anything; `no free room` ends it), never downloads (an unknown or unregistered alias is refused), and runs only while the node is idle, a bounded step at a time, yielding to any request. Re-requests are idempotent. Additive management surface (minor).

**M6 P5, plan lowerings in trace captures (2026-12-19).** A trace capture (D-147) adds a `plans` track: one `lower` span per step plan built rather than found cached, on a request's path or a prewarm's, with its phase, stage, segment count and rows. A swap's prewarm can run deferred to idle time as an off-by-default measurement arm (`LLMP_DIAGNOSTIC_DEFERRED_PREWARM`); the default is unchanged. Additive trace content.

**M6 R5b2f1, an idle conversation that is its retained entry moves to the entry spill store (D-055, D-105, 2026-12-19).** When memory pressure, a cohort's room, the working set's release or a graceful stop spills an idle conversation whose whole state is the retained entry it last published, that entry is written to the entry spill store instead of the conversation's own spill file, so blocks it shares with other entries or forks already on the store are not written again; its next turn restores it from the store, and with `keep_across_restart` the store's record keeps it across a restart. Other conversations (drafter or recurrent state, paused requests, turns that retain nothing, a swap's write-back) still use their per-slot spill files. No API or configuration change.

**M6 R5b2e, retained conversation state moves to and from disk on the storage lane (D-034, D-048, D-055, 2026-12-19).** A retained conversation entry written to the spill store, or read back for a later prompt, now moves its blocks through a few pinned staging buffers set apart at the runtime's start, several transfers in flight on the storage lane rather than one at a time on the driver thread; the entry is published only once every write has finished, and a transfer whose end was never proven keeps its buffer and file range out of use until a restart. When a forked conversation is spilled after the conversation it forked from was already spilled, the blocks the two shared no longer stay in memory with nothing holding them. No API or configuration change.

**M6 F71, one archive writer lock per archive (2026-12-19).** Fixed: `llmp install` into an archive (and `tools/archive-model`) refused to start ("another local archive writer holds '/tmp/llmp-archive-writer-<uid>.lock'") while any other archive was being written on the same host, because the host-local lock was one fixed file for every archive. The lock file is now per archive, `/tmp/llmp-archive-writer-<uid>-<key>.lock` keyed by the archive root's canonical path (D-115 amended); two writers of the same archive, also through a symlinked path, still exclude each other. The native installer's dead-writer recovery now also requires the recorded lock file's identity, as the archive tool's does. No API or configuration change.

**M6 R5b2d, a retained entry written to disk again is charged only for what changed (D-055, 2026-12-19).** When memory pressure moves a retained conversation entry onto the spill store and most of its blocks are already there (restored earlier and unchanged), the spill write budget, its value gate and the spill capacity are now asked only for the new blocks: such an entry is no longer dropped `write budget` or `spill full` for bytes it would not write, and making room for it no longer deletes the older entry whose blocks it shares. Entries kept across a restart whose state layout no longer matches the model (a changed context, plan or alias mode) are deleted at startup instead of holding spill space until a restore refused them. A model swapped out or evicted whose entry spill deletes one of its own idle conversations to make room no longer counts that conversation's write-back as written (`llmp_spill_write_bytes_total`) nor keeps its write budget spent.

**M6 B2c, every chat turn gets its continuation handle (D-148, 2026-12-18).** A chat turn served outside a request cohort (the fallback when no request slot can take it) now returns its `llmp-continuation` handle, keeps its continuation for the next turn, and is covered by `POST /llmp/v1/continuations/close` and Claude Code's `x-claude-code-context-compacted` exactly as a cohort's turn is, also while it waits in the queue. No API or configuration change.

**M6 F67, the plan floor counts what steps hold (2026-12-18).** Fixed: plans a step under way (or a prompt batch) holds were not counted against the running model's in-use plan floor, so up to their bytes more of its other plans stayed protected past the startup allowance; they now count first, and the floor protects no more than its bytes in total. A prompt batch whose close was refused after its work had ended kept every plan any model had used since it began from being reclaimed, for good; such a close now releases them.

**M6 R5b2c, retained conversation state moves to disk under memory pressure and back (D-055, 2026-12-18).** On models whose state is a paged KV cache alone, a retained conversation entry that memory pressure would have dropped is now written to the spill store's `entries/` area instead, when recomputing its tokens would cost more than writing and reading it back and the spill write budget and `[memory] spill_budget_gib` have room; blocks it shares with an entry already on disk are not written again. A later conversation whose prompt starts with its tokens restores the state it reuses from disk, only the blocks of that prefix, each checked against the digest recorded when it was written, instead of prefilling them (`spilled entry` in the reuse log); a block that fails its check ends the entries using it and the prompt is prefilled. With `keep_across_restart`, entries on disk are served again after a restart. Spilled conversations and entries on disk now share `spill_budget_gib`, the least recently used deleted first. No API or configuration change.

**M6 fix batch 10b, Mistral Small 4 formats (2026-12-18).** Mistral Small 4's EXL3 3.03 bpw model with the EAGLE drafter could refuse to start (`measuring a step: selected product activation dimensions or strides differ`) when a one-row per-head product picked a selected decode product: the stride check compared the unused stride of a one-element axis. Every selected product, I16 and FP8-row prepare now compares strides of live axes only, and the grouped expert router reads token IDs by their own stride. EAGLE acceptance on every Mistral Small 4 format, and verify quality on UD-Q4_K_XL, EXL3 and NVFP4, are recorded in docs/model-support.md.

**M6 F63, plans and graphs give back the conversation room (2026-12-18).** Fixed: a prompt could be refused ("the acquisition remains over budget", or "owned host result bytes do not fit") inside the conversation state room the start reported, when plans and graphs (prewarmed or kept) filled the budget past their startup allowance. The running model's protected plans now count their graphs and stay within that allowance; a prompt's state is admitted before its batch owns the model; and the batch's own host payments take back the plans and graphs it does not use, as a plan's charge does, never one it runs. The over-budget refusal now names what the budget holds besides state (plans, graphs and host payments past their floor, token histories, request memory). RE-145.

**M6 B2b, a close covers queued turns (D-148, 2026-12-18).** `POST /llmp/v1/continuations/close` and Claude Code's `x-claude-code-context-compacted` now also cover the turns of the conversation still waiting in the queue when they arrive (for a model swap, a request slot, their class or the starvation bound), on Chat Completions, Messages, Responses and Gemini alike: such a turn still runs and answers, but carries no `llmp-continuation` handle and keeps no continuation, so a closed conversation is not recreated by a turn sent before the close; a turn sent after it is a new conversation. A compaction now applies as its request arrives, not when it starts. No API or configuration change.

**M6 R5b2b, a conversation's state outlives its slot (D-146, 2026-12-18).** On models whose state is a paged KV cache alone (dense and MoE decoders without a drafter), a retained conversation entry now keeps its whole state, including the partial last block, after its conversation is cleared, rewound or replaced, until the retention policy ends it (idle cap, `M_state`, the sweep, a close or memory pressure). A new conversation whose prompt starts with that entry's tokens forks from it, at any prefix of it, instead of prefilling them again (`retained entry` in the reuse log). Dropping the conversation's idle state for memory, a fault's recovery, or the model's state leaving residence still ends those entries; under memory pressure, an entry whose state lies wholly in a later turn's is freed with it, while conversations that only share a prefix are freed one by one. On GB10 the first token of such a conversation's ~3,300 to 5,500 reused tokens comes 5.2 to 6.8x sooner (about 25 ms against 129 to 183 ms on Llama 3.2 1B and Qwen2.5 0.5B). No API or configuration change.

**M6 fix batch 8, FP8 decode on sm_80..89 (2026-12-18).** One- to four-row FP8 (per-tensor and 128 x 128 block) vector and GLU products on discrete Ampere and Ada GPUs balance a thin last wave across the grid: on an RTX 3080 Ti, e.g. Qwen3.8 27B's GDN qkv projection (K 5120 x N 10240) at four rows 1.09x, other shapes up to 1.42x, and up to 1.27x on an RTX 4080 SUPER; shapes without a thin last wave are unchanged. Outputs are unchanged bit for bit.

**M6 R5b2a, idle conversations' spills sized by their blocks (2026-12-18).** Memory pressure now counts an idle conversation for the state blocks its spill actually frees, not its whole resident state: a block a forked conversation still maps, or another conversation's retained entry holds, stays resident and is neither counted nor written, so a forked source no longer looks like more room than it gives back and one whose every block is shared is not taken. The spill write budget is charged for the blocks actually written (a fork's mapped blocks are copied and written), and the value gate prices the restore at what is read back. No API or configuration change.

**M6 D1, node diagnostics and controls (D-150, 2026-12-18).** The management API adds `GET /llmp/v1/node/status` (budget, occupancy by class, charges, retention, spill store, write budget, reclaim counters and each model's residency), `POST /llmp/v1/node/what-if` (what activating a model, or a new N-token prompt on the running one, would read, send out, write back, drop or reclaim, computed by the activation's and reclaim order's own code without taking anything), `GET /llmp/v1/node/evictions` (the last 64 reclaims, each with why its victims were chosen) and two runtime overrides until exit: `POST /llmp/v1/node/priority` (a model's `max_request_class`) and `POST /llmp/v1/node/memory` (`retained_state_gib`). Aliases and byte counts only, never content. Additive management API (D-062).

**M6 R3e2b, a refused restore keeps the state (D-146, 2026-12-18).** A conversation that rewinds below a fork point and is refused for room now keeps its state and is retried, instead of being lost and prefilled from the start: its move to a fresh region stays pending until the restore's memory is granted, and any refusal moves it back. A whole-snapshot restore that fits only once its old state is released releases it and asks once more. Also measured: R3e2a's move on Qwen3.8 35B-A3B (GGUF, NVFP4, NVFP4 with its MTP drafter) takes 0.82 to 0.87x the clear plus next prompt of forks copying the shared blocks. No API or configuration change.

**M6 fix batch 7, history-draft decode speed (2026-12-18).** Drafterless history speculation now drafts a whole verify's width on short-period output (repeated tokens, `NULL, NULL, …`, `0, 0, …`): DeepSeek V4 Flash decoded such text at 1.5–2.5x the time of other repetitive text (77–78 s against 30–34 s for 2,700 tokens) and now matches it. A slow first timing of a wider verify no longer holds a service at the narrower one: Nemotron Bolt's decode, slow in a third of server starts, is fast in every start. A swap refused for room now says how far short it fell and what holds the budget. No API or configuration change.

**M6 R6, victim order, the retention sweep and `M_state` (2026-12-18).** Added `[memory] retained_state_gib` (default 16; 0 retains no entry): `M_state`, the most resident state retained entries hold, now within its full dynamic ceiling (the budget less the fixed memory and, for the largest model, its footprint beside one request's state through its whole context). Past it, entries end in the victim order (expired, superseded past their two-turn grace, then least recently refreshed; later misses report `evicted`) instead of the newest being refused; only an entry larger than the whole cap is refused, and a lower budget (a shared mode's shrink) trims them at the next sweep. Ending an entry drops its claim, never the state its conversation still uses. The retention sweep also runs at once when admission needs memory, before anything else is reclaimed, and an entry whose state no conversation maps any more is in the reclaim order, priced at its recompute. Additive configuration (D-062).

**M6 R3e2a, a fork's source moves off shared blocks (D-146, 2026-12-17).** When a conversation that other branches forked from starts over, or rewinds below the fork point, it now moves to a fresh state region and leaves the shared blocks to its forks (its plans rebound to the new addresses, not planned again) instead of every fork copying them first (the copy only where a move is refused); a forked conversation's reusable entry survives its source clearing, and region holders no branch needs are released. Forking a peer's shared blocks also maps them in one VMM lane command, which removes a bimodal 8 to 30 ms fork time. No API or configuration change.

**M6 P4b2, co-resident models time-slice (2026-12-18).** The `llmp` object's `"execution"` reports only `"time_sliced"` (whether the completion was paused for a model switch); P4b1's `"concurrent"` field is gone with the internal lanes arm it described: overlapping two co-resident models' requests measured no faster than running them one cohort at a time on GB10, so requests for different active models keep time-slicing. Before the first release, no deprecation is owed (D-121).

**M6 S2, per-request switch breakdown (2026-12-18).** Each chat or literal request now records where its time went: queue wait, paging it waited for (swaps and its own state's spills and restores, with bytes read and written), compute through its first token and after it, pauses (yields to the queue and preemptions within its cohort) and the remainder. A request a swap, paging or a pause touched ends its log line with the breakdown; a trace capture shows every request's `breakdown` and `paged` spans; `/metrics` adds `llmp_request_part_seconds{model_name,part}` (`queue`, `paging`, `first_token`, `paused`). Response bodies are unchanged. Additive metrics (D-062).

**M6 P4b1, concurrent cohorts groundwork (2026-12-17).** Every chat completion's `llmp` object (streamed finish chunks, tool-call finishes and literal completions included) reports `"execution"` (P4b2: `"time_sliced"` only). Under the hood, an internal measurement arm ran requests for different active models as interleaved lanes, each LLM on a workspace of its own; it measured slower than time-slicing on GB10, so serving still time-slices between co-resident models. Additive API (D-062).

**M6 R3e1, forks share state blocks (D-146, 2026-12-17).** A turn that reuses an idle peer conversation's state, or a shared-prefix checkpoint another branch just restored, now forks it: the state blocks no later step rewrites are mapped into the new branch and only the rest is copied, on the GPU, instead of the whole state being copied through host memory. No API or configuration change.

**M6 R5b (first part), every spill write on the budget (D-055 as amended, 2026-12-17).** `[memory] spill_write_gib_per_day` now governs every spill write: idle conversations' write-backs (reclaim, swap, eviction, graceful stop) and turn and shared-prefix checkpoints pass a value gate (recompute against write and restore at measured rates) and the token bucket, and are dropped or skipped instead when refused; 0 stops them all, a paused request's state dropped too (it prefills again when it resumes; its entries end with the miss reason `write budget`), while a request whose session is still open is never dropped under it (the switch or eviction that would drop it is refused, and a parked co-resident model's state is not reclaimed); turn checkpoints of conversations not kept across a restart and shared-prefix checkpoints are written only once memory pressure reclaimed persistable state during the residency (any active model's reclaim marks every active model); checkpoints count in `llmp_spill_write_bytes_total` once written. `llmp_spill_write_bytes_total` counts each write once (it no longer adds the per-model spilled bytes). The entry spill store keeps a sealed record per spilled entry instead of one manifest, adopted record by record at the next start; the service opens it once at start, counting its own files as free space when sizing the spill capacity, and restores the budget's kept level there. Fixed: a request whose conversation state could not be paged in for room is refused cleanly (503 `capacity_refused`) instead of failing with a 500: the reclaim order and a scoring batch's room ask credit a spilled or dropped idle conversation only with the memory it actually freed, and a refused request's relief, like a scoring batch's room ask, asks for whatever is occupied beyond the budget too.

**M6 P4a, co-resident placements (2026-12-17).** Models whose placements fit together now stay resident together: switching to a model that fits beside the active ones only loads it, the others keep their conversation state resident (nothing of theirs written back or evicted), and switching back reads nothing; a model that does not fit swaps as before (time-slicing), sending every other active model out with the outgoing one, within the spill budget. `swap-table` keeps measuring swaps (it time-slices every switch). A co-resident model that does not run gives back a parked request's state as a swap would (written back, restored on resume) and closes its weight files before they would pass the runtime's descriptor reserve. `POST /llmp/v1/memory/release` adds `evicted_models` (every model that went out). `llmp_model_resident` reports every co-resident model, and the `llmp-progress` `loading` state is sent only to streams of the model being loaded. Execution still runs one model's cohort at a time.

**M6 B3, request control (D-042, D-149; 2026-12-17).** Added three optional request headers on every chat-shaped route: `llmp-request-class: interactive | background` (the switching policy's class, winning over Claude Code's request-class hint), `llmp-max-queue-wait: <seconds>` (the client's own bound on its wait for its turn, streams included: a request that never started gets a 429, or its stream's in-stream error once its head went out; nothing that ran is cut short) and `llmp-progress: true` (SSE comment lines `: llmp-progress {"state":"queued","position":N}`, `loading`, `running`, `paused` at each change, which clients that did not ask never see as events). A model's `[models.NAME] max_request_class = "background"` makes all its requests background. Invalid values are a 400 `invalid_header`. Additive API (D-062).

**M6 R5a, the spill write budget and the entry spill store (D-055 as amended, 2026-12-17).** Added `[memory] spill_write_gib_per_day` (unset: 2% of the spill filesystem's capacity a day; 0 disables the entry spill store's writes; the bucket's level survives a restart) and the node counter `llmp_spill_write_bytes_total` (bytes of spill writes retired whole). Under the hood, the entry spill store retained entries will spill into (R5b): 2 MiB slots in preallocated owner-only slab files beneath the spill role's `entries/`, shared blocks written once, every block digest-checked on restore, and one versioned manifest adopted across a restart with `keep_across_restart` (otherwise `entries/` is removed at startup). Background spill writes yield to demand reads on the storage lane and never take a demand read's admission. Additive configuration and metrics (D-062).

**M6 R4, retention entries in serving (2026-12-17).** Completed cooperative chat turns now publish D-055 continuation entries that claim their branch's whole state blocks, bounded by `M_state`'s soft cap; the `llmp-continuation` header now carries the turn's lineage handle, and `POST /llmp/v1/continuations/close` ends that lineage's entries. Additive API (D-062).

**M6 B2, continuation release on the wire (2026-12-16).** Added the release extensions of D-148 on every chat-shaped route: the `llmp-continuation` response header (the conversation's opaque lineage handle, at admission on a stream, with the outcome otherwise), the `llmp-retain: final | none` request header (a final turn; a request that keeps no continuation of its own; another value is a 400), and `POST /llmp/v1/continuations/close` with `{"handle":"…"}` (behind `[client]` API keys, the same 200 for any handle, applied by the driver between units; listed in the discovery document's `routes`). Claude Code's `auxiliary` request class keeps no continuation of its own, and `x-claude-code-context-compacted` releases its session's. Release never evicts (D-007). Handles reach clients once serving tracks its requests (M6 R4). Additive API (D-062).

**Image generation and Breeze-TTS-2 import fixes (M6 F27a, 2026-12-17).** Fixed: image generation and the F32 VAE stages no longer abort with "a GGML launcher drew more scratch than its operation's bound": GGML b13046's spatial convolution launcher stages F32 operands as F16 in unpaid pool scratch; `ggml.conv2d.f32` now runs GGML's direct F32 kernel (patch 0033), F32 arithmetic with no scratch (RE-119). Fixed: importing `BreezeBlue/Breeze-TTS-2` is no longer refused on `text_encoder_config.use_bidirectional_attention` (the T5Gemma2 encoder is always bidirectional and never reads it).

**GGML exact-extent binds and MLA products on MMF (M6 F2, 2026-12-15).** Fixed: a GGML step bound into exactly the activation region its measurement reported no longer refuses (`the activations ... exceed their region`) when a fusion shrinks the physical placement below the logical one (RE-100); a strided-batched F16 product with F32 activations at 2 to 8 columns (MLA's W_kb/W_vb at decode and verify widths), which the lowering planned on cuBLAS and the cuBLAS launcher then refused, now runs on MMF where the device selects it, up to MMF's 16 columns (1.1-3.9x faster than cuBLAS on GB10's MLA shapes), with cuBLAS kept where it writes W_vb's permuted copy directly and that measured faster.

**Kept conversations survive restarts reliably (M6 F12, 2026-12-16).** The startup kernel micro-tuner now records each model workload's result, winners or none, in `<state>/tuning/kernels/` (cache format `llmp-kernel-autotune-v2`; v1 files are ignored) and reuses it on later starts instead of racing again. A restart could flip a near-tie winner, which changed the execution identity and refused every kept conversation as "another build wrote it" (RE-110).

**Kernel choice follows device capabilities (M6 F6, 2026-12-16).** The ExLlamaV3 kernels now build for the profile's CUDA architectures (patch 0037; D-143) instead of a fixed `sm_121`. Its fused decode MoE now picks tile width and PDL from queried capabilities (`execution::FeaturesForArch`) instead of the Blackwell class. The NVFP4 and MXFP8 grouped MoE GEMMs, the NVFP4 W4A4 GEMM and the NVFP4 grouped MMA now need block-scaled MMA plus this build's SASS for the device, instead of a GB10 or `major >= 12` check. GB10 and sm_86 select exactly as before. Other SM120-family parts (sm_120) are no longer refused the block-scaled MoE kernels; no sm_120 device has run them yet. Hopper-class parts launch the EXL3 decode MoE with PDL. A later GPU that only JITs the `compute_90` PTX now gets an honest refusal instead of an empty kernel (RE-117).

**Edit-capable Qwen-Image imports keep their approval (M6 F25, 2026-12-17).** Fixed: a Qwen-Image-2.1 composition imported since image edits (which keeps the VAE encoder's tensors) matched no approval and was admitted unapproved; its VAE pin now covers the decoder's and encoder's tensors (226), with the spec pin unchanged. A GGML lowering now also refuses a weight, state or save that overlaps the activation region it binds.

**DeepSeek V4 starts on its defaults again (M6, 2026-12-17).** Fixed: the derived `history_rows` default (15) no longer builds a verify wider than a ring the verify saves, which DeepSeek V4's 8-cell compressor rings refused at startup ("a verify of 16 rows writes layer 2 state compressed_kv's 8 cells twice"); a derived value is now lowered to the widest verify every stage's state admits (7 on DeepSeek V4). An explicit `history_rows` above that bound is still refused. A model whose saved rings are no narrower than its verify (Qwen3.8 saves none) keeps its value.

**Exact verify is bit-identical again (M6, 2026-12-15).** Fixed: with the opt-in `exact_verify` setting, speculative verify rows on Gemma 3 4B and Gemma 4 26B-A4B/31B again equal plain decoding's logits bit for bit (RE-103). The verify now takes decode's measured-winner VecQ products one token at a time, and a GGML patch (0032) gives the fused norm/RoPE its one-token launch at every token count. A 4-row exact verify step also got faster on GB10 (Gemma 3 4B 24.5 → 14.1 ms, Gemma 4 26B-A4B 29.1 → 26.2 ms; decode and the default batched verify unchanged).

**M6 A3, Prometheus `/metrics` (2026-12-15).** Added `GET /metrics` on the chat listener (Prometheus text 0.0.4, behind `[client]` API keys when set; listed in the discovery document's `routes`), rendered on the I/O thread from a snapshot the driver publishes after each completed unit and while idle (D-044). vLLM-named series where the meaning matches vLLM's (requests running and waiting, KV-cache usage, prompt, prefix-cache and generation tokens, TTFT and inter-token latency, speculative-decode counters) let sparkDash's vLLM probe chart llmpalooza unchanged; `llmp_` series add residency, yields, swaps, spills and restores, page-ins and the memory budget. Counts and model aliases only (D-014). Additive API (D-062).

**M6 P2, partial eviction by default (D-008, 2026-12-16).** A model switch now evicts only the inactive weights the reclaim policy selects and pages in only the incoming model's missing extents; the clean rest of an outgoing model stays resident for its return. The diagnostic `ServingOptions::partial_weight_eviction` switch is gone; the whole-model control stays as a measurement arm (`ServingOptions::whole_model_control`, `llmp_swap_pager full`). Each switch records which models' weights it displaced and how much it reloaded: in the swap log line, as `displaced` trace events, and as `displaced`, `reloaded_extents` and `reloaded_bytes` in the chat and swap-table JSON reports.

**Chat-listener probes (M6, 2026-12-15).** Added `GET`/`HEAD /healthz` (liveness: the listener's I/O thread answers, even with the driver hung) and `GET`/`HEAD /readyz` (readiness: 503 with a fixed `reason` of `stopping`, `stalled` or `registering` until the backend is healthy and no model is pending registration) on the chat listener, without credentials and naming no model (D-145); both are listed in the discovery document's `routes`. A minor, additive API change (D-062).

**M6 S1, switching policies (D-069).** New `[client]` keys `switching_policy` (`"priority_aware"`, the default; `"run_to_completion"`; `"time_slicing"`), `minimum_run_seconds` (default 5) and `max_switch_pauses` (default 0, no cap) beside `model_turn_seconds` (the quantum, default 30); all four may also be set in a `[models.<name>]` table for that model's cohorts, and the settings command lists them with their source. Under priority-aware, a waiting interactive request pauses a background cohort after the minimum run, one class takes turns at the quantum (as before), and a background request (`x-claude-code-request-class: auxiliary`) waits for an interactive cohort until `starvation_bound_seconds`, which now also bounds every policy's model-switch wait whatever the pause cap; a `minimum_run_seconds` above `starvation_bound_seconds` is refused (so a bound below 5 seconds needs a lower minimum run). One rule (`scheduler/switching_policy.h`) serves the runtime's model turns and the M2 admission model. Additive keys: configuration schema 2 stays compatible (minor in 0.x, D-062).

**M6 D2, trace capture (2026-12-15).** The management API records a timeline on request and exports it as a Chrome JSON trace that Perfetto opens (D-147): `GET /llmp/v1/trace`, `POST /llmp/v1/trace/start` (optional `max_bytes`, default 1/64 of available memory, oldest events dropped and counted past it), `POST /llmp/v1/trace/stop` (writes `<state>/traces/trace-<UTC>.json`, 0600), `GET /llmp/v1/trace/files/{name}` and `DELETE /llmp/v1/trace/files/{name}`; the status lists the captures written. Captures the driver's units per model, swaps with their parts, page-ins and write-backs in flight, reclaim decisions, state spills and restores, and requests queued then served; aliases, byte counts and timings only, never text or token IDs (D-014). Off, each hook costs one atomic load and a branch. Additive management surface.

**GLM-5.3-Flash (`glm5_next`) EXL3 + DFlash2 support & GB10 roofline waves (2026-12-14..12-15).** Added full native serving, `src/runtime/approvals.cc` pins (`glm-5.3-flash-exl3-2.5bpw` + `dflash2-glm-5.3-flash`), and permanent model tests (`tests/unit/glm53_models_gpu_test.cc`, `tests/unit/glm_models_test.cc`) for `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` (`glm5_next`: 34 KDA layers + 11 NoPE MLA layers with lightning indexer, Sinkhorn Hyper-Connections, EXL3 Trellis MoE) and `incoai/GLM-5.3-Flash-DFlash2`. Landed shared capability-gated GB10 roofline and cross-model optimizations across Waves W7.5–W16 (`7faa7376..f8889a67`): D-126-qualified EXL3 `ReconMxfp8` + CUTLASS MXFP8 dense prefill and 1-wave FP8 E4M3 `m16n8k32` `PromptMoE` with in-place `y_init` accumulation (`-28 ms`), Sinkhorn HC BF16 residual carry (`-215 ms`) and `M >= 17` TF32 router (`-40 ms`), fused `GdnConv+KdaDecayChunkNormGate` (`-232 ms`) and `SwiGluClamp→MXFP8` (`-45 ms`), direct MXFP8 emission from `CorridorPrefillVec4Kernel` and `KdaConvDecayChunkNormGate` widened to native MXFP8 models (`IsDirectMxfp8Consumer`), FP4/FP8 `kSwiGluSoftcap`, zero-copy strided `w_vb` (`-53 ms`) with batched cuBLAS (`M >= 2`), `mla_fp8` up to `M <= 64` + sparse DSA absorbed `mma_mla` (`D=576/512`), multi-owner `GdnOwnersMatch` `kVerify` fusion, wider deferred zero-stall `L2PrefetchKernel` + cross-model `decode::BoundCall::PrefetchSpans`, EXL3 `K=6` `M=2..8` 4-CTA occupancy + bit-exact inline `x_is_f32` + `exl3_moe_coop_rot_kernel` block-0 split & inline pointers, opt-in `--transcode q4_k`/`q4_0`/`q4_1` selective DFlash2 import transcoding, GLM-5 `--no-thinking` (`enable_thinking: false`), position-invariant `CompressorBlockParameter`, default-on `capture_first_phases` (`kVerify|kDraft|kDecode`), and natural `1.0F` conditioned `SelectorWalk` confidence. D-142 `n=3` ABBA vs `llmp-mia-glm53-reference:20261212` ([report](docs/experiments/glm53-d142-abba-20261214.md)): W15.1 (`bc76bbbb`, `Q4_K`) `prefill_8k` `0.9881×` (`r1` beat Mia 3/3), `decode` C1/C2/C4/8K-C1 `0.735×`/`0.805×`/`0.763×`/`0.831×`; W16 (`f8889a67`, `Q4_1`) `prefill_8k` `0.9919×` (spread `0.0187`), `decode_c4` `0.7952×` (`NOT_QUALIFIED`; open speculative decode gap recorded honestly with `PerformanceStatus::kUnmeasured`).

**M5, single-node front door, importer, TLS, constrained output & client acceptance (2026-12-12).** Closed M5 (`26918d1f`, 16 slices / 17 commits `8db1fc1a..26918d1f` including frontier-review P0/P1 fixes `81f49c73`, `5de1da8e`, `26918d1f`; full record in [docs/m5-record.md](docs/m5-record.md)). Delivered standalone artifact verifier (`llmp-verify`), importer & D-074 service hardening (`io_uring` syscall filter, single job reaper), D-064 local management API (wired curl-free into `llmp-runtime`) + confined job runner + `libcurl`-backed `llmp install`, D-065 OpenSSL 3.5.10 LTS SNI TLS serving & cert hooks (`llmp-tailscale-cert`, `certbot-deploy-hook`, `llmp-tls-reload`), D-050 suballocator hole accounting & capacity-loss injection, compact startup model-index cache & on-demand detail registration, OpenAI `/v1/responses`, Google Gemini `v1beta`, FIM (`/infill`, `/v1/fim/completions`, `/v1/completions` `suffix`), read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`), HMAC-signed protocol reasoning with persistent signing key, real-GPU exception-free `xgrammar` constrained output (`DenseGrammarServingGpu`), and M3.5 review carry-overs (PDF parse worker pool, build hardening flags, Unicode `\p{Han}`/`\d`, remaining `ToolCallFormat` registrations, full Kokoro IPA lexicon). Passed unmodified Claude Code `2.1.341` (`POST /v1/messages?beta=true`) and Codex CLI `0.177.1` (`POST /v1/responses`), 4-host verification (`spark` `6,143/6,143`, workstation `cpu` `5,071/5,071`, `wsl` `sm_89` `365/365`, `spark-b` fixtures/templates/live HTTP), and pinned all 5 remaining M5-exit D-055 capacity/maintenance defaults in [docs/retention-policy.md](docs/retention-policy.md#bounds-and-defaults) from `m5-w4-d055-bench3`.

**M3.10 closeout, roofline sweep, review fixes & final approvals (2026-12-12).** Closed M3.10 (`eb138093`, full record in [docs/m310-record.md](docs/m310-record.md)). Registered 11 additional `kQualified` models/drafters in `src/runtime/approvals.cc` (`qwen4-35b-a3b-gsq-rco-iq3_xxs` 8/8 `faster` vs `llama.cpp v1.0.0`; `mistral-small-4-119b-nvfp4` `h=0` at `222.7 GB/s` C4 + `eagle-mistral-small-4-119b`; `lilicorr-nemotron-3.5-bolt-74b-a9b-24gb` `3.601×/1.576×/1.084×` C1/C2/C4; `RE-097` GGUFs `Inkling-2-Mini-GGUF` + `DSpark` `@ea0c79b2`/`@8078d149` and `Bolt-24GB-GGUF` + `LiLiCorr-GGUF`; and `Cloudflare/clef-2` on `/v1/systemone`) and recorded `dspark-nemotron-3.5-lightning-30b-a3b-nvfp4` as `kSlower` on `c4_decode` (`0.940×` due to `0.84 ms/step` DSpark tap-injection overhead on plain C4; isolated exception accepted by owner 2026-12-12, while plain `Lightning-30B-NVFP4` stays `kQualified`). Added declarative dense `qwen3` mapping (`bdb32d84`), 6-model `ml-drift` roofline sweep (`sm_86`/`sm_89`/`sm_121a`) with `Q40Q51Int8MmaKernel` (`f0f23a0b`, `1.84×–2.07×` on `sm_86`, `113–117 TFLOPS` on `sm_89`), capability-gated `PrefersVectorDecode128` + `FlashAttnVec256Selected` & SM-scaled `Float16Vec256` (`998c483a`), `kQ4_0` `kQ8VectorReduction` (`9c8f1519`), multi-owner absorbed MLA decode (`10ab77fb`, `-252` launches/step), NVFP4/FP8 `STACK:0` + all-zero row bitmask + `8`-CTA/SM + `GemvExperts` 2-pass `3`-CTA/SM (`0d6b53bc..fdb5da83`), `VerifyWidthSelector` nearest-band fallback + multi-slot plain-first calibration (`8b59720e`, `4b696ba2`), and all 9 external-review correctness fixes (`dc777f17`, `27ef61a9`).

**M3.10, text LLM & drafter fleet bring-up, Waves 4A–4H & D-142 qualification (2026-12-10..12-11).** Added native support, drafter pairings, and `src/runtime/approvals.cc` D-142 `kQualified` registrations for 22 new checkpoints/drafters across new families (`LFM2.5-8B-A1B` + DSpark, `MiniCPM5-2B` + DSpark, `MiniCPM5-15B-A2.5B` + DSpark, `Granite-4.2-8B`), the full 13/13 `Gemma-4` fleet (resolving `mtp-gemma-4-26b-a4b-it` `kUnresolved -> kQualified` at `5/5` blocks, `8/8` `faster`), `Clef` & `Clef-Flash` `Q8_0` on `/v1/systemone`, `Ternary-Bonsai-27B` (`Q2_0`, `PQ2_0 + DSpark Q4_1`), and `Qwen4-35B-A3B` (`Q8_0`, `Q8_0 + MTP`, `NVFP4`, `NVFP4 + DFlash2`), plus `Mistral-Small-4-119B NVFP4 + EAGLE` qualification; added budget-aware `rows_on_demand` host-VMM paging for untied `embedding.token` tables (`882c0771`), fixed the GGML Stream-K `flash_attn_ext_f16_process_tile` tile-end sync WAR race (`RE-096`, patch 0030), and documented remaining M3.10 carry-over items in [docs/model-support.md](docs/model-support.md) and [docs/plan.md](docs/plan.md).

**M3.9, hybrid drafter + history-copy adaptive speculation (2026-12-10).** Lifted drafter/history mutual exclusion across MTP, companion assistant, and block (DFlash2) drafters (`30f92704..38ee23c5`) with wave-level preemption, drafter-drop fallback, post-drafter suffix chaining, Prefix-Rollback Tail Splice, principal-isolated cross-conversation `CrossHistoryPool` (32-tok suffix index + `CrossHistoryRing`), canonical `H=15` multi-row verify defaults across all 7 qualified LLM/VLM formats (`llmp_verify_equiv_check`), `VisionLlm` media-token guards, and Whisper ASR single-pass bucket-16 verify (`2.12×–2.55×`); qualified in GB10 interleaved ABBA (`Qwen4-35B-A3B` GGUF+MTP `1.917×` code / `1.055×` prose, NVFP4+DFlash2 `1.3310×` code / `1.0465×` prose, `Gemma-4-26B` D-092 bit-identical); full record in [docs/m39-record.md](docs/m39-record.md).

**M3.8, Qwen4-35B-A3B support & optimization (2026-12-09).** Added full native support, ViT vision (`qwen3vl_merger`), 128-part `0 B`-VRAM n-gram PLE, native `1207` MTP & external DFlash2 drafters, and five waves of shared lossless GB10/`sm_89` roofline optimizations (jointly `nsys` signed off at `52d11ae8`, hardened through `353c8063`) across GGUF, Official FP8, RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3, and MLX-4bit; full record in [docs/m38-record.md](docs/m38-record.md).

**M3.5, model families (2026-11-30).** Completed M3.5 model-family serving, multimedia routes (`/v1/images/generations`, `/v1/videos`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/embeddings`, `/v1/systemone`), and D-142 performance qualification sweep; full record in [docs/m35-record.md](docs/m35-record.md).

**M3.6, engine components (2026-10-17).** One engine of shared components
over llmpalooza's own graph IR now serves every model M3 served (Gemma 2, 3
and 4 with their assistants, Qwen3.8 native with MTP and GGUF, DeepSeek V4
with DSpark, Qwen-Image-2.1), within the matched 1% speed gate of M3's
speed, bar the accepted exceptions listed in the record; a native importer (`llmp import`)
publishes the format-v1 artifacts they serve from, and the per-family
runners, plans, graph builders and serving classes are gone (the Python
importers of the experiments are no longer in the production path).
The entries below record each change; the record of the milestone is
[docs/m36-record.md](docs/m36-record.md). Re-import any v0 artifact (D-118).


### Added

- **M3.5 closeout & multimedia serving (2026-11-23..11-30):**
  - `Ming-Image-0.1-Design` 5-component RGBA text-to-image pipeline served on `/v1/images/generations` with same-prompt (`n=2/4`) and cross-bucket mixed-prompt batching (1..16 images) and honest `400` refusal on edits and non-divisible dimensions.
  - `/v1/videos` T2V and raw-image I2V serving for `LTX-2.5` (CausalVideoAutoencoder encoder + I2V) and `MiniMax-H3` (3D VAE encoder + FL2VA DiT conditioning), with background MP4 content download (`GET /v1/videos/{id}/content`), `DELETE /v1/videos/{id}` / `499 → kCancelled` lifecycle, and standalone ISO-BMFF PCM16 audio muxing (`EncodeMp4Rgb8WithPcm16`).
  - `Clef-Omni` DeepStack vision tower (generalized mid-layer residual injection) and AuT audio tower served on `/v1/systemone`.
  - `Inkling-2-Mini` VLM vision tower wired, Q-gated, and approved for multimodal chat serving.
  - All 5 `Qwen3-TTS` 12 Hz variants (`0.6B-CustomVoice`, `0.6B-Base`, `1.7B-CustomVoice`, `1.7B-VoiceDesign`, `1.7B-Base`) served and approved on `/v1/audio/speech` with base64/data-URI `reference_audio` + optional `reference_text` voice cloning on Base variants; `Breeze-TTS-2` D-142 qualified (`6/6` `faster`, `1.53×–2.77×`, 0 runaways across 192 utterances).
  - D-142 interleaved ABBA qualifications landed across remaining LLM/drafter/speech families (`qwen3.8-27b-nvfp4`, `qwen3.8-27b-mlx`, `nemotron-3.5-bolt-74b-a9b-24gb`, `inkling-2-mini`, `deepseek-v4-flash-iq2xxs`, `dflash2-qwen3.8-27b-q4_0`, `dspark-deepseek-v4-flash-0731-q8_0`, `breeze-tts-2`, and 4/5 `qwen3-tts-12hz` variants; see `docs/experiments/m35-perf-audit/`).
- GLM-4.7-Flash MXFP4_MOE (`unsloth/GLM-4.7-Flash-GGUF@0d32489e`, artifact `7553a485…`, content `6a4e16d7…`) and Q4_K_M (artifact `9e694681…`, content `04486f49…`) approved in `runtime/approvals.cc` as `glm-4.7-flash-mxfp4_moe` and `glm-4.7-flash-q4_k_m` (slice APPR-GLM-MX, envelope 32,768 context and four owners): both pass the pre-registered BF16 truth quality gate against `transformers` `bfloat16` `sdpa` (`zai-org/GLM-4.7-Flash@7dd20894`, `short` 1,023 targets at `n512`/`n8`/`n1`) and 4-slot contamination checks (`0.0` solo-vs-batched NLL drift; slice GLM-MX-QGATE), and pass speed against `llama.cpp` v0.6.0 (slice GLM32K: 8K/32K prefill 1.476x/1.491x MXFP4_MOE and 1.662x/1.587x Q4_K_M, 8K/32K decode 1.02x/0.98x and 1.04x/1.01x, MXFP4_MOE C1/C2/C4 1.09x/1.03x/0.98x).
- Qwen3.8-27B NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, artifact `16271518…`, content `2fb02f64…`) approved in `runtime/approvals.cc` as `qwen3.8-27b-nvfp4` (slice APPR-Q27-NV4, envelope 8,192 context and four owners): passes the 20-document multi-geometry quality gate (NV4-REGATE), short (1,023 targets) and depth (9,215 targets) quality gates against vLLM v0.33.0 (Q27-NV4-BF16), and every D-085 speed cell against vLLM v0.33.0 (8K prefill 3,078.40 tok/s / 0.965x, C1/C2/C4 0.976x/0.969x/0.920x, `greedy_ok: true`).
- gpt-oss-120b EXL3 4.02 bpw (`turboderp/gpt-oss-120b-exl3@2afc5709`, artifact `9395a084…`, content `3a363363…`) approved in `runtime/approvals.cc` as `gpt-oss-120b-exl3` (slice APPR-GO-EXL3, envelope 8,192 context and four owners): passes all 9 pre-registered quality comparisons against ExLlamaV3 v1.6.6 (`native-c512`/`c8`/`c1` vs `exl3-c512`/`c0`/`c8`, 4,092 targets) and every D-085 speed cell against ExLlamaV3 v1.6.6 (8K prefill 1.607x, 8K decode 0.958x, 1K C1/C2/C4 0.992x/0.975x/0.960x, `greedy_ok: true`).
- Gemma 4 12B GGUF Q8_0 (`unsloth/gemma-4-12b-it-GGUF@fc034cff`, artifact `d4d7660f…`, content `598f0ab1…`) and Q4_K_M (artifact `af98d2eb…`, content `e77cdf9b…`) approved in `runtime/approvals.cc` as `gemma-4-12b-it-q8_0` and `gemma-4-12b-it-q4_k_m` (slice APPR-G412, envelope 8,192 context and four owners): both pass the pre-registered 5-geometry quality gate against `llama.cpp` v0.9.0 on short (1,023 targets) and depth (9,215 targets), 4-slot contamination checks (0.0 solo-vs-batched NLL drift), and Q4_K_M passes every speed cell against `llama-server` v0.9.0 (8K prefill 0.989x warm, 8K decode 1.81x–2.74x, C1/C2/C4 1.850x/1.581x/0.993x, wall 1.077x at C4).
- Kimi-Linear-48B-A3B-Instruct Q8_0 (`bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47`, artifact `57050f35…`, content `faad113f…`) approved in `runtime/approvals.cc` as `kimi-linear-48b-a3b-instruct-q8_0` (slice APPR-KIMI, envelope 8,192 context and four owners): passes the pre-registered 5-geometry quality gate against `llama.cpp` v0.9.0 on short and depth, 4-slot contamination, and every speed cell against `llama-server` v0.9.0 (8K prefill 1.809x, 8K decode 1.070x, C1/C2/C4 1.033x/1.045x/1.072x).
- gpt-oss-20b MXFP4 (`ggml-org/gpt-oss-20b-GGUF@ef9b12f2`, artifact `c6e2d930…`, content `657d934f…`) approved in `runtime/approvals.cc` as `gpt-oss-20b-mxfp4` (slice APPR-GO20B, envelope 8,192 context and four owners): passes the pre-registered 5-geometry quality gate against `llama.cpp` v0.6.0 on short and depth, and every speed cell against `llama-server` b11429 (8K prefill 1.158x, 8K decode 1.100x, C1/C2/C4 1.153x/1.216x/1.263x).
- Qwen3.8-27B FP8 (`Qwen/Qwen3.8-27B-FP8@017b9c7a`, artifact `d79f7cff…`, content `440d1d7b…`) approved in `runtime/approvals.cc` as `qwen3.8-27b-fp8` (slice APPR-Q27-FP8, envelope 8,192 context and four owners): passes the 20-document multi-geometry quality gate (NV4-REGATE) and every D-085 speed cell against vLLM v0.33.0 (FP8-PREFILL: 8K prefill 0.931x, 8K decode 1.022x, C1/C2/C4 1.025x/1.004x/0.919x).
- Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, official NVFP4 + MXFP8 ModelOpt, text only) imports through its mapping (looped layers 6-17 x 3 as 48 visits, block attention residuals, message gates; slice INK-4b) and is quality-gated against vLLM (not yet approved: speed, the drafter and images are open). A mapping may declare a small dense table's stored convention (`TensorRule::relayout`: transposed, or lag-major taps reversed), widened to F32 at import. **Fixed:** a de-interleaved NVFP4 gate/up table (ModelOpt parameter groups) now writes its block scales in the scale atoms its layout declares (RE-094); a chat template ending a turn with two adjacent control tokens now stops at the first.
- Gemma 4 E4B serves images, and an image beside an audio clip in one turn (slice AUDIO-3). Its mmproj's vision tower imports with `--component vision` (clipped linears read as the projection's parameters, the standardization only where the mmproj has it, image rows causal in the LLM) and is approved as `gemma-4-e4b-it-vision-bf16`. A model's `encoder` may now be an array of encoder IDs, one per media kind (a configuration-surface minor bump, D-129 as amended): two encoders of one kind are refused at startup, parts of both kinds render in prompt order, each encoded and keyed by its own tower, the response's `llmp` carries both `images` and `audio`, and a part of a kind the model has no encoder for is a `400`. Gated against transformers: the tower within its own BF16 spread on seven images, ten image+clip turns teacher-forced within the pooled BF16 spread. A lease refused because a model's weight files are closed now says so.
- Gemma 4 E4B's audio tower imports from the release's own safetensors (`llmp import DIR --component audio`, slice AUDIO-2), beside the unsloth mmproj's path: `attn.softplus_scale` folds `per_dim_scale` to `softplus` at import (binary64, one rounding to F32, recorded in the artifact) and the depthwise kernel's unit axis squeezes and widens to F32; a bias-free `conv.spatial` now reads a BF16 kernel through an exact convert (it took only F32). The tower's gates against transformers pass on this artifact, approved as `gemma-4-e4b-it-audio-safetensors` (see the audio experiment's README).
- Qwen3.8-27B EXL3 4.0 bpw and 3.0 bpw approved (slice REGATE-2, `qwen3.8-27b-exl3-4.0bpw` and `-3.0bpw`): both pass the large-corpus quality gate (20 fresh documents, 20,460 rows, the truth's eager-against-sdpa spread in the PPL and hard-row bounds, written before any dump) against transformers BF16 and ExLlamaV3 v1.6.6 at 512-, 64- and 1-row chunks; speed already inside D-085 (8,192 context, four owners).
- Gemma 4 31B EXL3 2.50 bpw mul1 and 3.00 bpw mcg approved (slice G4-31 re-gate, `gemma-4-31b-it-exl3-2.50bpw` and `-3.00bpw-mcg`): both pass the large-corpus quality gate (20 documents, 20,460 rows, the truth's eager-against-sdpa spread in the PPL and hard-row bounds, written before any dump) against transformers BF16 and ExLlamaV3 v1.6.6 at 512-, 8- and 1-row chunks; speed already inside D-085 (8,192 context, four owners).
- `/v1/images/generations` and `/sdapi/v1/txt2img` serve `n > 1` on Qwen-Image-2.1 (slice C8-N): image i is the single image of seed base + i (a full denoising run each, one admission and swap per request; the SD WebUI response reports `all_seeds`), where it was refused with `400 unsupported_batch_size`. Edits (`/v1/images/edits`, `/sdapi/v1/img2img`) still refuse.
- `kv_cache_encoding = "q8_0"` on MLA's latent cache (GLM-4.7-Flash; slice GLM-F5): the cells decode to F16 beside `ggml.flash_attn_ext.mma_mla`, a per-alias opt-in (612 bytes a token a layer against 1,152) that passes its quality gate against llama.cpp's F16-KV truth on bounds from llama.cpp's own q8_0-KV cost ([report](docs/experiments/m35-glm-f5/README.md)); it was refused at configuration before. The scalar reference's quantized state row accepts up to 1,024 values. GLM-4.7-Flash Q4_K_M and MXFP4_MOE are imported and pass their teacher-forced scores against llama.cpp v0.6.0; their speed, concurrency and long-context rows are open.
- Gemma 4 31B EXL3 (`turboderp/gemma-4-31b-it-exl3`) 4.00, 3.00 and 2.00 bpw mul1 approved (slice G4-31): inside the truth-spread quality bounds against transformers BF16 and ExLlamaV3 in Gemma 4's own turn, 8K prefill 2.26-2.31x and decode 0.954-1.168x of ExLlamaV3 v1.6.6, envelope 8,192 context and four owners; 2.50 mul1 and 3.00 mcg stay unapproved pending a larger pre-registered corpus ([report](docs/experiments/m35-g4-31/README.md)).
- Approval entries for Llama 4 Scout UD-Q4_K_XL (GGUF) and Gemma 4 26B-A4B EXL3 at 2.54 and 4.10 bpw (slice APPR): their measured envelopes are now defaults; the other served rows' missing approvals and what each needs are recorded in `docs/model-support.md`.
- NVFP4 decode kernels over int8 and over the declared-W4A4 FP4 activations (dp4a over E2M1 codes; slice XM8c) and the policy choice `product declared_fp4_decode` (off): the kernels are built and unit-tested but no setting, mapping or served checkpoint selects them, so decode is unchanged (Qwen3.8 27B NVFP4 speculative C1 21.3-22.1 tok/s with and without, 70B and 27B C1-C8 within main's range) ([report](docs/experiments/m35-xm8c/README.md)).
- `[models.NAME] recurrent_state_encoding = "f16"` stores Gated DeltaNet recurrent state in FP16, as ExLlamaV3 does (slice Q35-C8). Arithmetic stays F32 and the state is rounded once a pass, which halves the state and spill bytes. Decode is 1.01-1.05x faster on Qwen3.8-27B EXL3 and Qwen3.5-4B NVFP4, and the GDN step 2.14x faster at C4. The mode is off by default because it moves some checkpoints measurably further from the BF16 truth. The default stays `"f32"`, and a conversation kept under one encoding is refused under the other.
- Llama 3.3 70B Instruct is served in AWQ (`casperhansen/llama-3.3-70b-instruct-awq`), act-order GPTQ (`shuyuej/Llama-3.3-70B-Instruct-GPTQ`) and act-order compressed-tensors (`RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16`) (slice F11-4): their `approvals.cc` entries pin the archived sources, inventories and spec digests, with the gates' envelope (10,240 context, four owners). Quality passed against vLLM and an FP32 truth (F11, F11-2a) and every speed cell within D-085 of vLLM (F11-3: C4 0.939, 0.921, 0.923). See docs/model-support.md.
- Absorbed MLA attention at head 320 / value 256 (Mistral Small 4's latent attention) runs GGML's fused tensor-core flash attention (slice MLA320; `ggml.flash_attn_ext.mma_mla`, upstream `case 320`: 32 query heads a tile, GQA ratio a multiple of 32, cells padded to 256) instead of the decomposed product/softmax/product. On spark-b, Mistral Small 4 MXFP4 at depth 7,680 prefills at 1,611-1,622 tok/s against 443-446 and decodes at 38.7-40.3 tok/s against 18.1-19.4; every measured depth from 256 is faster, and the quality gate against llama.cpp is unchanged ([report](docs/experiments/m35-mla320/README.md)).
- Mistral Small 4 119B (`mistral4`) imports from GGUF (MXFP4_MOE, UD-Q4_K_XL), transformers-form safetensors and EXL3 (2.03, 3.03, 4.03), passes its quality gates against llama.cpp and ExLlamaV3, and its two GGUFs are approved (slice F8; the EXL3 exports wait on their speed gate); the GGUFs serve faster than llama.cpp v1.0.0, the EXL3 exports slower than ExLlamaV3 (open). It adds the Llama 4 position query scale and a plain-softmax flag to `attention.mla`, a padded EXL3 kv_a, and ExLlamaV3's per-expert routed scale (`mlp.None`). GGUFs that do not state the query scale serve up to 8,192 tokens and refuse longer prompts with the cause.
- `kv_cache_encoding = "q4_0"` serves dense attention at head sizes 64 and 128 (slices KVQ4 and KVQ4-2): the cache stores Hadamard-rotated keys and values as llama.cpp does for a quantized cache (its queries rotate alike, the output rotates back), which is what made llama.cpp's Q4_0 four times cheaper than ours on gpt-oss's outlier-heavy keys; gated against llama.cpp's own Q4_0 cache on gpt-oss 120B (short 176 vs 174 hard mismatches, depth 2715 vs 2734) and Muse Glimmer 30B (docs/experiments/m35-kvq4). Head size 256 refuses at configuration until gated. GGML patch 0024 fixes the vector attention's Q4_0 key product (signed codes; RE-075); several-row attention over a Q4_0 cache reads it decoded to F16 (`llmp.kv_decode.f16`). `q8_0` and `f16` are unchanged. `tools/reference/llamacpp_logits.cc` takes `--cache-type-k`/`--cache-type-v` (`src/components/{attention,attention_core}.cc`).
- `kv_cache_encoding = "q4_0"` is a recognized choice (slice KVQ4) that refuses at model setup for every model, naming the open defect, until its quality gate against llama.cpp's own Q4_0 cache passes (Muse depth and gpt-oss fail; docs/experiments/m35-kvq4). GGML patch 0024 fixes the vector attention's Q4_0 key product (signed codes; RE-075), and several-row attention over a Q4_0 cache reads it decoded to F16 (`llmp.kv_decode.f16`). `q8_0` and `f16` are unchanged.
- Phi-3.5-mini-instruct and Command-R 7B (12-2024) Q8_0 GGUFs are served (slice F9a), with quality gates against llama.cpp v0.6.0 on the same files (20 comparisons) and speed against llama.cpp (Phi-3.5 1.06x prefill at 8K, 1.07x decode; Command-R 1.39x prefill, 0.96x decode; both faster batched; docs/experiments/m35-f9a-phi35-commandr). Non-grouped attention at head sizes 64, 80, 96 and 112 uses upstream's 16- and 64-row query tiles (it had only 8 and 32), which closed a 0.77x prefill gap on Phi-3.5. The BPE vocabulary accepts normal tokens whose text is outside the byte alphabet (Cohere's emoji and symbols), and Command-R's default chat template stops at `<|END_OF_TURN_TOKEN|>`.
- Qwen3.8-27B's EXL3 (4.0 and 3.0 bpw), official FP8 and ModelOpt NVFP4 releases import (slice F17c): `attention.gdn` runs value heads in the checkpoint's key-grouped order where the import cannot permute them (EXL3 trellis; multi-block FP8, whose block-granular move is not built; no `gdn.value_heads_tiled` fold recorded), HF block FP8's BF16/F16 block scales widen exactly to F32 at import, and the qwen35 mapping declares ModelOpt's NVFP4 MLP and head `input_scale` tensors. Not yet qualified or served.
- Chat Completions `logprobs` (T6a-4): `logprobs: true` with `top_logprobs` 0 to 20 returns `choices[].logprobs.content[]` (`token`, `logprob`, `bytes`, `top_logprobs`) for the answer's tokens, in the JSON body and in each streamed content delta, scored by the literal route's device record. Reasoning tokens carry none; a token splitting a UTF-8 sequence keeps its raw `bytes`. A request with `tools`, or a channel-format model, is refused with a 400 (`src/runtime/{api_chat.cc,api_output.cc,api_stream.cc,service_request.cc}`, [contract](docs/runtime-serving.md#chat-logprobs)).
- `/v1/audio/speech` runs Qwen3-TTS 12 Hz 0.6B CustomVoice (slice P6a-2g; quality gates pass; batched speed not yet at upstream's: RTF 1.23 to 1.47x at C2/C4). `llmp import CHECKPOINT --store STORE --speech-codec CHECKPOINT/speech_tokenizer` publishes its talker, code predictor and codec as one speech composition; the runtime reads the talker artifact's `config.json` controls and `generation_config.json` defaults, builds upstream's streaming prompt from the text, the CustomVoice speaker (`voice`) and the `language` extension, generates frames batched across requests (seeded sampling as upstream's: suppression, the repetition penalty over generated codes, temperature, top-k and top-p for code 0 and the predictor's codes; `temperature` 0 greedy; `seed`, `top_k`, `top_p`, `repetition_penalty` extensions) and decodes them through the codec in upstream's 300-frame chunks after 25 frames of context. `wav` and `pcm` (16-bit at the codec's `output_sample_rate`, 24 kHz) are returned whole; a talker step refused for room is relieved and the batch rerun, else `503`; `speed` other than 1, `stream`, a voice that is not a speaker (OpenAI's names included), an instruction to a 0.6B checkpoint and a dialect language are a `400`. Served speech models list `output_modalities: ["audio"]` and `llmp.speech` on `/v1/models`. Gates: [m35-p6a-qwen3-tts](docs/experiments/m35-p6a-qwen3-tts/README.md) (`src/runtime/{engine_speech.cc,engine_pipeline.{h,cc},service_backend.{h,cc},api_dispatch.cc,api_media.cc,api_output.cc,api_server.h,api.h,component_build_pipeline.cc}`, `src/spec/stored.{h,cc}`, `src/cli/import.cc`, `tools/reference/qwen3_tts_talker_golden.{py,sh}`, `tests/unit/{qwen3_tts_speech_gpu_test,speech_frames_test,api_test}.cc`).
- `chat_template_kwargs` on the Chat Completions route and a `chat_template_kwargs` model setting for its defaults (slice CTK). A request sets the variables its model's chat template reads: `enable_thinking`, `thinking`, `preserve_thinking`, `reasoning_effort`, and any other name the template uses (Muse Glimmer's `reasoning_strength`, `knowledge_cutoff`, `current_date`, `tool_namespace_descriptions`). A name the template does not read, a wrongly typed value or a name the request owns (`messages`, `tools`, ...) is a 400, never ignored. Rendering equals transformers' `apply_chat_template` with the same kwargs, text and token IDs, on all 12 supported Jinja templates (600 cases) (`src/chat/template.cc`, `src/chat/jinja_vars.cc`, `src/runtime/api_chat.cc`, `src/runtime/service_request.cc`, `tools/reference/chat_kwargs_golden.py`, `docs/experiments/m35-ctk/`).
- Gemma 4 26B-A4B EXL3 MoE serves (D2f-2a; turboderp 2.54 and 4.10 bpw): the experts' trellis, `suh` and `svh` are read from multi-part expert slabs and routed per projection, and a routed launch takes up to 16,777,215 pairs (was 4,096).
- Video input is served on Gemma 4 26B-A4B (`video_url` parts with inline `data:` URLs), its reply-score gate (G4) passing on two clips whose answers depend on frame order and count against HF's F32 forward, with the dropped-frames, reversed-frames and grey controls outside; 31B still refuses video (`400`, "video not yet qualified"): against its own HF truth its real arm passes, but its count clip's controls fall inside the gate (slice P5b, `docs/experiments/m35-p5-video/README.md#p5b`). On the cohort path a video is decoded and fitted on the node's media worker thread instead of the driver, so a long stream no longer stalls the other members or admissions; a constant-rate stream stating no frame rate (a MediaRecorder WebM) takes its packets' mean interval (`fps_from_timestamps` in `llmp.media_fit`) instead of being refused (a variable-rate one is still refused: PyAV states no rate for it either); an earlier turn's video keeps its frames (the fit memo), and new videos drop frames before new images shrink; the frames' size is the bitstream's cropped size, the decoder bounded and charged at the larger of it and the container's; an MP4 video with item tables is read (`src/runtime/{media_worker.{h,cc},service_cohort.cc,service_request.{h,cc},service_backend.h,engine_vision.{h,cc}}`, `src/chat/{media_decode.h,media_decode_ffmpeg.cc,media_intake.{h,cc},chat.h}`).
- Gemma 4 E2B Q8_0 GGUF serves, approved as `gemma-4-e2b-it-q8_0` (envelope: 8K context, four owners). Against llama-server on the same Spark: 8K/32K prefill +146%/+163%, decode +34%/+27%, C1/C2/C4 aggregate decode +33%/+20%/+19%; quality passes against transformers BF16 in the model's turn (slice F16f-a, `docs/experiments/m35-f16-gemma4-e4b/`) (`src/runtime/approvals.cc`, `tests/unit/gemma4_small_models_test.cc`).
- Llama 4 Scout 17B-16E serves as a text model from the `UD-Q4_K_XL` GGUF (F7a). Its logits match llama.cpp's within llama.cpp's own spread. Against llama.cpp it is faster at 8K and 32K (prefill +40%/+27%, decode +14%/+11%) and within 3% at C1 to C12. The mapping now classifies the HF text config's training and provenance keys, requires SiLU, and ignores ModelOpt's activation and FP8 KV scales ([report](docs/experiments/m35-f7-llama4-scout/README.md)).
- The importer reads ModelOpt NVFP4 routed experts stored stacked and input-major (Llama 4 Scout NVFP4, F7b): each plane is transposed into output-major scale atoms, and the shared tensor scale becomes per-expert. Scout NVFP4 imports and its quality passes against a float32 truth, but it is not served yet: it is slower than vLLM in every speed cell ([report](docs/experiments/m35-f7b-llama4-nvfp4/README.md)).
- The runtime logs the host's MemFree, Cached and MemAvailable before and after the node's start, warning (RE-057) when the start's allocation must come out of a large page cache, and each recorded graph's instantiation time with the host's memory and the direct-reclaim and compaction stalls across it, warning when there were any; the runner report's `capture` object gains `host_free_min_bytes`, `host_cached_at_min_bytes`, `host_stalled` and `host_stalled_instantiate_seconds`, and the swap table `host_before_start` and `host_after_start` (slice PCache) (`src/platform/memory_pressure.{h,cc}`, `src/engine/step_runs.cc`, `src/runtime/serving.cc`).
- `llmp import` reads the Qwen3-TTS 12 Hz talker checkpoints (0.6B and 1.7B; CustomVoice, Base and VoiceDesign) as one Qwen3 decoder stage over summed codebook rows (`qwen3_tts` mapping, slice P6a-2b). Not served: the code predictor, the prompt and `/v1/audio/speech` are still owed, and the route still refuses (`src/spec/mappings/qwen3_tts.{h,cc}`, `src/components/summed_embedding.cc`, `src/import/writer.cc`, `tests/unit/import_models_test.cc`).
- Gemma 4 E4B qat UD-Q2_K_XL GGUF serves, approved as `gemma-4-e4b-it-qat-ud-q2_k_xl`. Its TQ2_0 per-layer table, paged by rows, now runs on the decode library's rows kernel over one native slot tensor. Before, planning refused it with "selected rows require a complete split table". It passes against llama.cpp at all five geometries and is faster than llama-server at C1-C4 (slice F16e-rest, `docs/experiments/m35-f16-gemma4-e4b/`) (`src/kernels/decode/selected_rows.cc`, `src/runtime/approvals.cc`).
- Literal Completions take vLLM's `ignore_eos: true`: the reply runs to `max_tokens` past the model's stop tokens (stop strings still apply); before, it was refused.
- PDF page images for vision models (DocIn-2c): when the request's model takes images, each page of a PDF in an Anthropic `document` block or an OpenAI `file` part is also drawn by `llmp-pdf` (PDFium's renderer, 144 dpi, at most 4 Mi pixels, lossless PNG) and given to the model as an image after the page's text, through the same image intake as any image; a PDF with no text layer is its page images alone for such a model (still `400`, no OCR, for any other), and a model without images gets exactly the text it had. A PDF whose page images do not fit the request memory or the image budget is refused (`413`/`400`) for a vision model rather than sent as text alone. The pages match poppler's `pdftoppm` and `pdftocairo` on 14 fixture pages (ink-mask F1 at least 0.9999), and Gemma 3 4B answers 5 of 5 picture-only questions from our pages as from poppler's (slice DocIn-2c, `docs/experiments/m35-docin2c/`) (`src/pdf/{pdf_text,pdf_png,llmp_pdf}.*`, `src/chat/document_intake.{h,cc}`, `src/runtime/{pdf_extract,api_messages,api_chat,api}.*`). `llmp-pdf`'s protocol is now version 2.
- PDF document input (DocIn-2b): an Anthropic `document` block (`base64` source, `application/pdf`) and an OpenAI `file` part (`file_data` data URI or base64 with a PDF type or `.pdf` name) become one framed `<document>` per page with text (`<source>NAME, page N of M</source>`), read from the PDF's text layer by `llmp-pdf`, a separate confined PDFium process the runtime starts per PDF (killed when the client leaves, its address space and output bounded from real memory; right-to-left lines come out in logical order). An encrypted PDF, one with no text layer (no OCR) and a damaged one refuse with `400` saying so; a bound passed is `413`; the core profile (no `pdf` module) refuses PDFs by name. The intake memory charge for a document is now its decoded bytes plus its framed text, not 1.5 times the bytes. A `file` part outside a user message on Chat Completions is refused, as on Messages (slice DocIn-2b) (`src/pdf/`, `src/platform/process.{h,cc}`, `src/chat/document_intake.{h,cc}`, `src/runtime/{pdf_extract.{h,cc},api_chat.cc,api_messages.cc}`). The package installs `llmp-pdf` in `/usr/libexec/llmp` when the module is built
- Plain-text document input (DocIn-1): an Anthropic `document` block (`text`, `base64` or `content` source) on `/v1/messages` and an OpenAI `file` part with inline `file_data` on `/v1/chat/completions` become one framed text part of the turn (text/*, JSON, YAML, XML and source code, UTF-8, counted by the model's tokenizer). PDF, HTML, Office formats, `file_id`, `url` sources and citations refuse with `400` until their slices land
- `exact_verify` model setting: D-092's exact speculative verify (every verify row bit-identical to its one-row decode) on Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF stores, off by default; refused elsewhere and without speculation (slice VQ).
- Video input groundwork for Gemma 4 26B-A4B and 31B, **refused with `400` ("video not yet qualified") until its reply-score gate (G4) passes** (a per-recipe guard, `kGemma4VideoQualified`): the chat route's parse, decode, sampling and fit paths exist and are tested directly: `video_url` parts with inline `data:` URLs (H.264, HEVC, VP8, VP9 and AV1 in MP4/MOV and Matroska/WebM), decoded by MediaIn's FFmpeg on the host, 32 frames sampled and fitted as transformers' `Gemma4VideoProcessor` does, each with its `MM:SS` timestamp, and run through the gemma4v tower; past the context's room every video takes fewer frames. Sampling, prompt ids and frame pixels match the processor (within 0.02 dB of its frames' PSNR to the source); the reply-score gate against HF's F32 forward (G4) is not yet passed, so video is not claimed served (slice P5, `docs/experiments/m35-p5-video/`) (`src/chat/{media_decode_ffmpeg.cc,video_sample.{h,cc},media_intake.cc,chat.cc,template.cc}`, `src/runtime/{api_chat.cc,service_request.cc,engine_vision.{h,cc}}`, `src/spec/mappings/vision_siglip.cc`). The six gemma4v tower artifacts are re-imported with the video recipe (new IDs). Containers whose sample tables count more samples than their bytes, and streams stating no frame rate, are refused.
- WebP, HEIF, AVIF, GIF, TIFF and BMP image inputs and MP3, AAC, FLAC, Opus and Vorbis audio inputs, decoded through FFmpeg (source-lock module `media`: FFmpeg 9.0.2 and dav1d 1.5.4, linked dynamically and shipped in `/usr/lib/llmp`, D-136). The module is shipped by default (`LLMP_MODULES=default`); the copyleft-disabled build (`--modules ''`) keeps stb_image and libjpeg-turbo for PNG and JPEG and refuses the other formats with `400` (slice MediaIn) (`src/base/media.{h,cc}`, `src/chat/`, `third_party/`).
- `/v1/systemone` decision records take `images` (base64 data URLs or raw base64; remote URLs refused; `videos` refused with `400` until video input lands) when the decision model's entry names its vision `encoder` (the repository's BF16 mmproj, approvals `clef-vision-bf16` and `clef-flash-vision-bf16`); each image's rows follow the system turn's `STATE:` line as upstream's `encode_record` places them, and its pixels, decode and rows are charged to the request memory. An encoder refused for room is relieved and retried, then answered `503`. The six Clef and Clef-Flash artifacts are re-imported with `rope_sections` (new IDs). Every image case of all six Clef and Clef-Flash arms passes its gate; Clef BF16 is gated against upstream with a float32 vision tower (upstream's BF16 tower is the larger error); Clef-Flash's image records are 1.3 to 1.6 times slower than llama.cpp and transformers, the encoder up to half of a record (slice P1c, `docs/experiments/m35-p1c-clef-images/`) (`src/runtime/{api.h,api.cc,api_systemone.cc,decision_record.{h,cc},engine_pipeline.{h,cc},component_build_pipeline.cc,component_domain.cc,llm.cc,service_backend.cc,approvals.cc}`, `src/spec/{decision.h,mappings/clef.cc}`, `src/config/node_config.{h,cc}`). Test goldens may live in an experiment's arm (`experiment/arm`).
- Qwen3-VL's vision tower (slice P3b-1b). The clip mapping imports a `qwen3vl_merger` mmproj (Qwen3.8-27B's: `qwen38-vision`, `b397dd9e…`, approval `qwen3.8-27b-vision-bf16`), so a Qwen3.8-27B model entry with `encoder =` takes images on the chat routes, each image's rows placed by the merged grid its tower outputs. New shared pieces: `conv.spatial` `paired` (two kernels summed), `embedding.position` `side` (a square table resized bilinearly with aligned corners), `rope.spatial` `layout` `vision` and `qkv` (GGML's VISION sections over a fused QKV), and `merge.spatial` (2x2 block merge). `runtime::EncoderGridOf` gives an image's grid; `VisionImage::grid_w`, `grid_h` carry it into each span. A vision LLM whose rows are causal (`span_layers` `none`) no longer needs its prefill chunk to hold an image whole. Media prompts still run without drafters. An image takes at most 2,304 cells (the GB10's measured fit; mtmd allows 4,096). `merge.spatial` takes `order` and `embedding.position` `corners` (`half_pixel`). Gate statistics: the top-32 logits difference floors both sides at −20 nats (`tools/reference/gemma3_mtmd_golden.py`). Qualified against llama.cpp mtmd: the tower's rows within twice mtmd's own encoder spread, a wrong-rotation control outside, and the chat route's teacher-forced scores within mtmd's floored spread (`docs/experiments/m35-p3b1-tower/`) (`src/components/{spatial.cc,vision_blocks.cc,catalog.cc}`, `src/spec/mappings/vision_siglip.cc`, `src/runtime/{engine_vision.{h,cc},service_request.cc,approvals.cc}`).
- Multi-section rotary positions (M-RoPE) for image rows (slice P3b-1a). A media prompt's spans state their merged grid (`Llm::PromptMedia::grid_w`, `grid_h`); a model whose steps rotate by multi-section positions places each image's rows at its grid and every later row, decode steps included, at its shifted position (transformers' `get_rope_index` and llama.cpp mtmd's rule), and refuses a span without a grid. `SegmentWork::rope_positions` is replaced by the slot's rotary map (`SegmentWork::rotary`, `DecodeWork::rotary`, `engine::RotaryGrid`). `attention.dense` takes `rope_sections` (GGML's interleaved multi-section rotation), which the qwen35 mapping reads from `rope.dimension_sections`, so Qwen3.5-family artifacts get new IDs on re-import: the published Qwen3.8-27B Q4_K_M (`d8810caf…`), its MTP and DFlash2 drafters (`da0579be…`, `fa4cc11c…`) and Ornith 1.5 35B-A3B (`e3a2c507…`) are re-imported and their approvals re-pinned (`tests/unit/data/v1_frozen/v1-ids.json`, `src/runtime/approvals.cc`); their text steps rotate as before. QSA's fused prep (`llmp.qsa.prep`, both schedules) turns each pair by its section's positions (`PackedSections`). Qwen3.8 Flash Next refuses a media prompt placed by grids before any work (its QSA block keys place blocks by cell; `ModelRunner::reads_block_positions`). Drafters take no rotary map yet: media prompts already run without them. A diagnostic state snapshot of a conversation with media grids is refused. Qualified on Qwen3.8-27B Q4_K_M with llama.cpp mtmd's encoder rows (`docs/experiments/m35-p3b1-mrope/`); the tower itself is P3b-1b (`src/engine/{injected_rows.h,step_inputs.{h,cc},step_transaction.cc,decoding.{h,cc},model_runner.{h,cc}}`, `src/runtime/{serving.h,llm.cc,llm_prompt.cc,llm_execution.cc}`, `src/components/{attention.cc,rotation_reference.cc}`, `src/spec/mappings/qwen35.cc`, `src/kernels/ggml/{llmp_ops.{h,cc},llmp_fused.cu,qsa_sparse.cu,imrope_section.cuh,lower.cc,capabilities.cc}`).
- Act-order affine weights (`permuted_split`, D-133) run on the device: an act-order product gathers its input by the weight's input order into the call's scratch and runs `affine.split`'s kernel over the same bytes (the vector, GLU, matrix and expert products; the row gather places values itself), so act-order GPTQ and compressed-tensors products are planned rather than refused (slice F11b-2) (`src/kernels/decode/{operand.h,decoders.cuh,templates.cuh,launch.h,decode_affine.cu,products.{h,cc},implementations.cc,selected_products.cc,selected_grouped.cc,grouped_route.{h,cu}}`, `src/kernels/ggml/lower.cc`, `src/engine/expert_slab.cc`, `src/execution/format_coverage.cc`). `decode::Operand` grows to 72 bytes. On the GPU the row gather of the six archived act-order modules is bit-equal to GPTQModel's dequantization, and their vector and matrix products agree with same-author F64 sums of those rows (an internal check, not an independent reference); order entries past K read as 0 and are never written (`docs/experiments/m35-f11b2-permuted-products/`). On the GB10 they run within 10% of `affine.split` on the same bytes in 10 of 14 measured cells, and on the RTX 3080 Ti in 12 of 14. The GB10's run-to-run effect on these cells is about ±10%. They are slower on the GB10 in four cells: v_proj at 512 rows 1.32x, a 64-expert MoE shape 1.20x and 1.11x, the gate/up GLU at 4 rows 1.10x. On the RTX 3080 Ti they are slower in two: v_proj at 512 rows 1.11x, the MoE shape at 512 1.14x. These cells are an accepted exception pending F11's end-to-end comparison against vLLM; F11b-3 (plan.md) removes most of the extra input pass. Serving these models against vLLM is still owed (F11).
- Builds compile through a pinned ccache 4.14.3 shared by every tree on a host and bounded at 20 GB, so a fresh worktree recompiles only what no tree compiled before (a warm full spark-native build takes 52 s); hits carry no tree path (slice tools3a) (`toolchains/`, `cmake/toolchains/sdk.cmake`, `CMakeLists.txt`). `tools/refbuild` keeps one reference build of a commit per host for gates' old arms, with bounded retention (`mise run refbuild`; docs/workflow.md).
- Act-order GPTQ (`desc_act: true`) and compressed-tensors (`actorder: group`) checkpoints import: a weight whose `g_idx` is not static group order is stored in the affine encoding's new `permuted_split` layout, its K axis sorted by group once at import and the order kept as an `input_order` part (D-133; slice F11b) (`src/format/{encoding,layout,tensor_format}.{h,cc}`, `src/import/{checkpoint,route}.{h,cc}`, `src/import/readers/safetensors.cc`, `src/kernels/reference/decode.{h,cc}`). A `g_idx` whose groups are not whole groups of the group size is still refused. The CPU reference decodes the layout bit-equal to GPTQModel 7.8.0's dequantization on both archived act-order Llama 3.3 70B checkpoints (`docs/experiments/m35-f11b-actorder-decode/`). No device product takes the layout yet, so these artifacts are refused at planning rather than served.
- `tools/source_manifest.py` prints one reproducible digest for a commit's files or a synced copy of them, so a timing or quality record's "built from commit Y" can be checked from Git (slice D3a-f).
- Gemma 4 E4B takes audio (slice P4b) (`src/runtime/{engine_vision,component_build_vision,service_request,service_backend,approvals,api_media}.{h,cc}`, `src/chat/{chat.h,chat.cc,template.cc}`, `tests/unit/{audio_serving_gpu_test,audio_quality_gpu_test,chat_test}.cc`, `tools/reference/audio_gemma4_golden.{sh,py}`, `docs/experiments/m35-p4-audio*/`): a model whose `encoder` is an audio tower takes chat `input_audio` parts and answers `/v1/audio/transcriptions` (through the batching cohort, with the model's own ASR prompt from its encoder's data; `stream` and `timestamp_granularities` are refused). Each clip is decoded, resampled and split into 30 s windows and reported in the response's `llmp.audio`; `/v1/models` lists its input modalities and `llmp.transcription`. Audio prompts batch beside text prompts. Served: its pre-registered WER gates against transformers and llama.cpp pass. Two pre-registered score gates failed on resampled library input (their bound held no resampler variance) and were superseded by a pre-registered re-gate on quality (`bounds-p4b3.json`), which passes the resampler 12 of 12 and the model path 11 of 12, its one failing case accepted as an exception.
- Gemma 4 E4B and E2B text decoders import and run, gated but not yet approved: E4B's approval waits for a launch-ordering fix at its KV-shared layers (X3) and a re-gate, and E2B fails its PPL gate (slice F16e; speed measured on E4B Q8_0 only) (`src/components/{per_layer.cc,attention.cc,step.cc,component.h}`, `src/model/state_contract.{h,cc}`, `src/spec/{mapping,expr}.{h,cc}`, `src/spec/mappings/{gemma4.cc,rules.h}`, `src/engine/{ple_rows.h,model_runner.cc,step_transaction.cc}`, `src/import/{writer,source_mapping}.cc`, `src/planner/{pattern,partition}.cc`, `src/kernels/ggml/ops.cu`, `src/runtime/model_settings.{h,cc}`, `docs/experiments/m35-f16-gemma4-e4b/`):
  - per-layer inputs (`side.per_layer`, `residual.per_layer`) and KV-shared layers (`attention.dense` `kv_layer`, state contract `shared_in_stage`). The shared layers own no state, and spill, restore, paging and rollback see their owners' state alone. A prompt chunk without outputs skips the layers past the last owner.
  - a 512-row prompt-chunk policy for targets with per-layer inputs. History-copy speculation is off by default for any target with per-layer inputs or KV-shared layers: its verify is not qualified there (E4B's parted from decode: a launch-ordering race at KV-shared layers, X3). The shared layers' never-read K, V and K norm are not imported.
  - **Fixed:** a proportional rotation (`rope_partial_factor`) was fused into the norm-rope-sections kernel as a whole rotation (Gemma 4 from transformers, MLX or EXL3 configs; no served model).
  - row-paged tables with rows wider than a block get a large enough landing. A masked `soft_max` row wider than shared memory now runs upstream's global-memory kernel instead of refusing.
- Gemma 4 E4B's audio tower imports and runs as an encoder stage (slice P4, first part) (`src/components/audio_blocks.cc`, `src/components/{spatial,spatial_blocks,conditioning_blocks,decision_head,catalog}.cc`, `src/spec/mappings/audio_conformer.{h,cc}`, `src/spec/stage_recipe.h`, `src/import/{stage_recipe,image_pipeline}.cc`, `src/chat/audio.{h,cc}`, `src/runtime/audio_input.{h,cc}`, `src/runtime/component_build_pipeline.cc`, `tests/unit/{audio_test,audio_blocks_test,audio_reference_test,audio_encoder_gpu_test}.cc`, `tests/support/audio_golden.h`, `tools/reference/audio_gemma4_golden.{sh,py}`, `tools/reference/llamacpp_mtmd_vision.cc`, `docs/experiments/m35-p4-audio*/`): `llmp import MMPROJ --component audio` maps a GGUF mmproj's gemma4a conformer (the `clip_audio` mapping), its clipped linears' bounds read at import as parameters; its rows are within transformers' own BF16 spread on every 30 s window. The host decodes WAV (PCM 8/16/24/32-bit, float 32/64, extensible; channels averaged), resamples to the encoder's rate with a Kaiser-windowed sinc gated against soxr, splits long audio into 30 s windows and computes transformers' Gemma 4 log-mel features. Not served yet: E4B's text decoder is refused, and audio in chat and `/v1/audio/transcriptions` follow.
- Server-side image fitting and libjpeg-turbo JPEG decode (slice P3a-3c) (`third_party/{sources.lock.json,patches/libjpeg-turbo/}`, `src/chat/{chat.h,image_decode.{h,cc},image_preprocess.{h,cc},media_intake.{h,cc}}`, `src/runtime/{api.h,api_chat.cc,api_output.cc,api_server{,_internal}.h,api_stream.cc,stream_encoder.cc,engine_vision.{h,cc},fit_memo.{h,cc},service_request.{h,cc},service_backend.cc,service_cohort.cc,model_settings.{h,cc}}`, `src/base/media.cc`, `src/config/node_config.cc`, `tests/unit/{image_preprocess_test,media_intake_test,api_test,vision_encoder_gpu_test,vision_serving_gemma4_gpu_test}.cc`, `tools/reference/{vision_preprocess_golden.{py,sh},vision_mtmd_golden.sh}`, `docs/experiments/m35-p3a-vision/`, `docs/experiments/m35-p3a3c-*`):
  - JPEGs are decoded by libjpeg-turbo 3.1.4.1 (new core dependency: BSD-3-Clause AND IJG AND Zlib AND HPND-Pbmplus) through its libjpeg API with Pillow's settings and turned upright by their EXIF orientation (as transformers' `load_image` does with `ImageOps.exif_transpose`), so a served image's pixels equal transformers' byte for byte on every tested fixture (EXIF-rotated, YCCK, CMYK, progressive, restart and warning-raising files among them); PNGs stay stb_image's and honour a PNG eXIf orientation. A JPEG that libjpeg only warns about (extraneous bytes before a marker or between header segments, an APP segment inside a scan, a repeated progressive scan, garbled entropy data) decodes as Pillow decodes it; one Pillow refuses (truncated, an oversubscribed Huffman table, an unknown marker inside a scan, a sequential frame's second scan) is refused; a long decode stops when its request is cancelled. EXIF Orientation fields read as Pillow 12.3.0 reads them (a BYTE value or an 8-byte type leaves the image upright; an empty one defers to XMP). Gemma 4's `large.jpg` now meets the encoder bound through serving's own decode (relative RMS 0.042 against 0.171; was 0.217).
  - Images are never refused for size alone: oversize images fit the processor's limits with their aspect kept; OpenAI `image_url.detail` is honoured (`low` = the processor's least budget, `auto`/`high` its most; other values are a 400); a vision request whose new images leave the completion no room has them scaled down together to fit, refused only below their least size; an image keeps the fit the turn that sent it gave it on its conversation's later turns, remembered once that turn's reply is delivered and keyed by the conversation through that reply, so the conversation's state stays reusable and conversations that diverge never share a fit.
  - New response field (minor, additive; D-062): a vision model's responses carry `"llmp":{"images":[{"source","fitted","rows","detail","scale","kept"}]}`, also on the streamed finish chunk and Anthropic's `message_delta`.
  - New model setting `image_reduced_decode` (default false): libjpeg-turbo's DCT-scaled decode (Pillow's `draft` path byte for byte), which failed its quality gate (relative RMS 0.42 against 0.17) and so is off by default.
- Drafterless history-copy speculation on the Gemmas (slice S3g) (`src/spec/{mapping.h,mappings/{gemma3,gemma4,dense}.cc}`, `src/runtime/{model_settings.{h,cc},commands.h,serve_api.cc,serving.cc}`, `tests/unit/{model_settings_test.cc,history_rows_gemma_gpu_test.cc}`, `tools/reference/history_quality{.cc,_golden.sh}`, `docs/experiments/m35-history-copy-drafts/`): `history_rows` is now **7 by default for GGUF Gemma 3 (head size 256) and Gemma 4 without its assistant (head sizes 256 and 512)**: Gemma 3 4B QAT decodes 2.29 times plain, Gemma 4 26B-A4B 1.46 and 31B 1.76 times (geomean over C1/C2/C4), uncached prefill within 1.2%. They were gated on quality, pre-registered: the choices of the 7-row arm, teacher-forced under llama.cpp's one-row forward, stay within llama.cpp's own K-row batch sensitivity and its free generations' NLL within llama.cpp's spread across ubatch settings; no cross-request leak and bit-reproducible at a fixed composition. Gemma 4 failed the first pre-registration by one hard choice against a bound with no noise term and passed a second with a doubled sample and a 2σ bootstrap term. A recipe's qualification now lists head sizes (`ServingRecipe::multirow_verify_head_dims`), and a model qualifies only when all of its attention head sizes are listed. `LLMP_DIAGNOSTIC_UNQUALIFIED_HISTORY_ROWS=1` (a measurement diagnostic, never configuration) lets an explicit `history_rows` run on an unqualified verify. `run.py` deletes each finished runtime's `data/` directory.
- GLM-4.7-Flash Q8_0 GGUF (slice F5) (`src/kernels/ggml/{fattn_mma_mla.cu,validate_ext.cc,capabilities.cc,recipe_entries.inc,executor.cc,lower.cc,fattn_mma_shape_body.cuh}`, `src/components/step.cc`, `tools/llmp_boundaries.py`, `src/chat/template.cc`, `src/runtime/approvals.cc`, `tools/reference/glm_chat_golden.{py,sh}`, `docs/experiments/m35-glm-4-7-flash/`): the existing `deepseek2` mapping serves unsloth's file unchanged (no NextN block in it); absorbed MLA attention (head 576, value 512, V a view of K, 20 query heads over one KV head) gains GGML's tensor-core kernel as the recipe `ggml.flash_attn_ext.mma_mla` (before it the runtime refused to start at its 4,096-row chunk: the decomposed scores exceed the 32-bit product span); GLM's template stops (`<|endoftext|>`, `<|user|>`, `<|observation|>`) are pinned to its hash. Pinned in `approvals.cc` (context 202,752, 12 slots). Against llama.cpp v0.6.0 ([report](docs/experiments/m35-glm-4-7-flash/README.md)): scores pass bounds from the reference's own variance in all ten comparisons, prefill +21.8%/+18.8% and decode +3.3%/+2.8% at 8K/32K, C1–C12 speed within 10% (−5.0% at C12), the swap exact, 202K context in 827 s (llama.cpp 881 s), memory 1.05x, the chat template equal to transformers' on 19 of 19 cases and its IDs to llama.cpp's. Recorded failure: the C12 greedy rule (llama.cpp's own C12 breaks it in four of five runs; a 12-slot diagnostic shows the break depends on the row count, onset at 9 rows, and not on the other slots' content or the slot). `StepContext::ReadCells` (`src/components/step.cc`) reads a per-position tensor's whole capacity when the read lands in its last partial 256-cell pad (the review's B1: a configured context that was not a multiple of 256 made GLM refuse to start), and `tools/llmp_boundaries.py` allows the compiled absorbed-MLA head of 576. Other quantizations and the BF16 checkpoint are not archived and not run. `bench.py` gains `--warmup` and `--gen-long` (decode by slope).
- Gemma 4 26B-A4B and 31B vision towers (slice P3a-3, in review) (`src/spec/mappings/vision_siglip.cc`, `src/components/{vision_blocks,spatial,spatial_blocks,blocks,step}.*`, `src/runtime/{engine_vision,component_build_vision,component_build_pipeline,engine_pipeline,service_request,service_cohort}.*`, `src/chat/{image_preprocess,media_intake}.*`, `src/kernels/ggml/{capabilities,lower,validate}.cc`, `tools/reference/vision_{mtmd,hf_gemma4}_golden.*`): the archived gemma4v mmprojs import as encoder stages and run with their LLMs; each image keeps its own fitted size and row count (70 to 1,120; an extreme aspect ratio's long side is cut to fit, as transformers' processor does); its rows are bidirectional on the sliding-window layers only. Their gates are in review: the encoder rows pass the re-registered (v2) bound against transformers' F32 tower, the image-prompt scores and a joined decode's scores pass against mtmd; the encoder bound on the two largest images is wide (the truth's own spread). A new geometry refused for room is relieved by exactly what its install fell short (measured at the step that refused) and retried, 503 if nothing more can be reclaimed. Images fitted to roughly 900 to 1,120 rows are served but unqualified on the serving decode path (stb_image's JPEG decode sits outside the encoder bound; follow-up P3a-3c: server-side fitting and libjpeg-turbo decode, as transformers' Pillow). Gemma 4 image prompts, like its text prompts, prefill alone (its serving rules' `prompts_alone`): they batch only in decode. GGML F32-to-I32 conversion is selectable.
- Chat images on a vision LLM (slice P3a-2, D-129) (`src/runtime/{engine_vision,component_build_vision}.{h,cc}`, `src/runtime/{serving.{h,cc},commands.h,llm.cc,llm_prompt.cc,component_build.{h,cc},service_request.{h,cc},service_backend.{h,cc},service_cohort.cc}`, `src/engine/staged_execution.{h,cc}`, `src/chat/{chat.{h,cc},template.cc,media_intake.{h,cc},image_decode.h}`, `src/components/{vision_blocks,spatial}.cc`, `src/spec/mappings/vision_siglip.cc`, `src/runtime/approvals.cc`, `tools/clients/openai_vision_check.py`, `tools/reference/vision_preprocess_golden.*`, `tests/unit/vision_serving_gpu_test.cc`): a `[models.NAME]` entry with `encoder` is served as one model (the LLM and its encoder stage on one stream) and listed as taking images; OpenAI `image_url` parts and Anthropic `image` blocks (PNG, JPEG) render as the encoder's wrap tokens around its rows, are encoded (one invocation an image; beneath a running cohort's lease, its peers' state kept leased: `StagedExecution::Run`'s `keep`) and injected; a media prompt's chunk is raised to hold an image whole; a follow-up turn reuses the image's prefix. A vision LLM's images cost exactly its encoder's rows against the context, their pixels bounded by the memory their decode needs. A media part's payload now counts as its marker's bytes against the render bound. A vision model with a drafter, or whose target reads its history by token ID, refuses to start; audio and video parts are refused on it; a hung encoding is recovered through the hang ladder. The Gemma 3 tower re-imports (`image.input` stores its wrap text; spatial components take integer-list parameters). Gemma 3 4B QAT's two-image prompt, parsed by either route and fitted, encoded and injected by the serving code, scores within the pre-registered bounds against llama.cpp mtmd. A minor change of the 0.x line (configuration and chat API surface).
- Vision encoder groundwork (slice P3a, in progress) (`src/chat/image_{decode,preprocess}.*`, `src/components/vision_blocks.cc`, `src/spec/mappings/vision_siglip.*`, `src/runtime/vision_input.*`, `third_party/` `stb`): GGUF mmproj vision towers import as encoder stages (Gemma 3 SigLIP), chat images decode (PNG, JPEG) behind header-only bounds and fit as llama.cpp mtmd does (served since P3a-2, above).
- Verify-equivalence regression test (slice VQ) (`tests/unit/verify_equivalence_gpu_test.cc`, `tools/reference/batch_sensitivity{.cc,_golden.sh,_golden.py}`, `docs/experiments/m35-vq-verify-equivalence/`): a speculative verify's rows on Gemma 3 4B and Gemma 4 26B-A4B/31B held to llama.cpp's own ubatch-4 against ubatch-1 sensitivity, plus bit-exact multi-row invariants; the `history_rows` refusal now says why Gemma 3 is refused (its verify equals decode only up to the model's batch sensitivity, as llama.cpp's), and the docs no longer call that verify wrong.
- Ornith 1.5 35B-A3B (slice F2) (`src/spec/mappings/qwen35.{h,cc}`, `src/spec/{mapping.h,mapping.cc}`, `src/import/{normalize.cc,source_mapping.cc,transforms.{h,cc}}`, `src/import/readers/hf_quant.{h,cc}`, `src/runtime/approvals.cc`, `docs/experiments/m35-ornith-35b/`): `qwen35moe` GGUFs import and serve through `Qwen35MoeGgufMapping` (the `qwen35moe.` keys; `Mapping::trailing_layers_key` leaves the file's trailing MTP block out of the trunk); the safetensors reader describes ModelOpt per-tensor FP8 modules as single-block `fp8_scaled` and the value-head fold accepts them. `ornith-ai/Ornith-1.5-35B-A3B-GGUF` Q4_K_M is pinned in `approvals.cc` (context 262,144, 12 slots); its Q-gate against llama.cpp v0.6.0 ([report](docs/experiments/m35-ornith-35b/README.md)) passes the scores (bounds from the reference's own geometry variance), speed, C1-C12 speed, swap, 262K context and memory, and fails the greedy rule at one C12 request; BF16 passes its short gate against transformers, NVFP4 fails its short hard-mismatch bound against vLLM's own spread (mean and PPL pass; vLLM applies W8A8, native W8A16) but passes the re-gate on quality against the BF16 truth (slice F2q: PPL +2.78%, mean 0.311, 90 hard within bounds derived from vLLM NVFP4's distance to the truth plus its self-variance), and both are about 36% slower than vLLM at 8K prefill (cause unconfirmed); the C12 greedy failure and the template difference are orchestrator-accepted exceptions.
- Clef and Clef-Flash decisions served on `/v1/systemone` (slice P1) (`src/components/decision_head.{h,cc}`, `src/spec/{decision.h,mappings/clef.{h,cc}}`, `src/components/spatial.{h,cc}`, `src/engine/{staged_execution,paged_weights}.*`, `src/runtime/{engine_pipeline,component_build_pipeline,component_admission,decision_record,service_backend,api_systemone,api_dispatch,api_server}.*`, `src/import/{decision_pipeline.*,readers/safetensors.*,image_pipeline.*,writer.cc}`, `src/cli/import.cc`, `src/kernels/ggml/{capabilities,lower,validate_ext}.cc`, `src/kernels/ggml/ops_ext.cu`, `tools/reference/clef_{decision,gguf}_golden.*`, `tools/clients/`, `docs/experiments/m35-p1-clef-decision*/`):
  the joint schema head as shared components with the record's layout as data, the backbone's output-head rows read as a borrowed weight (admission allows only the token stage's output-head row table), `llmp import <release> --decision-backbone ID` for the BF16 releases and the Clef GGUFs, and `EngineDecision::Decide` behind the route; queued requests to one model run as one batch, each member's record prepared and refused alone. The response is now TypeSafe's `SystemOneResponse` (answers keyed by question; `usage.input_tokens`; TypeSafe's confidence formulas). The record is upstream `encode_record`'s exactly, truncated at its `max_length`; a `levels`-only score is refused with `400`, and the option and level count caps are gone. A decision model's context defaults to twice its record's `max_length`. BF16, Q4_K_M and Q8_0 of both models match upstream PyTorch and llama.cpp's own `/v1/systemone` within bounds from the references' variance (Clef-Flash's GGUFs against per-request bounds-v4, registered after v2 failed Q8_0); batches equal solo; the TypeSafe SDKs work unmodified. `GELU_ERF` and `SUM_ROWS` lower on GGML's stateless path. Clef-Omni is not served.
- Embedding injection into the LLM prefill graph (slice I3) (`src/execution/step_shape.h`, `src/ir/{op.h,op_traits.inc,infer.cc,builder.{h,cc}}`, `src/kernels/reference/exec.cc`, `src/kernels/common/step_program.h`, `src/kernels/ggml/lower.cc`, `src/components/step.{h,cc}`, `src/engine/{injected_rows.h,step_inputs.*,step_transaction.cc,model_runner.*,prefill.*,wave_composer.*}`, `src/runtime/{serving.h,llm.cc,llm_prompt.cc,llm_execution.cc,component_domain.*}`, `tools/reference/{llamacpp_mtmd.cc,gemma3_mtmd_golden.{py,sh},mrope_golden.{py,sh}}`, `docs/experiments/m35-i3-{embedding-injection,mrope}/`):
  a prompt's rows can take an encoder's rows in place of their token embeddings, with bidirectional spans (`kMaskBuild` gains each row's last seen position); a step's positions input can take caller rotary positions (M-RoPE; the `GridPositions`/`TextPositions` helpers checked against transformers, the step input not yet exercised by any model); no chunk splits a span (one that would be cut is refused); `Llm::Branch::BeginMediaPrompt` keys the history's media rows by the media's digest, so prefixes are reused only over the same media, and media and token prompts join one prefill wave. Checked on Gemma 3 4B QAT with llama.cpp's own encoder rows against llama.cpp mtmd's teacher-forced scores, and the M-RoPE helpers and rotations against transformers on the reference executor. Encoder rows can come from host memory or an encoder stage's device port (copied into the input staging, so captured step graphs stay valid); prepared batch steps now key on hidden ports, injected rows and spans too. No served model has an encoder yet: chat media stays refused.
- Engine hidden-state export (slice I2) (`src/execution/step_shape.h`, `src/components/{step.{h,cc},component.h,blocks.cc}`, `src/kernels/common/step_program.h`, `src/kernels/ggml/{lower,capabilities,validate}.cc`, `src/engine/{model_runner,prefill,wave_composer,step_transaction}.*`, `src/runtime/{serving.h,llm.cc,llm_prompt.cc,llm_execution.cc,llm_mixed.cc,component_domain.*}`, `src/spec/{mapping.cc,mappings/qwen35.*}`, `tools/reference/{qwen35_hidden_golden.{py,sh},llamacpp_hidden.cc}`, `docs/experiments/m35-i2-hidden-export{,-gguf}/`):
  a prefill-only hidden prompt (`Llm::Branch::BeginHiddenPrompt`) publishes final-norm rows for every row or selected spans to a consumer's device port; step outputs have kinds, so DSpark's confidence is no longer copied into the drafter's carry; the `clef` GGUF imports as its Qwen3.5 backbone; D256 attention at 3–4 query heads a KV head runs GGML's vector kernel. Solo rows match transformers and llama.cpp on Clef-Flash, and batched rows stay within twice the references' own batched spread (v2 bounds; the v1 per-row maximum was mis-derived and failed); a request's rows are bit-equal under other companions.
- Composite pipeline runner (slice I4) (`src/runtime/{engine_pipeline,component_build_pipeline}.{h,cc}`, `src/runtime/{serving.cc,component_admission.{h,cc},component_build.{h,cc},model_settings.cc}`, `src/engine/staged_execution.{h,cc}`, `src/spec/stored.{h,cc}`, `src/components/spatial.{h,cc}`):
  a composition whose stored spec is of the decision, embedding, speech or video kind is registered by `Server::Make` as that kind's thin adapter over one generic runner (`EnginePipeline`: the token stage the `Llm` its component artifact serves, the typed stages one `StagedExecution` on the same stream, batched one owner a request). The stage graph and its edges are stored spec data (`spec::PipelineStagesOf`, `ReadPipelineAdmission`); a tap edge's final-norm rows reach the typed stage's external device ports through the engine's hidden export (`Branch::BeginHiddenPrompt` into an `engine::HiddenPort`, I2). No pipeline is served: every such route still answers `400`.
- Reference harness (slice R0) (`tools/reference/`, `tests/support/golden.{h,cc}`, `tools/llmp_literals.py`, `tools/quality_pair.py`): goldens from independent references now come with `provenance.json` and are loaded only through `tests/support/golden.h`, which checks the generator's record against the model archive; `mise run check` refuses reference values pasted into tests; pinned, offline reference images for llama.cpp, transformers, vLLM, ExLlamaV3 and the TTS references (digests in `docs/reference-comparisons.md`); teacher-forced full-vocabulary logit dumps, comparison and perplexity for the Q-gate (`tools/reference/logits.py`), with drivers for `llmp-runtime`/vLLM, llama.cpp, transformers and ExLlamaV3. The Clef head golden moved to `docs/experiments/m35-clef-decision-head-and-execution/golden/`.
- Qwen3.8-27B GGUF (slice F1) (`src/spec/mappings/qwen35.cc`, `src/runtime/approvals.cc`, `tests/unit/import_mlx_normalize_test.cc`, `docs/experiments/m35-qwen38-27b/`):
  the `qwen35` mapping consumes llama.cpp's `attention.recurrent_layers` (each layer's recurrence, checked against `full_attention_interval`), so ggml-org's `Qwen3.8-27B-Q4_K_M.gguf` imports and serves on the shared engine; it is pinned in `approvals.cc` (context 262,144, 12 slots). Its Q-gate against llama.cpp v0.6.0 is in [the report](docs/experiments/m35-qwen38-27b/README.md), which failed its v1 depth bound (two hard greedy mismatches, bound 0, both within the engines' own variance) and passes the v2 bounds derived from the reference's self-variance.
- gpt-oss-120b MXFP4 GGUF (slice F4) (`src/spec/mappings/frontier.cc`, `src/ir/{op.h,infer.cc,graph.cc}`, `src/components/{attention.cc,attention_core.{h,cc},rotation_reference.cc}`, `src/kernels/reference/exec.cc`, `src/kernels/ggml/{lower.cc,capabilities.cc,validate.cc,validate_ext.cc,rope_scaled.cuh,ops.cu,ops_ext.cu,kv_quant.cc,norm_fused.cc,fusion.cc}`, `src/chat/{template.cc,chat.h}`, `src/runtime/approvals.cc`, `tools/reference/gpt_oss_golden.{py,sh}`, `docs/experiments/m35-gpt-oss-120b/`):
  YaRN's correction range can be unrounded (`RopeParams::yarn_unrounded`, the attention component's `yarn_truncate`; IR parameter blocks grow to 72 bytes, graph digest `llmp.ir.graph.v4`), and the gpt-oss mapping honors `rope_scaling.truncate` (gpt-oss's own unrounded range where a GGUF does not say) with YaRN read from `rope.scaling.type` instead of always on; GGML's head-64 flash attention and `soft_max` take attention sinks; harmony's stops (`<|return|>`, `<|call|>`, `<|endoftext|>`) are pinned to its template for the interpreter. `ir::GluKind::kSwiGluOai` makes `ffn.moe`'s `swiglu_oai` one GLU node (GGML's `ggml_swiglu_oai`); GGML's head-64 tensor-core flash attention groups 8 query heads of a KV head as upstream does (`fattn_mma.cu`, `fattn_mma_common.cu`); the chat route streams harmony's `analysis` channel as `reasoning_content` (`ToolCallFormat::silent_headers`, a reasoning-only interpreter without tools, `src/runtime/service_request.cc`); the dense mapping honors `rope_scaling.truncate`; the importer lets workspace-free publication cursors interleave (`PartRouteExecution::borrows_workspace`, `src/import/writer.cc`) and selects the archive variant whose weights sit directly in the selected directory (`src/import/archive_input.cc`). the shared MoE component adds expert biases through `ir::FusedKind::kAddId` (GGML's `ggml_add_id`, `add-id.cu` now built); the importer widens a parameter whose roles mark it small (`WeightRole::small_parameter`) and stored in an encoding they do not declare (BF16 attention biases and sinks, a per-expert bias table) to F32 once at import (`src/import/parameter_folds.{h,cc}` `WidenUndeclaredParameters`, an exact identity fold), so `openai/gpt-oss-120b`'s safetensors serve; the chat route's reasoning-only branch without tools is harmony's alone (`ToolCallFormat::channel_reasoning`). `tools/reference/gpt_oss_forward.{py,sh}` scores gpt-oss through transformers' own modules in exact FP32 (TF32 cleared) as the same-weights reference. ggml-org's `gpt-oss-120b-MXFP4.gguf` imports, serves and is pinned in `approvals.cc` (context 131,072, 12 slots); its Q-gate against llama.cpp v0.6.0 and vLLM v0.33.0 is in [the report](docs/experiments/m35-gpt-oss-120b/README.md).
- Muse Glimmer 30B GGUF (slice F3) (`src/components/{blocks,attention,ffn}.cc`, `src/spec/{mapping.h,mapping.cc,mappings/frontier.cc}`, `src/import/parameter_folds.cc`, `src/runtime/model_settings.cc`, `src/kernels/ggml/{fattn_mma.cu,fattn_mma.h,fattn_mma_common.cu,fattn_mma_d128.cu,fattn_owner_common.cu,fattn_owner_common.h,capabilities.cc}`, `src/kernels/exl3/selected_source.cc`, `src/runtime/approvals.cc`, `docs/experiments/m35-muse-glimmer-30b/`):
  Meta's `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` imports, serves and is pinned in `approvals.cc` (`muse-glimmer-30b-q4_k_m`, context 131,072, 12 slots). The embedding component takes an unweighted RMS norm of each row (`norm_eps`), the sandwich post-norms their own epsilon (`post_eps`), and a mapping transform `kQuotientRoot` folds `qk_scale_factor / sqrt(head_dim)` into the score scale; the `muse_glimmer` transformers dialect (safetensors, EXL3) is mapped under the config's own architecture name. The importer leaves the `norm.plus_one` fold unapplied when a role that could derive it has its flag off (Muse's final norm is not zero-centred), so the block norms run as `1 + w` at run time. GGML's head-size-128 tensor-core flash attention groups 8 query heads of a KV head (instances `(128, 128, {1, 2, 4, 8}, 8)`, `PrefersVectorDecode128` for upstream's vector-kernel choice, and the owner-roots tile for twelve decoding owners), which closed the C12 deficit (−13.8% to a median of −6% to −8%); the generic EXL3 source offers its GEMV only where upstream's heuristic plans it with the device's real co-resident block counts, so EXL3 shapes upstream keeps on the GEMM (Muse's down projection) no longer stop the runtime from starting; Muse's mapping policy sets a prefill chunk of 1,024 rows, which `ResolveSettings` now takes for any approved architecture with a mapping (it applied only to Gemma 4's bounded recipes). Its Q-gate against llama.cpp v0.6.0 (10 of 10 comparisons pass), the NVFP4 gate against vLLM and the EXL3 gate against ExLlamaV3 pass; the NVFP4 and EXL3 8K prefill (and EXL3 decode) speed cells are recorded failures, and the NVFP4 gate sits on its bounds file's floor of 1 hard mismatch ([report](docs/experiments/m35-muse-glimmer-30b/README.md)).
- IR ops for media (slice I1) (`src/ir/{op.h,op_traits.inc,infer.cc,decompose.cc,builder.{h,cc},signal.{h,cc}}`, `src/kernels/reference/exec.cc`, `src/kernels/ggml/{media_ops.cu,llmp_ops.{h,cc},capabilities.cc,lower.cc,recipe_entries.inc,validate_ext.{h,cc},ops_ext.{h,cu}}`, `tools/reference/media_ops_golden.{py,sh}`, `docs/experiments/m35-media-ops/`, `tests/unit/{ir_media_ops_test,media_ops_gpu_test}.cc`):
  `UnaryFn::kSin`/`kCos`, `kPad` (constant, reflect), `kConv1d` and `kConvTranspose1d` (stride, padding, output padding, dilation, groups) as composites with FP64 references and primitive decompositions, `FusedKind::kLstm`, an iSTFT recipe from primitives (`ir/signal.h`), and GGML lowerings (`ggml.pad`, `ggml.pad_reflect_1d`, sin/cos in `ggml.unary`, own `llmp.conv1d.direct`, `llmp.conv_transpose_1d`, `llmp.lstm` kernels, `RopeMode::kVision` through GGML's vision rotation); held to upstream PyTorch and transformers goldens.
- Qwen3.8-27B MTP drafter (slice P2a) (`src/spec/mappings/qwen35.{h,cc}`, `src/spec/mapping.{h,cc}`, `src/import/{normalize.{h,cc},source_mapping.cc}`, `src/cli/import.cc`, `src/components/{ple.cc,blocks.cc,step.cc}`, `src/execution/confidence_budget.{h,cc}`, `src/runtime/{llm_execution.cc,approvals.cc}`, `benchmarks/mtp_teacher_forced.cc`, `tests/support/mtp_teacher_forced.h`, `tools/reference/{mtp_logits.cc,qwen35_mtp_golden.{py,sh}}`, `docs/experiments/m35-qwen38-27b-mtp/`):
  ggml-org's `mtp-Qwen3.8-27B-Q4_0.gguf` imports with `llmp import --component mtp --target` onto the Qwen3.8-27B target and speculates by default when configured as its `drafter`; it is pinned in `approvals.cc` (`mtp-qwen3.8-27b-q4_0`). A mapping may now name the source's total layer count (`source_layers_key`: a GGUF's NextN block stored after the trunk) and stage tensors stored under the stage's one layer (`TensorAlias::stage_layer`); `embedding.mtp` has a joined single-stream form and `norm.rms` can give a drafter's next feature; a target composed with a drafter that reads its final norm's output of every row writes that tap from every step, headless prefill chunks included. `llmp import --component mtp` from an archive no longer aborts on a GGUF drafter. The draft-calibration diagnostic (`LLMP_DIAGNOSTIC_DRAFT_CALIBRATION`) now also records drafters without confidences, such as MTP and EAGLE-3 drafters (records with an empty `c` list), and every record carries a new `judged` field. Against llama.cpp v0.6.0's `draft-mtp`, the [D-gate](docs/experiments/m35-qwen38-27b-mtp/README.md) passes: draft logits within the reference's own variance, speculative output equal to plain greedy or parted at near ties, decode 1.96× plain at C1 on the same binary; the Q8_0 and BF16 MTP files import and pass the short draft-logit gate too. A models-labelled test (`qwen35_mtp_golden_gpu_test`) holds the drafter's draft logits to a committed llama.cpp golden (`tools/reference/qwen35_mtp_golden.py`).
- Qwen3.8-27B DFlash2 drafter (slice P2b) (`src/components/{dynamic_conv.{h,cc},attention.cc,ffn.cc,blocks.cc,step.cc,component.h}`, `src/spec/{spec.{h,cc},mapping.{h,cc},mappings/drafters.{h,cc}}`, `src/engine/{decoding.{h,cc}}`, `src/runtime/{component_build.cc,component_domain.cc,llm_execution.cc,model_settings.{h,cc},approvals.cc}`, `src/cli/{import.cc,cli.cc}`, `benchmarks/dflash_teacher_forced.cc`, `tests/support/dflash_teacher_forced.h`, `tools/reference/{dflash_logits.cc,qwen38_dflash2_golden.{py,sh}}`, `docs/experiments/m35-qwen38-27b-dflash2/`):
  ggml-org's `dflash-Qwen3.8-27B-{Q4_0,Q8_0,BF16}.gguf` and z-lab's `Qwen3.8-27B-DFlash2` import with `llmp import --component dflash2 --target` onto the Qwen3.8-27B target and speculate when configured as its `drafter` (seven drafts a block by default); the Q4_0 is pinned in `approvals.cc` (`dflash2-qwen3.8-27b-q4_0`). New shared component options: conv.dynamic around `attention.dense` and `ffn.glu` (`conv_taps`, `conv_group`), `attention.dense`'s injected cache (`cache = "injected"`, `cells`), `head.linear`'s candidate selector (`selector_top_k`); a block drafter may name its first row its anchor (`BlockDraft::anchor_row`, stored only when set), and a selector's proposals are point masses at any temperature. `llmp import --component` accepts any drafter mapping's stage. Against llama.cpp v0.6.0's `draft-dflash` the [D-gate](docs/experiments/m35-qwen38-27b-dflash2/README.md) passes and DFlash2 is the pair's default drafter within its approved envelope (262,144 context and twelve slots: draft quality against llama.cpp to 192K, at 262K against llama.cpp's F32-K/V non-flash-attention truth, greedy equality at C8/C12); a mapping may derive an integer parameter as a key plus a constant (`Transform::kPlus`: the ring is the window and 256 cells); a models-labelled test (`qwen38_dflash2_golden_gpu_test`) holds it to a committed llama.cpp golden.
- DSpark confidence calibration screen (slice S1) (`src/execution/confidence_budget.{h,cc}`, `src/engine/decoding.{h,cc}`, `src/runtime/{llm_execution.cc,serving.cc,serving.h,serve_api.cc,commands.h}`, `docs/experiments/m35-dspark-confidence-budget/`):
  the service records each judged verify's device `conf_proj` confidences and accepted count under the diagnostic `LLMP_DIAGNOSTIC_DRAFT_CALIBRATION` (counts and scores only); on DeepSeek V4 Flash 0731 with DSpark the head is calibrated (cumulative ECE 0.023–0.049, AUROC 0.85–0.88 on the `--check greedy` and agentic prompts, C1 and C4). Confidence-budgeted verification is built as the joined-wave admission (`DecodingPolicy::admit`, `ChooseWaveConfidenceBudgets` back in `src/execution`) but not adopted: it measured slower (C1 decode 0.976×) and stays a diagnostic (`LLMP_DIAGNOSTIC_CONFIDENCE_BUDGET`), off. `min_draft_confidence` now cuts at the wave's admission by the causal threshold alone; the unmeasured cost curve and `ChooseConfidenceVerifyRows`/`ConfidenceCalibration` are removed.

- Runtime API honesty (slice 0e, `src/runtime/api_connection.cc`, `api_video_jobs.cc`): chat requests carrying image, audio or video parts to an image-generation model are refused with `400 unsupported_content_type`; a completed video job whose MP4 does not fit the request memory fails with a recorded error instead of forcing a charge past capacity; video-job metadata, failed-job error text and the queued entry are charged, and queued video requests count in the queue-headroom sum.
- Dead-code restoration (slice 0f): `ChooseWaveConfidenceBudgets` moved to `tests/support`, tripwire metrics to `benchmarks/`, and the DSpark serving test no longer claims confidence calibration it never measured (S1 moved `ChooseWaveConfidenceBudgets` back to `src/execution` with its caller).

- EXL3 grouped routed MoE (`ir::Op::kMatMulId`) GPU execution path, `ReconstructionTuning` priority selection, and unified `mul1` K=1..3 half-bit validation
  (`src/kernels/exl3/validate.{h,cc}`, `src/kernels/exl3/pointer_table.{h,cu}`, `src/kernels/exl3/launch.{h,cc}`, `src/kernels/exl3/implementations.{h,cc}`, `src/kernels/exl3/packed_tuning.cc`, `src/kernels/exl3/reconstruction_tuning.cc`, `src/kernels/exl3/selected_source.cc`, `src/kernels/ggml/lower.cc`, `tests/unit/component_runner_qwen2_exl3_gpu_test.cc`):
  added `RoutedLinearOperands`, `CheckRoutedGemm`, `LaunchPrepareRoutedLinear`, `LaunchContext::RoutedGemm`, `exl3.device.moe.matmul_id`, and `exl3.device.moe.matmul_id.f32_input` executing `ir::Op::kMatMulId` on 3D `[K, N, E]` `kExl3Trellis` expert weights on GPU over device-prepared pointer tables and cooperative `exl3_mgemm_kernel` launches without host syncs or cross-expert atomics; extended `Lowering::MakeParts` and `Lowering::Bind` in `src/kernels/ggml/lower.cc` to lower 3D and pitched `kExl3Trellis` expert parts; wired `ReconstructionTuning` (`E5`, elevating `exl3.linear.reconstruct` / `reconstruct_fused` on measured GB10 `kMcg` shapes while keeping packed `exl3.linear.gemm` at priority `1` over untuned reconstruct at priority `0`); unified `half_bit` validation (`E4`, `codebook == Codebook::kMul1 && 1 <= k_bits <= 3` and `RateCompiled` / `GemvRateCompiled`) across `validate.cc`, `encoding.cc`, `exl3.cc`, `implementations.cc`, and `selected_source.cc`; and verified GPU numerical agreement against `reference::DecodeRows` and throughput in `ComponentRunnerExl3Gpu.Exl3MatMulIdRoutedMoEMatchesReferenceAndMeasuresThroughput`, completing Spike 58 ([evidence](docs/experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).

- M3.5 closeout review remediation (`C1`–`C9`) across shared-prefix restoration, EXL3 fractional-bit dispatch, Mamba2 SSD recurrence, mixed speculative wave fallback, PyTorch ZIP/pickle parser safety, MiMo-V2.6-Flash mapping, MoE bias gather, MLA YaRN scaling and latent cache strategy, funded media HTTP parsing, voice cloning validation, production `NodeBackend` route/speculative/cohort wiring, and qualification test guarantees
  (`src/chat/`, `src/cli/`, `src/components/`, `src/engine/`, `src/execution/`, `src/import/`, `src/ir/`, `src/kernels/exl3/`, `src/kernels/ggml/`, `src/kernels/reference/`, `src/model/`, `src/runtime/`, `src/spec/`, `tests/unit/`, `docs/model-support.md`, `docs/plan.md`, `docs/m35-record.md`).

- Legacy-tier GGUF fixtures and PrismML 1-bit / 2-bit Bonsai qualification with rotated Hadamard refusal guard
  (`src/format/encoding.cc`, `src/import/readers/gguf.cc`, `src/import/normalize.cc`, `src/spec/mappings/dense.cc`, `src/spec/mappings/qwen35.cc`, `tests/unit/legacy_bonsai_qualification_test.cc`, `tests/unit/CMakeLists.txt`):
  distinguished upstream `Encoding::kQ2_0` (GGML type 42, 64 elements and 18 bytes) from PrismML `Encoding::kPq2_0` (GGML tensor type 142, 128 elements and 34 bytes: 2-byte leading FP16 scale + 32 bytes 2-bit codes); added explicit refusal in `import::ReadGguf` on `prism.hadamard.*` keys returning `Rule::kUnsupported` ("rotated Hadamard Bonsai weights are unsupported"); supported Phi-3.5 LongRoPE via `rope_factors_short.weight` with `original_context_length` and `attn_factor`; added Cohere2 vocabulary auxiliary mappings; added `full_attention_interval` layer interval key, `post_attention_norm` fallback, and direct `rope.dimension_count` fallback for rotary sections on Qwen3.5; and verified graph construction (`ReadGguf` -> `Normalize` -> `ValidateSpec` -> `StageLayout` -> `BuildStep`) across all 4 legacy fixtures (`gemma-3-4b-it-qat-Q4_0`, `gemma-2-2b-it-Q8_0`, `Phi-3.5-mini-instruct-Q8_0`, `c4ai-command-r7b-12-2024-Q8_0`, with bounded serving verified on Gemma 2 and Gemma 3) and both Bonsai fixtures (`Bonsai-27B-Q1_0`, `Ternary-Bonsai-27B-Q2_0`) with their DSpark drafters, completing Spike 53 ([evidence](docs/experiments/m35-legacy-and-bonsai-qualification/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** the ModelOpt fp4 / mixed-precision pairing and Nemotron-Bolt puzzle inspector stand; the LiLiCorr drafter helpers (`BuildDFlash2DynamicConvGraph`, `ExecuteLiLiCorrScorerGraph`, `ExecuteLiLiCorrDynamicConv1d`) were removed in slice 0c.
  Flare pinned checkpoint qualification, ModelOpt fp4 / mixed-precision pairing, Nemotron-Bolt puzzle inspector, and LiLiCorr dynamic convolution drafter helper
  (`src/import/readers/hf_quant.cc`, `src/model/drafter_pipeline.{h,cc}`, `src/spec/mappings/drafters.{h,cc}`, `tests/support/drafter_pipeline.{h,cc}`, `tests/unit/drafter_pipeline_test.cc`, `tests/unit/import_models_test.cc`):
  extended ModelOpt quantization handling for `modelopt_fp4`, selective multi-part pairing in mixed precision, scalar scale isolation, and compatible exclusion matching; added `DrafterFamilyKind::kDFlashLiLiCorr` and LiLiCorr configuration parameters to `DrafterConfigInfo`; implemented `BuildDFlash2DynamicConvGraph`, `ExecuteDFlash2DynamicConvGraph`, and `ExecuteLiLiCorrScorerGraph` in `src/model/drafter_pipeline.{h,cc}` alongside `ExecuteLiLiCorrDynamicConv1d` in `tests/support/drafter_pipeline.{h,cc}`; and added `InspectNemotronBoltPuzzleConfig` and `InspectNemotronBoltDirectory`, verifying import/inspection on the four Flare comparators (`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`, `Qwen3.8-27B-NVFP4`, `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`, `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`) and two M4 comparators on `/mnt/llm`, (Spike 54; the import and inspection parts only; [evidence](docs/experiments/m35-flare-pinned-checkpoints-import/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** `src/model/video_pipeline.*`, `tests/support/video_pipeline.*` and `tests/unit/video_pipeline_test.cc` were deleted in slice 0g (no reference generator for their values); no Ming-Image runner or composed pipeline exists (its transformer and VAE mappings are import-only, U8), no MiniMax-H3 or LTX-2.5 component or runner exists, and `/v1/videos` refuses every model with `400`.
  Ming-Image-0.1-Design composition config, MiniMax-H3 video diffusion spatio-temporal grids, LTX-2.5 video VAE stage IR graph, and multi-request diffusion phase cohort batching
  (`src/model/video_pipeline.{h,cc}`, `tests/support/video_pipeline.{h,cc}`, `tests/unit/video_pipeline_test.cc`, `tests/unit/CMakeLists.txt`):
  added `BuildLtx25VideoVaeStageGraph` and `ExecuteLtx25VideoVaeStageGraph` in `src/model/video_pipeline.{h,cc}` over `llmp::ir::Builder` + `kernels::reference::Executor` (its "PyTorch golden values" had no committed generator and were deleted in slice 0g); and in `tests/support/video_pipeline.{h,cc}` added test-only `LoadLtx25VideoVaeStageSafetensors`, `InspectMingImageDirectory`, `ComputeMingFlowMatchSchedule` ($\sigma_i = s t_i / (1 + (s - 1) t_i)$, shift $s = 6.0$), `InspectMiniMaxH3Directory`, `ComputeMiniMaxH3LatentGrid` ($1 + (F - 1)/4$ temporal, $16\times$ spatial, 40 Hz audio tokens), `InitializeRequestLatents` (SplitMix64 / Box-Muller), and `DiffusionPhaseCohort` with compatible phase batching and peer-preserving mid-flight request cancellation, verified against `config.json` and safetensors headers of the archived `inclusionAI/Ming-Image-0.1-Design` and `MiniMaxAI/MiniMax-H3` checkpoints on `/mnt/llm`, (Spike 52, not complete; [evidence](docs/experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** `src/model/drafter_pipeline.*`, `conv.dynamic`, `head.lilicorr` and the DFlash2 candidate selector were removed in slice 0c (their formulas were not upstream's); DFlash2 and LiLiCorr checkpoints are refused at import; EAGLE-3 is a drafter-role mapping that stops at the engine contract (not served); "verified ... across all 15 archived drafter checkpoints" means config and safetensors headers were read, nothing was run.
  EAGLE-3, DFlash/DFlash2, Gemma 4 assistant masked embedding centroids, and Muse-Glimmer drafter IR graphs, declarative mappings, and reference helpers
  (`src/model/drafter_pipeline.{h,cc}`, `src/spec/mappings/drafters.{h,cc}`, `src/components/inject.cc`, `tests/support/drafter_pipeline.{h,cc}`, `tests/unit/drafter_pipeline_test.cc`, `tests/unit/CMakeLists.txt`):
  added `Eagle3Mapping()`, `DFlash2DraftMapping()`, and `LiLiCorrDraftMapping()` in `src/spec/mappings/drafters.{h,cc}` (`embedding.eagle3`, `conv.dynamic`, `head.lilicorr`); added `BuildEagle3FeatureFusionGraph`, `ExecuteEagle3FeatureFusionGraph`, `BuildDFlash2DynamicConvGraph`, `ExecuteDFlash2DynamicConvGraph`, `ExecuteDFlash2CandidateSelectorGraph`, `ExecuteLiLiCorrScorerGraph`, and `ExecuteGemma4CentroidShortlistGraph` in `src/model/drafter_pipeline.{h,cc}` over `llmp::ir::Builder` + `kernels::reference::Executor`; and in `tests/support/drafter_pipeline.{h,cc}` added test-only `InspectDrafterConfig`, `InspectDrafterSafetensorsHeader`, `InspectDrafterDirectory`, `BuildEagle3ConcatFcGraph`, `ExecuteEagle3ConcatFc`, `EvaluateEagle3FeatureFusion`, `BuildDFlashHiddenContextFcGraph`, `ExecuteDFlashHiddenContextFc`, `EvaluateDFlash2CandidateSelector`, `LoadMaskedEmbeddingCentroids`, `LookupMaskedEmbeddingCentroid`, `EvaluateGemma4CentroidShortlist`, `MapDrafterToTargetVocab`, `ComputeMtpStageLogits`, and `VerifyDrafterTargetAlignment` covering all 8 drafter family variants and verified against `config.json` and safetensors weights across all 15 archived drafter checkpoints on `/mnt/llm`, (Spike 50, not complete; [evidence](docs/experiments/m35-drafters-eagle3-dflash2-and-mtp/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** `src/model/vision_encoder.*`, `tests/support/vision_encoder.*` and `tests/unit/vision_encoder_test.cc` were deleted in slice 0g (no reference generator); no vision or audio encoder component exists and chat media parts refuse with `400`.
  Multimodal vision encoder configuration, patch/video grid geometry, $2\times 2$ spatial merge, interleaved 3D M-RoPE, Gemma 4 bidirectional span masks, DeepSeek N-layout row-pair ordering, and Gemma 4 vision tower + adapter IR graph
  (`src/model/vision_encoder.{h,cc}`, `tests/support/vision_encoder.{h,cc}`, `tests/unit/vision_encoder_test.cc`, `tests/unit/CMakeLists.txt`):
  added `BuildGemma4VisionLayerAndAdapterGraph` and `ExecuteGemma4VisionLayerAndAdapterGraph` in `src/model/vision_encoder.{h,cc}` over `llmp::ir::Builder` + `kernels::reference::Executor` (its "PyTorch golden values" had no committed generator and were deleted in slice 0g); and in `tests/support/vision_encoder.{h,cc}` added test-only `LoadGemma4VisionSafetensors`, `ParseVisionEncoderConfig`, `ComputeVisionPatchGrid`, `ComputeVideoTimestampedGrid`, `ExtractImagePatches2x2`, `SpatialMerge2x2`, `BuildInterleavedMRoPE3D`, `BuildQwenMRopePositions`, `BuildGemmaBidirectionalSpanMask`, `PackDeepSeekNLayoutRowPairs`, and `InspectVisionCheckpoint` covering Qwen3-VL / Clef, Qwen3-Omni, Gemma 4, Gemma 3 SigLIP, Llama 4 Scout, Pixtral, GLM Vision, and DeepSeek V4/V4.1 Vision on `/mnt/llm`, (Spike 51, not complete; [evidence](docs/experiments/m35-vision-towers-and-multimodal-encoders/README.md)).

- Declarative `gpt-oss`, `mimo2` (MiMo-V2.6-Flash), `llama4` (Llama 4 Scout), and `muse-glimmer` (Muse Glimmer 30B) architecture mappings and component extensions
  (`src/components/attention.cc`, `src/components/moe.{h,cc}`, `src/components/blocks.cc`, `src/spec/mappings/frontier.{h,cc}`, `src/spec/mapping.cc`, `src/spec/CMakeLists.txt`, `tests/unit/components_test.cc`, `tests/unit/spec_test.cc`):
  added `separate_output_gate` and role `kGate` (`"gate"`) to `attention.dense`; extended `ffn.moe` with `swiglu_oai`, `expert_bias` (`gate_experts_bias`, `up_experts_bias`, `down_experts_bias`), and `router_bias` on `softmax_topk`; ordered `scale` before `softcap` in `head.linear`; registered `GptOssMapping()`, `Mimo2Mapping()`, `Llama4Mapping()`, and `MuseGlimmerMapping()`; and verified synthesis, validation, layout, and step graph construction across all four families and archived GGUF checkpoints on `/mnt/llm`, completing Spike 45 ([evidence](docs/experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** `src/model/speech_pipeline.*`, `tests/support/speech_pipeline.*` and `tests/unit/speech_pipeline_test.cc` were deleted in slice 0g (the residual block skipped the ConvTranspose upsampling and approximated `sin`; no reference generator); no speech component or runner exists and `/v1/audio/speech` refuses every model with `400`.
  Speech TTS pipelines and audio tokenizer SnakeBeta residual block IR graph for Breeze-TTS-2, Qwen3-TTS 12Hz, and Kokoro-82M
  (`src/model/speech_pipeline.{h,cc}`, `tests/support/speech_pipeline.{h,cc}`, `tests/unit/speech_pipeline_test.cc`, `tests/unit/CMakeLists.txt`):
  added `BuildSpeechTokenizerResBlockGraph` and `ExecuteSpeechTokenizerResBlockGraph` in `src/model/speech_pipeline.{h,cc}` over `llmp::ir::Builder` + `kernels::reference::Executor` (its "PyTorch golden values" had no committed generator and were deleted in slice 0g); and in `tests/support/speech_pipeline.{h,cc}` added test-only `LoadSpeechTokenizerResBlockSafetensors`, `InspectBreezeTtsConfig`, `InspectQwen3TtsConfig`, `InspectQwen3TtsTokenizerConfig`, `InspectKokoroConfig`, fallback rule-based `KokoroEnglishToIpa` English phoneme table for tests (not misaki), `KokoroTokenizeIpa` UTF-8 longest-match tokenizer, `SpeechVoiceCache`, `PlanQwen3TtsChunkSchedule`, `ApplyClassifierFreeGuidanceLogits`, and `ComputeSpeechLatencyMetrics`, (Spike 49, not complete; [evidence](docs/experiments/m35-speech-tts-pipelines/README.md)).

- **Superseded in slice 0 (see Unreleased, Removed):** `src/model/clef_pipeline.*` was removed in slice 0g; the head graph and prompt encoding are the test oracle `tests/support/clef_head_oracle.{h,cc}`, checked against upstream float64 `JointSchemaHead` outputs written by `tools/reference/clef_head_golden.py` (head arithmetic on synthetic inputs only). `/v1/systemone` refuses every model with `400`; no backbone, head component or decision runner exists.
  CLEF decision model prompt/span encoding, `JointSchemaHead` IR graph evaluation, and ragged multi-request batching
  (`src/model/clef_pipeline.{h,cc}`, `src/model/CMakeLists.txt`, `tests/support/clef_reference.{h,cc}`, `tests/unit/clef_pipeline_test.cc`, `tests/unit/CMakeLists.txt`):
  added `model::BuildClefChoiceOptions`, `model::BuildClefScoreOptions`, `model::BuildClefNoulOptions`, `model::EncodeClefRecord`, and `model::ParseClefHeadConfig` matching `Cloudflare/clef`'s `joint_schema_model.py` (`<|im_start|>system ... STATE: ... SCHEMA FIELDS: ... JOINT SCHEMA DECISIONS:` prompt format and inclusive `[start, end]` token spans); added `model::BuildClefJointHeadGraph`, `model::ExecuteClefJointHeadGraph`, and `model::ExecuteClefJointHeadGraphBatch` over `llmp::ir::Builder` + `kernels::reference::Executor` (`hidden_size = 5120`, `width = 1024`, LayerNorm with bias, 2 `evidence_layers` + 4 `layers` with self-attention, cross-attention, and 4096 FFN, `prior_logit_scale`, `joint_logit_scale`, and `residual_gate`), alongside `LoadClefJointHeadSafetensors`, `EvaluateClefJointHead`, and `EvaluateClefJointHeadBatch` in `tests/support/clef_reference.{h,cc}`, TypeSafe wire confidence, and CLEF top-probability confidence (`top_prob_confidence`); and verified solo vs. ragged batch bit-equivalence; the upstream comparison was added in slice 0g for the three real heads (Spike 48, not complete; [evidence](docs/experiments/m35-clef-decision-head-and-execution/README.md)).

- Declarative `kimi-linear`, `deepseek2` (GLM-4.7-Flash), and `mistral4` (Mistral-Small-4) architecture mappings and split `k_b`/`v_b` MLA projections
  (`src/components/mla.cc`, `src/components/kda.cc`, `src/components/step.cc`, `src/spec/mappings/mla.{h,cc}`,
  `src/spec/mapping.{h,cc}`, `src/spec/mappings/rules.h`, `tests/unit/components_test.cc`, `tests/unit/spec_test.cc`):
  extended `attention.mla` with `split_kv_b` (`k_b` `[qk_nope_dim, kv_lora_rank, heads]` and `v_b` `[kv_lora_rank, v_dim, heads]`), `nope` (`qk_rope_dim` unrotated when `nope == true`), and YaRN RoPE scaling (`rope_factor`, `yarn_context`, `beta_fast`, `beta_slow`, `yarn_log_multiplier`); added `KimiLinearMapping()`, `DeepSeek2Mapping()`, and `Mistral4Mapping()` with `FromTensorDim`/`FromTensor` rule helpers; and verified against synthetic fixtures and the archived `Kimi-Linear-48B-A3B-Instruct-Q8_0`, `GLM-4.7-Flash-Q8_0`, and `Mistral-Small-4-119B-2603-UD-Q4_K_XL` checkpoints on `/mnt/llm`, completing Spike 44 ([evidence](docs/experiments/m35-kimi-linear-and-glm-mla-mappings/README.md)).

- Optional MCP media server (`llmp mcp-media`) (exists; of its six tools only `generate_image` can succeed against a runtime, the speech, transcription and video tools call routes that refuse with `400`) and, **Superseded in slice 0 (see Unreleased, Removed):** `src/model/embedding_pipeline.*` and `tests/unit/embedding_pipeline_test.cc` were deleted in slice 0g (no reference generator), embeddings are not implemented, EmbeddingGemma 2 pooling + projection + Matryoshka L2 normalization head IR graph
  (`src/cli/mcp_media.{h,cc}`, `src/cli/cli.cc`, `src/model/embedding_pipeline.{h,cc}`, `tests/support/embedding_pipeline.{h,cc}`, `tests/support/embedding_reference.{h,cc}`,
  `tests/unit/mcp_media_test.cc`, `tests/unit/embedding_pipeline_test.cc`):
  added `llmp mcp-media [--endpoint URL] [--api-key KEY]` speaking JSON-RPC 2.0 MCP over stdio (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) and exposing `generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, and `get_video_status` backed by the runtime HTTP media routes ([evidence](docs/experiments/m35-mcp-media-server/README.md)); and added `model::BuildEmbeddingPoolWeights`, `model::BuildEmbeddingGemma2HeadGraph`, and `model::ExecuteEmbeddingGemma2HeadGraph` in `src/model/embedding_pipeline.{h,cc}` over `llmp::ir::Builder` + `kernels::reference::Executor` (its "PyTorch golden values" had no committed generator and were deleted in slice 0g) alongside `InspectEmbeddingGemma2Config`, `ResolveEmbeddingTaskPrefix`, and `LoadEmbeddingGemma2HeadSafetensors` in `tests/support/` ([evidence](docs/experiments/m35-embeddinggemma2-assessment/README.md)).

- Declarative `nemotron_h` hybrid Mamba2 + NoPE attention + squared-ReLU MoE mapping
  (`src/spec/mappings/nemotron_h.{h,cc}`, `src/spec/mapping.cc`, `src/components/attention.cc`,
  `tests/unit/spec_test.cc`, `tests/unit/import_mlx_normalize_test.cc`):
  added `spec::mappings::NemotronHMapping()` supporting `nemotron_h`, `nemotron_h_moe`, and `nemotron_h_text` across GGUF, safetensors, and MLX containers with `kNemotronHLayerTypeCodes` (`'m'` `attention.mamba2`, `'a'` `attention.dense` with `rotation = "none"`, `'e'` `ffn.moe` with ungated `relu2`, `sigmoid_topk`, `router_bias`, and optional `latent_dim`, `'d'` `ffn.glu`), `backbone.layers.{layer}.mixer.*` and `switch_mlp.fc{1,2}` aliases, and verified against both synthetic multi-layer fixtures and the 52-layer, 729-tensor `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` checkpoint on x86_64 and `spark-b`, completing Spike 43 ([evidence](docs/experiments/m35-nemotron-h-mapping/README.md)).

- Stable Diffusion WebUI routes (`/sdapi/v1/{txt2img,img2img,sd-models,options}`), OpenRouter images in chat responses (`message.images` and `delta.images`, D-046), and OpenAI audio transcriptions (`POST /v1/audio/transcriptions`) (**Superseded in part by slice 0g:** `txt2img` and chat images run `Qwen-Image-2.1` only (`n = 1`); `img2img` is refused; `/v1/audio/transcriptions` parses and bounds its input but refuses every model with `400`)
  (`src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `src/runtime/api_server.{h,cc}`, `src/runtime/api_server_internal.h`, `tests/unit/api_test.cc`):
  added `ParseSdWebUiRequest`, `FormatSdWebUiResponse`, `FormatSdModelsJson`, and `FormatSdOptionsJson` serving Automatic1111 / SD WebUI endpoints over the shared image generation pipeline with pre-decode `InspectImageHeader` checks on `init_images` and `mask`; extended `CompletionJson` and added `ImageChunkJson` so `/v1/chat/completions` requests to an image model return generated images in `choices[0].message.images` or SSE `choices[0].delta.images`; and added `ParseAudioTranscriptionRequest`, `FormatAudioTranscriptionResponse`, and `Backend::TranscribeAudio` supporting `multipart/form-data` and `application/json`, pre-decode WAV header verification, 30-second windowing at 16 kHz mono, and `json`, `text`, `verbose_json`, `srt`, and `vtt` responses, completing Spike 41 ([evidence](docs/experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)).

- Qwen3.5 dense and MoE MLX mapping, SwitchGLU expert aliases, and auxiliary MTP prefix exclusion
  (`src/spec/mappings/qwen35.cc`, `tests/unit/import_mlx_normalize_test.cc`):
  extended `spec::mappings::Qwen35Mapping()` to recognize `qwen35moe`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, and `qwen3_5_moe_text` source architectures across GGUF, HuggingFace, and MLX containers; added `switch_mlp` expert tensor aliases (`blk.{layer}.ffn_{gate,up,down}_exps.{weight,weight_scale,weight_bias}`) mapping 3D stacked expert arrays with `.experts = true` and `.any_part = true`; ignored `"mtp."` and `"language_model.mtp."` auxiliary drafter prefixes during target import; and verified normalization, synthesis, validation, and staging layout on synthetic dense and MoE MLX models as well as real staged `Qwen3.8-27B-MLX-4bit` and `Qwen3.6-35B-A3B-MLX-4bit-MTP` checkpoints, completing Spike 42 ([evidence](docs/experiments/m35-qwen35-mlx-and-moe-mapping/README.md)).

- Multi-Latent Attention (`attention.mla`), Kimi Delta Attention (`attention.kda`), and Mamba2 SSD (`attention.mamba2`) components
  (`src/components/mla.cc`, `src/components/kda.cc`, `src/components/mamba2.cc`, `src/components/defs.h`, `src/components/catalog.cc`,
  `src/components/CMakeLists.txt`, `tests/unit/component_catalog_cases.h`, `tests/unit/components_test.cc`):
  added `attention.mla` v1 supporting low-rank (`q_a -> q_a_norm -> q_b`) and direct (`q`) query projections, joint latent KV and
  decoupled RoPE key projection (`kv_a -> kv_a_norm -> kv_b`), and NoPE MLA (`qk_rope_dim == 0`) for DeepSeek-V2/V3, Mistral Small 4,
  GLM-4.7-Flash, GLM-5.3-Flash, and Kimi Linear; added `attention.kda` v1 supporting separate `q`, `k`, `v` projections and causal
  convolutions, low-rank decay projections (`f_a -> f_b` with optional `gate_lower_bound` clamping), low-rank output gating (`g_a -> g_b`),
  and recurrent `GatedDeltaNet` state with verify/commit for Kimi Linear and GLM-5.3-Flash; and added `attention.mamba2` v1 supporting
  fused `in_proj` (`z, xbc, dt`), causal convolution with optional bias, native `FusedKind::kSsmScan` SSD recurrence over `[state_size, head_dim, heads, 1]`
  state, skip connection `d`, and grouped gated RMSNorm (`RMSNorm_grouped(y * silu(z)) * w`) for Nemotron 3 Super and Nemotron 3.5 Lightning, verified on x86_64 and `spark-b`,
  completing Spike 40 ([evidence](docs/experiments/m35-mla-kda-and-mamba2-components/README.md)).

- Symmetric `compressed-tensors` `pack-quantized` import (`"symmetric": true`, synthesized midpoint zeros, `.weight_shape` and `.weight_g_idx` companions), GPTQ on-disk static `g_idx` verification, and safe non-executing PyTorch `.pth`/`.pt` ZIP and restricted-pickle reader
  (`src/import/readers/pytorch_zip.{h,cc}`, `src/import/readers/hf_quant.{h,cc}`, `src/import/readers/safetensors.cc`,
  `src/import/reader.cc`, `src/import/checkpoint.{h,cc}`, `src/import/transforms.{h,cc}`, `src/import/route.cc`,
  `src/import/indexed_parts.cc`, `src/import/normalize.cc`, `src/import/writer.cc`, `tests/unit/import_test.cc`):
  added `AffinePackKind::kSymmetricMidpointZeros` synthesizing midpoint bias rows (`0x88` for 4-bit, `0x80` for 8-bit) for symmetric `pack-quantized` checkpoints (`google/gemma-4-12B-it-qat-w4a16-ct`), fixed `kCompressedPack` row-packed vs column-packed disambiguation when $N \le G$, validated GPTQ `.g_idx` / `.weight_g_idx` static group order on disk (`RedHatAI` and `shuyuej` non-static actorder checkpoints refused with `Rule::kUnsupported`), and added `ParsePytorchZip` / `ReadPytorchZipFile` / `ReadKokoroDirectory` implementing a safe restricted-pickle state machine for `hexgrad/Kokoro-82M` `.pth` and `voices/*.pt` checkpoints (D-009), completing Spike 37
  ([evidence](docs/experiments/m35-symmetric-pack-and-safe-pickle-import/README.md)).

- M3.5 GGUF pre-tokenizer presets (`glm4`, `glm5`, `chatglm-bpe`, `bailingmoe`, `bailingmoe2`, `llada-moe`, `seed-coder`,
  `laguna`, `ufakzeka`, `kimi-k2`, `tiny_aya`, `cohere2moe`, `afmoe`, `grok-2`), `\p{Han}` / `\P{Han}` CJK script property,
  `\d` / `\D` digit escapes, and non-recursive `(?=(?:\d{3})*\b)` digit-grouping assertion
  (`src/tokenizer/regex.{h,cc}`, `src/tokenizer/presets.cc`, `tests/unit/tokenizer_test.cc`):
  extended `Regex` with the 9 CJK Unified and Compatibility Ideograph ranges from `llama.cpp` `unicode_cpt_is_han`,
  ASCII digit escapes, and `Op::kDigitGroupBoundary` for Tiny-Aya / Cohere 2 MoE right-aligned 3-digit grouping without
  VM recursion, and registered all 14 M3.5 GGUF pre-tokenizer presets transcribed from `llama.cpp` v0.6.0, completing Spike 38
  ([evidence](docs/experiments/m35-tokenizers-and-pretokenizers/README.md)).

- Media generation HTTP routes (`POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/audio/speech`,
  `POST /v1/videos`, `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}`)
  (`src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_server_internal.h`,
  `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `tests/unit/api_test.cc`):
  added `ParseImageGenerationRequest`, `EncodeImageAsBase64Png`, and `FormatImageGenerationResponse` supporting OpenAI image
  generation/edits, vLLM-Omni diffusion fields, Ming-Image `background: "transparent"` 4-channel RGBA PNGs, and automatic
  size adjustment (`model::ParseAndAdjustImageSize`); added `ParseAudioSpeechRequest` and `EncodeAudioSpeechWav` supporting
  OpenAI TTS and Breeze-TTS-2 / Qwen3-TTS `instructions` and `reference_audio` WAV header validation; and added
  `ParseVideoJobRequest` and `VideoJobStore` with single-fetch and TTL-expiry media reclamation (D-101, D-102), Spike 36; **Superseded in part by slice 0g:** `/v1/audio/speech` and `/v1/videos` refuse every model with `400`, edits are refused, and only `n = 1` `Qwen-Image-2.1` text-to-image produces output
  ([evidence](docs/experiments/m35-media-generation-routes/README.md)).

- Unweighted QK-Norm (`qk_norm_unweighted`), attention value scaling (`value_scale`), output projection bias (`output_bias`),
  ungated and gated squared-ReLU (`activation = "relu2"`, `ungated`), LatentMoE (`latent_dim`, `latent_in`, `latent_out`),
  `router_bias` on `sigmoid_topk`/`softmax_topk`, and expert-input scaling (`scale_expert_input`)
  (`src/components/attention.cc`, `src/components/ffn.cc`, `src/components/moe.{h,cc}`, `tests/unit/components_test.cc`):
  extended `attention.dense`, `attention.borrowed`, `ffn.glu`, and `ffn.moe` with the attention, FFN, and MoE architectural
  variations required by Llama 4 Scout, MiMo V2, Nemotron 3 Super, `gpt-oss`, Kimi Linear, and GLM-4.7, verified on x86_64
  and `spark-b`, completing Spike 34
  ([evidence](docs/experiments/m35-nope-chunked-attn-and-moe-variants/README.md)).

- Multimodal chat content intake (`AudioPart`, `VideoPart`), inline data URI decoding, and context-derived media bounds
  (`src/chat/chat.{h,cc}`, `src/chat/media_intake.{h,cc}`, `src/chat/CMakeLists.txt`, `tests/unit/chat_test.cc`):
  extended `MessagePart` with `AudioPart` and `VideoPart`; added `ParseMediaSource` decoding RFC 2397 `data:...;base64,...`
  URIs and raw base64 payloads with pre-decode byte bounds and default refusal of remote URLs (`http://`, `https://`,
  `file://`, `ftp://`, `ws://`, `wss://`); and added `DeriveMediaIntakeBounds` and `InspectAndValidateChatMedia` inspecting
  PNG/JPEG/WebP, WAV, and MP4 headers, splitting >30 s audio into 30 s windows, sampling video at 2 fps, and enforcing
  aggregate context token budgets without artificial item-count caps (D-102), completing Spike 35
  ([evidence](docs/experiments/m35-multimodal-chat-intake/README.md)).

- AWQ, GPTQ (v1/v2, 4-bit/8-bit), and `compressed-tensors` (`nvfp4-pack-quantized`, `pack-quantized`) native importer support
  (`src/import/readers/hf_quant.{h,cc}`, `src/import/checkpoint.{h,cc}`, `src/import/transforms.{h,cc}`,
  `src/import/route.{h,cc}`, `src/import/normalize.cc`, `src/import/indexed_parts.cc`,
  `tests/unit/import_transforms_test.cc`, `tests/unit/import_route_test.cc`, `tests/unit/import_test.cc`):
  added `PartRoutePlan::AffineUnpack` unpacking AWQ interleaved nibbles (`{0, 2, 4, 6, 1, 3, 5, 7}`), GPTQ column-packed
  and row-packed 4-bit/8-bit codes, GPTQ v1/v2 zero-points, and `[K/group, N] -> [N, K/group]` scale transpositions into
  canonical split `Encoding::kAffine` parts (`kCodes`, `kBlockScales`, `kZeros`) without widening bulk weights (D-108);
  added `ScalarFold::kReciprocal` for `compressed-tensors` `weight_global_scale` (`1 / s_2`); and added static `g_idx`
  group-order validation and SHA-256 semantic provenance recording, completing Spike 30
  ([evidence](docs/experiments/m35-awq-gptq-compressed-tensors-import/README.md)).

- Jev / SystemOne decision API (`POST /v1/systemone`) and published confidence formulas (**Superseded in part by slice 0g:** `ComputeSystemOneDecision` and `Service::SystemOne` do not exist; the route parses, renders a prompt and refuses every model with `400`)
  (`src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_server_internal.h`,
  `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `tests/unit/api_test.cc`):
  added `ParseSystemOneRequest`, `ComputeSystemOneDecision`, and `FormatSystemOneResponse` implementing
  TypeSafe's Jev/SystemOne wire contract (`yes_no` margin confidence $|p_{\text{yes}} - p_{\text{no}}|$,
  `multiple_choice` normalized Shannons entropy confidence $1 - H(p)/\ln K$ for 2–255 options, and
  `score` continuous expected value with variance-based confidence $1 - \sigma^2/\sigma_{\max}^2$ for
  2–10 levels), without artificial question or image count ceilings (D-101, D-102), (Spike 31 work; the plan item stays open)
  ([evidence](docs/experiments/m35-jev-systemone-api/README.md)).

- LongRoPE magnitude scaling, LayerNorm and parallel decoder blocks, logit scaling, and Phi-3 / Command R / Cohere 2 mappings
  (`src/components/defs.h`, `src/components/blocks.cc`, `src/components/attention_core.{h,cc}`, `src/components/attention.cc`,
  `src/components/ffn.cc`, `src/components/moe.cc`, `src/spec/mapping.cc`, `src/spec/mappings/dense.{h,cc}`):
  added `norm = "rms" | "layer"` (mean-centered LayerNorm) across `norm.rms`, `attention.dense`, `ffn.glu`, and `ffn.moe`;
  added `placement = "parallel"` (omitting residual add so `ffn.glu` reads the pre-attention stream and adds `x + attn + ffn`);
  added LongRoPE `mscale` (`sqrt(1 + ln(s) / ln(L_0))` for $s > 1$) in `attention.dense` and `attention.borrowed`;
  added logit `scale` in `head.linear`; and added declarative mappings for `phi3`, `command-r`, and `cohere2`, completing Spike 29
  ([evidence](docs/experiments/m35-legacy-longrope-parallel-layernorm/README.md)).

- Audio intake pre-decode header bounds, 30-second window splitting, 128-bin Slaney log-mel filterbank, and 24 kHz WAV encoding (**Superseded in part by slice 0g:** the code moved to `tests/support/audio_pipeline.{h,cc}` and is test support only, unchecked against HF's feature extractor; `InspectWavHeader` and `EncodeWavPcm16` are in `src/base/media.{h,cc}`)
  (`src/model/audio_pipeline.{h,cc}`, `src/model/CMakeLists.txt`, `tests/unit/audio_pipeline_test.cc`,
  `tests/unit/CMakeLists.txt`):
  added `InspectWavHeader` validating RIFF/WAVE headers and enforcing `max_bytes` and `max_duration_seconds` before
  sample decoding; added `DecodeAndWindowWav` decoding PCM16/24/32 and Float32 audio, downmixing to mono, linearly
  resampling to 16 kHz, and splitting long clips into contiguous 30-second windows without refusal (D-102); added
  `BuildMelFilterbank` and `ComputeLogMelSpectrogram` (128-bin Slaney-normalized triangular mel filterbank with periodic
  Hann windowing), and `EncodeWavPcm16` for 24 kHz `/v1/audio/speech` PCM16 WAV responses, (Spike 33 work; the plan item stays open)
  ([evidence](docs/experiments/m35-audio-intake-and-windowing/README.md)).

- Image size adjustment, rectangular 3-axis denoiser RoPE, RGB/RGBA PNG encoding, and pre-decode media header bounds
  (`src/model/image_pipeline.{h,cc}`, `tests/unit/image_pipeline_test.cc`, `tests/unit/CMakeLists.txt`):
  added `AdjustImageSize` and `ParseAndAdjustImageSize` implementing aspect-ratio-preserving scaling when a side or
  pixel-count limit binds and rounding down to a multiple of the model's granule (16) with logged adjustments;
  generalized 3-axis denoiser rotary tables to rectangular grids and arbitrary axis splits (`ImageDenoiserRotaryRect`,
  supporting both Qwen-Image `16/56/56` and Ming-Image `32/48/48`); added native RGB/RGBA PNG encoding (`EncodePng`)
  and pre-decode PNG/JPEG/WebP header inspection (`InspectImageHeader`) enforcing byte and pixel bounds before pixel
  decoding, completing Spike 32 ([evidence](docs/experiments/m35-image-size-and-media-intake/README.md)).

- DSpark `conf_proj` confidence head, causal prefix admission, and confidence-budgeted verification
  (**superseded in part by slice S1:** `ChooseConfidenceVerifyRows` and `ConfidenceCalibration` are removed; the calibration and the budget's measurement are S1's entry above)
  (`src/components/hc.{h,cc}`, `src/components/step.{h,cc}`, `src/components/blocks.cc`,
  `src/spec/stored.{h,cc}`, `src/execution/confidence_budget.{h,cc}`, `src/execution/CMakeLists.txt`,
  `tests/unit/confidence_budget_test.cc`, `tests/unit/components_dsv4_test.cc`,
  `tests/unit/components_dsv4_models_test.cc`):
  emitted pre-norm hidden state carry in `hc.mix` at `Site::kFinalNorm` and wired carry activation into `step.cc`;
  implemented `head.linear` Markov confidence head projecting `[h_i; w1[prev]]` with `conf_proj.weight` to emit
  sigmoid token confidence scores; added `spec::ConfigureComposedConfidenceHead` to bind `conf_proj.weight` on
  composed DSpark specs; implemented causal-prefix confidence admission (`AdmitDraftsByConfidence`), single-slot
  and multi-slot confidence-budgeted verification row selection (`ChooseConfidenceVerifyRows`, `ChooseWaveConfidenceBudgets`),
  and a 10-bin decile calibration screen (`ConfidenceCalibration`); the confidence head's graph is run on the CPU reference executor on the real `conf_proj` weights and compared with the component's own scalar reference (not on the GPU, no calibration measured on real rollouts; `ChooseWaveConfidenceBudgets` has no production caller and moved to `tests/support` in slice 0f),
  Spike 28 ([evidence](docs/experiments/m35-dspark-confidence-budget/README.md)).

- Mixed prefill and generation waves for speculative models
  (`src/components/step.{h,cc}`, `src/components/blocks.cc`, `src/components/gdn.cc`,
  `src/components/ple.cc`, `src/engine/model_runner.{h,cc}`, `src/engine/execution_contract.{h,cc}`,
  `src/engine/step_transaction.cc`, `src/engine/wave_composer.{h,cc}`, `src/engine/batch_inventory.cc`,
  `src/engine/prompt_wave.{h,cc}`, `src/engine/decoding.{h,cc}`, `src/runtime/serving.h`,
  `src/runtime/llm_mixed.cc`, `src/runtime/llm_execution.cc`):
  admitted `origin_phase == Phase::kVerify` on stage 0 prefill steps with multi-row verify shapes
  ($1 + D$ rows, `outputs == rows`, `want_head == true`) and per-segment `Save` snapshots rather than
  cache commits; extended `WaveComposer` to join prefill with decode and verify segments and maintain
  ascending slot order; added `VerifyWaveRunner` callback in `DecodingOrchestrator::Step` and
  `Speculate` to execute target verify waves composed inside mixed prompt waves; enabled `Llm::supports_causal_waves()`
  for speculative models, supported adaptive plain fallback with 1-row `kDecode` segments and speculative
  multi-row verify execution with `speculative_->Step`, and updated drafter catch-up following
  completed prompts, completing Spike 26 ([evidence](docs/experiments/m35-mixed-speculative-waves/README.md)).

- Minimal shared-prefix reuse across conversations
  (`src/runtime/serving.h`, `src/runtime/serving.cc`, `src/runtime/llm.cc`,
  `src/runtime/llm_prompt.cc`, `src/runtime/service_request.h`, `src/runtime/service_request.cc`,
  `src/runtime/service_cohort.cc`, `src/runtime/service_backend.cc`, `src/runtime/prefill.h`):
  cross-conversation shared-prefix checkpoint capture and restoration across full KV, sliding window,
  recurrent state, compressor carries, and drafter taps from renderer-reported declared prefix
  boundaries (`BoundaryKind::kPrefixEnd`); model-wide shared prefix cache with independent
  retention ($T_{\text{prefix}}$ = 168h, D-031), transfer rendezvous deduplication (`SharedPrefixTransfers`),
  and domain separation by artifact, plan, layout, and `caller_scope`; prefill launch hit predictor
  verification (`expected_chunks`, `hit_launches_verified`); byte stability measurements for
  multi-kilobyte OpenCode v1.19.3, Claude Code, and Codex agent prompts across Qwen 3.8, DeepSeek V4,
  and Gemma 4 templates with exact divergence documentation for cross-folder and cross-date variations
  ([evidence](docs/experiments/m35-shared-prefix-reuse/README.md)).

- Lossless scale compression (CSF) streaming decoders in the native importer
  (`src/import/route.h`, `src/import/route.cc`, `src/import/readers/hf_quant.cc`):
  support for NVFP4 (`byte-window4-fixed-stream-u24-exceptions/1`) and MXFP4
  (`row-base-offset1-u24-exceptions/1`) compressed scale streams from `local-inference-lab`
  split-directory safetensors checkpoints into canonical `UE4M3` and `E8M0` block-scale
  parts (`kSplit` and `kScaleAtoms` layout) without runtime kernel changes; support for relative
  `"tensors/<shard>.safetensors"` shard paths in safetensors indices and artifact source
  provenance (`src/import/readers/safetensors.cc`, `src/artifact/artifact.cc`,
  `src/import/archive_input.cc`, `src/import/writer.cc`); ModelOpt `"weight_scale_encoding": "csf"`
  quantization parsing and fixed/exceptions stream pairing with bit-exact verification against
  DeepSeek-V4 and Qwen3.8 real checkpoint scales
  ([evidence](docs/experiments/m35-nvfp4-csf-decoder/README.md)).

- Repeated Setup graph construction and selection cost reduction
  (`src/runtime/component_build.cc`, `src/ir/infer.{h,cc}`, `src/engine/component_source.{h,cc}`,
  `src/planner/placement.{h,cc}`, `src/planner/plan.{h,cc}`, `src/kernels/common/step_program.h`,
  `src/engine/graph_plan.cc`, `src/kernels/ggml/lower.cc`, `src/engine/model_runner.{h,cc}`):
  replaced drafter setup graph construction loop in `PrepareComponentPlacement` with a single
  `VisitWeightBindings` traversal, reused `ir::InferenceCache` across consecutive setup probe
  builds via `SharedCompilerAllowance` with $O(1)$ generation-counter resets, assigned disjoint
  activation offsets in $O(N)$ without `FitIntervals` when bounded by the running activation
  floor (`skip_if_disjoint_at_most`), and reused physical placement across second-call unmodified
  schedules in `Lowering::PlacePhysical`, completing T96 transfer on the component engine
  ([evidence](docs/experiments/m35-setup-graph-reuse/README.md)).

- Anthropic Messages API surface and Claude Code client profile on the runtime
  front door: `POST /v1/messages` with non-streaming and SSE streaming, system
  string/blocks handling, standalone attribution block stripping, `tool_use` and
  `tool_result` conversion, stop reason, truthful usage, and `: ping` keepalive;
  `POST /v1/messages/count_tokens` for fast token counting directly from the model's
  tokenizer without decode or GPU residency; Anthropic `GET /v1/models` and `GET /v1/models/{id}`
  list/model shapes carrying `display_name` and `description` when `anthropic-version` or
  `x-api-key` is present; Claude Code default fields handling (`thinking` rejection,
  `context_management` strategy admission, `output_config.effort` template mapping,
  `cache_control` advisory); and protocol-shaped error envelopes
  ([evidence](docs/experiments/m35-messages-route/README.md)).

- Token-keyed row read-ahead and device-keyed row delivery (`src/engine/ple_rows.h`,
  `src/engine/ple_rows.cc`): multi-chunk row and 4 KiB block reuse measurement
  (`MeasurePleRowReuse`), two-phase read-ahead state machine (`PleRowReadAhead`)
  overlapping chunk reads with execution, and cache-line aligned host-mapped mailbox
  (`DeviceRowMailboxHeader`, `DeviceRowMailboxView`, `PublishDeviceRowRequest`,
  `ServiceDeviceRowMailbox`) delivering GPU-selected decode and draft token rows via
  direct I/O without CPU payload copies (`GatherPleRows` on GPU)
  ([evidence](docs/experiments/m35-token-keyed-row-read-ahead/README.md)).

- Checkpoints off the turn path: mutable byte range capture (`CheckpointMutableRanges`
  and `MeasureMutableVsWholePageStateBytes`) reducing checkpoint transfer and file size by
  up to 28.6% on Qwen3.8 Flash and up to 36.65% on DeepSeek V4 Flash (112.1 MiB saved per
  checkpoint), double-buffered pipelined restore (`RestorePipelined`) overlapping direct-I/O
  disk reads with device copy retirement, and write-behind staging capture (`CaptureWriteBehind`)
  ([evidence](docs/experiments/m35-checkpoints-off-turn-path/README.md)).

- Chained 128-bit XXH3 prefix keys over 64-token blocks domain-separated by
  D-055's full identity (`PrefixDomain`), per-block bucket index
  (`PrefixBucketTable`) with independent 168h retention (`T_prefix`) and
  `ceil(L / 64) + 1` probe bound, concurrent transfer deduplication
  (`SharedPrefixTransfers`), renderer-agnostic message-prefix and differential
  reply divergence discovery (`DiscoverMessagePrefixBoundaries`,
  `DiscoverReplyDivergenceBoundary`), and prefill launch prediction and hit
  verification (`PredictPrefillLaunches`, `VerifyPrefillHitLaunches`)
  ([evidence](docs/experiments/m35-prefix-keys-boundaries/README.md)).

- Sampled speculation with drafter distribution `q` (`SampleDraft`,
  `VerifySampledDraft`), per-source acceptance profile (`AcceptanceProfile`)
  and causal-prefix confidence admission (`AdmitCausalConfidence`), and
  history-copy draft proposals and transcript replay
  ([evidence](docs/experiments/m35-sampled-speculation-history-drafts/README.md)).

- Fast XXH3-128 integrity hashing (`base::Xxh3`) in conversation spill and
  turn-checkpoint paths, computing page digests inline with direct-I/O staging
  transfers in `CheckpointFile::Capture`, verifying before state mutation in
  `CheckpointFile::Restore`, and storing 32-hex digests in kept conversation
  records without disk re-reading in `StateKeeper::Hash`
  ([evidence](docs/experiments/m35-xxh3-integrity/README.md)).

- Registered `io_uring` buffers on the host-VMM landing zone and bounded
  batched copies on a low-priority stream for write-back spills
  ([evidence](docs/experiments/m35-uring-fixed-spill-stream/README.md)).

- Throughput-first cohort scheduling bounds concurrent request starvation
  by calibrated unit time (`[client] starvation_bound_seconds = 60`, D-102),
  replacing unit-count aging so decode waves are not interrupted after single
  short prompt chunks while bounding wait times for both prompts and generations
  without wall-clock reads ([evidence](docs/experiments/m35-starvation-bound/README.md)).

- Native Hugging Face checkpoint import falls back to model-card (`README.md`)
  sampling defaults (`temperature`, `top_p`, `top_k`, `min_p`, `do_sample`)
  when neither `generation_config.json` nor `config.json` carries structured
  sampling parameters, retaining `meta/README.md` with verified source
  provenance ([evidence](docs/experiments/m35-model-card-sampling/README.md)).

- Shared reference-free quality tripwires and diagnostics provide sampler
  randomized PIT / Kolmogorov-Smirnov uniformity checking (library functions exercised by unit tests on synthetic logits; no served-model rollout is checked),
  full-vocabulary KL, top-1 margin and top-10 overlap metrics with benign near-tie
  classification (in `benchmarks/`, not in the runtime), submit-region blocking driver synchronization guards (active in the step-submission path),
  diagnostic poison-on-remap (`LLMP_POISON_ON_REMAP=1`), and concurrent-lane
  delay-injection stress (`LLMP_LANE_DELAY_CYCLES`)
  ([evidence](docs/experiments/m35-quality-tripwires/README.md)).

- Shared on-chip decode products (`src/kernels/decode/`) and prefill
  dequantize-to-F16/F32 cuBLAS support (`ggml.mul_mat.cublas_q`) cover `TQ1_0`,
  `TQ2_0`, `Q8_1` and `Q8_K`, completing device coverage for all 26 GGML block
  weight encodings, and `execution::FormatCoverage` /
  `execution::FormatCoverageText` report decode and prefill device paths across
  all 104 accepted format rows (98 weight + 6 state), closing U7d and U7
  ([evidence](docs/experiments/m35-u7d-format-coverage/README.md)).

- Shared EXL3 device kernels provide complete integer rate coverage across
  all three codebooks (`3inst`, `MCG`, and `mul1` at K1..8), instantiating
  384 GEMM and multi-GEMM table entries and 24 reconstruction kernels from
  the pinned upstream source without changes to kernel bodies, closing U7d's
  EXL3 rate coverage item ([evidence](docs/experiments/m35-exl3-integer-complete/README.md)).

- Shared QSA preparation/pooling supports additional widths, rotation spans
  and pooling ratios through streaming recipes, preserving typed state
  ownership and qualified kernels
  ([scope and checks](docs/experiments/qsa-preparation/RESULTS.md)).

- Shared common-MMA owner attention supports additional compiled head sizes,
  actual KV-head geometry and finite positive softcaps. Focused correctness
  and bounded regression checks pass
  ([scope and results](docs/experiments/owner-attention-capability/README.md)).

- Shared format-decoder products accept disjoint interleaved activation rows
  through checked physical strides; output-A matching leaves weight encoding
  acceptance to implementation capabilities. The specialized Q8 fused kernel
  is unchanged.

- Unweighted RMS-norm plus normal suffix-RoPE fusion accepts checked packed
  F32 head widths, head counts and token counts beyond its original model
  shape, preserving qualified kernels and F16 folding
  ([scope, numerical limits and regression checks](docs/experiments/qhead-capability/RESULTS.md)).

- Shared packed EXL3 mul1 integer K1–K8 kernels, with real GEMV at
  K2/K3/K4 and exact codebook/rate capacity and part validation. The bounded
  native operator screen passes; no new model checkpoint is qualified.

- QSA indexer scoring accepts additional dimensions and head counts through
  checked storage and funded scratch, preserving qualified legacy kernels
  ([scope and checks](docs/experiments/qsa-indexer/RESULTS.md)).

- Prepare whole dense MXFP8 scale atoms once at import, preserving encoded
  values and payload size. Native products bind them directly; partial-atom
  matrices retain their existing layout and runtime preparation.

- Full Sinkhorn HC preparation supports additional widths, stream counts and
  positive U32 iteration counts with funded carry and partial storage,
  preserving the qualified four-stream schedules
  ([scope and checks](docs/experiments/hc-full-preparation/RESULTS.md)).

- Shared packed Q1_0 and IQ1_M decoder products, expert tiles and row gathers;
  IQ1_M keeps F32 arithmetic to preserve values beyond F16 range. Weights
  stay compressed and no checkpoint qualification is implied.
- BF16 HC preparation accepts additional widths and stream counts through
  a funded scalar path, preserving protected-owner fallback and qualified
  vector kernels ([scope and checks](docs/experiments/hc-preparation/RESULTS.md)).

- F32 HC normalization and norm/sigmoid folding support more widths and
  streams within checked physical bounds, with unchanged qualified kernels
  ([correctness and bounded regression screen](docs/experiments/hc-norm/RESULTS.md)).

- EXL3 3inst 2/3/4-bit weights have native packed products and reconstruction,
  with exact codebook identity and real low-bit GEMM fallback
  ([bounded operator results and source audit](docs/experiments/m35-exl3-3inst/README.md)).

- Eligible greedy requests return their prompt's first token from the device
  through a shared owned handoff, preserving head, sampling, tool and resume
  contracts ([state controls and bounded timing factors](docs/experiments/prompt-gpu-tokens/README.md)).

- MXFP8 vector products select named schedules by CTA and column class,
  replacing one model's dimension selector while preserving measured-rank
  priority ([bounded correctness and schedule screens](docs/experiments/mxfp8-schedule-capability/README.md)).

- MCG EXL3 integer 2/3-bit weights have native packed GEMM, multi-GEMM,
  GEMV and reconstruction paths, with rate-specific occupancy and unchanged
  higher-rate tuning ([bounded operator results](docs/experiments/m35-exl3-lowbits/README.md)).

- Quantized attention supports head size 128 with native Q8_0/Q4_0 vector
  kernels, softcap and checked primitive fallback. Q8 remains default-off
  per alias; Q4 is kernel-only
  ([operator results and limits](docs/experiments/m35-u7d-kv128/RESULTS.md)).

- Ordered reduction and sigmoid HC accept more widths, slots and streams
  within checked storage bounds, while scaled SiLU preserves its original
  finite scale ([bounded correctness and kernel speed results](docs/experiments/hc-reduce/RESULTS.md)).

- Qwen2 FP16 and EXL3 4.0/4.5 now batch concurrent requests on the shared
  dense-decoder policy, with bounded C1/C2/C4 state, quality and speed controls
  ([results and remaining comparator gaps](docs/experiments/m35-u7e-qwen2/README.md)).

- A `wave_read_buckets` model setting (default 0, unchanged behaviour) rounds
  each step's state reads geometrically, cutting a 262K-context decode's
  distinct plans and graphs from about 1,024 to about 36 at 4 classes per
  doubling, at the cost of reading up to a quarter more masked cells
  ([model settings](docs/runtime-serving.md#model-settings)).
- Gemma4, Qwen3.8 and its MTP drafter now share one canonical mapping per
  architecture, preserving native/GGUF source conventions and stored execution
  contracts. The generic importer’s explicit U3 exits are complete
  ([checks and limits](docs/experiments/m35-generic-import/canonical-mappings.md)).

- HF block-scaled FP8 imports retain E4M3FN codes and F32 scales with explicit
  block geometry, CPU reference decoding and validated stored specs. Device
  execution support remains separate (M3.5 U3b).

- DeepSeek V4 Flash 0731's native target spec retains its GGUF sampling
  defaults (`temperature=1`, `top_p=1`) with unchanged indexed payload and
  refreshed target/DSpark composition identity
  ([proof and remaining numerical gaps](docs/experiments/m35-generic-import/deepseek-sampling.md)).
- ModelOpt MXFP4 weight imports preserve packed codes and block scales through
  the generic importer. Qwen2, Llama and Mistral share one canonical mapping
  per architecture across GGUF, HF and EXL3 source dialects
  ([checks](docs/experiments/m35-generic-import/dense-dialects-mxfp4.md)).

- GB10 quantized products use upstream reduction schedules for scalar and
  ordinary two-through-eight-column work. Component numerical evidence is
  device-scoped and applies identically to pinned and unpinned artifacts;
  missing evidence retains exact arithmetic. Repaired teacher-score, full-head,
  assistant/state and matched speed controls pass at their registered scope
  ([U4 qualification](docs/experiments/m35-component-numerics/remaining-domain-transfer/RESULTS.md)).

- Stored drafter execution contracts describe anchored, block and MTP protocols;
  serving derives structure and selected-head ownership from the stored graph,
  with optional performance defaults and actual row/state bounds. Four native
  drafter publications installed on both Sparks preserve complete encoded
  payloads and carry their own execution specs; borrowed target roles rebind generically across names and
  split parts. Five integrated model controls pass; three frozen numerical cases
  reproduce their legacy observations without changing goldens or qualification
  ([proof](docs/experiments/m35-stored-drafter/RESULTS.md)).

- Gemma 2, Gemma 3 and Qwen3.8 GGUF publications carry explicit source-fold
  provenance for spec-based serving admission. Complete index and tensor bytes
  are unchanged; Qwen also stores its existing source sampling defaults
  ([proof](docs/experiments/m35-source-fold/RESULTS.md)).

- SHA-256 uses runtime-selected ARM SHA2 instructions where available, with a
  portable scalar fallback and unchanged digests, artifact IDs and verification
  passes ([bounded hash screen](docs/experiments/m35-sha256-arm/README.md)).

- Standalone Sinkhorn mixing accepts positive U32 stream and iteration counts
  within checked storage bounds, using its funded output as scratch and retaining
  the original four-stream fast path ([qualification](docs/experiments/sinkhorn/RESULTS.md)).

- Shared GDN history removes the eight-tap whitelist within checked storage and
  index bounds, preserving the original launch for qualified geometry
  ([native checks and bounded regression screen](docs/experiments/gdn-history/RESULTS.md)).

- Shared GDN gate fusion accepts positive head and row counts within checked
  storage bounds, preserving its original pointwise arithmetic (M3.5 U7a).

- Image imports accept explicit `--reuse-component ROLE=ARTIFACT_ID` selections
  after matching their stored spec, tensor inventory and complete archive source
  receipts, avoiding another payload pass for unchanged prepared components.

- Image mappings expand finite, typed recipes into stored component graphs.
  Configured GGUF image weights use the same importer and execution format layer;
  Qwen-Image BF16 retains its frozen pixels, and a Q4_K/Q6_K variant completes
  repeated generations. Ming transformer and first-frame RGBA VAE recipes
  provide a second component configuration; complete Ming serving remains open
  ([U8 evidence](docs/experiments/m35-image-pipeline-data/RESULTS.md)).

- Image flow and VAE requests execute stored stage topology with checked
  geometry bindings, preserving alternate graph wiring from the artifact
  (M3.5 U8, D-122; affected image artifacts require re-import).

- Chat Completions tool intake, generated calls and result continuation through
  the shared format-driven parser and renderer, with canonical stable-span
  forcing in the common engine (M3.5; bounded qualification passed for one run identity, broader qualification open).
  Gemma missing-ID histories now resolve unambiguous call names instead of
  matching every result to the final empty-ID call; ambiguous histories fail.
  Call-only assistant history accepts omitted content. Tool names that cannot
  round-trip through the selected template fail before generation.
  Tagged tool formats can declare structural aliases without changing raw
  argument values. Open calls exclude premature stop IDs, and exact tool
  markers continue past legacy route-only stops.

- Generic architecture-owned normalization for native quantized tensor parts,
  expert gathers and shards (M3.5 U3, D-125), with import-time role-based
  transforms, mapping provenance and stored drafter specs. Llama 3 frequency
  scaling is represented through attention and rotation components.
- Physical memory modes (D-124): `[memory] mode = "dedicated" | "shared"` and
  `budget_gib` configuration support. In dedicated mode, physical memory handles
  are pre-allocated synchronously up to the unmapped budget headroom into a
  physical backing pool (`BackingService`) at node start, eliminating hot-path
  driver allocation latency and recycling handles on eviction, with unmapped
  handles separated from virtual catalog extent charges. In shared-machine mode,
  unmapped handles are not pre-allocated, physical backing is allocated on demand
  and released on eviction, workspace memory is pageable by default, two automatic
  reclamation levers (idle timeout and external `PressureTrim`) drop resident
  models and trim node budget/heap, and loopback clients can proactively trigger
  immediate working set release via `POST /llmp/v1/memory/release`.

- `llmp doctor` warns of an `installed` or `spill` role on btrfs, which serves
  misaligned or compressed direct reads through the page cache without saying
  so (RE-018); ext4 and xfs do not.


- Every GGML backend exposes the complete CUDA decode ladder: 74 operations,
  including MXFP4 split/scale-atoms decoding, dense NVFP4, MXFP8 routed experts,
  resident row gathers, batched products and both compiled mixed GLUs.
  Production EXL3 uses the audited kept MIT kernels with actual occupancy facts
  and the existing exact reconstruction pins.
  Selected kernel state is separately funded and retained per backend, so
  model switches and scratch remapping preserve its ownership and initialization.
- Native drafter imports take `--target TARGET_ID` in the selected store and
  validate the stored target spec; published drafter artifacts remain usable
  without reimport. This CLI semantic change raises the next product version
  to 0.2.0; stored schema versions are unchanged.

- The DeepSeek V4 community IQ2_XXS GGUF
  (`antirez/deepseek-v4-gguf@f71f23d5`, chat-v2 imatrix) serves again, as
  v1 `e7c0d0e4…` from `llmp import` under its own approval row (contexts to
  262,144, four owners). The importer now accepts its IQ2_XXS, Q2_K and F16
  tensors, its `deepseek4.nextn_predict_layers` and `deepseek4.vocab_size`
  keys and its 44-entry layer-type list; without
  `deepseek4.swiglu_clamp_shexp` the shared expert clamps as the routed
  experts. No other source's import changes.
- `llmp import SOURCE --component mtp [--draft-head IDS]` publishes Qwen3.8
  Flash Next's MTP drafter from its ModelOpt NVFP4/MXFP8 checkpoint as a v1
  artifact in its source encodings, its routed experts relaid out as the v0
  drafter's (no spec of its own; composed with its target at serving), optionally with a
  selected draft head whose BF16 rows are gathered from `lm_head.weight` for
  the strictly ascending token IDs IDS lists; the list joins the artifact's
  sources and its importer options, so the artifact ID changes with it.
  The approval table admits the drafter with Mia's 47,172-ID list, composed
  with the native ModelOpt target through its mapping's drafting recipe
  (its block's values compiled constants, its head's rows from its
  tensors, under a pinned composition). Additive CLI options; the
  artifact format stays version 1.
- Qwen3.8's native ModelOpt target, its MTP drafter and its MLX target have
  pinned approval rows (no row is transitional): their stored specs'
  digests, inventories and the applied folds' and relayouts' records, and
  the mapping each spec was synthesized by. Native ModelOpt and MLX
  artifacts imported before 2026-10-15 are refused; re-import them.
- The importer relays NVFP4 routed experts out losslessly into the
  scale-atom layout the block-scaled grouped GEMM reads (a MoE's gate and up
  stacked, tensor scales gathered per projection), by canonical name and
  encoding, recorded as an applied relayout; the CPU references decode it.
  NVFP4 row tables are row-interleaved the same way. The native ModelOpt
  Qwen3.8 target with its v1 drafter then runs v0's expert and n-gram
  kernels. The importer also folds small per-channel parameters a
  component would derive every step into F32, chosen by the role each
  tensor binds and recorded as applied folds: the ModelOpt and MLX
  targets' zero-centered norms (1 + w) and A (-exp(A_log), in double), the
  drafter's norms. On a device with
  FP4, the W4A4 grouped GEMM runs a target's experts where the checkpoint
  quantized their activations too (their `input_scale` tensors present) and
  a speculative stage's always (verification bounds its quality); other
  experts decode on the format ladder's grouped product. Previously
  imported native ModelOpt targets and drafters must be re-imported. The
  NVFP4 scale-atom layout is named `scale_atoms` (no artifact recorded its
  old name); the rename changes the decode implementations' identities, so
  v0 Qwen calibrations and kept conversations recorded before it are not
  reused.
- Split NVFP4 and affine routed experts run in ordinary component programs:
  part-by-part slab bindings and a capturable device-routed grouped product
  over resident experts. Fused patterns read source-encoded norms and A as
  derived parameters. The native ModelOpt Qwen3.8 target publishes as
  `qwen4exp` with its multipart n-gram table a group a part.

- An internal joined target/MTP diagnostic requires a prepared, complete source
  composition and explicit numerical-domain permission before owner state can
  change. Ordinary Qwen serving admission remains unchanged.

- Shared `norm.adaptive` and `residual.gated` component fragments express
  scale-only adaptive LayerNorm and tanh-gated residuals using explicit dynamic
  conditioning and the saved original stream. This CPU/IR foundation does not
  activate image GPU execution or pipeline conditioning.

- Add a shared channel-normalization component with learned scaling and optional
  SiLU, using F32 arithmetic. This CPU/IR foundation does not activate image
  serving or GPU lowering.

- Enable native GGUF normalization and the existing `llmp import` writer path
  for the supported Qwen3.8 Flash-Next target profile, preserving encoded
  tensors and source n-gram constants. Place side n-gram weights in row-table
  groups. Actual full publication and runtime admission remain separate.

- Run the active swap and speculation benchmarks' FP16 comparison through
  the shared component engine, with explicit host memory limits and one
  setup compilation per shape class. Historical standalone paging modes
  are refused by this adapter. Retire the obsolete standalone FP16/EXL3
  executors and family graph/phase builders; generic kernels and shared
  execution controls remain.

- Route the closed native ModelOpt target through `llmp import` using the
  existing authenticated writer and archive flow. Actual CLI checks cover
  metadata-budget refusal and complete pinned-target publication; runtime
  admission remains separate.

- Extend the native writer API to owned multipart normalization plans, with
  expert scatter, byte-preserving permutations and applied-fold receipts.
  The pinned native ModelOpt target passed complete source authentication
  and publication; runtime admission remains separate.

- Prepare owned native ModelOpt target normalization plans, preserving source
  weight encodings through multipart gathers and head permutations. Publication
  and runtime admission remain separate.

- Keep declared small component parameters in BF16 and widen them in paid
  execution workspace. Explicit logarithmic GDN A uses transient arithmetic.
  Optional zero-centered norm parameters add one in F32 workspace and reject
  an already-applied offset fold, preserving resident encodings and default
  graphs.

- Bind approved EXL3 operations through the shared step program. The
  4.0-bpw reconstruction fixture matches a native 145-row reference exactly;
  remaining execution profiles and lifecycle gates stay open.

- Add closed native-v1 admission declarations for the approved Gemma 3 QAT
  and Gemma 4 target profiles, with exact tensor inventories and native expert
  block geometry. All three published artifacts match v0 full logits, tokens,
  initialized state and spill continuation, including joined decoding.
- Admit the approved native v1 Gemma 2 Q8_0 artifact through its stored
  component spec and native tensor formats. Full logits, tokens, initialized
  state and spill continuation match v0. Native identities beyond the four
  declared Gemma targets and drafter compositions remain refused.

- Shared-component specs for the Qwen2.5-0.5B FP16 and approved EXL3
  fixtures. The shared runner reproduces the FP16 fixture’s frozen fused
  and unfused control trajectories; complete migration controls remain open.

- Add `llmp import SOURCE --store DIRECTORY` for native v1 publication
  from normalized Gemma 2/3/4 target GGUFs, including archived and staged
  sources, source-header and full-file verification, embedded specs,
  expert slicing and archive import events. Artifact/archive schemas
  remain version 1; family re-import and admission qualification remain owed.

- Add an internal sole-owner Qwen3.8 component serving route for native
  MTP and GGUF migration checks, with funded startup ownership and draft
  context admission. The family migration remains in progress.

- Archive download telemetry can report known byte counts and transfer phases
  to a local controller without querying model storage. The initial archive
  batch pushes status once per second to connected progress viewers over a
  bounded, nonblocking Unix socket.

- The model archive (D-114, docs/model-archive.md): source checkpoints
  on a long-term store as one directory per pinned commit with a verified
  manifest, and a catalog relating quantizations and versions, written by
  the new `tools/archive-model`, `tools/archive-catalog` and
  `tools/stage-model` (`mise run archive`, `archive:catalog`, `stage`).
  New on-disk formats, each at version 1; nothing in the runtime reads
  them yet.

- Prepared-artifact format version 1 (D-113), read beside version 0:
  each tensor's format and part in the index in place of v0's
  library-named descriptors, the model spec as a hashed `spec.json`, the
  folds and relayouts the importer applied and its identity in the
  manifest, and compositions of version 1 that may carry a model's spec.
  Groups, chunks and page-in are unchanged. An artifact or composition of
  any other version is refused as `unsupported-version`, naming the
  version; nothing is migrated. No importer writes version 1 yet; a minor
  change of the 0.x line.

- `spark-job start --shared` runs builds and non-timing functional tests
  up to `$LLMP_JOBS_SHARED` (default 2) at a time on a Spark, never beside
  a `--gpu` job, which stays exclusive and, while it waits, admits no new
  shared job. `busy` reports both classes and exits 0 free, 1 busy, 3
  when only shared jobs run. The CTest label `timing` marks tests that
  bound wall-clock or CPU time, which run only in exclusive jobs.

- Kept conversations' record format version 2 (D-112): a conversation
  kept across a restart by a model on the shared engine names one spill
  file per pipeline stage (`slot-N.state`, then `slot-N.stage-S.state`),
  each checked and hashed on its own; a minor change of the 0.x line. The
  M3 serving classes keep writing version 1; a record of the version a
  model does not write is refused and its conversation prefilled again,
  never migrated. One serving adapter per pipeline kind (LLM, image) over
  the shared runner backs a model once its family's migration enables it
  (Gemma 2 and Gemma 3 first, below).

- Serve the approved Gemma2 2B Q8_0 artifact through bounded chat/literal
  completions at context<=8192 and up to two owners. Compatible prefill and
  common-width decode preserve cap50 and independent state; actual system-role
  refusal, scoring, stops, peer progress and kept restart replay are checked.

- Serve the approved Gemma3 4B QAT artifact through ordinary chat and literal
  completions at context<=4096 and up to two owners, with checked optimized
  decode, initialized checkpoint/restore and kept-conversation adoption.
  Unequal-width/ring/departure and HTTP lifecycle controls pass; joint prefill,
  wider cohorts and sustained qualification remain open.

- Execute the approved Gemma3 4B QAT Q4_0 artifact through the shared native
  runner, with bounded C1 eager/graph, Clear and spill/restore own controls.
  Explicit optimized C1 and independently-prefilled C2 decode recipes pass
  strict bounded reference screens; C2 preserves exact own states/choices.
  The later bounded serving route adds lifecycle controls; broader quality/
  performance, joint prefill and wider batching remain unqualified.

- Prepare the approved Gemma 3 4B QAT Q4_0 checkpoint through the generic
  artifact importer, with strict source, metadata and tensor preflight. The
  real artifact passes deep verification.

- Gemma3 QAT text state/input and descriptor planning foundations with checked
  independent slots and primitive operation plans.

- Opt-in Gemma equal-width partial owner cohorts retain whole-stream attention
  partitions with bounded independent cache roots. The 31B C5 recovery passes
  unchanged strict choices and conditional loss against retained stock; defaults
  stay off and wider model/unequal-width qualification remains open.

- Opt-in Gemma attention carries two or three actual cache owners with whole-stream
  geometry, retaining existing C1 and quad/tail fallbacks. Both approved C2 screens
  pass strict choices and bounded conditional loss; serving defaults remain off.

- Opt-in ordinary Gemma waves share twelve owners' products with three funded
  independent-cache attention quads; row-invariant waves retain eight. Both
  C12 fixed-bound/conditional-score screens pass, with three strict 26B choice
  differences retained. Serving owner/joined defaults remain off.

- Live-state source/pin checks reuse successful scans until relevant mutations,
  retaining every scheduler call and independent residency/lease checks. Both
  Gemmas retain exact C8 heads/state/choices; the short 26B factor improves
  1.77%, while 31B and Qwen/DeepSeek latency benefits remain unestablished.

- Gemma serving pins head publication storage for configured owner slots rather
  than every input row, with early capacity refusal and preserved manual all-head
  defaults. Both approved profiles retain exact continuation/scoring controls.

- Immutable weight placement checks reuse successful results until the scheduler's
  sources or pins change. Gemma31 C4 saves 25.615 ms / 0.77% with exact heads,
  state and choices; shared Qwen/DeepSeek speed benefits remain unmeasured.

- Shared GGML execution reuses validated kernel wrappers within each bind,
  retaining fresh descriptor, arity and lane checks. Gemma31/26 binding falls
  73.98%/69.29% with exact prior heads/state; reference parity remains open.

- Checked plain RMSNorm/Mul is enabled by default for both approved Gemmas.
  Ordinary off/on controls retain exact complete heads, initialized state and
  continuations; other experimental arithmetic flags remain opt-ins.

- Gemma prefill builds a bounded next-chunk CPU plan during current execution.
  Exact head/state controls pass; same-binary Gemma26/31 prefill improves
  1.55%/2.36% under the existing optional policies. Reference parity remains open.

- Bounded arena-owned graph traversal preserves DFS order and explicit host
  accounting across Qwen, DeepSeek and Gemma graph factories. Fresh Gemma26/31
  state-only prefill screens improve 1.93%/0.99%; reference parity remains open.

- Gemma prompt prefill omits unused final-layer work on non-final chunks while
  preserving all KV writes. Final heads, scoring and retained features keep the
  full path. Existing all1024/both256 screens improve 3.04%/2.42%; reference and
  full model qualification remain open.

- Exact source-use counts reuse the graph index across fusion gates without
  changing math or policies. Fresh Gemma26/31 prefill screens improve
  2.80%/2.31%; reference gaps remain 12.38%/11.40%, with exact prior heads/state.

- Call-local graph reader indexing preserves checked planning and exact Gemma
  head/state controls while reducing Gemma26 8K prefill time by about 27%.
  Initial Gemma26/31 prefill gaps were 15.10%/13.83%; quality remains open.

- Gemma26 coarse prefill diagnosis preserves prior heads/state and measures
  about 1.093 s of caller CPU in the two graph-planning passes.
  Production algorithms and selected policies remain unchanged.

- Gemma26 late-prefill routing and reduction controls on captured common inputs:
  native primitive/fused outputs match each original policy byte-for-byte.
  Recipe rounding differs; the remaining model disagreements stay unexplained.

- Gemma26 matched prefill tracing with exact prior head/state controls. Most
  of the observed gap lies outside recorded GPU activity; CPU and wait
  attribution remains open, with no production optimization selected.

- Gemma26 packed C4 routing/reduction comparison reduces positive-margin
  disagreements from 68 to 2 of 128 heads, with 92 heads byte-exact to llama.cpp.
  The candidate remains unselected and takes 7.15% more time.

- Gemma26 8K ring-cache reference transfer: all 32 decode choices agree,
  but both retained full heads differ. Native prefill/decode take 57.64%/0.49%
  more time; full quality and competitive performance remain open.

- Gemma26 stock dispatch observations with byte-exact full-head controls:
  routing is fused throughout four-owner decode and skips two layers during
  prefill. Scaled reductions stay fused; model qualification remains open.

- Dense31 8K comparisons with a matched ring-cache reference: all 32 decode
  choices agree and the final head is byte-exact. Prefill quality still differs;
  native prefill/decode take 16.20%/2.05% more time, leaving qualification open.

- Dense31 solo norm screening with all 32 complete heads byte-exact to fresh
  llama.cpp. Short decode latency is 1.92% higher; production selection and
  broader quality and performance qualification remain open.

- Gemma26 packed-attention transfer controls with exact native head/state repeats
  and matched reference comparisons. Quality fails and latency rises 9.19%;
  the candidate remains unselected.

- Dense31 scalar FFN replay with actual captured inputs and observed reference
  fusion. Native, fused and unfused paths produce identical complete activation
  and down-projection bytes for the tested input; broader qualification remains open.

- Dense31 packed C4 attention diagnosis with byte-exact complete heads against
  fresh llama.cpp. Packing costs 12.2774% more latency; production selection
  and Gemma26 transfer remain open.

- Gemma26 assistant C2 reference comparisons with exact native serial/joined
  recurrence and short matched timing controls. Original batch-two distribution
  drift remains explicit; serving speculation and qualification remain open.

- Dense31 C4 attention replay that isolates vector/MMA and stream-packing
  arithmetic. Four-stream native MMA matches the original backend exactly;
  model qualification and production selection remain open.

- Native Gemma Q8 assistant component with protected post-finalnorm features,
  readonly frozen target caches and independent-slot recurrence. Bounded C1
  original-image arithmetic passes; serving speculation and qualification remain open.

- Reproducible original-image Gemma26 assistant reference controls at C1,
  serial C2 and batch two, with exact repeats and unchanged borrowed target
  state. Native assistant quality and performance qualification remain open.

- Dense31 joined norm screening with ordinary product selection and matched
  reference bookends. Quality and performance failures keep selection open.

- Reproducible dense31 joined norm/row-policy screening, with exact native
  repeats and matched stock comparisons. Quality failures keep the candidate
  unselected.

- Explicit default-off joined Gemma decode controls, with ordered bounded
  subwaves, independent publication/refusal and owned spill/restart. Native
  solo/joined agreement and real multi-sequence reference comparisons retain
  quality/performance gaps; optimized batching is not selected.

- Checked Q8_0 Gemma assistant profiles, tensor/target bindings and paired
  canonical-vocabulary validation. Serving speculation remains unqualified.

- Reproducible larger-row Gemma prefill diagnostics, with same-shape state
  repeats and matched reference speed/quality comparisons. Numerical failures
  keep production row caps and optimization defaults unchanged.

- Explicit default-off Gemma routing and scaled ordered-reduction dispatch,
  with full-sort backing, kept-value primitive fallback and bounded state/
  numerical controls. Failed representative quality keeps selection off.

- Bounded dense Gemma31 chat and literal completion admission through the shared
  approved-profile adapter, with scalar cohorts, target likelihoods and owned
  cross-profile continuation/restart controls. Optimized joining and model
  qualification remain separate.

- Explicit default-off checked Gemma norm/rotation and norm/residual fusion
  controls, preserving kept intermediates, raw K-as-V and paid residual gathers.

- Checked standalone Gemma top-eight routing and scaled ordered expert
  reduction, retaining original pinned GGML arithmetic and primitive fallback.
  Graph dispatch and whole-model qualification remain separate.

- Bounded Gemma26 chat and literal completion route on the native driver,
  with target likelihoods and up to twelve independent scalar request owners.
  Thinking, generated tools and assistants remain unavailable.

- Explicit default-off Gemma per-segment RoPE/cache-store fusion, with
  checked primitive fallback and readable diagnostic keeps. Whole-model
  optimization selection remains separate.

- Bounded native Gemma 26B-A4B engine runner with independent request slots,
  initialized KV, device masks and exact checkpoint/spill continuations.
  Serving and full model reference qualification remain separate.

- Dense Gemma 31B executes through the shared native runner, with ordinary
  replay and checkpoint/spill controls and distinct restore layout identity.
  Its representative reference quality gate fails; serving remains unavailable.

- Checked D256/F16 local attention primitives with GQA2 vector/MMA shape
  selection, independent ring masks and charged capture workspace. Gemma
  whole-model execution and batching qualification remain separate.

- Gemma 4 segmented text graph and checked plan foundations, with independent
  slot caches, global frequency-factor RoPE and complete-layer diagnostics.
  Serving and whole-model reference qualification remain separate.

- Native GGML Q4_1/Q5_0/Q5_1 product primitives and legacy Q4_0/Q4_1/Q5_0/
  Q5_1/IQ4_NL row-preserving and joined vector products, with readable
  padding and independent column controls. Model qualification remains separate.

- Native classic SentencePiece GGUF tokenization for the approved Phi 3.5,
  Gemma 2 and Gemma 3 fixtures, with score-ordered merging, byte fallback,
  bounded working memory and pinned reference agreement.

- Native prompt, generation, retained and snapshot token histories are
  charged by allocated capacity before growth. Idle histories across the
  model library can release that memory with their state; active and
  paused exact continuations retain their funded tokens.

- Native Gemma 4 GGUF tokenization: raw UTF-8 BPE, space markers, byte
  fallback, pinned reference agreement and mode-aware request memory bounds.

- Qwen speculative verifies fuse the recurrent alpha/beta pointwise chains
  with original F32 arithmetic and saved-row restoration. A matched four-
  request 8K HTTP screen improves completed-token throughput by 1.34%.

- Calibration records track explicit chunk/slot overrides, including an
  override equal to the fallback. Qwen also tracks its effective draft head,
  shared draft cap, joined-draft limit, read alignment and depth-cost ratio,
  so reused measurements follow the execution policy.

- Qwen settings list the effective selected MTP head size and explain a
  capped request. Benchmark diagnostics record actual head kind and rows;
  the selected artifact's execution remains unchanged.

- Qwen MTP waves share selected BF16 heads while retaining each column's
  ordinary vector arithmetic and independent state. A matched two-request
  HTTP screen improves completed-token throughput by 1.77%; the existing
  two-request joined-drafting limit remains in force.

- Literal `/v1/completions` requests join Qwen and DeepSeek's native
  cohorts alongside chat requests. Prompt and generated likelihoods,
  Unicode offsets, response state and sampling survive model switches;
  zero-token scoring is supported at the full context. Unsupported
  continuations fail explicitly rather than restarting. Compatible with
  inference API version 1, a minor change in the 0.x line (D-100).

- A pending model switch pauses a running chat cohort at completed units
  after `[client] model_turn_seconds` of resident work (default 30), serves
  one substitute cohort, then resumes the original requests ahead of later
  arrivals. Paused state spills with its exact branch identity protected;
  response text, sampling and usage continue across the switch. Filled
  same-model slots still wait without preemption. Compatible with schema 2,
  a minor change in the 0.x line (D-069).

- Qwen3.8 waves run each request's attention and recurrence on its own
  stream from four requests, with shared products and dependencies ordered
  inside the same graph. NVFP4 and GGUF retain exact logits and state.
  `wave_lanes` in the model table defaults to true and can disable it;
  compatible with configuration schema 2, a minor bump of the 0.x line.

- Every model setting resolves in three layers (D-103): a default derived
  from the artifact (the trained context, the checkpoint's sampling
  defaults, the drafter's block, the vocabulary's reasoning markers; never
  a checkpoint's name), a calibration on the machine, or an override in
  `[models.<name>]`, else the constant measured on a GB10. Calibration is
  measured from a model's first uses (the progress floors, the recompute
  cost, DeepSeek's wave costs per width, Qwen3.8's draft depth cost) and
  recorded under the state directory per artifact, device, driver, build
  and the settings the measurements depend on (a new on-disk record,
  `llmp-model-calibration-v1`; delete it to measure again), in force
  from the next start; a stale record is measured again, a corrupt one
  refused and replaced. The reclaim order's cost of recomputing dropped
  state is now a cost a token (`recompute_ms_per_token`), scaled by each
  conversation's tokens. The model table's schema is one table of keys, types, ranges and
  the models that take them, with new keys for every setting the runtime
  had fixed (sampling defaults, reasoning markers, draft rows, DeepSeek's
  wave costs and output-A/HCA prefill switches, Qwen3.8's draft
  vocabulary, depth cost, shared-wave depth, joined-draft width and wave
  read alignment, the reclaim order's recompute cost, the image's size and
  steps): compatible with schema version 2, a minor bump of the 0.x line.
  A request that sends no temperature, top_p, top_k or min_p now samples
  with the model's default, which is the checkpoint's own where its
  artifact keeps one (`do_sample: false` is greedy): unchanged for
  DeepSeek V4 Flash's GGUFs (temperature 1, top_p 1) and the Qwen3.8
  NVFP4 artifact (none kept), but Qwen3.8's GGUF quantizations now sample
  with their checkpoint's top_k 20 and top_p 0.95 when a request sends
  neither. The start logs each value and its source, and the new
  `llmp-runtime settings [--json]` lists them with what each came from,
  beside a running service. A key a composition does not take is now
  refused naming that key; the throughput floors are resolved once per
  model instead of looked up per request.
- A genuine hang is recovered (D-102): the engine's fixed ten-minute step
  patience is gone, and a hang is work under way with no progress of any
  kind (no unit ending, no fence completing, no read or write landing)
  for `[client] hang_seconds` past its unit's allowance, so slow healthy
  work (a swap from a slow disk, a long prefill chunk, a long rendering
  or tokenization, which now beat as they go) never counts. The runtime
  then cancels the stuck work, and once the cancellation drained (nothing
  submitted before it still in flight: a read a drive holds is not ended
  by its cancellation), fails only the requests that needed it (503
  `backend_hung`) and resets the model in place (its stream fenced, the
  touched conversation state discarded, plans and graphs dropped, the
  model reloaded whole on its next request) while the service goes on;
  only when nothing less frees it (a read the drive never returns, a hung
  device, a stuck driver, a model that hangs again before serving a
  request, a failed reset) does it exit for systemd to restart it. Each
  step is logged with why.
- Conversations survive a restart of the service (D-105, a new versioned
  on-disk format, version 1, a minor bump of the 0.x line): a
  conversation whose state is wholly on disk (spilled,
  written back by a swap, or spilled at a graceful stop) is kept in named
  owner-only files beneath the spill role with a hashed record, and the
  next start adopts it after checking the build, model, layout, files and
  their SHA-256 digests, so its next turn restores the state exactly
  instead of prefilling again (measured: the same reply as an
  uninterrupted run, all 265 prior tokens reused, after a SIGTERM or a
  SIGKILL). A record that does not validate is refused and its files
  removed; retention and the spill budget apply while the service runs
  and across the restart, and a spill budget of 0 keeps nothing. The
  records hold the conversations' tokens and their files the state, on
  disk while the service is stopped: the new `[memory]
  keep_across_restart = false` (compatible with schema version 2) keeps
  nothing past the process, and purging the package removes the default
  spill directory's kept conversations. The records are hashed in the
  background at the lowest priority, waiting while a swap or a prefill
  runs.
- `llmp.service` retries a failing start forever, backing off from 5 s
  to 30 s (it gave up after ten starts in five minutes), and its
  start and stop timeouts are extended while the start registers and
  adopts conversations and the stop spills and records them.
- A model's concurrent chat requests are no longer fixed at four (D-104):
  each LLM has request slots up to a cap, `[models.<name>] max_slots` (1
  to 16; a new key compatible with schema version 2, a minor bump of the
  0.x line), by default the measured knee (4 for DeepSeek V4 Flash and
  Qwen3.8 Flash Next with today's 16-row joined products; DeepSeek with
  DSpark takes at most 8, its waves of six to eight plain by the wave-form
  choice's measured costs), and the start logs the value and its source.
  Below the cap memory decides: a request joins the running ones only
  when the budget holds its prompt's state beside theirs, free or freed
  through the reclaim order, and otherwise waits first in the queue
  instead of being admitted to wait or be set aside. Qwen3.8's wave
  workspace is now sized from its widest measured wave instead of four
  prefill chunks: 7.45 → 2.17 GiB fixed with four slots, 5.45 GiB more
  room for conversation state, and a slot costs about 16 MiB of fixed
  buffers (DeepSeek with DSpark about 4 MiB). The reclaim order now covers
  a need at the least total expected cost to restore, so a small need
  takes a few stale plans and graphs instead of spilling a whole idle
  conversation, and admission never spills the conversation its request
  continues.

- Memory is used fully and given back gracefully under pressure (D-055
  and D-090 as amended 2026-10-02): plans and graphs no longer have fixed
  counts and survive a swap, growing into free memory; idle conversations
  are spilled to disk (writing only what changed since their last spill)
  and restored exactly at their next turn instead of being cleared and
  prefilled again (a request set aside for its peers' capacity likewise
  resumes from its spilled state, choosing no token again); everything
  reclaimable goes through one order, GreedyDual-Size over measured
  restore costs with stale entries aging out, taking all that is needed
  or nothing (caches never spill conversations); turn checkpoints are
  never refused for a budget full of caches; a swap that cannot make room,
  or fails (a read error) and is undone, or a first load that fails,
  fails only its requests (503) and the service goes on; and memory
  pressure from other processes (MemAvailable, the kernel's pressure-stall
  information) has the runtime give back what it can, in one trim to a
  target headroom and at a growing back-off while the pressure persists,
  never what the running model's next step uses. New configuration
  keys, compatible with schema version 2 (a minor bump of the 0.x line):
  `[memory] retention_hours` (default 24, the former fixed constant) and
  `spill_budget_gib` (default 128). A DeepSeek plan now holds 2.4 MiB
  instead of 9.9 (its arena holds what its graph uses), and the start's
  guard sets apart only one step's plans, so the DeepSeek DSpark beside
  Qwen3.8 configuration gains conversation-state room and can take a
  diagnostic state snapshot (`swap-table`), which the guard's margin was
  counted twice against before.

- Any chat template now gets chat routes when it can be rendered exactly
  (D-067 as amended): a native family renderer serves a template with a
  pinned hash or one it reproduces on a probe corpus (so repackaged copies
  and Unsloth's Qwen3.8 GGUF variant render natively), and any other
  template renders through a bounded, sandboxed Jinja-subset interpreter
  that matches Hugging Face transformers byte for byte on 29 real templates
  (Gemma, Llama, Mistral, gpt-oss, GLM, Kimi, Phi and others). Only control
  tokens in the template's own text become control tokens. Models whose
  templates were refused at registration now register; the request and
  response formats and `llmp-inference-version` are unchanged.
- Native renderers for the Gemma 3 and Gemma 4 chat templates (template
  support only: llmpalooza has no Gemma runner yet). By hash: Google's Gemma 4
  template (`ae53464b…`, 26B-A4B, 31B, 12B and its QAT GGUFs), the E2B and
  E4B one (`0a2c8073…`) and Gemma 3's (`7de1c58e…`, Unsloth's copies and
  the converted GGUFs surveyed); by probe: Unsloth's Gemma 4 templates,
  Google's of 2026-04-28 and 2026-05-18 (NVIDIA's NVFP4 checkpoints carry
  the first), Gemma 3n's and 270m's. They equal transformers byte for
  byte, in time linear in the conversation (the templates themselves are
  quadratic). Gemma 4 stops at `<turn|>` and at `<|tool_response>` (as its
  generation_config.json lists), so a model given tools ends its turn at a
  call instead of writing the tool's response itself.
- A case a native chat renderer does not implement now renders through
  the interpreter from the template's own text instead of failing the
  request, and native renderings are bounded as interpreted ones are
  (32 MiB of text).

- The community DeepSeek V4 Flash IQ2_XXS GGUF's "chat-v2" template
  (`antirez/deepseek-v4-gguf@f71f23d5`, SHA-256 `87249207…`) has a native
  renderer, so that model registers with chat routes instead of being
  refused for its template.
- Qwen3.8 Flash Next runs from its GGUF quantizations, imported verbatim
  (unsloth's UD-IQ3_XXS checked against llama.cpp b11254 on the same
  file: greedy equal but for near-ties, perplexity within 0.3%); served
  with the NVFP4 checkpoint's tokenizer and template, plain only. Through
  the runtime: 8K prefill 1.65× and decode 1.08× llama-server's. The build
  compiles GGML's tile kernels for Q4_0, Q2_0, Q3_K, IQ1_S, IQ2_S, IQ3_S,
  IQ4_NL and IQ4_XS too.
- DeepSeek chat serves up to four requests at once: their decode steps (and
  DSpark draft-and-verify steps) run in waves that read each weight once for
  all of them, each request's steps bit-identical to the same steps alone (a
  request preempted for state capacity is rebuilt by prefill, and a turn
  reuses whichever branch's cached prefix is longest, so those can still
  change a reply; so can concurrency with a drafter, since DSpark waves may
  take plain decode steps, below). At four matched 7K-token requests the
  completed-token rate rises 29% plain and 4.5% with DSpark. A request whose state cannot grow beside
  its peers' waits (an idle conversation's cached state is cleared first)
  instead of failing; only one that cannot fit alone fails for capacity.
- DeepSeek prefill uses ds4's stage mechanisms by default on GB10: F16 HC
  and attention rows, fused expert sums and pair activations, shared
  quantizations and the D2R Q2_K down product, each where its measured
  shape applies. Served 8K prefill gains 1.26% with identical logits; the
  community IQ2 checkpoint gains 7.21% at 2,048-row chunks, also exact.
- DeepSeek's qualified 4K GB10 IQ2 expert pairs use a scoped J64 kernel,
  improving the measured native 8K prefill rate by 4.15% with exact logits.
- An opt-in native DeepSeek output-A operation fuses inverse rotation,
  Q8 weight preparation and the grouped projection on the qualified
  4,096-row GB10 shape, preserving the diagnostic's complete logits.

- Qwen3.8 chat requests share decode work across up to four independent
  conversations (previously two), drafting two tokens each in a shared wave;
  matched 8K HTTP screens complete 20% more tokens a second at four requests
  and 9.8% more at two, with single-request output unchanged. A request whose
  conversation state does not fit beside its peers' waits, or is set aside and
  rebuilt once they finish, instead of failing; only a request that cannot fit
  alone is refused.
- Qwen3.8 chat requests share decode work across two independent conversations,
  retaining separate state, sampling and cancellation while reusing model weights.
  Compatible multirow HC products and unequal verification heads also share weights.
- `/v1/completions` accepts raw text or exact token IDs, legacy OpenAI
  echo/logprobs and vLLM prompt_logprobs with zero-token scoring. The
  bounded inference subset establishes `llmp-inference-version: 1`.
- A bounded Qwen draft-head capture diagnostic supplies real operands for
  isolated product comparisons without changing serving arithmetic.
- A bounded Qwen routed-down capture diagnostic preserves common-input
  operands for isolated expert-product comparisons without changing serving.
- DeepSeek V4 Flash's community IQ2_XXS/Q2_K GGUFs run natively, including
  F16 attention-compressor APE tables, without requantizing their weights.
- LLM turns reuse stable checkpoints when clients remove earlier reasoning,
  with two private disk checkpoints per model and a 24-hour reuse limit.
- LLM conversation state allocates and spills only used cache extents;
  long context ceilings no longer allocate the whole cache at registration.
- The `llmp` command, with `--version`: the product version (`X.Y.Z` for a
  release, `X.Y.Z-dev.N+g<commit>` otherwise), the commit, the license
  profile, the SDK identity and the target. The build receipt records the
  same version, with its Debian form (`X.Y.Z~dev.N+g<commit>-1`).
- `llmp doctor`, a capability probe: the build, the host (kernel, glibc,
  memory), RDMA ports, the NVIDIA driver and each GPU's compute capability,
  compute mode, VMM support and backing granularity, and whether it is
  unified (the GB10) or discrete. It exits 1 when the host cannot run the
  build: a GPU the build has code for is needed, with VMM and host-backed
  VMM.
- CUDA builds of `llmp` need the NVIDIA driver (`libcuda.so.1`) to start.
- Discrete NVIDIA GPUs are a secondary target (D-082): the x86-64 build
  also has code for compute capability 8.6 (`sm_86`), and `llmp doctor`
  and the runtime accept such a GPU with VMM and host-backed VMM. Arm64
  builds stay GB10-only. Llmpalooza uses one GPU, device 0: `llmp doctor`
  judges only it and warns on a host with more.
- The node's configuration, `schema_version = 2`: `/etc/llmp/llmp.toml`
  and the fragments in `/etc/llmp/llmp.d/`, strict TOML 1.0 in which
  every key has one owning file, with the `[storage]` roles, `[limits]` and
  a cluster member's keys. Every problem is reported with its file, line
  and column, and files or directories that other users could change are
  refused.
- An arm64 Debian package, `llmp`: the `llmp` command, the node runtime
  `/usr/libexec/llmp/llmp-runtime` and `llmp.service`, which runs it
  as the new `llmp` system user with `/var/lib/llmp` as its data
  directory. It depends on the NVIDIA driver 580 or newer. The runtime reads
  its configuration, prepares its storage, checks the host and waits; it
  serves nothing yet. It exits on a fatal signal instead of dumping core.
- `llmp doctor --config FILE` reads a configuration other than the
  default, and doctor now reports the configuration and the storage roles:
  their owners, modes and filesystems.
- The configuration names the models a node serves, `[models.<name>]`
  (still `schema_version = 2`: the keys are new): an installed artifact or
  composition by ID, a speculative drafter, whether to speculate, the
  conversation's context, its prefill chunk, and a tokenizer and chat
  template where the artifact keeps none (D-096).
- `llmp-runtime` serves models by hand, in its own process (D-096):
  `llmp-runtime chat --turn MODEL TEXT...` sends each turn to its model,
  swapping models as needed, and `llmp-runtime swap-table` measures M3's
  swap table between the configured models. Replies are greedy, and
  speculative where a model has a drafter (`--plain` turns it off). CUDA
  builds only.
- With models configured, the runtime service serves a minimal
  OpenAI-compatible chat route (D-097): `POST /v1/chat/completions` (text
  messages; `max_tokens` or `max_completion_tokens`, `temperature`,
  `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stream` with
  `stream_options.include_usage`; reasoning returned as `reasoning`),
  `GET /v1/models` and `GET /v1/models/{id}`, one request at a time,
  first come first served, behind a queue of 64, swapping models as
  requested. It listens on loopback and the node's Tailscale addresses by
  default (`[client] bind = ["loopback", "tailscale"]`, `port = 8114`), or
  on any configured address; none needs authentication, as with other
  engines, and the start log names each listener beyond loopback and the
  tailnet as served without it. The Host and Origin must name the node as
  it listens (its tailnet MagicDNS name included), and cross-site browser
  requests are refused. Connections persist (HTTP/1.1 keep-alive, up to
  `[client] max_connections`, 1,024 by default) on an event loop where no
  slow client holds up another; streams get `: keepalive` comments while
  they wait, swap or prefill. Known fields the route does not implement
  are refused when they would change the answer; unknown fields are
  ignored, their names (never values) counted at
  `GET /llmp/v1/ignored-fields` for loopback clients. Every intake
  bound, timeout and refusal is listed in docs/runtime-serving.md. The
  configuration's schema version stays 2. The runtime can sample (seeded,
  with speculative sampling where a model has a drafter) as well as decode
  greedily. A CPU-only build refuses to start with models configured.
- A DeepSeek artifact whose chat template has no native renderer is now
  refused when it registers, as Qwen3.8's already was, naming the
  template's SHA-256.
- The arm64 package ships NVIDIA's cuBLAS (`libcublas.so.13`,
  `libcublasLt.so.13`, unmodified) in `/usr/lib/llmp` for the runtime, and
  depends on `libgcc-s1`; its third-party notices now include GGML's and
  CUTLASS's, whose kernels the runtime links (D-076, D-096).
- The model support matrix, `docs/model-support.md`: the models llmpalooza
  runs and serves (DeepSeek V4 Flash 0731 with DSpark, Qwen3.8 Flash Next
  NVFP4 with its MTP drafter, Qwen-Image-2.1, and the M2 fixtures), each
  with its checkpoint, artifact, chat template hash, decoding modes,
  evidence and known divergences.

### Changed

- **Breaking on-disk spill record format (`kept_record` v3, `src/runtime/kept_record.h`):** bumped `llmp-kept-conversation` from format version `2` (SHA-256) to version `3` with XXH3-128 checksums; both version `1` and version `2` records are refused and discarded on startup with no migration.
- **1-step-ahead pipelined conditional CUDA-graph decode (`33d7ea1a`):** overlaps host step preparation with active GPU decode execution across CUDA-graph-captured decode steps.
- **GB10 kernel & serving sweeps (2026-11-23..11-29):** FP16 MMA `D=512` MQA split-K attention (`aba96c61`), multi-stream `shared_expert || routed_moe` CUDA-graph overlap (`7a7a9741`), catalog-paid 4-way 4 KiB PLE block cache and `io_uring` batched PLE read-ahead (`7d88b64f`, `bdf0f6e5`), `AffineDensePipeKernel` group=64 MLX prefill (`640b8a01`, `22187d14`), BF16 stacked sibling prefill and `32B` `Mxfp8Gemv` (`67c38871`), pre-grouped NVFP4 MoE with 256-bit Blackwell streaming loads (`aeb3373c`), and `biased_attn` GQA grouping + wave-balanced split-KV (`069d9dfc`, `36b0f733`).
- **License & provenance compliance (`ff8dc400`):** updated NOTICE/LICENSES and build/source tracking for XXH3, ICU, FFmpeg LGPL-2.1-or-later 2(b), GGML, and ExLlamaV3.
- Declared W4A4 NVFP4 products quantize an input row of 16,384 to 32,768 values in one read (`fp4_quant.cu`), and the GLU form `fp4_glu_gemm` (SwiGLU folded into the down projection's input quantization, residual in the epilogue) is now selected from 128 rows at that K (1.10-1.49x the separate GLU, GEMM and add); the plain `fp4_gemm` keeps long-K products from 512 rows. Same bits as before (Qwen3.8-27B and Llama 3.3 70B NVFP4 logits record-identical). Qwen3.8-27B NVFP4 8K prefill 1.114x main (2,102-2,112 against 1,891-1,901 tok/s), decode unchanged. Qwen3.8-27B NVFP4's 512-row PPL miss (F10a) is geometry noise, not a defect: no chunk-size step across eight chunk sizes ([report](docs/experiments/m35-nv4bias/README.md); slice nv4bias).
- On GB10 the tiled 3x3 convolution now also takes one image's 32 x 32 to 64 x 64 shapes (slice NORMW-7). The pixel floor drops from 4,096 to 1,024. Qwen-Image-2.1's 512² VAE decoder, whose latent is 32 x 32, no longer runs 11 direct convolutions (0.46 s an image). 512² C1 is 3.97 s an image against 4.40 s (1.11x); 1024² is unchanged (same pixels).
- MoE expert products at prefill on MLX affine-split weights run a pipelined grouped tile kernel on the GB10 (slice Q35PF), bit-identical to the old tiles: Qwen3.6-35B-A3B MLX 8K prefill 1.336x faster. The BF16-decode + cuBLAS path for GGML NVFP4 prefill products (slice Q35-DQ, re-gated on main's own spread against the BF16 truth) is on for the GB10: Qwen3.5-4B NVFP4 GGUF 8K prefill 1.327x faster, 1.048 of llama-server.
- At prefill, MoE gate and up expert products of MLX affine-split weights and their SwiGLU run as one fused kernel on the GB10 (slice Q35FUSE), bit-identical to the separate products and GLU: Qwen3.6-35B-A3B MLX 8K prefill 1.07x faster.
- Qwen-Image-2.1 image generation batches (slice IMGB): concurrent image requests to the model and one request's `n` images denoise together in waves of one size and step count (each image its own prompt, seed and output; prompts of different lengths padded), bounded by the node's memory, where they ran one image at a time; a wave runs only where the node's measured costs show it at least 1.05× faster than one image at a time (on the GB10 today: 1024² single-prompt waves). 512² images decode with the tiled convolution on the GB10 (2.1× faster end to end). The fused query-norm attention reads an F32 norm weight over the images axis too.
- GLM-4.7-Flash prompt chunks on GB10 (slice GLM32K): `attention.mla`'s absorbed form reads the query's nope columns and the attention output through their strides instead of copying them (llama.cpp's deepseek2 graph; same values, copies 1,538 -> 240 ms a 32K prefill), and 4,096-row chunks reading 8,192-32,768 cells take the expanded form, whose byte budget is now 1.5x the absorbed form's (whole-process peak within 1.01x). 32K prefill 1.64-1.68x and 8K 1.39-1.41x on MXFP4_MOE, Q4_K_M and Q8_0 (MXFP4_MOE 32K 1.491x llama.cpp v0.6.0, was 0.892x); decode and C1/C2/C4 unchanged; Mistral Small 4 1.02x.
- The MLX affine MoE's grouped warp-per-row expert kernel is admitted again on the GB10 at K 2,048 up to 4 tokens (slice Q35-C9b, `GroupedVectorRows`): it passes a quality re-gate whose bound is main's own spread across prefill geometries and repeats on fresh rows (Qwen3.6-35B-A3B MLX 4-bit, twelve documents); 35B C1/C2/C4 decode 1.329/1.204/1.156x main (82.1/111.0/151.3 tok/s, 3 rounds, ranges disjoint), 8K prefill unchanged.
- GGML NVFP4 decode at 4 tokens (slice Q35-C9): `Nvfp4GgmlBlocks` decodes E2M1 with the hardware pair conversion (bit-identical) and takes the 4-output-row vector products. Qwen3.5-4B NVFP4 GGUF C4 1.183x main (1.037x llama-server).
- Qwen3.6-35B-A3B MLX, Qwen3.8-27B MLX, gpt-oss-120b, Cloudflare clef and clef-flash and Llama 4 Scout NVFP4 re-imported with their norm scales, router biases and GDN `ssm_dt.bias`/`ssm_norm` widened to F32 at import (slice NORMW-6, same stable IDs, new content digests): logits byte-identical to the earlier imports, 8K prefill and C1/C2/C4 0.997-1.016x.
- Qwen-Image-2.1's text encoder and DiT are imported with their norm scales widened to F32 (slice NORMW-4/5, RE-088; same stable IDs, pixels bit-identical at the frozen pin), and `llmp.image.qk_attention` reads an F32 or BF16 query norm weight, so the widened DiT keeps its fused attention (a BF16-only operand had made it 1.13x slower; now 0.97x the old artifacts' time).
- On GB10, MLA's absorbed flash-attention kernel at GLM-4.7-Flash's head group (D576/512, `ncols2 == 4`) launches whole tiles instead of stream-K on prompt chunks that hide at least 1/8 of their causal rectangle, so hidden tiles cost nothing (GGML patch 0026, slice GLM-MX); other kernels keep stream-K where whole tiles did not measure a win. MXFP4 split k_b/v_b now decode to F16 (`llmp.kv_decode.f16`), so GLM-4.7-Flash MXFP4_MOE prompt chunks take `attention.mla`'s expanded form in its measured bands: 8K prefill 1.275x (1.049x llama.cpp v0.6.0), 32K 1.035x.
- A media row's history key now belongs to the span's full identity, not a 31-bit hash alone (slice MEDIA-P4N2, N2): `MediaKeyRegistry` rehashes a first-row key already held by another digest-and-row-count identity, so a key collision cannot reuse a prefix inside a span, and `RunPrefill`'s start-inside-a-span refusal is now a check on an unreachable state. Keys changed (the row count is part of the identity); Gemma 4's per-layer media token is read from the checkpoint's pad token (GGUF `tokenizer.ggml.padding_token_id`, HF `text_config.pad_token_id`; 0 where undeclared) instead of a mapping constant; a negative id or one past the per-layer table refuses (P4b).
- On the RTX 3080 Ti (sm_86) Gated DeltaNet prefill folds the convolution into the chunked recurrence (`gdn_chunk`, F32 rows) and fuses the alpha/beta products and gates (`gdn_gate_products`, F16 weights) from 2,048 rows, where their screens won (slice GDN86: 1.06-1.07x and 1.38-2.54x at the operator); the gated-norm fusion and BF16 rows stay unfused there (0.88-0.99x). GB10 policy unchanged.
- The importer widens head-permuted per-channel vectors (up to 8,192 elements) to F32 exactly, once at import (slice NORMW-3, RE-088): Qwen3.8-27B NVFP4 re-imported with its 48 GDN `ssm_dt.bias` F32 (same stable ID, new content digest), logits byte-identical, 8K prefill and C1/C2/C4 0.995-1.001x.
- Llama 3.3 70B NVFP4, AWQ, GPTQ and compressed-tensors re-imported with their 161 norm scales widened to F32 at import (slice NORMW-2, same stable IDs, new content digests): logits byte-identical to the earlier imports, NVFP4 and AWQ 8K prefill and C1/C2/C4 0.997-1.005x.
- Qwen3.8-27B NVFP4 and FP8 re-imported with the GDN `ssm_norm` (and, for FP8, `ssm_dt.bias`) widened to F32 at import (slice NORMW-Q27, same stable IDs, new content digests): logits byte-identical to the earlier imports, 8K prefill and C1/C2/C4 within run-to-run range.
- Ornith 1.5 35B-A3B NVFP4 re-imported with the ModelOpt FP8 projections declared W8A8 and F32 norm scales (slice NV4P-ORN): 8K prefill 1.39x the earlier import (7,019 tok/s on `spark-b`, within D-085 of vLLM's 7,507), decode cells unchanged; against the BF16 truth the W8A8 import is farther (PPL +3.26% against +1.65%) but inside the F2q bounds, and `fp8_activation_encoding = "bf16"` restores W8A16.
- The importer widens norm scales and the other small per-channel parameters a component reads as F32 only (`WeightRole::f32_read`: attention, FFN, MoE, GDN, MLA, MQA, QSA, KDA, Mamba2, HC, PLE, per-layer and drafter norms, biases and decays) from a plain BF16/F16 copy to F32 once at import, exactly, instead of converting them every step (slice NV4P-GLIM): 209 fewer launches a Muse Glimmer 30B decode step. Re-imported artifacts change content digest, not ID; existing artifacts still load. Muse Glimmer 30B NVFP4 is re-imported with its ModelOpt FP8 layers on W8A8 (D-130 amendment): 8K prefill 1.30x, decode unchanged, quality within its vLLM bounds (`src/components/component.h`, `src/import/parameter_folds.cc`, `docs/experiments/m35-nv4p-glim/`).
- D256 prompt attention on the FA2 kernel (Qwen3.8-27B, Gemma 4's local layers, GLM's MLA form) takes a 64 x 32 tile with Q in registers, two blocks a multiprocessor, wherever the grid holds more 64-row tiles than the device has multiprocessors, and finds each query tile's visible key tiles by warp ballot (slice XM2d; same arithmetic): the attention is 1.03-1.37x faster on GB10 and 1.04-1.21x on sm_86 (Gemma's sliding-window layers 1.2-1.37x). Smaller grids and other head sizes keep the previous kernels unchanged. End-to-end 8K prefill moves 1.001-1.003x (Gemma 4 26B-A4B, Qwen3.8-27B, Gemma 4 31B).
- Declared W4A4 NVFP4 dense products run in the decode module on the GB10 over the rows where CUTLASS's GEMM did (Nvfp4GemmMinRows), except at an input row of 16,384 or more from 256 rows, where the CUTLASS GEMM stays (`llmp.decode.fp4_gemm`, plus `fp4_gemm_add` from 512 rows (1.13-1.43x the GEMM and `ggml.add`; the GLU form `fp4_glu_gemm` is built but not selected, 0.87-0.99x from 256 rows) and one input quantization shared by sibling products, `shared_fp4_inputs`; slice NV4P): the same CUTLASS configuration and quantization as `llmp.nvfp4.gemm.cutlass`, bit for bit (Llama 3.3 70B NVFP4 logits are byte-identical to the previous build). ModelOpt per-tensor FP8 modules with a static `input_scale` (the attention and GDN linears of NVIDIA's mixed-precision NVFP4 checkpoints, e.g. Qwen3.8-27B NVFP4) now declare W8A8 at import and run FP8P's block-FP8 GEMM (input quantized dynamically per row and 128-value group); re-import them (artifact format: the module's `fp8_inputs`). Qwen3.8-27B NVFP4 8K prefill 2.08x main (1,793-1,808 against 864-867 tok/s, about 0.55 of vLLM), Llama 3.3 70B NVFP4 1.047x; decode unchanged. The alias's `fp8_activation_encoding = "bf16"` keeps W8A16 ([report](docs/experiments/m35-nv4p/README.md); D-130 amendment, accepted by the owner 2026-11-20).
- Gated DeltaNet prefill on GB10 (`attention.gdn`: Qwen3.5/3.6/3.8, Ornith, Flash Next) computes its gated output norm inside the chunked recurrence from 1,024 rows, where one request is alone in the wave and no quantized-activation prepare reads the norm (slice GDNP3; planner fusion `gdn_chunk_gate`, `llmp.gdn.chunk` with a gate), and on F16-weight checkpoints (EXL3) its alpha/beta products and gates as one kernel (`gdn_gate_products`, `llmp.gdn.gate_products`; BF16-weight checkpoints keep the separate products pending a quality gate): Qwen3.8-27B 8K prefill 1.013x (FP8) and 1.016x (EXL3 4.0), decode unchanged; results are within rounding of the unfused ones, not bit for bit, and a request's rounding depends on its wave's row count (reproducible at a fixed composition).
- Gated DeltaNet prefill on GB10 (`attention.gdn`: Qwen3.5/3.6/3.8, Ornith, Flash Next; every format) computes its causal convolution, SiLU and q/k L2 norms inside the chunked recurrence's loads and reads key-grouped heads in place (slice GDNP2; planner fusion `gdn_chunk`, `llmp.gdn.chunk`), so the convolution's output and the repeated heads are no longer written: Qwen3.8-27B 8K prefill 1.088x (FP8) and 1.050x (EXL3 4.0), bit for bit the same results; decode is unchanged.
- EXL3 decode on the GB10 picks two product plans by measured rules (slice X3K2, `src/kernels/exl3/packed_tuning.cc`): at 2-3 bpw the packed GEMM takes the wider 16x16x512 tile where it ties 16x32x256 (ExLlamaV3's own pick), and upstream's GEMV is declined where it measured slower than the GEMM (its narrow configuration past one co-resident wave, its 2 bpw wide configuration). Qwen3.8-27B EXL3 3.0 bpw decodes 1.02-1.03x faster at C1/C2/C4 and 8K (C4 0.914 of ExLlamaV3), Gemma 4 31B EXL3 2.0 bpw 1.11-1.15x faster (ExLlamaV3's rate); 4 bpw models are unchanged.
- Prompt attention on the FA2 kernel classifies each distinct mask once a step and shares the classes with every layer on that mask, instead of once a layer (slice XM2c; a step-scoped buffer in the executor; output unchanged bit for bit): a step's attention is 1.02-1.40x faster on GB10 (sliding window 128 1.4x, Gemma's local layers 1.1x). End-to-end prefill gains are about 1% or less. `LLMP_DIAGNOSTIC_STEP_SCOPED=off|on` is the matched-A/B arm.
- The block-FP8 (declared W8A8) GEMM picks its CUTLASS tile and tile swizzle by measured rules on GB10 instead of vLLM's fixed ones (slice XM5). The 64-row tile now runs up to 384 rows where the 128-row grid fills at most half the SMs, and a swizzle of 2 at 897-1,024 rows for K of at least 4,096. Results are bit-identical. Operators are 1.03-1.29x faster in those bands, Qwen3.8-27B-FP8 1,024-token prefill is 1.04x faster, and other prefill and decode cells are unchanged ([report](docs/experiments/m35-xm5/README.md)).
- Gated DeltaNet prefill (`attention.gdn`: Qwen3.5/3.6/3.8, Ornith, Flash Next; every format) runs its recurrence in 64-token chunks on tensor cores from 64 rows (slice GDNP; `llmp.gated_delta_net.chunked`): the recurrence is 1.7-2.0x faster on GB10, Qwen3.8-27B 8K prefill 1.015x (FP8) and 1.009x (EXL3 4.0); decode is unchanged and the recurrent state stays F32. Every product operand enters as a BF16 pair (hi + lo) and v in F32, so the result is within about 6e-11 NMSE of the FP64 recurrence and quality matches the F32 token recurrence's.
- Block-FP8 (declared W8A8) sibling products of one input (q|k|v, GDN qkv|z) quantize that input once instead of once per product (slice XM1; `llmp.decode.prepare_fp8_rows`, `llmp.decode.prepared_fp8_gemm`, planner pattern `shared_fp8_inputs`), bit-identical to the separate quantizations: the operator is 1.005-1.215x, never slower, Qwen3.8-27B-FP8 8K prefill 1.032x with decode unchanged ([report](docs/experiments/m35-xm1/README.md)).
- Declared W4A4 NVFP4 dense matrices (Llama 3.3 70B NVFP4, Llama 4 Scout's dense linears) store their block scales as scale atoms at import (slice F7f; re-import to get it): the prefill GEMM reads them as stored, decode reads them through a staged kernel whose block takes a 128-byte line of every atom, and every NVFP4 decode template decodes E2M1 pairs with one hardware conversion on Blackwell. Bits are identical to the split import; decode is 1.01-1.03x at one and two requests and 1.04-1.19x at four (Llama 3.3 70B, Scout, Qwen3.8 27B NVFP4), and the verify-plan rows of a speculative step (3-16 rows) take a staged form 1.0-3.0x the split vector ([report](docs/experiments/m35-f7f-llama4-nvfp4-atoms/README.md)).
- EXL3 MoE prefill on the MCG codebook (Gemma 4 26B-A4B EXL3) runs the experts routed more than 256 rows of a prompt step through a heavy-expert tier, as ExLlamaV3 does: each such expert's weights are reconstructed to F16 and multiplied with all its rows by a grouped GEMM, while the others stay on the fused MoE kernel (slice D2f-2e). Prefill is 1.16-1.27x faster from 2,048 tokens and 1.04-1.05x at 512 (4.10 and 2.54 bpw), decode unchanged, quality inside the existing bounds, about 0.25 GiB more peak memory. Mistral Small 4 EXL3 (mul1) measured no gain and keeps the fused kernel.
- The importer splits a merged MLA `kv_b` (Hugging Face `kv_b_proj`: Mistral Small 4's transformers-form and EXL3 checkpoints) into the `k_b` (each head's K block transposed) and `v_b` roles that GGUF checkpoints store, a lossless move of elements recorded as the `mla.kv_b_split` fold (slice KVB; dense F16/BF16/F32 matrices only, a quantized `kv_b` stays merged). The absorbed MLA form reads `k_b` as stored instead of rebuilding its transpose in every decode step (about 20 µs a layer, 0.72 ms a step on Mistral Small 4): decode of EXL3 2.03 after 1,024 tokens is 1.02-1.03x at C1/C2/C4 and prefill of 7,680 tokens 1.056x, solo greedy tokens identical ([report](docs/experiments/m35-kvb/README.md)). Artifacts of such checkpoints imported before need a re-import.
- Affine 4-bit decode products (AWQ, GPTQ, act-order GPTQ, MLX) at 5 to 8 rows run 32 output rows a warp where K is at least 28,672 on GB10 (exact; slice XM8b), and, on GB10, the prepared-input threshold of the groups-1 forms is measured at every row count 1-8: Llama 3.3 70B AWQ and GPTQ 8-stream decode is 1.14x faster (34.9 to 39.8 and 34.6 to 39.4 tok/s), 1-4 streams unchanged.
- Gemma 4 prefills in 4,096-row chunks (the engine's default) outside its qualified envelopes (context above 8,192 or more than four owners), where it took the retired scalar runner's 128 rows (slice D2f-2d): Gemma 4 26B-A4B EXL3 prefill is 1.28-1.66x faster at 512 to 32,768 tokens and within 0.95x of ExLlamaV3 or better in every cell; a model whose recipe names no chunk takes the engine default. Joined prompt steps stay within the backend's expert-map bound (25,344 rows on a GB10), so eight owners' wide chunks split instead of refusing the server's start. Gemma 2 and 3 keep 128 rows.
- EXL3 MoE decode (Mistral Small 4 EXL3, Gemma 4 26B-A4B EXL3) replays whole decode steps as CUDA graphs, because the fused decode MoE is now capturable (slice D2f-2c): decode is 1.04-1.09x faster (C1/C2/C4, and C1 at 8,192 tokens) and 0.95-1.04x of ExLlamaV3 v1.6.6.
- Q4_K and Q5_K routed-expert products at 2 to 8 tokens run on `llmp.vecq.experts` instead of GGML's per-pair MMVQ where measured faster (slice XM7): Mistral Small 4 UD-Q4_K_XL decode is 1.06x, 1.12x and 1.22x faster at 2, 4 and 8 concurrent streams, MXFP4_MOE 1.02-1.07x and Ornith 1.02-1.04x, quality-gated against llama.cpp; one token is unchanged, and Gemma 4 26B keeps MMVQ by a new measured per-shape rank for routed products.
- The FA2 prefill attention is 7-12% faster on GB10 (FA2's fast-math build, unmasked steps for open tiles, causal and window edges masked by arithmetic) and up to 2x on sliding windows; it now also takes D128 by 3, Llama 3.3 70B's and Qwen3 MoE's D128 grouped attention at 4,096-row chunks on GB10, D64 by 8 from 128-row chunks (was 256), D64 by 16 and D256 by 3/4 where measured; Llama 3.3 70B NVFP4 8K prefill 1.03x, other families within 1% (slice XM2b).
- Prompt attention runs a port of FlashAttention-2's forward kernel (vLLM's build; `llmp.flash_attn_ext.fa2`) where it measured faster than GGML's kernels on GB10 and sm_86 (slice XM2): one query head per KV head at D64-D256 (MLA's expanded form, Phi-3.5, GLM-4.7-Flash; 4-6.5x the attention on GB10), D256 grouped (Qwen3.8-27B, Gemma's local layers; 1.45-4.5x), D96/D128 at ratios GGML has no grouped tile for, and gpt-oss's D64 over 8 from 1,024 rows (1.10-1.24x on GB10). Masks of any pattern are classified per tile pair, so sliding windows skip what they hide. Grouped MMA attention also takes prompt chunks of 1,024 rows or more that are not a multiple of 64 (before: the decomposed form). `LLMP_DIAGNOSTIC_FA2_PREFILL=off|measured|on` is the matched-A/B arm.
- Sampled decode and `logprobs` steps spend less time after the vocabulary product (slice XM6): on compute capability 9.0 and later (the GB10) the device sampler splits each row over a thread-block cluster of 8, 4 or 2 blocks (0.16 ms instead of 0.69 ms a row at 248,320 logits, temperature 0.7, top-p 0.95), drawing the same tokens, ranks and top logprobs as before; a logprob's last bits may now depend on how many rows share the step. The device argmax reads rows with 1,024 threads and vector loads (9-16 µs instead of 60-129 µs a step, same answer).
- Plan lowering is cheaper (slice XM3b): GGML's dense-pair partner search uses an index built once per schedule instead of scanning every later step, pattern rounds visit only the nodes their anchor operations name, and an empty final rewrite round is not rebuilt; Llama 3.2 1B speculative plans build 1.65x faster (6.9 to 4.2 ms), with identical plans. EXL3 decode of dense GEMM, GEMV and bias calls now records CUDA graphs instead of launching kernel by kernel: Qwen2.5 0.5B EXL3 decodes 1.09x (C1) and 1.06x (C2) faster, Qwen3.8-27B EXL3 1.01-1.02x; routed MoE EXL3 (Mistral Small 4) is unchanged ([report](docs/experiments/m35-xm3b/README.md)).
- Block-FP8 prefill (declared W8A8, GB10, from 1,024 rows) folds the GLU into the input quantization and the residual add into CUTLASS's epilogue (slice XM4; `llmp.decode.fp8_glu_gemm`, `llmp.decode.fp8_gemm_add`, planner patterns `glu_product` and `product_add`), bit-equal to the separate operations: Qwen3.8-27B-FP8 8K prefill 1,488 -> 1,644 tok/s (1.105x), decode unchanged.
- Flash attention at one query head per KV head (MLA's expanded form, K 128 / V 128 and 256) runs on the MMA kernel at prompt chunks whose last 64-row tile is partial, with 32-row tiles, instead of cuBLAS and `soft_max` (slice MLA-MHA2). Mistral Small 4 prompts of 3,144 tokens prefill about 2x faster on GB10; GLM-4.7-Flash and Mistral 768-token prompts join the expanded MLA prefill table (GLM 1.08-1.17x at 512-2,048 and 4,096 tokens), GLM after a quality re-gate against an FP32 forward of its own weights ([report](docs/experiments/m35-mla-mha2/README.md)).
- MLA attention (`attention.mla`) prefills long enough prompt chunks in the expanded multi-head form (the read cells' latents through kv_b into per-head K and V, then multi-head attention, as vLLM and ExLlamaV3 do) where a measured table says it wins on the device (slice MLA-MHA; `components/mla.cc` `kExpandedPrefill`, planner option `mla_expanded_prefill`); decode keeps the absorbed form. On GB10, Mistral Small 4 prefill of 1,024 to 7,680 tokens is 1.08-1.14x faster (MXFP4 GGUF against main; EXL3 2.03 gains the same against the absorbed form); The expanded form's memory is bounded by the absorbed form's, and `LLMP_DIAGNOSTIC_MLA_PREFILL=absorbed|measured|expanded` forces either form for a matched A/B ([report](docs/experiments/m35-mla-mha/README.md)).
- Block-FP8 checkpoints whose config declares dynamic FP8 activations (HF FineGrainedFP8, `activation_scheme: dynamic`) record that at import as the `fp8_scaled` format's `fp8_inputs`, and on GB10 their prefill products from 32 rows quantize the input per row and 128-value group to E4M3 and run CUTLASS's SM120 blockwise FP8 GEMM, the checkpoint's own W8A8 arithmetic as vLLM runs it (slice FP8P, `llmp.decode.fp8_gemm.fp8_scaled.split`; D-130 amendment). Qwen3.8-27B-FP8 8K prefill 4.86x faster (1,494 against 307.5 tok/s; 0.68 of vLLM), decode unchanged, quality within vLLM's own spread. Re-import such checkpoints to get it (the artifact changes); decode, sm_86 and older artifacts keep W8A16, and `[models.NAME] fp8_activation_encoding = "bf16"` keeps W8A16 for one alias, `"fp8"` or unset being the default the owner chose 2026-11-18 ([report](docs/experiments/m35-fp8p/README.md)).
- Gated DeltaNet decode of several requests (Qwen3.5/3.6-style and Qwen3.8 Flash Next layers) runs each layer's convolution and recurrence once for all requests (one row each, two or more requests; slice Q35-C5: `llmp.gdn.owners_conv`, `llmp.gdn.owners_step`, planner pattern `gdn_owners`), each request's results bit for bit its own per-request kernels'; a verify keeps the per-request forms. Decode attention of 2 to 4 requests at head size 256 with a GQA ratio above 4 and not a multiple of 8 (Qwen3.8-27B's 24 over 4, scaled scores) joins into one owner-attention node up to 4,096 cells on the grouped tile.
- Act-order GPTQ and compressed-tensors imports store equal input orders once (slices F11-3b, F11-4): act-order weights of one layer whose `g_idx` give the same order at one format (Llama 3.3 70B's gate and up) keep one `input_order` resource, the other weight's part a tied alias with a `dedupe-identical` record, so the decode GLU gathers its input once and reads it as one input; the selected product's binding accepts two input operands reading one stored range exactly. Llama 3.3 70B GPTQ and compressed-tensors C4 decode +2.0% (21.28 and 21.23 tok/s), the act-order GLU at 4 rows 1.105x. Equality is proven by comparing the orders at import; re-import such checkpoints to get it (older artifacts keep two gathers). See docs/artifact-format.md ("Shared input orders").
- EXL3 MoE prefill (9 tokens and up, GB10) runs ExLlamaV3's fused MoE kernel over the experts' trellis instead of reconstructing every expert (slice F8b, patch 0011): Mistral Small 4 EXL3 prefill 2.6-9x and Gemma 4 26B-A4B EXL3 1.2-7.5x faster at fixed chunks, Mistral Small 4 EXL3 2.03 at depth 7,680 1.86x (1,566 against 842 tok/s), decode unchanged (`docs/experiments/m35-f8b-exl3-speed/`).
- The portability boundary check runs as the `smoke.boundaries` test in every slice's shared set (slice BoundaryFix); 88 accumulated problems are fixed: the engine and neutral graph ask `format::IsTrellisTiles` and `format::IsBlockStructs` instead of naming layouts, the device sampler's Philox constants are named, and measured thresholds and bit patterns have table entries with their source in `tools/llmp_boundaries.py`.
- `spark-job` keeps the Sparks busier (slice SchedFill; owner, 2026-11-17) (`tools/spark-job`, `tools/tests/test_spark_job.py`, `docs/workflow-reference.md`): a `--shared` or `--gpu-functional` job whose `--timeout` is too long to backfill ahead of a waiting `--gpu` job is backfilled by its expected length (the longest of its kind's last five runs × 1.5 + 2 min, from a history every supervisor now appends to), with a deadline 10 minutes past the exclusive job's latest start (`$LLMP_JOBS_BACKFILL_OVERRUN`) at which it is stopped if that job still waits; a job waiting for memory no longer holds the backfills behind it; up to 6 shared jobs run at once (`$LLMP_JOBS_SHARED`) while their expected cores fit twice the host's (an unmeasured build counts every core, so two of them still fill a Spark); supervisors record CPU seconds and the host's peak memory and cores; `spark-job report` shows utilization (idle while work waited, lengths against `--timeout`, waits, exclusive time on builds and `models` steps, functional reservations against measured peaks); `start --gpu` warns of build, staging or import steps.
- GPU code in every binary is now compressed (`nvcc --compress-mode size`, D-140): llmp-runtime is 32% smaller with no measured effect on speed, model swaps or startup.
- Batched decode attention over owner roots (several requests a launch) reads only each request's visible KV range (slice D2f-1e): a pre-pass finds the first and last live 64-cell batch of every request's mask, so a sliding window's hidden head and the padded tail are neither read nor scored. Gemma 4 31B EXL3 decode after 1,024 tokens: C2 27.0-27.1 to 27.4-27.5 tok/s, C4 47.3-47.4 to 48.7-49.0 (0.92-0.93 of ExLlamaV3 at both, from 0.89-0.91); outputs unchanged.
- Sliding-window KV rings are sized by their window plus a 1,024-row slack (or an image's rows), not by the prefill chunk (slice RingW): a chunk wider than that attends in sub-segments, so decode no longer slows as `prefill_chunk` grows. At chunk 4,096 and 8K depth, Gemma 4 26B-A4B EXL3 decodes 1.14x and Gemma 3 4B 1.11x faster than before, prefill is unchanged and ring memory is smaller. Gemma 4 E2B/E4B KV-shared rings keep window + chunk (`src/model/state_contract.cc`, `src/components/{attention,step}.cc`, `src/kernels/ggml/lower.cc`, `src/runtime/llm_prompt.cc`).
- NVFP4 routed experts with few experts per wave (top-1 of 16 at 4 requests) read each shared expert's weights once in batched decode (slice F7e; Llama 4 Scout NVFP4 C4 1.05-1.07x, docs/experiments/m35-f7e-llama4-nvfp4-small-m).
- Batched decode of checkpoint-declared W4A4 (ModelOpt NVFP4) models is faster: the dense W4A4 GEMM runs from 4 rows on outputs of 5,120 or more (was 5), and at head size 128 a decode step whose GQA ratio is 4 to 7 (the measured ratios) keeps each request's own attention instead of the joined group-one tile (slice F7d; Llama 4 Scout NVFP4 C4 1.16-1.19x, docs/experiments/m35-f7d-llama4-nvfp4-batched).
- Batched decode of NVFP4 and block-scaled FP8 weights is faster at two and four concurrent requests on the GB10 (slice Q35-C4): the decode module's vector products compute several output rows per warp from one read of the inputs, with each row's result unchanged bit for bit; Qwen3.8-27B C4 decode rises 34% (NVFP4) and 12% (FP8).
- Tensor-core decode products over affine weights (AWQ, GPTQ, compressed-tensors, MLX; act-order included) split each tile group's K over a thread-block cluster of 2 or 4 blocks on sm_90 and later where the shape leaves a partial last wave, adding the blocks' sums in a fixed order through distributed shared memory (slice F11-3) (`src/kernels/decode/decode_affine.cu`): Llama 3.3 70B C4 aggregate decode goes from 20.36 to 21.34 tok/s (AWQ), 19.87 to 20.78 (GPTQ) and 19.92 to 20.83 (compressed-tensors), 0.92 to 0.94 of vLLM; every decode cell gains 1% to 5%.
- Artifact IDs are stable (slice StableID, D-138; owner, 2026-11-17): an artifact's or composition's ID is the digest of its identity (architecture, container, expert count, layout profile, mapping, import options, variant tag and weight-file hashes; a composition's architecture and component IDs), no longer of its whole manifest, so a re-import after an importer change keeps the ID and `llmp import` replaces the earlier content in place with one atomic exchange (a runtime holding the old one keeps reading it; the next import removes it). The manifest digest stays as the content digest, recorded in `content.sha256` and checked on every open. `llmp import --variant TAG` tags an import A/B so both sides coexist. Existing stores convert in place with `llmp store reseal --store DIR --map OUT.json [--dry-run]` (hard links, no re-import; draft-head drafters and anything unprovable are listed for re-import), and `tools/reseal-apply-map` updates v1 ID tables from its map.
- Test and benchmark executables link without debug sections (slice TestLink, D-139), which cuts a spark-native build tree by a half; `-DLLMP_TEST_LINK_DEBUG=compress` or `full` restores DWARF for debugging a test. Product binaries are unchanged.
- Artifacts are self-contained (slice SelfArt, owner, 2026-11-16): import also keeps `added_tokens.json`, `preprocessor_config.json`, `processor_config.json` and `video_preprocessor_config.json` (new imports of checkpoints that have them get new IDs); the `[models.<name>]` `tokenizer` and `chat_template` keys are overrides of the artifact's own, no longer a fallback; an artifact keeping no tokenizer is refused at startup naming the re-import. The Qwen3.8 ModelOpt and MLX targets are re-imported (`64c47e5e…`, `a1cfd64e…`): they take the checkpoint's sampling defaults (temperature 1, top_p 0.95, top_k 20) and report the checkpoint's own model type (`qwen3_8_flash_next`, `qwen4_exp`) as their architecture. Reference harnesses stage sources on demand (`tools/require-staged`) (`src/import/readers/safetensors.cc`, `src/runtime/model_settings.cc`).
- Batched decode steps spend less host time between them (slice StepGap): a step's plan key no longer re-reads every attention layer's parameters for every request (1.15 ms a 4-request Llama 3.3 70B step), and the cohort skips a free-memory round trip when every request fits. At four requests Qwen2.5 decodes 9% faster, Llama 3.2 1B 5% and Llama 3.3 70B AWQ 1.1%.
- GGML's vector flash attention skips the cells a sliding window's mask hides from every query (slice D2f-1d, GGML patch 0025). Output is bit-identical; its attention takes 2.1x less time a Muse Glimmer 30B EXL3 decode step at 8K, and the model decodes 1.5-1.8% faster after an 8K prompt, other cells unchanged.
- EXL3 decode on the GB10 multiplies on a larger packed tile (slice D2f-1c): the generic EXL3 path picked upstream's smallest 16x16x128 tile for every product and now takes the largest 16-row tile with at least 16 column tiles (`src/kernels/exl3/packed_tuning.cc`). Decode is 1.11x faster on Muse Glimmer 30B EXL3 and 1.20-1.24x on Gemma 4 31B EXL3 at C1/C2/C4, 1.01-1.02x on Gemma 4 26B-A4B EXL3; quality is unchanged against ExLlamaV3.
- NVFP4 checkpoints that declare W4A4 per linear (a ModelOpt `input_scale`, recorded as the weight format's `fp4_inputs`) run their dense linears on a block-scaled W4A4 GEMM from 5 rows (the weight stays in NVFP4's split layout; the GEMM moves its scales into atoms per call) and their experts on the grouped W4A4 GEMM, including Llama 4's stacked gate_up, input-scaled routing and ungated shared expert (slice F7c) (`src/import/{normalize.cc,expert_relayout.cc}`, `src/kernels/ggml/{capabilities.cc,llmp_ops.cc,llmp_moe.cu,nvfp4_cutlass.cu}`, `src/kernels/decode/launch.h`): Llama 3.3 70B NVFP4 8K prefill 4.4x faster; Llama 4 Scout NVFP4 8K prefill 3.4x and C1/C2/C4 decode 1.3x to 1.4x faster than F7b (still not served). NVFP4 decode vector kernels give way to the tiles past 7 rows (N >= 5120) or 15 rows on the GB10. Declared NVFP4 artifacts, the Qwen3.8 Flash Next ModelOpt target included, need re-import.
- Qwen3-TTS speech is at upstream's speed (slice P6a-2h): the code predictor runs as one unrolled device graph a frame and draws codes 1 to 15 on the GPU, instead of 15 runs a frame with host choices. RTF 0.67 to 1.03x qwen-tts at C1, C2 and C4 on a Spark, and 1.09 to 1.59x faster than before. Same-seed sampled audio changes, because the device draws codes 1 to 15; greedy output keeps its quality. Speech stores need re-import: `llmp import ... --speech-codec`. A typed stage's compiler metadata payment is now trimmed to what its graph keeps, instead of staying pinned at its compile bound for the node's life (`src/spec/mappings/qwen3_tts_predictor.cc`, `src/components/{codec_blocks,spatial}.cc`, `src/runtime/engine_pipeline.cc`, `src/engine/execution_contract.cc`, `src/catalog/catalog.cc`).
- Batched decode attention of the dense decoders (Llama, Qwen2.5 and others that score at the model's scale) runs one owner-root node per four requests and layer instead of one launch per request, where it measured a win: the grouped D128 tensor-core tile (GQA a multiple of 8), reads up to 4,096 cells and up to 8 requests (slice AttnSeg) (`src/kernels/ggml/{fattn_owner.h,fattn_owner_common.{h,cc,cu},capabilities.cc,lower.cc,llmp_ops.{h,cc}}`): GB10 attention 2.96x to 4.02x faster at 2 to 4 requests of about 1,000 tokens; Llama 3.3 70B C4 aggregate decode +2.1% (AWQ) and +2.2% (GPTQ), C2 +0.7%, four runs an arm with disjoint ranges. Other shapes keep each request's own attention.
- Tensor-core decode products over 4-bit affine weights prepare their input once a product instead of in every block, use F16 tiles for every affine model (GPTQ, compressed-tensors and MLX included) and take act-order GLUs on tiles from 2 rows, by a device table re-measured on the GB10 and RTX 3080 Ti (slice F11-2d) (`src/kernels/decode/decode_affine.cu`, `affine_tiles.h`): Llama 3.3 70B C4 aggregate decode goes from 19.16 to 20.07 tok/s (AWQ) and from 11.90 to 19.63 (GPTQ; compressed-tensors 11.95 to 19.59), C2 from 9.24 to 10.65 (GPTQ); chunk-16 quality against the FP32 truth passes in all three formats.
- EXL3 MoE prefill groups the routed (token, expert) pairs by expert (D2f-2b): each expert's weights are reconstructed once a step and multiplied with all its rows by a grouped GEMM, from 4 routed pairs an expert on the GB10, instead of one GEMV a pair. Gemma 4 26B-A4B EXL3 prefills 2.8-3.0x faster at the default 128-row chunk (beyond 8,192 tokens of context) and up to 1,964 tokens/s at 2,048-row chunks (was about 99), at the same quality (`src/kernels/exl3/grouped_moe.{h,cu}`, `src/kernels/exl3/selected_source.{h,cc}`, `third_party/patches/exllamav3/0010-llmp-moe-prefill.patch`, `docs/experiments/m35-d2f2b-moe-prefill/`).
- EXL3 MoE decode at 1 to 8 rows runs the experts as one fused routed node (D2f-2; ExLlamaV3's `exl3_moe_coop` design): Gemma 4 26B-A4B EXL3 decodes 1.29-2.40x faster than per projection, at 0.85-0.94x of ExLlamaV3.
- Kernel-selection thresholds are per device (DevThresh): the affine tensor-core tiles, the implicit conv1d GEMM, EXL3's reconstruction crossover and GGML's MMVQ column bands each have measured tables for the GB10 (`sm_121`) and the RTX 3080 Ti (`sm_86`). A fast path runs only where it measured at least 1.05 times the established path, and a device with no table keeps the established path. The affine tiles' threshold now depends on the row count too (new `.rows` declarations; D-092 verify plans keep the row-blind threshold): on the GB10 a plain 4 MiB BF16 product takes them from 2 rows and GLUs of groups of 128 from 2 rows (at one row they keep the F32 kernel); on the 3080 Ti most products take them from 2 to 4 rows. Unmeasured affine forms (zero points at groups of 64 or 32, MLX's form at groups of 128, act-order GLUs) and devices other than `sm_121` and `sm_86` keep the F32 kernel. On both devices EXL3 weights from 896×896 to 4,096×14,336 values reconstruct from 64, 192 or 768 rows by size, fused except on the GB10's 896×896 weights to 128 rows (was 145 unfused and 1,024 fused, which other sizes keep); the conv1d GEMM takes fields up to 896 (on the 3080 Ti with 32 to 384 channels a group), and on the 3080 Ti MMVQ takes 2 to 8 columns for nine GGUF encodings ([README](docs/experiments/m35-devthresh/README.md)).
- Chunked-attention layers read only their own chunk (F7a). A chunked ring now holds two chunks (16,384 cells for Scout instead of 8,704, about 1 GiB more state per long conversation), so a chunk's cells are contiguous, and a step past the first chunk reads that chunk's positions only (`model::ChunkReadOf`, `StepContext::ReadFirst`). At head size 128, one-row decode keeps the vector attention kernel past 8,192 cells wherever the grouped tensor-core tile cannot form, which is a GQA ratio above 4 that is not a multiple of 8. Scout's 8K decode went from 12.7 to 20.1 tok/s.
- Sampled requests (temperature, top-k, top-p, min-p; no logprobs or restricting tool constraint) verify speculative drafts on the GPU (SampSpec-1): the device sampler draws every verify row at plain decode's keys and a draft is kept while it equals the draw, exact in distribution. Drafterless models with `history_rows` (Llama 3.2, Qwen2.5, Gemma 3/4 GGUF) now speculate sampled requests on history copies (Llama 3.2 1B sampled decode 1.11 to 1.26 times plain); drafter models (Qwen3.8 + MTP, DeepSeek) keep their existing sampled path. A seed's tokens are fixed at a fixed composition and peer options, as before.
- Speculation follows one generic speed policy (slice SpeedPolicy-1, AGENTS.md rule 11). A draft-verify wave, from a lone request to eight requests, and for learned drafters and history-copy drafts alike, runs only while the tokens it commits per request divided by its measured cost at that width (draft-verify wave time over plain) is at least 1.05; otherwise the wave runs plain. Lone requests and sampled waves now fall back to plain too; before, they always speculated. Wave costs are measured in service for every speculative model: at an unmeasured width the two forms alternate for 32 waves, and the result takes effect at once and is recorded for later starts. While plain is chosen at a width, two probe draft-verify waves follow every 64 plain waves to track acceptance; each probe pair that keeps plain preferred doubles the interval (to 1,024) and stretches it so probes cost at most 1% of plain's time, using each width's probe charge (a drafter's catch-up), measured from the first three probe pairs and then held; leaving speculation starts the next interval at the same 1% bound, so an estimate near the line no longer pays a catch-up every 64 waves. Each width's probe charge is recorded with the calibration (new `probe_charges` setting) and a later start begins with it, until its own first measured probe pair replaces it; so are each width's greedy average of tokens a draft-verify wave keeps and its plain wave time (new `wave_kept` and `plain_wave_ms` settings), so a calibrated start runs in the recorded better form at once instead of speculating first. Probes wait for waves whose replies can fill a verify, at shapes whose draft-verify graphs already exist (a width that has none yet probes at once); a width near the line (neither form 1.05x better) backs its probes off geometrically so they take at most 1% of plain's time, and a probe that takes speculation up returns to plain as soon as its own waves show they cannot clear 1.05x. Calibration records are written only between turns. DeepSeek V4's built-in wave-cost table is gone. History drafts now default on wherever a model's verify is qualified, and are no longer a per-family setting. The `wave_costs` setting now lists widths from 1, not 2, and existing calibration records measure again (`src/execution/{speed_policy.h,adaptive_wave_mode.h}`, `src/runtime/{llm_execution.cc,calibration.cc,model_settings.cc}`).
- The literal completions route scores `logprobs` and `prompt_logprobs` of at most 20 top scores on the GPU (T6a-3): the device sampler's record now carries the token's rank and the top (token, logit) pairs, so a prompt's rows no longer come back to the host whole (a 4,305-token `prompt_logprobs` request 3.3x faster on Qwen3.8 GGUF, 1.8x on DeepSeek V4 Flash) and asking for scores no longer moves a decode wave to host rows. More than 20 top scores stay on the host.
- `spark-job` drops the page cache before every `--gpu` job (owner, 2026-11-15; RE-057): `sudo -n /usr/local/sbin/llmp-drop-caches` (the new root helper `tools/llmp-drop-caches`: `sync`, then `drop_caches`), else a per-file `POSIX_FADV_DONTNEED` of the build tree and `~/.local/share/llmp`, with MemFree and Cached before and after in the job log. `--keep-cache` opts out; `--shared` and `--gpu-functional` jobs never drop (`tools/spark-job`, `tools/llmp-drop-caches`, `tools/tests/test_spark_job.py`, `docs/workflow.md`).
- Plain sampled decode (temperature, top-k, top-p, min-p; no logprobs, tool constraint or kept rows) draws its tokens on the GPU with the device sampler (`llmp.sample`, T6a-2), returning a 16-byte record a request instead of a row of logits, and greedy and sampled requests now share one decode step. Tokens follow the same distribution as the host sampler's (the same token for a seed in nearly every measured case, but not guaranteed), and a request sampled on the host (a peer asking for logprobs, a prompt wave) may take a different token for its seed, so a seed is reproducible only at a fixed composition and peer options; speculative sampled decode is unchanged (`src/runtime/llm_execution.cc`, `src/components/blocks.cc`, `src/kernels/ggml/lower.cc`)
- Decode products over 4-bit affine weights (AWQ, GPTQ, compressed-tensors, MLX affine; act-order included; groups of 32, 64 or a multiple of 128) at 1 to 16 rows run on tensor cores (`mma.sync`, codes staged by `cp.async`, F32 scales and accumulation, the F32 input split into F16 or BF16 parts) when a product's codes reach 64 KiB an SM, and keep the F32 vector kernel below that (slice F11-2b) (`src/kernels/decode/decode_affine.cu`): Llama 3.3 70B's 8K-prompt decode goes from 4.85 to 5.43 tok/s (AWQ) and 4.87 to 5.37 (GPTQ), and C4 aggregate decode from 9.6 to 17.3 and 9.2 to 17.0 tok/s; chunk-16 quality against the FP32 truth passes in all three formats.
- EXL3 prefill past 144 rows reconstructs the weights to F16 and multiplies with cuBLASLt (fused from 1,024 rows), as ExLlamaV3 does, instead of the packed GEMM: Muse Glimmer 30B 4.0 bpw prefill is 2.6-4.5x faster (now 1.05-1.39x of ExLlamaV3) and Qwen2.5 0.5B 4.5 bpw 512-row prefill 5.3x; unpinned cuBLASLt GEMMs cache their heuristic choice and get a 16 MiB workspace (slice D2f-1, `docs/experiments/m35-d2f1-recon-prefill/`) (`src/kernels/exl3/{selected_source.cc,recon_gemm.cc,validate.cc,linear.cc}`).
- Gemma 4 26B-A4B and 31B join concurrent requests (prompt chunks and decode steps) to the approved 262,144 tokens and twelve slots, not only within 8,192 tokens and four slots; before, each request stepped alone there (slice J3, `docs/experiments/m35-j3-gemma4-wide/`) (`src/spec/mappings/gemma4.cc`, `tests/unit/gemma4_serving_gpu_test.cc`).
- gpt-oss-120b's batched decode runs its attention with sinks on the shared owner-root tensor-core kernel (`llmp.flash_attn.owner_roots.mma_common`) instead of one vector-kernel attention per request: C2 decode 6.0% and C4 3.3% faster on the GB10, the greedy rule holding at C2/C4 (slice F4a). `fused.owner_attention` takes the sinks as an optional last source (`ir::kMaxSources` 11), GGML patch 0023 raises `GGML_MAX_SRC` to 12, and D64 decode uses 8-head tiles where 8 divides the GQA ratio. Sinks on prompt rows are refused (`src/kernels/ggml/{fattn_owner_common.cc,fattn_owner_common.cu,capabilities.cc,lower.cc}`, `src/planner/pattern.cc`, `third_party/patches/ggml/0023-llmp-max-src-12.patch`; `docs/experiments/m35-f4a-owner-sinks/`).
- Drafterless history drafts (`history_rows`) now search the whole context through a per-conversation n-gram index (`execution::HistoryIndex`, rebuilt from history after any replacement) instead of the last 4,096 tokens, so matches reach earlier turns of long agent sessions: 1.21x (Llama 3.2 1B) and 1.18x (Gemma 3) more tokens a verify step on recorded agent transcripts. Greedy drafterless verifies in a multi-request wave are padded with filler rows so verify plans repeat; no gate cell is more than 1.10x slower than before (slice HDraft-b, `docs/experiments/m35-hdraft-b/`) (`src/execution/history_drafts.{h,cc}`, `src/engine/decoding.{h,cc}`, `src/runtime/llm*.cc`).
- Flash attention at 3 or 4 query heads a KV head now runs upstream's 4-head tensor-core tiles (GGML's `ncols2 4` instances at D64/D128/D256/D512) instead of decomposing (D512) or running the vector kernel at every row count (D256): Gemma 4 E4B's 32K prefill is 2.35 times and 32K decode 2.83 times faster, Llama 3.2 1B's prefill 15% faster, Qwen3.5/Clef-Flash D256 prefill attention about 13 times faster; one-row D256 decode keeps the vector kernel on Ada and later. Outputs of E4B, Llama 3.2 1B, Clef-Flash and the Qwen3.8-27B DFlash2 drafter change; each passes its gate against llama.cpp or upstream (slice K2+I2D256, `docs/experiments/m35-k2-group4-attention/`) (`src/kernels/ggml/{fattn_mma_group4.cu,fattn_mma.{h,cu},fattn_mma_common.cu,validate_ext.cc,capabilities.cc,lower.cc}`).
- Prefill over affine weights (AWQ, GPTQ, compressed-tensors, MLX affine; act-order included) runs as decoded F16/BF16 weight slices and cuBLAS GEMMs with F32 accumulation from 512 rows, on the step program's cuBLAS handle (slice F11-2a) (`src/kernels/decode/products.cc`, `dequant_gemm.cc`, `implementations.cc`, `selected_products.cc`, `src/kernels/common/selected_operation.h`): Llama 3.3 70B's 8K prefill goes from 163 to 404 tok/s (AWQ) and 157 to 402 (GPTQ), past vLLM; decode is unchanged. Models whose config `dtype`/`torch_dtype` is float16 record `f16_activations` on their affine tensors at import, and their affine tiles and GEMMs round to F16 instead of BF16, which makes Llama 3.3 AWQ pass its FP32-truth quality gate. AWQ's artifact ID moves; formats without the flag keep their identities.
- A typed pipeline stage (an encoder tower or decision/image stage built as a pipeline) now takes its device's accepted numerical grants; before, it joined none (a bug fix, `component_build_pipeline.cc`), and evidence can name `NumericalPipeline::kEncoder` for a tower compiled alone. The vision report gains `decode_ns`, `resize_ns` and `tower_ns` (`VisionLlm::media_times`), so an image's host decode, resize and tower time are measured. Encoder-tower flash attention with F16 K/V (the planner's `f16_attention_operands`, head-72 kernel instances, maskless `ggml.flash_attn_ext.mma_common`) is built but measured, not adopted: it is 2.3 to 3.3 times faster on the GB10 but fails the Gemma 4 31B and Clef BF16 quality gates, so no evidence grants it and towers and the 2,304-cell image cap are unchanged (slice VEncFA, `docs/experiments/m35-vencfa/`) (`src/runtime/{engine_vision.{h,cc},engine_pipeline.{h,cc},component_build_pipeline.cc,component_build_vision.cc,component_admission.{h,cc},numerical_evidence.h}`, `src/planner/pattern.{h,cc}`, `src/kernels/ggml/`).
- The runtime's final serving report (`report_json`) adds graph-capture totals (seconds, instantiation, device bytes, recordings, drops, refusals) and a per-stage, per-phase breakdown of plans, graphs, captures and capture time (slices S1b-2m and S1b-3; `docs/experiments/m35-s1b3-dspark-depth-budget`).
- Speculative decoding keeps a per-conversation draft schedule and acceptance profile (it replaces the per-slot adaptive depth and travels with spills, kept records and turn checkpoints), and reads drafter confidences as a typed range; a short or out-of-range confidence output now refuses that draft run. Qwen3.8 MTP lone-request decode is 8.8% faster; DeepSeek V4 DSpark and Qwen3.8 C2/C4 are unchanged within 0.5% (slice S1b-1) (`src/execution/draft_schedule.{h,cc}`, `src/runtime/llm_execution.cc`, `src/engine/step_transaction.cc`; docs/experiments/m35-s1b-acceptance-profile/).
- Flash attention's tensor-core kernels now sum P·V in F32, as every attention node asks (`Accumulate::kF32`; GGML patch 0022, D-134, RE-068). They previously accumulated and rescaled in F16, which departs from an F32 forward beyond its own spread from 64K context on (gpt-oss-120b, Gemma 4 E2B and 26B-A4B). Thin tiles at head size 256 and up, a split of DV across warps at D512 decode and an F32 combine keep 32K prefill and decode within 3.0% of the F16 kernels on eight families (slices G4/G4b). Outputs of every model whose attention takes these kernels change; the moved frozen pins pass llama.cpp/ExLlamaV3 before re-recording (`third_party/patches/ggml/0022-llmp-fattn-f32-vkq.patch`, `src/kernels/ggml/{fattn_mma_q16.cuh,fattn_mma_shape_body.cuh,fattn_owner.cu,fattn_owner_common.cu}`, `tests/unit/data/v1_frozen/`; `docs/experiments/m35-g4-fa-accumulation/`). `LLMP_FATTN_VKQ_F32=0` rebuilds the F16 kernels as a diagnostic.
- `spark-job` backfills behind a head waiting for a slot or memory (`tools/spark-job`, `tools/tests/test_spark_job.py`, `docs/workflow-reference.md`): a later `--shared` or `--gpu-functional` job that fits the free slot and memory is admitted ahead of waiting `--shared`/`--gpu-functional` jobs when, by the jobs' `--timeout` bounds, it delays none of them (it ends before the head's modelled start, or takes nothing the head needs then); never past or beside an exclusive job, and nothing is backfilled when a bound is missing. A functional job waiting for memory no longer holds a free slot idle for hours (spark, 2026-11-15). `status` and `busy` mark backfilled jobs.
- `spark-job` backfills (slice tools4) (`tools/spark-job`, `tools/tests/test_spark_job.py`, `docs/workflow.md`): while an exclusive job at the head of the queue waits only for running jobs that all have a `--timeout`, a later `--shared` or `--gpu-functional` job is admitted ahead of it into a free slot and the memory left when its own `--timeout` plus `--grace` plus its supervisor's teardown (about 2 minutes) ends at least 5 s before the latest of theirs, so it never pushes the exclusive job's latest start later. Builds no longer wait behind a waiting exclusive job beside a free slot and an idle GPU (17 minutes on spark, 2026-11-13). Exclusive jobs keep their order; backfills keep theirs, decided one at a time. `status` and `busy` mark backfilled jobs with their bound and the exclusive job's, `busy` gives the waiting exclusive job's latest start, and `--no-wait` refusals and waiting jobs' logs say why a job was not backfilled. `start` now refuses a non-finite or non-positive `--timeout`/`--step-timeout` and a negative `--grace`, and a `--no-wait` job's `--timeout` counts from its recorded admission.
- A shared prompt prefix is reused across callers: its identity is the artifact, state-producing plan and layout, exact tokens and non-text inputs (media are keyed in the tokens), never the caller (owner decision, 2026-11-13, D-055 as amended). The runtime has no caller identity yet, so serving behaviour is unchanged: the identity string the code called `caller_scope` was a digest of prefix-turn media that was always empty (a model without a media renderer refuses media at rendering), and it is removed from `PrefixDomain`, `ChatPrompt` and the `Llm` prompt entry points (`PreparePrompt`, `BeginPrompt`, `BeginMediaPrompt`, `HasSharedPrefixCheckpoint`, ...), with `ChatPrompt::media_conditioning`, computed but never read. A shared-prefix or copy-on-fork hit no longer carries the source branch's adaptive draft-depth statistics: the branch starts from the default depth, as an uncached prefill does (greedy tokens were and are unchanged). Continuations keep their own scoping, to be enforced when M5's API keys arrive (slice PScope) (`src/runtime/{prefix_key.{h,cc},serving.h,llm.cc,llm_prompt.cc,engine_vision.cc,service_request.{h,cc},service_backend.cc,service_cohort.cc}`; docs/retention-policy.md).
- A step shape is lowered once and bound to each slot assignment that runs it, instead of lowered again on each slot's first use: the first lone 1,024-ID prompt on each new slot of Qwen3.8-27B no longer pays 0.103 s, and short joined prefill waves are up to 40% faster to their first token; outputs are bit-identical to a fresh lowering. Routed programs (DeepSeek V4) still lower per assignment. The runner's report gives `shared_plans`; `RunnerConfig::share_plans` turns it off (J1c follow-up, `docs/experiments/m35-j1c2-slot-plans/`) (`src/engine/{plan_share.{h,cc},model_runner.{h,cc},step_transaction.cc,batch_resources.cc}`, `src/kernels/common/step_program.h`, `src/kernels/ggml/{lower.{h,cc},step_program.cc}`).
- DSpark `draft_rows` 4 and 5 now start at four slots: concurrent-lane scratch is sized from each program's measured need (plus a quarter margin) instead of a fixed 4 MiB per lane, and a later step needing more than setup sized is refused rather than run; DeepSeek V4 C1/C2/C4 speed is unchanged within 1% (slice S1) (`src/engine/{model_runner.{h,cc},batch_resources.cc,program_lifecycle.{h,cc},component_source.cc}`, `src/kernels/common/{step_program.h,device_backend.h,lower.h}`, `src/kernels/ggml/step_program.{h,cc}`, `src/runtime/{component_build.cc,llm_policy.{h,cc}}`).
- A scoring request (`/v1/completions` with `prompt_logprobs`, or `echo` with `logprobs`) is now reproducible from request to request when spilling idle conversations covers the room its head rows need. Previously, with DeepSeek V4 and DSpark on four slots, once every branch held state a repeated request ran 2,048-row chunks instead of 4,096, and its scores moved (up to 1.65 nat, mean 0.077, within the truth's own geometry spread). Now, when a chunk's batch is refused for capacity, the runtime asks for the measured shortfall, once at each batch size it tries (the shortfall the engine measures at the refusal). It spills the resident model's idle conversations for it, the least recently used first. If they cannot cover it, nothing is spilled and the chunk halves, the smaller size asking for its own shortfall; the size chosen is the largest that fits once idle conversations give way. It stops at the first spill that fails; that conversation is dropped, as any failed spill is, and earlier spills stay. A request that needs room now pays for those spills, so it is not faster. A spilled conversation's keep record (D-105) is now hashed only when the node has no request open (`StateKeeper::SetBusy`), not beside the requests that follow; until it is written a crash leaves no record for that slot, and the service's stop still writes it. One run before that change was 57% slower while that hashing (97 s) ran beside the requests on a host near full memory; the matched ABBA pair after it is within 1.4% of main (0.986). Chunks still shrink, and scores still move within that spread, when active work holds the memory, when the spill budget lacks room, when shared mode does not lend the budget back for it, under pressure from outside the process, or after a failed spill (slice D3a-j) (`src/runtime/{serving.h,serving.cc,serving_memory.cc,state_keeper.{h,cc},reclaim_policy.cc,llm.cc,llm_execution.cc,service_backend.{h,cc},service_cohort.cc,service_request.h}`, `src/engine/{batch_resources.{h,cc},batch_execution.h,prompt_wave.cc,step_transaction.cc,model_runner.h,paged_node.h,paged_node_requests.cc}`, `src/kernels/common/execution_resources.h`; docs/runtime-serving.md, "The reclaim order").
- `/v1/audio/speech` decodes `reference_audio` once, into the request, and charges it as exactly its decoded bytes before decoding, instead of a 3/4 bound, a WAV decode peak nothing performs and a second copy: a 10 s 24 kHz 16-bit reference (480,044 bytes) in a 640,107-byte body now parses within 1,120,623 bytes of request memory (its 640,247-byte JSON working set plus the clip once), down from 3,040,403 (measured as the smallest request memory the parse succeeds in, `ApiMediaRoutes.AudioSpeechReferencePeakIsTheDecodedClip`). Image edits (`image`, `mask`), the WebUI's img2img (`init_images`, `mask`) and a video job's `image` get the same treatment, so a 393,894-byte image plus mask in a 525,283-byte edit body parses within 919,832 bytes instead of 2,100,082, and a 196,947-byte video image within 459,987 instead of 1,640,067 (`ApiMediaRoutes.MediaFieldPeakIsTheDecodedMedia`); these fields now take any base64 data URI and refuse a remote URL or a non-base64 data URI (`400`) by the chat route's media-source rules (`chat::ParseMediaSource`), as `reference_audio` now does, and their media are `std::uint8_t` vectors. A transcription's uploaded clip is shared by the chat turn that transcribes it rather than copied and charged again at media intake, and no byte bound refuses a clip the request already holds (slice MediaAPI) (`src/runtime/{api.h,api.cc,api_media.cc,service_request.cc}`, `src/chat/{chat.h,media_intake.cc}`). `ReadSafetensorsFileHeader` moves from `llmp_base` to test support (`tests/support/safetensors_header.h`).
- An audio clip is planned once per request instead of once per consumer, and a media prompt's host metadata (its injected rows and spans) is now charged to the host budget, so a request at that limit can be refused (slice fill3) (`src/runtime/{service_request.cc,engine_vision.cc,llm.cc}`).
- GGML moves to llama.cpp build b12318 (`7021f7e09`) from v0.9.0 (slice D3b; a build tag GitHub marks prerelease, pinned with the owner's approval). Expert (MoE) quantized products use upstream's expert tile list in place of llmpalooza's compact launch (patch 0004 dropped), with llmpalooza's expert column groups re-derived on it: gpt-oss-120b prefill is about 6% faster, DeepSeek V4 Flash prefill about 1.6% and Gemma 4 26B-A4B single-request prefill about 3.7% slower, other measured families within 1.3%. Outputs pass the same independent-truth quality gates (`docs/experiments/m35-d3b-ggml-mmq/README.md`).
- The SDK moves to CUDA Toolkit 13.5.0 (NVCC and cudart 13.5.37, CCCL 3.5.0) and cuBLAS 13.10.0.20, from Toolkit 13.4.2 and cuBLAS 13.8.0.4, the newest 13.5 packages in NVIDIA's signed Ubuntu 24.04 repository (slice D5, D-131) (`toolchains/{manifest.toml,artifacts.lock.json,provenance.toml}`). The package still needs an NVIDIA driver of 580 or newer (CUDA minor-version compatibility); `mise run setup` provisions the new SDK on every build host. NVCC 13.5 compiles some kernels differently: five recorded ExLlamaV3 GEMM kernels' register counts and the Qwen2.5 EXL3 lifecycle pins are re-recorded, the pins after the independent ExLlamaV3 quality controls passed (`tests/unit/{exl3_kernels_test.cc,data/v1_frozen/qwen2_exl3.json}`). Against the 13.4 build, the Gemma rows, DeepSeek V4 and Qwen3.8 NVFP4 are at most 2.4% slower in any cell, and Qwen-Image at 1,024² is not slower (D-085's coarse check, `docs/experiments/m35-d5-cuda135/`).
  - **Fixed:** Qwen-Image's pinned cuBLASLt products (`llmp.gemm.bf16_lt`) checked for cuBLAS 13.8 by number and would have fallen back to `cublasGemmEx` under any other cuBLAS. They now check against the build's `CUBLAS_VERSION`, and `GgmlPinnedLtGpuTest` fails on a GB10 if a pin stops building (`src/kernels/ggml/mul_mat_cublas{.cu,_internal.h}`, `tests/unit/ggml_pinned_lt_gpu_test.cc`). `llmp_qwen38_gemm_tune` accepts up to 8,192 columns, so it can re-tune those pins.
- Refusals arrive earlier and say why (slice fill1) (`src/components/mla.cc`, `src/import/normalize.cc`, `src/spec/{mapping.h,mapping.cc,mappings/drafters.cc}`):
  - `kv_cache_encoding = "q8_0"` on a model with MLA's latent cache (GLM-4.7-Flash) is refused at configuration ("quantized KV (kv_encoding q8_0) is not implemented for the latent cache; use f16") instead of when the first step is planned.
  - An EAGLE-3 drafter whose `norm_before_fc` (or `eagle_config`'s copy) disagrees with whether `input_norm.weight` is present is refused at import.
  - A drafter whose target-layer list (EAGLE-3's `eagle_aux_hidden_state_layer_ids`, DFlash2's target layers) is not strictly ascending is refused when composed with its target: references disagree (vLLM sorts and dedups, `interfaces.py:1568`; trainers concatenate in list order), so the list is ambiguous.
- Muse Glimmer's transformers-form imports (NVFP4, EXL3) take each layer's type from the config's `layer_types` instead of assuming the `sssg` pattern, and hold `layer_rope_theta` to it (0 exactly on the global layers, the rotary base elsewhere); an unknown label, a contradicting list, or a config stating neither is refused. Their artifact IDs change on re-import. A `deepseek2` GGUF that keeps its NextN block (`nextn_predict_layers`) imports its trunk without it; for it and `qwen35moe` a trailing layer without a NextN tensor (`blk.N.nextn.{eh_proj,enorm,hnorm}`) is refused rather than dropped (slice fill1) (`src/spec/mappings/{frontier,mla}.cc`, `src/spec/mapping.{h,cc}`, `src/import/normalize.cc`).
- `/v1/audio/speech` voice cloning refuses honestly (slice C7). A speech model's backend answers a request with `reference_audio`, or its transcript `reference_text`, with `400 / unsupported_parameter` unless the model binds the real encoders its cloning needs (Qwen3-TTS: a speaker encoder, and for a transcript a reference codec); none does until Qwen3-TTS (P6a). In production the route answers `invalid_model_type` first, since no model lists `speech` yet. `reference_text` is now parsed, and alone gets the parser's `400`; a non-string `reference_audio` or `reference_text` is refused, not dropped, by the route and by `llmp mcp-media`, and `null` is absent. No speaker embedding or codec code is synthesized in their place. The binding, its `CloningNeeds` and its voice cache, keyed by the needs, the encoders' identities, sample rates, embedding width and codebooks and the reference itself, are `runtime/voice.h` (`src/runtime/{voice.h,voice.cc,engine_pipeline.h,service_backend.cc,api.h,api.cc,api_media.cc}`, `src/cli/mcp_media.cc`, `tests/unit/{voice_test,api_test,mcp_media_test,engine_pipeline_test,component_startup_gpu_test,pipeline_serving_gpu_test}.cc`).
- toml++ moves to master `c828e4d` (2026-11-10) from `1e8829b` (slice D4; `third_party/sources.lock.json`). Its parser implements TOML 1.1.0, so node configuration files may use 1.1 syntax (multi-line inline tables, trailing commas); 1.0 files parse as before, and a key nested deeper than 128 levels is one parse error.
- Numerical evidence records name the components and weight roles they cover, so a semantic's evidence no longer transfers to a component or role its record does not list; DeepSeek V4's and DSpark's Q8_0 attention products (`attention.mqa`) take the block32 signed-16 (I16) products again, from their own decode-path evidence (slice D3a-h) (`src/runtime/{numerical_evidence,component_admission,commands}.{h,cc}`, `src/components/{mqa,qsa}.cc`, `tests/unit/{component_admission,runtime}_test.cc`, `docs/experiments/m35-d3a-ggml-v090/`).
  - The schema change alone changes no plan of the eleven served families captured (292,109 plan records identical). The earlier I16 reports are scoped to the roles they name; the older records to the components that declared their semantics at main 61eb6874.
  - Evidence: teacher-forced decode-row NLL against llama.cpp v0.6.0 on DeepSeek V4's UD-Q2_K_XL and IQ2_XXS targets (4,096 targets each) and on Qwen3.8 Flash Next UD-Q3_K_XL for `attention.qsa`, and DSpark's draft acceptance, each within pre-registered bounds. DSpark's `embedding.inject` fc failed its measure, and the compressor's `comp_kv`/`comp_gate` failed DSpark's widened acceptance re-gate; both keep the exact-F32 product. `attention.qsa`'s grant serves no published artifact yet (the served Qwen3.8 GGUF's attention is Q6_K).
  - `LLMP_DIAGNOSTIC_DRAFTER_POLICY` (with the paid startup tuple) sets the drafter stage's policy for matched diagnostic arms, as `LLMP_DIAGNOSTIC_TARGET_POLICY` does the target's.
- A block drafter's injection, which runs in its target's steps, is planned under the drafter stage's own numerical evidence: DSpark's injected `fc` (its own scoped record) and attention `kv` products take the block32 signed-16 (I16) products, qualified by draft acceptance with the target's tokens held fixed; the exact F32 vector product keeps more loads in flight for K of 8,192 or more at one to four rows, with the same bits (slice D3a-h remainder) (`src/planner/{policy,select}.{h,cc}`, `src/runtime/{component_build,numerical_evidence}.cc`, `src/components/inject.cc`, `src/kernels/decode/{templates.cuh,implementations.cc}`, `tests/unit/`, `docs/experiments/m35-d3a-ggml-v090/`).
- Drafterless history-copy speculation (the default for dense head-64, Gemma 3 and Gemma 4 GGUFs) proposes only the continuation that every earlier match of the longest matching n-gram agrees on, and nothing when they disagree at once; it landed inside the GGML v0.9.0 update (slice D3a) and is called out here as its own behaviour change. Drafts are still verified before they are kept; measured against main without it, Llama 3.2 1B Q8_0 decodes 2.08% faster at C1 and 0.65% at C4 (slice D3a-f, `src/execution/history_drafts.cc`, `docs/experiments/m35-d3a-ggml-v090/README.md`).
- ExLlamaV3 moves to its v1.6.6 release (`bd1f5191`) from `6b84a21` (v1.5.1 plus one), the same revision as the EXL3 reference image, which is now also the EXL3 engine's D-085 speed comparator (slice D2) (`third_party/{sources.lock.json,patches/exllamav3/}`, `src/kernels/exl3/{validate.h,packed_tuning.*,selected_source.cc}`, `benchmarks/exl3_tile_screen.cc`, `docs/experiments/m35-d2-exllamav3/`). Every patch is regenerated; 0001 also strips the Torch include v1.6.6 added to `util.cuh`. The multi-GEMM no longer reads its input table for idle slots (upstream fix).
  - The GEMM's 32-, 48- and 64-row tiles (upstream's new shapes 5 to 7) serve EXL3 products of 17 to 144 rows through new `.row_tiles` declarations of the packed GEMM and multi-GEMM: every row of a tile shares each decoded weight fragment. On the GB10 they take 0.46× (GEMM) and 0.47× (multi-GEMM) the 16-row passes' time (geometric means over all 27 compiled rates, F16 and F32 output, 17 to 144 rows; worst case 0.68×). They are not row-invariant, so D-092's exact verify keeps the plain declarations, whose plan stays the same at every row count.
  - Planning EXL3 plans no longer slows with the shape table: each declaration's co-resident counts enter its identity as one digest instead of 756 numbers.
- CUTLASS moves to v4.8.1, ds4 to its batched-serving head `1be6f1f` and the test-only Humming to `3f2fa22` (v0.1.19 plus 6), so product dependencies track their latest releases (slice D1) (`third_party/sources.lock.json`, `third_party/patches/ds4/{0001,0002}`, `src/kernels/ggml/{llmp_ops.cc,moe_cutlass.*,mxfp8_cutlass.*,recipe_entries.inc,ds4_*}`). The ds4 kept files are byte-identical and its extracted ranges only renumbered; CUTLASS's SM120 block-scaled kernels and scale layout are unchanged, and Qwen3.8's quality and speed gates are in `docs/experiments/m35-d1-deps/`.
- GGML (llama.cpp) moves to v0.9.0 with its correctness fixes, retained programmatic-dependency synchronization and recovered dense flash-attention stack use. Shared prepared-I16 Q8 products retain original arithmetic, and history-copy drafts now keep the common continuation of equally long matches. The current Gemma26 runtime passes nine matched speed blocks against v0.6.0, with C1/C4 decode time −1.660%/−0.294% and all six upper bounds below 1%. Gemma31's seven-block consensus gate also passes, with reviewed guard-only transfer to the final candidate; required family/shared/frozen qualification passes ([evidence](docs/experiments/m35-d3a-ggml-v090/README.md)).
- A dedicated node's decode no longer pays for its pool's per-step churn (slice G7) (`src/scheduler/{services.h,services.cc,scheduler.h}`, `src/engine/{paged_node.h,paged_node.cc,paged_node_accounting.cc}`, `src/runtime/serving.cc`, `tests/unit/memory_modes_test.cc`, `docs/experiments/m35-gpt-oss-120b/` section 4c, `g7-refill-gap.md`):
  - the node pool's refills stop 256 MiB short of the budget's headroom (`engine::kPoolRefillGap`). A decode step's host payments no longer shed pool handles, wait for their release (G3) and recreate them once returned. Sheds still follow the headroom, so G3's out-of-memory fix stands. Qwen3.8 GGUF C2 decode recovers G3's 2.5% (−2.79% against main), and every decode and prefill cell on Qwen3.8 GGUF and gpt-oss is within +0.5% of main (two ABBA blocks, sampled, dedicated mode). gpt-oss's 6,144- and 8,192-row depth runs still complete in dedicated mode.
  - teardown logs the pool's churn (`pool churn:` refills, releases and sheds, with the backing lane's time in them; `SchedulerStats::pool_churn`).
- Expert (routed) MMQ tile products run one expert's column tiles per stream-k column group (slice G6b) (`third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch`, `third_party/sources.lock.json`, `src/kernels/ggml/{mul_mat_q.cu,ops_ext.h}`, `benchmarks/fp4_activation_bench.cc`, `tests/unit/ggml_ext_ops_test.cc`, `docs/experiments/m35-g6b-mmq-loop/`): each expert's row tiles share its activations through L2 instead of every row tile re-reading all experts' from DRAM. Expert products take 0.65-0.96 of their time at 512-8,192 rows (MXFP4 under every activation packing, Q4_K, Q8_0). gpt-oss-120b GGUF prefill is +20.7% / +18.8% at 8K / 32K with unchanged gate scores, and DeepSeek V4's scored passage is unchanged. Qwen3.8 Flash Next GGUF prefill at 1,024-row chunks is 1.7% faster, while DeepSeek V4's C4 speculative decode is 1.1% slower. GLM-4.7-Flash's Q-gate passes. Each tile's arithmetic is the same.
- Gemma 4 prompts batch in prefill (slice J2) (`src/spec/mappings/gemma4.cc`, `src/spec/mapping.h`, `src/planner/pattern.{h,cc}`, `tests/unit/{gemma4_serving_gpu_test,vision_serving_gemma4_gpu_test,spec_test,component_admission_test,ggml_lower_gemma4_test}.cc`, `tools/reference/gemma4_joined_golden.{sh,py}`, `tests/unit/data/gemma4/joined_rows.json`, `docs/experiments/m35-j2-gemma4-joined/`):
  - Gemma 4 26B-A4B and 31B join concurrent requests' prompt chunks, text and image, inside their 4K/2-slot and 8K/4-slot envelopes, with no joined-step cap. Short-prompt waves reach first token in 0.52 to 0.68 of the time.
  - A planner option, `owner_solo_prompts` (opt-in), keeps each owner's own attention for two owners' joined prompt chunks. Gemma 4's rules enable it.
  - New gate: joined prompts are scored against llama.cpp on the source GGUFs, paired against the solo arm, within the reference's own batch spread. A new reference generator writes its golden.
  - `VisionServingGpuGemma4.ImagePromptsBatchWithOtherPromptsExactly` now runs instead of skipping. It asserts that its waves joined and scores a joined image prompt against mtmd.
- `spark-job` admits `--gpu` and `--shared` jobs in arrival order (slice T1) (`tools/spark-job`, `tools/tests/test_spark_job.py`, `docs/workflow.md`): `start` gives each job a ticket, and no job is admitted while one with an earlier ticket waits. A waiting exclusive job no longer keeps out shared jobs that arrived before it (builds had waited up to 3h38m behind a stream of exclusive jobs), exclusive jobs no longer overtake one another, and jobs start in the order they were submitted. Shared jobs with consecutive tickets still run together up to the slots, and an exclusive job still runs alone. `status` and `busy` show each waiting job's ticket and place in the queue. A waiting job whose supervisor died drops out of the queue; a lost job's surviving process group still blocks it. Jobs still waiting under the earlier gate-lock protocol keep their place by start time, so the new file may replace the old one while they wait, and the exclusive job at the head holds the gate so an older copy's shared jobs cannot starve it. One unreadable or corrupt job record no longer stops waiting jobs or `status`. `kill` ends a waiting supervisor that ignores SIGTERM. A shared job takes any free slot while fewer than its `$LLMP_JOBS_SHARED` are taken.
- MXFP4-weight tile products default to MXFP8 activations on the E2M1 × E4M3 block-scaled MMA (slice G6a; D-130 amended) (`third_party/patches/ggml/0015-llmp-mxfp8-activations.patch`, `third_party/sources.lock.json`, `src/kernels/ggml/{mul_mat_q.cu,validate_ext.cc,lower.cc}`, `src/planner/policy.{h,cc}`, `src/runtime/{model_settings.{h,cc},component_build.cc}`, `src/config/node_config.cc`, `src/spec/{mapping,image_family}.cc`, `benchmarks/fp4_activation_bench.cc`, `docs/experiments/m35-g6a-mxfp8-mma/`): gpt-oss-120b GGUF prefill is +3.1% at 8K and 32K against Q8_1 and passes its own-weights truth gate (0.2096); NVFP4 weights keep Q8_1; `fp4_activation_encoding` takes `"mxfp8"` (the default), `"q8_1"` and `"fp4"`. DeepSeek V4 Flash 0731's two MXFP4 layers change too (passage 2.78305 against 2.78754 nats; frozen pins re-recorded). Its FixedPrompt test now anchors on llama.cpp's Q8_1-activation rows (`GGML_CUDA_MMQ_PREC=q8`), with the bounds unchanged.
- FP4-weight products default to Q8_1 activations (slice G2, owner decision of 2026-11-06; D-130) (`third_party/patches/ggml/{0001-llmp-adaptations,0004-llmp-compact-expert-tiles}.patch`, `third_party/sources.lock.json`, `src/kernels/ggml/{mul_mat_q.cu,validate_ext.cc,lower.cc}`, `src/kernels/common/lower.h`, `src/planner/policy.{h,cc}`, `src/runtime/{model_settings.{h,cc},component_build.cc}`, `src/config/node_config.cc`, `src/spec/{mapping,image_family}.cc`, `tests/unit/{ggml_ext_ops_test,ggml_ext_validate_test,ggml_lower_test,model_settings_test,planner_test,qwen38_moe_test,spec_test,image_family_test,execution_contract_test}.cc`, `tests/unit/data/v1_frozen/dsv4_{target,dspark}.json`, `docs/experiments/m35-g2-activation-precision/`):
  - products of MXFP4 and NVFP4 weights that GGML's tile kernel (MMQ) runs now pack their activations to Q8_1, as every other block-quantized weight does, instead of GGML's Blackwell default of FP4 (W4A4). FP4 activations are a lossy per-alias opt-in, `[models.NAME] fp4_activation_encoding = "fp4"`; no mapping may set it. While the key is unset, drafter stages keep FP4 (owner, 2026-11-06); an explicit `"q8_1"` puts the drafter on Q8_1 too. The choice is a no-op, reported as such, on stages without FP4 weights or devices without FP4 tensor cores. Patch 0001 makes GGML's `ggml_cuda_mmq_get_prec_src1` take FP4 only on an explicit Q4 request. The vector kernels (decode up to eight rows) and llmpalooza's own FP4 kernels (the W4A4 grouped GEMM a ModelOpt NVFP4 checkpoint declares, the W4A16 grouped decode) are unchanged;
  - quality: gpt-oss-120b GGUF now passes its own-weights truth gate (an exact forward on the GGUF's weights) at the production chunk of 4,096: mean |ΔNLL| 0.207 against the 0.250 bound, where FP4 activations score 0.388 and fail. The llama.cpp gate still passes (depth 0.522 ≤ 0.563, short 0.314 ≤ 0.450);
  - cost: gpt-oss prefill is 19.3% slower at 8K (2,027 against 2,513 tok/s) and 18.0% at 32K (1,834 against 2,236), still 43–44% faster than llama.cpp. Decode is within 1% at 8K/32K, C1 −3.3% (noise, four runs) and C4 +1.1%. Follow-up G6 owns recovering the prefill speed;
  - DeepSeek V4 Flash 0731 UD-Q2_K_XL changes too: its `blk.26` and `blk.42` `ffn_down_exps` are MXFP4. Its scored passage improves (2.78754 against 2.78936 nats with FP4), the FixedPrompt test against llama.cpp passes, and the `dsv4_target` and `dsv4_dspark` frozen pins were re-recorded. Prefill is 0.2% slower and C4 speculative decode 5.1% faster than with FP4. DSpark's FP4 against Q8_1 buys 0.622 against 0.617 acceptance and +1.9% decode at C4, and nothing at C1;
  - other archived FP4 GGUFs change without a re-gate (none is approved): gemma-4-26B-A4B MXFP4_MOE, gpt-oss-20b, the pre-0731 DeepSeek V4 Flash UD-Q2_K_XL (model-support.md);
  - K1's column groups now size MXFP4/NVFP4 dense products' activation sweep as Q8_1 (144 bytes per 128 values) by default;
  - `Qwen38MoeTest.ThePrefillPathMatchesMmqAndTheReference` gives its MMQ comparator of the W4A4 grouped GEMM the explicit Q4 request, so it still compares the same arithmetic.
- F32 products in F32, gpt-oss at its production chunk (slices G1, G1b, G1c) (`src/kernels/ggml/{cublas.{h,cc},ops.cu,mul_mat_cublas.cu,float_route.cc}`, `tests/unit/{gpt_oss_gpu_test,ggml_cublas_test,ggml_ext_ops_test,image_ops_gpu_test,image_spatial_gpu_test,dsv4_engine_serving_gpu_test,component_runner_qwen2_gpu_test,vision_serving_gpu_test}.cc`, `tests/unit/CMakeLists.txt`, `tests/unit/data/{v1_frozen/,qwen2_fp16_truth.txt}`, `docs/experiments/m35-gpt-oss-120b/` section 4b; RE-067, RE-068):
  - the cuBLAS handle now uses default math instead of upstream's TF32 tensor-op math, and F32 weights no longer take GGML's MMF kernel (TF32 MMA) at 4–16 columns: those products run on cuBLAS in F32. cuBLAS computes in F32 only for weights stored F32 (routers, gates) or a node that requests F32 precision (such as DeepSeek V4's `router_f32`), so every such product now honours the graph's declared precision. F16, BF16 and quantized products are unchanged;
  - gpt-oss-120b's GGUF at its production prefill chunk of 4,096 passes the llama.cpp depth Q-gate at mean |ΔNLL| 0.538 against the 0.563 bound (was 0.652). That gate partly measures agreement, because llama.cpp also runs TF32 and FP4 activations;
  - against an exact forward on the GGUF's own weights at chunk 4,096, the score error falls from 0.465 to 0.388 and the PPL excess from +30.6% to +11.8%. At other chunks the change is a re-draw: 2,048 goes from +8.7% to −0.6%, but 128 goes from +9.9% to +15.0% and 512 from +2.6% to +13.9%. Over 11 chunks from 128 to 6,144 the score spans 0.353–0.395;
  - recorded failure: the GGUF still misses that own-weights truth gate at every chunk (0.353–0.395 against 0.250), as llama.cpp does (0.483). Slice G2 (activation precision) owns it;
  - speed: gpt-oss prefill is 0.7–1.2% slower than main at `82f00eb5`, and decode is unchanged at C1 and within noise at C4–C12. Against main at `739c0530` (two ABBA blocks each), prefill is 2.0–2.5% slower for DeepSeek V4 and 3.5–4.2% slower for the Qwen3.8 GGUF, and decode is within ±0.9%. That cost is accepted for now (within D-085's coarse bound), and follow-up G5 owns recovering it. The scored passages improve slightly in F32: DeepSeek V4 2.7937 → 2.7894 nats, Qwen3.8 GGUF 2.8432 → 2.8213, Gemma 4 26B-A4B 9.9206 → 9.8496;
  - frozen pins that moved are re-recorded after re-qualification on quality against truth (the report's pin census): DeepSeek V4 target, DSpark and IQ2_XXS, the Qwen3.8 GGUF, Gemma 4 26B-A4B and its assistant. `Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences` now accepts a changed argmax where llama.cpp's own margin is within its fused-to-unfused spread (1.93, was 0.5). That spread is pre-registered and is an accepted re-registration. The Qwen2 FP16 control no longer requires bit equality with the frozen P0 bridge, a TF32 run. Instead it is held to transformers' exact FP32 forward of the same weights: native's mean |ΔNLL| to the truth must be no worse than the bridge's plus the bridge's own fused-to-unfused spread, and it is 0.0085–0.0154 against the bridge's 0.0087–0.0185 (`FrozenFp16ControlMatchesTheBridge`, was `…IsBitExact`; an accepted re-registration). Gemma 3's image-plus-text cohort no longer has to repeat its solo answers: the solo answers are printed. Its repeat runs, from a fixed composition with no shared-prefix checkpoint to restore, must be bit-equal; a restored prefix carries another composition's bits, which is why a first cohort could answer differently (backlog T5 covers a reuse it then misses). The new `VisionServingGpu.AJoinedImagePromptScoresWithinTheBounds` scores a joined teacher-forced answer, with and without a restored prefix, against mtmd's golden within the registered bounds (an accepted re-registration);
  - Qwen-Image-2.1's frozen pixel pin moves from `93356574…` to `a050b87a…`, re-qualified against diffusers at 37.12 dB PSNR, SSIM 0.98872 (floors 32 dB / 0.98; was 41.26 dB, 0.99419);
  - recorded finding: GGML's tensor-core flash attention accumulates P·V in F16 although the node asks for F32 (RE-068; slice G4 owns it). Recorded pre-existing defect: on main, the gpt-oss runtime dies silently at a 6,144-row prefill chunk (fixed by G3: an OOM kill).
- Wide MMQ steps keep their rate (slice K1) (`third_party/patches/ggml/0014-llmp-mmq-column-groups.patch`, `src/kernels/ggml/{mul_mat_q.cu,ops_ext.h,launch.cu}`, `src/providers/{device_runtime.h,cuda/cuda_device_runtime.cc}`, `src/runtime/{commands.{h,cc},component_build.{h,cc},serving.cc}`, `benchmarks/mmq_width_bench.cc`, `tools/speed_gate.py`, `tests/unit/{ggml_ext_ops_test,runtime_test}.cc`, `docs/experiments/m35-k1-mmq-width/`):
  - GGML's stream-k quantized tile product now takes a dense product's tiles in column groups once one row tile's sweep of the activations exceeds half the device's L2, in groups of a third of its SM count (16 tiles on a GB10). Upstream's order re-read the activations from DRAM once per row tile. Expert and batched products, and steps of up to one group (2,048 rows on a GB10), keep upstream's order. The device's L2 size is now a `DeviceFacts` field.
  - Qwen3.8-27B and Muse Glimmer 30B prefill at 4,096-row chunks runs 8.7% and 9.8% faster (917 → 997 and 924 → 1,015 tok/s), as fast as 2,048-row chunks.
  - 8,192-row joined steps take 0.75 of the time.
  - qwen35's 2,048-row joined-step cap stays: wider steps are now about as fast, not faster.
  - Internal A/B switches `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP` (0 is upstream's order; a malformed value is refused at startup) and `LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS` (0 is unbounded).
  - `speed_gate.py` allows a family's chat-template prefix to be reused (Llama 3.2's 26-token system block), and nothing more.
- Joined prefill for qwen35, adopted (slice J1c) (`src/spec/mappings/qwen35.cc`, `src/spec/mapping.h`, `tests/unit/{spec_test,decision_serving_gpu_test}.cc`, `docs/experiments/m35-j1c-qwen35-joined-adopt/`):
  - Qwen3.5's dense mapping (Qwen3.8-27B) and the Clef backbone now join concurrent requests' prompt chunks, at most 2,048 rows a joined step. The routed-expert GGUF mapping and the MTP drafter still prefill alone.
  - Clef decision batches of 4 take 0.69 to 0.85 of the time of their records in turn.
  - Waves of short Qwen3.8-27B prompts reach first token sooner, for example 0.57 of the time for 8 × 64 IDs; chat decode is unchanged.
  - `DecisionServingGpu` gates batched answers on quality against the reference only. It prints `|batched − solo|` instead of gating it, and checks a request beside peers of other lengths against the reference instead of for bit-equality.
  - It holds Clef-Flash Q4_K_M request 2 to its accepted joined 0.00215.
  - A lone prompt's measured 11% slowdown was the plan cache's first use of a slot, not joining.
- Joined prefill for qwen35, measured and not adopted (slice J1b) (`src/runtime/{commands.{h,cc},component_build.{h,cc},serving.{h,cc},llm_execution.cc,llm_policy.{h,cc}}`, `src/engine/wave_composer.cc`, `src/model/batching.h`, `src/spec/mapping.h`, `src/components/step.cc`, `tests/unit/decision_serving_gpu_test.cc`, `docs/experiments/m35-j1b-qwen35-joined-quality/`):
  - the runtime's `serving final` log line now also counts prompt steps, chunks and rows (`prefill_steps`, `prefill_chunks`, `prefill_rows`);
  - a serving rule may bound a joined prompt step's rows (`PolicyRule::joined_prompt_rows`; no rule sets it);
  - the internal `LLMP_DIAGNOSTIC_PROMPTS_ALONE=1|0` forces prompts alone or joined for a matched A/B;
  - `DecisionServingGpu` also holds batched answers to the reference;
  - Qwen3.5 still prefills prompts alone.
- History-copy drafts (slice S3) (`src/engine/{decoding.h,decoding.cc}`, `src/runtime/{llm_execution.cc,llm_generation.cc,llm_prompt.cc,llm.cc,service_cohort.cc,serving.h,component_build.cc,component_domain.cc,model_settings.{h,cc}}`, `src/config/node_config.cc`, `src/spec/{mapping.h,mappings/dense.cc}`, `benchmarks/history_copy_replay.cc`, `docs/experiments/m35-history-copy-drafts/`): a model with no drafter speculates from copies of its own history (`DecodingMode::history_depth`, `DecodingPolicy::history_propose` over the unit's `DecodeWork::history`, generated tokens included): the new model setting `history_rows` is **7 by default for GGUF `llama` and `qwen2` models of head size 64** (a recipe's `default_history_rows`, `multirow_verify_qualified`, `multirow_verify_head_dim`; measured on Llama 3.2 1B Q4_K_M and Qwen2.5 0.5B FP16: 2.26 and 2.10 times plain at C1/C2/C4, output within 0.17 and 0.007 nats of plain's, uncached prefill within 5% of plain's by the median of five runs), 0 elsewhere, and refused on any other recipe or head size; an explicit 0 turns it off; with a drafter it is ignored with a warning. The drafter-only refusals (joined prefill, media and hidden prompts, verify-row reservation, the scheduler's 4-token decode cost) follow `Llm::drafted()`, not `speculate_`. A wave where some unit matches verifies the others' anchors beside it (a unit with no match may differ from its solo output at near ties). Gemma 3 4B is faster still but its output parts from plain by up to 2.7 nats even with one proposal, so it is refused. As a substitute for Qwen3.8-27B's MTP drafter, history copies measured 0.97 to 1.00 of MTP and are not wired. The prompt-only `Llm::ProposeDraftsWithHistory` fallback is removed.
- Drafter, import and component honesty (slice 0c)
  (`src/components/{inject.cc,blocks.cc,catalog.cc,defs.h,attention.cc}`, `src/spec/mappings/drafters.{h,cc}`, `src/spec/{mapping.h,mapping.cc}`, `src/import/{normalize.cc,source_mapping.cc,readers/safetensors.cc}`, `src/model/`, `tests/support/drafter_pipeline.{h,cc}`, `tests/unit/{drafter_pipeline_test,component_catalog_cases,import_models_test,import_modelopt_models_test}`):
  removed the `conv.dynamic` and `head.lilicorr` components, the `head.linear` `candidate_selector` mode, `src/model/drafter_pipeline.{h,cc}` and their test-support twins, whose formulas were not DFlash2's or LiLiCorr's (DFlash2 and LiLiCorr checkpoints are refused at import; this corrects the three entries below that announce them); the EAGLE-3 mapping is now a drafter-role mapping (`ComposeDrafter` composes it onto a gpt-oss target, import without `--target` refuses), takes its token embedding from the target, maps YaRN `rope_scaling` and refuses `truncate: false`, and checks the `eagle_config` keys it implements; `attention.dense` `hidden_norm` and `embedding.eagle3` refuse when no token embedding is wired; the safetensors reader no longer rewrites `model_type` or `midlayer.*` (`TensorAlias::layer_zero` expresses the latter in the mapping).

- The media, decision and speech pipelines' per-family graph builders are out of production
  (`src/model/`, `src/runtime/{serving.h,service_backend.cc}`, `tests/support/`,
  `tests/unit/`, `tools/reference/`): `llmp_model` no longer holds the Clef head, EmbeddingGemma
  head, Gemma 4 vision layer, speech residual block, LTX-2.5 VAE block or audio preprocessing,
  and `Llm::ClefDecisionHead` and the `Served` speech, transcription and video hooks are gone.
  `/v1/systemone`, `/v1/audio/speech`, `/v1/audio/transcriptions` and `/v1/videos` refuse every
  model with `400` (`404` for an unknown one) before admission, and the model list advertises none
  of them. The fragment graphs and their unprovenanced "PyTorch reference" tests are deleted; the
  Clef head graph survives as a test oracle (`tests/support/clef_head_oracle.{h,cc}`) whose
  real-checkpoint test reads upstream `JointSchemaHead` float64 outputs from
  `docs/experiments/m35-clef-decision-head-and-execution/golden/clef_head_golden.json`, written by `tools/reference/clef_head_golden.py`
  in the pinned PyTorch container; the audio WAV windowing and log-mel code is test support.

- Fused inference memoization belongs to each paid compilation, with lazy
  byte-bounded LRU eviction and live/peak statistics. Thread-local state retains
  only its routing pointer; no cache survives compilation. Matched Qwen3.8 and
  DeepSeek screens preserve planning speed and exact responses.
- Image import indexes source and expanded tensors once, replacing repeated
  inventory scans while preserving duplicate, part and raw-dimension checks.
- On the GB10, GGUF decode products of two to eight rows (C2/C4 waves,
  speculative verify) now run GGML's MMVQ where it measured faster than
  `llmp.vecq` (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL: C4
  decode 2.8% to 4.0% faster on DeepSeek, Qwen3.8 GGUF and Gemma 4 31B), and
  `llmp.vecq`'s fused GLU stays separate where its decomposition (two
  products and the GLU) measured more than 5% faster, from four to seven
  rows through eight by encoding (the nine above, IQ2_XXS and IQ3_XXS),
  as measured rank rows instead of the old Q6_K/Q8_0 capability veto (a
  fusion's measured band is now 5%, beyond the sweep's repeat noise);
  `llmp.vecq`'s GB10 L2 prefetch list matches the pinned MMVQ's, and its
  prefetches compile for the GB10 only
  ([vecq-columns](docs/experiments/vecq-columns/README.md)).
- On the GB10, a GLU of 8,192 outputs or more (an FFN's) runs as two MMVQ
  products and the GLU from three rows for Q4_K and Q6_K and from four for
  Q5_K, where `llmp.vecq`'s fused GLU measured slower; fusion rank rows now
  have an output (`n`) band. The Gemma 4 31B assistant's speculative verifies
  are 2.0% faster than M3.6's again (they were 3.6% slower since
  numerical evidence was bound to component sites, `3cf3118c`)
  ([wide outputs](docs/experiments/vecq-columns/README.md#wide-outputs-2026-10-29)).
- Planning is cheaper: fused-node inference is memoized, a built graph is not
  re-inferred when it is finished, graph digests are computed on first use and
  the registry is indexed by operation (the served plans build 17% to 36%
  faster). Graph digests now hash each operation's stable name, so plan keys
  and graph digests change once; outputs do not.
- Planning is cheaper again: a graph digest gathers its fields before
  hashing them (it fed SHA-256 a byte at a time) and the source graph is
  hashed once a plan instead of twice; the lowering's physical placements
  share one storage contract and each root's backend facts; activation
  placement finds a short-lived tensor's neighbours by step; and two planner
  passes no longer scan the whole graph for every product or applied
  rewrite. A Qwen3.8 native prefill plan builds in about 39 ms instead of
  58–61 and a decode plan in 28 instead of 42; a speed-gate run's planning
  falls from 6.2 to 4.5 s on Qwen3.8 native, 8.9 to 7.0 s on DeepSeek, 2.0
  to 1.4 s on Qwen3.8 GGUF and 2.1 to 1.6 s on Gemma 4 26B. Every
  activation layout, plan and output is unchanged.


- Standalone component targets validate stored preprocessing receipts and tensor roles
  without requiring an import mapping. Converter folds have explicit `source-fold`
  provenance; affected older artifacts require republication. Known performance
  policies and importer-specific approval evidence retain their existing scope.

- Bare JSON tool-call terminal and candidate checks retain incremental envelope
  metadata instead of rescanning accepted argument prefixes.

- Import normalization consumes the authoritative architecture mapping directly,
  with selected-container validation and unchanged mapping provenance.

- Model activation and memory reclamation use named phases with per-attempt
  ownership of snapshots, rollback and accounting (M3.5 U5d).

- Numerical optimizations join component semantics and stored encodings to
  explicit device evidence (M3.5 U4, D-126), consistently for pinned and new
  checkpoints. Missing evidence preserves exact arithmetic and is reported;
  image attention no longer infers qualification from the architecture number.

- Unify dense, borrowed, MQA and QSA attention around one shared IR and scalar
  reference core; merge duplicate fused kinds and name IR and planner operations
  by mechanism; make Qwen2 specs format-independent across GGUF and EXL3 with
  planner-level EXL3 precision matching; and store spatial stage links and
  exports in `spec::Stage` while mapping image text and denoiser blocks onto
  `attention.dense` and `ffn.glu` (D-122; re-import Qwen2 and Qwen-Image-2.1 v1
  artifacts).
- Select common F16 GQA attention kernels at head widths 64, 80, 96,
  112, 128 and 192; gate norm and MoE fusions by their launch limits;
  and expose an alias-specific compact-expert crossover while retaining
  existing default selections.
- An approved checkpoint's envelope (its context, owners and wide context)
  is its settings' default, not a refusal: a configuration naming more is
  served with a warning in the log and in `llmp-runtime settings` (its JSON
  gains a `warnings` array), while the stored spec's context and the
  recipes' own bounds still refuse (D-119 as amended).
- Turn checkpoints are kept by real resources, not two a conversation:
  within `retention_hours`, the 64 a kept record lists, and the spill
  budget's disk beside the spilled conversations, the oldest deleted first.
- A target's planning policy is exactly the rule admission chose, or the
  engine's default where it chose none, never one chosen again from its
  mapping without its gates; admission runs once a registration's settings
  and once its build.
- Plans are found through an index of their keys' hashes, with no
  allocation a lookup; a drafter's feature rows are copied in at most two
  copies a segment.
- A swap makes room round after round while each makes progress, not at
  most four rounds.
- The component build option for the shared route is `shared_route` (was
  `diagnostic_solo`).
- Qwen-Image-2.1 serves from a native v1 import: `llmp import` of the
  diffusers pipeline publishes its three components (each the tensors text
  to image runs: not the text encoder's vision tower and output head, nor
  the VAE's encoder) and a composition that stores the family spec its
  image mapping synthesizes from the pipeline's configs (`spec.json`). The
  runtime admits the composition by its approval (kept files, family spec
  digest, each component's sources, inventory and spec) and builds every
  graph from the stored family; no Qwen-Image number is compiled in. Name
  the new composition ID (`2170db12…`) in `[models]`; the v0
  composition `eca21baa…` is no longer served.
- Serving becomes v1-only (D-118, amending D-113's "v0 stays readable"):
  re-import a v0 artifact with `llmp import` from its archived source (its
  v1 ID differs; nothing is migrated) and name the v1 ID in `[models]`.
  This build still serves v0 artifacts; their serving path is removed in
  the next slice. Qwen3.8's ModelOpt and MLX imports keep their v0 IDs
  until their own v1 artifacts are approved.
- Checkpoint approval is data (D-109, D-118): `runtime/approvals.cc` lists
  each approved source (its files' receipts, its native tensor inventory)
  with the SHA-256 of the spec it executes (a target's stored `spec.json`,
  a drafter's composition with its approved target), its envelope and its
  policy gates. A v1 artifact is admitted when its stored spec's digest is
  its approval's; the expected spec is no longer synthesized from a compiled
  profile, and a stored drafter's composition values are read from the GGUF
  metadata it keeps. Serving reads each architecture's serving recipe from
  its mapping (`spec::ServingRecipe`: default prompt chunks, owner bounds,
  shared route, lanes, the forced DeepSeek policy, the chat route's served
  slice) and dispatches by the stored spec's pipeline kind.
- A model's default context stays within its approval (and its configured
  drafter's): Gemma 4 26B-A4B and 31B, approved to 8,192 tokens, now
  default to 8,192 (with the qualified 1,024- and 256-row prompt chunks)
  instead of 262,144, which their admission refused, so a Gemma 4 entry
  without a `context` starts. No other family's default changes.
- Qwen-Image-2.1 generations change slightly (PSNR 41.26 dB against the
  diffusers reference, from 40.69 dB): the image's fusions are now chosen
  by its planning policy, keeping the shipping path's BF16 activations,
  instead of matched at run time.
- An image model records its stages' graphs when it loads, so its first
  generation after a load replays them (the load takes about 0.2 s longer
  the first time in a process; the generation as much less), and its
  denoising steps upload the inputs that do not change within a generation
  (the text rows, positions and mask) once. The planner runs a node it
  finds twice once and drops the nodes nothing reads, which also removes
  repeated mask builds and unread conversions from the LLM plans that had
  them. Qwen-Image-2.1's pixels change slightly (a faster VAE channel norm
  adds its channels in another order; PSNR 41.26 dB unchanged).
- Gemma 4 26B-A4B and 31B are served by the shared engine (D-107): their
  steps come from the `gemma4` mapping's components and recipes, lowered
  onto the same GGML kernels in the same order, so their replies and
  scores are unchanged. A model entry with a `drafter` (the profile's
  assistant, which M3 refused) now speculates: three drafts a unit, each
  pass reading the target's cache and its final-norm features, then one
  verify. Its greedy replies keep the tokens the target's verify rows
  choose, whose several-row arithmetic is not a one-row decode's, so a
  reply can differ from the same model's plain one (the 26B-A4B's do); a
  Gemma 4 entry's `speculation = true` without a `drafter`, refused
  before, is now ignored and reported, as other families' is. Their
  conversations are kept across a restart in record version 2 (D-112):
  one the previous build kept (version 1) is refused once at the first
  start and its next turn prefilled again; their turn checkpoints are now
  saved past about 1K tokens, as Gemma 2's and Gemma 3's are below.
  Sliding-window caches now truncate a rejected verify's rows instead of
  refusing a verify, which changes the kept layout identity of Gemma 2
  and Gemma 3 conversations the previous build kept: refused once, then
  prefilled again.
- A stored calibration of a Gemma 4 model is not found after this build:
  its key no longer carries `gemma31_production=true` or
  `gemma26_production=true` (the bounded recipes are now the mapping's
  rules, not an option), so the runtime measures and records it again.
- The runtime keeps a model's weight shards open only while the model is
  active: from its activation until another model replaces it, rather
  than every registered model's from startup. Each shard is reopened at
  activation and checked against the size its installed manifest lists:
  a shard gone or resized since startup refuses that activation, naming
  the shard, and the other models still serve. The reopen no
  longer compares the file's identity with the one validated at
  registration, so a shard whose mode or hard links changed meanwhile
  still opens, and one replaced by another file of the same size is read
  as found (page-in does not hash; D-056 as amended on 2026-10-10). The
  open-file limit is
  still raised for the chat route's connections (D-102).
- Gemma 2 and Gemma 3 are served by the shared engine (D-107): one model
  runner over their components' steps, planned under each architecture
  mapping's policy and lowered onto the same GGML kernels in the same
  order, so their replies and scores are unchanged. Their conversations
  are kept across a restart in record version 2 (D-112): a conversation
  the previous build kept for either model (version 1) is refused once at
  the first start, its files discarded, and its next turn prefilled again.
  Their turn checkpoints are now saved past about 1K tokens (the M3
  classes' saves failed there), so a later prompt that diverges after a
  turn's boundary restores it instead of prefilling the whole prompt.
- The directories and files the runtime keeps conversations and calibration
  records in are no longer refused for their owner, modes or links (D-105
  and D-103 as amended on 2026-10-09). What the runtime creates is still
  0600 in 0700 directories (a 0700 directory exactly, not through the
  umask); one found with another owner, looser modes, a second hard link
  or as a symbolic link is used, links followed, and said once per
  directory: a `warning:` line in the start log and in `llmp doctor`
  (`storage.spill: kept conversations ...`, `storage.state: calibration
  ...`); a model's directory the runtime cannot write keeps no
  conversations that start and is left alone (one closed to writes after
  the start looked keeps nothing either, and the model still starts). A
  spill or checkpoint file
  the runtime opens empty is a new file, so a link or another name never
  loses its bytes; a file put under a kept name after the start checked it
  is never adopted or written; a record is
  replaced whole by rename as before. Still refused: what is not a
  regular file (not used, and not opened unless swapped in meanwhile), a
  link to nothing (by name, never created through), and every check of a
  record's identity, digests, sizes and versions.

- The runtime, `llmp doctor` and the importer no longer refuse files and
  directories for who owns them or who else could change them (D-073 as
  amended on 2026-10-09): configuration files, the drop-in directory,
  storage roles, installed artifacts, the process lock, configured
  tokenizer files, calibration records and checkpoints are opened as any
  file is, links followed, whatever their owner, mode, group, ACL, hard
  links or filesystem (FUSE included); an installed artifact's directory
  may be a link, though links inside an artifact are still refused. An
  existing storage role owned by another user, a `spill` or `state`
  directory others may read, an `installed` one anyone can write, a role
  with a default ACL and a configuration file anyone can write are
  warnings in `llmp doctor` and in the runtime's start log. What still
  refuses: a path that cannot be resolved or is not a regular file or
  directory, roles that are one directory or nest, the enrollment anchor,
  a role the runtime's user cannot write, a role on a filesystem other
  than ext4, XFS or Btrfs or failing the direct-I/O probe, a role through
  a link to nothing, and a non-empty `spill` without its marker (whose
  owner is no longer checked). Missing roles are still created 0755
  (`installed`) and 0700 (`spill`, `state`), and the files the runtime
  writes are still owner-only. The configuration's `schema_version` stays
  2: everything accepted before still is.

- Rename the project from jitLLM to llmpalooza (`llmp`, D-111): the `llmp`
  and `llmp-runtime` commands, the `llmp` package, service, user and group,
  `/etc/llmp/llmp.toml` and `/etc/llmp/llmp.d/`, `/var/lib/llmp`, the
  `llmp-inference-version` header, the `/llmp/v1/` routes, `owned_by`
  `"llmp"` and the `.llmp-spill` marker. Existing installations, kept
  conversations and calibration records are not migrated, and a spill
  directory holding the old marker is refused until it is emptied; v0
  artifacts keep their `jitllm-*` format identifiers and load unchanged.

- Omit unused nonfinal prompt dependencies for ordinary plain DeepSeek and
  native/GGUF Qwen while preserving exact initialized state and scoring. Bounded
  repeated prefill takes 1.928%/2.282% less time for DS/native Qwen; speculative
  required-stream consumers remain explicit opt-ins.

- Group independent Gemma3 KV stores under one checked launch, preserving
  exact rounding, heads and initialized state. A bounded C2 screen reduces
  combined paid prefill/decode time 0.45%; other measured recipients remain off.

- Plan upcoming DeepSeek/DSpark and native/GGUF Qwen scalar prompt chunks and
  prepare eligible fresh backing beside current work, preserving exact heads,
  histories and target/drafter state. Short DSpark/MTP prefill takes 0.562%/0.936%
  less time; broader capture and joined-prefill qualification remain open.

- Share exact interval fills for Gemma and DeepSeek host masks and Qwen QSA
  bias, with faster existing Gemma mask validation. GPU mask paths and model
  arithmetic stay unchanged.

- Skip redundant DeepSeek/DSpark and native/GGUF Qwen startup activation
  placement under a checked exact maximum, preserving funding and runtime
  plans. Native Qwen with MTP takes 2.441% less Setup time in the short screen.

- Add optional Gemma4 original-MMVQ input sharing, preserving exact target
  heads/state and existing fused/routed arithmetic. It stays off by default
  after short native factors and startup-cost observations. Skip redundant
  Gemma startup activation placement only under a checked existing maximum;
  exact funding and row-invariant consumer policies remain unchanged.

- Prepare eligible fresh state backing for Gemma2, Gemma3 and both Gemma4
  profiles beside current prefill work, with completion-aware ownership, scoped page-in retirement and exact
  continuation state. Kept restart sources retain their original read path.

- Share eligible Gemma2/Gemma3 Q8 input preparation while preserving original
  MMVQ arithmetic, exact outputs/state and fused one-column FFN behavior.
  Device-specific selection and startup funding cover nine formats through
  eight columns; other product routes retain ordinary execution.

- Choose plain target greedy decode tokens on the GPU for DeepSeek and native/GGUF
  Qwen, preserving complete states and continuation heads. Share scalar
  dispatch/output validation and match host NaN/tie behavior across Gemma too;
  sampling/scoring and draft/verify retain their existing contracts. DeepSeek
  adaptive joined plain waves also publish device IDs while preserving target
  features, drafter-ring writes and exact verify continuations.

- Add a checked opt-in DSpark noncausal GPU block-mask producer through shared
  F16/F32 source contracts. A short screen is neutral, so host masks stay default.

- Accept an optional prepared Q4_1 Qwen3.8 selected draft head, with exact
  scalar/joined prefix arithmetic and restored state. Its payload is 68.75%
  smaller; bounded C1 improves while C2 regresses, so BF16 remains the default.
  Authenticate joined confidence as the actual I32-packed probability view.

- Extend explicitly configured Gemma2/Gemma3 two-owner prefill through 512
  rows, preserving exact wrapped state, restart continuations and llama.cpp
  outputs. Public chunks remain 128; measured reference gaps remain recorded.

- Allow explicit experimental Gemma26 prefill capture with retained frontier
  features, preserving exact feature/state and checked assistant proposals.
  Ordinary and assistant-setup capture defaults remain off.

- Build two distinct future prefill shapes with independent shared funding
  for Gemma2/Gemma3, enabling cold changing-width graph capture without
  advancing future state. Configured 256-row and ordinary 128-row controls remain exact.

- Reduce shared completion wake/queue-lock work and qualify an internal
  partial-weight swap foundation with missing-only reads and exact recovery.
  Ordinary serving keeps full swaps because the cold-switch floor is unmet.

- Build Qwen3.8 native/GGUF causal masks and native headed MTP masks on the GPU
  through the shared F16/F32 producer. Exact outputs and restored state are
  preserved; the tested native C2 and GGUF recipes each charge 8 MiB less.

- Extend Gemma2/Gemma3 actual-root prefill to configured equal two-owner
  chunks through 256 rows with checked mask, cache and query-tile bounds.
  Native 256-row prefill improves about 5.1%/0.8%; matched-cache llama.cpp
  outputs are exact, with measured speed residuals retained. Public chunks
  remain 128 rows.

- Extend Gemma2/Gemma3 actual-root prefill to flexible 2–128-row query tiles
  and partial tails, preserving original MMA arithmetic. Short 64-row native
  comparisons improve prefill 10.5%/2.8%; ordinary chunks and public contexts
  remain unchanged. Serving tails/state/restart and fresh reference outputs
  remain exact.

- Read actual K/V roots for compatible two-owner 128-row Gemma2/Gemma3
  prefill, preserving MMA arithmetic and removing cache-packing copies.
  Short native prefill screens improve 8.7%/2.9%; fresh Gemma2 llama.cpp
  bookends are level with exact outputs. Gemma3's primitive is checked
  through trained 131K cache width; public context limits are unchanged.

- Build DeepSeek target causal/ring masks on the GPU through shared source
  checks, preserving exact sparse-query dimensions and unchanged outputs/state.
  A bounded two-owner prefill screen improves about 0.7%; DSpark block masks
  retain their separate visibility contract.

- Plan and capture upcoming Gemma2 prefill shapes during current work, and
  forward checkpoint-aware joined prompt hints for Gemma2 and Gemma3. A short
  Gemma2 first-traversal screen improves 5.3%; the short warm comparison is
  0.6% slower, with no warm benefit claimed.

- Build Gemma2 causal/ring masks on the GPU using shared mask-source checks
  across Gemma2, Gemma3 and Gemma 4. Wrapped two-owner prefill improves about
  6.6%, with exact heads/state and checked restart replay.

- Keep a small reserve of device memory handles created ahead of need and
  zero new conversation state on the GPU instead of reading it from disk:
  growing state during long prefills costs about 38% less (Gemma3 at 131K
  positions now at or slightly ahead of stock llama.cpp).

- Keep a swapped-out model's backing mapped until the incoming model's
  loads take it, moving each unmap beside a page-in read: LLM swaps no
  longer wait 1.3–1.9 s for eviction (DeepSeek ↔ Qwen3.8 6.1–8.4 s from
  7.9–9.7 s).

- Plan Gemma3's upcoming prefill shapes beside the current chunk's device run
  and capture their graphs ahead of their first run, so long prompts replay
  nearly every chunk; trained-maximum first-traversal prefill falls about 9%.

- Build Gemma3 causal and ring masks on the GPU from checked positions,
  avoiding host mask construction, scanning and staging in ordinary serving.

- Reduce Gemma3 causal-mask construction and validation work on the host,
  retaining exact checks of every supplied mask value.

- Admit explicit Gemma3 context up to 8448 with one request slot, preserving
  the 4096 default and two-slot bound at 4K. Checked 8K literal continuation
  and model-switch state restore use the ordinary native runtime.

- Avoid temporary KV prefix copies for unequal-length Gemma4 two-slot decode
  at context<=4096, preserving checked common attention geometry, physical-ring
  continuations and cached conversation restart on both approved profiles.

- Avoid temporary full-prefix cache copies for unequal-length Gemma3 two-slot
  decode, preserving checked attention geometry and checkpoint replay.

- Avoid temporary full-prefix cache copies for unequal-length Gemma2 two-slot
  decode, preserving checked attention geometry and checkpoint replay.

- Add an experimental Gemma4 two-owner common-read option for unequal cache
  prefixes. Real temporary K/V and mask padding preserve original cache bounds
  and restore exact bounded stock heads; ordinary serving selection is unchanged.

- Join compatible Gemma3 plain prefill chunks across two owners, with a funded
  256-row wave and unchanged 128-row per-owner state. Packed prefill attention
  and real temporary padding for unequal decode reads preserve bounded stock
  quality, initialized-state restore and independent cache cursors.

- Extend the experimental Gemma2 Q8_0 runner to opt-in two-slot softcap50
  owner decode, with funded attention, wrapped-ring restore/replay and bounded
  stock quality controls. Explicit diagnostic defaults retain ordinary attention.

- Gemma4 serving reuses an unchanged cohort's execution closure within a held
  request, avoiding a redundant scheduler call between completed units. Changed
  selections and state growth, Clear and restore still refresh their closures.

- Add an experimental bounded Gemma2 2B Q8_0 native runner with authenticated
  import, checked state and graph replay. Its representative one-slot control
  matches stock full heads exactly; broader model qualification remains open.

- Less host time between decode steps, for every model. A request's steps
  run on the driver thread, which waits on each step's fence itself, so no
  other thread is on a step's path (D-106). The LLM runners no longer call
  the scheduler before each step. Greedy Gemma steps without logprobs also
  choose the token on the GPU and copy back only the token. A decode step's
  host round trip falls from 85–188 µs to 6–11 µs on the Gemma controls;
  Gemma26/Gemma31 C1 and
  Gemma31 C4 decode are 2.8%/0.6%/1.1% faster, with identical tokens.

- Select a bounded Gemma26 serving recipe at context<=8192 and at most four
  slots: 1024-row prefill fallback, norm chains, MoE route/reduce and joined
  owner attention. C1/C4 go from 57%/41% to within 0.6% of llama.cpp v0.6.0,
  with its exact greedy tokens. Larger configurations keep the prior recipe.

- Faster new conversations and repeated prompts on every LLM: clearing a
  conversation zeroes its state in place and reuses the memory for the next
  one, and a CUDA graph is now captured beside its shape's second run instead
  of stalling the device. The bounded Gemma31 recipe also uses llama.cpp's
  fused quantized gate/up/GeGLU product for decode. Gemma31 C1/C4 paid cycles
  go from 3.15%/3.51% to 0.73%/1.36% behind llama.cpp v0.6.0.

- Select the checked dense Gemma31 serving recipe at context<=8192 and at most
  four slots: prefill fallback 256, existing norm chains and eligible owner
  attention. Gemma26, larger configurations and explicit diagnostics retain
  their prior policies and calibration identities.

- Update the native GGML kernel dependency to llama.cpp v0.6.0 / GGML
  0.26.0, preserving bounded native dispatch and carried compact/paired
  optimizations. Historical comparisons retain their original pins; new
  quality and performance qualification uses the new release separately.

- Qwen3.8 GGUF concurrent decode now shares dense and routed quantized
  products and the full target head across requests, with byte-identical
  full logits and state against the original waves, including graph replay.
- DeepSeek's concurrent requests now run their own attention and state
  work at the same time, one CUDA stream each, inside a wave, with each
  request's results unchanged bit for bit. At four 124-token requests
  plain waves complete 4.7–4.8% more tokens a second, and with DSpark
  4.6–5.1%, whose wave-form costs were measured again (at 7K, where
  prefill dominates, the gains are within noise).
- A DeepSeek DSpark wave now drafts every request's block in one graph,
  reading the drafter's and the head's weights once for all of them, with
  each request's drafts unchanged bit for bit: a DSpark wave of four or
  five requests takes 4–5% less time (same session). End to end at four
  and five requests the rate is unchanged within noise, since the chosen
  form mostly runs plain waves there.
- With its DSpark drafter, DeepSeek now chooses per wave of concurrent
  requests between draft-verify waves and plain decode waves: the tokens
  draft-verify waves accept against a cost measured for each wave width.
  No clock enters the choice, so the same requests in the same waves choose
  the same forms. At four requests this is up to 7% faster than DSpark
  waves alone and 1–4% under plain waves without the drafter. A lone request
  keeps speculating (31–54% faster), and a wave with a sampling request
  always speculates, so seeded replies repeat. A greedy reply at several
  requests may now differ from the same request alone, and between runs
  whose requests arrive in a different order (the forms' arithmetic
  differs, and arrival order decides which waves a request joins). A
  model's new `wave_form` key (`"auto"`, the default, `"speculative"` or
  `"plain"`) fixes the form; with `"speculative"` a reply at several
  requests equals the reply alone.
- Concurrent chat prompts now prefill shortest remaining first, so a short
  prompt no longer waits behind a long one that arrived first, and equal
  prompts each stream their first token in turn instead of all at once at
  the end. A long prompt still runs after at most 12 others' prefill units,
  and a generating request waits for at most one prefill unit between its
  tokens. With one ~32K-token DeepSeek prompt followed by three short
  ones, the short prompts' first tokens come at 4.8–6.9 s instead of
  18.6–19.0 s; four 124-token chats' at 0.9 / 1.7 / 2.5 / 3.4 s instead
  of 3.0–3.5 s. Throughput is 1–2% lower for four equal prompts (their
  first finishers decode between the others' prefill units). DeepSeek's
  replies are unchanged.
- DeepSeek's output-A/HCA prefill now also takes a prompt's last, partial
  chunk (64 rows or more), which passes every quality control under the
  owner's tie-aware greedy rule: 7K-token chat completes 5% faster alone
  and 7.3% (community GGUF) and 8.5% (0731) faster four at a time (first
  token 8.3 → 7.3 s on the
  community GGUF, 9.4 → 8.3 s on the 0731). Replies change with the
  arithmetic.
- The chat route's limits follow real resources and default to permissive
  (D-102): no message, content-part or stop-string counts, no 8 MiB
  message or 128-byte stop caps, and no queue count, queue wait or
  non-streaming deadline unless `[client]` sets one (`max_queued`,
  `queue_wait_seconds`, `deadline_cap_seconds`). Requests' host memory is
  one pool charged by what each request really holds, bodies as they
  arrive, parses, queued requests, renderings, tokenizations and a
  stream's unread output included: 256 MiB is set apart at the start, and
  past it the pool grows within the memory budget, displacing caches and
  idle conversations, and shrinks as requests end (`request_memory_bytes`
  caps it); what cannot fit is refused before the work (413, or 503 to
  retry); a prompt that cannot fit the model's context is refused before
  it is queued. A body follows the pool and the largest configured context (on
  a Spark serving DeepSeek V4 Flash at 300K tokens, 221 MiB instead of 16
  MiB; `max_body_bytes`), connections the open-file hard limit. A stream
  whose client stops reading pauses, and if it keeps others waiting
  yields its place, continuing once its client reads. Large bodies parse off the I/O
  thread; stop strings of any number are matched together in one shared
  automaton; a chat text longer than any prompt that fits is refused
  before rendering, and tokenization works in bounded windows. JSON
  values follow the body (a 1M-token ID prompt parses) and nest to 64.
  `max_tokens` and literal top scores (`logprobs`, `prompt_logprobs`, now
  up to the vocabulary) are bounded by the model, not fixed caps. A stall
  is reported (log, health, service status) without failing requests
  (`stall_action = "fail"` restores that); head and body timeouts count
  inactivity (`request_inactivity_seconds`); a stream whose client stops
  reading pauses at a completed step instead of being dropped after 30 s
  (`write_inactivity_seconds` restores a drop). Chat templates have no
  step or work caps: a long rendering ends when its request does, and
  rendering bounds follow the model's context and memory. The
  configuration no longer caps models at 16 or contexts at 1,048,576. All
  earlier configurations and requests stay valid: `schema_version` 2 and
  `llmp-inference-version` 1 are unchanged.
- DeepSeek serves its output-A/HCA prefill by default on full 4,096-row
  chunks, where it passes every registered quality bound on both GGUFs:
  7K-token chat completes 7% faster alone and 12% faster four at a time
  (first token 9.8 → 8.3 s on the community GGUF, 10.9 → 9.4 s on the
  0731). Replies change with the arithmetic. Those plans are no longer keyed by chunk position, so chunks of
  one shape share a plan. Four-request decode waves read each dense
  weight once for all requests and find their routed experts' rows with
  one warp's ballots instead of one thread's scan (bit-identical to
  before, waves 7% faster). With output-A/HCA, four concurrent 7K-token
  chats complete 15–16% faster on both GGUFs, and four 124-token chats
  12% faster.
- DeepSeek prefill is 3–4% faster on both GGUFs through the runtime
  (matched 7K-token prompts, one and four at a time). A prompt's last,
  partial prefill chunk of 64 rows or more now takes the stage mechanisms
  a full chunk takes (D2R; the IQ2 pair's activation write-back on
  compact chunks; with the opt-in output-A/HCA prefill, those too: the
  community GGUF's 7K prompt then prefills 21% faster, in 6.8 s). On the
  community GGUF partial chunks' logits move with D2R (32K perplexity
  +0.53%, inside the 3% bound). The 0731 UD-Q2_K_XL GGUF's F32
  hyper-connection mixes, IQ2_XS gate/up experts and Q5_K/Q6_K shared
  experts now take the fused HC norm, expert sum, write-back and shared
  quantization; its replies are unchanged byte for byte.
- Chat templates' case mapping (`upper`, `lower`, `capitalize`, `title`,
  case-insensitive `dictsort`, `sort` and `unique`, the `lower` and `upper`
  tests) is now Python's in full, as transformers renders it, instead of
  ASCII-only: `ß` upper-cases to `SS`, Cyrillic and Greek map (with the
  final sigma), and the `title` filter follows Jinja2's own rule. The
  Unicode tables gain the case data of UCD 15.1.0's SpecialCasing.txt and
  DerivedCoreProperties.txt.
- DeepSeek prefills in 4,096-row chunks by default (was 2,048): 12-15%
  faster at 8K-32K tokens on the 0731 GGUF for 1.28 GiB more fixed memory.
  Above a 262,144-token context the default stays 2,048 rows, whose
  smaller attention mask leaves a 1M conversation its state (there 4,096,
  capped to 4,024 rows, fixed 2.14 GiB more). Any DeepSeek chunk is now also capped
  where that mask fits the kernel's 32-bit strides (13,528 rows at a
  262,144-token context, 4,024 at 1M); wider chunks refused a deep
  prompt's last chunks.

- DeepSeek fast prefill fuses eligible Q-head normalization and rotation,
  preserving native F32 arithmetic without a normalization intermediate.

- DeepSeek's fast wide prefill combines its six expert outputs in one F32
  kernel with the original multiplication and addition order; unsupported
  shapes and reference plans keep their ordinary operations.
- DeepSeek fast production prefill with the measured Q4_K head computes
  only its frontier head row, while retaining every DSpark feature row;
  reference, verify and scoring paths keep their requested heads.
- DeepSeek count-based HCA attention retains the ordinary MMA path;
  selected-list CSA and window attention keep shared sparse gathers.
- Qwen3.8's small-output MXFP8 verify products use measured GB10 warp
  schedules, preserving their arithmetic and adding no workspace.
- DeepSeek fast prefill can share sparse KV gathers across eight queries
  and expert input preparation across gate/up products, and use compact
  expert tile lists from 2,048 rows, retaining F16 caches and the original
  quantized weights. Primitive/reference plans keep their original
  dispatch choices.
- Models default to 262,144 tokens of context (was 8,704). DeepSeek V4
  Flash accepts up to its trained 1,048,576-token ceiling; Qwen3.8 Flash
  Next remains capped at 262,144, checked before model allocation. Growing
  state remains subject to the physical memory guard. The chat route accepts
  bodies up to 16 MiB and message text up to 8 MiB, with `max_tokens` parsed
  up to 1,048,576; its aggregate intake bounds and prefill chunk policy stay
  unchanged. Schema version remains 2.
- Qwen3.8 greedy MTP decoding chooses depth two or three from acceptance;
  state restore preserves the schedule. Draft confidence is computed only
  when requested. The experimental importer can prepare a selected BF16
  draft head and original token-ID map from an external vocabulary list.
- Sampling with `top_k = 1` uses the greedy path, including speculative
  verification, avoiding candidate selection and random draws while keeping
  parameter and logit validation and the same token choices.
- DeepSeek V4 Flash's per-token cost no longer grows with the
  conversation: its window cache is a ring of the window and a prefill
  chunk, its attention reads only each token's window and the indexer's
  selected (or HCA's visible) compressed rows, and its indexer scores on
  tensor cores and selects deterministically. Through the runtime on a
  GB10, prefill runs at 471 / 466 / 445 tokens a second and plain decode
  at 21.6 / 21.2 / 20.5 at 32K / 64K / 128K tokens of context (before:
  333 / 230 / 154 and 14.7 / 10.8 / 7.1); a long prompt now repeats bit
  for bit, and its greedy tokens may differ from the previous build's at
  near-ties. At `context = 262144` it maps 3.5 GiB beside its weights
  (was 20.4), and with its DSpark drafter it now starts there (it was
  refused above 143,360).
- The runtime's start keeps 6 GiB (was 4) beside the largest model's
  weights for memory the node does not count, and also counts the
  largest chunk inputs a model builds on the host; a configuration that
  started within 2 GiB of the old limit may now be refused, with a
  message naming both.
- Sampling (temperature above 0, the chat route's default) no longer sorts
  the vocabulary for each token: a draw takes 0.45 ms instead of 5.9 ms at
  DeepSeek V4 Flash's vocabulary and 0.87 ms instead of 11.9 ms at
  Qwen3.8's, on a GB10, speculative verification included. A seed still
  draws the same tokens every time within a build, from the same
  distribution, but may draw other tokens than the previous build did.
- On the chat route, a client that shuts its sending side after a whole
  request now gets its response (a stream starts at once; a non-streaming
  response on HTTP/1.1 is preceded by an interim `102 Processing`), where
  before the request was cancelled; a client that closes
  its connection still cancels. A connection kept alive between requests
  no longer keeps its last request's body or response allocated.
- The runtime prefills in wider chunks by default, chosen per model
  (DeepSeek V4 2,048 rows, Qwen3.8 4,096): an 8K-token prompt prefills
  1.48× (DeepSeek) and 1.78× (Qwen3.8) as fast as in the 512-row chunks
  before, for about 1.4 GiB more workspace. `[models.<name>]
  prefill_chunk` sets a model's chunk; it is capped at what the model
  allows at its context, so every context the configuration accepts
  starts (at 512, DeepSeek was refused and Qwen3.8 with its MTP drafter
  failed at startup).
- The chat route no longer ends a request after a fixed 600 s, which
  failed healthy long prefills: a request fails only when the model
  backend makes no progress (no swap, prefill chunk or decode step
  ending) for `[client] stall_seconds` (default 120), with a 504 before
  the headers or an in-stream error after; the backend is then reported
  unhealthy (in the log and `systemctl status`) and requests get a 503
  until it makes progress again. A stream has no deadline; a
  non-streaming request's is scaled to its work at the model's
  `prefill_floor_tok_s` and `decode_floor_tok_s` (100 and 5 by default),
  three times over, at most `[client] deadline_cap_seconds` (4 hours). A
  stream waiting in the queue no longer runs out of time there. The
  configuration's schema version stays 2 (new keys).
- The chat route now ends a request whose client left, whose deadline
  passed or whose runtime is stopping between prefill chunks (and after a
  swap), not only once generation starts; the service keeps serving, and
  the conversation keeps the chunks that ran, so a retried request
  continues from them.
- Qwen3.8 Flash Next no longer slows with context: it caches each
  block's indexer key once, selects its attended cells on the GPU at any
  depth, and attends those 2,051 cells alone instead of every cell. Through
  the runtime on a GB10, plain decode is 26.8 / 26.0 / 24.4 tok/s at 8K /
  64K / 256K (before: 27.4 / 17.1 / 6.8) and prefill 2,314 / 2,359 / 2,178
  tok/s (before: 2,320 / 1,367 / 487). Its selection now repeats bit for
  bit at any depth, speculation with its MTP drafter works to its
  configured 262,144 (it was refused above 32,768), the prefill chunk
  stays 4,096 rows at every context (it was capped at 2,040 at 262,144),
  and at 262,144 the memory it reserves falls from 24.7 to 11.1 GiB (its
  peak from 101.2 to 84.7 GiB). Greedy tokens may differ from the
  previous build's at near-ties.
- Qwen3.8 Flash Next's plain decode is 5–8% faster (its recurrent state
  updated in place, and fused and clustered one-row kernels); its greedy
  tokens may differ from the previous build's at near-ties.
- Qwen-Image-2.1 generates about 8% faster (33.4 s against 36.2 s at
  1,024², 40 steps, weights resident, on a GB10) with the same BF16
  numerics (pinned cuBLASLt products, fused norms and attention,
  implicit-GEMM VAE convolutions, a CUDA graph per denoising step), its
  operations run through a plan bound against the implementation
  registry; its pixels differ from the previous build's in the last bits
  of the VAE's convolutions (still within the bounds of diffusers' image).

### Security

- chat JPEG decoding moves to libjpeg-turbo 3.2.1, its latest release, from 3.1.4.1 (slice T9) (`third_party/{sources.lock.json,patches/libjpeg-turbo/,README.md}`, `src/chat/{CMakeLists.txt,image_decode.h}`, `NOTICE`, `docs/licensing.md`). 3.2.0 and 3.2.1 fix memory-safety bugs in the libjpeg API (a buffer overrun in cropped decodes of crafted 4:2:0 JPEGs with merged upsampling, RGB565 and 12-bit quantizer overruns, wrong scanline skips), on paths chat's decode (no crop, skip, RGB565 or quantization) does not take, and in the TurboJPEG image loaders, which it does not build; the release notes claim no speedup on Arm or x86. The lock now tracks the latest release instead of the version Pillow bundles (D-121, owner 2026-11-07). Decoded pixels are unchanged: every committed JPEG still decodes to Pillow 12.3.0's bytes at full and every reduced scale.
  - The build compiles upstream's libjpeg API library (`jpeg-static`) as `llmp_libjpeg` instead of the TurboJPEG library, which chat never called: the TurboJPEG API, its BMP, PPM and PNG readers and writers and the zlib and libspng copies 3.2 bundles for them are no longer built or kept. The component's license is now `BSD-3-Clause AND IJG AND Zlib` (no PBMPLUS-noticed PPM reader). Images' media keys (`chat::kImagePixelsIdentity`) name the new version, so state kept across the upgrade is not reused.

### Removed

- Round-4 remediation (slice 0, 2026-11-03), summarised; the record is the "Round-4 remediation" section of `docs/m35-record.md`:
  - **Removed** the per-family media, decision, embedding, vision, speech and drafter pipelines from production (`src/model/{clef,embedding,vision_encoder,speech,video,audio,drafter}_pipeline.*`), `Llm::ClefDecisionHead` and the speech, transcription and video `Served` hooks, the `conv.dynamic` and `head.lilicorr` components and the DFlash2 candidate selector, and the deleted pipelines' test-support twins and "PyTorch reference" tests, whose expected values had no committed generator (slices 0c, 0g). Entries below that announce them are marked superseded.
  - **Kept as a test oracle:** the Clef `JointSchemaHead` graph, now checked against upstream float64 `JointSchemaHead` outputs written by `tools/reference/clef_head_golden.py` (head arithmetic on synthetic inputs, not a served model).
  - **Fixed:** the portability boundary check's global allowlist of derived tile sizes became per-file `FILE_CONSTANTS` and its constant-expression and quotient-comparison holes were closed, with the five DSv4 gates restored to named geometry constants (0a); D-128 returned to `proposed` and rule citations of it were dropped (0b); retained MP4 results no longer force memory past capacity (0e); `ChooseWaveConfidenceBudgets` and the tripwire metrics left production libraries (0f); image-component configuration arrays are classified by parent key (0k); partition numerics and the pinned-host registry have tests (0j).


- Kept conversation records of version 1 (the M3 runners' one spill file a
  slot) are no longer read: such a record is refused and its files
  discarded at start; version 2's records read as before (D-112 as
  amended).
- `Llm`'s per-request state interface beside its per-branch one: a model
  implements the per-branch interface alone.
- The legacy GGML plan caches and graph runs (`engine/planned.h`,
  `engine/graph_runs.h`), unused since the per-family runners went.
- Serving prepared-artifact format version 0 (D-118): a configured target or
  drafter of v0 is refused at registration with "re-import its source
  checkpoint with `llmp import SOURCE --store DIRECTORY` and configure the new
  artifact ID". Re-import each v0 artifact from its source (the published v1
  IDs are in [model-support.md](docs/model-support.md)); nothing is migrated in
  place. The Qwen3.8 GGML-experts v0 artifact has no v1 import and is no
  longer served. The per-family
  profiles and tensor binders, and the v0 spec synthesis behind them, are
  deleted; `llmp import` produces the same v1 artifacts as before. The
  Qwen-Image composition is unchanged until its own migration.
- The per-architecture diagnostic selectors: `LLMP_DIAGNOSTIC_COMPONENT_QWEN`
  and `ServingOptions`' `diagnostic_component_solo` and
  `diagnostic_component_all` (with their "diagnostic shared alias" log
  lines) are gone; `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES` and
  `LLMP_DIAGNOSTIC_NODE_CAP_BYTES` remain the funded diagnostic pair on
  their own. The DeepSeek-named prefill overrides become the shared route's
  `prefill_lookahead`, `prepare_state` and `state_only_prefill`, which now
  apply to every shared-route model (Qwen3.8 too, not only DeepSeek), and
  `gemma3_trained_max` the generic `trained_max_context`, all internal. The
  service logs a "serving final" line for every LLM in place of the
  per-family ones.
- The internal Gemma 4 diagnostics of `ServingOptions` (`gemma_joined`,
  `gemma_row_invariant`, `gemma31_production`, `gemma26_production` and
  the prepared-state switch, with `RunService`'s matching parameters and
  its "Gemma diagnostic" log lines) go with the M3 Gemma 4 class, runner,
  assistant and graph builders they controlled, deleted now that Gemma 4
  26B-A4B and 31B and their assistants serve on the shared engine (D-107);
  absent from the configuration and the command line, they affect no
  setting. The recipes they selected are the `gemma4` mapping's policy
  rules, whose prompt chunk (1,024 rows for the 26B-A4B and 256 for the
  31B within a context of at most 8,192 and four slots) serving takes
  where no setting overrides it. The internal Gemma 4 benchmarks
  (`llmp_gemma26_*`, `llmp_gemma31_production`, `llmp_gemma_owner_c4`,
  `llmp_gemma_joined`, `llmp_gemma_prefill`, the attention, dense-FFN and
  assistant-fixture captures and the rest built on those classes) are gone
  with them.

- The internal Gemma 2 and Gemma 3 diagnostics of `ServingOptions`
  (`gemma2_*`/`gemma3_*`: owner and flexible owner prefill, shared Q8,
  prefill lookahead, capture ahead, prepared state and host masks, and the
  `component_engine` set; the settings hook `gemma3_trained_max` stays) go
  with the M3 classes they controlled, deleted now that both models serve
  on the shared engine (D-107); absent from the configuration and the
  command line, they affect no setting. The internal
  `llmp_gemma2_probe`, `llmp_gemma3_probe` and the other Gemma 2 and Gemma 3
  runner probes built on those classes are gone with them.

- The temporary complete ds4 prefill reference (the `llmp_ds4_complete`
  benchmark and its original cache, HC/norm, compressor, repack, product,
  indexer, sparse-attention and router/FFN stages, weight preparation and
  state layout) no longer builds into llmpalooza's libraries; production keeps
  the original output-A and F16-Q token-tile HCA cores it selects. Commit
  `ec8af04` holds the rest
  ([report](docs/experiments/ds4-complete-plan/README.md)).

- The DeepSeek V4 model settings `prefill_outa_hca` and
  `prefill_outa_hca_partial` are removed from the configuration, the settings
  listing and the example configuration. Nothing consumed them once DeepSeek
  moved to the shared engine (an override already refused DeepSeek at start); a
  configuration that names them is now refused as an unknown setting. The
  output-A/HCA prefill is the fixed production form, and the calibration
  fingerprint keeps its `prefill_outa_hca=true/true` token so existing records
  stay in force. Pre-1.0 minor-release break (D-062).

- The legacy DeepSeek V4/DSpark runner (`Dsv4Runner`, its plans and graph
  builders, the `Dsv4` serving class and the M3-era DeepSeek harnesses) is
  deleted with G4d. Its internal `ServingOptions` flags
  (`diagnostic_plain_device_tokens`, `predicted_prefill_hints`,
  `prefill_output_intent`) and the `LLMP_DIAGNOSTIC_COMPONENT_ENGINE` selector go
  with it: the funded diagnostic tuple
  (`LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES`, `LLMP_DIAGNOSTIC_NODE_CAP_BYTES`) now
  selects every component pipeline, and `LLMP_DIAGNOSTIC_COMPONENT_QWEN` keeps
  its narrower scope. None is in the configuration or the command line.

### Fixed

- Universal AArch64 CUDA builds keep host lookup tables within reach of their
  data, preventing a startup crash when embedded GPU code exceeds 2 GiB.

- **M3.5 closeout & full-repo audit remediation (`RV-1`..`RV-5`, `IC6`):** fixed pipelined decode deadlock and Qwen-Image batching geometry reclaim (`77836a79`); fixed FA2 sparse/overflow, BlockMix FMA, decode/I16/affine/GDN kernel bugs, and MXFP4 E8M0 scale handling (`7866f66d`, `3bbd3a8b`, `a1757249`); guarded non-finite HTTP responses, invalid expert IDs (NaN guard), lazy SSM arrival counters, Messages `tool_result` images, `LTX-2.5` step/finish charges, PyTorch pickle/regex bounds, and `PleRowReadAhead::Cancel()->Wait()` drain (`d93f28e1`, `b6f93750`, `c0716b64`, `54c2a961`).
- A server configured with more slots than an owner-scoped numerical record's owners (the ModelOpt NVFP4 expert intermediates, MXFP8 product inputs, GDN BF16 and HC intermediates, TF32 products: four owners) no longer loses that record's grants; it takes the rows the record measured, as a four-slot server does (slice ORN-DEC). Ornith 1.5 35B-A3B NVFP4 at 12 slots: C1/C2/C4 decode 1.19x/1.24x/1.30x (81.7/122.1/167.4 tok/s, 1.05x/1.04x/0.94x of vLLM v0.33.0), and its solo outputs now equal the 1-slot server's.
- Whether an EXL3 decode plan records a CUDA graph no longer depends on whether an EXL3 kernel ran before the plan was bound (slice XM3c): the lock area's one-time zeroing is queued by the first eager run or just before the first graph replay, never inside a recording, and an EXL3 launch refuses use off its device-driver thread. Same kernels and outputs; serving speed unchanged ([report](docs/experiments/m35-xm3c/README.md)).
- In a mixed prompt/decode wave (the diagnostic `LLMP_DIAGNOSTIC_MIXED_CAUSAL=1`, slice XM9), a request decoding without a draft beside a speculating one read its device-chosen token as a logits row and failed; `tools/arrival_bench.py` measures arrivals during decode (whole-run throughput, first tokens, decode stalls).
- LongRoPE (Phi-3.5) chooses its short or long factor table by the slot's context, as llama.cpp and vLLM do, not by each step's length (slice F9a): a prompt that crossed the original context mid-prefill had its earlier keys on the short table and later queries on the long one (PPL +1,606% against llama.cpp on a 9,216-token prompt in 512-row chunks; within llama.cpp's own spread now). A model served at a context above the original one uses the long table for every position, so short prompts do too, as in both references.
- A dedicated node pool no longer grants a host or pinned-staging charge beside empty handles whose release the device-memory provider refused (slice Flake2): when the backing lane refused the shed before the charging thread took its mark, the refusal was taken as older than the shed and the charge went past the budget; the mark now counts refusals from the charge's own rebalance on.
- Llama 3 RoPE accepts equal low and high frequency factors (Llama 4's HF `rope_scaling`): a step with no smoothing band, as HF computes it; the IR and GGML checks refused it. A step whose graph refused an earlier node now reports that node's error instead of a missing shared-state message.
- Llama 3.3 70B's act-order compressed-tensors checkpoint (RedHatAI W4A16) imports and runs (slice F11) (`src/import/normalize.cc`, `src/tokenizer/hf.cc`, `src/kernels/ggml/mul_mat_cublas.cu`):
  - compressed-tensors `weight_shape` companions are checked against their weight's `[N, K]` and published with a receipt, where every pack-quantized import failed "part publication source disposition coverage";
  - a `tokenizer.json` that ships `truncation` or `padding` (encode-call settings transformers and vLLM override) is no longer refused;
  - F16 cuBLAS products accumulate in F32 and write F32 on the GB10, where upstream GGML accumulates and rounds them in F16. An F16 output head's logits were 0.024 nats from an FP32 forward on Llama 3.3 AWQ (RE-073). This changes the outputs of served models with F16 cuBLAS products: Qwen2.5 0.5B FP16 (prefill 7% faster) and DeepSeek V4 IQ2_XXS, both within their quality gates against FP32 transformers and llama.cpp; their frozen pins are re-recorded (`tests/unit/data/v1_frozen/{qwen2_fp16,dsv4_iq2xxs}.json`).
  AWQ, GPTQ and compressed-tensors Llama 3.3 import and run but are not approved or served: GPTQ and compressed-tensors pass quality against an FP32 truth, AWQ does not, and all three are about 60% slower than vLLM in 8K prefill and C4 decode ([report](docs/experiments/m35-f11-llama33-70b/README.md)).
- A block drafter's injection projection and norm were built under the framework's component after its feature taps were read, so they could take no numerical grant (`src/components/step.cc`; slice D3a-h remainder).
- `tools/reference/logits.py llamacpp` no longer fails after a complete run when llama.cpp's log holds bytes that are not UTF-8 (slice D3a-h).
- DeepSeek V4's sparse prefill attention is as fast as on GGML v0.6.0 again: the F16-query D512 copy divides empty rows by a safe sum, and GGML patch 0019 drops the 16-row `ldmatrix` index remainder, so the register-bound kernel spills as before (D3a-g) (`src/kernels/ggml/fattn_mma_q16.cuh`, `third_party/patches/ggml/0019-llmp-ldmatrix-x4-index.patch`). The I16 products run in passes over rows and outputs chosen from a measured table by K, outputs and rows, issue all of a step's loads before its products, and pack short rows (K at most 1,024) of several outputs into one block, every schedule with `Dot<1>`'s bits (`src/kernels/decode/i16_products.{h,cu}`); `llmp_vecq_bench --i16 1` times them against llmp.vecq and GGML's MMVQ and checks each schedule's bits. Against GGML v0.6.0 on the GB10, Gemma26 and Gemma31 decode 0.9–1.9% faster and the Qwen3.8 GGUF 1.9–3.3% faster at C1/C2; gpt-oss C4 decode is still 3.0% slower (in its MoE expert kernel, which depends on the reply content) and DeepSeek V4 decode 1.7–4.1% slower, its Q8_0 attention products still on the exact-F32 vector kernel (slice D3a-g, `docs/experiments/m35-d3a-ggml-v090/README.md`).
- The header check reads JSON with its string escapes decoded and classifies `.wav` inputs and `.mjs` scripts; the 36 header problems on main (sidecars beside commentable TOML, multi-line Markdown headers, a missing `passage.txt` sidecar) are fixed, and `src/kernels/ggml/llmp_fused.cu`, whose GDN kernel is written from upstream's `gated_delta_net_cuda`, carries GGML's MIT notice beside Apache-2.0 (slice D3a-f) (`tools/llmp_headers.py`, `docs/licensing.md`).
- Requalify the Qwen-Image pixels and Qwen2 EXL3 numerical/state checks omitted by the GGML v0.9.0 update against independent references; preserve image-quality bounds and exact same-binary checkpoint/spill continuation checks (`docs/experiments/m35-d3a-ggml-v090/`).
- GGML's vector flash attention no longer reads its queries before the kernel that wrote them finishes (slice X3) (`third_party/patches/ggml/0017-llmp-pdl-ordered-copies.patch`, `tests/unit/ggml_pdl_order_gpu_test.cc`). Under programmatic dependent launch, with two or more query rows a step, the even rows read stale queries wherever their producer launched straight into the attention: Gemma 4 E4B's KV-shared layers in decode-shaped prompt chunks and verify steps.
  - Gemma 4 E4B's five gated GGUFs (Q8_0, Q4_K_M, BF16, qat UD-Q4_K_XL, google qat q4_0) are approved again at C4/8K after a re-gate on the fix (`src/runtime/approvals.cc`); E2B is not (its flash-attention-on PPL, F16f).
  - New gates of the raced shape: `GgmlPdlOrderTest` and `KvSharedVerifyEquivalenceGpu` (E4B's 4- and 8-row verify against llama.cpp's ubatch-4/8 statistics); `tools/pdl_audit.py` lists any memory access a CUDA build schedules before a kernel's PDL wait.
- a serial request whose default slot could not get room for its initial state ended in a 500 and stopped the runtime (slice T4) (`src/engine/{paged_node.h,paged_node_requests.cc}`, `src/runtime/{serving.h,serving.cc,service_backend.h,service_backend.cc}`, `tests/unit/weight_files_serving_gpu_test.cc`): the request's lease was refused for room before it opened, and the chat and literal-completion routes treated that as a node failure. It now has the node's reclaim order free what it fell short and opens again, as the other capacity paths do; refused still, the request is answered 503 `capacity_refused` and the runtime goes on to serve the next one. The long-context benchmark's artifact pin moved to the current DeepSeek import (`benchmarks/long_context_tasks.h`), and `ggml_step_program_gpu_test` links under `cross-tsan` again (its allocation counters are not built there).
- A dedicated node no longer runs out of host memory when a large charge lands outside its pool (slices G3, G3b, G3c) (`src/engine/{paged_node.h,paged_node_accounting.cc,paged_node_regions.cc}`, `src/scheduler/{scheduler,services}.{h,cc}`, `src/runtime/{serving,serve_commands}.cc`, `src/providers/fake/`, `tools/{speed_gate,k1_quality}.py`, `tools/tests/{test_speed_gate,test_k1_quality}.py`, `tests/unit/memory_modes_test.cc`, `docs/experiments/m35-gpt-oss-120b/` section 4c):
  - **Fixed:** gpt-oss-120b's GGUF died on its first step at prefill chunks of 6,144 and 8,192 rows (and, by chance, not at 5,120). The kernel's OOM killer ended it. In dedicated mode the node pool holds the budget's headroom as host memory, and pinned staging or a host payment was allocated before the pool had released the handles that charge displaced: the scheduler shed them only at its turn's end, and the lane released them later still. A scoring chunk's outputs (4.9 GB at 6,144 rows, pinned and host) then exhausted the host. A charge outside the pool now waits for those releases before its memory is allocated, and pinned staging is charged before it is allocated. Both widths now complete, and their depth scores pass the llama.cpp gate (0.538 and 0.560 against 0.563).
  - The measurement harness (`speed_gate.Service`, `k1_quality`) now records a runtime that died before it was stopped. The signal goes into the result, to stderr and at the end of `runtime.log`, with a pointer to the OOM killer for SIGKILL. The runtime cannot log a SIGKILL itself. Such a death, or any exit other than a clean one on SIGTERM, now fails the speed or quality run.
  - a charge waits only for its own sheds (and a refill landing past the headroom), never for the pool regrowing within it; a shed the provider refused refuses the charge (a forced one stands); the wait runs under the node's patience, so a hung lane cancels it; the waits are counted (`pool shed waits:` at teardown, `shed_waits` in the swap table's JSON).
  - `speed_gate.py --sample SEED` samples every request with a fixed per-prompt seed, so each step pays its host outputs (the chat route takes no logprobs).
  - speed against main `f7e3f5d4` (two ABBA blocks, sampled, dedicated mode): prefill is unchanged (within ±0.3%), but decode is slower: Qwen3.8 GGUF C2 by 1.9–2.5% and gpt-oss C4 by 0.8–1.6%. A pre-registered 256 MiB shed slack removed every wait without recovering decode, so it was not adopted; follow-up G7 owns the gap (the per-step shed-and-refill churn). The swap table's first output after a swap is unchanged.
- Two use-after-free bugs found by the aarch64 ASan/UBSan CPU set (slice X1) (`src/engine/{ple_rows.{h,cc},model_runner.cc}`, `src/import/{checkpoint.h,readers/pytorch_zip.cc}`, `tests/unit/{model_runner_test,import_test}.cc`):
  - **Fixed:** a row table's read-ahead kept a pointer to the step's read plan. When the reads stalled, it outlived that plan, and the harvest that ended the stall read the freed plan. It could then submit reads from whatever reused that memory into the landing. The read-ahead now owns its reads, with room reserved at setup.
  - **Fixed:** a PyTorch zip checkpoint's tensor `dtype` pointed into the parser's freed pickle tree. It now names the reader's static storage-type name.

- Owned-region growth and retirement retain warmed pool handles while their
  catalog charges overlap physical transfers, avoiding release/recreate churn.
  Pressure drains still release backing and transfer credit never funds refills.
- Image import funds retained metadata, ignored descriptors, JSON parsing and
  flattened keys before allocation; text descriptors are priced before synthesis,
  and scalar-only recipe lookups are included in the work bound.
- Large streaming requests validate their model and context before sending an
  SSE success response, including clients that half-close while parsing.
- Chat output pays for fixed state and the next causal unit instead of
  `32 * max_tokens`; paused output retains its paid capacity, and a growth
  refusal preserves the completed prefix without failing peer requests.
- Qwen3.8's MTP drafter writes its own cache for every prompt row again, as
  each prompt chunk commits, so its attention reads the prompt as the target
  saw it. Since the repeat-pending ledger's removal those rows had stayed
  stale, which cut drafts accepted on 8K prompts from 79% to 51% and native
  decode by 21–31%. Acceptance now equals M3.6's, and decode is back at or
  above M3.6 at C1, C2 and C4.
- Prefill lookahead no longer records a prompt's remainder or tail chunk
  ahead (it ran once, and recording it held the device about 110 ms before
  Qwen3.8 GGUF's first token), and a speculative cohort's last prompt unit
  builds ahead only the ready cohort's continuation instead of every later
  exit's, joined with the decoding peers only when the verify width is fixed
  (Qwen3.8 native C4 prefill built a hundred extra plans its adaptive-depth
  waves never used). The MTP drafter's prompt catch-up is planned beside
  each chunk.
- A running node no longer refuses a fresh plan's execution metadata
  (its report inventory, a source's construction) because the physical
  availability reads low: once the node has started, that growth is judged
  against the execution budget like a plan, and what does not fit asks the
  reclaim order first. The budget already sets the 6 GiB margin apart and
  the dedicated pool fills its headroom, so the old physical check refused
  Gemma 3's near-8K swap beside Qwen3.8 with 35 GB of the budget free.
- The serving start's memory guard, its budget and the pressure trims no
  longer read memory freed by other work as taken: availability counts the
  free pages the kernel keeps on its per-CPU lists, which MemAvailable
  omits (12.4 GB of them after a burst of large allocations refused a
  DeepSeek V4 start, RE-052); page cache was measured not to lower it.
- A turn checkpoint keeps the drafter taps' bookkeeping beside its state,
  so a conversation continued from one drafts from the same features as
  before (acceptance only; tokens were already exact).
- A required or named tool call's name no longer judges the whole
  vocabulary when the greedy argmax is refused: the masked argmax is the
  first allowed token among the row's leading ones (the same token; about
  16 ms a step less on Qwen3.8's vocabulary).
- A model whose output head has more rows than its tokenizer has tokens
  (Qwen3.8's NVFP4/MXFP8 checkpoints: 248,320 rows, 248,077 tokens;
  Qwen2.5's EXL3 fixtures: 151,936 and 151,665) no longer lets the padding
  rows win a choice or take probability: host greedy and sampled choice,
  speculative verdicts and `logprobs`/`top_logprobs` read only the
  tokenizer's tokens, and the device's greedy argmax (decode, verify and
  drafts) reads only the tokenizer's rows, so such a model keeps device
  greedy choices everywhere, joined prompt-and-decode waves and plans
  without retained head rows included. Logit rows keep the head's width;
  the start logs the bound (RE-050).
- The IR's unfused top-k selection is repeatable: `llmp.top_k.stable`
  keeps the lower index among tied values where GGML's radix select chose
  by thread timing, so Qwen3.8's and DeepSeek V4's selections outside
  their fused plans repeat run to run (RE-031).
- `llmp import` accepts a dense Gemma 4 transformers checkpoint: a key the
  mapping reads that a config states as `null` (`text_config.num_experts`,
  `top_k_experts`) is read as absent rather than refused as mistyped where
  no value can stand in for it (a required key, or a gate's); a null whose
  absence would select a default, another key or a component's default
  (`max_position_embeddings`, `partial_rotary_factor`) is still refused.
- `llmp import` reads only a model sub-config's leaves (`text_config.`,
  `vision_config.`, `audio_config.`) as the shared provenance keys of the
  same name; a leaf of any other `<name>_config` (a router's `top_k`) that
  the mapping does not read is refused instead of passing as a generation
  default.
- `llmp import` publishes faster: one parallel read of each written shard
  computes its file and chunk digests (the four read-backs and five hash
  passes of the output are now one read and the source stream), and
  re-importing an existing artifact no longer re-reads its payload (it is
  structurally verified; payload deep verification is install-time work).
  On `spark-b` a 18.8 GB Gemma 4 31B GGUF imports in 21.1 s (86.8 s before)
  and re-imports in 21.3 s (94.9 s), the 106 GB Qwen3.8 MLX target in 276 s
  (1,016 s) and the 31 GB Qwen-Image pipeline in 66 s (138 s), each the same
  payload as before. The store's import lock is
  taken before planning, so a second import into the store fails at once
  (D-116 as amended 2026-10-26).
- A safetensors, MLX or EXL3 config key the mapping neither reads nor
  classifies is refused instead of being kept as unread provenance, except
  one shared list of provenance keys (framework options, tokenizer and media
  token ids, generation defaults); image components' `config.json` keys are
  classified the same way (D-125 as amended 2026-10-26).
- `--reuse-component` also requires the artifact's planning mapping, its
  version and the import options to match, and no recorded fold or relayout;
  image component manifests now record their mapping (re-import an image
  component to make it reusable; its ID changes, its spec does not; D-109 as
  amended 2026-10-26).
- The importer's role-driven transforms (GDN head tiling, convolution and
  shared-gate squeezes, row-interleaved tables, expert projections) are
  declared by the component catalog, and expert tables are classified by the
  selected mapping alone, never by scanning every registered mapping.
- A model with `kv_cache_encoding = "q8_0"` starts again: its numerical
  admission accepts the alias's Q8_0 K/V encoding of the admitted spec instead
  of refusing "numerical semantic identity differs from the admitted spec".
- A state snapshot's restore keeps which positions the drafters' feature taps
  hold, so a speculative continuation after it drafts, and so computes, exactly
  as the unrestored one: the swap table's DeepSeek → Qwen3.8 8K continuation
  is exact again (15 of 16 logit rows differed since the drafter-progress
  ledger's removal).
- Output already generated is host-only work: a cohort whose members only
  wait for their clients to read no longer swaps its model back in (or fails
  a finished reply when that swap is refused), a member whose generation is
  complete no longer pauses for a model switch, and a reply's last tool call
  and held text are finished on both paths even when it yields its place
  (they were dropped, or left unsent, on a yield after the final decode).
  A model turn now ends for another model's request waiting anywhere in the
  queue, which then runs as the substitute, not only one at its head.
  `POST /llmp/v1/memory/release` is no longer refused with 409 the moment
  work runs: it waits at most until the running turn ends (or the cohort
  sooner), runs there if the node is idle and is otherwise answered 409,
  holding no request back meanwhile (D-124 as amended 2026-10-26); it is
  also answered 409 when only a request waiting for its client to read
  holds state.
- A stop string matched after a tool call now reports `finish_reason`
  `tool_calls` (it reported `stop`).
- Kept conversations (D-105): a record dated after now (a clock behind at
  boot) is kept, dated now, instead of deleted, and `llmp.service` starts
  after `time-sync.target`; a record this start cannot read for want of its
  own resources (no `/proc`, descriptors or memory) keeps the model's kept
  conversations for a later start instead of deleting them; a record's commit compares the file it wrote by its open
  descriptor and leaves no temporary file holding a conversation's tokens
  when it fails. A lock file the runtime cannot write is used (flock needs
  no write access), no longer refusing the start.
- Startup's parser loan is the larger of its two phases (artifact facts,
  then chat readers), about 9.4 GiB instead of their 17.8 GiB sum, so two
  models start under a 16 GiB budget cap again. Shared mode's budget floor
  now holds the conversation state the running requests hold, measured as
  it grows, beside the largest footprint, and a request's growth the shrunk
  budget refuses is lent the budget back instead of failing or waiting
  (D-124 as amended 2026-10-26).
  Serial literal completions count as activity for shared mode's idle
  release, and a request deferred for a slot keeps its rendering.

- Tool calls (M3.5 review B1, B2, B5–B8, B11, B12). The output parser, the
  sampler and the speculative judge now run one incremental grammar on the
  same decoded bytes, so they cannot disagree: unconstrained auto mode no
  longer refuses tokens the parser would accept (ill-formed UTF-8, Gemma
  object-notation quoting), a constrained call that closes but cannot be
  converted is refused at once instead of running on to its token allowance,
  and any tool-grammar refusal fails only its request, never the runtime. Deeply nested generated JSON is bounded at 64
  levels and no JSON parser or serializer recurses per level, so model output
  can no longer exhaust the driver's stack. Tool-output memory follows the
  bytes actually generated instead of about 1,200 × max_tokens × the longest
  token, so requests without `max_tokens` are no longer refused or reclaim
  other models' memory for it. Llama's bare JSON calls are recognized only
  at the start of the answer (prose JSON is text), with names checked as
  they are written; reasoning the model opens itself (Gemma 4 thinking) is
  reasoning, not content, and required choice waits for it. Forced tool names
  are always text to the tokenizer, and names with control-token text, not
  UTF-8 or not NFC under an NFC tokenizer are refused (400). A cancelled,
  timed-out or stopped tool reply reports its own status, not 500
  `tool_output_invalid`. Also: `strict: true` is accepted and ignored (as
  vLLM); `tools: []` with `auto` means no tools; replies with only calls send
  `content: null`; a required or named call cut short by the token allowance
  ends with `length` instead of 500; arguments sent as a JSON string are accepted; `anyOf` and
  `oneOf` schemas convert values; a parameter left open before `</invoke>`
  ends its call; templates see each function object as sent and a legacy
  tool result's `name`; result association and name checks are linear in the
  request ([tool calls](docs/tool-calls.md)).

- Tool-call speed (M3.5 review B3, B4, B9, B10). A greedy tools request
  keeps the device's choices and verify verdict at every step with no forced
  span pending (no longer losing them for the whole reply): the host checks
  each chosen token against the constraint and makes only a refused one
  itself, from the head row the runner reads back right after the step.
  `tool_choice: none` decodes as fast as auto with the same prompt. A host
  step checks the row's argmax (or, for top-k, its leading tokens) before
  masking anything; a full mask judges plain tokens once a state and plans a
  forced span once a step. Auto without parallel calls is unconstrained until
  its first call closes. Required and named replies on Qwen3.8 decode 2.3 to
  2.9 times faster (17–20 to 39–54 tokens a second on spark-b), auto replies
  up to 5% faster, greedy outputs unchanged
  ([measurements](docs/experiments/tool-sampling-speed/README.md)). A forced
  opener now spells the template's own whitespace
  (`</think>\n\n<tool_call>\n<function=NAME>\n` for Qwen3.8), and every declared
  tool renders whatever `tool_choice` says (under `none` the sampler refuses
  calls), so a turn that changes the choice keeps the conversation's prefix
  ([tool calls](docs/tool-calls.md), D-097 amended). The forced-span
  planner's unused options and plan fields are gone.
- Each step shape is planned once and lowered once again. U6's exact-site
  recipe comparison ran on every GGML plan miss (a second discovery plan,
  then a replan and a full relowering per fused site) against a table no
  real model's site could match; it is gone from production with its
  comparison-only lowering and Bind refusals, the planned-graph copies every
  cached program kept, and the compiler-identity launcher. Dense decoders
  (Llama, Qwen2, EXL3) and Gemma 4 31B no longer stall in their first
  prefill plan; served outputs are unchanged. Measured fusion preferences
  are coarse rows keyed on device class, fused operation, implementation and
  its kernel version, operand encoding and layout and row and width bands
  ([fusion ranks](docs/experiments/fusion-ranks/README.md)); the U6 rows are
  retired.
- A speculative model's MTP drafter keeps drafting after a plain step (a
  forced tool-call span, a certain span, a plain wave): its next catch-up
  starts at the oldest feature the target's tap still holds, where it was
  refused for the rest of the reply. The device greedy verify stops its kept
  drafts at the first stop token, a full-block verify judges only the rows
  the reply may still emit, and a complete pass schedule shrinks at the
  context's end instead of refusing the unit.
- Hang recovery (D-102's rung 2) serves again after every kind of unproven
  work: a row table whose reads stalled (once their completions land), an
  image whose stage's job was unproven, a private batch, and a copy whose
  pinned buffer the node quarantines on its stream until that stream's fence
  frees it (a snapshot store then allocates afresh, and the reserved
  checkpoint staging is reserved again). A lost direct-step fence is
  released once a later fence proves it, even after a later job on the
  stream was refused, partial fence failures
  keep every pinned buffer quarantined, and teardown fences every stream
  before freeing untagged ones.

- Qwen-Image requests are served again: binding a stored stage graph accepts
  request scalars the stage does not use, and recipe scalar names come from
  one closed vocabulary checked at import and admission. `llmp import` of a
  Qwen-Image pipeline works again (its text encoder, which has no stage
  recipe, was refused). A Qwen-Image frozen
  pixel check (`ImageGenerationGpu.PublishedCompositionMatchesFrozenPixels`)
  now runs in the standard `models` test set.

- Dense decoders (Llama, Mistral) map `rope_scaling` by type: linear scaling
  becomes a frequency scale of 1 / factor instead of being refused, while
  `dynamic`, `longrope` and other types, and a factor other than 1 with no,
  `none` or `default` type, are refused at import instead of running as
  YaRN. Llama 3 scaling beside `rope_freqs` factors is refused (it would
  apply twice).

- NVFP4/MXFP4 routed-expert tables wider than 256 scales a row (hidden above
  4096 for NVFP4, such as Llama 4 Scout's 5120) are relaid out to the scale
  atoms the grouped GEMM reads; the importer sizes its route workspace from
  the widest table.

- Physical memory modes (D-124, accepted as amended 2026-10-25): the
  dedicated pool's empty handles now stay within the budget's headroom
  (charges outside the pool, or a lower budget, give handles back to the
  system; the pool regrows lazily), so physical use no longer exceeds the
  budget by the runtime's plans, graphs and request memory. Pressure from
  outside and `POST /llmp/v1/memory/release` release the pool's handles
  first and report the provider's `released_backings`; the route answers
  409 only while work is in flight and 500 for any other failure. Shared
  mode's budget shrinks to the occupancy less the shortfall (it could grow
  under pressure before), never below the running model's footprint, and
  comes back in steps. `[memory] mode` now defaults by device: dedicated on
  unified memory (the GB10), shared on a discrete GPU, whose budget is also
  bounded by its free memory; startup preallocation is best effort and never
  refuses the start. A quick follow-up switch waits for the previous swap's
  backing releases instead of evicting cache or refusing. `[memory]`'s time
  settings accept up to 2^31 - 1 seconds or milliseconds (D-102).

- Shared attention fallbacks preserve head/token geometry, BF16 batch views,
  declared mask dtype and row extents. Supported strided scalar conversions use
  the existing native copy path with checked owner bounds. Mixed F32/F16 addition
  reads each operand in its original encoding. Authenticated staged host masks
  and Fill no longer leave phantom GPU work or unfunded tensor descriptors;
  launch-region boundaries follow actual GPU calls. Numerical refusals retain
  their original bounds ([qualification](docs/experiments/fusion-ranks/U6-FINAL-RESULTS.md)).

- Native BF16/F16 MoE shared-gate parameters now use the existing small-parameter
  F32 conversion, matching the component reference in both placements.

- Dense scalar Q8 products on GB10 use the incumbent four/eight-warp reduction
  schedule, including joined one-token rows. The registered Gemma2 screen
  exactly matches all 1,070 baseline teacher scores; broader U4 transfer and
  matched speed qualifications are complete at their documented scope.

- Native artifact and composition publication creates private files (0600) and
  directories (0700), preserving existing store and input permissions.

- Adding or removing unrelated reports no longer rebuilds unchanged compiler
  inputs; current source ownership and generated-input checks remain enforced.

- Refresh Gemma26 and Gemma31 target and paired spec metadata with their source
  sampling defaults, preserving all encoded payloads and assistant artifacts.

- Record the failed Gemma2 scalar numerical transfer screen and reopen its
  qualification, preserving the registered bounds and frozen expectations.

- Chat startup retries reuse paid construction capacity, preserve previous assets
  and reasoning settings on failure, and fund reader workspace before loading
  tokenizer or template data. Replacement admits both old and new live assets.

- Refresh the two EXL3 fixture artifacts with source sampling defaults while
  preserving all encoded tensor parts and source identities (M3.5 U3).

- Align the Qwen ModelOpt MTP approval record with its equivalent individual
  expert-scale declarations, preserving the selected head and source receipts.

- Match drafter recipes against the resolved canonical target architecture, so
  source aliases remain compatible during import, admission, construction and
  calibration. Fresh drafter component artifacts record their canonical execution
  architecture while retaining authenticated checkpoint provenance; re-import only
  drafter artifacts previously published under their parent target architecture.

- Scalar generation keeps its completed conversation prefix after a clean
  dispatch refusal, so a retry can resume without clearing proven state.

- Substitute model cohorts time-slice and preserve request continuations,
  allowing the original and other waiting models to progress (M3.5 U5c).

- Preserve Gemma 4 native RMS weights as direct scales instead of applying
  the Gemma 2/3 plus-one convention. Affected native artifacts need re-import.

- Preserve Qwen3.5-family GDN SiLU output gates through shared component graphs
  and fused kernels; keep Qwen3.8's sigmoid contract and numerical grants distinct.

- Accept both lists and named maps of Hugging Face extra special tokens, with
  the same vocabulary lookup and matching validation.

- Qwen3.5-family MLX imports preserve converter-folded RMS scales instead of
  adding one twice; Hugging Face zero-centered norms retain their import fold.
- Swap reports follow each activation's asynchronous releases across
  same-model requests, cancellation and overlapping model switches (M3.5 U10).
- Kept-state and process-lock files pin existing regular objects before I/O
  opens, including replacement identity checks; exclusive lock creation keeps
  dangling-link behavior without opening a substituted device or FIFO (M3.5 U10).
- Idle conversation and turn-checkpoint retention defaults to seven days,
  preserving state across an idle weekend within the configured spill budget
  (M3.5, D-055).
- Source-only native drafters receive startup metadata funding while target
  bindings continue to require a stored spec (M3.5).
- Direct artifact reads and buffered retries open the same pinned regular
  file, preventing pathname replacement during selection (M3.5 U10).
- Drafter continuation features survive ordinary state spill and restore
  while logical state replacement still clears them (M3.5 U10).
- IR byte addressing uses the format layer's physical block geometry, with
  vendor and device facts checked at neutral module boundaries (M3.5 U6c).
- Checkpoint and ordinary artifact readers pin regular files before opening
  them for I/O, closing pathname replacement races (M3.5 U10).
- Kernel selection scopes measured ranking data to its providing backend and
  includes that data in plan-cache identity (M3.5 U6b).
- The GGML backend validates original operands as well as fused plans, so a
  fusion cannot hide dimensions outside the backend's supported range; the
  shared IR now gets operation traits from one table (M3.5 U6a).
- Test-only paths and v0 artifact reader retired (M3.5 U2): `PlanGraph`
  (`kernels/ggml/graph_plan.{h,cc}`) and `Qwen38Commit` removed with their
  tests and `benchmarks/decode_templates.cc` moved onto the production IR
  lowering and component runners; the v0 artifact/composition reader
  (`artifact/representation.{h,cc}`, `artifact/format_map.{h,cc}`,
  `V0ArtifactSource`, `tests/unit/artifact_corpus.py`) removed and all model
  fixtures, tests and gate scripts (`speed_gate.py`, `swap_table.py`,
  `assistant_gate.py`, `k1_quality.py`) moved onto v1 artifacts; the layout
  profile renamed from `"spark-v0"` (version 0) to `"spark"` (version 1, D-121);
  `LLMP_TEST_HOLD_READS` retired from the production binary (`NodeSettings::hold_reads`
  remains for unit tests); the repeat-pending drafter ledger removed; and
  `llmp_import_fuzz` extended
  through `spec::Synthesize`, `import::Normalize`, `planner::Plan`, and v1
  artifact/composition opening with a seed corpus in
  `tests/unit/data/import_fuzz/` (`llmp_import_fuzz
  --corpus=tests/unit/data/import_fuzz --iterations=10000`, seed `20261021`,
  0 failures on `spark-b`).
- Speculative multi-slot prefill continuations (`src/engine/prefill.cc`):
  `PrefillOrchestrator::Predict` now keeps ready decode peers in `cohort` for
  speculative multi-slot continuations when `max_segments > 1`, preserves
  `min_verify` row width when `min_verify > 1`, and scopes continuation `builds`
  expansion to `!has_prompt_future`, avoiding late solo step re-captures during
  multi-turn waves.
- Engine seams for physical memory modes (M3.5 U1): `Scheduler` owns the live
  node budget (`SetBudget`/`budget`) read by `AcquireProgram`, `LiveState` and
  `PagedNode`; `[memory]` accepts `mode`, `idle_release_seconds` and
  `pressure_*` trim thresholds wired to `Server::pressure_`; `RunnerResources`
  owns one engine-side backend and stream-library factory (`DeviceBackend`,
  `StreamLibrary`), `expert_slab.cc` sizes from the format layer, and
  `tools/llmp_boundaries.py` enforces that `src/engine/` and `src/runtime/`
  name no kernel libraries (`ggml`, `exl3`, `cublas`, `cutlass`); one
  `UnprovenWork` type cleared only after a positive stream fence replaces the
  separate unproven-launch flags across `ModelRunner`, `PromptBatch`,
  `StagedExecution`, `LiveState` and `PagedNode`; `PagedNode` splits along its
  driver-thread, region, accounting and request contracts; `SupplementalJob`
  reclaims evictable extents before materializing selected experts; and
  `ChargeRuntime` and `StepTransaction::Begin` close two accounting/validation
  edge cases from U10.
- Qwen3.8 MTP drafters take their expert layout (stacked gate/up, tensor
  scales) from their own tensors rather than the target's, so the relaid
  ModelOpt drafter composes with the GGUF and MLX targets again; the MLX
  drafter import no longer refuses its pre-stacked affine experts as an
  ungathered relayout table, and composes without ModelOpt's per-expert
  tensor scales (R18's MLX MTP import had never completed).
- Hang recovery's in-place reset (D-102 rung 2) now clears a step or routed
  continuation whose end was unproven (a lost fence; a faulted launch still
  restarts), so the model serves again instead of refusing every step until
  a restart; a cooperative cohort no longer stops
  refilling or pauses its members for another model's request that has
  already left the queue; the spill budget now counts the files restored
  conversations keep for their next spill (released first when the budget
  is passed), the reclaim order prices idle state as the spill or drop it
  will actually take, a restore refused for room keeps the conversation's
  record for a restart, and a request body waiting for request memory is
  freed when its client leaves (R20).
- `llmp import` refuses ambiguous or inconsistent checkpoints it used to
  import with wrong results: an empty (zero-element) EXL3, ModelOpt or MLX
  quantization part; `tie_word_embeddings: false` without a head (Qwen2
  safetensors and every EXL3 table); an image component's tensor its mapping
  neither reads nor declares as left out; a config member named `""` (and
  dotted member names are no longer flattened as if nested); an EXL3 marker
  that contradicts `quantization_config.codebook`; an MLX
  `quantization_config` that disagrees with `quantization`; an
  hf_quant_config.json beside an EXL3 or MLX checkpoint; a pipeline file that
  cannot be inspected; and unconsumed keys in a GGUF's own architecture
  namespace, now derived from the mapping rather than a hand-kept list.
- Planner and kernel correctness from the M3.6 review: a fusion whose
  emission fails falls back to primitives instead of failing the step;
  QSA's four-section positions are a typed, digested input fact rather
  than a name; every write-set check derives from one definition (the
  mean-pool store's was mis-indexed); pitched routing ids come from a
  declared capability fact; a catalog test proves components declare
  position-dependent emission in their plan-key words; MXFP8 and MXFP4 row
  tables are no longer relaid out to a layout no kernel reads. NVFP4 block
  scales are read as UE4M3 and MX scales as E8M0 by every llmpalooza
  decoder, and `llmp import` refuses a checkpoint whose block scales are
  NaN or outside their code (bytes GGML's readers and tensor cores decode
  differently).
- Unpin runtime numerical qualifications, planner policies, kernel capability
  predicates, on-chip decode formats and importer normalizers from specific
  checkpoint receipts and model dimensions (D-123, R14–R19): derive fusion and
  kernel eligibility from component roles, operand formats/encodings and
  hardware limits; support `placement = "pre"`/`"sandwich"` across `gdn`, `mqa`
  and `qsa`, `F16`/`F32` scalar parameter folds, role-driven expert relayout,
  MLX MTP drafter normalization and single-pass interpreted chat boundaries;
  and share `BackingService` 2 MiB handle reserves across `CarryRegion` and
  `PageInRegion` while skipping redundant routed-expert catalog closures when
  all selected pages are covered by the base lease.
- Add a generic pre-norm dense-decoder mapping (`llama`, `mistral`, `qwen2`)
  with a default `ServingRecipe`, normalizing and admitting GGUF, safetensors
  and EXL3 sources. Served end to end on the shared component engine
  (`EngineLlm`, `dense_decoder_serving_gpu_test`): Llama 3.2 1B Instruct
  (GGUF `Q8_0` and `Q4_K_M`) and Qwen2.5 0.5B Instruct (GGUF `FP16` and
  `EXL3`). Mistral, and Llama from safetensors or EXL3, are backed only by
  synthetic-source normalization and admission tests, with no served
  checkpoint. Accept per-dimension `freq_factors` on normal-pairing RoPE, and pass
  each row's published index during multi-row prompt scoring.
- Prepared ordinary quantized vector products may overlap immutable-weight
  prefetch and dependent launches while preserving their quantization,
  accumulation and reduction. Dependent inputs still wait for predecessor
  completion; unsupported CUDA images retain the ordinary path.
- Compile bounded native regex split plans from tokenizer sources, admitting
  Llama 3 and additional GGUF presets. Apply shared multi-ID HF template
  postprocessors, and fund complete normalized tokenizer work and outputs.
  Image prompts derive their dropped prefix from one complete encoding.
- Prepared expert vector products preserve broadcast versus per-slot input rows,
  and fused vector GLUs preserve SwiGLU, clamped SwiGLU and GELU-tanh formulas.
  Unsupported shapes or GLUs keep their ordinary fallback.
- The measurement client retains server errors sent inside an SSE response,
  instead of replacing their cause with a missing-usage message.

- Unequal-read joined token steps admit their exact activation storage before
  state or model work, preserving cached addresses and the old request on
  clean capacity refusal instead of silently losing the joined batch.
- Numerical qualifications retain their paid construction token on every
  serving path, including sources without a declared execution domain.
  Row-invariant quantized products execute every advertised block encoding.
- Owner attention accepts equivalent singleton view strides while checking
  every live row, head and owner pitch and current backing address.
- Report selected implementations, fusions and fallbacks at model registration
  and on demand; `--debug-plans` logs detailed paid plans on cache installation
  for the service, `chat` and `swap-table` (unreleased 0.2.0; no separate
  public-surface version changes).
- Debug plan reports include every physical operand view's dtype and geometry,
  with semantic formats for mapped tensors. Successful LLM uses identify their
  installed or private plan, distinguishing execution from unused lookahead.

- Scratch planning and funding use the backend's actual lane configuration,
  so serial multiowner programs do not reserve four unused lane workspaces.
  Launch, binding and cache identity share that immutable configuration.
- Automatic fusion queries and final implementation selection require measured
  qualification for newly available decode GLUs and EXL3 paired products.
  Rewrite provenance survives graph transformations; explicit typed operations
  retain their own selection contract.
- Decode selection declares actual device requirements and expansion, honors
  vector-row policy and per-matrix batch shapes, and keys cached plans by the
  implementation set, backend identity and capture requirements.
- NVFP4 row gathers consistently produce zeros for invalid IDs; the decode
  primitive also sets its optional error flag. Shared CUDA scalar conversions
  retain an independent CPU decoder as the numerical oracle.
- Row-interleaved NVFP4 products and gathers retain their optional tensor
  scales and every stacked scale; only single-scale unbatched gathers use
  the specialized native implementation.
- Batched MXFP8 products and short-block row gathers select a decoder that
  supports their batches; NVFP4 expert products preserve separate tensor scales.
- Import native Gemma 2/3 text checkpoints using their explicit query scale
  and source norm convention, and accept explicit GGUF attention scales.
  Native SentencePiece BPE assets and equivalent Hugging Face tokenizers load
  through the ordinary artifact path.
- Resolve architecture mappings by source container, derive admission policy
  gates and vocabulary from stored specs and tensors, and bound prompt masks
  from actual state geometry. Container provenance no longer acts as an
  encoding whitelist; executable support is proved by planning. Mapping
  recipes contain no callbacks or compiled target-size profiles.
- Refuse invalid fallback parts, unused shared mapping tensors, oversized
  mapping lists and forward or cyclic stage reads; canonicalize signed zero
  and honor converter folds during mapping evaluation.

- Native imports validate structural model variants, preserve tokenizer and
  chat metadata, and retain source encodings while reporting unsupported
  runtime encodings at admission.
- New artifact identities are independent of build provenance; composition
  format v2 keeps metadata filenames under their roles, including duplicate
  tokenizer filenames. Existing artifact IDs and v1 compositions remain
  readable (D-120).
- The chat route serves a request whose whole body, with pipelined bytes
  behind it, arrived with its head and then waited for request memory
  (it was left waiting for bytes it did not owe until its inactivity
  timeout, a 408). A request's head is checked (Host, Origin, route, method,
  media type) before reading more body data, charging it or sending `100 Continue`; an HTTP/1.0 request's `Expect: 100-continue` is ignored.
- Hang recovery's last resort exits at its deadline whatever blocks (a
  drive holding a kept record's write, a log that cannot be written): the
  state keeper touches no file and logs nothing under its lock, and its
  drain has a deadline for the lock too. The ladder and the chat route log
  outside their locks. A CPU-work cancellation is no longer cleared before
  the work saw it.
- A state keeper stopped while it hashes finishes the record it is making
  instead of writing one without its turn checkpoints (whose files the next
  start then removed).
- Calibration records of two aliases of one artifact (another drafter,
  other settings) no longer overwrite each other: the record's file is
  named by its configuration too (D-103 as amended).
- Turn checkpoint files are admitted against the spill budget before they
  are written, including checkpoints held by active requests. A full or
  zero budget skips this optional cache and preserves the conversation.
  State spills count the checkpoint files too, reclaiming eligible caches
  first and refusing a spill when held files leave too little room. Admission
  counts state spilled synchronously while updating a trimmed checkpoint's
  kept record too. Captures hold disk capacity through staging and copies,
  so synchronous reclaim cannot spend it on a state spill before publication;
  failure or cancellation returns that capacity.
- A request slot's admission by memory refuses a request whose state could
  not be measured instead of counting it as none.
- A pinned drafter pairs with an unpinned target of its architecture (a
  re-quant): its own inventory is pinned, its composition checked
  structurally (D-119 as amended).
- A drafter step wholly behind its slot's committed positions is refused;
  the prefill lookahead predicts joined futures only where their heads
  match, as the steps join; a failed step quarantines only what its own work
  may have written, not what its owners owed.
- A conversation's spill record keeps each written range once, so a long
  speculative session that is never spilled no longer grows it (and the
  reclaim order's scan of it) without bound.
- Element-aligned F32 attention views and overlapping-row copies use safe
  kernel paths. Validators reject oversized EXL3 slice bounds and overlapping
  pointer tables, and check DeepSeek routing and vector-product bounds.
  Failures after work was queued fault the device context (CUTLASS grouped
  and MXFP8 products, multi-launch EXL3 linears). Flash attention accepts
  long-context masks whose unused head stride exceeds 32 bits, and argmax
  accepts more than 65,535 rows.
- A smaller `draft_vocab` override now uses the same composed model identity
  during settings resolution and runner construction.
- On-demand row gathers use 64-bit byte offsets from planning through CPU and
  GPU execution, removing the 4 GiB landing-buffer limit.
- Shared partition planning places and budgets side sources and residual
  mixing components alongside the model's layers.
- Parallel routed feed-forward blocks apply the shared branch's own clamp
  limit, including when it differs from the routed experts' limit.
- Image decoder graph bounds follow the configured number of levels instead
  of assuming five.
- Quantized product optimizations are independent planner choices, so a
  model can use them without selecting unrelated DeepSeek operations.
- Component planning can enable indexed compressed-attention masks alongside
  dense, borrowed and QSA attention without reading another component's
  parameter schema. Other attention masks keep their ordinary behavior.
- The fused output-A projection keeps unsupported group geometries, rotation
  offsets and frequency inputs on the primitive path instead of aborting or
  changing the requested arithmetic.
- Native checkpoint admission takes expert counts and affine quantization
  parameters from the approved inventory instead of hardcoding Qwen3.8's
  values. Source, spec and complete tensor-inventory approval checks still
  apply; this does not qualify additional checkpoints for serving.
- A node whose shared workspace fits beside its largest model's weights
  maps it resident at the start again, as one region, and pages it with the
  active model only when it does not fit (the start logs which and why).
  Backed during each activation's page-in, the workspace could run the
  image's denoiser 1.7% slower on average, and up to 5%, on a host whose
  page cache was full.
- Gemma 2 prefills at the M3 speed again (it was 1% slower for one
  request, 1.3% for two; docs/experiments/m36-final/README.md, "State
  layout"): state is laid out by a per-tensor rule, each growing tensor of
  2 MiB or more on its own extents (as M3's layouts were) so that a prompt
  grows its state once every extent's worth of cells instead of every
  chunk or two, and smaller or whole-used tensors packed at 256 bytes, so
  that a slot's state stays near the packed layout's (DeepSeek V4's C2
  capacity); a compressed cache stays contiguous with its raw window.
  Kept conversations from before are not adopted (their layout changed).
- Planning a new step shape takes about half as long (Gemma 4
  26B-A4B 23 to 12 ms a plan, 31B 28 to 16 ms), so a decode that meets a
  new shape (a joined wave whose owners cross a read boundary) stalls less:
  Gemma 4 26B-A4B's decode was 1.2% (one request) and 2.2% (four) slower
  than M3, now 0.5%. The planner authenticated the physical alignment
  facts it carries through each pass by hashing the whole graph four times
  a plan; facts carried to a pass's graph are now sealed to that graph's
  identity, which no other graph shares. A plan's GGML metadata arena is
  no longer zeroed (GGML writes what it makes there in full).
- DeepSeek V4 with DSpark decodes joined speculative waves at the M3
  speed again on v1 imports: its hash-routing tables (3 MB) were read by
  rows from disk before every step that routed new tokens, a synchronous
  read of about 10 ms before each joined verify. A row table is now read
  by rows only when it is larger than the landing and slots that reading
  needs; smaller ones are resident like any weight.
- A node serving several models no longer sizes its start for the largest
  model's weights beside another model's larger workspace: the shared
  workspace (activations and GGML pool) now pages with the active model,
  each model naming only its own part of it, and the start admits the
  largest of each model's weights plus its own workspace. M3's swap table
  (DeepSeek V4 with DSpark, Qwen3.8 with MTP at four slots, Qwen-Image)
  starts again from an ordinary configuration; it was refused by 2.4 GB.
- `llmp-runtime swap-table` runs its prepared rows with the image model as
  B again: B's generation ends at its first output (the row's endpoint, as
  an LLM B's conversation does) instead of staying unfinished, which
  refused the next cycle's first output ("image first output order") and
  the next pair's image control.
- The native MLX importer publishes Qwen3.8 as `qwen4exp` (its mapping's
  architecture), not `config.json`'s `qwen4_exp`.
- Importing from an archived or staged revision no longer refuses a
  safetensors variant whose directory also holds files its index does not
  name (ModelOpt's `amax*.safetensors`): those are not the checkpoint's
  weights.

- Serve Qwen3.8 (native and GGUF), DeepSeek V4 with DSpark and a
  Qwen-Image-2.1 composition from an ordinary configuration again: since
  their legacy classes' removal they were refused without the internal
  `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES` / `LLMP_DIAGNOSTIC_NODE_CAP_BYTES`
  pair. Every model now registers under the automatic startup payment by
  default, its ceiling the node's measured available memory less the
  uncounted margin; the pair remains an optional diagnostic override. This
  changes Gemma's admission too: an ordinary Gemma start now pays its
  construction (a compiler allowance of about 501 MB shared by the aliases,
  each alias's retained spec, bindings and chat assets) in the catalog, and
  a start whose available memory is unknown is refused. Qwen3.8 at its default 262,144-token context bounds
  its prefill chunk by its sparse-attention selection tensors' 32-bit plane
  strides (2,040 rows) instead of failing to build. A model whose plans run concurrent
  lanes (DeepSeek) sizes its scratch pool with the lanes' share, so a
  `prefill_chunk` below the default no longer fails its first chunk ("the
  step's scratch exceeds the pool").
- The driver's wait for a request step keeps each stream's step history
  across requests (a refreshed lease or a new turn keeps it), and a
  stream's first step, if long, no longer keeps a core polling its fence
  (every model). Image stages keep their lease between steps; a refusal
  between stages releases it and returns the generation to its start.
- Normalize and publish the approved DeepSeek V4 GGUF target through the native
  importer, preserving source encodings and exclusive embedding/hash-table
  ownership. Validate stored-target full-head, state and spill-continuation
  equivalence through the existing paid shared route; public defaults and
  stored DSpark admission remain unchanged.
- Treat the internal diagnostic node cap as an upper bound at both initial
  physical admission and final dynamic-budget selection, retaining all existing
  startup footprint and handle-reserve checks.

- Admit DeepSeek target/DSpark through the internal shared Server route with
  component-derived decoding bounds and explicit physical admission. Share one
  paid transient compiler allowance across component aliases while retaining
  separate source and live-program ownership. Serial speculative HTTP completes;
  the bounded two-client screen remains blocked by conversation-state capacity.

- Publish the approved Qwen GGUF target through the ordinary native importer
  and admit its stored spec through the internal paid component route. Keep
  embedding and PLE tables independently owned; validate full-head, state and
  spill-continuation equivalence against the existing v0 target. Public defaults
  and stored-drafter admission remain unchanged.

- Prepare installed image compositions through the existing shared Server route,
  retaining paid source ownership across changed prompts, schedules and geometry.
  Grow construction accounting on demand and write private image output only
  when requested; public serving defaults remain unchanged.
- Grow shared image request resources at completed boundaries while retaining
  stable workspace addresses and other models' borrowers. Retire geometry-owned
  ports and staging after completion; an internal prepared-source Server bridge
  reuses the same model/backend ownership without changing public defaults.
- Extend the shared DeepSeek target scoring diagnostic beyond 2,048 history
  tokens using the existing scorer and same-checkpoint fused reference. Derive
  actual wave shapes, deduplicate complete plan keys and pay measured retained
  owners plus one replacement before execution; preserve the short diagnostic.
- Apply the same validated internal shared-engine options to HTTP and local
  serving commands. Retain exact quality token IDs/losses from one score call
  for same-checkpoint reference comparison, and validate existing 8K saved-state
  continuations across native+MTP and GGUF swaps without changing public defaults.

- Allow an internal, default-off Verify policy to capture beside its first eager
  execution through the existing paid graph lifecycle. A bounded shared-engine
  screen observes higher C4 decode throughput with extra graph memory and
  slightly lower overall throughput; public defaults remain unchanged.

- Replace completed shared image request content and schedules while retaining
  model weights, typed ports and captured programs. Active or unknown requests
  and incompatible layouts refuse before mutation; serial generations release
  completed request content instead of accumulating outputs.

- Build shared image requests from paired output dimensions, the actual prompt
  and configured Euler step count, with checked source geometry and paid
  admission instead of fixed diagnostic dimensions or schedules.

- Preserve unknown completion when a lane join fails after an earlier clean
  kernel refusal, so the enclosing owner cannot mistake unfinished work for a
  safely rejected step.

- Return zero for fully masked SoftMax and GGML MMA attention rows. Shared
  spatial attention can explicitly select paid transient F16 packing, with
  dense F32 fallback and unchanged default precision policy.

- Derive shared-service startup accounting from enforced parser limits and actual
  source, settings and tokenizer inventories. The internal selector accepts
  `auto`, repays its temporary parsing extent after retained grants exist,
  and preserves explicit grants, public defaults and ordinary runtime admission.

- Validate image diagnostic repeats against the current candidate output
  instead of a stale pixel hash from an earlier implementation.

- Report migration peak-memory differences without rejecting a worthwhile
  speed or quality benefit solely for using more than its reference. Speed
  and run-validity checks remain mandatory; hardware admission is unchanged.

- Reuse bounded F32 im2col and shared cuBLAS for qualified spatial convolutions
  on Spark, preserving source formats and explicit copies. Exact measured
  shapes use the shared selector; other shapes retain direct convolution.

- Extend the explicitly funded shared Qwen diagnostic to native target-only
  serving, deriving ordinary prompt/decode authority from the actual target and
  configured envelope. Two- and four-request HTTP cohorts and retained-prefix
  reuse pass; public defaults and composed/scoring routes are unchanged.

- Qualify the existing shared Qwen GGUF target-only HTTP route with two- and
  four-request cohorts and retained-prefix reuse, using native preflight token
  counts from its kept chat assets; public defaults remain unchanged.

- Connect the internal, explicitly funded shared Qwen diagnostic to the existing
  HTTP service. Two concurrent streamed MTP requests complete through joined
  execution; public model selection remains unchanged. Failed native Server
  teardown now exits before releasing potentially borrowed owners.

- Reuse shared matrix products for supported F32 pointwise spatial convolutions,
  preserving explicit layout copies and source formats. A bounded image sample
  retains native migration agreement while other convolution shapes keep their
  existing implementation.

- Let the internal shared Qwen Server route derive a paid execution domain from
  its actual target/drafter composition. A bounded two-conversation control
  exercises default prompt futures and restores turn checkpoints under fresh
  Server owners; public model selection and numerical policies remain unchanged.

- Honor explicit legacy image output directories with an atomic private RGBA
  export of the completed image. Ordinary serving and swap measurements keep
  exports disabled; the shared pipeline passes a bounded same-source native
  migration agreement screen without requiring identical pixels.

- Execute a complete 1024×1024 image generation through shared text, flow and
  decoder programs, with completed device-port handoffs and retained-plan reuse.
  The same paid program lifecycle now serves language and image adapters. Valid
  cuBLAS odd-pitch and wide batched products retain their own indexing limits;
  paired kernels keep their existing restrictions. Legacy image serving remains
  unchanged while reference quality and migration performance are qualified.

- Compose all 32 image denoiser blocks with source-owned text/image projections,
  final adaptive normalization and an explicit Euler update through shared
  components. BF16 weights, existing fusions and owner-local input/output ports
  are retained; whole-pipeline quality and serving remain separate.

- Compose an image transformer block with its timestep conditioner through shared
  adaptive normalization, three-axis rotations, masked attention and gated
  residuals. BF16 source weights and existing fusions are retained; bounded
  execution passes, while full flow, reference quality and serving remain open.

- Add explicit per-alias `kv_cache_encoding = "q8_0"` for supported shared
  dense attention at D64/D256, with checked blocked state and kept identity.
  F16 remains the default; short paired quality costs are reported and unsupported
  state consumers refuse. Configuration schema 2 remains compatible (D-117).

- Compose the complete image timestep conditioner from shared projections and
  explicit output ports, preserving BF16 source weights. Both conditioning
  branches pass bounded finite-output and changed-input capture/replay checks;
  full flow, image quality, comparative speed and serving remain separate.

- Bind durable kept-state layouts to a present prepared execution identity,
  refusing state from a different owned backend, tuning or declared domain
  before adoption or restore. Legacy sources without that identity keep their
  existing layouts; no serving policy or on-disk fields change.

- Compose the stored first-frame VAE decoder from shared spatial fragments and
  owner-local residual values, preserving F32 source weights and reusing the
  existing program path. GPU graph construction can omit unused full scalar
  reference buffers. The bounded complete first-frame decoder and capture/replay
  screen passes; whole-image quality, speed and serving remain separate.

- Invalidate shared calibration when the actual bound model spec changes,
  preserving default settings, artifact storage paths and legacy records.

- Compose the prepared DeepSeek target and DSpark companion through shared
  block drafting and injected features, checking complete proposals and combined
  snapshot continuation within existing memory limits. Ordinary serving remains
  unopted; draft-head quality and family qualification remain separate.

- Run typed spatial convolution and nearest upsampling through the shared
  StepProgram and completion/capture path using existing F32 kernels and source
  VAE parts. The bounded main screen passes.
  Whole-image quality, comparative speed and pipeline serving remain separate.

- Execute the complete prepared DeepSeek target through the shared component
  engine in a bounded diagnostic, with real hash/compressor inputs and snapshot
  continuation. Reuse already-funded graph-reader space and retain state-only
  prefill's omitted final expert products; ordinary serving remains unopted.

- Add source-preserving spatial component graphs for nearest upsampling and
  channel-changing convolution through the shared planner, with checked owner
  geometry and host reference controls; whole-pipeline execution remains separate.

- Prepay stored-component binding construction and reuse validated role/part
  locations in admitted native Gemma builds, removing discovery-only setup
  graphs while retaining real setup measurement and existing admission limits.

- Reduce selected-expert page lookup CPU work for complete device reservations
  without a persistent index. Keep the original fallback; the bounded screen
  records slower small dense and host-fallback cases alongside large-inventory
  gains. This does not establish model latency improvement.

- Carry checked reserved-weight alignment into component planning, so explicitly
  tuned supported products can be selected without inventing physical facts.
  Unknown facts retain ordinary selection; invalid promises refuse before
  lowering. No tuning policy is installed.

- Admit shared teacher-forced scoring and ordinary decode by their actual
  numerical mode, preserving the separate companion-execution permission.

- Restore adopted component prefixes before reuse when drafter progress is
  still on disk, avoiding needless prompt recomputation. Execution waits for
  successful hydration.

- Native artifact copies check complete source coverage and acknowledged
  output writes before publication.

- Archive downloads now enforce one writer through atomic NAS ownership (D-115,
  checkpoint writer protocol 2, tools version 2). Remove periodic partial
  pathname checks that stalled transfers on SMB; keep inline hash
  verification and resume abandoned downloads immediately. Stop older
  checkpoint writers before upgrading. Stored archive schemas remain 1.


- Qwen3.8 and DeepSeek V4 no longer bring back a speculative verify's
  rejected rows after a restore. A spill or swap write-back taken while a
  verify still owed its restore or commit (or awaited its Accept) marked
  the spill file current; the owed work then ran as a job of its own, and
  the next incremental spill kept the file's older bytes. Such a state's
  next spill now writes it whole.

- DeepSeek V4 with its DSpark drafter no longer stops on four-request
  speculative waves ("graph reader index exceeds the startup scratch
  allowance"): a wave of 9 to 15 rows plans more graph nodes than the
  widest waves the start measures, so the graph-reader allowance now keeps
  a quarter's margin over the measurement, as the activations do.

- `swap-table` continues Qwen3.8 after a saved-state swap: its
  continuation check compared the 248,320-wide logit rows with the
  tokenizer's 248,077 tokens instead of the model's logit width.

- Ending a residency lease while external work finishes no longer risks
  accessing a released lease record or leaving its holder waiting forever.

- DeepSeek V4 with its DSpark drafter funds each step's history for its
  whole verify (the anchor and every draft). A long generation whose
  verify kept more tokens than the funded room could abort the runtime.

- A start whose memory cannot fund a model's kept conversation histories
  (or whose available memory is unknown) no longer deletes them: unknown
  availability bounds nothing, and a model with a valid record that does
  not fit leaves its records for a later start (that run keeps none of the
  model's own conversations across a restart).

- A Gemma4 slot whose verify rollback fails is quarantined without a
  pending verify, so Clear recovers it instead of every later call
  refusing it.

- A request step whose end was never proven no longer stalls the next step
  on its stream until the hang check: the idle task is cancelled, as the
  request's end already did.

- GPU and model-file tests resolve artifacts under `LLMP_TEST_MODELS`
  (else `~/.local/share/llmp`) and scratch under `LLMP_TEST_SCRATCH`,
  and skip when the files are absent instead of failing.

- Bounded Gemma26 and Gemma31 serving keeps the full final FFN before
  publishing a frontier head, matching llama.cpp v0.6.0's arithmetic.
  Gathering the final row earlier changed same-geometry prefill likelihoods
  and could change the next token. Both small three-head controls now match
  stock byte for byte; head publication remains bounded by request slots.

- Package purge deletes kept conversations as the service user, so a
  service-owned parent path swapped for a symlink cannot redirect a root
  deletion.

- Spark jobs keep their GPU lock in the child as well as the supervisor;
  losing the supervisor no longer admits another job alongside orphaned
  work, and orphaned or waiting jobs report the host busy.

- Paused streams no longer accumulate keepalive comments behind pending
  output. Prepared prompt tokens keep their request-memory charge through
  shared continuation ownership; continuation copies and growing request
  token histories are charged until they retire.

- Incremental stop matching compacts retained text only after enough
  bytes are emitted, avoiding repeated copies of a long stop prefix.

- Kept-conversation work queues retain only the latest record for each
  model slot and release invalidated queued copies immediately, bounding
  stale history storage while hashing yields to inference.

- Jinja scope variables count toward live memory. Mixed integer/float
  comparisons preserve integer precision and unordered NaN comparisons;
  float floor division and remainder match Python, while complex powers
  and overflowing float powers are refused.

- A failed diagnostic DeepSeek tensor dump keeps its pinned destination
  alive when submitted DMA retirement is unproven.

- The engine's paging kernels (range fills, n-gram row gathers, draft-id
  clamps) clear the CUDA error a failed launch leaves, so it no longer
  surfaces in a later, unrelated check, and the DeepSeek prefill HCA
  kernel refuses graph capture, whose replay would keep a stale first
  position.

- A model whose post-load checks fail is evicted instead of staying
  resident unchecked; a first load after a failed swap makes room through
  the reclaim order; a graceful stop's spills and an oversized idle spill
  respect the spill budget; and a refused swap keeps the incoming model's
  conversations kept on disk.

- The chat route answers `Expect: 100-continue` once even when the body
  waits for request memory, and a half-closed client whose body waits no
  longer spins the I/O loop.

- Kept-conversation records with a speculation cursor past their tokens are
  refused, a failed record removal is retried, and a record whose write
  failed after its rename is still removed when its state changes.

- Jinja `map` of `map` counts against the evaluation depth bound (a hostile
  template could overflow the stack); `%d` and `int` of non-finite or
  out-of-range floats, `float` of large integers, `'1e500'|float` and
  `split(None, n)` remainders now match Python or refuse.

- Jinja strings and renderings count their trusted ranges (16 bytes each)
  toward the string and output bounds as they grow, so a template that
  alternates its own text and a client's byte by byte can no longer hold
  several times those bounds uncharged; the rendering's ranges pass to the
  caller without a copy. The control tokens an interpreted template places
  count toward the same output bound, so a template repeating a short
  control token is refused rather than holding several times its output in
  spans, and a container's repr and `tojson`'s text are charged while they
  are copied.

- Qwen drafts record every catch-up row for incremental spill, so kept
  drafter cells are never stale on disk; DeepSeek's `pair_glu_q8` accepts
  partial prefill chunks; and several kernel host checks are tightened.

- A Qwen prefill chunk with the drafter's injection after a verify (a new
  turn after speculative decoding) catches the MTP drafter up on every row
  the verify kept, each from its own streams, instead of running the
  previous position from a stale stream row and skipping the others; turns
  no longer lose acceptance at their start (target output was unaffected).
  A scalar Qwen verify saves the stream rows it overwrites, as a wave's
  does, and a one-request speculative step (Qwen or DeepSeek) whose host
  judgement fails undoes its verify and keeps the conversation's prefix,
  as a wave already did, instead of clearing it.

- Package purge refuses a symlinked spill directory before its root `rm`.

- Adopting a kept conversation empties every extent of its spill file that
  its record does not list, so a record whose removal had not reached the
  disk before a power loss can no longer hand a later conversation's state
  to the adopted one. The keeper writes and syncs a record and syncs its
  directory outside its lock (only the rename is under it), so a turn
  restoring a spilled conversation never waits on a disk sync, no
  stale temporary record is left behind, and a temporary record is renamed
  into place only while it is still the file the keeper wrote.

- The spill budget counts what a spill or swap will hold on disk: an idle
  spill and a graceful stop's count the conversation's whole state, and a
  swap's write-back the outgoing model's whole state, never deleting the
  incoming model's conversations for it, nor any until the swap's room is
  made; a spill that cannot fit deletes nothing, and a graceful stop keeps
  the most recently used conversations. A reclaim whose victim gives back
  nothing selects again without it, and idle state that could only be
  dropped while a continuation holds it is no longer offered.

- Jinja container comparisons and member lookups poll request cancellation
  while scanning their values, including repeated references to large strings.

- The cross SDK includes a pinned ARM shared GCC support runtime for
  cuBLAS, allowing CPU test discovery under qemu without changing the
  compiler or llmpalooza's static C++ runtime.

- Package provenance checks read license sidecars for JSON and other
  noncommentable source files, while code still requires embedded headers.

- CUDA-free builds exclude the CUDA-only DS4 source component from their
  receipts, so the strict source inventory agrees with the CPU build.

- DeepSeek automatic calibration exploration respects explicitly supplied
  wave-cost prefixes, including zero, which always speculates. Widths
  outside the override prefix retain bounded first-use exploration.

- Calibration records become stale when effective context or DeepSeek
  automatic wave-cost overrides change. Equal fallback-valued overrides
  and different override-prefix lengths have distinct dependencies. The
  existing record format and fresh serving defaults are unchanged.

- Fresh LLM rows in `swap-table` now generate one greedy token before
  ending their clocks. Their complete prefill-head hashes still check
  repeatability; saved-context returns retain their decode-step endpoint.
  Previously fresh rows stopped after prefill, before token selection.

- Concurrent chat prompts again prefill in order of what is really left:
  a conversation's stale history no longer counts as reused, a unit that
  prefills nothing ages no other prompt, and a started prompt about to
  finish goes before an aged one. At four 7K-token requests the second
  first token comes at 14.7 s again instead of 18.8 s.
- DeepSeek's DSpark drafter failed with the community IQ2_XXS GGUF ("get_rows
  of quantized rows into F32"): the verify's device lookup of the drafts'
  rows now takes its F16 token table. With the drafter, one 7K-token chat
  completes in 24% less time than without it (16.98 against 12.93 tok/s),
  a short one 35% less. Draft ids are now bounded to the vocabulary before
  any lookup, so a drafter's non-finite logits can no longer index past a
  table.
- A chat prompt over 4 MiB of rendered text, or over 4,194,304 tokens, was
  refused by the tokenizer's library defaults below the body limit and
  DeepSeek's 1M context; the chat and literal routes now bound
  tokenization by the rendering and the model's context.
- `llmp-runtime` refused to start the community DeepSeek V4 Flash
  IQ2_XXS GGUF ("a DeepSeek V4 wave needs every layer in the fast plan's
  fused form"): its F16 hyper-connection mixing weights kept every layer
  off the fused form that four-request waves need. The fused form now
  takes F16 and BF16 mixing weights (and quantized ones through GGML's
  product), so that artifact starts, serves four requests in waves
  (+41% at four 7K-token requests over one at a time), and its
  single-request decode takes the fused form too (+4%). An artifact whose
  weights cannot form a wave is now served one request at a time, with a
  log line at start, instead of being refused.
- Stopping `llmp-runtime` with two models configured, after a swap,
  logged "a compute stream could not be fenced" and exited with a failure
  status: the stop's fence of the swapped-out model's stream tried to page
  its spilled state back in, beyond the execution budget. The fence now
  leases nothing, so it neither fails nor reads anything back, and that
  stream's work is proven complete before its model is released; if a
  fence still fails, the stop leaves the models' memory as it is rather
  than release it under work that may still be running.
- A `/v1/completions` request (or a serial chat turn) refused for
  conversation-state capacity stopped the runtime, even when idle chat
  conversations' retained state held the capacity it needed. It now clears
  that idle state, the largest first, and goes on; one that cannot fit
  alone fails with a 500 and the service keeps serving.
- Cached plans and graphs, which live outside the catalog, are now
  bounded: each runner caps them (chunk and drafter plans shared by its
  request slots, wave plans, and every graph, its drafter's and waves'
  included, by count and by bytes; least recently used dropped) and reports
  the most they can hold, and a swap drops the outgoing model's. The
  runtime's memory guard sets apart the largest model's bound (DeepSeek
  with DSpark: 0.63 GiB), so many distinct request shapes can no longer eat
  its uncounted margin and push the host into swap. A model returning from
  a swap plans and captures its graphs again.
- Routed quantized products allocate scratch for partial expert tiles'
  dummy columns, including raw FP4, so bounded workspace covers every read.
- Qwen3.8's sparse attention rejects unequal key/value cache row strides
  before launch, preventing incorrect reads of padded caches.
- The long-context correctness judge refuses incomplete or non-finite
  captures instead of passing shortened comparisons; a repeatability
  mismatch now also returns a failing exit status.
- Qwen3.8 Flash Next at its configured maximum context (262,144 tokens)
  was refused at startup, and past about 147K tokens its prefill failed:
  its prefill chunk is now capped where a chunk's [context, rows] tensors
  would pass 2^31 bytes (2,040 rows at 262,144; the startup log says so),
  and a 258,633-token prompt prefills and answers.
- DeepSeek V4 Flash's prefill failed past about 52K tokens of context (an
  operation check stricter than the kernel it guards); it no longer does
  (checked with a 64K prompt, and 128K in the resident harness).
