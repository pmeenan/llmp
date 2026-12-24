<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# LLMpalooza

![LLMpalooza - Every model, every quant, all the time](docs/assets/llmpalooza-social-1280x640.png)

If you run local models on a workstation or an NVIDIA DGX Spark (or two), you hit the same wall pretty quickly: your model library is way bigger than GPU memory, and you don't just run one model anymore. Between coding agents, subagents, vision, speech, image generation, and whatever new frontier model dropped this week, you're constantly switching. Even within one coding session it can be incredibly useful to use different models for planning, execution, review, asset generation, etc.

LLMpalooza (`llmp` for short) is a native C++23 / CUDA inference runtime built around a different premise: the runtime owns GPU memory, storage, and scheduling across ALL of your models at once. Instead of running five different servers and manually juggling ports and VRAM, you run one daemon that exposes all of the models at the same time and it manages loading them and paging them out as needed.

Right now, LLMpalooza is at `0.x-beta` (`v0.2.0-beta.1` shipped as the first single-node CLI beta). Single-Spark serving, concurrent multi-model execution, partial eviction and KV spill/restore, hybrid speculative decoding, and a large fleet of single-node frontier models are all working today. Two-Spark sharded serving (M4) is actively in progress, with universal local backend APIs and multi-node placement up next.

## What makes it different?

* **FAST model swapping automatically (sub-10 second).** It will manage the memory and loaded models automatically based on incoming requests. It will load models on-demand and page-out the weights to make room for new models as needed (or keep multiple loaded in parallel if there is enough space). It will also page out the caches to disk if needed but prioritizes minimizing writes to SSD and discards "cheap" memory first when making space for a new model.
* **EVERY model and quant.** The architecture is designed to separate out the underlying architecture components and support every model or quant that exists (as fast as any other engine). If you find one that isn't supported yet, please file an issue or open a PR.
* **EVERY input and output type.** Whatever the models support, llmp also supports. Images, audio, documents, 3D models, realtime speech, etc. It also has built-in PDF parsing and media format conversion support so every format should be supported with no preprocessing needed.
* **EVERY client API.** If you find a client that isn't supported, let us know. It includes HTTP endpoints for every known client with compatibility for all of the coding harnesses and agents as well as compatibility with Ollama, vLLM, etc. It also includes MCP support, skills and direct CLI support so it can expose model capabilities that a client may not have a standard API for (generating images is a great example).
* **FAST inference.** Loading models quickly wouldn't be of much use if it gave up all of that performance in actual execution speed. LLMpalooza uses a mix of custom kernels and existing kernels to meet or beat the performance of the fastest engine for any given model (often significantly faster, and sometimes multiple times faster, than llama.cpp or vLLM). The engine is optimized to the hardware limits (GPU memory bandwidth for decode and compute for prefill) and includes all of the optimizations to avoid work where possible.
* **All of the latest advancements.** LLMpalooza adopts all of the latest research and optimizations (as well as several of its own) to improve inference performance. This includes the usual drafters but adds automatic draft width tuning at runtime, its own automatic history-based drafting (making coding sessions MUCH faster) and carrying the caches across conversations so the prefix and history caches can benefit every session, including new ones.

Right now it is limited to NVIDIA hardware on Linux (including WSL) but the architecture is designed to allow for the platform and back-ends to be pluggable and support for Windows and Mac (including Apple silicon) is coming soon as well as Intel GPUs and eventually, AMD and other platforms.

## Quickstart

LLMpalooza runs on Linux (`arm64` for DGX Spark, `amd64` for discrete NVIDIA GPUs). You only need the NVIDIA driver (`libcuda.so.1`, 580+ recommended on DGX Spark) - no system CUDA Toolkit is required.

### 1. Install

The fastest way on any Linux distro (no `sudo` or `apt` needed) is the relocatable binary installer:

```sh
curl -LsSf https://raw.githubusercontent.com/pmeenan/llmp/main/scripts/install.sh | sh
```

That verifies `SHA256SUMS.txt`, extracts into `~/.local/share/llmp` (keeping your downloaded models and state separate under `~/.local/state/llmp`), and symlinks `~/.local/bin/llmp`. Pass `--channel stable` or `--version <tag>` if you want to pin a release.

If you're on Debian or Ubuntu (`arm64` DGX Spark or `amd64` Ubuntu 24.04/26.04), we also publish a signed `apt` repository, standalone `.deb`/`.tar.gz` archives on GitHub Releases, and multi-arch Docker/OCI images. See [docs/install.md](docs/install.md) for all of those options.

### 2. Check the box and set it up

```sh
llmp doctor
llmp init
```

`llmp doctor` checks your config, storage paths, NVIDIA driver, CUDA VMM support, and RDMA. `llmp init` walks you through storage setup, an optional Hugging Face token and Tailscale HTTPS, picking a starter model sized for your hardware from `llmp catalog`, and starting the service. You can grab more models any time:

```sh
llmp catalog
llmp install qwen4-35b-a3b-nvfp4
```

### 3. Use it from the terminal or wire up your tools

```sh
llmp chat                    # Interactive terminal chat against your default model
llmp run "Summarize this."   # One-shot JSON output (uses daemon or --standalone)
llmp run --batch jobs.ndjson --output-dir ./out   # One model load across NDJSON jobs
llmp top                     # Live monitor (GPU, VMM, queues, tok/s)
llmp mcp                     # Stdio MCP server (21 default tools)
llmp client opencode         # Print ready-to-use config for your client
llmp client skill claude-code
```

There's also `llmp describe --json` (self-describing CLI manifest and exit codes `0-5`) and `llmp skill cli` if you want to hand `llmp` directly to a shell-capable coding agent.

## One front door for your clients

Standard clients (**OpenCode**, **Claude Code**, **Codex**, **Gemini CLI**, **Antigravity**, **Cursor**, and standard OpenAI/Anthropic/Gemini/Ollama SDKs) talk to one HTTPS endpoint with no LLMpalooza-specific patches:

* **OpenAI APIs:** Chat Completions (`/v1/chat/completions`), Responses (`/v1/responses`), literal Completions (`/v1/completions`), Embeddings (`/v1/embeddings`), Images (`/v1/images/*`), Audio (`/v1/audio/*`), and Video (`/v1/videos`).
* **Anthropic Messages:** `/v1/messages` and `/v1/messages/count_tokens`, with automatic `claude-local-<id>` discovery aliasing for Claude Code.
* **Gemini API:** `GET /v1beta/models`, `:generateContent`, `:streamGenerateContent`, and `:countTokens`.
* **FIM & decision models:** Fill-in-the-middle (`/infill`, `/v1/fim/completions`) and structured decision models (`/v1/systemone`).
* **Ollama discovery:** Read-only `/api/tags`, `/api/show`, and `/api/version` today (full Ollama inference endpoints are coming in M4.1).
* **MCP, skills & discovery:** Separate-process Streamable HTTP MCP (`/mcp` and `/.well-known/mcp/server-card.json`), live `SKILL.md` (`GET /llmp/v1/skill.md`), client config generation (`GET /llmp/v1/client-config`), OpenAPI 3.1 (`GET /llmp/v1/openapi.json`), content-negotiated `GET /` (Markdown, JSON, or HTML), `GET /llms.txt`, and `"model": "default"` routing.
* **Operations:** `/healthz`, `/readyz`, Prometheus `/metrics`, and `/llmp/v1/*` management endpoints.

## Supported models

Every supported checkpoint and its measured quality/speed evidence lives in [docs/model-support.md](docs/model-support.md), and `llmp catalog --all` lists every curated short name, approximate VRAM footprint, drafter pairing, and qualification status for your machine. Highlights across GGUF, NVFP4, MXFP4/MXFP8, FP8, EXL3, FITQ 1.0/2.0, MLX, and BF16:

* **General & agentic LLMs / VLMs:** `Qwen4-35B-A3B` (NVFP4, EXL3, GGUF, IQ3_XXS, FP8, MLX, plus MTP and DFlash2 drafters), `DeepSeek-V4.1-Flash-1214` (single-Spark TFQ-Micro & EXL3 with `O_DIRECT` SSD-paged external Engram), `DeepSeek-V4-Flash`, `Mistral 5 Nano` (`NemoChonk-95B` MXFP4/MXFP8 + Pixtral vision + MTP), `Mistral-Small-4-119B` (NVFP4 + EAGLE), `Gemma-4` (26B-A4B, 31B, 12B, E4B, E2B + MTP), `Muse Glimmer 1.5 30B` (GGUF + DFlash-2, INT4, BF16), `Qwen3.8-Flash-Next` / `Qwen3.8-27B`, `Nemotron-3.5` (Bolt, Lightning), `Nemotron Cascade-3`, and `Nemotron-3-Nano`.
* **Decision models (`/v1/systemone`):** `NVIDIA-Nemotron-3.5-Decision-8B` (BF16, NVFP4), `Clef-Flash`, `Clef-2`.
* **Image generation & editing (`/v1/images/*`):** `Qwen-Image-2.1`, `FLUX.2-klein-9B`.
* **Speech & audio (`/v1/audio/*`):** `Qwen3-TTS` (0.6B, 1.7B), `Whisper-large-v3-turbo`.
* **Embeddings (`/v1/embeddings`):** `EmbeddingGemma-2`.

## Where things stand and what's next

The full roadmap lives in [docs/plan.md](docs/plan.md) (and [CHANGELOG.md](CHANGELOG.md) tracks what just landed), but here's the short version of where the project is headed:

* **Done (M0 - M3.11, M5, M6, Pre-M4):** The core VMM resource manager, shared component engine, hardware-roofline kernel tuning, hybrid drafter + history-copy speculation, full single-node HTTP/CLI/MCP front door, concurrent multi-model serving with partial eviction and KV spill/restore, the `v0.2.0-beta.1` release (`apt`, `install.sh`, OCI), and the Pre-M4 single-Spark frontier models and FITQ trellis quantization.
* **In progress (M4):** Two-Spark fast swaps and sharded execution (TP2/EP2/PP2 over ConnectX RDMA/NCCL) for models too large for a single 128 GB Spark, starting with `GLM-5.3 Flash` and `DeepSeek-V4.1-Flash-1214` (with `Ergo`, `Inkling-2-Small`, and `Mistral 5 Flash` queued up as Spark-fitting quants land).
* **Next up (M4.1 - M4.5):**
  * **M4.1 (Universal local AI backend):** Closing the remaining gaps for agentic clients (`pi`, `hermes`, persistent WebSockets on `/v1/responses`, Predicted Outputs, `/v1/files`, `/v1/batches`, `/v1/moderations`, extended SDAPI + ComfyUI bridge, mDNS), pulling forward full Ollama inference (`/api/chat`, `/api/generate`, `/api/embed`, `/api/ps`), `/tokenize`, regex/choice/GBNF grammars, cross-encoder rerankers (`/v1/rerank`), multimodal embeddings, streaming TTS/STT and OpenAI Realtime voice (`WS /v1/realtime` + Silero VAD), plus empirically gated fast-mode aliases (`service_tier` / `speed`) where the speedup is actually worth the tradeoff.
  * **M4.2 (New frontier architectures):** Native support and roofline tuning for Tencent's `Hy4.1-flash` (220B/11.3B active multimodal MoE + external Engram + DFly2.1 drafter) and NVIDIA's `Nemotron-Labs-Dory2.0-4B` (looped latent-recurrence reasoning).
  * **M4.5 (Bigger prefill & decode bets):** A falsification-first pass on order-of-magnitude prefill and decode optimizations for memory-bandwidth-limited Sparks.
* **After that (M6a - M10):** A multi-node conductor for whole-model placement and routing across nodes (M6a), exact on-demand expert paging for MoE models larger than memory (M7), sharding under asymmetric memory pressure and node failure (M8), additional modalities including 3D generation and diffusion LLMs (M9.5), a web dashboard, and the first `0.x` GA release (M10).

## Building from source

Development uses a pinned SDK provisioned by [mise](https://mise.jdx.dev) under your home directory so it never touches your system compilers:

```sh
mise trust
mise run setup     # provisions pinned SDK & third-party sources
mise run build     # builds build/native/ (or build/spark-native/ on DGX Spark)
mise run test      # runs unit and contract tests
```

See [docs/install.md#5-build-from-source](docs/install.md#5-build-from-source) and [toolchains/README.md](toolchains/README.md) for the other CMake presets (`native`, `cpu`, `cross`, `spark-native`, sanitizers) and packaging (`mise run package`).

## Documentation

| Document | What's in it |
| --- | --- |
| [docs/install.md](docs/install.md) | `apt` repo, `install.sh`, `.deb`/`.tar.gz`, Docker/OCI, source builds, Tailscale HTTPS, `local_ca`, updates, troubleshooting |
| [docs/cli-reference.md](docs/cli-reference.md) | Every `llmp` and `llmp-mcp` subcommand, flag, env var, and exit code |
| [docs/model-support.md](docs/model-support.md) | Per-checkpoint support matrix, pins, quality checks, and speed results |
| [docs/client-api-baseline.md](docs/client-api-baseline.md) | OpenAI, Anthropic, Gemini, FIM, Ollama, `/mcp`, `SKILL.md`, and discovery contract |
| [docs/runtime-serving.md](docs/runtime-serving.md) | Config keys, switching policies, `/llmp/v1/*`, `SIGHUP` reload, metrics |
| [docs/architecture.md](docs/architecture.md) | Processes, layers, residency, providers, and pager invariants |
| [docs/plan.md](docs/plan.md) | Living milestone roadmap and exit criteria |
| [docs/decisions.md](docs/decisions.md) | Architectural decision log (`D-NNN`) |
| [CHANGELOG.md](CHANGELOG.md) | Release and development history |
| [AGENTS.md](AGENTS.md) | Repo constraints, doc map, and contributor/agent workflow |

## License

LLMpalooza's original code is [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [LICENSES/](LICENSES/)). Core dependencies are permissive or MPL-2.0, and optional copyleft modules can be disabled at build time (`--modules ''`, verified on every release). The full dependency and notice audit is in [docs/licensing.md](docs/licensing.md).

If you try it on a Spark or a discrete NVIDIA box and hit a bug, a missing client quirk, or a model that should be faster than it is, please file an issue (and PRs are welcome).
