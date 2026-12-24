<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llmpalooza

![LLMpalooza - Every model, every quant, all the time](docs/assets/llmpalooza-social-1280x640.png)

If you run local models on a workstation or an NVIDIA DGX Spark (or two), you hit the same wall pretty quickly: your model library is way bigger than GPU memory, and you don't just run one model anymore. Between coding agents, subagents, vision, speech, image generation, and whatever new frontier model dropped this week, you're constantly switching. Most inference servers handle that by tearing down the whole model, throwing away your KV cache, and making you wait for a cold reload and a full prompt recompute every time you bounce back.

Llmpalooza (`llmp` for short, formerly jitLLM) is a native C++23 / CUDA inference runtime built around a different premise: the runtime owns GPU memory, storage, and scheduling across ALL of your models at once. Instead of running five different servers and manually juggling ports and VRAM, you run one daemon that tracks every managed allocation in a node-wide catalog, evicts only what it has to when memory fills up, spills reusable conversation state to SSD within your budget, and pages weights and state back on demand from prepared, hashed artifacts.

Right now, llmpalooza is at `0.x-beta` (`v0.2.0-beta.1` shipped as the first single-node CLI beta). Single-Spark serving, concurrent multi-model execution, partial eviction and KV spill/restore, hybrid speculative decoding, and a large fleet of single-node frontier models are all working today. Two-Spark sharded serving (M4) is actively in progress, with universal local backend APIs and multi-node placement up next.

## What makes it different?

* **One memory manager across every model.** Llmpalooza uses explicit CUDA VMM instead of letting each model grab a giant static slab of VRAM. When a second model needs room, it reclaims the least valuable extents across models instead of unloading an entire model by default, and spills conversation state to SSD so switching from model A to model B and back doesn't throw away your context. Even a full cold swap of a large LLM on a single DGX Spark lands under 10 seconds (9.85 s worst-case in our M3 swap gate).
* **One engine, every quant format, no Python in the hot path.** Every model runs on the same shared component engine over our own graph IR, with kernels pulled from GGML, ExLlamaV3, and our own CUDA code. Kernel selection is driven by queried hardware capabilities rather than hardcoded GPU whitelists. Weights stay in their source encoding (GGUF, NVFP4, MXFP4/MXFP8, FP8, EXL3, FITQ 1.0/2.0, MLX, BF16) and decode on-chip.
* **Speed is measured, not assumed.** Support is earned per checkpoint, not per family name. Every qualified model is benchmarked head-to-head against the fastest reference engine for its format (llama.cpp, vLLM, SGLang, ExLlamaV3, TensorFold) in interleaved ABBA runs, and we require matching or beating the reference on prefill and decode separately (no hiding a slow prefill behind a fast decode). On GB10, our shared decode kernels regularly hit 90-98% of the hardware's measured memory-bandwidth ceiling.
* **Hybrid speculative decoding built for real agent workloads.** Neural drafters (MTP, DFlash/DFlash2, EAGLE, DSpark) are paired with adaptive history-copy speculation per slot. On repetitive coding edits and tool-calling loops, history matching kicks in automatically (even across conversations within the same caller scope) without hurting throughput on plain prose.
* **Untrusted checkpoints and local-first defaults.** The native importer hashes and validates checkpoints on import without ever executing checkpoint Python code. Inference binds to loopback and Tailscale by default, TLS works out of the box via Tailscale HTTPS or a local CA, API keys are optional and role-scoped, and prompts/KV aren't logged by default.

## Quickstart

Llmpalooza runs on Linux (`arm64` for DGX Spark, `amd64` for discrete NVIDIA GPUs). You only need the NVIDIA driver (`libcuda.so.1`, 580+ recommended on DGX Spark) - no system CUDA Toolkit is required.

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

Standard clients (**OpenCode**, **Claude Code**, **Codex**, **Gemini CLI**, **Antigravity**, **Cursor**, and standard OpenAI/Anthropic/Gemini/Ollama SDKs) talk to one HTTPS endpoint with no llmpalooza-specific patches:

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

Llmpalooza's original code is [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [LICENSES/](LICENSES/)). Core dependencies are permissive or MPL-2.0, and optional copyleft modules can be disabled at build time (`--modules ''`, verified on every release). The full dependency and notice audit is in [docs/licensing.md](docs/licensing.md).

If you try it on a Spark or a discrete NVIDIA box and hit a bug, a missing client quirk, or a model that should be faster than it is, please file an issue (and PRs are welcome).
