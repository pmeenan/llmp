<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llmpalooza

All models, all containers, all the time — a native C++23 / CUDA VMM inference
runtime with just-in-time SSD paging. `llmp` for short; formerly jitLLM.

Llmpalooza keeps a library of models larger than GPU memory ready to serve on a
single node (primary target: **NVIDIA DGX Spark `arm64`**; secondary target:
**`amd64` discrete NVIDIA GPUs**). Instead of unloading whole models when memory
fills, it tracks every managed extent in a node-wide catalog, reclaims the least
valuable extents across models, preserves conversation state across switches,
and pages missing weights and state back from prepared, hashed on-disk
artifacts. Routed-expert (MoE) models load exactly the experts the router
selected, on demand.

Standard clients (**OpenCode**, **Claude Code**, **Codex**, **Gemini CLI**,
**Antigravity**, **Cursor**, and OpenAI/Anthropic/Ollama-compatible SDKs) talk
to one HTTPS front door supporting:

- OpenAI Chat Completions (`/v1/chat/completions`), Responses (`/v1/responses`),
  literal Completions (`/v1/completions`), Embeddings (`/v1/embeddings`), Images
  (`/v1/images/*`), Audio (`/v1/audio/*`), and Video (`/v1/videos`)
- Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`) with
  automatic `claude-local-<id>` discovery aliasing
- Gemini API (`GET /v1beta/models`, `:generateContent`, `:streamGenerateContent`,
  `:countTokens`)
- Fill-in-the-middle (`/infill`, `/v1/fim/completions`)
- Structured decision models (`/v1/systemone`)
- Read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`)
- Remote Streamable HTTP MCP (`/mcp`, `/.well-known/mcp/server-card.json`),
  live `SKILL.md` (`GET /llmp/v1/skill.md`), and client config generation
  (`GET /llmp/v1/client-config`)
- Self-discovery & inventory: content-negotiated `GET /` (Markdown, JSON, or
  HTML), `GET /llms.txt`, OpenAPI 3.1.0 (`GET /llmp/v1/openapi.json`),
  `GET /llmp/v1/catalog[/{id}]`, `GET /llmp/v1/models[/{id}]`,
  `GET /llmp/v1/archive[/{repo...}]`, enriched `GET /v1/models`
  (`capabilities`, `supported_parameters`, `default`, `aliases`,
  `huggingface_url`), and `"model": "default"` routing
- Operations: `/healthz`, `/readyz`, Prometheus `/metrics`, and `/llmp/v1/*`

> **Status: `0.x-beta` (single-node CLI beta, M3.11 in progress).** M0 through
> M3.10, M5, and M6 are complete, along with `NVIDIA-Nemotron-3.5-Decision-8B`
> (M3.11 step 0) and Wave 1–5 CLI, web root discovery, OpenAPI/catalog/archive
> routes, `llmp run`/`llmp mcp`/`llmp describe`/`llmp skill`, TLS, `/mcp`, and
> packaging automation. Two-Spark
> fast swap (M4), configured cluster placement (M6a), and demand-paged MoE (M7)
> follow the single-node beta. See [docs/plan.md](docs/plan.md) and
> [CHANGELOG.md](CHANGELOG.md).

## Quickstart

Requires Linux (`arm64` or `amd64`) and the NVIDIA driver (`libcuda.so.1`,
580+ recommended on DGX Spark). No system CUDA Toolkit is needed.

### 1. Install

**Option A — One-line binary install (any Linux distro, no `sudo`, no `apt`):**

```sh
curl -LsSf https://raw.githubusercontent.com/pmeenan/llmp/main/scripts/install.sh | sh
```

Installs relocatable binaries into `~/.local/share/llmp` with a symlink at
`~/.local/bin/llmp`, verifying `SHA256SUMS.txt` automatically. Pass
`--channel stable` or `--version <tag>` to pin a release.

**Option B — Debian / Ubuntu (`arm64` DGX Spark, `amd64` Ubuntu 24.04/26.04):**

Use the signed `apt` repository (or download a `.deb` from GitHub Releases) to
install `/usr/bin/llmp`, `/usr/libexec/llmp/llmp-runtime`, `llmp.service`, and
`llmp-update.timer`. See [docs/install.md](docs/install.md) for full `apt`
repository, direct `.deb`/`.tar.gz`, Docker/OCI, and source-build instructions.

### 2. Initialize and check the host

```sh
llmp doctor
llmp init
```

`llmp doctor` checks the build, configuration, storage roles, NVIDIA driver,
VMM support, and RDMA. `llmp init` walks through first-run setup (storage,
optional Hugging Face token and Tailscale HTTPS, a hardware-sized starter model
from `llmp catalog`, and starting the service). You can also install models
directly at any time:

```sh
llmp catalog
llmp install qwen4-35b-a3b-nvfp4
```

### 3. Chat, script, monitor, and connect your clients

```sh
llmp chat                    # Interactive terminal chat (default model)
llmp run "Summarize this."   # Single-shot JSON envelope (daemon-first or --standalone)
llmp run --batch jobs.ndjson --output-dir ./out   # One model load across NDJSON frames
llmp describe --json         # Self-describing CLI manifest & exit codes 0-5
llmp skill cli               # CLI-mode SKILL.md for shell-capable agents
llmp mcp                     # Full-capability stdio MCP server (21 default tools)
llmp top                     # Live console monitor (GPU, VMM, queues, tok/s)
llmp client opencode         # Emit ready-to-run CLI & config for your client
llmp client skill claude-code
```

## Model highlights

Support is earned per checkpoint and recorded in
[docs/model-support.md](docs/model-support.md) (with hardware-aware catalog
recommendations in `llmp catalog`). Highlights across **GGUF, NVFP4, FP8, EXL3,
MLX, and BF16**:

- **General & agentic LLMs / VLMs:** `Qwen4-35B-A3B` (NVFP4, EXL3, GGUF, IQ3_XXS,
  FP8, MLX; DFlash2/MTP drafters), `DeepSeek-V4-Flash`, `Gemma-4` (26B-A4B, 31B,
  12B, E4B, E2B; MTP drafters), `Qwen3.8-Flash-Next` / `Qwen3.8-27B`,
  `Nemotron-3.5` (Bolt, Lightning), `Mistral-Small-4-119B` (NVFP4 + EAGLE)
- **Structured decision models (`/v1/systemone`):** `NVIDIA-Nemotron-3.5-Decision-8B`
  (BF16, NVFP4), `Clef-Flash`, `Clef-2`
- **Image generation & editing (`/v1/images/*`):** `Qwen-Image-2.1`,
  `FLUX.2-klein-9B`
- **Speech & audio (`/v1/audio/*`):** `Qwen3-TTS` (0.6B, 1.7B),
  `Whisper-large-v3-turbo`
- **Embeddings (`/v1/embeddings`):** `EmbeddingGemma-2`

Run `llmp catalog --all` to inspect every curated short name, approximate VRAM
footprint, drafter pairing, and qualification status.

## Key properties

- **Explicit CUDA VMM + node-wide catalog** — llmpalooza reserves, maps, and
  unmaps backing itself, keeping identity, address, and occupancy separate.
- **Partial cross-model eviction & bounded spill** — reclaims extents across
  models instead of whole-model unloads; spills reusable conversation state to
  disk under `[memory]` budgets (`D-055`, `D-146`).
- **On-demand MoE experts, no substitution** — acquires the selected experts'
  closure at the routing boundary and never drops or substitutes experts.
- **Prepared, hashed artifacts** — checkpoints are untrusted input; the native
  importer validates hashes, lengths, and metadata without executing checkpoint
  code. Weights stay in source encoding and decode on-chip.
- **Native C++23 runtime, one process per node** — Clang-first, no interpreter
  in serving, paging, or scheduling; optional helper processes (like `llmp-mcp`
  and import jobs) stay outside the hot path.
- **Capability-gated kernels & swappable dispatch** — selects GGML, ExLlamaV3,
  and native kernels by queried hardware capabilities (`execution::Feature`),
  never hard-coded SKU whitelists.
- **Local-first, privacy by default** — loopback and tailnet bindings by
  default, optional role-scoped API keys (`inference` / `admin`), local
  name-constrained CA or Tailscale HTTPS, and no prompt/KV logging by default.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/install.md](docs/install.md) | `apt` repo, `install.sh`, `.deb`/`.tar.gz`, Docker/OCI, source build, Tailscale HTTPS, `local_ca`, client wiring, updates, uninstall, troubleshooting |
| [docs/cli-reference.md](docs/cli-reference.md) | Every `llmp` and `llmp-mcp` subcommand, flag, environment variable, and exit code |
| [docs/model-support.md](docs/model-support.md) | Per-checkpoint support matrix, pins, quality checks, and D-142 performance results |
| [docs/client-api-baseline.md](docs/client-api-baseline.md) | OpenAI, Anthropic, Gemini, FIM, Ollama, `/mcp`, `SKILL.md`, and client discovery contract |
| [docs/runtime-serving.md](docs/runtime-serving.md) | Configuration keys, serving behavior, `/llmp/v1/*`, switching policies, `SIGHUP` reload, metrics |
| [docs/architecture.md](docs/architecture.md) | Processes, layers, residency, providers, and pager invariants |
| [docs/plan.md](docs/plan.md) | Milestone roadmap (M3.11 beta, Pre-M4, M4–M10) |
| [docs/decisions.md](docs/decisions.md) | Architectural decision log (`D-NNN`) |
| [CHANGELOG.md](CHANGELOG.md) | Keep a Changelog release history |
| [AGENTS.md](AGENTS.md) | Repository constraints, doc map, and contributor/agent workflow |

## Building from source

Development uses a pinned SDK provisioned by [mise](https://mise.jdx.dev) under
your home directory (no system compiler changes):

```sh
mise trust
mise run setup     # provisions pinned SDK & third-party sources
mise run build     # builds build/native/ (or build/spark-native/ on DGX Spark)
mise run test      # runs unit and contract tests
```

See [docs/install.md#5-build-from-source](docs/install.md#5-build-from-source) and
[toolchains/README.md](toolchains/README.md) for presets (`native`, `cpu`,
`cross`, `spark-native`, sanitizers) and packaging (`mise run package`).

## License

Llmpalooza's original code is licensed under [Apache-2.0](LICENSE) (see
[NOTICE](NOTICE) and [LICENSES/](LICENSES/)). Core dependencies use permissive
licenses or MPL-2.0; optional copyleft modules can be disabled at build time
(`--modules ''`, verified on every release). See
[docs/licensing.md](docs/licensing.md) for the full dependency and notice audit.
