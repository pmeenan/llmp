<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CLI Reference

Complete reference for the `llmp` CLI (`src/cli/`) and the companion
`llmp-mcp` Streamable HTTP MCP server (`src/mcp/main.cc`).

## Exit codes

Defined in `src/cli/cli.h`:

| Code | Constant | Meaning |
| --- | --- | --- |
| `0` | `kExitOk` | Command (or all batch frames) succeeded |
| `1` | `kExitFailure` | Runtime error, transport/I/O failure, non-auth/non-404 HTTP error, or `llmp doctor` found a problem |
| `2` | `kExitUsage` | Invalid command, missing/unknown flag, bad JSON schema, or malformed NDJSON frame |
| `3` | `kExitLockBusy` | Exclusive GPU lockfile busy or `--lock-timeout` elapsed |
| `4` | `kExitNotFound` | Missing input file, model, runtime binary, or HTTP 404 |
| `5` | `kExitAuth` | Authentication or authorization failure (HTTP 401/403) |

*(The `llmp-runtime` daemon also uses `75` for temporary driver/device-not-ready startup failures and `78` for non-retriable configuration, storage-role, or lock refusals.)*

## Environment variables

Verified across `src/cli/` and `src/mcp/main.cc`:

| Variable | Used by | Purpose |
| --- | --- | --- |
| `LLMP_CONFIG` | `config`, `model`, `init`, `chat`, `run`, `mcp`, `describe`, `skill`, `bench`, `top`, `service`, `client`, `archive` | Override default config file (`/etc/llmp/llmp.toml`) when `--config` is omitted |
| `LLMP_ENDPOINT` | `chat`, `run`, `mcp`, `bench`, `top`, `mcp-media` | Default HTTP/HTTPS front-door URL (default `http://127.0.0.1:8114`) |
| `LLMP_URL` | `warm`, `unload`, `ps` | Default inference front-door URL when `--url` is omitted |
| `LLMP_MANAGEMENT_URL` | `health`, `models`, `ls`, `jobs`, `rm`, `prune`, `install`, `warm`, `unload`, `ps`, `top` | Default management API URL (default `http://127.0.0.1:8115` or `[management] port`) |
| `LLMP_API_KEY` | `chat`, `run`, `mcp`, `bench`, `top`, `mcp-media`, management CLI calls | Optional bearer API key (`Authorization: Bearer ...`) |
| `LLMP_CA_CERT` | `mcp-media` | Optional PEM CA bundle path for `https://` endpoints |
| `XDG_RUNTIME_DIR` | `run`, `mcp` | Directory for the default exclusive GPU `flock` mutex (`$XDG_RUNTIME_DIR/llmp-gpu.lock`, falling back to `/tmp/llmp-gpu-<uid>.lock`) |
| `HF_TOKEN` | `auth hf set` | Hugging Face token read when setting credentials via environment |
| `XDG_CONFIG_HOME` / `HOME` | `auth`, `init` | Default user config directory (`~/.config/llmp/...`) |
| `XDG_STATE_HOME` / `HOME` | `init` | Default non-root persistent data directory (`~/.local/state/llmp`), separate from replaceable binaries in `~/.local/share/llmp` |
| `LLMP_MCP_UPSTREAM` | `llmp-runtime` | Override upstream URL for `/mcp` proxy (by default `llmp-runtime` supervises `llmp-mcp` on an ephemeral loopback port) |
| `LLMP_UPSTREAM` | `llmp-mcp` | Override `--upstream` (default `http://127.0.0.1:8114`) |
| `LLMP_PUBLIC_URL` | `llmp-mcp` | Override `--public-url` advertised in MCP guides (defaults to `--upstream`) |

*(Never pass secrets as CLI arguments on shared hosts; use `llmp auth hf set`,
`--stdin`, or environment variables.)*

---

## Global options

```text
llmp --version [--json]  Print version, commit, license profile, SDK, and target
llmp --help | -h         Print top-level usage and command summary
```

---

## Diagnostics & catalog

### `llmp doctor`

Report build metadata, host capabilities, node configuration, storage roles,
NVIDIA driver / GPU 0 compute capability / VMM support / backing granularity,
and RDMA ports. Exits `1` if the host cannot run this build or has a
configuration/storage problem.

```text
llmp doctor [--config FILE] [--json]
```

- `--config FILE` — Node config (default `/etc/llmp/llmp.toml` and `/etc/llmp/llmp.d/`).
- `--json` — Emit machine-readable JSON diagnostics.
- Sets `CUDA_CACHE_DISABLE=1` internally so it writes no JIT cache under `$HOME`.

### `llmp catalog`

List curated checkpoints sized to detected VRAM / unified memory budget.

```text
llmp catalog [--json] [--all] [--budget-gib N] [--modality TYPE]
```

- `--json` — Machine-readable JSON output.
- `--all` — Include checkpoints larger than the detected budget.
- `--budget-gib N` — Override the detected memory budget in GiB.
- `--modality TYPE` — Filter by modality (e.g. `chat`, `vlm`, `image_gen`,
  `tts`, `stt`, `embedding`, `decision`).

---

## Authentication (`llmp auth`)

Manage the Hugging Face token and role-scoped API keys (`inference` or `admin`).
Secret files are written atomically with mode `0600` (`O_NOFOLLOW`), and full
API keys are displayed **once** at creation.

```text
llmp auth hf [set|status|clear] [--stdin] [--file PATH] [--config FILE] [--json]
llmp auth key create [--role inference|admin] [--label TEXT] [--file PATH] [--config FILE] [--json]
llmp auth key revoke <id-or-prefix> [--file PATH] [--config FILE]
llmp auth key list [--file PATH] [--config FILE] [--json]
```

- `hf set` reads from a secure prompt, `--stdin`, or `HF_TOKEN`.
- `key create` generates a 256-bit CSPRNG secret (`llmp_inf_<base64url>` or
  `llmp_adm_<base64url>`). `admin` satisfies `inference` routes too.
- `key revoke` removes the single key matching an exact ID, a prefix of at least
  8 characters, or a masked display prefix ending in `...`.
- `key list` prints metadata and masked prefixes only.
- `--file PATH` overrides the configured `[hub] token_file` or `[client] api_key_file`.

---

## Configuration (`llmp config`)

Drop-in-aware, atomic, schema-validated configuration editor (`src/config/config_edit.{h,cc}`).

```text
llmp config show [--config FILE] [--json]
llmp config get <KEY> [--config FILE] [--json]
llmp config set <KEY> <VALUE> [--config FILE]
llmp config unset <KEY> [--config FILE]
llmp config check [--config FILE] [--json]
llmp config reset [--config FILE]
llmp config tailscale enable [--mode serve|cert] [--https PORT] [--service NAME] [--config FILE] [--json]
llmp config tailscale disable [--https PORT] [--config FILE] [--json]
llmp config tailscale status [--config FILE] [--json]
```

- `tailscale enable --mode serve` (default) manages `tailscale serve` routing to
  `llmp`'s loopback listener without `CAP_NET_BIND_SERVICE`.
  - `--https PORT` — HTTPS port (`1`–`65535`, default `443`).
  - `--service NAME` — Optional Tailscale Service name matching
    `[a-z0-9][a-z0-9-]{0,62}` (`https://<name>.<tailnet>.ts.net[:<port>]`).
- `tailscale enable --mode cert` configures direct tailnet binding with
  `llmp-tailscale-cert.timer` certificate renewal.

---

## Model routing & settings (`llmp model`)

Edit per-model tables (`[models.<alias>]`), default model, and `[client.aliases]`
with full cycle/collision validation.

```text
llmp model enable <ALIAS> [--config FILE]
llmp model disable <ALIAS> [--config FILE]
llmp model set <ALIAS> [--context N] [--slots N] [--kv-encoding ENC]
               [--drafter ID] [--temperature F] [--top-p F] [--top-k N]
               [--reasoning-start S] [--reasoning-end S]
               [--max-request-class C] [--switching-policy P] [--config FILE]
llmp model default <ALIAS> [--config FILE]
llmp model alias set <ALIAS> <TARGET> [--config FILE]
llmp model alias rm <ALIAS> [--config FILE]
llmp model alias ls [--config FILE] [--json]
```

Alias names must be 1–64 characters from `a-z`, `0-9`, `.`, `_`, `-`, starting
with an alphanumeric character.

---

## Installing, importing & verifying models

### `llmp install` (and `llmp download` / `llmp archive`)

Download a Hugging Face checkpoint (or use a local path / curated short name)
into the archive and import it into the prepared artifact store. `download` and
`archive` invoke archive-only mode.

```text
llmp install <short-name|org/repo[@rev]|local-path> [--store DIRECTORY]
             [--archive DIRECTORY] [--quant PATTERN] [--init-root]
             [--archive-only] [--no-cache] [--hf-cache DIRECTORY]
             [--background] [--management-url URL] [--yes|-y]
             [--config FILE] [--endpoint URL]
llmp download <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]
llmp archive  <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]
llmp archive ls|list [--json] [--config FILE] [--archive DIR] [--store DIR]
llmp archive info <repo|id> [--json] [--config FILE] [--archive DIR] [--store DIR]
```

- `archive ls|list` and `archive info` inspect local `llmp-archive.json`
  manifests, listing `id`, `repo`, `commit`, `huggingface_url`, sizes,
  `formats`, `imported` status, and (for `info`) `files`, `variants`, and `hub`.

- `--quant PATTERN` — Glob/substring filter for quantization files.
- `--archive-only` — Stop after downloading/archiving without importing.
- `--hf-cache DIRECTORY` / `--no-cache` — Reuse or skip `~/.cache/huggingface/hub`.
- `--background` — Submit as an async job on the management API (`llmp jobs`).
- `--init-root` — Initialize missing storage root directories.
- `--yes` / `-y` — Skip interactive confirmation.

### `llmp import`

Verify a local checkpoint and publish a native format-v1 artifact.

```text
llmp import SOURCE --store DIRECTORY [--metadata-mib N] [--variant TAG]
            [--transcode q4_k|q4_0|q4_1] [--target TARGET_ID]
            [--component NAME [--draft-head IDS]]
            [--reuse-component ROLE=ARTIFACT_ID]...
            [--engram DIR]
            [--decision-backbone ID] [--speech-codec ID]
            [--strict-links] [--no-archive-event]
```

- `--store DIRECTORY` — Destination artifact store (required).
- `--metadata-mib N` — Normalization/writer metadata budget (default `4096`).
- `--variant TAG` — Optional tag (up to 64 chars) folded into artifact identity.
- `--transcode q4_k|q4_0|q4_1` — Opt-in lossy quantization of eligible 2D weights (D-108).
- `--component NAME` — Component mapping (`mtp`, `dflash2`, `eagle3`, `transformer`, `vae`, etc.).
- `--target TARGET_ID` — Stored target artifact ID for a drafter import.
- `--draft-head IDS` — Selected draft-head token IDs (requires `mtp`).
- `--reuse-component ROLE=ARTIFACT_ID` — Reuse an existing component artifact.
- `--engram DIR` — Resolve external Engram shards (DeepSeek-V4.1 shards `00047`/`00048`) from `DIR` instead of auto-discovering archived/staged revisions. Always stream-verifies SHA-256 (a `llmp-archive.json` inside `DIR` never bypasses hashing) and fails closed if missing or mismatched. Supported only for `safetensors` and `exl3` checkpoints.
- `--strict-links` / `--no-archive-event` — Link-handling and archive-event toggles.

### `llmp verify`

Deep-verify a prepared artifact directory or every artifact in a store.

```text
llmp verify [--confine] [--allow-hardlinks] [--expected-id ID]
            [--expected-content DIGEST] ARTIFACT_OR_STORE
```

### `llmp store reseal`

Rename pre-D-138 artifacts in a store to their stable IDs.

```text
llmp store reseal --store DIRECTORY --map FILE [--dry-run] [--events DIRECTORY]
```

---

## Inventory, lifecycle & management API

These commands talk to the local management API (`http://127.0.0.1:8115` or
`$LLMP_MANAGEMENT_URL`) and/or inference front door (`http://127.0.0.1:8114` or
`$LLMP_URL`).

```text
llmp health [--management-url URL]
llmp models [ARTIFACT_ID] [--management-url URL]
llmp ls [--json] [--config FILE] [--store DIR] [--management-url URL]
llmp info <MODEL> [--json] [--config FILE] [--store DIR]
llmp jobs [JOB_ID | cancel JOB_ID | retry JOB_ID] [--management-url URL]
llmp rm <ARTIFACT_ID> [--management-url URL]
llmp prune [--dry-run] [--json] [--config FILE] [--store DIR] [--spill DIR]
llmp warm <MODEL> [--conversation HANDLE] [--url URL] [--management-url URL]
llmp unload <MODEL> [--url URL] [--management-url URL]
llmp ps [--json] [--url URL] [--management-url URL]
```

- `warm` submits a non-evicting idle warm job for weights (and an optional
  continuation `--conversation HANDLE`).
- `unload` unloads a resident model cleanly.
- `prune` reports or removes unused partials, stale spill files, and orphaned
  artifacts (`--dry-run` previews without deleting).

---

## TLS & Local CA (`llmp tls`)

```text
llmp tls export-ca [--config FILE] [--out FILE]
llmp tls ca-install [--config FILE] [--ca-file PATH] [--os windows|macos|linux|all]
                    [--inline] [--uninstall] [--url BASE_URL]
```

- `export-ca` prints or writes only the public name-constrained `local_ca` PEM.
- `ca-install` outputs copy/paste PowerShell, macOS, and/or Linux commands that
  verify the certificate's exact **SHA-256 fingerprint** before trusting it and
  set `NODE_EXTRA_CA_CERTS` for Node/Bun clients.
- `--inline` embeds the ~1 KB public PEM directly instead of fetching
  `/.well-known/llmp-ca.pem`.
- `--uninstall` emits matching removal commands.

---

## Self-discovery & skills (`llmp describe`, `llmp skill`)

### `llmp describe`

Emit a self-describing CLI manifest (Markdown by default, structured JSON with
`--json`) containing build version, configured `default_model` and `aliases`,
GPU `flock` lockfile path and behavior, NDJSON request/response schema, exit
codes `0`–`5`, commands, installed models, and curated catalog entries with
Hugging Face model card URLs.

```text
llmp describe [--json] [--config FILE]
```

### `llmp skill`

Emit agent `SKILL.md` instructions directly to stdout in CLI mode (default) or
HTTP mode (matching `GET /llmp/v1/skill.md`).

```text
llmp skill [cli|http] [--url URL] [--config FILE]
```

---

## Scriptable, batch & standalone inference (`llmp run`)

Invoke any llmp HTTP inference endpoint in single-shot, batch NDJSON, or
persistent `--keepalive` mode (`src/cli/run_cmd.{h,cc}`). Routing is
**daemon-first**: `llmp run` probes `GET /healthz` on the configured local
`llmp.service` endpoint and routes there with zero GPU contention. If no
daemon responds (or `--standalone` is set), it acquires an exclusive `flock`
GPU mutex (`$XDG_RUNTIME_DIR/llmp-gpu.lock`, falling back to
`/tmp/llmp-gpu-<uid>.lock`) and spawns an ephemeral loopback `llmp-runtime`
with `--anchor <temp_dir>/enrollment`, copied drop-ins (`llmp.d/*.toml`),
loopback-only config (`[tls]` disabled), stdin bound to `/dev/null`, and
stdout redirected to stderr so stdout carries spotless JSON/NDJSON. It waits
for `GET /readyz` (200 OK) before dispatching requests and cleans up the child
and temp directory on exit, `SIGINT`, or `SIGTERM`. Explicit `--endpoint` or
`LLMP_ENDPOINT` without `--standalone` never falls back to a standalone
runtime.

```text
llmp run [OPTIONS] [PROMPT|@FILE]
```

- **Operations:** `--op` (`chat` default, `responses`, `messages`, `embed`,
  `decide`, `image`, `image-edit`, `speech`, `transcribe`, `video`, `raw`),
  `--endpoint-path PATH` (must start with `/`), `--method METHOD` (default
  `POST`), `--body JSON|@FILE`.
  - `--op decide` requires a `/v1/systemone` JSON payload with `state` and
    `questions` (via `--body` or `--input <file.json>`); `--model` and
    `--decision-layout` (`state_sees_own_question`, `state_sees_no_questions`,
    `state_sees_all_questions`) are merged as `model` and
    `decision_attention_layout`.
  - `--op speech` requires `--output-dir` so synthesized audio bytes are saved
    rather than discarded (exits `2` otherwise).
  - `--op video` polls `GET /v1/videos/{id}` until terminal status and fetches
    `GET /v1/videos/{id}/content` into `--output-dir` when completed.
- **Prompt & parameters:** `-m`/`--model NAME|default` (`default` is passed
  through to the server for route-compatible fallback), `-p`/`--prompt TEXT`
  (positional `@FILE` reads from a file), `--prompt-file PATH`, `--system TEXT`,
  `--input PATH`, `--json-schema S|@FILE`, `--decision-layout L`,
  `--voice VOICE`, `--max-tokens N`, `--temperature F`, `--output-dir DIR`.
  Existing artifact files are never overwritten (`-2`, `-3`, ... suffix).
- **Batch & keepalive:** `--batch FILE`, `--stdin`, `--keepalive[=SEC]` (default
  idle timeout `300` s), `--fail-fast`, `--dry-run`. Command-level `--op`,
  `--endpoint-path`, `--method`, and `--model` apply as defaults for frames
  that omit them.
- **Routing & locking:** `--endpoint URL` (mutually exclusive with
  `--standalone`), `--api-key KEY` (default `$LLMP_API_KEY`), `--ca-cert PATH`,
  `--standalone`, `--config FILE`, `--runtime-bin PATH`, `--lock-file PATH`,
  `--lock-timeout SEC` (default `0`; exits `3` if busy), `--timeout SEC`.

**NDJSON framing:**
- Request line keys: `id`, `op`, `path`, `method`, `model`, `prompt`, `system`,
  `body`, `output_dir`, `json_schema`, `decision_layout`, `input`, `voice`,
  `max_tokens`, `temperature`.
- Response line keys (flushed one JSON line per frame on stdout): `id`, `ok`,
  `status`, `body`, `artifacts` (`[{path, mime, sha256, bytes}]`), `elapsed_ms`,
  and optional `error`.
- When `--output-dir` is set, binary or base64 media responses (PNG/WAV/MP4) are
  written to disk and JSON base64 fields are replaced with
  `"[saved to artifact]"`.

---

## MCP adapters

### `llmp mcp` (full-capability stdio MCP)

Full-capability MCP JSON-RPC 2.0 server over stdio (`src/cli/mcp_cmd.{h,cc}`),
reusing `llmp_mcp_lib` for parity with remote Streamable HTTP `/mcp` (21 default
tools including `get_model_info`, `list_archive`, and `get_archive_info`, plus
`remove_model` when `--admin` is passed). Uses daemon-first auto-routing with
exclusive GPU `flock` standalone fallback; logs go strictly to stderr.

```text
llmp mcp [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--standalone]
         [--admin] [--config FILE] [--runtime-bin PATH]
         [--lock-file PATH] [--lock-timeout SEC] [--timeout SEC]
```

### `llmp mcp-media` (legacy media-only stdio)

Run an MCP JSON-RPC 2.0 media server over stdio (supports `http://` and
`https://` endpoints, local file-path I/O, `list_media_models`, and
`cancel_video`).

```text
llmp mcp-media [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--timeout SECONDS]
```

- `--endpoint URL` — Front-door URL (default `$LLMP_ENDPOINT` or `http://127.0.0.1:8114`).
- `--api-key KEY` — Optional bearer key (default `$LLMP_API_KEY`).
- `--ca-cert PATH` — Optional CA PEM bundle (default `$LLMP_CA_CERT`).
- `--timeout SECONDS` — Request timeout (default `300`).

### `llmp-mcp` (separate-process Streamable HTTP `/mcp` server)

Binary built from `src/mcp/main.cc`. By default `llmp-runtime` supervises
`llmp-mcp` on an ephemeral loopback port behind its hardened `/mcp` reverse
proxy (override with `LLMP_MCP_UPSTREAM`), forwarding `Authorization` /
`X-Api-Key` and honoring the proxy-verified `X-Llmp-Auth-Scope` header
(`anonymous`, `inference`, `admin`).

```text
llmp-mcp [--listen HOST:PORT] [--upstream URL] [--public-url URL]
         [--ca-cert PATH] [--timeout SECONDS] [--max-artifact-bytes N]
         [--version] [--help|-h]
```

- `--listen HOST:PORT` — Loopback bind address (default `127.0.0.1:8116`; non-loopback rejected).
- `--upstream URL` — `llmp-runtime` URL (default `$LLMP_UPSTREAM` or `http://127.0.0.1:8114`).
- `--public-url URL` — Public URL advertised in `llmp://guide` (default `$LLMP_PUBLIC_URL` or `--upstream`).
- `--ca-cert PATH` — Optional PEM CA bundle for HTTPS upstream verification.
- `--timeout SECONDS` — Request timeout (default `300`).
- `--max-artifact-bytes N` — Max in-memory `art_...` artifact handle store size (default `67108864`, 64 MiB).

---

## Onboarding, interactive chat, benchmark & monitoring

### `llmp init`

First-run onboarding wizard: checks hardware/storage, writes validated
`llmp.toml` (respecting existing `storage.installed` and `[hub] token_file` when
present), optionally configures Hugging Face auth and Tailscale, installs a
starter model sized to the memory budget (passing `--init-root` for a fresh
archive root), and starts `llmp.service`. Non-root persistent data defaults to
`$XDG_STATE_HOME/llmp` (`~/.local/state/llmp`). In non-interactive mode without
`--yes` or `--model`, model download is skipped with a hint.

```text
llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME]
          [--tailscale] [--no-start] [--skip-model] [--help]
```

### `llmp chat`

Built-in terminal chat client backed by `/v1/chat/completions` with streaming
SSE output and multi-turn `llmp-continuation` reuse. Interactive REPL turns omit
`llmp-retain` so the server retains continuations, closing the active handle via
`POST /llmp/v1/continuations/close` on `/exit`, `/quit`, `/reset`, and `/model`;
one-shot `-p` prompts send `llmp-retain: final`.

```text
llmp chat [model] [-p/--prompt TEXT] [--system TEXT] [--endpoint URL]
          [--api-key KEY] [--ca-cert PATH] [--max-tokens N]
          [--temperature F] [--no-stream] [--json] [--help]
```

REPL commands: `/exit`, `/quit`, `/reset`, `/model <name>`, `/help`.

### `llmp bench`

Quick local prefill/decode sanity benchmark over streaming
`/v1/chat/completions`. Includes a unique per-repeat nonce to prevent prefix
caching from distorting cold prefill timings, and fails on SSE `{"error": ...}`
payloads, missing `[DONE]`/`finish_reason`, or zero generated tokens.

```text
llmp bench [model] [--prompt-tokens N] [--max-tokens N] [--repeats N]
           [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--json] [--help]
```

### `llmp top`

Live `btop`-style console monitor backed by `/metrics`, `/llmp/v1/status`
(fallback `/llmp/v1/node/status` using `[management] port`), and device
telemetry. Accepts only `http://` and `https://` URLs.

```text
llmp top [--endpoint URL] [--management-url URL] [--api-key KEY]
         [--ca-cert PATH] [--interval MS] [--once] [--json]
         [--no-color] [--help]
```

Interactive keys: `q` / Ctrl-C (quit), `r` (refresh), `p` (pause/resume),
`+` / `-` (adjust interval in 250 ms steps).

---

## Service lifecycle, clients, completions & topic help

### `llmp service`

Systemd service lifecycle, journal wrapper, and idle-only auto-updater (invoked
by `packaging/llmp-update.service`).

```text
llmp service install [--user] [--config FILE] [--dry-run]
llmp service start|stop|restart|reload|enable|disable [--user]
llmp service status [--user] [--config FILE] [--json]
llmp service logs [--user] [-f] [-n N] [--since SPEC]
llmp service update [--auto] [--check] [--dry-run] [--json] [--config FILE] [--user]
```

### `llmp client`

Emit ready-to-run CLI commands, config snippets (never embedding raw secrets),
and `SKILL.md` install commands.

```text
llmp client <opencode|claude-code|codex|gemini|antigravity|cursor|openai|ollama|env>
            [--url BASE_URL] [--model MODEL] [--config FILE] [--json]
llmp client config --client <TARGET> [--url BASE_URL] [--model MODEL] [--config FILE] [--json]
llmp client skill [claude-code|codex|opencode|antigravity|gemini|cursor|agents|all]
                  [--url BASE_URL] [--os linux|macos|windows|all] [--config FILE] [--json]
llmp client list
```

### `llmp completion`

Generate shell completion scripts:

```text
llmp completion <bash|zsh|fish>
```

### `llmp help`

Show focused built-in help for a topic (`run`, `batch`, `models`, `config`,
`service`, `tailscale`, `tls`, `mcp`, `clients`, `auth`, `env`, `exit-codes`):

```text
llmp help [topic]
```
