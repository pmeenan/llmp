// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/help.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "base/build_info.h"
#include "base/json.h"
#include "base/report.h"
#include "cli/cli.h"
#include "providers/device_probe.h"

namespace llmp::cli {
namespace {

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

constexpr std::array<std::string_view, 12> kTopics = {
    "run", "batch", "models", "config", "service", "tailscale",
    "tls", "mcp",   "clients", "auth",  "env",     "exit-codes",
};

constexpr std::string_view kTopicRun =
    "Topic: run\n"
    "\n"
    "Invoke any llmp HTTP inference endpoint from the CLI in single-shot, batch\n"
    "NDJSON, or persistent --keepalive mode. Daemon-first by default: probes\n"
    "GET /healthz on the configured local llmp.service; otherwise (or with\n"
    "--standalone) acquires an exclusive GPU flock mutex ($XDG_RUNTIME_DIR/\n"
    "llmp-gpu.lock, or /tmp/llmp-gpu-<uid>.lock) and spawns an ephemeral loopback\n"
    "llmp-runtime (child logs redirected to stderr).\n"
    "\n"
    "Usage:\n"
    "  llmp run [OPTIONS] [PROMPT|@FILE]\n"
    "\n"
    "Operations:\n"
    "  --op OP               chat (default), responses, messages, embed, decide,\n"
    "                        image, image-edit, speech, transcribe, video, raw\n"
    "  --endpoint-path PATH  explicit HTTP path (must start with '/')\n"
    "  --method METHOD       HTTP method for raw calls (default POST)\n"
    "  --body JSON|@FILE     raw JSON request body\n"
    "\n"
    "Prompt & parameters:\n"
    "  -m, --model NAME      model ID, alias, or 'default' (client.default_model\n"
    "                        or first compatible installed model)\n"
    "  -p, --prompt TEXT     prompt text (or positional arg; @FILE reads a file)\n"
    "  --prompt-file PATH    read prompt text from file\n"
    "  --system TEXT         optional system prompt\n"
    "  --input PATH          multimodal file (image/audio/PDF) or JSON for decide\n"
    "  --json-schema S|@FILE JSON Schema for structured output\n"
    "  --decision-layout L   decision_attention_layout for --op decide:\n"
    "                        state_sees_own_question, state_sees_no_questions,\n"
    "                        or state_sees_all_questions\n"
    "  --voice VOICE         voice name for --op speech\n"
    "  --max-tokens N        maximum generated tokens\n"
    "  --temperature F       sampling temperature\n"
    "  --output-dir DIR      save binary/base64 media to DIR with SHA-256 metadata\n"
    "\n"
    "Routing & locking:\n"
    "  --endpoint URL        explicit HTTP/HTTPS URL (exclusive with --standalone)\n"
    "  --api-key KEY         bearer token (default $LLMP_API_KEY)\n"
    "  --ca-cert PATH        PEM CA bundle for https:// endpoints\n"
    "  --standalone          force ephemeral loopback llmp-runtime + GPU lock\n"
    "  --config FILE         node config path (default /etc/llmp/llmp.toml)\n"
    "  --runtime-bin PATH    explicit llmp-runtime binary path\n"
    "  --lock-file PATH      GPU lockfile path\n"
    "  --lock-timeout SEC    wait up to SEC seconds for lock (default 0; exit 3)\n"
    "  --timeout SEC         per-request HTTP timeout in seconds (default 0)\n"
    "\n"
    "See also: `llmp help batch`, `llmp describe --json`, `llmp skill cli`.\n";

constexpr std::string_view kTopicBatch =
    "Topic: batch\n"
    "\n"
    "Process multiple inference requests over one model load using NDJSON on\n"
    "stdout (flushed one JSON line per frame; logs strictly on stderr).\n"
    "\n"
    "Modes:\n"
    "  llmp run --batch FILE [OPTIONS]          process frames from FILE\n"
    "  llmp run --stdin [OPTIONS]               process frames from stdin\n"
    "  llmp run --keepalive[=SEC] [OPTIONS]     stay open until EOF or idle timeout\n"
    "                                           (default 300 s)\n"
    "  --fail-fast                              abort batch on first failed frame\n"
    "  --dry-run                                validate frames/files/schemas only\n"
    "\n"
    "Request frame keys:\n"
    "  id, op, path, method, model, prompt, system, body, output_dir,\n"
    "  json_schema, decision_layout, input, voice, max_tokens, temperature\n"
    "\n"
    "Response frame keys:\n"
    "  id, ok, status, body, artifacts ([{path, mime, sha256, bytes}]),\n"
    "  elapsed_ms, error (optional)\n"
    "\n"
    "When --output-dir is set, raw binary or base64 media payloads (PNG/WAV/MP4)\n"
    "are written to disk and JSON base64 fields become \"[saved to artifact]\".\n"
    "Exit code is 0 if all frames succeed, else the first failing frame's code\n"
    "(2 malformed JSON/schema, 3 lock busy, 4 missing file/404, 5 HTTP 401/403).\n";

constexpr std::string_view kTopicModels =
    "Topic: models\n"
    "\n"
    "Curate, install, configure, inspect, warm, unload, and prune models.\n"
    "\n"
    "Commands:\n"
    "  llmp catalog [--json] [--all] [--budget-gib N] [--modality KIND]\n"
    "      List curated checkpoints sized to detected memory/VRAM budget.\n"
    "  llmp install <short-name|org/repo[@rev]|local-path> [options]\n"
    "      Download (when remote) and import a model into the artifact store.\n"
    "  llmp download <short-name|org/repo[@rev]> [--archive DIR] [--quant PAT]\n"
    "      Download checkpoint files to the archive without importing.\n"
    "  llmp import SOURCE --store DIR [--metadata-mib N] [--target ID] [--component NAME]\n"
    "      Verify an untrusted checkpoint and publish a prepared v1 artifact.\n"
    "  llmp model enable|disable <ALIAS> [--config FILE]\n"
    "  llmp model set <ALIAS> [--context N] [--slots N] [--kv-encoding ENC] [--drafter ID]\n"
    "  llmp model default <ALIAS> [--config FILE]\n"
    "  llmp model alias set|rm|ls ...\n"
    "  llmp ls [--json]         List active/configured and store models with HF links.\n"
    "  llmp info <MODEL> [--json]  Show model settings, capabilities, and HF URL.\n"
    "  llmp archive ls|info <REPO|ID> [--json] [--archive DIR] [--store DIR]\n"
    "                           Inspect local archived checkpoints and import status.\n"
    "  llmp ps [--json]         Show resident models and active requests.\n"
    "  llmp top [--endpoint URL] [--once] [--json]\n"
    "                           Live monitor of telemetry, memory, and throughput.\n"
    "  llmp bench [MODEL] [--prompt-tokens N] [--max-tokens N] [--repeats N]\n"
    "                           Quick local prefill/decode benchmark.\n"
    "  llmp warm <MODEL> [--conversation HANDLE]\n"
    "  llmp unload <MODEL>\n"
    "  llmp rm <ARTIFACT_ID>    Remove an artifact after quiescence.\n"
    "  llmp prune [--dry-run] [--json]\n";

constexpr std::string_view kTopicConfig =
    "Topic: config\n"
    "\n"
    "Configuration files are strict TOML 1.1 (schema_version = 2):\n"
    "  Main file:   /etc/llmp/llmp.toml (override with --config FILE or LLMP_CONFIG)\n"
    "  Drop-ins:    /etc/llmp/llmp.d/*.toml (merged in bytewise order)\n"
    "\n"
    "Commands:\n"
    "  llmp config show [--config FILE] [--json]\n"
    "  llmp config get <KEY> [--config FILE] [--json]\n"
    "  llmp config set <KEY> <VALUE> [--config FILE]\n"
    "  llmp config unset <KEY> [--config FILE]\n"
    "  llmp config check [--config FILE] [--json]\n"
    "  llmp config reset [--config FILE]\n"
    "  llmp config tailscale enable|disable|status [--mode serve|cert]\n"
    "                        [--https PORT] [--service NAME] [--config FILE] [--json]\n"
    "\n"
    "Key sections: [storage], [client], [management], [memory], [tls],\n"
    "[tailscale], [service], [hub], [models.<name>].\n"
    "Changes to [client] api_keys/cors/aliases and TLS certificates reload via\n"
    "`llmp service reload` (SIGHUP).\n";

constexpr std::string_view kTopicService =
    "Topic: service\n"
    "\n"
    "Manage the llmpalooza systemd service and idle-only automatic updates.\n"
    "\n"
    "Commands:\n"
    "  llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME]\n"
    "            [--tailscale] [--no-start] [--skip-model]\n"
    "  llmp service install [--user] [--config FILE] [--dry-run]\n"
    "  llmp service start|stop|restart|reload [--user]\n"
    "  llmp service enable|disable [--user]\n"
    "  llmp service status [--user] [--config FILE] [--json]\n"
    "  llmp service logs [--user] [-f] [-n N] [--since SPEC]\n"
    "  llmp service update [--auto] [--check] [--dry-run] [--json] [--config FILE]\n"
    "\n"
    "Auto-updates (default on, opt out with `llmp config set service.auto_update false`):\n"
    "  Channel:   `service.update_channel` = \"beta\" (default) or \"stable\"\n"
    "  Safety:    `llmp-update.timer` runs `llmp service update --auto` daily.\n"
    "             Inside containers it is a clean no-op (exit 0).\n"
    "             When active inference requests, streams, or jobs exist, it\n"
    "             defers cleanly (exit 0, status \"deferred_busy\").\n"
    "  Status:    Persisted in <state>/update-status.json; shown by `llmp doctor`\n"
    "             and `llmp service status`.\n";

constexpr std::string_view kTopicTailscale =
    "Topic: tailscale\n"
    "\n"
    "Expose llmpalooza securely on your tailnet with automatic Tailscale HTTPS.\n"
    "\n"
    "Commands:\n"
    "  llmp config tailscale status [--config FILE] [--json]\n"
    "  llmp config tailscale enable --mode serve [--https 443] [--service NAME]\n"
    "  llmp config tailscale enable --mode cert [--https 8114]\n"
    "  llmp config tailscale disable [--https PORT]\n"
    "\n"
    "In `serve` mode, Tailscale terminates trusted HTTPS on `*.ts.net` and\n"
    "proxies to the local llmp listener. In `cert` mode, `llmp-tailscale-cert.timer`\n"
    "provisions and renews certificates for the node's MagicDNS name.\n";

constexpr std::string_view kTopicTls =
    "Topic: tls\n"
    "\n"
    "Front-door TLS supports a node-local name-constrained CA (default on for\n"
    "non-loopback binds), custom PEM certificates ([[tls.certificate]]), and\n"
    "Tailscale HTTPS/certs.\n"
    "\n"
    "Commands:\n"
    "  llmp tls export-ca [--config FILE] [--out FILE]\n"
    "  llmp tls ca-install [--config FILE] [--ca-file PATH] [--os windows|macos|linux|all]\n"
    "                      [--inline] [--uninstall] [--url BASE_URL]\n"
    "\n"
    "Clients connecting to a local_ca HTTPS endpoint on a LAN IP or `.local`\n"
    "name can fetch and verify the public CA cert using the SHA-256 DER\n"
    "fingerprint printed by `llmp tls ca-install`.\n";

constexpr std::string_view kTopicMcp =
    "Topic: mcp\n"
    "\n"
    "llmpalooza provides three MCP integration paths:\n"
    "  1. Remote Streamable HTTP `/mcp` (`llmp-mcp`, D-005), supervised by\n"
    "     `llmp-runtime` on an ephemeral loopback port (override with\n"
    "     `LLMP_MCP_UPSTREAM=http://127.0.0.1:PORT`).\n"
    "  2. Full-capability stdio MCP (`llmp mcp`), reusing `llmp_mcp_lib` for\n"
    "     parity with `/mcp` (21 default tools including `get_model_info`,\n"
    "     `list_archive`, `get_archive_info`, plus `remove_model` with `--admin`).\n"
    "     Daemon-first with exclusive GPU flock standalone fallback.\n"
    "  3. Legacy media-only stdio MCP (`llmp mcp-media`).\n"
    "\n"
    "Full stdio MCP:\n"
    "  llmp mcp [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--standalone]\n"
    "           [--admin] [--config FILE] [--runtime-bin PATH]\n"
    "           [--lock-file PATH] [--lock-timeout SEC] [--timeout SEC]\n"
    "\n"
    "Media-only stdio MCP:\n"
    "  llmp mcp-media [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--timeout SECONDS]\n"
    "\n"
    "Discovery endpoints:\n"
    "  GET / (Accept: text/markdown | application/json | text/html)\n"
    "  GET /llms.txt\n"
    "  GET /llmp/v1/openapi.json\n"
    "  GET /.well-known/mcp/server-card.json\n"
    "  GET /llmp/v1/skill.md (alias /.well-known/llmp-skill.md)\n";

constexpr std::string_view kTopicClients =
    "Topic: clients\n"
    "\n"
    "Generate ready-to-run client CLI commands, config snippets, manifests, and\n"
    "skill documents (never embedding raw API keys):\n"
    "\n"
    "  llmp describe [--json] [--config FILE]\n"
    "  llmp skill [cli|http] [--url BASE_URL] [--config FILE]\n"
    "  llmp client <opencode|claude-code|codex|gemini|antigravity|cursor|openai|ollama|env>\n"
    "              [--url BASE_URL] [--model MODEL] [--config FILE] [--json]\n"
    "  llmp client config --client <TARGET> [--url BASE_URL] [--model MODEL] [--json]\n"
    "  llmp client skill [claude-code|codex|opencode|antigravity|gemini|cursor|agents|all]\n"
    "                    [--url BASE_URL] [--os linux|macos|windows|all] [--json]\n"
    "  llmp chat [MODEL] [-p|--prompt TEXT] [--endpoint URL] [--no-stream] [--json]\n"
    "  llmp run [OPTIONS] [PROMPT|@FILE]\n"
    "\n"
    "Set `LLMP_API_KEY` in the client environment when auth is enabled.\n";

constexpr std::string_view kTopicAuth =
    "Topic: auth\n"
    "\n"
    "Manage Hugging Face tokens and role-scoped llmp API keys without placing\n"
    "secrets on the command line or echoing them to output.\n"
    "\n"
    "Commands:\n"
    "  llmp auth hf set [--stdin] [--file PATH]\n"
    "  llmp auth hf status [--file PATH] [--json]\n"
    "  llmp auth hf clear [--file PATH]\n"
    "  llmp auth key create [--role inference|admin] [--label TEXT] [--file PATH] [--json]\n"
    "  llmp auth key list [--file PATH] [--json]\n"
    "  llmp auth key revoke <ID> [--file PATH]\n"
    "\n"
    "Admin keys are a superset of inference keys and are required for\n"
    "`DELETE /llmp/v1/models/{id}`.\n";

constexpr std::string_view kTopicEnv =
    "Topic: env\n"
    "\n"
    "Environment variables:\n"
    "  LLMP_CONFIG          Default config file path (overrides /etc/llmp/llmp.toml)\n"
    "  LLMP_API_KEY         Client API key referenced by generated snippets/skills\n"
    "  LLMP_MANAGEMENT_URL  Default management API base URL (default http://127.0.0.1:8115)\n"
    "  LLMP_CLIENT_URL      Default client API base URL for lifecycle commands\n"
    "  LLMP_ENDPOINT        Default inference HTTP/HTTPS endpoint (run, mcp, chat, bench, top, mcp-media)\n"
    "  LLMP_MCP_UPSTREAM    Explicit loopback upstream URL for /mcp proxy in llmp-runtime\n"
    "  LLMP_UPSTREAM        Upstream llmp-runtime URL for llmp-mcp\n"
    "  LLMP_PUBLIC_URL      Public base URL advertised by llmp-mcp\n"
    "  HF_TOKEN             Optional Hugging Face token fallback for downloads\n";

constexpr std::string_view kTopicExitCodes =
    "Topic: exit-codes\n"
    "\n"
    "Exit codes (CLI commands in src/cli/cli.h):\n"
    "  0   ok         Success (all batch frames ok, or deferred_busy on update --auto)\n"
    "  1   failure    Runtime, probe, I/O, transport, or non-auth/non-404 HTTP error\n"
    "  2   usage      Invalid CLI flags, JSON schema, or malformed NDJSON frame\n"
    "  3   lock_busy  Exclusive GPU lockfile busy or --lock-timeout elapsed\n"
    "  4   not_found  Missing input file, model, runtime binary, or HTTP 404\n"
    "  5   auth       Authentication or authorization failure (HTTP 401/403)\n"
    "\n"
    "Service daemon (llmp-runtime) exit codes:\n"
    "  75  Temporary failure (driver/device not ready at boot; systemd retries)\n"
    "  78  Configuration, storage role, or lock error (systemd does not retry)\n";

// REUSE-IgnoreStart
constexpr std::string_view kBashCompletion =
    "# SPDX-FileCopyrightText: 2026 llmpalooza contributors\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
// REUSE-IgnoreEnd
    "_llmp_completions() {\n"
    "  local cur prev cmd\n"
    "  cur=\"${COMP_WORDS[COMP_CWORD]}\"\n"
    "  prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n"
    "  cmd=\"${COMP_WORDS[1]}\"\n"
    "  local commands=\"auth bench catalog chat client completion config describe doctor download archive health help import info init install jobs ls mcp mcp-media model models prune ps rm run service skill store tls top unload verify warm --version --help -h\"\n"
    "  if [[ ${COMP_CWORD} -eq 1 ]]; then\n"
    "    COMPREPLY=( $(compgen -W \"${commands}\" -- \"${cur}\") )\n"
    "    return 0\n"
    "  fi\n"
    "  case \"${cmd}\" in\n"
    "    help)\n"
    "      COMPREPLY=( $(compgen -W \"run batch models config service tailscale tls mcp clients auth env exit-codes ${commands}\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    completion)\n"
    "      COMPREPLY=( $(compgen -W \"bash zsh fish\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    service)\n"
    "      COMPREPLY=( $(compgen -W \"install start stop restart reload status enable disable logs update --user --config --dry-run --auto --check --json -f -n --since --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    client)\n"
    "      COMPREPLY=( $(compgen -W \"opencode claude-code codex gemini antigravity cursor openai ollama env config skill list --client --url --model --os --config --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    doctor)\n"
    "      COMPREPLY=( $(compgen -W \"--config --json\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    init)\n"
    "      COMPREPLY=( $(compgen -W \"--yes --config --store --model --tailscale --no-start --skip-model --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    chat)\n"
    "      COMPREPLY=( $(compgen -W \"-p --prompt --system --endpoint --api-key --ca-cert --max-tokens --temperature --no-stream --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    bench)\n"
    "      COMPREPLY=( $(compgen -W \"--prompt-tokens --max-tokens --repeats --endpoint --api-key --ca-cert --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    top)\n"
    "      COMPREPLY=( $(compgen -W \"--endpoint --management-url --api-key --ca-cert --interval --once --json --no-color --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    config)\n"
    "      COMPREPLY=( $(compgen -W \"show get set unset check reset tailscale enable disable status --mode --https --service --config --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    model)\n"
    "      COMPREPLY=( $(compgen -W \"enable disable set default alias rm ls --context --slots --kv-encoding --drafter --temperature --top-p --top-k --max-request-class --switching-policy --config --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    auth)\n"
    "      COMPREPLY=( $(compgen -W \"hf key set status clear create list revoke --stdin --file --role --label --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    tls)\n"
    "      COMPREPLY=( $(compgen -W \"export-ca ca-install --config --out --ca-file --os --inline --uninstall --url --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    catalog)\n"
    "      COMPREPLY=( $(compgen -W \"--json --all --budget-gib --modality --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    install|download)\n"
    "      COMPREPLY=( $(compgen -W \"--store --archive --quant --background --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    archive)\n"
    "      COMPREPLY=( $(compgen -W \"ls list info --json --config --store --archive --quant --background --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    run)\n"
    "      COMPREPLY=( $(compgen -W \"--op --endpoint-path --method --body -m --model -p --prompt --prompt-file --system --input --json-schema --decision-layout --voice --max-tokens --temperature --output-dir --batch --stdin --keepalive --fail-fast --dry-run --endpoint --api-key --ca-cert --standalone --config --runtime-bin --lock-file --lock-timeout --timeout --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    mcp)\n"
    "      COMPREPLY=( $(compgen -W \"--endpoint --api-key --ca-cert --standalone --admin --config --runtime-bin --lock-file --lock-timeout --timeout --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    describe)\n"
    "      COMPREPLY=( $(compgen -W \"--json --config --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    skill)\n"
    "      COMPREPLY=( $(compgen -W \"cli http --url --config --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    import)\n"
    "      COMPREPLY=( $(compgen -W \"--store --metadata-mib --target --component --draft-head --transcode --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    verify)\n"
    "      COMPREPLY=( $(compgen -W \"--confine --allow-hardlinks --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    store)\n"
    "      COMPREPLY=( $(compgen -W \"reseal --store --map --dry-run --events --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    ls|info|prune)\n"
    "      COMPREPLY=( $(compgen -W \"--json --config --dry-run --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    ps|warm|unload)\n"
    "      COMPREPLY=( $(compgen -W \"--json --url --conversation --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    health|models|jobs|rm)\n"
    "      COMPREPLY=( $(compgen -W \"cancel retry --management-url --json --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    mcp-media)\n"
    "      COMPREPLY=( $(compgen -W \"--endpoint --api-key --ca-cert --timeout --help\" -- \"${cur}\") )\n"
    "      ;;\n"
    "    --version)\n"
    "      COMPREPLY=( $(compgen -W \"--json\" -- \"${cur}\") )\n"
    "      ;;\n"
    "  esac\n"
    "}\n"
    "complete -F _llmp_completions llmp\n";

// REUSE-IgnoreStart
constexpr std::string_view kZshCompletion =
    "#compdef llmp\n"
    "# SPDX-FileCopyrightText: 2026 llmpalooza contributors\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
// REUSE-IgnoreEnd
    "_llmp() {\n"
    "  local -a commands topics\n"
    "  commands=(\n"
    "    'auth:Manage HF token and role-scoped API keys'\n"
    "    'bench:Run a quick local prefill/decode benchmark'\n"
    "    'catalog:List curated checkpoints sized to memory budget'\n"
    "    'chat:Open a terminal chat session'\n"
    "    'client:Generate client CLI snippets and skill install commands'\n"
    "    'completion:Generate shell completion scripts'\n"
    "    'config:Inspect, edit, validate config and Tailscale'\n"
    "    'describe:Emit self-describing CLI manifest (Markdown or --json)'\n"
    "    'doctor:Probe build, host, config, storage, GPU, ports, and services'\n"
    "    'download:Download a checkpoint to the archive'\n"
    "    'archive:Download checkpoints or inspect local archive (ls, info)'\n"
    "    'health:Query local management API health'\n"
    "    'help:Show help topics'\n"
    "    'import:Verify and import a checkpoint into the store'\n"
    "    'info:Show model metadata and resolved settings'\n"
    "    'init:Run the first-run onboarding wizard'\n"
    "    'install:Download and import a checkpoint'\n"
    "    'jobs:Inspect, cancel, or retry management jobs'\n"
    "    'ls:List configured and installed models'\n"
    "    'mcp:Run full-capability stdio MCP JSON-RPC 2.0 server'\n"
    "    'mcp-media:Run media-only stdio MCP server'\n"
    "    'model:Enable, disable, tune, default, or alias models'\n"
    "    'models:List or inspect installed artifacts'\n"
    "    'prune:Remove unreferenced artifacts'\n"
    "    'ps:List resident models and active requests'\n"
    "    'rm:Remove an installed artifact'\n"
    "    'run:Run single-shot, --batch NDJSON, --keepalive, or --standalone inference'\n"
    "    'service:Manage systemd service and idle-only auto-updates'\n"
    "    'skill:Emit CLI-mode or HTTP-mode SKILL.md'\n"
    "    'store:Maintain artifact store'\n"
    "    'tls:Export or install the local CA certificate'\n"
    "    'top:Display a live telemetry and throughput monitor'\n"
    "    'unload:Unload a resident model'\n"
    "    'verify:Deep-verify prepared artifacts'\n"
    "    'warm:Pre-warm a model'\n"
    "  )\n"
    "  topics=(run batch models config service tailscale tls mcp clients auth env exit-codes)\n"
    "  if (( CURRENT == 2 )); then\n"
    "    _describe -t commands 'llmp command' commands\n"
    "    _values 'options' '--version' '--help' '-h'\n"
    "    return\n"
    "  fi\n"
    "  case \"$words[2]\" in\n"
    "    help)\n"
    "      compadd -a topics\n"
    "      _describe -t commands 'llmp command' commands\n"
    "      ;;\n"
    "    completion)\n"
    "      _values 'shell' bash zsh fish\n"
    "      ;;\n"
    "    service)\n"
    "      _values 'service' install start stop restart reload status enable disable logs update --user --config --dry-run --auto --check --json -f -n --since --help\n"
    "      ;;\n"
    "    client)\n"
    "      _values 'client' opencode claude-code codex gemini antigravity cursor openai ollama env config skill list --client --url --model --os --config --json --help\n"
    "      ;;\n"
    "    doctor)\n"
    "      _values 'doctor' --config --json\n"
    "      ;;\n"
    "    init)\n"
    "      _values 'init' --yes --config --store --model --tailscale --no-start --skip-model --help\n"
    "      ;;\n"
    "    chat)\n"
    "      _values 'chat' -p --prompt --system --endpoint --api-key --ca-cert --max-tokens --temperature --no-stream --json --help\n"
    "      ;;\n"
    "    bench)\n"
    "      _values 'bench' --prompt-tokens --max-tokens --repeats --endpoint --api-key --ca-cert --json --help\n"
    "      ;;\n"
    "    top)\n"
    "      _values 'top' --endpoint --management-url --api-key --ca-cert --interval --once --json --no-color --help\n"
    "      ;;\n"
    "    config)\n"
    "      _values 'config' show get set unset check reset tailscale enable disable status --mode --https --service --config --json --help\n"
    "      ;;\n"
    "    tls)\n"
    "      _values 'tls' export-ca ca-install --config --out --ca-file --os --inline --uninstall --url --help\n"
    "      ;;\n"
    "    auth)\n"
    "      _values 'auth' hf key set status clear create list revoke --stdin --file --role --label --json --help\n"
    "      ;;\n"
    "    run)\n"
    "      _values 'run' --op --endpoint-path --method --body -m --model -p --prompt --prompt-file --system --input --json-schema --decision-layout --voice --max-tokens --temperature --output-dir --batch --stdin --keepalive --fail-fast --dry-run --endpoint --api-key --ca-cert --standalone --config --runtime-bin --lock-file --lock-timeout --timeout --help\n"
    "      ;;\n"
    "    mcp)\n"
    "      _values 'mcp' --endpoint --api-key --ca-cert --standalone --admin --config --runtime-bin --lock-file --lock-timeout --timeout --help\n"
    "      ;;\n"
    "    mcp-media)\n"
    "      _values 'mcp-media' --endpoint --api-key --ca-cert --timeout --help\n"
    "      ;;\n"
    "    describe)\n"
    "      _values 'describe' --json --config --help\n"
    "      ;;\n"
    "    skill)\n"
    "      _values 'skill' cli http --url --config --help\n"
    "      ;;\n"
    "    archive)\n"
    "      _values 'archive' ls list info --json --config --store --archive --quant --background --help\n"
    "      ;;\n"
    "    --version)\n"
    "      _values 'version' --json\n"
    "      ;;\n"
    "  esac\n"
    "}\n"
    "_llmp \"$@\"\n";

// REUSE-IgnoreStart
constexpr std::string_view kFishCompletion =
    "# SPDX-FileCopyrightText: 2026 llmpalooza contributors\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
// REUSE-IgnoreEnd
    "set -l llmp_cmds auth bench catalog chat client completion config describe doctor download archive health help import info init install jobs ls mcp mcp-media model models prune ps rm run service skill store tls top unload verify warm\n"
    "complete -c llmp -f\n"
    "complete -c llmp -n '__fish_use_subcommand' -a \"$llmp_cmds\"\n"
    "complete -c llmp -n '__fish_use_subcommand' -l version -d 'Print version information'\n"
    "complete -c llmp -n '__fish_use_subcommand' -l help -s h -d 'Show help'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from help' -a 'run batch models config service tailscale tls mcp clients auth env exit-codes'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from completion' -a 'bash zsh fish'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from service' -a 'install start stop restart reload status enable disable logs update'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from service' -l user -l config -l dry-run -l auto -l check -l json -l since -l help -s f -s n\n"
    "complete -c llmp -n '__fish_seen_subcommand_from client' -a 'opencode claude-code codex gemini antigravity cursor openai ollama env config skill list'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from client' -l client -l url -l model -l os -l config -l json -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from doctor' -l config -l json\n"
    "complete -c llmp -n '__fish_seen_subcommand_from init' -l yes -l config -l store -l model -l tailscale -l no-start -l skip-model -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from chat' -s p -l prompt -l system -l endpoint -l api-key -l ca-cert -l max-tokens -l temperature -l no-stream -l json -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from bench' -l prompt-tokens -l max-tokens -l repeats -l endpoint -l api-key -l ca-cert -l json -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from top' -l endpoint -l management-url -l api-key -l ca-cert -l interval -l once -l json -l no-color -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from config' -a 'show get set unset check reset tailscale enable disable status'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from config' -l mode -l https -l service -l config -l json -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from auth' -a 'hf key set status clear create list revoke'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from auth' -l stdin -l file -l role -l label -l json -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from tls' -a 'export-ca ca-install'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from tls' -l config -l out -l ca-file -l os -l inline -l uninstall -l url -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from model' -a 'enable disable set default alias rm ls'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from catalog' -l json -l all -l budget-gib -l modality -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from install download' -l store -l archive -l quant -l background -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from archive' -a 'ls list info'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from archive' -l json -l config -l store -l archive -l quant -l background -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from run' -l op -l endpoint-path -l method -l body -s m -l model -s p -l prompt -l prompt-file -l system -l input -l json-schema -l decision-layout -l voice -l max-tokens -l temperature -l output-dir -l batch -l stdin -l keepalive -l fail-fast -l dry-run -l endpoint -l api-key -l ca-cert -l standalone -l config -l runtime-bin -l lock-file -l lock-timeout -l timeout -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from mcp' -l endpoint -l api-key -l ca-cert -l standalone -l admin -l config -l runtime-bin -l lock-file -l lock-timeout -l timeout -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from mcp-media' -l endpoint -l api-key -l ca-cert -l timeout -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from describe' -l json -l config -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from skill' -a 'cli http'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from skill' -l url -l config -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from verify' -l confine -l allow-hardlinks -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from store' -a 'reseal'\n"
    "complete -c llmp -n '__fish_seen_subcommand_from ls info prune' -l json -l config -l dry-run -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from ps warm unload' -l json -l url -l conversation -l help\n"
    "complete -c llmp -n '__fish_seen_subcommand_from health models jobs rm' -l management-url -l json -l help\n";

}  // namespace

std::span<const std::string_view> HelpTopics() { return kTopics; }

std::string_view HelpTopicText(std::string_view topic) {
  if (topic == "run") return kTopicRun;
  if (topic == "batch") return kTopicBatch;
  if (topic == "models" || topic == "catalog" || topic == "install" || topic == "download" ||
      topic == "archive" || topic == "import" || topic == "model" || topic == "ls" ||
      topic == "info" || topic == "ps" || topic == "warm" || topic == "unload" ||
      topic == "rm" || topic == "prune" || topic == "models-cmd") {
    return kTopicModels;
  }
  if (topic == "config") return kTopicConfig;
  if (topic == "service") return kTopicService;
  if (topic == "tailscale") return kTopicTailscale;
  if (topic == "tls") return kTopicTls;
  if (topic == "mcp" || topic == "mcp-media") return kTopicMcp;
  if (topic == "clients" || topic == "client" || topic == "describe" || topic == "skill") {
    return kTopicClients;
  }
  if (topic == "auth") return kTopicAuth;
  if (topic == "env") return kTopicEnv;
  if (topic == "exit-codes") return kTopicExitCodes;
  return {};
}

std::string CompletionScript(std::string_view shell) {
  if (shell == "bash") return std::string(kBashCompletion);
  if (shell == "zsh") return std::string(kZshCompletion);
  if (shell == "fish") return std::string(kFishCompletion);
  return {};
}

std::string VersionJson(const base::BuildInfo& info) {
  const std::string commit = info.commit.empty() ? "unknown" : std::string(info.commit);
  const std::filesystem::path root("/");
  const std::string device = providers::DeviceIdentity(root);
  const std::uint64_t l2_bytes = providers::DeviceL2CacheBytes(root);
  base::Report device_report;
  providers::DescribeDevices(root, device_report);
  const bool has_gpu = (device != "none" && !device.empty());

  std::string out = "{";
  out += "\"version\":";
  base::json::AppendQuoted(info.version, out);
  out += ",\"commit\":";
  base::json::AppendQuoted(commit, out);
  out += std::format(",\"modified\":{}", info.modified ? "true" : "false");
  out += ",\"license_profile\":";
  base::json::AppendQuoted(info.license_profile, out);
  out += ",\"sdk\":";
  base::json::AppendQuoted(info.sdk, out);
  out += ",\"target\":";
  base::json::AppendQuoted(info.target, out);
  out += ",\"device\":";
  base::json::AppendQuoted(device, out);
  out += ",\"capabilities\":{";
  out += std::format("\"gpu_available\":{},\"l2_cache_bytes\":{}", has_gpu ? "true" : "false",
                     l2_bytes);
  out += ",\"details\":[";
  bool first = true;
  for (const base::ReportSection& section : device_report.sections) {
    for (const base::ReportLine& line : section.lines) {
      if (!first) out.push_back(',');
      first = false;
      out += "{\"section\":";
      base::json::AppendQuoted(section.title, out);
      out += ",\"key\":";
      base::json::AppendQuoted(line.key, out);
      out += ",\"value\":";
      base::json::AppendQuoted(line.value, out);
      out.push_back('}');
    }
  }
  out += "]}}\n";
  return out;
}

int HelpCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    std::string text =
        "Usage: llmp help [TOPIC]\n"
        "\n"
        "Available topics:\n";
    for (std::string_view t : kTopics) {
      text += std::format("  {}\n", t);
    }
    text += "\nRun `llmp --help` for the full command summary.\n";
    return WriteAll(out, text) ? kExitOk : kExitFailure;
  }
  if (args.size() > 1) {
    WriteAll(err, std::format("llmp help: unexpected argument '{}'\n", args[1]));
    return kExitUsage;
  }
  const std::string_view topic = args[0];
  const std::string_view body = HelpTopicText(topic);
  if (body.empty()) {
    WriteAll(err, std::format("llmp help: unknown topic '{}'\nAvailable topics: ", topic));
    for (std::size_t i = 0; i < kTopics.size(); ++i) {
      if (i > 0) WriteAll(err, ", ");
      WriteAll(err, kTopics[i]);
    }
    WriteAll(err, "\n");
    return kExitUsage;
  }
  return WriteAll(out, body) ? kExitOk : kExitFailure;
}

int CompletionCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  constexpr std::string_view kUsage = "Usage: llmp completion <bash|zsh|fish>\n";
  if (args.empty()) {
    WriteAll(err, kUsage);
    return kExitUsage;
  }
  if (args[0] == "--help" || args[0] == "-h") {
    return WriteAll(out, kUsage) ? kExitOk : kExitFailure;
  }
  if (args.size() > 1) {
    WriteAll(err, std::format("llmp completion: unexpected argument '{}'\n{}", args[1], kUsage));
    return kExitUsage;
  }
  const std::string script = CompletionScript(args[0]);
  if (script.empty()) {
    WriteAll(err, std::format("llmp completion: unsupported shell '{}'\n{}", args[0], kUsage));
    return kExitUsage;
  }
  return WriteAll(out, script) ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
