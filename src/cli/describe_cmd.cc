// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/describe_cmd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "cli/catalog.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "mcp/skill_doc.h"
#include "platform/file_lock.h"
#include "platform/files.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kDescribeUsage =
    "Usage: llmp describe [--json] [--config FILE]\n";

constexpr std::string_view kSkillUsage =
    "Usage: llmp skill [cli|http] [--url URL] [--config FILE]\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::string Quoted(std::string_view s) {
  std::string out;
  base::json::AppendQuoted(s, out);
  return out;
}

struct ExitCodeDoc {
  int code;
  std::string_view name;
  std::string_view meaning;
};

constexpr auto kExitCodes = std::to_array<ExitCodeDoc>({
    {kExitOk, "ok", "Command or all batch frames succeeded"},
    {kExitFailure, "failure", "Runtime, I/O, transport, or non-auth/non-404 HTTP error"},
    {kExitUsage, "usage", "Invalid CLI flags, schema, or malformed NDJSON frame"},
    {kExitLockBusy, "lock_busy", "Exclusive GPU lockfile busy or --lock-timeout elapsed"},
    {kExitNotFound, "not_found", "Missing input file, model, runtime binary, or HTTP 404"},
    {kExitAuth, "auth", "Authentication or authorization failure (HTTP 401/403)"},
});

struct CommandDoc {
  std::string_view name;
  std::string_view category;
  std::string_view summary;
};

constexpr auto kCommands = std::to_array<CommandDoc>({
    {"run", "inference", "Single-shot, --batch NDJSON, --keepalive, and --standalone inference"},
    {"mcp", "inference", "Full-capability stdio JSON-RPC 2.0 MCP server (reuses llmp_mcp_lib)"},
    {"mcp-media", "inference", "Legacy media-only stdio MCP server"},
    {"describe", "discovery", "Self-describing CLI manifest in Markdown or --json"},
    {"skill", "discovery", "Emit CLI-mode (default) or HTTP-mode SKILL.md for agents"},
    {"init", "ops", "Interactive first-run onboarding wizard"},
    {"chat", "inference", "Interactive terminal chat client with SSE streaming"},
    {"bench", "inference", "Local prefill/decode latency & throughput benchmark"},
    {"top", "monitoring", "Live console monitor of memory, telemetry, and throughput"},
    {"catalog", "models", "Hardware-aware curated model catalog with Hugging Face URLs"},
    {"ls", "models", "List active/configured and imported store models with capabilities & HF links"},
    {"models", "models", "List or inspect installed artifacts via the management API"},
    {"info", "models", "Inspect an active or imported model's metadata, capabilities, and HF URL"},
    {"archive", "models", "Download checkpoints or inspect local archive (archive ls|info <repo>)"},
    {"ps", "models", "Show resident models and active slots"},
    {"warm", "models", "Warm a model or conversation handle into memory"},
    {"unload", "models", "Unload a resident model"},
    {"install", "models", "Download and import a checkpoint into the artifact store"},
    {"download", "models", "Download a checkpoint into the archive without importing"},
    {"import", "models", "Verify and import a local checkpoint into a v1 artifact"},
    {"rm", "models", "Remove an installed artifact via the management API"},
    {"prune", "models", "Remove orphaned artifacts and expired spill files"},
    {"store", "ops", "Maintain the prepared artifact store (reseal)"},
    {"model", "config", "Enable, disable, configure, set default, or alias models"},
    {"config", "config", "Inspect, edit, validate, reset config and Tailscale settings"},
    {"service", "ops", "Manage llmp.service lifecycle and idle-only updates"},
    {"auth", "ops", "Manage Hugging Face tokens and role-scoped API keys"},
    {"tls", "ops", "Export or install the local name-constrained CA certificate"},
    {"client", "discovery", "Generate client snippets and skill installation commands"},
    {"doctor", "ops", "Diagnose host, GPU, memory, ports, service, and config"},
    {"health", "ops", "Query local management API health"},
    {"jobs", "ops", "List, inspect, cancel, or retry management jobs"},
    {"verify", "ops", "Deep-verify an artifact or store"},
    {"help", "discovery", "Show focused help topics"},
    {"completion", "discovery", "Generate bash, zsh, or fish shell completions"},
});

std::optional<config::NodeConfig> TryLoadConfig(
    const std::optional<std::filesystem::path>& config_file) {
  config::LoadOptions opts;
  if (config_file) {
    opts.main_file = *config_file;
    opts.main_file_optional = false;
  } else if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    opts.main_file = std::filesystem::path(env);
    opts.main_file_optional = true;
  } else {
    opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    opts.main_file_optional = true;
  }
  auto cfg = config::LoadNodeConfig(opts);
  if (!cfg) return std::nullopt;
  return std::move(*cfg);
}

struct InstalledSummary {
  std::string name;
  std::string id;
  bool is_default = false;
  bool enabled = false;
  std::string format = "unknown";
  std::string huggingface_url;
  std::vector<std::string> modalities;
  std::vector<std::string> supported_parameters;
};

std::vector<InstalledSummary> CollectInstalled(const std::optional<config::NodeConfig>& cfg) {
  std::vector<InstalledSummary> out;
  if (!cfg) return out;
  const std::filesystem::path store_dir = cfg->storage.installed;
  for (const auto& m : cfg->models) {
    InstalledSummary s;
    s.name = m.name;
    s.id = m.artifact.value_or(m.composition.value_or(""));
    s.is_default = (cfg->client.default_model == m.name);
    s.enabled = m.enabled;
    std::string repo;
    std::string mod_tag = "chat";
    if (!store_dir.empty() && !s.id.empty()) {
      if (auto text = platform::ReadSmallFile(store_dir / s.id / "spec.json", 1024 * 1024)) {
        if (auto doc = base::json::Parse(*text); doc && doc->root().is_object()) {
          const auto& root = doc->root();
          if (const auto f = root.find("format"); f && f->is_string()) {
            s.format = std::string(f->string());
          }
          if (const auto u = root.find("huggingface_url"); u && u->is_string()) {
            s.huggingface_url = std::string(u->string());
          }
          if (const auto r = root.find("repo"); r && r->is_string()) {
            repo = std::string(r->string());
          } else if (const auto src = root.find("source"); src && src->is_string()) {
            const std::string_view sv = src->string();
            if (sv.find('/') != std::string_view::npos && !sv.starts_with('/')) {
              repo = std::string(sv);
            }
          }
          if (const auto mod = root.find("modality"); mod && mod->is_string()) {
            mod_tag = std::string(mod->string());
          }
        }
      }
    }
    std::optional<CatalogEntry> cat;
    if (!repo.empty()) cat = FindCatalogByRepo(repo);
    if (!cat) cat = ResolveCatalogShortName(m.name);
    if (cat) {
      if (repo.empty()) repo = std::string(cat->repo);
      if (mod_tag == "chat" && !cat->modality.empty()) mod_tag = std::string(cat->modality);
      if (s.format == "unknown" && !cat->format.empty()) s.format = std::string(cat->format);
    }
    if (s.huggingface_url.empty() && !repo.empty()) {
      s.huggingface_url = HuggingFaceUrl(repo);
    }
    for (std::string_view mod : CatalogModalities(mod_tag)) {
      s.modalities.emplace_back(mod);
    }
    for (std::string_view p : CatalogSupportedParameters(mod_tag)) {
      s.supported_parameters.emplace_back(p);
    }
    out.push_back(std::move(s));
  }
  return out;
}

void AppendStringVecJson(const std::vector<std::string>& vec, std::string& out) {
  out.push_back('[');
  for (std::size_t i = 0; i < vec.size(); ++i) {
    if (i > 0) out.push_back(',');
    base::json::AppendQuoted(vec[i], out);
  }
  out.push_back(']');
}

std::string BuildDescribeJson(const std::optional<config::NodeConfig>& cfg) {
  const auto info = base::GetBuildInfo();
  const std::string lock_path = platform::FileLock::DefaultGpuLockPath().string();
  const std::string default_model = cfg ? cfg->client.default_model : std::string{};
  const auto installed = CollectInstalled(cfg);
  const auto catalog = CuratedCatalog();

  std::string out = "{\"version\":";
  base::json::AppendQuoted(info.version, out);
  out += ",\"default_model\":";
  base::json::AppendQuoted(default_model, out);

  out += ",\"aliases\":{";
  if (cfg) {
    bool first = true;
    for (const auto& [alias, target] : cfg->client.aliases) {
      if (!first) out.push_back(',');
      first = false;
      base::json::AppendQuoted(alias, out);
      out.push_back(':');
      base::json::AppendQuoted(target, out);
    }
  }
  out += "}";

  out += ",\"lockfile\":{\"default_path\":";
  base::json::AppendQuoted(lock_path, out);
  out += ",\"flag\":\"--lock-file\",\"timeout_flag\":\"--lock-timeout\","
         "\"busy_exit_code\":3,\"behavior\":\"daemon-first; acquires exclusive flock only when "
         "spawning standalone llmp-runtime\"}";

  out += ",\"ndjson_schema\":{"
         "\"request\":{\"id\":\"string\",\"op\":\"chat|responses|messages|embed|decide|image|"
         "image-edit|speech|transcribe|video|raw\",\"path\":\"/v1/...\",\"method\":\"POST\","
         "\"model\":\"string|default\",\"prompt\":\"string\",\"system\":\"string\","
         "\"body\":\"object (full HTTP-identical payload)\",\"output_dir\":\"string\","
         "\"json_schema\":\"object|string\",\"max_tokens\":\"integer\",\"temperature\":\"number\","
         "\"decision_layout\":\"string (state_sees_own_question|state_sees_no_questions|"
         "state_sees_all_questions)\",\"input\":\"string (file path)\",\"voice\":\"string\"},"
         "\"response\":{\"id\":\"string\",\"ok\":\"boolean\",\"status\":\"integer\","
         "\"body\":\"any\",\"artifacts\":[{\"path\":\"string\",\"mime\":\"string\","
         "\"sha256\":\"string\",\"bytes\":\"integer\"}],\"elapsed_ms\":\"number\","
         "\"error\":\"string (optional)\"}}";

  out += ",\"exit_codes\":[";
  for (std::size_t i = 0; i < kExitCodes.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += std::format("{{\"code\":{},\"name\":{},\"meaning\":{}}}", kExitCodes[i].code,
                       Quoted(kExitCodes[i].name), Quoted(kExitCodes[i].meaning));
  }
  out += "]";

  out += ",\"commands\":[";
  for (std::size_t i = 0; i < kCommands.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += std::format("{{\"name\":{},\"category\":{},\"summary\":{}}}", Quoted(kCommands[i].name),
                       Quoted(kCommands[i].category), Quoted(kCommands[i].summary));
  }
  out += "]";

  out += ",\"installed_models\":[";
  for (std::size_t i = 0; i < installed.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& m = installed[i];
    out += "{\"name\":" + Quoted(m.name);
    out += ",\"id\":" + Quoted(m.id);
    out += std::format(",\"default\":{},\"enabled\":{}", m.is_default ? "true" : "false",
                       m.enabled ? "true" : "false");
    out += ",\"format\":" + Quoted(m.format);
    out += ",\"huggingface_url\":" + Quoted(m.huggingface_url);
    out += ",\"modalities\":";
    AppendStringVecJson(m.modalities, out);
    out += ",\"supported_parameters\":";
    AppendStringVecJson(m.supported_parameters, out);
    out.push_back('}');
  }
  out += "]";

  out += ",\"catalog_models\":[";
  for (std::size_t i = 0; i < catalog.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& c = catalog[i];
    out += "{\"short_name\":" + Quoted(c.short_name);
    out += ",\"display_name\":" + Quoted(c.display_name);
    out += ",\"repo\":" + Quoted(c.repo);
    out += ",\"huggingface_url\":" + Quoted(HuggingFaceUrl(c.repo));
    out += ",\"format\":" + Quoted(c.format);
    out += std::format(",\"approx_vram_gib\":{}", c.approx_vram_gib);
    out += ",\"modality\":" + Quoted(c.modality);
    out += ",\"modalities\":[";
    const auto mods = CatalogModalities(c.modality);
    for (std::size_t j = 0; j < mods.size(); ++j) {
      if (j > 0) out.push_back(',');
      base::json::AppendQuoted(mods[j], out);
    }
    out += "],\"supported_parameters\":[";
    const auto params = CatalogSupportedParameters(c.modality);
    for (std::size_t j = 0; j < params.size(); ++j) {
      if (j > 0) out.push_back(',');
      base::json::AppendQuoted(params[j], out);
    }
    out += "],\"status\":" + Quoted(c.status);
    out += ",\"drafter\":" + Quoted(c.drafter);
    out += ",\"summary\":" + Quoted(c.summary);
    out.push_back('}');
  }
  out += "]}\n";
  return out;
}

std::string BuildDescribeMarkdown(const std::optional<config::NodeConfig>& cfg) {
  const auto info = base::GetBuildInfo();
  const std::string lock_path = platform::FileLock::DefaultGpuLockPath().string();
  const auto installed = CollectInstalled(cfg);
  const auto catalog = CuratedCatalog();

  std::string out;
  out += std::format("# llmp CLI ({})\n\n", info.version);
  out += "Self-describing manifest for `llmp` agents and operators.\n";
  out += "Use `llmp describe --json` for machine-readable JSON or `llmp skill cli` for agent instructions.\n\n";

  out += "## Exit Codes\n\n";
  out += "| Code | Name | Meaning |\n| --- | --- | --- |\n";
  for (const auto& ec : kExitCodes) {
    out += std::format("| `{}` | `{}` | {} |\n", ec.code, ec.name, ec.meaning);
  }

  out += "\n## GPU Lockfile & Routing\n\n";
  out += "- Default mode is **daemon-first**: probes configured local `llmp.service` (`GET /healthz`).\n";
  out += "- If no daemon is running or `--standalone` is passed, acquires exclusive `flock` on `";
  out += lock_path;
  out += "` (override with `--lock-file` / `--lock-timeout SEC`), spawns an ephemeral loopback `llmp-runtime`, and exits `3` if busy.\n\n";

  out += "## Commands\n\n";
  out += "| Command | Category | Summary |\n| --- | --- | --- |\n";
  for (const auto& cmd : kCommands) {
    out += std::format("| `llmp {}` | {} | {} |\n", cmd.name, cmd.category, cmd.summary);
  }

  out += "\n## NDJSON Protocol (`llmp run --batch|--stdin|--keepalive`)\n\n";
  out += "- Request line: `{\"id\":\"req-1\",\"op\":\"chat|responses|messages|embed|decide|image|image-edit|speech|transcribe|video|raw\",\"path\":\"/v1/...\",\"model\":\"default\",\"prompt\":\"...\",\"body\":{...},\"output_dir\":\"...\"}`\n";
  out += "- Response line (stdout, flushed immediately): `{\"id\":\"req-1\",\"ok\":true,\"status\":200,\"body\":{...},\"artifacts\":[{\"path\":\"...\",\"mime\":\"...\",\"sha256\":\"...\",\"bytes\":N}],\"elapsed_ms\":12.3}`\n";
  out += "- Logs and diagnostics always go to `stderr`.\n";

  if (cfg && !cfg->client.default_model.empty()) {
    out += std::format("\n## Configured Default Model\n\n- `default_model`: `{}`\n",
                       cfg->client.default_model);
    if (!cfg->client.aliases.empty()) {
      for (const auto& [k, v] : cfg->client.aliases) {
        out += std::format("- alias `{}` -> `{}`\n", k, v);
      }
    }
  }

  out += "\n## Installed Models\n\n";
  if (installed.empty()) {
    out += "_None configured in the active config file._\n";
  } else {
    for (const auto& m : installed) {
      out += std::format("- `{}` ({}){}", m.name, m.format, m.is_default ? " **[default]**" : "");
      if (!m.huggingface_url.empty()) {
        out += std::format(" — [Hugging Face]({})", m.huggingface_url);
      }
      out.push_back('\n');
    }
  }

  out += "\n## Available Catalog Models\n\n";
  for (const auto& c : catalog) {
    out += std::format("- `{}` ({}, {} GiB, {}, {}) — [Hugging Face]({})\n", c.short_name,
                       c.format, c.approx_vram_gib, c.modality, c.status, HuggingFaceUrl(c.repo));
  }
  return out;
}

}  // namespace

std::string GenerateCliSkillMarkdown() {
  return R"(---
name: llmp-cli
description: Drive local llmpalooza inference, batch NDJSON jobs, structured decisions, media generation, and stdio MCP via the `llmp` CLI.
---

# llmpalooza CLI Agent Guide

Use `llmp` directly from the shell — no manual HTTP wiring or process management required.

## Quick Discovery

```sh
llmp describe --json        # version, exit codes, commands, NDJSON schema, models & HF links
llmp ls --json              # active/configured & imported models with HF URL, default, modalities
llmp info <MODEL> --json    # inspect an active or imported model and its HF model card URL
llmp archive ls --json      # list archived checkpoints available to import (repo, commit, HF URL)
llmp archive info <REPO> --json  # inspect archived files, variants, formats & import status
llmp catalog --json         # curated Hugging Face checkpoints sized to this GPU
```

## Single-Shot Prompting (`llmp run`)

`llmp run` is **daemon-first**: it probes local `llmp.service` (`GET /healthz`). If running, it routes there with zero GPU contention. Otherwise (or with `--standalone`), it acquires the exclusive GPU lockfile (`--lock-file`, `--lock-timeout SEC`, exit code `3` if busy) and spawns an ephemeral loopback `llmp-runtime` for the duration of the command.

All JSON response envelopes are written to `stdout`; logs and errors go strictly to `stderr`.

```sh
# Chat using configured default model
llmp run --model default "Summarize the diff in two bullets."

# Prompt from file with strict JSON schema output
llmp run --prompt-file task.txt --json-schema @schema.json --model default

# Structured decision (/v1/systemone; JSON must contain state & questions)
llmp run --op decide --decision-layout state_sees_own_question --input state.json

# Embeddings (/v1/embeddings)
llmp run --op embed "semantic search query"

# Image / speech generation saved to disk (returns path, mime, sha256, bytes)
llmp run --op image --output-dir ./out "minimal geometric logo on dark slate"
llmp run --op speech --output-dir ./out "Deployment complete."

# Raw call to any HTTP endpoint
llmp run --op raw --endpoint-path /v1/models --method GET
```

## Batch NDJSON & Persistent Keepalive

Keep a standalone model loaded **once** across many requests:

```sh
# Batch file (continues on error by default; add --fail-fast to abort immediately)
llmp run --batch jobs.ndjson --output-dir ./out --standalone --lock-timeout 60

# Validate frames, files, and JSON schemas without loading a model
llmp run --batch jobs.ndjson --dry-run

# Persistent worker over stdin/stdout (exits cleanly on EOF or idle timeout)
llmp run --keepalive=300 --standalone
```

Request frame (one JSON object per line on stdin / batch file):
```json
{"id":"r1","op":"chat","model":"default","prompt":"Hello"}
{"id":"r2","op":"decide","body":{"model":"default","state":"PR diff","questions":[{"id":"approve","type":"noul","prompt":"Approve change?"}]},"decision_layout":"state_sees_own_question"}
{"id":"r3","op":"image","prompt":"A blueprint sketch","output_dir":"./out"}
{"id":"r4","op":"raw","path":"/v1/chat/completions","body":{"model":"default","messages":[{"role":"user","content":"Hi"}]}}
```

Response frame (one flushed JSON line per request on stdout):
```json
{"id":"r1","ok":true,"status":200,"body":{},"artifacts":[],"elapsed_ms":42.5}
```

## Full-Capability Stdio MCP (`llmp mcp`)

Connect any MCP client over stdio with full parity to remote `/mcp` (add `--admin` to expose `remove_model`).
Discovery tools include `list_models`, `get_model_info`, `list_archive`, `get_archive_info`, and `list_media_models`:

```sh
llmp mcp --standalone --lock-timeout 30
llmp mcp --endpoint http://127.0.0.1:8114
```

## Exit Codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | ok | Success |
| `1` | failure | Runtime, transport, or non-auth/non-404 HTTP error |
| `2` | usage | Bad CLI flags, JSON schema, or malformed NDJSON |
| `3` | lock_busy | GPU lockfile busy / `--lock-timeout` expired |
| `4` | not_found | Missing file, model, runtime binary, or HTTP 404 |
| `5` | auth | HTTP 401/403 authentication or authorization error |
)";
}

int RunDescribe(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool as_json = false;
  std::optional<std::filesystem::path> config_file;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    if (a == "--help" || a == "-h") {
      return WriteAll(out, kDescribeUsage) ? kExitOk : kExitFailure;
    }
    if (a == "--json") {
      as_json = true;
    } else if (a == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp describe: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else {
      WriteAll(err, std::format("llmp describe: unknown option '{}'\n", a));
      return kExitUsage;
    }
  }
  const auto cfg = TryLoadConfig(config_file);
  const std::string text = as_json ? BuildDescribeJson(cfg) : BuildDescribeMarkdown(cfg);
  if (!WriteAll(out, text)) {
    WriteAll(err, "llmp describe: cannot write to standard output\n");
    return kExitFailure;
  }
  return kExitOk;
}

int RunSkill(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::string_view mode = "cli";
  bool saw_mode = false;
  std::string base_url;
  std::optional<std::filesystem::path> config_file;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    if (a == "--help" || a == "-h") {
      return WriteAll(out, kSkillUsage) ? kExitOk : kExitFailure;
    }
    if (a == "--url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp skill: --url requires a URL\n");
        return kExitUsage;
      }
      base_url = std::string(args[++i]);
    } else if (a == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp skill: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (a.starts_with('-')) {
      WriteAll(err, std::format("llmp skill: unknown option '{}'\n", a));
      return kExitUsage;
    } else if (!saw_mode) {
      mode = a;
      saw_mode = true;
    } else {
      WriteAll(err, std::format("llmp skill: unexpected argument '{}'\n", a));
      return kExitUsage;
    }
  }

  std::string text;
  if (mode == "cli") {
    text = GenerateCliSkillMarkdown();
  } else if (mode == "http") {
    const auto cfg = TryLoadConfig(config_file);
    mcp::SkillDocOptions doc_opts;
    doc_opts.version = std::string(base::GetBuildInfo().version);
    if (!base_url.empty()) {
      doc_opts.base_url = base_url;
    } else if (cfg) {
      doc_opts.base_url = std::format("http://127.0.0.1:{}", cfg->client.port);
    } else {
      doc_opts.base_url = "http://127.0.0.1:8114";
    }
    doc_opts.auth_required = cfg ? !cfg->client.api_keys.empty() : false;
    text = mcp::GenerateSkillMarkdown(doc_opts);
  } else {
    WriteAll(err, std::format("llmp skill: unknown mode '{}' (expected 'cli' or 'http')\n", mode));
    return kExitUsage;
  }

  if (!WriteAll(out, text)) {
    WriteAll(err, "llmp skill: cannot write to standard output\n");
    return kExitFailure;
  }
  return kExitOk;
}

namespace {

constexpr std::string_view kArchiveDiscoveryUsage =
    "Usage: llmp archive ls|list [--json] [--config FILE] [--archive DIR] [--store DIR]\n"
    "       llmp archive info <repo|id> [--json] [--config FILE] [--archive DIR] [--store DIR]\n";

std::string LowerAsciiCopy(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

struct ArchiveEntryInfo {
  std::string id;
  std::string repo;
  std::string commit;
  std::string huggingface_url;
  std::string archived;
  std::string updated;
  std::uint64_t total_bytes = 0;
  std::uint64_t present_bytes = 0;
  std::size_t file_count = 0;
  std::size_t present_file_count = 0;
  bool imported = false;
  std::vector<std::string> formats;
  std::string files_json = "[]";
  std::string variants_json = "[]";
  std::string hub_json = "{}";
};

std::string CollectImportedRepos(const std::filesystem::path& store_dir,
                                 const std::optional<config::NodeConfig>& cfg,
                                 std::set<std::string>& out_repos) {
  std::error_code ec;
  if (!store_dir.empty() && std::filesystem::is_directory(store_dir, ec) && !ec) {
    for (const auto& entry : std::filesystem::directory_iterator(store_dir, ec)) {
      if (ec) break;
      if (!entry.is_directory(ec) || ec) continue;
      const auto spec_text = platform::ReadSmallFile(entry.path() / "spec.json", 1024 * 1024);
      if (!spec_text) continue;
      if (auto doc = base::json::Parse(*spec_text); doc && doc->root().is_object()) {
        if (auto r = doc->root().find("repo"); r && r->is_string() && !r->string().empty()) {
          out_repos.insert(LowerAsciiCopy(r->string()));
        } else if (auto s = doc->root().find("source"); s && s->is_string()) {
          const std::string_view sv = s->string();
          if (sv.find('/') != std::string_view::npos && !sv.starts_with('/')) {
            out_repos.insert(LowerAsciiCopy(sv));
          }
        } else if (auto so = doc->root().find("source"); so && so->is_object()) {
          if (auto sr = so->find("repo"); sr && sr->is_string() && !sr->string().empty()) {
            out_repos.insert(LowerAsciiCopy(sr->string()));
          }
        }
      }
    }
  }
  if (cfg) {
    for (const auto& m : cfg->models) {
      if (auto cat = ResolveCatalogShortName(m.name)) {
        out_repos.insert(LowerAsciiCopy(cat->repo));
      }
    }
  }
  return {};
}

std::vector<std::string> InferArchiveFormats(const std::string& repo,
                                             const base::json::Value& root) {
  std::set<std::string> fmts;
  const std::string rlow = LowerAsciiCopy(repo);
  if (rlow.find("nvfp4") != std::string::npos) fmts.insert("NVFP4");
  if (rlow.find("exl3") != std::string::npos) fmts.insert("EXL3");
  if (rlow.find("gguf") != std::string::npos) fmts.insert("GGUF");
  if (rlow.find("fp8") != std::string::npos) fmts.insert("FP8");
  if (rlow.find("mlx") != std::string::npos) fmts.insert("MLX");
  if (auto variants = root.find("variants"); variants && variants->is_array()) {
    for (std::size_t i = 0; i < variants->size(); ++i) {
      const auto v = variants->at(i);
      if (v.is_object()) {
        if (auto id = v.find("id"); id && id->is_string()) {
          const std::string vlow = LowerAsciiCopy(id->string());
          if (vlow.find("gguf") != std::string::npos) fmts.insert("GGUF");
          if (vlow.find("nvfp4") != std::string::npos) fmts.insert("NVFP4");
          if (vlow.find("exl3") != std::string::npos) fmts.insert("EXL3");
          if (vlow.find("fp8") != std::string::npos) fmts.insert("FP8");
          if (vlow.find("mlx") != std::string::npos) fmts.insert("MLX");
        }
      }
    }
  }
  if (auto files = root.find("files"); files && files->is_array()) {
    for (std::size_t i = 0; i < files->size(); ++i) {
      const auto f = files->at(i);
      if (f.is_object()) {
        if (auto p = f.find("path"); p && p->is_string()) {
          const std::string plow = LowerAsciiCopy(p->string());
          if (plow.ends_with(".gguf")) fmts.insert("GGUF");
          if (plow.ends_with(".safetensors") && fmts.empty()) fmts.insert("safetensors");
        }
      }
    }
  }
  if (fmts.empty()) fmts.insert("unknown");
  return {fmts.begin(), fmts.end()};
}

std::vector<ArchiveEntryInfo> ScanArchiveCheckpoints(
    const std::filesystem::path& archive_root, const std::set<std::string>& imported_repos) {
  std::vector<ArchiveEntryInfo> entries;
  const std::filesystem::path hf_dir = archive_root / "hf";
  std::error_code ec;
  if (archive_root.empty() || !std::filesystem::is_directory(hf_dir, ec) || ec) {
    return entries;
  }
  // Bounded two-level walk matching the archive layout: hf/<org>/<repo>@<commit>/llmp-archive.json.
  for (std::filesystem::directory_iterator org_it(
           hf_dir, std::filesystem::directory_options::skip_permission_denied, ec);
       !ec && org_it != std::filesystem::directory_iterator(); org_it.increment(ec)) {
    std::error_code entry_ec;
    const auto org_st = org_it->symlink_status(entry_ec);
    if (entry_ec || !std::filesystem::is_directory(org_st)) continue;
    std::error_code repo_ec;
    for (std::filesystem::directory_iterator repo_it(
             org_it->path(), std::filesystem::directory_options::skip_permission_denied, repo_ec);
         !repo_ec && repo_it != std::filesystem::directory_iterator(); repo_it.increment(repo_ec)) {
      std::error_code rev_ec;
      const auto rev_st = repo_it->symlink_status(rev_ec);
      if (rev_ec || !std::filesystem::is_directory(rev_st)) continue;
      const std::filesystem::path manifest = repo_it->path() / "llmp-archive.json";
      const auto st = std::filesystem::symlink_status(manifest, rev_ec);
      if (rev_ec || !std::filesystem::is_regular_file(st)) continue;
      auto text = platform::ReadSmallFile(manifest, 8 * 1024 * 1024);
      if (!text) continue;
      auto doc = base::json::Parse(*text);
      if (!doc || !doc->root().is_object()) continue;
      const auto& root = doc->root();
      const auto fmt = root.find("format");
      if (!fmt || !fmt->is_string() || fmt->string() != "llmp-archive-checkpoint") continue;

      ArchiveEntryInfo info;
      if (auto r = root.find("repo"); r && r->is_string()) info.repo = std::string(r->string());
      if (auto c = root.find("commit"); c && c->is_string()) info.commit = std::string(c->string());
      if (auto a = root.find("archived"); a && a->is_string()) {
        info.archived = std::string(a->string());
      }
      if (auto u = root.find("updated"); u && u->is_string()) {
        info.updated = std::string(u->string());
      }
      if (info.repo.empty()) continue;
      info.id = info.commit.empty() ? info.repo : std::format("{}@{}", info.repo, info.commit);
      info.huggingface_url = HuggingFaceUrl(info.repo);
      info.imported = imported_repos.contains(LowerAsciiCopy(info.repo));
      info.formats = InferArchiveFormats(info.repo, root);

      if (auto files = root.find("files"); files && files->is_array()) {
        info.file_count = files->size();
        for (std::size_t i = 0; i < files->size(); ++i) {
          const auto f = files->at(i);
          if (!f.is_object()) continue;
          std::uint64_t sz = 0;
          if (auto s = f.find("size"); s && s->uint64()) sz = *s->uint64();
          info.total_bytes += sz;
          if (auto pres = f.find("present"); pres && pres->boolean()) {
            info.present_bytes += sz;
            ++info.present_file_count;
          }
        }
        info.files_json.clear();
        base::json::AppendValue(*files, info.files_json);
      }
      if (auto variants = root.find("variants"); variants && variants->is_array()) {
        info.variants_json.clear();
        base::json::AppendValue(*variants, info.variants_json);
      }
      if (auto hub = root.find("hub"); hub && hub->is_object()) {
        info.hub_json.clear();
        base::json::AppendValue(*hub, info.hub_json);
      }
      entries.push_back(std::move(info));
    }
  }
  std::ranges::sort(entries, [](const ArchiveEntryInfo& a, const ArchiveEntryInfo& b) {
    return a.id < b.id;
  });
  return entries;
}

std::string FormatArchiveBytes(std::uint64_t bytes) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMib = 1024.0 * 1024.0;
  if (bytes >= (std::uint64_t{1} << 30U)) {
    return std::format("{:.2f} GiB", static_cast<double>(bytes) / kGib);
  }
  if (bytes >= (std::uint64_t{1} << 20U)) {
    return std::format("{:.1f} MiB", static_cast<double>(bytes) / kMib);
  }
  return std::format("{} B", bytes);
}

void AppendArchiveEntryJson(const ArchiveEntryInfo& e, bool detailed, std::string& out) {
  out += "{\"id\":" + Quoted(e.id);
  out += ",\"repo\":" + Quoted(e.repo);
  out += ",\"commit\":" + Quoted(e.commit);
  out += ",\"huggingface_url\":" + Quoted(e.huggingface_url);
  out += std::format(",\"total_bytes\":{},\"present_bytes\":{},\"file_count\":{},"
                     "\"present_file_count\":{},\"imported\":{}",
                     e.total_bytes, e.present_bytes, e.file_count, e.present_file_count,
                     e.imported ? "true" : "false");
  out += ",\"formats\":";
  AppendStringVecJson(e.formats, out);
  if (!e.archived.empty()) out += ",\"archived\":" + Quoted(e.archived);
  if (!e.updated.empty()) out += ",\"updated\":" + Quoted(e.updated);
  if (detailed) {
    out += ",\"files\":" + e.files_json;
    out += ",\"variants\":" + e.variants_json;
    out += ",\"hub\":" + e.hub_json;
  }
  out.push_back('}');
}

}  // namespace

int RunArchiveDiscovery(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty()) {
    WriteAll(err, kArchiveDiscoveryUsage);
    return kExitUsage;
  }
  const std::string_view sub = args[0];
  const bool is_info = (sub == "info");
  const bool is_ls = (sub == "ls" || sub == "list");
  if (!is_info && !is_ls) {
    WriteAll(err, kArchiveDiscoveryUsage);
    return kExitUsage;
  }

  bool as_json = false;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> archive_override;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::string_view> target;

  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view a = args[i];
    if (a == "--help" || a == "-h") {
      return WriteAll(out, kArchiveDiscoveryUsage) ? kExitOk : kExitFailure;
    }
    if (a == "--json") {
      as_json = true;
    } else if (a == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp archive: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (a == "--archive") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp archive: --archive requires a directory\n");
        return kExitUsage;
      }
      archive_override = std::filesystem::path(args[++i]);
    } else if (a == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp archive: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (a.starts_with('-')) {
      WriteAll(err, std::format("llmp archive: unknown option '{}'\n", a));
      return kExitUsage;
    } else if (is_info && !target) {
      target = a;
    } else {
      WriteAll(err, std::format("llmp archive: unexpected argument '{}'\n", a));
      return kExitUsage;
    }
  }

  if (is_info && !target) {
    WriteAll(err, kArchiveDiscoveryUsage);
    return kExitUsage;
  }

  const auto cfg = TryLoadConfig(config_file);
  const std::filesystem::path archive_root =
      archive_override.value_or(cfg ? cfg->storage.checkpoints : std::filesystem::path());
  const std::filesystem::path store_dir =
      store_override.value_or(cfg ? cfg->storage.installed : std::filesystem::path());

  std::set<std::string> imported_repos;
  (void)CollectImportedRepos(store_dir, cfg, imported_repos);
  const auto entries = ScanArchiveCheckpoints(archive_root, imported_repos);

  if (is_ls) {
    if (as_json) {
      std::string j = "{\"archive_root\":" + Quoted(archive_root.string()) + ",\"models\":[";
      for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) j.push_back(',');
        AppendArchiveEntryJson(entries[i], false, j);
      }
      j += "]}\n";
      return WriteAll(out, j) ? kExitOk : kExitFailure;
    }
    if (entries.empty()) {
      return WriteAll(out, "no archived checkpoints found\n") ? kExitOk : kExitFailure;
    }
    std::string text = std::format("{:<40} {:<10} {:<12} {:<8} {}\n", "REPO", "COMMIT", "SIZE",
                                   "IMPORTED", "FORMATS");
    text += std::string(88, '-') + "\n";
    for (const auto& e : entries) {
      const std::string short_commit = e.commit.size() > 8 ? e.commit.substr(0, 8) : e.commit;
      std::string fmts;
      for (std::size_t i = 0; i < e.formats.size(); ++i) {
        if (i > 0) fmts += ",";
        fmts += e.formats[i];
      }
      text += std::format("{:<40} {:<10} {:<12} {:<8} {}\n", e.repo, short_commit,
                          FormatArchiveBytes(e.total_bytes), e.imported ? "yes" : "no", fmts);
    }
    return WriteAll(out, text) ? kExitOk : kExitFailure;
  }

  const std::string needle = LowerAsciiCopy(*target);
  const ArchiveEntryInfo* match = nullptr;
  for (const auto& e : entries) {
    if (LowerAsciiCopy(e.id) == needle || LowerAsciiCopy(e.repo) == needle) {
      match = &e;
      break;
    }
  }
  if (match == nullptr) {
    for (const auto& e : entries) {
      if (LowerAsciiCopy(e.id).starts_with(needle)) {
        match = &e;
        break;
      }
    }
  }
  if (match == nullptr) {
    WriteAll(err, std::format("llmp archive info: '{}' not found in archive '{}'\n", *target,
                              archive_root.string()));
    return kExitNotFound;
  }

  if (as_json) {
    std::string j;
    AppendArchiveEntryJson(*match, true, j);
    j.push_back('\n');
    return WriteAll(out, j) ? kExitOk : kExitFailure;
  }
  std::string text;
  text += std::format("id:        {}\n", match->id);
  text += std::format("repo:      {}\n", match->repo);
  text += std::format("commit:    {}\n", match->commit);
  text += std::format("hf url:    {}\n", match->huggingface_url);
  text += std::format("size:      {} ({} / {} files present)\n",
                      FormatArchiveBytes(match->total_bytes), match->present_file_count,
                      match->file_count);
  text += std::format("imported:  {}\n", match->imported ? "yes" : "no");
  text += "formats:   ";
  for (std::size_t i = 0; i < match->formats.size(); ++i) {
    if (i > 0) text += ", ";
    text += match->formats[i];
  }
  text.push_back('\n');
  return WriteAll(out, text) ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
