// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/cli.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "base/build_info.h"
#include "base/report.h"
#include "cli/auth.h"
#include "cli/bench_cmd.h"
#include "cli/catalog.h"
#include "cli/chat_cmd.h"
#include "cli/client_cmd.h"
#include "cli/config_cmd.h"
#include "cli/describe_cmd.h"
#include "cli/doctor.h"
#include "cli/help.h"
#include "cli/import.h"
#include "cli/init.h"
#include "cli/install.h"
#include "cli/management.h"
#include "cli/mcp_cmd.h"
#include "cli/mcp_media.h"
#include "cli/run_cmd.h"
#include "cli/service.h"
#include "cli/store.h"
#include "cli/tls.h"
#include "cli/top.h"
#include "cli/verify.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kUsage =
    "Usage: llmp doctor [--config FILE]\n"
    "       llmp doctor [--config FILE] --json\n"
    "       llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME] [--tailscale] "
    "[--no-start] [--skip-model]\n"
    "       llmp chat [MODEL] [-p|--prompt TEXT] [--system TEXT] [--endpoint URL] [--api-key KEY] "
    "[--ca-cert PATH] [--max-tokens N] [--temperature F] [--no-stream] [--json]\n"
    "       llmp run [OPTIONS] [PROMPT|@FILE]\n"
    "       llmp mcp [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--standalone] [--admin] "
    "[--lock-file PATH] [--lock-timeout SEC]\n"
    "       llmp describe [--json] [--config FILE]\n"
    "       llmp skill [cli|http] [--url URL] [--config FILE]\n"
    "       llmp bench [MODEL] [--prompt-tokens N] [--max-tokens N] [--repeats N] [--endpoint URL] "
    "[--api-key KEY] [--ca-cert PATH] [--json]\n"
    "       llmp top [--endpoint URL] [--management-url URL] [--api-key KEY] [--ca-cert PATH] "
    "[--interval MS] [--once] [--json] [--no-color]\n"
    "       llmp catalog [--json] [--all] [--budget-gib N]\n"
    "       llmp auth hf [set|status|clear] [--stdin] | key [create|revoke|list]\n"
    "       llmp client <target|config|skill|list> [--url URL] [--json]\n"
    "       llmp completion <bash|zsh|fish>\n"
    "       llmp config [show|get|set|unset|check|reset|tailscale]\n"
    "       llmp help [topic]\n"
    "       llmp model [enable|disable|set|default|alias]\n"
    "       llmp service [install|start|stop|restart|reload|status|enable|disable|logs|update]\n"
    "       llmp health [--management-url URL]\n"
    "       llmp import SOURCE --store DIRECTORY [--metadata-mib N]\n"
    "       llmp install <short-name|org/repo[@rev]|local-path> [--store DIRECTORY] [--archive "
    "DIRECTORY] [--quant PATTERN] [--background]\n"
    "       llmp download <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]\n"
    "       llmp archive <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]\n"
    "       llmp archive ls|info <repo|id> [--json] [--config FILE] [--archive DIR] [--store DIR]\n"
    "       llmp jobs [JOB_ID | cancel JOB_ID | retry JOB_ID] [--management-url URL]\n"
    "       llmp ls [--json] [--config FILE]\n"
    "       llmp info <MODEL> [--json] [--config FILE]\n"
    "       llmp mcp-media [--endpoint URL] [--api-key KEY] [--timeout SECONDS]\n"
    "       llmp models [ARTIFACT_ID] [--management-url URL]\n"
    "       llmp prune [--dry-run] [--json] [--config FILE]\n"
    "       llmp ps [--json] [--url URL]\n"
    "       llmp rm <ARTIFACT_ID> [--management-url URL]\n"
    "       llmp store reseal --store DIRECTORY --map FILE [--dry-run] [--events DIRECTORY]\n"
    "       llmp tls [export-ca|ca-install] [--config FILE]\n"
    "       llmp unload <MODEL> [--url URL]\n"
    "       llmp verify [--confine] [--allow-hardlinks] ARTIFACT_OR_STORE\n"
    "       llmp warm <MODEL> [--conversation HANDLE] [--url URL]\n"
    "       llmp --version\n"
    "       llmp --version --json\n"
    "       llmp --help\n";

constexpr std::string_view kHelp =
    "Usage: llmp doctor [--config FILE]\n"
    "       llmp doctor [--config FILE] --json\n"
    "       llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME] [--tailscale] "
    "[--no-start] [--skip-model]\n"
    "       llmp chat [MODEL] [-p|--prompt TEXT] [--system TEXT] [--endpoint URL] [--api-key KEY] "
    "[--ca-cert PATH] [--max-tokens N] [--temperature F] [--no-stream] [--json]\n"
    "       llmp run [OPTIONS] [PROMPT|@FILE]\n"
    "       llmp mcp [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--standalone] [--admin] "
    "[--lock-file PATH] [--lock-timeout SEC]\n"
    "       llmp describe [--json] [--config FILE]\n"
    "       llmp skill [cli|http] [--url URL] [--config FILE]\n"
    "       llmp bench [MODEL] [--prompt-tokens N] [--max-tokens N] [--repeats N] [--endpoint URL] "
    "[--api-key KEY] [--ca-cert PATH] [--json]\n"
    "       llmp top [--endpoint URL] [--management-url URL] [--api-key KEY] [--ca-cert PATH] "
    "[--interval MS] [--once] [--json] [--no-color]\n"
    "       llmp catalog [--json] [--all] [--budget-gib N]\n"
    "       llmp auth hf [set|status|clear] [--stdin] | key [create|revoke|list]\n"
    "       llmp client <target|config|skill|list> [--url URL] [--json]\n"
    "       llmp completion <bash|zsh|fish>\n"
    "       llmp config [show|get|set|unset|check|reset|tailscale]\n"
    "       llmp help [topic]\n"
    "       llmp model [enable|disable|set|default|alias]\n"
    "       llmp service [install|start|stop|restart|reload|status|enable|disable|logs|update]\n"
    "       llmp health [--management-url URL]\n"
    "       llmp import SOURCE --store DIRECTORY [--metadata-mib N]\n"
    "       llmp install <short-name|org/repo[@rev]|local-path> [--store DIRECTORY] [--archive "
    "DIRECTORY] [--quant PATTERN] [--background]\n"
    "       llmp download <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]\n"
    "       llmp archive <short-name|org/repo[@rev]> [--archive DIRECTORY] [--quant PATTERN]\n"
    "       llmp archive ls|info <repo|id> [--json] [--config FILE] [--archive DIR] [--store DIR]\n"
    "       llmp jobs [JOB_ID | cancel JOB_ID | retry JOB_ID] [--management-url URL]\n"
    "       llmp ls [--json] [--config FILE]\n"
    "       llmp info <MODEL> [--json] [--config FILE]\n"
    "       llmp mcp-media [--endpoint URL] [--api-key KEY] [--timeout SECONDS]\n"
    "       llmp models [ARTIFACT_ID] [--management-url URL]\n"
    "       llmp prune [--dry-run] [--json] [--config FILE]\n"
    "       llmp ps [--json] [--url URL]\n"
    "       llmp rm <ARTIFACT_ID> [--management-url URL]\n"
    "       llmp tls [export-ca|ca-install] [--config FILE]\n"
    "       llmp unload <MODEL> [--url URL]\n"
    "       llmp verify [--confine] [--allow-hardlinks] ARTIFACT_OR_STORE\n"
    "       llmp warm <MODEL> [--conversation HANDLE] [--url URL]\n"
    "       llmp --version\n"
    "       llmp --version --json\n"
    "       llmp --help\n"
    "\n"
    "llmpalooza, a just-in-time LLM inference engine.\n"
    "\n"
    "  auth       manage Hugging Face token (hf) and role-scoped API keys (key)\n"
    "  bench      run a quick local prefill/decode benchmark over streaming chat\n"
    "  catalog    list curated checkpoints sized to detected VRAM/memory budget\n"
    "  chat       terminal chat client with streaming SSE and continuation reuse\n"
    "  client     generate client CLI commands, config snippets, and skill install\n"
    "             commands (no raw secrets)\n"
    "  completion generate shell completion scripts (bash, zsh, fish)\n"
    "  config     inspect, edit, validate, reset config and Tailscale integration\n"
    "  describe   self-describing CLI manifest (commands, exit codes, NDJSON, models)\n"
    "  doctor     report this build, the host, the node's configuration and\n"
    "             storage, the GPU driver and devices, RDMA, memory budget,\n"
    "             ports, firewall, service, and Tailscale; exit 1 if this host\n"
    "             cannot run this build (supports --json)\n"
    "    --config FILE  the node's configuration (default\n"
    "             /etc/llmp/llmp.toml and /etc/llmp/llmp.d/)\n"
    "    --json         emit machine-readable JSON output\n"
    "  health     query the local management API health endpoint\n"
    "  help       show focused help for a topic (models, config, service,\n"
    "             tailscale, tls, mcp, clients, auth, env, exit-codes, run, batch)\n"
    "  service    manage llmp.service lifecycle and idle-only auto-updates\n"
    "  import     verify a checkpoint and publish a native v1 artifact\n"
    "    --store DIRECTORY  destination artifact store (required)\n"
    "    --metadata-mib N   normalization and writer metadata budget (4096)\n"
    "    --target ID        stored target artifact for a drafter import\n"
    "    --component NAME  select a registered component mapping (a drafter's: mtp,\n"
    "                       dflash2, eagle3; transformer, vae)\n"
    "    --draft-head IDS   selected draft head token IDs (requires mtp)\n"
    "  init       run the first-run onboarding wizard (supports --yes)\n"
    "  install    download a Hugging Face checkpoint into the archive and import it\n"
    "    --store DIRECTORY    destination artifact store\n"
    "    --archive DIRECTORY  destination checkpoints archive\n"
    "    --quant PATTERN      glob/substring filter for quantization files\n"
    "  jobs       list, inspect, cancel or retry local management jobs\n"
    "  models     list or inspect installed artifacts via the management API\n"
    "  rm         remove an installed artifact after quiescence via the management API\n"
    "  mcp-media  run an MCP JSON-RPC 2.0 media server over stdio\n"
    "    --endpoint URL     llmp HTTP endpoint (default http://127.0.0.1:8114)\n"
    "    --api-key KEY      optional API key for authorization\n"
    "    --timeout SECONDS  request timeout in seconds (default 300)\n"
    "  mcp        run the full-capability MCP JSON-RPC 2.0 server over stdio\n"
    "  run        run single-shot, --batch NDJSON, --keepalive, or --standalone inference\n"
    "  skill      emit CLI-mode (default) or HTTP-mode SKILL.md\n"
    "  store reseal  rename a store's pre-D-138 artifacts to their stable IDs\n"
    "    --store DIRECTORY  the artifact store (required)\n"
    "    --map FILE         where the old -> new ID map is written (required)\n"
    "    --dry-run          plan and report only; the store is not written\n"
    "    --events DIRECTORY the archive catalog's events, for import times\n"
    "  tls export-ca  export the node's local name-constrained CA certificate PEM\n"
    "    --config FILE  the node's configuration (default /etc/llmp/llmp.toml)\n"
    "    --out FILE     write the CA PEM to FILE instead of standard output\n"
    "  top        live console monitor of telemetry, memory, and model throughput\n"
    "  verify     deep-verify a prepared artifact or every artifact in a store\n"
    "    --confine          confine the verifier read-only to the target tree\n"
    "    --allow-hardlinks  permit hard-linked files inside the artifact\n"
    "  --version  print the version, commit, license profile, SDK and target\n"
    "    --json         emit machine-readable JSON with device capabilities\n"
    "  --help     print this help\n";

// Writes all of text and flushes it; false if either fails.
bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

int Print(std::FILE* out, std::FILE* err, std::string_view text) {
  if (WriteAll(out, text)) {
    return kExitOk;
  }
  WriteAll(err, "llmp: cannot write to standard output\n");
  return kExitFailure;
}

int UsageError(std::FILE* err, std::string_view message) {
  WriteAll(err, std::format("llmp: {}\n{}", message, kUsage));
  return kExitUsage;
}

}  // namespace

std::string VersionText(const base::BuildInfo& info) {
  std::string commit = info.commit.empty() ? std::string("unknown") : std::string(info.commit);
  if (info.modified) {
    commit += " (with uncommitted changes)";
  }
  return std::format("llmp {}\ncommit: {}\nlicense profile: {}\nSDK: {}\ntarget: {}\n",
                     info.version, commit, info.license_profile, info.sdk, info.target);
}

int Run(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty()) {
    return UsageError(err, "no command or option given");
  }
  const std::string_view command = args.front();
  if (command != "import" && command != "install" && command != "download" &&
      command != "archive" && command != "catalog" && command != "auth" && command != "client" &&
      command != "completion" && command != "config" && command != "help" && command != "model" &&
      command != "health" && command != "models" && command != "ls" && command != "info" &&
      command != "jobs" && command != "rm" && command != "prune" && command != "warm" &&
      command != "unload" && command != "ps" && command != "doctor" && command != "mcp-media" &&
      command != "mcp" && command != "run" && command != "describe" && command != "skill" &&
      command != "service" && command != "store" && command != "tls" && command != "verify" &&
      command != "init" && command != "chat" && command != "bench" && command != "top" &&
      command != "--version" && command != "--help" && command != "-h") {
    return UsageError(err, std::format("unknown command or option '{}'", command));
  }
  if (command == "import") return Import(args.subspan(1), out, err);
  if (command == "install") return Install(args.subspan(1), out, err, false);
  if (command == "download") return Install(args.subspan(1), out, err, true);
  if (command == "archive") {
    if (args.size() >= 2 && (args[1] == "ls" || args[1] == "list" || args[1] == "info")) {
      return RunArchiveDiscovery(args.subspan(1), out, err);
    }
    return Install(args.subspan(1), out, err, true);
  }
  if (command == "catalog") return Catalog(args.subspan(1), out, err);
  if (command == "auth") return Auth(args.subspan(1), out, err);
  if (command == "client") return ClientCmd(args.subspan(1), out, err);
  if (command == "completion") return CompletionCmd(args.subspan(1), out, err);
  if (command == "config") return Config(args.subspan(1), out, err);
  if (command == "help") return HelpCmd(args.subspan(1), out, err);
  if (command == "model") return ModelCmd(args.subspan(1), out, err);
  if (command == "service") return Service(args.subspan(1), out, err);
  if (command == "init") return RunInit(args.subspan(1), out, err);
  if (command == "chat") return RunChat(args.subspan(1), out, err);
  if (command == "bench") return RunBench(args.subspan(1), out, err);
  if (command == "top") return RunTop(args.subspan(1), out, err);
  if (command == "health") return Health(args.subspan(1), out, err);
  if (command == "models") return Models(args.subspan(1), out, err);
  if (command == "ls") return Ls(args.subspan(1), out, err);
  if (command == "info") return Info(args.subspan(1), out, err);
  if (command == "jobs") return Jobs(args.subspan(1), out, err);
  if (command == "rm") return Remove(args.subspan(1), out, err);
  if (command == "prune") return Prune(args.subspan(1), out, err);
  if (command == "warm") return Warm(args.subspan(1), out, err);
  if (command == "unload") return Unload(args.subspan(1), out, err);
  if (command == "ps") return Ps(args.subspan(1), out, err);
  if (command == "store") return Store(args.subspan(1), out, err);
  if (command == "tls") return Tls(args.subspan(1), out, err);
  if (command == "verify") return Verify(args.subspan(1), out, err);
  if (command == "mcp-media") return RunMcpMedia(args.subspan(1), stdin, out, err);
  if (command == "mcp") return RunMcp(args.subspan(1), stdin, out, err);
  if (command == "run") return RunPrompt(args.subspan(1), stdin, out, err);
  if (command == "describe") return RunDescribe(args.subspan(1), out, err);
  if (command == "skill") return RunSkill(args.subspan(1), out, err);
  DoctorOptions options;
  bool doctor_json = false;
  bool version_json = false;
  std::size_t used = 1;
  if (command == "doctor") {
    while (used < args.size()) {
      if (args[used] == "--config") {
        if (used + 1 >= args.size() || args[used + 1].empty()) {
          return UsageError(err, "--config needs a file");
        }
        options.config = std::filesystem::path(args[used + 1]);
        used += 2;
      } else if (args[used] == "--json") {
        doctor_json = true;
        used += 1;
      } else {
        break;
      }
    }
  } else if (command == "--version" && args.size() > 1 && args[1] == "--json") {
    version_json = true;
    used = 2;
  }
  if (args.size() > used) {
    return UsageError(err, std::format("unexpected argument '{}' after {}", args[used], command));
  }
  if (command == "doctor") {
    // doctor compiles nothing, so the driver has no reason to write its JIT
    // cache under $HOME; this keeps the command from writing files. Nothing
    // has started a thread yet.
    (void)::setenv("CUDA_CACHE_DISABLE", "1", 1);  // NOLINT(concurrency-mt-unsafe)
    base::Report report;
    if (doctor_json) {
      (void)Doctor("/", options, report, [](std::string_view) { return true; });
      if (!WriteAll(out, DoctorJson(report))) {
        WriteAll(err, "llmp: cannot write to standard output\n");
        return kExitFailure;
      }
      return report.problems.empty() ? kExitOk : kExitFailure;
    }
    if (!Doctor("/", options, report,
                [out](std::string_view text) { return WriteAll(out, text); })) {
      WriteAll(err, "llmp: cannot write to standard output\n");
      return kExitFailure;
    }
    return report.problems.empty() ? kExitOk : kExitFailure;
  }
  if (command == "--version") {
    if (version_json) {
      return Print(out, err, VersionJson(base::GetBuildInfo()));
    }
    return Print(out, err, VersionText(base::GetBuildInfo()));
  }
  return Print(out, err, kHelp);
}

}  // namespace llmp::cli
