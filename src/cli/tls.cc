// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/tls.h"

#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "cli/cli.h"
#include "config/node_config.h"
#include "tls/local_ca.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kTlsUsage =
    "Usage: llmp tls export-ca [--config FILE] [--out FILE]\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

}  // namespace

int Tls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args.front() == "--help" || args.front() == "-h") {
    WriteAll(args.empty() ? err : out, kTlsUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  if (args.front() != "export-ca") {
    WriteAll(err, std::format("llmp tls: unknown subcommand '{}'\n{}", args.front(), kTlsUsage));
    return kExitUsage;
  }

  std::optional<std::filesystem::path> config_path;
  std::optional<std::filesystem::path> out_path;
  for (std::size_t i = 1; i < args.size(); ++i) {
    if (args[i] == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, std::format("llmp tls export-ca: --config needs a file\n{}", kTlsUsage));
        return kExitUsage;
      }
      config_path = std::filesystem::path(args[++i]);
    } else if (args[i] == "--out") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, std::format("llmp tls export-ca: --out needs a file\n{}", kTlsUsage));
        return kExitUsage;
      }
      out_path = std::filesystem::path(args[++i]);
    } else if (args[i] == "--help" || args[i] == "-h") {
      WriteAll(out, kTlsUsage);
      return kExitOk;
    } else {
      WriteAll(err, std::format("llmp tls export-ca: unexpected argument '{}'\n{}", args[i],
                                kTlsUsage));
      return kExitUsage;
    }
  }

  config::LoadOptions load_opts;
  if (config_path) {
    load_opts.main_file = *config_path;
    load_opts.main_file_optional = false;
  } else {
    load_opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    load_opts.main_file_optional = true;
  }
  auto cfg = config::LoadNodeConfig(load_opts);
  if (!cfg) {
    for (const config::Diagnostic& d : cfg.error()) {
      WriteAll(err, std::format("llmp tls export-ca: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }

  auto pem = tls::LocalCa::ReadCaCertPem(cfg->storage.state);
  if (!pem) {
    WriteAll(err, std::format("llmp tls export-ca: {}\n", pem.error()));
    return kExitFailure;
  }

  if (out_path) {
    std::FILE* fp = std::fopen(out_path->c_str(), "wb");
    if (fp == nullptr) {
      WriteAll(err, std::format("llmp tls export-ca: cannot open {} for writing\n",
                                out_path->string()));
      return kExitFailure;
    }
    const bool ok = WriteAll(fp, *pem);
    const bool closed = std::fclose(fp) == 0;
    if (!ok || !closed) {
      WriteAll(err, std::format("llmp tls export-ca: failed writing {}\n", out_path->string()));
      return kExitFailure;
    }
    return kExitOk;
  }

  if (!WriteAll(out, *pem)) {
    WriteAll(err, "llmp tls export-ca: cannot write to standard output\n");
    return kExitFailure;
  }
  return kExitOk;
}

}  // namespace llmp::cli
