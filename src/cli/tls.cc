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
#include "platform/files.h"
#include "tls/local_ca.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kTlsUsage =
    "Usage: llmp tls export-ca [--config FILE] [--out FILE]\n"
    "       llmp tls ca-install [--config FILE] [--ca-file PATH] [--os windows|macos|linux|all]\n"
    "                           [--inline] [--uninstall] [--url BASE_URL]\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

bool IsSafeUrl(std::string_view url) {
  if (url.empty()) return false;
  if (!url.starts_with("https://") && !url.starts_with("http://")) return false;
  for (char c : url) {
    const auto u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u >= 0x7F) return false;
    if (c == '\'' || c == '"' || c == '`' || c == '$' || c == ';' || c == '&' || c == '|' ||
        c == '<' || c == '>' || c == '\\') {
      return false;
    }
  }
  return true;
}

std::string TrimTrailingSlash(std::string_view url) {
  while (url.size() > 1 && url.back() == '/') {
    url.remove_suffix(1);
  }
  return std::string(url);
}

std::expected<std::string, std::string> ExtractCleanCertPem(std::string_view pem) {
  constexpr std::string_view kBegin = "-----BEGIN CERTIFICATE-----";
  constexpr std::string_view kEnd = "-----END CERTIFICATE-----";
  const std::size_t start = pem.find(kBegin);
  if (start == std::string_view::npos) {
    return std::unexpected("CA certificate PEM is missing BEGIN CERTIFICATE header");
  }
  const std::size_t end = pem.find(kEnd, start + kBegin.size());
  if (end == std::string_view::npos) {
    return std::unexpected("CA certificate PEM is missing END CERTIFICATE footer");
  }
  return std::string(pem.substr(start, (end + kEnd.size()) - start));
}

std::expected<std::string, std::string> LoadPublicCaPem(
    const std::optional<std::filesystem::path>& ca_file, const config::NodeConfig& cfg) {
  std::expected<std::string, std::string> pem;
  if (ca_file) {
    auto raw = platform::ReadSmallFile(*ca_file, 1024 * 1024);
    if (!raw) {
      return std::unexpected(
          std::format("cannot read CA certificate '{}': {}", ca_file->string(), raw.error().message()));
    }
    pem = std::move(*raw);
  } else {
    pem = tls::LocalCa::ReadCaCertPem(cfg.storage.state);
  }
  if (!pem) return pem;
  if (pem->find("PRIVATE KEY") != std::string::npos) {
    return std::unexpected("refusing file containing a private key; only public CA PEM is allowed");
  }
  return ExtractCleanCertPem(*pem);
}

std::string EmitWindowsCommands(const std::string& ca_url, const std::string& pem,
                                const tls::CertFingerprint& fp, bool is_inline, bool uninstall) {
  if (uninstall) {
    return std::format(
        "### Windows (PowerShell)\n"
        "$ca = Join-Path $env:USERPROFILE '.llmp\\llmp-local-ca.crt'\n"
        "$fp = '{0}'\n"
        "Get-ChildItem -Path Cert:\\CurrentUser\\Root | Where-Object {{\n"
        "  $sha = [System.Security.Cryptography.SHA256]::Create()\n"
        "  $h = ([System.BitConverter]::ToString($sha.ComputeHash($_.RawData)) -replace '-', '').ToLower()\n"
        "  $h -eq $fp\n"
        "}} | Remove-Item\n"
        "if (Test-Path $ca) {{ Remove-Item -Force $ca }}\n"
        "[Environment]::SetEnvironmentVariable('NODE_EXTRA_CA_CERTS', $null, 'User')\n"
        "\n",
        fp.hex_lower);
  }
  std::string out = "### Windows (PowerShell)\n";
  out += "$ca = Join-Path $env:USERPROFILE '.llmp\\llmp-local-ca.crt'\n";
  out += "New-Item -ItemType Directory -Force -Path (Split-Path $ca) | Out-Null\n";
  if (is_inline) {
    out += "@'\n";
    out += pem;
    out += "\n'@ | Set-Content -Path $ca -Encoding ascii -NoNewline\n";
  } else {
    out += std::format(
        "# Bootstrap fetch over TLS before CA is trusted; verified by SHA-256 below.\n"
        "curl.exe -fsSLk '{0}' -o $ca\n",
        ca_url);
  }
  out += std::format(
      "$expected = '{0}'\n"
      "$actual = ([System.Security.Cryptography.X509Certificates.X509Certificate2]::new($ca)).GetCertHashString('SHA256').ToLowerInvariant()\n"
      "if ($actual -ne $expected) {{\n"
      "  Remove-Item -Force $ca\n"
      "  throw \"CA SHA-256 mismatch: got $actual, expected $expected\"\n"
      "}}\n"
      "Import-Certificate -FilePath $ca -CertStoreLocation Cert:\\CurrentUser\\Root\n"
      "# For Node/Bun clients (Claude Code, OpenCode):\n"
      "[Environment]::SetEnvironmentVariable('NODE_EXTRA_CA_CERTS', $ca, 'User')\n"
      "\n",
      fp.hex_lower);
  return out;
}

std::string EmitMacOsCommands(const std::string& ca_url, const std::string& pem,
                              const tls::CertFingerprint& fp, bool is_inline, bool uninstall) {
  if (uninstall) {
    return std::format(
        "### macOS\n"
        "CA=\"$HOME/.llmp/llmp-local-ca.crt\"\n"
        "if [ -f \"$CA\" ]; then\n"
        "  ACTUAL=\"$(openssl x509 -in \"$CA\" -noout -fingerprint -sha256 | sed 's/.*=//;s/://g' | tr '[:upper:]' '[:lower:]')\"\n"
        "  if [ \"$ACTUAL\" = \"{0}\" ]; then\n"
        "    security remove-trusted-cert \"$CA\" 2>/dev/null || true\n"
        "    SHA1=\"$(openssl x509 -in \"$CA\" -noout -fingerprint -sha1 | cut -d= -f2 | tr -d ':')\"\n"
        "    security delete-certificate -Z \"$SHA1\" \"$HOME/Library/Keychains/login.keychain-db\" 2>/dev/null || true\n"
        "  fi\n"
        "  rm -f \"$CA\"\n"
        "fi\n"
        "# Remove `export NODE_EXTRA_CA_CERTS=...` from your shell profile.\n"
        "\n",
        fp.hex_lower);
  }
  std::string out = "### macOS\n";
  out += "CA=\"$HOME/.llmp/llmp-local-ca.crt\"\n";
  out += "mkdir -p \"$HOME/.llmp\"\n";
  if (is_inline) {
    out += "cat <<'EOF' > \"$CA\"\n";
    out += pem;
    out += "\nEOF\n";
  } else {
    out += std::format(
        "# Bootstrap fetch over TLS before CA is trusted; verified by SHA-256 below.\n"
        "curl -fsSLk '{0}' -o \"$CA\"\n",
        ca_url);
  }
  out += std::format(
      "EXPECTED=\"{0}\"\n"
      "ACTUAL=\"$(openssl x509 -in \"$CA\" -noout -fingerprint -sha256 | sed 's/.*=//;s/://g' | tr '[:upper:]' '[:lower:]')\"\n"
      "if [ \"$ACTUAL\" != \"$EXPECTED\" ]; then\n"
      "  rm -f \"$CA\"\n"
      "  echo \"ERROR: CA SHA-256 mismatch: got $ACTUAL, expected $EXPECTED\" >&2\n"
      "  exit 1\n"
      "fi\n"
      "security add-trusted-cert -d -r trustRoot -k \"$HOME/Library/Keychains/login.keychain-db\" \"$CA\"\n"
      "# For Node/Bun clients (Claude Code, OpenCode), add to ~/.zshrc:\n"
      "export NODE_EXTRA_CA_CERTS=\"$CA\"\n"
      "\n",
      fp.hex_lower);
  return out;
}

std::string EmitLinuxCommands(const std::string& ca_url, const std::string& pem,
                              const tls::CertFingerprint& fp, bool is_inline, bool uninstall) {
  if (uninstall) {
    return "### Linux\n"
           "# Debian/Ubuntu:\n"
           "sudo rm -f /usr/local/share/ca-certificates/llmp-local-ca.crt\n"
           "sudo update-ca-certificates --fresh\n"
           "# Fedora/RHEL alternative:\n"
           "# sudo rm -f /etc/pki/ca-trust/source/anchors/llmp-local-ca.crt && sudo update-ca-trust\n"
           "# Remove `export NODE_EXTRA_CA_CERTS=...` from your shell profile.\n"
           "\n";
  }
  std::string out = "### Linux\n";
  out += "CA=\"$(mktemp)\"\n";
  if (is_inline) {
    out += "cat <<'EOF' > \"$CA\"\n";
    out += pem;
    out += "\nEOF\n";
  } else {
    out += std::format(
        "# Bootstrap fetch over TLS before CA is trusted; verified by SHA-256 below.\n"
        "curl -fsSLk '{0}' -o \"$CA\"\n",
        ca_url);
  }
  out += std::format(
      "EXPECTED=\"{0}\"\n"
      "ACTUAL=\"$(openssl x509 -in \"$CA\" -noout -fingerprint -sha256 | sed 's/.*=//;s/://g' | tr '[:upper:]' '[:lower:]')\"\n"
      "if [ \"$ACTUAL\" != \"$EXPECTED\" ]; then\n"
      "  rm -f \"$CA\"\n"
      "  echo \"ERROR: CA SHA-256 mismatch: got $ACTUAL, expected $EXPECTED\" >&2\n"
      "  exit 1\n"
      "fi\n"
      "# Debian/Ubuntu:\n"
      "sudo install -m 0644 \"$CA\" /usr/local/share/ca-certificates/llmp-local-ca.crt\n"
      "sudo update-ca-certificates\n"
      "# Fedora/RHEL alternative:\n"
      "# sudo install -m 0644 \"$CA\" /etc/pki/ca-trust/source/anchors/llmp-local-ca.crt && sudo update-ca-trust\n"
      "rm -f \"$CA\"\n"
      "# For Node/Bun clients (Claude Code, OpenCode), add to ~/.bashrc or ~/.zshrc:\n"
      "export NODE_EXTRA_CA_CERTS=/usr/local/share/ca-certificates/llmp-local-ca.crt\n"
      "\n",
      fp.hex_lower);
  return out;
}

int CaInstall(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::optional<std::filesystem::path> config_path;
  std::optional<std::filesystem::path> ca_file;
  std::string_view os_choice = "all";
  std::optional<std::string> url_override;
  bool is_inline = false;
  bool uninstall = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      WriteAll(out, kTlsUsage);
      return kExitOk;
    }
    if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, std::format("llmp tls ca-install: --config needs a file\n{}", kTlsUsage));
        return kExitUsage;
      }
      config_path = std::filesystem::path(args[++i]);
    } else if (arg == "--ca-file") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, std::format("llmp tls ca-install: --ca-file needs a path\n{}", kTlsUsage));
        return kExitUsage;
      }
      ca_file = std::filesystem::path(args[++i]);
    } else if (arg == "--os") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp tls ca-install: --os needs windows, macos, linux, or all\n");
        return kExitUsage;
      }
      os_choice = args[++i];
      if (os_choice != "windows" && os_choice != "macos" && os_choice != "linux" &&
          os_choice != "all") {
        WriteAll(err, std::format("llmp tls ca-install: invalid --os '{}' (use windows, macos, "
                                  "linux, or all)\n",
                                  os_choice));
        return kExitUsage;
      }
    } else if (arg == "--url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp tls ca-install: --url needs a base URL\n");
        return kExitUsage;
      }
      if (!IsSafeUrl(args[i + 1])) {
        WriteAll(err, "llmp tls ca-install: invalid or unsafe --url\n");
        return kExitUsage;
      }
      url_override = TrimTrailingSlash(args[++i]);
    } else if (arg == "--inline") {
      is_inline = true;
    } else if (arg == "--uninstall") {
      uninstall = true;
    } else {
      WriteAll(err, std::format("llmp tls ca-install: unexpected argument '{}'\n{}", arg,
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
      WriteAll(err, std::format("llmp tls ca-install: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }

  auto pem = LoadPublicCaPem(ca_file, *cfg);
  if (!pem) {
    WriteAll(err, std::format("llmp tls ca-install: {}\n", pem.error()));
    return kExitFailure;
  }

  auto fp = tls::CertSha256FingerprintHex(*pem);
  if (!fp) {
    WriteAll(err, std::format("llmp tls ca-install: {}\n", fp.error()));
    return kExitFailure;
  }

  const std::string base_url =
      url_override.value_or(std::format("https://127.0.0.1:{}", cfg->client.port));
  const std::string ca_url = base_url + "/.well-known/llmp-ca.pem";

  std::string output;
  output += std::format("# llmp local CA {} commands\n", uninstall ? "uninstall" : "install");
  output += std::format("# SHA-256: {}\n\n", fp->colon_upper);

  if (os_choice == "all" || os_choice == "windows") {
    output += EmitWindowsCommands(ca_url, *pem, *fp, is_inline, uninstall);
  }
  if (os_choice == "all" || os_choice == "macos") {
    output += EmitMacOsCommands(ca_url, *pem, *fp, is_inline, uninstall);
  }
  if (os_choice == "all" || os_choice == "linux") {
    output += EmitLinuxCommands(ca_url, *pem, *fp, is_inline, uninstall);
  }

  if (!WriteAll(out, output)) {
    WriteAll(err, "llmp tls ca-install: cannot write to standard output\n");
    return kExitFailure;
  }
  return kExitOk;
}

}  // namespace

int Tls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty() || args.front() == "--help" || args.front() == "-h") {
    WriteAll(args.empty() ? err : out, kTlsUsage);
    return args.empty() ? kExitUsage : kExitOk;
  }
  if (args.front() == "ca-install") {
    return CaInstall(args.subspan(1), out, err);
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
      WriteAll(err,
               std::format("llmp tls export-ca: unexpected argument '{}'\n{}", args[i], kTlsUsage));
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
      WriteAll(err,
               std::format("llmp tls export-ca: cannot open {} for writing\n", out_path->string()));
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
