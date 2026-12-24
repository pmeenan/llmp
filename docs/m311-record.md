<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.11 record — Single-node CLI beta release (Debian / Spark)

**Closed:** 2026-12-23 (`v0.2.0-beta.1` @ `b5919a1f3`, closeout record `83aa8313e`).

## Summary of outcomes

M3.11 shipped the standalone single-node CLI beta release of `llmp` for
Debian/Ubuntu Linux (DGX Spark `arm64` primary; `amd64` discrete NVIDIA
secondary), built on M5 and M6. It delivered `NVIDIA-Nemotron-3.5-Decision-8B`
(BF16 & NVFP4) decision-model support (`kQualified`), the self-documenting
`llmp` CLI (`init`, `config`, `model`, `service`, `doctor`, `client`, `chat`,
`bench`, `top`, `run`, `mcp`, `describe`, `skill`, `archive`), Tailscale HTTPS
& `local_ca` trust bootstrap, separate-process Streamable HTTP `/mcp`
(`llmp-mcp`) with full HTTPS parity (`/llmp/v1/*`) and zero-MCP `SKILL.md`
distribution, signed Debian/Ubuntu `apt` repository, relocatable `.tar.gz` +
`install.sh`, multi-arch OCI container images, and the tag-triggered GitHub
Actions release pipeline verified end-to-end on published `v0.2.0-beta.1`.

## Landed scope and verification

- **0. Pre-3.11 decision model (`NVIDIA-Nemotron-3.5-Decision-8B`, BF16 & NVFP4):**
  - Native importer & declarative `ministral3` / `NemotronForDecision` mapping
    for `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`23d5cfcf`) and
    `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`ef1a265d`), shared-state
    non-causal structured decision attention (`MaskKind::kDecision`) and sparse
    `lm_head`-logit option scoring on `/v1/systemone` with LRU shared-state KV
    reuse and `750 µs` coalescing.
  - Verified (`3adb00e49`, [report](experiments/m311-0-nemotron-decision/README.md)):
    `0/35` tokenization mismatches; BF16 GB10 `69/69` (`0` flips); NVFP4 GB10
    `W4A4+W8A8` (`0` `noul`/`choice` flips vs `nvfp4_fp32`), `sm_89` `69/69`,
    `sm_86` `63/63`; D-142 `n=3` ABBA (`m311-b3b-abba2`, `55/55` `faster`):
    BF16 `1.1355–5.8725×`, NVFP4 `1.6282–10.6890×` e2e (`1.4310–2.1222×` vs
    `llmp` BF16). Both pinned `kQualified` in `src/runtime/approvals.cc`
    (`max_context = 25,344`).
- **Wave 1 (`1927ffd6d`):** Config schema/editor, platform/TLS probes (`local_ca`
  full SAN/NameConstraints, `/.well-known/llmp-ca.pem`, `llmp tls ca-install`),
  and front-door HTTPS parity (`config_test` 75/75, `tls_test` 12/12, `api_test`
  318/318, `management_install_test` 47/47, `llmp-runtime` curl-free).
- **Wave 2 (`12a3a59a1`):** Model/config CLI (`llmp catalog`/`install`/`ls`/
  `info`/`rm`/`prune`/`warm`/`unload`/`ps`/`config`/`auth`), separate-process
  Streamable HTTP `/mcp` server (`llmp-mcp`, `/.well-known/mcp/server-card.json`),
  and Debian/tarball/OCI/GitHub Actions release pipeline (`cli_test` 28/28,
  `mcp_test` 14/14, `mcp_media_test` 13/13, `test_package` + `test_headers` +
  `test_source_closure` 107/107, `derive_test.py` 21/21).
- **Wave 3 (`b563e1cdd`):** `llmp service` (install/start/stop/restart/reload/
  status/logs/update + idle-only `llmp-update.timer`), `llmp doctor`,
  `llmp client`, `llmp init`, `llmp chat`, `llmp bench`, `llmp top` TUI,
  `llmp-mcp` supervision, and beta docs (`cli_service_doctor_test` 9/9,
  `cli_top_smoke_test` 8/8, `test_doctor` 10/10).
- **Wave 4 (`52358041b`):** Restored `sizeof(llmp::ir::Node) <= 208`, native
  SDK notice resolution in `tools/llmp_package.py` (`test_package.py` 36/36),
  `arm64` `.deb`/`.tar.gz`/signed-`apt` install/upgrade/remove/purge + `$ORIGIN`
  RPATH checks, and live 30/30 `llmp-runtime` + `llmp-mcp` walkthrough on
  `spark-b` (including `local_ca`, RBAC, Claude Code `claude-local-<id>` &
  OpenCode chat-only `/v1/models` discovery, `/mcp`, `SIGHUP`).
- **Wave 5 (`69a268c90`):** Root web discovery (`GET/HEAD /`, `/llms.txt`,
  `/llmp/v1/openapi.json`), active/imported/archive inventory (`/llmp/v1/models`,
  `/llmp/v1/catalog`, `/llmp/v1/archive`), `"model": "default"`, `llmp run`,
  `llmp mcp` (stdio 21 tools), `llmp describe`, `llmp skill`, `llmp archive`,
  and `packaging/llmp.1` man page (verified live on `spark-b`, `m311-w5-live7`).
- **Closeout verification (2026-12-21):** Copyleft-disabled core profile
  (`-DLLMP_MODULES=`, D-080) `.deb` + `.tar.gz` (`0` errors, `license profile:
  core`); `arm64` D-098 OCI container (`--gpus all` + seccomp); `amd64` native
  `.deb` + `.tar.gz` + clean `ubuntu:26.04` container install/purge; full
  `build/cpu` CTest sweep (`5,771` passed, `0` failures).
- **Published release (`v0.2.0-beta.1` @ `b5919a1f3`, GitHub Actions run
  `51072915640`, 2026-12-23):** All 7 CI jobs passed (`prepare`, `arm64` cross,
  `amd64` native, copyleft-disabled core profile, `release`, `apt-repo`, `oci`);
  verified published `install.sh`, GPG-signed `llmp-apt-repo-beta`, and public
  `ghcr.io/pmeenan/llmp:0.2.0-beta.1` on clean `amd64` `ubuntu:24.04` containers
  and live `arm64` `spark-b` GB10 (`m311-rel-arm64`, `rc 0`).

## Carried forward

- Live `opencode` CLI `experimental.image_generate` end-to-end check (deferred
  to M10 / client-harness follow-up).
