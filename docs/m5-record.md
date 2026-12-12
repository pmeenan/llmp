<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M5 Record — Single-Node Front Door, Importer & Client Acceptance

Ran 2026-12-12 and exited `done` on `main` at `26918d1f` across 16 slices /
17 commits (`8db1fc1a..26918d1f`) including frontier-agent review (`444aaeac`)
P0/P1 hardening (`81f49c73`, `5de1da8e`, `26918d1f`), following D-144's
re-sequencing ahead of M4. M5 productized the native importer, standalone
verifier, D-064 local management API & confined job runner, D-065 TLS serving
and certificate automation, D-050 suballocator/bounds hardening, compact
startup model-index registration, the full single-node client front door
(OpenAI Chat Completions & Responses, Anthropic Messages + `count_tokens`,
Google Gemini `v1beta`, FIM `/infill` & `/v1/fim/completions`, read-only
Ollama discovery), signed protocol reasoning & real-GPU `xgrammar` constrained
output, unmodified Claude Code & Codex CLI acceptance, and D-055 capacity
pinning from measured `spark-b` telemetry.

---

## Slice & Commit History (`8db1fc1a..26918d1f`)

| Commit | Area | Summary |
| --- | --- | --- |
| `8db1fc1a` | Importer, verifier & D-074 hardening | Standalone `llmp-verify` artifact verifier, importer symlink/hardlink & content hardening, D-074 `llmp.service` `io_uring`-admitting syscall filter and single job reaper |
| `779eb8a0` | Tokenizer, tool calls & Kokoro IPA | Unicode `\p{Han}`/`\d` tokenizer ranges, remaining `ToolCallFormat` registrations (`inkling-2-mini` stray-tool rescue, `llama-4-scout`, `command-r7b`), full Kokoro IPA lexicon replacement |
| `8bce4b22` | Front-door & build hardening | Stack protector / `FORTIFY_SOURCE` / full `RELRO` / CET/BTI flags, dedicated PDF parse worker pool, non-sequential random video job IDs, mid-conversation system-turn rewrite policy |
| `ab6f5450` | `xgrammar` C++ core | Exception-free (`-fno-exceptions`, D-066) `xgrammar` C++ core, byte-bounded async grammar compiler, and trigger-sequence start |
| `ba841471` | D-050 memory & capacity-loss | Extent suballocator hole accounting and `FakeDeviceMemory` capacity-loss injection |
| `813282ca` | Front door, discovery & D-050 bounds | D-045 auth/CORS/`Host`/keepalive, D-046 `/v1/models` (OpenAI + Anthropic), discovery document, read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`, `/`), explicit `transforms`/`plugins` refusal, D-050 intake/queue bounds & stalled-client termination |
| `56eadefb` | D-065 TLS & cert automation | OpenSSL 3.5.10 LTS SNI serving, name-constrained local CA, `certbot-deploy-hook`, `tailscale-cert` & sandboxed systemd units |
| `3eb9e522` | D-064 management API & `llmp install` | Versioned local management API (import, list, inspect, quiescence removal, jobs, node health), confined job runner, and `libcurl`-backed `llmp install` into the NAS/local model archive (D-114) |
| `feb4c7a0` | Gemini `v1beta` & FIM | Google Gemini `v1beta` (`models`, `:generateContent`, `:streamGenerateContent?alt=sse`, `:countTokens`, `inlineData` images) and FIM (`/infill`, `/v1/fim/completions`, `/v1/completions` `suffix`) |
| `bd91718c` | Registration & startup cache | Compact installed-model index cache, shallow startup checks + direct-I/O probe, and on-demand detail/plans inside `F` |
| `84412d14` | Responses, reasoning & grammar | Stateless OpenAI `/v1/responses`, protocol reasoning fields & HMAC-signed thinking blocks, and `xgrammar` constrained output (`response_format` JSON object/schema, strict tools, `structured_outputs.json`) |
| `1521ea67` | Cross-arch & fortify fixes | Cross-architecture `curl`/`openssl` builds, signed-char fixes, and fortify `openat` wrap |
| `edd40de7`, `da303150` | Wire compatibility | Claude Code `2.1.x` (`/v1/messages?beta=true`, adaptive thinking degradation on non-thinking models) and Codex CLI `0.177.x` (`/v1/responses`) wire compatibility |
| `81f49c73` | Frontier review P0-2 & P1-1 (M5-14) | Wired D-064 `ManagementServer` + `JobManager::RecoverOnStartup()` into `llmp-runtime` (verified curl-free), fixed 4 `src/management/` job-runner/confinement/lease races, and wired M5-10 warm-cache / background registration / `503 + Retry-After` / `DropIdleDetail` lifecycle |
| `5de1da8e` | Frontier review P0-1 & P1-2 (M5-13) | Fixed real-GPU `xgrammar` decode from token 2+ (forcing host logits when `grammar_constraint_ != nullptr`), overlapped CPU bitmask prep via `ScopedStepOverlap`, persisted HMAC reasoning signing key (`<spill>/conversations/.reasoning_sig_key`, mode `0600`), and added `DenseGrammarServingGpu` |
| `26918d1f` | Frontier review P0-3 & P1-3 (M5-15) | Updated packaging inventory (`llmp-verify`, TLS hooks/units) and `docs/licensing.md` (`xgrammar`, `dlpack`, OpenSSL 3.5.10 LTS, curl 8.24.0), fixed `llmp-tailscale-cert.service` `ReadWritePaths` EROFS and pure-POSIX `awk` SIGPIPE-safe JSON parsing, and added `ExecReload` / `llmp-tls-reload.{path,service}` |

---

## Unmodified Client Acceptance & Protocol Evidence

- **Claude Code (`2.1.341`):** Unmodified CLI completed live chat against
  `POST /v1/messages?beta=true` (`rc=0`, `OK`), including adaptive thinking
  degradation on non-thinking models (`da303150`).
- **Codex CLI (`0.177.1`):** Unmodified CLI completed live chat against
  `POST /v1/responses` (`rc=0`, `OK`).
- **Google Gemini `v1beta`:** `v1beta/models`, `:generateContent`,
  `:streamGenerateContent?alt=sse`, `:countTokens`, and `inlineData` images
  verified end-to-end (`feb4c7a0`, live HTTP suite on `spark-b`).
- **Fill-in-the-Middle (FIM):** `/infill`, `/v1/fim/completions`, and
  `/v1/completions` `suffix` verified bit-identical to greedy output for the
  same prompt on FIM-capable models.
- **Read-only Ollama discovery:** `GET /api/tags`, `POST /api/show`,
  `GET /api/version`, and `GET`/`HEAD /` verified for Ollama-aware client
  auto-discovery.
- **Real-GPU `xgrammar` constrained output:** `DenseGrammarServingGpu.JsonSchemaMultiTokenConstrainedGeneration`
  passed on GB10 (`gemma4-e2b-q8_0`, 17 constrained tokens, `5de1da8e`),
  with CPU bitmask prep overlapped with GPU execution and persistent reasoning
  signing key surviving restarts.

---

## D-055 Capacity Pinning Measurements (`m5-w4-d055-bench3`, `spark-b`, `26918d1f`)

All five M5-exit parameters in [retention-policy.md](retention-policy.md#bounds-and-defaults)
were pinned from real `spark-b` measurements at `26918d1f`:

- **8K-context KV state:** `100,663,296 B` (`96 MiB`, 2 MiB-aligned, 48 state
  tensors) measured identically across all three fixtures (`qwen2-fp16`,
  `qwen2-exl3-4.0`, `qwen2-exl3-4.5`).
- **Compact model index metadata & warm scan:** `~841 B/artifact` (synthetic
  50-artifact store `42,048 B`, warm scan `1.743 ms`) and `~1,053 B/artifact`
  (real 23-entry Spark store `22,109 B`, warm scan `2.329 ms`).
- **On-demand detail build (median of 5):** `3.865 ms` (`qwen2-fp16`),
  `6.204 ms` (`qwen2-exl3-4.0`), `6.142 ms` (`qwen2-exl3-4.5`).
- **Pinned values:** `M_state` dynamic ceiling `max(0, B − F − J − max_m(R_m + E_m))`
  (default soft cap `min(ceiling, 16 GiB)`), `S_spill` `min(spill_budget_gib,
  max(0, fs_free − 16 GiB))` (default `128 GiB` + `16 GiB` reserve),
  `N_prefix = 256` / `N_cont = 1,024` (`256` per scope), `L_prefix = 256`
  tokens, and `Maintenance interval = 60 s` (plus immediate pressure/close
  trigger).

---

## Four-Host Verification Summary

- **Lint & headers:** `tools/llmp_headers.py` `0` issues;
  `tools/llmp_boundaries.py` `1,070 files, 0 problem(s)`.
- **`spark` (`spark-native`, GB10 `sm_121a`):** `6,143 / 6,143` tests passed
  (`-LE 'models|timing'`), `sources.closure` passed, `llmp-runtime` verified
  curl-free (D-114), real-GPU `DenseGrammarServingGpu` passed, and final live
  end-to-end verification (`m5-final-live` at `26918d1f`, `rc=0`) passed:
  strict `xgrammar` `response_format: json_schema` over HTTP (`200 OK`,
  `{"answer": "hello", "count": 42}`), live `[management]` API
  (`/llmp/v1/health`, `/llmp/v1/models`, `/llmp/v1/jobs` all `200 OK`), `llmp`
  CLI (`health`/`models`/`jobs` all `rc=0`), persistent `0600` 32-byte
  `.reasoning_sig_key`, and clean `SIGTERM` drain (`rc=0`).
- **`spark-b` (`spark-native`, GB10 `sm_121a`):** Fixtures, templates, live
  HTTP suite (`23/24` pre-M5-13, with the sole failing real-GPU grammar case
  fixed and verified in `5de1da8e`), and `m5-w4-d055-bench3` D-055 measurements.
- **Workstation (`cpu` preset):** `5,071 / 5,071` tests passed (`0` failed).
- **`wsl` (`native`, RTX 4080 SUPER `sm_89`):** `14 / 14` targets built,
  `365 / 365` tests passed (`0` failed).
- **Post-closeout external correctness review (all 14 findings fixed & verified):**
  - `4f72a1a7` (M5-R1, #1–#3, #9–#12): `FindDependentArtifact` error isolation +
    composition component leases, `JoinGuard` `std::terminate` fix, D-054
    publication grant pipe protocol, `llmp install --quant` concrete GGUF path,
    archive-only provenance merge, attempt-specific cgroups + cleanup, and
    parent-side archive catalog event recording (`m5-r1-merge-check`, `rc=0`).
  - `bf1b326c` (M5-R3, #8, #13, #14): Gemini image streaming chunked reuse +
    post-admission `PutError`, Gemini `"thought": true` replay into assistant
    `reasoning`, and `StreamEncoder` `RequestMemory` accounting + funded
    `response.completed` (`m5-r3-merge-check`, `rc=0`).
  - `565b37e6` (M5-R2, #4–#7): Shared `TokenizerInfo` cache + honest vocabulary byte
    accounting in `GrammarCompiler`, strict tool argument validation + `400`
    refusal for un-enforceable strict `tool_choice`, rejecting unsupported
    `allOf`/`multipleOf` & unsatisfiable bounded `multipleOf`, and rejecting
    user `stop`/`stop_sequences` alongside structured outputs (`m5-r2-merge-check`
    on `spark`: `grammar_test`, `api_responses_grammar_test`,
    `api_gemini_fim_test`, `management_install_test`, `api_test`, and all
    `754 / 754` `unit.fake.*` tests passed, `rc=0`).
- **Post-closeout external correctness re-review (all 8 P1 findings fixed & verified):**
  - `f9823929` (M5-R6, #1 & #8): Fixed x86-64 `-Werror,-Wsign-conversion` in
    `StreamEncoder` (`QuotedBytes`, `ToolInput`) and added atomic pre-funding +
    reconciliation for `Server::Stream::ToolCall` (`EstimateToolStartMemory`)
    outside long Responses streams (`cpu` `api_responses_grammar_test` `18/18`;
    `spark-b` `api_responses_grammar_test` `18/18` and `api_test` `262/262`).
  - `10860536` (M5-R4, #2, #3, #6, #7): Multi-component publication grants &
    reuse, per-artifact `removal_generation_` + on-disk dependency checks on
    publication grant, Diffusers `model_index.json` single `"*"` variant
    grouping preserving sibling provenance, and confined Whisper/Kokoro speech
    imports without `std::tmpfile()` + `--no-archive-event`/`--strict-links`
    forwarding (`cpu` `45/45`; `spark` `45/45`, `llmp-runtime` curl-free).
  - `cee94a54` (M5-R5, #4 & #5): Order-independent semantic JSON Schema validation for
    strict tool calls (`ValidateJsonValueAgainstSchema` on `CompiledGrammarHandle`)
    and strict rejection of sibling constraints silently dropped by `xgrammar`
    (alongside `enum`/`const`/`allOf`/`anyOf`/`oneOf`/`$ref`, `format`+`pattern`,
    and typeless/mismatched value-constraining keywords) (`cpu`: `grammar_test`,
    `api_responses_grammar_test`, `32/32` `unit.fake.LlmTools.*` passed; `spark`
    `m5-r5-merge-check2`: `grammar_test`, `api_responses_grammar_test`,
    `api_gemini_fim_test`, `management_install_test`, `import_hardening_test`,
    `cli_test`, `api_test`, `32/32` `unit.fake.LlmTools.*` passed, `llmp-runtime`
    curl-free, `rc=0`).
- **Post-closeout external correctness review round 3 (all 7 findings fixed & verified):**
  - `cd720451` (M5-R9, #3 & #7): Non-blocking post-grant `JobManager::CancelJob`
    (`202 Accepted` while settling, denying subsequent component/composition
    grants while preserving `granted_artifact_ids` and publish leases, updated
    `docs/architecture.md`) and direct outermost composition ID propagation from
    `llmp::cli::Import` to `llmp::cli::Install` (`cpu`: `47/47`; `spark`
    `m5-r9-merge-check`: `47/47`, `llmp-runtime` curl-free, `rc=0`).
  - `ae8bcd8c` (M5-R8, #2): Eliminated intermediate `http::Chunk` and
    `StreamEncoder` Responses serialization copies and accounted for peak live
    buffers including chunk framing and capacity growth (`cpu`: `18/18` +
    `263/263`; `spark` `m5-r8-merge-check`: `18/18` + `263/263`, `rc=0`).
  - `bc5516b1` (M5-R7, #1, #4, #5, #6): Rejected `pattern`/`format` + `minLength`/`maxLength`
    and non-disjoint `oneOf` branches, shared a single `std::shared_ptr<const std::string>`
    canonical schema across grammar cache and handle, added JSON Schema
    unanchored/anchor `pattern` normalization for both grammar compilation and
    strict tool validation, and normalized float-spelled integer `multipleOf`
    divisors to exact 64-bit integer modulo (`cpu`: `grammar_test` `17/17`,
    `api_responses_grammar_test` `18/18`, `tool_grammar_test` `19/19`,
    `unit.fake.LlmTools.*` `32/32`; `spark` `m5-r7-merge-check`: `86/86`,
    `llmp-runtime` curl-free, `rc=0`).
- **Post-closeout external correctness review round 4 (all 6 findings fixed & verified):**
  - `ef103de4` (M5-R12, #1 & #5): Crash-safe `RenameNoReplace` fallback backup
    (`replace-backup-<64-hex>-<job>`) recovered in `StoreLock::Acquire` before
    staging sweeps, bounded 2 s post-grant cancel grace window in `RunWorker`,
    and monitor threads for startup-recovered running jobs holding locks/cgroups
    (`cpu`: `50/50`; `spark` `m5-r12-merge-check`: `50/50`, `llmp-runtime`
    curl-free, `rc=0`).
  - `196ae627` (M5-R10, #2, #3 & #6): Patched `xgrammar` (`0002-llmp-json-string-escapes.patch`)
    so bounded strings and `json_string` regexes forbid raw control bytes
    `0x00`–`0x1f` while allowing valid RFC 8259 JSON escapes, rejected
    unsatisfiable `required` + `additionalProperties: false`, and materialized
    missing `required` properties into `properties` in `PrepareSchemaForXGrammar`
    (`cpu`: `89/89`; `spark` `m5-r10-merge-check`: `89/89`, `sources.lock` valid,
    `llmp-runtime` curl-free, `rc=0`).
  - `73a3c82f` (M5-R11, #4): Replaced single `std::string` in `Server::Channel::out` with
    segmented `server_detail::OutputQueue` (coalescing into 4 KiB chunks, zero
    2× capacity doubling on queued output) and funded `est.output_bytes` across
    all Responses deltas, tool calls, and `End` (`cpu`: `api_responses_grammar_test`
    `18/18`, `api_test` `264/264`; `spark` `m5-r11-merge-check`: `18/18` +
    `264/264`, `llmp-runtime` curl-free, `rc=0`).
- **Post-closeout external correctness review round 5 (all 5 findings fixed & verified):**
  - `ea84f2c7` (M5-R14, #3 & #4): Extended `0002-llmp-json-string-escapes.patch`
    so `ParseRegexToIR` propagates `json_string=true` into nested repeat subrules
    (`> 128` repetitions) and `JSONSchemaConverter::GenerateString` counts valid
    UTF-16 surrogate pairs as 1 decoded character while rejecting lone surrogates
    (`cpu`: `59/59`; `spark` `m5-r14-merge-check`: `59/59`, `sources.lock` valid,
    `llmp-runtime` curl-free, `rc=0`).
  - `13249f4b` (M5-R13, #1, #2 & #5): Renamed completed fallback backups to `retired-backup-*`
    (and retired leftover backups in `RemoveArtifactQuiesced`) so deleted models
    can never reappear, persisted `leased_artifact_ids` (including reused
    dependencies) and re-acquired them on startup recovery, and separated
    `stop_monitors_` from graceful shutdown draining so queued import jobs finish
    cleanly (`cpu`: `54/54`; `spark` `m5-r13-merge-check`: `54/54`, `llmp-runtime`
    curl-free, `rc=0`).
- **Post-closeout external correctness review round 6 (all 3 findings fixed & verified):**
  - `70dd2d99` (M5-R16, #3): Shared the surrogate-aware Unicode escape rule in
    `kBasicEscape` (`0002-llmp-json-string-escapes.patch`) so plain strings,
    `minLength: 0`, and bounded strings all reject isolated surrogates and
    accept valid surrogate pairs (`cpu`: `59/59`; `spark` `m5-r16-merge-check`:
    `59/59`, `sources.lock` valid, `llmp-runtime` curl-free, `rc=0`).
  - `322148ad` (M5-R15, #1 & #2): Persisted per-artifact `removal_generations.json` across
    restarts (reloaded in `RecoverOnStartup` before scheduling queued jobs) and
    reconciled interrupted `replace-backup-*` entries via non-blocking
    `StoreLock::Acquire` before releasing publish leases and before `DELETE`
    existence/dependency checks (`cpu`: `6/6` + `26/26` + `19/19`; `spark`
    `m5-r15-merge-check`: `56/56`, `llmp-runtime` curl-free, `rc=0`).
- **Post-closeout external correctness review round 7 (all 3 findings fixed & verified):**
  - `1da1cfce` (M5-R17, #1, #2 & #3): Reconciled interrupted backups at `RecoverOnStartup`
    before exposing the store, serialized `RemoveArtifactQuiesced` under
    `StoreLock` (sweeping orphaned `removed-*` tombstones in `SweepOrphanedStagingJobs`
    and removing the pre-reconcile HTTP 404 shortcut), rolled back both the
    directory move and `removal_generation_` on persistence failure, and ran
    cleanup reconciliation before clearing `active_by_key_` / calling
    `ScheduleNextLocked` (`cpu`: `60/60`; `spark` `m5-r17-merge-check`: `60/60`,
    `llmp-runtime` curl-free, `rc=0`).
- **Post-closeout external correctness review round 8 (all 3 findings fixed & verified):**
  - `07e9d62f` (M5-R18, #1, #2 & #3): Reconciled interrupted `replace-backup-*` entries via
    `management::ReconcileStoreBeforeStartup(roles.installed)` in `RunService`
    before `server.Start(false)`, propagated restore/stat/symlink errors from
    `RecoverInterruptedReplacements` out of `StoreLock::Acquire` (refusing
    `DELETE` when recovery cannot restore pending backups), and committed
    `RecordRemovalDurable` under `RemovalGuard` + `StoreLock` before moving
    `target` to `.staging/removed-*` (`cpu`: `64/64`; `spark` `m5-r18-merge-check`:
    `64/64`, `llmp-runtime` curl-free, `rc=0`).
- **Post-closeout external correctness review round 9 (both findings fixed & verified):**
  - `e8b83680` (M5-R19, #1 & #2): Checked directory `open`/`fsync`/`close` errors in
    `SyncDirectory`, `AtomicWriteFile`, and `RemoveArtifactQuiesced` (failing
    closed on state-dir, installed-store, and `.staging` sync failures while
    preserving `.staging/removed-*` tombstones), and added
    `ArtifactLeaseTracker::RollbackRemovalDurable` to roll back `removal_generation_`
    in memory and on disk if `RenameNoReplace(target, tomb)` fails so queued
    replacements are not invalidated (`cpu`: `6/6` + `36/36` + `19/19`; `spark`
    `m5-r19-merge-check`: `66/66`, `llmp-runtime` curl-free, `rc=0`).
  - M5-R20 (round 10 #1): Unlinked brand-new job JSON files if `SubmitImportJob`
    persistence fails after rename and rolled back `RetryJob` (`rec = prev` +
    best-effort persist) on persistence failure so rejected requests never leave
    runnable `queued` records on disk or mutated live records in memory (`cpu`:
    `37/37` non-archive-lock tests; `spark` `m5-r20-merge-check2`: `42/42`,
    `llmp-runtime` curl-free, `rc=0`).

---

## Explicit Gaps & Hand-Offs

- **Cursor client:** Stays an explicit gap (requires cloud relay / custom
  endpoint behavior not provided by a local-only server; tracked per
  [client-api-baseline.md](client-api-baseline.md)).
- **Handed to M6:** `x-claude-code-context-compacted` retained-state release
  (D-041 close), D-055 spill write budget pinning (at M6 entry from drive
  endurance + M6 workload), multi-model concurrency, partial eviction, and
  `/healthz` / `/readyz` / `/metrics`.
- **Handed to M3.11 (single-node CLI beta):** Ergonomic CLI wrappers
  (`llmp init`/`config`/`model`/`service`/`chat`/`bench`/`top`), Tailscale
  bind/TLS CLI UX, signed Debian/Ubuntu `apt` repository, and clean-machine
  install verification.
- **Handed to M7:** Advanced `xgrammar` optimizations (budget-aware masking,
  jump-forward forced spans, speculative draft-step rollback, demand-paged MoE
  validation).
- **Handed to M10:** Full Ollama `/api/chat` and `/api/generate` (`keep_alive`,
  `images`) inference profile and Ollama-native client acceptance.
