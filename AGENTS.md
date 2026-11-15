<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llmpalooza — all models, all containers, all the time

Llmpalooza (formerly jitLLM, D-111) is an independent, open-source
inference runtime for workloads where many models should be available, only
some components are active at a time, and aggregate model storage exceeds
physical memory. It keeps the useful parts
of models resident, reclaims the least valuable extents across all models when
capacity is needed, and brings missing weights or state back on demand from
prepared on-disk artifacts. The primary workload is one user switching among
a library of models larger than memory, with conversation state preserved
across switches (D-019). Initial target: one or two NVIDIA DGX Sparks,
developed from an x86-64 Linux workstation, whose discrete NVIDIA GPU is a
secondary target (D-082). Almost all code is written by AI
agents working from the project documentation, directed and reviewed by a
human.

**Naming:** "llmpalooza" in prose ("Llmpalooza" at a sentence start);
`llmp` in code, commands, paths, packages and identifiers.

**Read this file first, then pull docs on demand via the "Doc map" below — don't
read everything up front.** This file is long-term project memory and the
rulebook for agents.

**Environment update (2026-10-28; kernels 2026-11-09):** the workstation now
runs Ubuntu 26.04.1, glibc 2.43, kernel 7.0.0-43 and NVIDIA 595.99.02. Both
updated Sparks still report Ubuntu 24.04.5 / NVIDIA 580.178.04, now on kernel
7.0.0-1025-nvidia. See [environment.md](docs/environment.md#os-update-2026-10-28)
for the verified inventory and harness checks. Historical performance numbers
retain their original environment; repeat matched comparisons on the current
stack before attributing a change in numbers to code.

## Load-bearing constraints (change deliberately, never silently)

Constraints evolve as we learn, but never by silent drift: changing one means
making the case in [docs/decisions.md](docs/decisions.md) and updating the
affected docs. Until then, these govern.

Choose the better architecture and do the work it requires. Existing code,
dependencies and pins, patch sets, interfaces and APIs, tooling, design
decisions, and artifact formats, IDs, or stores are not immutable limits;
extend, replace, or update them as needed. Pins record reproducibility, not a
reason to defer: product dependencies track their latest releases for
security and speed fixes, never held back to match a reference's version
(gate on quality instead; owner, 2026-11-07). Re-import or regenerate
artifacts when required. Until the first version ships, migration and backward compatibility are not requirements
for interfaces, APIs, formats, or artifacts. Validate results and retain source
provenance. Review and challenge workarounds or deferrals rooted only in current
implementation. Explicit user instructions and license/provenance obligations
remain binding. (D-121)

- **Our own native runtime, one process per node.** Llmpalooza is not a vLLM fork
  or plugin. One modular native execution process per node owns all local
  model execution, scheduling, memory policy, VMM control, and completion
  tracking. Dashboard, importer, and supervisors are separate processes and
  never in the per-expert hot path. (D-005)
- **Optimize for one user switching models, not mixed-traffic throughput.**
  The primary workload is a single user, or an agent plus subagents on
  different models, switching among a library larger than memory with
  conversations spanning hours. Under contention models are time-sliced;
  when a supported placement fits each node's full execution budget they run
  concurrently. A single conductor, the cluster's one point of entry, places
  models across nodes, routes requests, and may run replicas of a busy small
  model; placement is preferred over paging when it suffices. Topology is
  configured or discovered, never baked into the app. The floor is "never
  worse than a full swap", validated against a measured reference cycle.
  State reuse has bounded retention; shared prompt prefixes and conversation
  continuations have independent reuse and expiry (D-031). Prefix matching
  identifies neither a conversation nor its lifetime. Standard web-API clients
  (Cursor, OpenCode, Codex, Claude Code) work unmodified; sessions and hints
  are optional extensions.
  (D-019 to D-025, D-030)
- **Spark memory is one physical budget; two Sparks are two domains.** CPU
  allocations, GPU backing, staging, and page cache share 128 GB of unified
  memory, so CPU offload is not a second tier. Two nodes are two memory
  domains connected by a network; cross-node access is explicit object
  transfer, never shared virtual memory. Weights and state live in device
  VMM (the GB10's L2 does not cache host-located memory). On validated
  Spark configurations, direct file reads land in a bounded host-VMM zone
  and the GPU copies each extent into device VMM; no CPU payload copies.
  Native GDS or GPUDirect RDMA is not assumed. The storage backend itself
  is not Spark-specific.
  (D-004, D-034, D-081)
- **Explicit CUDA VMM plus a node-wide resource catalog.** Backing is
  reserved, created, mapped, and unmapped by us through the driver API.
  Accessing absent backing is a bug, not a page-in request. Every managed
  allocation is registered with semantic metadata; unknown allocations are
  non-evictable. Logical identity, current address, and physical occupancy
  are separate things. (D-006)
- **Reservations are not leases; release is not eviction.** Virtual
  reservation, capacity reservation, and residency lease are three different
  concepts — never say "reserved" without saying which. Grants commit lazily
  and never eagerly evict useful cache. Releasing a lease changes eligibility,
  not residency. Never hold the global scheduling/catalog lock across GPU,
  disk, or network waits. (D-007)
- **Partial eviction and on-demand experts, with no substitution.** Reclaim
  specific extents across all models, never whole models by default. Routing
  is a dependency-discovery stage: acquire the selected experts' closure,
  run, release. Never substitute a resident expert for a selected one or drop
  a selected contribution; prefetch is speculative, routing is authoritative.
  (D-008)
- **Prepared artifacts; checkpoints are untrusted input.** Models execute
  from versioned, hashed, execution-ready on-disk artifacts produced at
  import, never from raw checkpoints. Artifacts never serialize process
  addresses or runtime objects. Import validates lengths, paths, hashes, and
  metadata and never executes checkpoint code. Initial formats are explicitly
  experimental; migration and backward compatibility are not requirements
  before the first version ships (D-121).
  Import repacks weights into contiguous, indexed dependency groups
  (4 KiB-aligned on disk, paged in 2 MiB chunks with direct reads, which
  may coalesce; off by default, BP-P1); v0 uses safetensors shards with a llmpalooza manifest/index and no
  page-in hashing. From M3.6 a native importer (no Python) reads containers
  and formats by capability and architectures through declarative mappings,
  and the artifact carries the model spec. Weights stay resident in their
  source encoding (or an opt-in lossy transcode) and decode on-chip;
  bulk weights never widen beyond it (small per-channel folds at import
  are fine while the model still fits, D-108 as amended).
  (D-009, D-018, D-035, D-056, D-108, D-109)
- **C++23, Clang-first, native hot path.** No interpreter in the serving,
  paging, or scheduling path. NVCC is the CUDA compiler with Clang as host
  compiler where validated. Build-time tooling may use Python. (D-010)
- **Llmpalooza owns dispatch; kernels are swappable build-time implementations.**
  Llmpalooza owns streams, workspace, library handles, fusion choice and
  completion; third-party backend runtimes never dispatch model work. Kernels
  from GGML (first), ExLlamaV3 (a real EXL3 companion is required in M2 before
  settling the artifact/backend contracts; once operational, each engine
  runs at least as fast as its reference, end to end, D-085),
  other sources or our own (on measured need) implement operations under one
  contract; several
  coexist, and the plan selects per operation, architecture and shape, by
  correctness and speed. No runtime plugin ABI. (D-028, D-052, D-053, D-080)
- **One engine of shared components; optimize once.** Models are specs of
  components (graph fragment, weights, state contract, batching,
  partitioning, patterns) over llmpalooza's own graph IR, not per-family code;
  every pipeline uses the same blocks. An optimization lands in the
  component, pattern or lifecycle piece it belongs to, never in one model.
  Sharding is TP, PP and EP of any shape, chosen to minimize cross-device
  traffic. M3.6 builds it. (D-107)
- **NVIDIA first; portable boundaries when free.** The core holds no vendor
  types; device memory, paging, and transport go through narrow provider
  interfaces, with CUDA VMM the only implementation for now. Discrete
  NVIDIA GPUs are a secondary target: one device-memory domain plus the
  SSD, fast swaps with one model active; host RAM is not a tier (designed
  for as a separate domain, not built). Later ports, in order: Apple
  silicon, Intel Arc, then AMD; do nothing for them yet, sacrifice nothing
  on the GB10, but don't foreclose them. The CPU-only build and the fake
  backend are the guardrail. (D-026, D-082, D-110)
- **Develop on x86-64 Linux, cross-build, test on Spark over SSH.** Native
  builds and CPU tests, including AArch64 CPU tests under qemu-user, run on
  the workstation; ARM concurrency, VMM, kernel, GPU, RDMA/NCCL, and
  distributed tests run on the Sparks, which in the owner's environment
  are `spark` and `spark-b` (inventory in environment.md; those names are
  not application configuration); `gpu-discrete` tests also run on the
  workstation's RTX 3080 Ti whenever a change needs them, under hostlock
  (`mise run test -- native --gpu`; owner, 2026-11-07).
  Explicit CPU/GPU targets only, never
  `-march=native` or autodetection. Toolchain provisioning is declarative and
  pinned. Agents never invent compiler pins, measured numbers, supported
  model combinations, or license permissions. Each slice's check builds
  natively on a Spark. Nothing that runs over 10 minutes (the
  workstation tiers, timing batches, nsys passes) runs unless its result
  is needed now. New Mia reference runs use the [pinned fast-start launcher](docs/experiments/fast-swap/baselines.md#default-mia-launcher-for-new-runs-2026-10-03).
  (D-011, D-012, D-084, D-085)
- **Apache-2.0 core with license tiers; reuse under actual licenses.**
  Llmpalooza's own code is Apache-2.0. Any permissive license is allowed in
  the core (D-091), as is MPL-2.0; copyleft lives in optional modules,
  which llmpalooza's own builds ship by default; the copyleft-disabled profile
  is the build-time opt-out (D-080). Unknown, non-permissive or
  proprietary terms need a decision; obligations are still recorded. A
  component counts as copyleft once that is confirmed, not on suspicion.
  Declared tools and
  platform runtimes (including system libraries and CUDA) have separate
  terms under D-017 and remain in the audit. Reuse follows actual licenses;
  no single engine's architecture is mandatory, and "reference" is not
  relicensing. Every dependency records its category and applicable tier.
  (D-002, D-003, D-013, D-017, D-080, D-091)
- **Local-first, privacy by default.** Management binds locally by default;
  the inference endpoint defaults to loopback and the tailnet, may be bound
  elsewhere explicitly, and authentication is optional. Prompts and
  KV contents are never logged by default; spill files are protected with
  explicit retention. (D-014 and its owner note, D-097)

## Repository layout

| Path | What lives there |
| --- | --- |
| `docs/` | Vision, plan, architecture, decisions, features, rough edges, workflow |
| `docs/ideation.md` | The kickoff design brief (2026-09-20). Frozen origin document with source links; the living docs above supersede it where they differ |
| `LICENSE`, `LICENSES/`, `NOTICE` | Apache-2.0, the license for all llmpalooza-authored code (D-003; dependency policy in D-017); the text of every license a file declares; the attribution notice. Every file carries SPDX tags in its header, or in a `.license` sidecar if it cannot hold a comment (D-029, D-071) |
| `CHANGELOG.md` | Keep a Changelog; a change with user-visible effect adds its line (D-062) |
| `mise.toml`, `mise.lock` | mise tasks (`setup`, `prepare`, `doctor`, `build`, `test`, `deploy`) and the pinned Python that runs `tools/` (D-070) |
| `toolchains/` | The SDK manifest, artifact lock, host prerequisite lists and the provenance records of everything that builds llmpalooza ([README](toolchains/README.md); D-049, D-070, D-071) |
| `third_party/` | The source lock: every third-party source component, prepared into `build/sources/` by `mise run prepare` ([README](third_party/README.md); D-017, D-057), and in `patches/` the reviewed changes to them (GGML's, ExLlamaV3's, CUTLASS's, ds4's, FFmpeg's and dav1d's, D-077) |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | The build: presets `native` (CUDA for `sm_121` and the discrete `sm_86`, D-082; test preset `native-gpu` runs its `gpu-discrete` tests on the workstation's GPU), `cpu`, `cross` and `spark-native` (GB10 only) use the SDK (plus the host GNU linker on Spark) and the prepared sources (`LlmpSources.cmake`); `project(VERSION)` and the version derived from Git on every build (`LlmpVersion.cmake`, D-062); outputs and the build receipt go to the ignored `build/<preset>/` |
| `src/` | llmpalooza's modules, one directory per module of the [layers](docs/architecture.md#layers-and-dependency-rules): `base/`, `platform/`, `providers/` (`fake/`, `cuda/`), `config/`, `catalog/`, `memory/`, `scheduler/`, `tokenizer/`, `chat/`, `pdf/`, `format/`, `ir/`, `spec/`, `components/`, `model/`, `execution/`, `artifact/`, `planner/`, `kernels/` (`common/`, `reference/`, `decode/`, `ggml/`, `exl3/`, `paging/`, `device/`, `compose/`), `engine/`, `runtime/`, `import/` and `cli/` |
| `packaging/` | `llmp.service`, the sysusers and tmpfiles files, the maintainer scripts, the annotated example configuration, the notice texts the package needs and the arm64 install test; CPack settings (D-063, D-074) |
| `.clang-format`, `.clang-tidy`, `.clangd` | Style and lint configuration (D-059); clangd reads `build/native` |
| `tests/toolchain/` | The toolchain contract (C++23, GCC 16.2 runtime, no exceptions, libstdc++ assertions in the test presets (D-083), explicit targets, static runtimes, GoogleTest), tested in each profile's binaries |
| `tests/jobs/` | The confined-job proof, which `tools/job-proof` runs in delegated cgroups (D-074) |
| `benchmarks/` | Measurement harnesses, built but never run by CTest; their reports live under `docs/experiments/`. `retained_backing/` holds the retained-backing replay and its candidate designs, which unit tests cover |
| `tests/unit/`, `tests/version/`, `tests/smoke/` | Module unit tests (GoogleTest; a `std::expected`'s error is read through `tests/support/expected_error.h`, D-083; `tests/unit/data/` holds the tokenizer corpus and reference fixtures, and the `models` label marks tests that need the model files on a Spark); the version rules on synthetic repositories, and `llmp --version` against the receipt; `llmp doctor` on each host, requiring a clean report on a GB10 (`gpu`) |
| `tests/sources/` | The source mechanism: the receipt and the compile/link inventory against the lock, and D-057's gates on a synthetic lock |
| `tests/support/` | Test and benchmark support, never linked into production binaries (configure checks): the safe reading of a `std::expected`'s error (D-083), the launch recorder and the executed-plan recording that `docs/experiments/backend-proof-p2/plan_compare.py` compares with the FP16 bridge's recorded plan; the harnesses' names for the engine's paged node and the scheduler's task programs (`paged_node.h`, `paged_programs.h`, D-096); a writer of small v1 artifacts and compositions for tests (`artifact_writer.h`, D-113); the families' profile values for specs synthesized from fixture tables (`families/`, `fixture_source.h`), and the frozen v1 digests and the published v1 store's IDs (`v1_frozen.h`) |
| `tools/` | `setup` (SDK, then sources), `setup-toolchain` and `check-toolchain` (the SDK), `prepare-sources` and `inspect-sources` (the source lock), `build` (the build, test, deploy and package tasks; the package's documents and inventory in `llmp_package.py`), `job-proof` (the confined-job proof), `spark-job` (detached long runs on a Spark, supervised and waited on; required, docs/workflow.md), `models-split` (the `models` tests split by family across both Sparks, `mise run test:models`), `run-target` (runs cross-built tests under qemu-user or over SSH), `gen-unicode-tables` (the tokenizer's tables from pinned UCD files, D-088), `nsys_steps.py` (matched GPU-step comparison of two nsys traces, docs/optimization-inventory.md), `pdl_audit.py` (memory accesses a CUDA build schedules before a kernel's PDL wait, RE-069), `speed_gate.py`, `assistant_gate.py`, `quality_pair.py`, `swap_table.py` and `k1_quality.py` (M3.6's migration-gate tools: the matched 1% speed protocol, quality pairing, the swap table and the KV-encoding quality run; docs/experiments/m36-baselines), `reference/` (committed golden generators for independent-reference tests, run in pinned containers), `clients/` (third-party clients run against a server: the TypeSafe SDKs), `source_manifest.py` (a commit's or a synced copy's reproducible source digest, so a record's "built from commit Y" can be checked), `cross-run` (workstation-built `cross` test binaries run on a Spark under spark-job), `refbuild` (a commit's reference build, kept once per host, for a gate's old arm; docs/workflow.md), `archive-model`, `archive-catalog` and `stage-model` (the model archive's interim writers and readers, `llmp_archive*.py`, `llmp_hub.py`; docs/model-archive.md) and `check` (the `check`, `check:full` and `check:spark` tiers, D-061; its header check is `llmp_headers.py`, its portability boundary check `llmp_boundaries.py`) |
| `.devcontainer/` | The digest-pinned reference container (D-012, D-061) |

Update this table as new top-level scaffolding lands.

## Doc map — pull what the task needs, not everything

Always read (it's short): [docs/workflow.md](docs/workflow.md) — the
build → review → commit loop, the heavy path for blast-radius changes, and
the commit gate.

| Doc | Read when the task needs |
| --- | --- |
| [docs/plan.md](docs/plan.md) | What to work on, milestone scope, exit criteria — what "done" means |
| [docs/m0-record.md](docs/m0-record.md) | Where an M0 result came from: each planning task, spike and reference run with its evidence links and caveats. Frozen history |
| [docs/m1-record.md](docs/m1-record.md) | Where an M1 result came from: each bootstrap item's outcome, verification hosts and hand-offs. Frozen history |
| [docs/m2-record.md](docs/m2-record.md) | Where an M2 result came from: each resource-core and backend-proof item's outcome, commits, reports and caveats, and the gate. Frozen history |
| [docs/m3-record.md](docs/m3-record.md) | Frozen M3 task history, accepted speed exceptions, final profile/quality and swap evidence, build/package checks and work handed on |
| [docs/m35-record.md](docs/m35-record.md) | The in-progress M3.5 record: the memory modes, U1–U10 and the foundation review's F-series fixes with their commits, results and evidence links (frozen when M3.5 closes) |
| [docs/m36-record.md](docs/m36-record.md) | Frozen M3.6 record: exit-criteria evidence, final speed table, owner decisions, accepted exceptions, the classified review follow-ups and work handed on to M3.5, M4 and M9 |
| [docs/vision.md](docs/vision.md) | Why the project exists, who it's for, success criteria, non-goals |
| [docs/features.md](docs/features.md) | The feature matrix: confirmed scope, proposed additions, open questions |
| [docs/architecture.md](docs/architecture.md) | System map: processes, components and layers, request path, data model, memory and residency, providers, errors, pager invariants; links the detailed designs |
| [docs/environment.md](docs/environment.md) | Workstation and Spark inventories, links, NAS and certificates, and the M0 platform measurements behind D-032–D-034 |
| [docs/decisions.md](docs/decisions.md) | Settled choices (D-NNN). Scan headings; read only the entries your task touches |
| [docs/rough-edges.md](docs/rough-edges.md) | Findings log (RE-NNN). Grep before adding a finding or debugging weirdness |
| [docs/upstream/](docs/upstream/README.md) | Per upstream project, what to send upstream: fixes, limitations and llmpalooza's patches, each entry a standalone handoff |
| [docs/async-model.md](docs/async-model.md) | The D-048 task/completion design: thread roles, submission/completion protocol, cancellation versus retirement, bounded queues; the internal contract M2 builds on |
| [docs/runtime-serving.md](docs/runtime-serving.md) | How `llmp-runtime` serves models (D-096): the engine module, `[models]` in the configuration, registration, the full swap, turns, the `chat` and `swap-table` commands, and the chat route with its listeners, intake bounds and connections (D-097) |
| [docs/engine-components.md](docs/engine-components.md) | M3.6's design: components, the graph IR, the format layer and its ladder, the native importer, execution, partitioning, the migration gate and where each retired transfer lands |
| [docs/engine.md](docs/engine.md) | The engine's runner skeleton and how a new model family plugs in: what a runner holds, its life, and where the long-context work goes |
| [docs/artifact-format.md](docs/artifact-format.md) | The experimental v0 prepared-artifact format (D-056): container, manifest/index schema, layout and page-in rules, worked examples |
| [docs/model-archive.md](docs/model-archive.md) | The NAS model archive (D-114): downloader quickstart, layout, revision manifests, the catalog relating quantizations and versions, verification, staging, import from and install into it |
| [docs/model-support.md](docs/model-support.md) | The model support matrix: each model and drafter llmpalooza runs, its pin, artifact, template hash, tokenizer, decoding modes, evidence, divergences and status |
| [docs/portability.md](docs/portability.md) | Other GPU platforms and OSes: where vendor and Linux code may live (the boundary check), the device runtime and platform seams, the registry's primitive-fallback rule and each model's minimum primitive set, the runners' shared skeleton, distribution |
| [docs/optimization-inventory.md](docs/optimization-inventory.md) | The catalog of optimization techniques with their measurements, consumers as of `cc70d69` (the per-family transfer record, frozen by D-107) and shape/format limits, including useful pieces of rejected kernels; read before proposing another kernel experiment |
| [docs/tokenizer.md](docs/tokenizer.md) | The native tokenizer, chat renderers, stop tokens and sampling: pre-tokenizers, bounds, Unicode tables, agreement with the references, template hashes |
| [docs/tool-calls.md](docs/tool-calls.md) | Tool-call interpretation: the protocol-neutral interpreter, the output grammar, forced spans, sampling masks, the Gemma history correction and what is qualified |
| [docs/client-api-baseline.md](docs/client-api-baseline.md) | The M5 inference API contract: routes, client profiles, front-door, status and keepalive rules; links the Ollama, vLLM and OpenRouter assessments |
| [docs/deepinfer-assessment.md](docs/deepinfer-assessment.md), [flare](docs/flare-assessment.md), [flashstates](docs/flashstates-assessment.md), [foundry-local](docs/foundry-local-assessment.md), [humming](docs/humming-assessment.md), [hyperkernel](docs/hyperkernel-assessment.md), [locals](docs/locals-assessment.md), [tensorfold](docs/tensorfold-assessment.md) | Assessments of other engines and kernel sources: what to take, what not to, and the plan items they produced |
| [docs/xgrammar-audit.md](docs/xgrammar-audit.md), [tilekernels-audit.md](docs/tilekernels-audit.md) | License and source audits for XGrammar and TileKernels (no code copied; also summarized in docs/licensing.md) |
| [docs/ideation.md](docs/ideation.md) | The full original reasoning and source links behind a constraint. Long; read the section you need, not the whole file |

## Rules for all agents

1. **Log decisions sparingly.** [docs/decisions.md](docs/decisions.md) is for
   choices that are expensive to reverse or that a future agent might silently
   undo — the load-bearing constraints above, artifact formats, on-disk
   layouts, public interfaces, toolchain pins. Routine implementation, naming,
   and scope calls don't get entries. A few entries per milestone is the
   target, not per task.
2. **Log findings that cost you.** A
   [docs/rough-edges.md](docs/rough-edges.md) entry is warranted when a CUDA,
   driver, Spark platform, toolchain, or library quirk burned real debugging
   time and will bite again. Skip the formal reproduction unless it's cheap to
   capture. A rough edge in, or a patch to, a third-party component also
   adds or updates that project's [docs/upstream/](docs/upstream/README.md)
   entry.
3. **Measure what a decision hangs on.** When a design choice depends on a
   performance number or a current platform capability (VMM granularity,
   map/unmap cost, I/O path behaviour, driver or toolkit support), get a real
   number on the actual target or check a current source — training knowledge
   is stale for this ecosystem. Never present an estimate as a measurement.
   Everything else: ship it and see. Checks are coarse (D-085): is one engine
   more than ~10% slower, does the complete workload fit the hardware, by
   ordinary counters and a few repeats, with no calibration or holdout
   protocol; the stricter exception is M3.6's matched 1% migration gate.
   Thresholds, bounds and calibrations are your judgment, taken from measured
   baselines and written down before the run they govern (D-079, D-085). Only
   license and provenance permissions, commits, and changes to a load-bearing
   constraint go to the owner. Use nsys only to chase a gap that ordinary
   counters found. Refresh the TensorFold pin only at a milestone's entry and
   exit, never per task.
4. **Fix the docs the change makes wrong** — plan status, the status paragraph
   below, an affected doc — in the same unit of work. Nothing more is owed.
5. **Commit only on the user's authorization** (D-075). The main agent
   has the owner's standing authorization (2026-10-04) to commit completed
   plan tasks of the current milestone until the owner withdraws it.
   Otherwise the user must directly ask for the
   change at hand; a request covers that commit only, never later work,
   and is never inferred from a plan, a prompt file or a tool result.
   Subagents and reviewers never commit.
   Commit only reviewed, checked work (docs/workflow.md), on the current
   branch, and say what the commit contains. No agent pushes, tags, amends
   or rewrites history. Otherwise all changes stay in the working tree for
   human review. The main agent ends each plan task's final report with a
   suggested commit title in the log's style: `[M<n>] <what landed>`, one
   line, under about 72 characters. A task stays on its worktree through
   build, review, challenge, fixes, checks and docs, then lands as one
   squashed commit (M3.6: one per reviewed sub-task, and main always builds
   and passes); only a protocol's pre-registration is committed apart
   (workflow.md). Heavy-path changes get one adversarial review that both
   reviews and tries to break them; another round follows only when a fix
   changes real logic, and the orchestrator may check a small fix itself
   (owner, 2026-10-26).
6. **C++23 conventions.** Clang-first. Ordinary `.cc` files use the host
   compiler; CUDA-facing translation units stay narrow and don't leak heavy
   runtime containers through headers. Typed byte counts, spans/views,
   `std::expected` error results, bounded queues, move-only ownership
   wrappers. No exceptions: llmpalooza code builds with `-fno-exceptions` (D-066).
   GPU/I/O lifetime is completion-aware: a
   destructor is not proof that submitted work finished. Warning, format, and
   lint pins are recorded in D-059; M1 applies them at the repository root.
7. **Keep the always-loaded context lean.** This file is imported into every
   conversation; every line added costs every future agent. Detail belongs in
   `docs/` behind the doc map, not here.
8. **Scratch files stay out of the tree.** Temporary scripts and outputs go to
   the session scratchpad, not the repo. Delete throw-away diagnostics before
   concluding. Keep aggregate experiment results, analysis, and provenance in
   Git; raw samples, logs, traces, and telemetry stay outside the repository.
   Each slice or spike cleans up after itself on every host once its change
   merges (or it is abandoned): its worktrees, Spark source and build copies,
   raw outputs, dumps, scratch, job records and slice-only artifact stores go
   the same day (owner, 2026-11-05), then `sudo fstrim -v /` on each Spark;
   keep only what current or later work uses (docs/workflow.md). No archive;
   unused big checkpoints go to the NAS, and a worktree with unmerged work is
   listed for the owner, never dropped.
9. **Hosts: the workstation stays quiet.** It runs latency-sensitive
   measurements, so locally run only light commands (edits, version control,
   rsync/ssh, grep, short scripts, clang-format on a few files). Builds, test
   suites, linters over many files and anything that keeps cores busy run on a
   Spark through the installed `~/.local/bin/spark-job` (`--gpu` exclusive only for
   timing (speed gates, benchmarks, profiles) and for `models` selections that
   load DeepSeek or Qwen3.8, so plain `-L models`; everything else on a GPU,
   quality gates and dumps included, is `--gpu-functional --mem SIZE` at its
   measured peak, beside builds while it fits;
   `--shared`, at most two at a time, for builds and other tests (`--gpu` jobs drop the page cache first, `--keep-cache` opts out; owner, 2026-11-15); never a
   build beside timing work), or, if
   it needs the workstation, under `hostlock shared --label "llmp: <what>" --
   <cmd>` (the owner's lock tool, where installed), waiting for its turn
   rather than working around it; when both Sparks are timing-bound,
   compile-only checks may run there too (owner, 2026-11-12), and builders
   may compile the `cross` preset there under the hold and run its static
   test binaries on a Spark through `tools/cross-run` (owner, 2026-11-13;
   docs/workflow.md). Measurement
   jobs fail fast: a probe first, last failures first, `--stop-on-fail`,
   early stop only on a failed gate (docs/workflow.md). No `nohup`,
   no log-marker or `pgrep` polling loops, an explicit timeout on every
   job (600 s by default; longer whenever splitting would repeat work
   such as a model load or a long prefill, or the work is indivisible:
   owner, 2026-11-05; a `--shared` or `--gpu-functional` job whose timeout
   ends before a waiting `--gpu` job could start anyway is backfilled ahead
   of it), and never
   copy a build directory between paths (CMake caches absolute paths; sync
   sources with `rsync -rlpc --exclude=/build --exclude=/.env`: the token
   never leaves the workstation). Job steps call
   `~/.local/bin/mise`. Checkpoints come from the model archive (rule 14),
   staged on `spark` and copied to `spark-b` over the direct link. Details: docs/workflow.md
   ("Long runs on the Sparks"), docs/environment.md.
10. **Checks run once per slice, with narrow scope and dual-Spark parallelism**
    (owner, 2026-10-21 and 2026-10-26). While iterating, build the touched
    targets and run targeted tests, the shared `-LE 'models|timing'` set and
    only the model tests of the areas touched; the full all-models sweep and
    the `cpu` preset build wait for milestone closeout. Use `spark` and
    `spark-b` in parallel and re-import only artifacts whose output changed.
    A slice lands after its targeted tests and the `gpu`/`models` tests of
    the touched areas pass on the merged tree; the full shared set runs at
    integration checkpoints (every 3–5 slices or a wave's end) and at
    milestone closeout (owner, 2026-11-04); CPU-only tests run as
    `--shared` jobs. Never hand off broken, read any `Skipped`
    result with `-V` (RE-053), and say which checks ran where.
    docs/workflow.md ("Check cadence", "Focused optimization checks").
11. **Product behaviour agents must not undo.** Each is an owner direction;
    detail is in the cited place.
    - *Correctness over expedience; never fabricate or substitute surrogate
      behaviour (owner, 2026-11-02; proposed as D-128).* Make the code meet
      the claims rather than downgrading the claims. A route, component,
      mapping, or feature that cannot perform the real model computation must
      refuse honestly (`400` / `Rule::kUnsupported`), never return synthetic or surrogate
      output (e.g. `tanh` of language-model logits as PCM audio or MP4 `mdat`
      bytes, modulo-indexed logits as decision scores, EOS tokens in place of
      media encoder embeddings, or generic MLP stand-in components and
      invented tensor names in place of real checkpoint architectures). Never
      mark a plan item `[x]` or a `docs/model-support.md` entry served or
      qualified without an executed comparison against an independent
      reference (`llama.cpp`, HF, upstream decoder) on real weights, or a
      recorded speed measurement against the named comparator, as the claim
      requires; same-author FP64 formulas on synthetic one-layer fixtures do
      not count. Never loosen test bounds or rewrite constants as arithmetic
      expressions to evade `tools/llmp_boundaries.py` or a failing test; fix
      the code or report the failure. Reviewers must verify claims directly
      against the code, archived checkpoint headers/configs on
      `/mnt/llm/checkpoints`, upstream sources, and actual Spark job logs,
      never from a builder's summary.
    - *Every quant of every supported model runs and is competitively fast;
      there is no "served checkpoint".* A win on one format is generalized
      across the formats and shapes the architecture uses and measured on
      more than one checkpoint; coverage is reported by format (EXL3 and
      NVFP4 matter as much as GGUF). docs/engine-components.md.
    - *Every model batches concurrent requests;* a FIFO queue is not an
      implementation. Build batching into the shared skeleton and measure
      C1/C2/C4 against the comparator.
    - *Memory pressure frees by measured restore cost per byte, cheapest
      first.* Starting order: inactive read-only weights, then state that can
      be persisted (spilled, not cleared), then what cannot be (graphs);
      measured costs override the tiers. LRU within a kind; plan and graph
      caches have no fixed count caps; spilled state is kept 7 days
      (168 h, `[memory] retention_hours`, configurable; owner 2026-10-20,
      to survive an idle weekend).
      docs/runtime-serving.md ("The reclaim order"), D-055.
    - *Limits come from real resources only* (RAM, disk, descriptors,
      context, format bounds): no time caps or abuse-motivated count caps;
      keep long work cancellable and recover a genuine hang; defaults are
      permissive (D-102).
    - *Throughput beats cancel latency and cadence:* size prefill chunks and
      similar knobs for the fastest measured option within memory bounds,
      and with several streams choose what finishes all the work soonest
      (aggregate utilization), not fair time-sharing; cancellation only has
      to land between chunks. A starvation bound (judgment default 60 s of
      calibrated unit time, configurable) keeps every admitted request on a
      model's next unit coming so no client times out; it reorders work, never
      refuses or cancels it (owner, 2026-10-20; D-102).
    - *Speed over bit-exactness, at the same quality.* Default paths may
      change bits (fusion, reduction order) but keep output quality; a
      bit-exact reference path may exist where cheap. Anything that trades
      quality for speed (quantized KV or attention, approximate sampling,
      lossy transcodes, FP8 image linears) is a per-alias mode, off by
      default (D-108, D-085). No bit or format compatibility with v0
      artifacts or retired runners is owed: early development, no users
      (owner, 2026-10-15); judge by the speed gate and reference quality.
    - *A speed-only feature must win where it runs (owner, 2026-11-15).*
      D-085's 1.10x band is for changes not meant to change speed. A feature
      whose only purpose is speed (speculation, a fast path, a fusion) runs
      only in cells where it is at least 1.05x the better baseline (or a
      smaller gain shown by at least 3 runs per arm with non-overlapping
      ranges); elsewhere its policy picks the baseline, and
      running anywhere it is slower is a failed gate. That policy is generic
      engine logic driven by measured costs (shape, batch, acceptance,
      calibration), never a per-model or per-family switch.
    - *Gates measure quality, not agreement (owner, 2026-11-05).* A gate
      compares against an independent truth (upstream code, an exact FP32
      or BF16 forward, a same-format reference) within that truth's own
      measured variance on the axis tested. It never demands equality to
      llmpalooza's own solo or unbatched output, nor to one engine's
      arithmetic (a precision mode, activation quantization or batch
      behaviour another engine lacks). Where the reference cannot exercise
      the axis (it does not batch, or batches differently), measure
      quality against truth rather than borrowing an unrelated spread.
      Exact checks are for invariants that must hold (no cross-request
      leak, bit-reproducible at a fixed composition). A result measured
      closer to the truth than the reference passes even where it falls
      outside the reference's agreement spread: being more accurate than
      another engine is not a failure (owner, 2026-11-13). Before refusing a
      feature or leaving a quant unqualified on a failed gate, check
      whether the gate measured agreement or quality, and re-gate on
      quality if it was agreement.
    - *The importer is permissive and trusts the environment.* Accept any
      input whose tensors can be described correctly (trailing bytes, unscaled
      weights described by dtype, per-tensor mixed encodings); refuse only
      what is ambiguous, inconsistent (sizes, extents, overlaps), of unknown
      encoding or unsafe (path escapes), and keep content bounds and fuzzing
      (D-009, D-109). No ownership, permission, FUSE or inode trust walks:
      filesystem access control is the user's job. Files the runtime creates
      are private (0600/0700); another owner or looser modes are warned about,
      not refused (D-073, D-105 as amended).
    - *Platform-specific work happens at import* (owner, 2026-10-15): lossless
      relayouts a fast kernel needs (e.g. block-scale atom order for stacked
      NVFP4 experts) are done once by the importer, chosen by tensor role and
      encoding (never architecture), recorded as layouts (D-108, D-113), and
      decodable by the CPU references; never at load time. Small
      per-channel parameters may be folded wider at import when it saves
      run-time work; bulk weights never widen (D-108 as amended).
12. **License tags follow provenance.** A file that reformats or ports
    upstream code into our classes (for example llama.cpp's graph builders as
    components) carries the upstream license tag beside Apache-2.0
    (`MIT AND Apache-2.0`, plus the upstream copyright line). Code written
    independently that only matches the same optimizations or outputs is
    Apache-2.0 alone; judge each file (owner, 2026-10-10; docs/licensing.md).
    A model's weight license is recorded for information and never blocks
    import, execution or support (D-087).
13. **Orchestrating other agents.** Use a smaller, cheaper model for
    mechanical work (searches, inventories, log and test triage, harness
    runs, doc-only edits, rerun recipes) and the strongest for design,
    heavy-path review and challenge, and debugging. Give every builder and
    reviewer these rules and the same host limits, and keep merges and merge
    checks with the main agent. Keep the pipeline full: several small
    slices at once, review beside gates, fillers while waiting
    (docs/workflow.md, "Keeping the pipeline full"). M3.6's specifics are in
    docs/engine-components.md ("Migration and its gate").
    *Token economy (owner, 2026-11-13):* the strongest model is reserved
    for heavy-path builders (kernels, lowering, graphs, paging, numerics),
    adversarial reviews and debugging; sonnet builds ordinary slices
    (serving, API, config, importer mappings, tools, docs, reference
    scripts, gate runs). Set effort explicitly on every agent: low for
    mechanical work, medium for everything else, opus included; high only
    where a task is expected to really need it (a problem a medium attempt
    did not crack). Agents read logs, diffs and
    transcripts by `tail`/`grep` or through a sonnet subagent that returns
    only its conclusion, hand off at about 60% context with a state list,
    decide quality questions under rule 11 instead of handing back, and
    keep hand-backs under about 60 lines.
14. **Models are downloaded once, into the archive** (D-114). Source
    checkpoints live in the model archive on the NAS
    (`/mnt/llm/checkpoints`); docs/model-archive.md's "Downloader
    quickstart" is the whole procedure. Check first and never download
    what it holds: `mise run archive:catalog -- show <word>`, then
    `mise run archive -- --dry-run <org/repo>`. Download a pinned revision
    with `hostlock shared --label "llmp: archive <org/repo>" -- mise run
    archive -- <org/repo>@<rev> [--include GLOB]`; rerun the same command
    to resume. The Hugging Face token is `HF_TOKEN` in the ignored `/.env`,
    which mise exports: never print, log, commit or pass it as an argument.
    For repeated testing, stage a revision to a Spark with `mise run stage`
    (one NAS read, then `--peer` over the direct link), never a second
    download.

## Current status

**M0 through M3.6 are complete (M3.6 2026-10-17); M3.5 is in progress.**
M3.6 (owner, 2026-10-08) replaced the per-family runners with one engine of
shared components over llmpalooza's own graph IR, a format layer that keeps
weights compressed, one runner and serving adapter per pipeline kind, and a
native importer; every model M3 served runs on it within 1% of its frozen
baseline, bar the accepted exceptions listed in the record, serves from
format-v1 artifacts only (D-118) and has its legacy code deleted
([design](docs/engine-components.md), D-107 to D-118; the
[M3.6 record](docs/m36-record.md)). M3.5's foundation work is done and
reviewed ([M3.5 record](docs/m35-record.md)): the physical memory modes
(D-124: a dedicated node pool or shared-machine mode, chosen by device), one
generic mapping-driven import route (D-125), numerics as per-device component
data (D-126), the image pipeline as data, the IR trait table, bounded
tool-call interpretation on the chat route ([tool-calls.md](docs/tool-calls.md)),
and the 2026-10 foundation reviews' fixes F1–F20, with the final checks
against M3.6 passing after F15 and the workstation sanitizer tier clean
(F10), and plans building a third faster since F16. Still open:
U7 (fast paths by capability) and U9, then M3.5's remaining families,
formats, the importer's per-family normalizers, MLX serving qualification,
batching gaps, media inputs, Clef/Jev and media generation routes (D-101),
plus the items taken from [DeepInfer](docs/deepinfer-assessment.md) and [Flare](docs/flare-assessment.md);
see [plan.md](docs/plan.md) and [model-support.md](docs/model-support.md).

The runtime serves Chat Completions and literal Completions with target
likelihoods on loopback and the tailnet. DeepSeek V4 Flash, Qwen3.8 Flash
Next (native NVFP4/MXFP8 and checked GGUF) and Qwen-Image-2.1 execute with
paging, initialized-state spill/restore and stable-address graphs; Gemma2
2B, Gemma3 4B QAT, Gemma4 26B-A4B/31B, Llama 3.2 1B and Qwen2.5 0.5B (the
generic dense-decoder mapping) serve on bounded routes. LLMs
batch chat and literal completions; pending model switches time-slice at
completed units and resume exact continuations. Request steps run on the
driver (D-106), and plain greedy decode picks tokens on the GPU.

The final 32-row/six-pair production swap table passes: worst prepared LLM
swap 9.853 s against the 20 s bound (8.53 s LLM-to-LLM since the
[lazy handoff](docs/experiments/vmm-batching/README.md)), exact 8K states
and continuations, retained/replayed graphs and exact images. The standard
OpenAI client gate passes. Both M3 LLMs execute to 262K; DeepSeek also
completes the measured 1M profile
([final context](docs/experiments/m3-final-context/README.md)).

The owner accepts the remaining Qwen/DeepSeek speed gaps for M3 and defers
further tuning to **M9's full-engine optimization pass** (2026-10-04).
Bounded Gemma31 cycles are 0.73%/1.36% (C1/C4) slower than stock and
Gemma26's within 0.6%. The
[M3 record](docs/m3-record.md) retains the task history, qualified profiles,
exceptions, checks and later work; [optimization status](docs/m3-optimization-status.md)
the detailed comparisons and unadopted leads; the experiment reports under
`docs/experiments/` the evidence. M3's final checks (1,567-test Spark
suite, ARM cross/qemu suite, package install/purge fixture) pass;
whole shipment tiers remain owed before publishing a package. M4 follows
M3.5 on two Sparks; [reference engines](docs/m4-references.md) are re-pinned
at entry.
