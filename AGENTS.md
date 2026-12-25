<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llmpalooza — all models, all containers, all the time

Llmpalooza (formerly jitLLM, D-111) is an independent, open-source inference
runtime for many available models, only some active at a time, whose total
storage exceeds memory: it keeps the useful parts resident, reclaims the least
valuable extents across all models, and pages weights and state back from
prepared on-disk artifacts. Primary workload: one user switching among a
library larger than memory, conversation state preserved (D-019). Target: one
or two NVIDIA DGX Sparks, developed from an x86-64 Linux workstation whose
discrete NVIDIA GPU is secondary (D-082). AI agents write almost all code from
these docs, directed and reviewed by a human.

**Naming:** "llmpalooza" in prose ("Llmpalooza" at a sentence start); `llmp` in
code, commands, paths, packages and identifiers.

**Read this file first (project memory and rulebook), then pull docs on
demand via the Doc map.**

**Environment (2026-10-28; updated 2026-12-05):** workstation Ubuntu 26.04.1,
glibc 2.43, kernel 7.0.0-44-generic, NVIDIA 595.112.07 (CUDA 13.2); Sparks
Ubuntu 24.04.5, glibc 2.39, NVIDIA 580.196.07 (CUDA 13.0), kernel
7.0.0-1027-nvidia ([environment.md](docs/environment.md#driver-kernel-and-os-update-2026-12-05)).
Repeat matched comparisons on the current stack before blaming code for a
change in old numbers.

## Load-bearing constraints (change deliberately, never silently)

Changing one means making the case in [docs/decisions.md](docs/decisions.md)
and updating the affected docs. Choose the better architecture and do the work
it requires: code, dependencies, pins, patches, interfaces, APIs, tooling,
decisions, artifact formats, IDs and stores are not immutable. Pins record
reproducibility, not a reason to defer: product dependencies track their latest
releases, never held back to match a reference (gate on quality; owner,
2026-11-07). Re-import or regenerate as needed; before the first version, no
migration or backward compatibility is owed. Validate results, keep provenance,
challenge deferrals rooted only in current implementation. User instructions
and license/provenance obligations stay binding. (D-121)

- **Own native runtime, one process per node.** Not a vLLM fork or plugin; one
  modular native process per node owns execution, scheduling, memory policy,
  VMM and completion. Dashboard, importer, supervisors are separate processes,
  never in the per-expert hot path. (D-005)
- **One user switching models, not mixed traffic.** One user, or an agent plus
  subagents on different models, over hours-long conversations. Contended
  models time-slice; placements that fit run concurrently. One conductor (the
  single entry point) places models, routes and may replicate a busy small
  model; placement beats paging when it suffices; topology is configured or
  discovered. Floor: never worse than a measured full swap. Prefixes and
  continuations have independent bounded reuse (D-031); prefix matching
  identifies no conversation. Standard clients (Cursor, OpenCode, Codex,
  Claude Code) work unmodified. (D-019 to D-025, D-030)
- **Spark memory is one 128 GB budget; two Sparks are two domains.** CPU,
  GPU backing, staging and page cache share it (CPU offload is no tier);
  cross-node access is explicit transfer, never shared VM. Weights and state
  live in device VMM; direct reads land in a bounded host-VMM zone and the GPU
  copies extents in, no CPU payload copies, no GDS/GPUDirect assumed; storage
  is not Spark-specific. (D-004, D-034, D-081)
- **Explicit CUDA VMM plus a node-wide catalog.** We reserve, create, map and
  unmap backing; touching absent backing is a bug, not a page-in. Every
  managed allocation has semantic metadata; unknown ones are non-evictable.
  Identity, address and occupancy are separate. (D-006)
- **Reservations are not leases; release is not eviction.** Virtual
  reservation, capacity reservation and residency lease differ: never say
  "reserved" without which. Grants commit lazily, never eagerly evict useful
  cache; release changes eligibility, not residency. Never hold the global
  scheduling/catalog lock across GPU, disk or network waits. (D-007)
- **Partial eviction, on-demand experts, no substitution.** Reclaim extents
  across models, never whole models by default; acquire the selected experts'
  closure, run, release; never substitute or drop a selected expert; prefetch
  is speculative, routing authoritative. (D-008)
- **Prepared artifacts; checkpoints are untrusted.** Run from versioned,
  hashed, execution-ready artifacts made at import (no addresses or runtime
  objects); import validates lengths, paths, hashes, metadata and never runs
  checkpoint code. The native importer reads formats by capability and
  architectures by declarative mappings; the artifact carries the spec.
  Weights stay in source encoding (or opt-in lossy transcode), decode on-chip,
  and bulk weights never widen (small import folds fine, D-108 as amended).
  (D-009, D-018, D-035, D-056, D-108, D-109)
- **C++23, Clang-first, native hot path.** No interpreter in serving, paging or
  scheduling; NVCC (Clang host where validated); build tools may use Python. (D-010)
- **Llmpalooza owns dispatch; kernels are swappable build-time choices.** We
  own streams, workspace, handles, fusion and completion; third-party runtimes
  never dispatch. Kernels from GGML, ExLlamaV3, others or our own (on measured
  need) share one contract; the plan picks per operation, architecture and
  shape by correctness and speed; each engine at least as fast as its
  reference per phase (D-085, D-142). No runtime plugin ABI. (D-028, D-052, D-053, D-080)
- **One engine of shared components; optimize once.** Models are component
  specs over our graph IR, not per-family code; an optimization lands in the
  component, pattern or lifecycle piece, never one model. Parameterize kernels,
  fusion matchers, and numerical-evidence rules across natural shape, encoding,
  and layout families — never gate on one model's literal dimensions, head
  counts, weight encoding, or fused-only layout — and check fallback and
  missing-qualification counters (`--debug-plans` / runtime logs) at first
  bring-up before profiling (owner, 2026-12-24). Sharding is TP, PP
  and EP of any shape, minimizing cross-device traffic. (D-107)
- **NVIDIA first; portable boundaries when free.** No vendor types in the core;
  memory, paging, transport behind narrow providers (CUDA VMM only, for now).
  Discrete NVIDIA: one device domain plus SSD, host RAM no tier. Later: Apple,
  Intel Arc, AMD — do nothing yet, sacrifice nothing on GB10, foreclose
  nothing; the CPU-only build and fake backend are the guardrail. (D-026, D-082, D-110)
- **Gate kernels and dispatch on queried device capabilities, never specific
  architectures or SKUs (owner, 2026-12-04).** Across all platforms (NVIDIA,
  Apple, Intel, AMD), select kernels, tile sizes, and fallbacks from queried
  hardware capabilities and budgets (`execution::Feature` / `DeviceCapabilities`:
  e.g. `kF16Mma`, `kBf16Mma`, `kInt8Mma`, `kHwFp8`, `kHwFp4`, `kClusters`,
  `kPdl`, `kTma`, SM/CU count, L2/shared-memory sizes) — never `arch == 121`,
  `max_arch = 121`, or SKU/generation whitelists outside the single central
  capability probe — so untested and future GPUs automatically inherit every
  applicable fast path.
- **Develop on x86-64 Linux, cross-build, test on Spark.** Builds are
  CPU-specific (`x86_64` or `aarch64`, explicit `-march`, never `-march=native`)
  and **GPU-agnostic by default** (universal compressed NVIDIA SASS +
  forward-compatible PTX on both x86-64 and AArch64, with optional narrow
  `-DLLMP_CUDA_ARCHITECTURES=...` for fast local iteration; D-143). Workstation:
  native builds, CPU and qemu AArch64 tests, `gpu-discrete` tests on the RTX
  3080 Ti under hostlock when a change needs them (owner, 2026-11-07). Sparks
  (`spark`, `spark-b`; not app config): ARM concurrency, VMM, kernel, GPU,
  RDMA/NCCL, distributed. Pinned declarative toolchains. Never invent compiler
  pins, numbers, supported model combinations or license permissions. Each slice
  builds natively on a Spark. Nothing over 10 minutes runs unless needed now.
  New Mia reference runs use the
  [pinned launcher](docs/experiments/fast-swap/baselines.md#default-mia-launcher-for-new-runs-2026-10-03).
  (D-011, D-012, D-084, D-085, D-143)
- **Apache-2.0 core with license tiers.** Any permissive license or MPL-2.0 in
  the core (D-091); copyleft in optional modules, shipped by default, with a
  copyleft-disabled profile (D-080). Unknown or proprietary terms need a
  decision; obligations are always recorded; copyleft once confirmed, not on
  suspicion; declared tools and platform runtimes (CUDA, system libs) under
  D-017. Reuse follows actual licenses; no engine's architecture is mandatory;
  "reference" is not relicensing; every dependency records category and tier. (D-002, D-003, D-013, D-017)
- **Local-first, privacy by default.** Management binds locally; inference
  defaults to loopback and tailnet (elsewhere only explicitly), auth optional. Prompts and KV are never
  logged by default; spill files are protected with retention. (D-014, D-097)

## Repository layout

| Path | Contents |
| --- | --- |
| `docs/` | Plan, records, architecture, decisions, workflow; `ideation.md` is the frozen kickoff brief |
| `LICENSE`, `LICENSES/`, `NOTICE` | Apache-2.0 (D-003), declared licenses, attribution; SPDX header or `.license` sidecar on every file (D-029, D-071) |
| `CHANGELOG.md` | Keep a Changelog; user-visible changes add a line (D-062) |
| `mise.toml`, `mise.lock` | Tasks (`setup`, `prepare`, `doctor`, `build`, `test`, `deploy`) and pinned Python (D-070) |
| `toolchains/` | SDK manifest, locks, host prerequisites, provenance (D-049, D-070, D-071) |
| `third_party/` | Source lock → `build/sources/` (D-017, D-057); `patches/` (D-077) |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | Presets `native` (GPU-agnostic CUDA; test preset `native-gpu`), `native-local`, `cpu`, `cross`, `spark-native`, `spark-local`; optional narrow `-DLLMP_CUDA_ARCHITECTURES=...`; outputs in `build/<preset>/` (D-062, D-082, D-143) |
| `src/` | One directory per [layer](docs/architecture.md#layers-and-dependency-rules) module |
| `packaging/` | systemd, sysusers/tmpfiles, maintainer scripts, example config, CPack (D-063, D-074) |
| `.clang-format`, `.clang-tidy`, `.clangd` | Style and lint (D-059) |
| `tests/` | `toolchain/` contract (D-083), `jobs/` (D-074), `unit/` (label `models` needs Spark model files), `version/`, `smoke/`, `sources/`, `support/` (never in production binaries) |
| `benchmarks/` | Harnesses, built but never run by CTest |
| `tools/` | setup, build, `check` (D-061), `spark-job`, `cross-run`, `refbuild`, gate, archive and reference tools |
| `.devcontainer/` | Digest-pinned reference container (D-012, D-061) |

Per-path detail: docs/workflow-reference.md ("AGENTS.md detail"). Update this
table as new top-level scaffolding lands.

## Doc map — pull what the task needs

Always read [docs/workflow.md](docs/workflow.md) (short core): the build →
review → commit loop, the heavy path, the ground rules in brief.

| Doc | Read when the task needs |
| --- | --- |
| [workflow-reference.md](docs/workflow-reference.md) | When you run jobs: full ground rules, check cadence, cleanup, refbuilds, spark-job and long runs, model tests |
| [plan.md](docs/plan.md) | What to work on: milestone scope, exit criteria, open items (M0–M3.6 are frozen summaries) |
| [m35-schedule.md](docs/m35-schedule.md) | M3.5's lanes and conflict groups (historical) |
| [m0](docs/m0-record.md), [m1](docs/m1-record.md), [m2](docs/m2-record.md), [m3](docs/m3-record.md), [m36](docs/m36-record.md), [m35](docs/m35-record.md), [m37](docs/m37-record.md), [m38](docs/m38-record.md), [m39](docs/m39-record.md), [m310](docs/m310-record.md), [m5](docs/m5-record.md), [m6](docs/m6-record.md), [m311](docs/m311-record.md), [pre-m4](docs/prem4-record.md), [m4](docs/m4-record.md), [m41](docs/m41-record.md) records | Frozen milestone history: outcomes, evidence, exceptions, retained scope |
| [vision.md](docs/vision.md) | Why, for whom, success criteria, non-goals |
| [features.md](docs/features.md) | Feature matrix and open questions |
| [architecture.md](docs/architecture.md) | Processes, layers, request path, residency, providers, pager invariants |
| [environment.md](docs/environment.md) | Hosts, links, NAS, certificates, M0 platform numbers |
| [decisions.md](docs/decisions.md) | D-NNN; scan headings, read only what you touch |
| [rough-edges.md](docs/rough-edges.md) | RE-NNN; grep before adding or debugging weirdness |
| [upstream/](docs/upstream/README.md) | What to send each upstream project |
| [async-model.md](docs/async-model.md) | Task/completion design (D-048) |
| [runtime-serving.md](docs/runtime-serving.md) | Serving (D-096): config, swap, turns, reclaim order, chat route (D-097) |
| [state-block-sharing.md](docs/state-block-sharing.md) | How branches share state: extent aliasing (D-146), measurements, R3 design |
| [engine-components.md](docs/engine-components.md) | Components, graph IR, format layer, importer, partitioning, migration gate |
| [engine.md](docs/engine.md) | Runner skeleton; adding a model family |
| [artifact-format.md](docs/artifact-format.md) | Artifact format (D-056) |
| [model-archive.md](docs/model-archive.md) | NAS archive (D-114): downloading, catalog, staging |
| [model-support.md](docs/model-support.md) | Support matrix: pins, artifacts, modes, evidence, status |
| [portability.md](docs/portability.md) | Other GPUs/OSes, boundary check, primitive fallback |
| [optimization-inventory.md](docs/optimization-inventory.md) | Measured techniques and limits; read before a kernel experiment |
| [tokenizer.md](docs/tokenizer.md), [tool-calls.md](docs/tool-calls.md) | Tokenizer, renderers, sampling; tool calls |
| [client-api-baseline.md](docs/client-api-baseline.md) | M5 API contract and client assessments |
| [deepinfer](docs/deepinfer-assessment.md), [flare](docs/flare-assessment.md), [flashstates](docs/flashstates-assessment.md), [foundry-local](docs/foundry-local-assessment.md), [humming](docs/humming-assessment.md), [hyperkernel](docs/hyperkernel-assessment.md), [litert](docs/litert-assessment.md), [locals](docs/locals-assessment.md), [tensorfold](docs/tensorfold-assessment.md) | Engine and kernel-source assessments |
| [xgrammar](docs/xgrammar-audit.md), [tilekernels](docs/tilekernels-audit.md) audits, [licensing.md](docs/licensing.md) | License and source audits |
| [ideation.md](docs/ideation.md) | Original reasoning; read one section |

## Rules for all agents

1. **Log decisions sparingly:** only choices expensive to reverse or easy to
   undo silently (constraints, formats, layouts, public interfaces, pins); a
   few per milestone.
2. **Log findings that cost you** in rough-edges.md (a quirk that burned time
   and will bite again); a third-party one also updates its docs/upstream/ entry.
3. **Measure what a decision hangs on** on the real target or a current
   source; never present an estimate as a measurement; otherwise ship it and
   see. Performance qualification requires `>= 1.000×` on prefill and decode
   separately against the fastest applicable reference in repeated interleaved
   (ABBA) runs with recorded uncertainty (D-142; standard predeclared 1% parity
   bound `--equiv-bound 0.01` for `n >= 3` with `ci_high >= 1.000` and 95%
   one-sided lower bound `>= 0.990×`, owner 2026-11-26; no offsetting, serving
   approval tracked separately from performance qualification; `tools/parity_gate.py`).
   `>= 1.000×` is the qualification floor, not the optimization target: push
   shared kernels toward hardware-roofline limits and fix all clear
   hardware-headroom bottlenecks from a profile in one sweep rather than
   targeting bare break-even (owner, 2026-11-29; M3.7).
   Iterate with targeted kernel/operator measurements on the pipeline part
   being worked on before running full end-to-end comparisons (D-142).
   Quick sanity checks stay cheap (D-085's 10-minute rule). Bounds are your
   judgment from measured baselines, written down before the run (D-079). Only
   license/provenance permissions, pushes, load-bearing changes and isolated
   unavoidable llmpalooza-overhead exceptions go to the owner. nsys only to
   chase a counter gap; TensorFold re-pinned only at a milestone's entry and
   exit.
4. **Fix the docs the change makes wrong** in the same unit of work.
5. **The main agent may commit locally; pushing requires user review and
   authorization** (D-075, owner amendment 2026-12-20). The main agent may
   commit completed, checked work locally on the current branch without a
   separate commit request (both plan tasks and ad hoc user-requested changes),
   as one squashed commit per task (only pre-registrations apart), saying what
   it contains; plan-task reports end with a title `[M<n>] <what landed>`
   (under ~72 chars). Subagents and reviewers never commit; no agent pushes,
   tags, amends or rewrites history — the human review check is at push time.
   Heavy-path changes get one adversarial review that tries
   to break them; another only when a fix changes real logic; the orchestrator
   may check a small fix itself (owner, 2026-10-26).
6. **C++23:** Clang-first; narrow CUDA TUs that leak no heavy containers;
   typed byte counts, spans, `std::expected`, bounded queues, move-only owners;
   `-fno-exceptions` (D-066); completion-aware GPU/I/O lifetime (a destructor
   is not proof work finished); lint pins D-059.
7. **Keep this file lean;** detail goes in `docs/` behind the doc map.
8. **Scratch stays out of the tree** (session scratchpad; delete throw-away
   diagnostics). Aggregate results and provenance in Git; raw logs, traces and
   telemetry never. Each slice cleans up on every host the day it merges or is
   abandoned (worktrees, Spark copies, raw outputs, job records, slice-only
   stores; owner, 2026-11-05), then `sudo fstrim -v /` on each Spark; keep
   only what current or later work uses (docs/workflow-reference.md), and never
   delete owner-pinned staged models (`.llmp-keep`) or `~/shared-models/`. No
   archive; unused checkpoints go to the NAS; a worktree with unmerged work is
   listed for the owner, never dropped.
9. **Hosts: the Sparks first, the workstation as overflow (owner,
   2026-11-17).** Goal: all three machines busy on project work at all times,
   non-timing work stacked as heavily as each machine supports, and exclusive
   time spent only on the timed measurement (no builds, staging or setup in it).
   Work goes to whichever host can start it soonest; an idle Spark wins.
   Work that needs no Spark (GB10, its memory, or sparkDash) may run on the
   workstation or `wsl` (RTX 4080 SUPER, sm_89, 16 GB; docs/environment.md)
   whenever they can run it (owner, 2026-12-16): `native`, `cpu` and `cross`
   builds, CPU and qemu tests, every GPU test their GPUs can run, lint, tool
   tests; on the workstation under `hostlock shared`, which yields to
   measurements, one build at a time (no memory admission there) with at
   most 8 compile processes (`CMAKE_BUILD_PARALLEL_LEVEL=8`,
   `-DLLMP_CUDA_THREADS=1`; RE-095, owner 2026-12-17 at 6, raised to 8 on
   2026-12-23 after `-gline-tables-only` and monolithic `.cu` splits). GB10,
   large staged models, GB10 timing and each slice's final checks (rule 10)
   stay on the Sparks, via `~/.local/bin/spark-job`:
   - `--gpu` (exclusive) only for timing (speed gates, benchmarks, profiles)
     and the `models` tests whose model needs more than 80 GB (label
     `models-large`; owner, 2026-11-17); the other `models` tests run as
     `--gpu-functional --mem <measured peak>`, grouped by model; it drops the page cache first (`--keep-cache` opts out; owner,
     2026-11-15). All other GPU work, quality gates and dumps included, is
     `--gpu-functional --mem <measured peak>`; builds and tests `--shared`, as
     many as memory and spark-job's CPU budget admit (SchedFill); never a build
     beside timing; size `--mem` from `spark-job report` peaks (spark-job
     defaults it from the recorded peak). Timing windows (owner, 2026-11-21):
     a slice folds all its timing arms into one `--gpu` job; spark-job runs
     queued exclusive jobs back to back so a host drains rarely; at most 2
     queued jobs per slice per host.
   - Workstation work runs under `hostlock shared --label "llmp: <what>"`,
     waiting its turn. When both Sparks are timing-bound, compile-only checks
     may run there (owner, 2026-11-12); the `cross` preset builds here and
     runs on a Spark via `tools/cross-run` (owner, 2026-11-13).
   - Fail fast (probe first, last failures first, `--stop-on-fail`). No
     `nohup`, no log-marker or `pgrep` polling. Every job has a timeout: 600 s
     default, longer when splitting would repeat a load or long prefill, or the
     work is indivisible (owner, 2026-11-05).
   - Sync with `rsync -rlpc --exclude=/build --exclude=/.env --exclude=/.git`
     (the token never leaves the workstation; a worktree's `.git` link file
     breaks configure on the copy); never copy a build directory between paths; job
     steps call `~/.local/bin/mise`. Kill only your own jobs (the orchestrator
     may kill superseded ones); sudo only for `fstrim`.
   Procedure: docs/workflow-reference.md ("Long runs on the Sparks"); hosts:
   docs/environment.md.
10. **Checks once per slice, narrow, on both Sparks** (owner, 2026-10-21,
    2026-10-26, 2026-11-04, 2026-11-21). Iterate on touched targets, targeted
    tests and touched areas' model tests; land after the touched `gpu`/`models`
    tests pass on the merged tree. The shared `-LE 'models|timing'` set runs
    once a slice, on the merged tree, only when the change reaches shared code
    (components, planner, kernels, runtime, importer); otherwise at
    checkpoints, never twice a slice.
    Re-import only changed artifacts; CPU-only tests run `--shared`. The full
    shared set runs every 3–5 slices or a wave's end; the all-models sweep and
    `cpu` build at closeout. Never hand off broken, read every `Skipped` with
    `-V` (RE-053), say which checks ran where. A failing case is fixed even
    when it predates the change (owner, 2026-12-15): fix its cause, or the
    test if the test is wrong; "also fails on HEAD" is a finding, not an
    outcome. Detail:
    docs/workflow-reference.md ("Check cadence", "Focused optimization checks").
11. **Product behaviour agents must not undo** (owner directions; full text
    with examples: docs/workflow-reference.md, "AGENTS.md detail"):
    - *Correctness over expedience; never fabricate or substitute surrogate
      behaviour (owner, 2026-11-02; proposed as D-128).* Make the code meet the
      claims rather than downgrading them; what cannot perform the real model
      computation refuses honestly (`400` / `Rule::kUnsupported`), never
      returns synthetic output (e.g. `tanh` of logits as PCM or `mdat` bytes,
      EOS tokens as encoder embeddings, MLP stand-ins, invented tensor names).
      Never mark a plan item `[x]` or a model served or qualified without an
      executed comparison against an independent reference on real weights, or
      a recorded speed measurement against the named comparator; same-author
      FP64 formulas on synthetic fixtures do not count. Never loosen bounds or
      disguise constants to evade `llmp_boundaries.py` or a test. Reviewers
      verify against code, archived checkpoints, upstream sources and real job
      logs, never a builder's summary.
    - *Every quant of every supported model runs and is competitively fast;
      there is no "served checkpoint".* Generalize a win across the
      architecture's formats and shapes, measure on several checkpoints, report
      by format (EXL3 and NVFP4 matter as much as GGUF). "Not served" is
      never an outcome (owner, 2026-11-16): a model or format that misses its
      gate stays an open plan item with its numbers and is scheduled until it
      is served.
    - *Every model batches concurrent requests;* a FIFO queue is not an
      implementation; batching lives in the shared skeleton, measured at
      C1/C2/C4 against the comparator.
    - *Memory pressure frees by measured restore cost per byte, cheapest
      first:* inactive weights, then persistable state (spilled), then graphs;
      measured costs override; LRU within a kind; no count caps on plan/graph
      caches; spill kept 7 days (`[memory] retention_hours`, owner 2026-10-20;
      D-055, runtime-serving.md).
    - *Limits come from real resources only* (RAM, disk, descriptors, context,
      format bounds): no time or abuse caps; long work stays cancellable,
      genuine hangs recover; defaults permissive (D-102).
    - *Throughput beats cancel latency and cadence:* size chunks for the fastest
      measured option within memory; with several streams finish all work
      soonest, not fair time-sharing; cancel between chunks. A starvation bound
      (judgment default 60 s of unit time) reorders so no client times out,
      never refuses or cancels (owner, 2026-10-20; D-102). Keep whole-request
      wall throughput as a cross-check so work pushed outside a phase window is
      still caught, never to offset a slower prefill or decode phase (D-142).
    - *Speed over bit-exactness, at the same quality.* Defaults may change bits
      but not quality; quality-for-speed trades (quantized KV or attention,
      approximate sampling, lossy transcodes, FP8 image linears) are per-alias
      modes, off by default (D-108, D-085). No v0 or retired-runner
      compatibility is owed (owner, 2026-10-15).
    - *Performance qualification requires `>= 1.000×` per phase; a speed-only
      feature must win where it runs (owner, 2026-11-15, 2026-11-23; D-142).*
      Performance qualification requires `>= 1.000×` on prefill and decode
      separately against the fastest applicable reference (no offsetting,
      interleaved ABBA runs; serving approval tracked separately from
      performance qualification). `>= 1.000×` is the floor we never stop below,
      not the target — optimize shared kernels for hardware-roofline speed (M3.7),
      fixing all clear profile bottlenecks in one pass rather than aiming for
      break-even (owner, 2026-11-29). A speed-only feature (speculation, fast path,
      fusion) runs only where it is at least 1.05x the better baseline (or a
      smaller gain shown by at least 3 runs per arm with non-overlapping
      ranges); elsewhere its policy picks the baseline; running anywhere slower
      is a failed gate. Bound a fast path or fusion only by real architectural
      or measured crossover limits (tile/warp width, SMEM/register/L2 capacity,
      or a measured point where another kernel wins) — never artificially cap it
      at the highest concurrency, size, or subset of shapes/models that happened
      to be tested. A general improvement should default to enabled across its
      valid architectural domain; if an untested shape or model regresses,
      investigate and fix the root cause (or bound by the real crossover) rather
      than allowlisting only tested cases (owner, 2026-11-28). Paper cuts count (owner, 2026-11-16): by judgement, a
      change whose own part (operator, stage) measures at least 1.05x faster
      may land with a smaller end-to-end gain if no end-to-end cell regresses;
      record both. The policy is generic and driven by measured costs first:
      make the shared pipeline as good as it can be, then a family or model
      override may take the last few percent, kept separate as an override on
      top, measured like any other cell, never the first thing reached for
      (owner, 2026-11-15).
    - *Gates measure quality, not agreement (owner, 2026-11-05; D-151,
      2026-12-19).* Compare with an independent truth (upstream code, exact
      FP32/BF16, a same-format reference) within its own measured variance on
      the axis tested (thresholds apply to excess error beyond the reference's
      spread interval via `tests/support/reference_spread.h`, D-151); never
      demand equality to our solo or unbatched output or to one engine's
      arithmetic; where the reference cannot exercise the axis, measure against
      truth. Exact checks only for invariants (no cross-request leak,
      reproducible at a fixed composition). Closer to truth than the reference
      passes (owner, 2026-11-13). Before refusing on a failed gate, re-gate on
      quality if it measured agreement.
    - *The importer is permissive and trusts the environment.* Accept whatever
      can be described correctly; refuse only the ambiguous, inconsistent,
      unknown-encoding or unsafe; keep content bounds and fuzzing (D-009,
      D-109). No ownership, permission, FUSE or inode trust walks; created files
      are 0600/0700, looser modes warned about, not refused (D-073, D-105).
    - *Platform-specific work happens at import* (owner, 2026-10-15): lossless
      relayouts a fast kernel needs, chosen by tensor role and encoding (never
      architecture), recorded as layouts (D-108, D-113), decodable by the CPU
      references; never at load time.
12. **License tags follow provenance** (owner, 2026-10-10): a port or
    reformat of upstream code carries its tag beside Apache-2.0 (`MIT AND
    Apache-2.0` plus the upstream copyright line); independent code matching
    the same results is Apache-2.0 alone. Weight licenses never block (D-087).
13. **Orchestrating agents.** Give every builder and reviewer these rules and
    host limits; merges and merge checks stay with the main agent; keep the
    pipeline full (parallel small slices, review beside gates, fillers).
    *Token economy (owner, 2026-11-13):* the frontier model only for
    heavy-path builders (kernels, lowering, graphs, paging, numerics),
    adversarial reviews and debugging; a worker model for ordinary slices, the
    cheapest models for mechanical work (each harness maps these tiers to its
    own models, e.g. CLAUDE.md). Effort on every agent: low mechanical, medium
    otherwise (frontier included), high only after medium failed. Read logs and
    diffs by `tail`/`grep` or a worker subagent; from 60% context look for a
    clean hand-back point, hand back by 70% at the latest (owner, 2026-11-15),
    with a state list; decide quality questions under rule 11; hand-backs under ~60
    lines. *Parity gaps are debugging (owner, 2026-11-16):* we have the
    references' source and binaries, so diff per op and per kernel against
    what the reference actually runs; when a gap resists, escalate to the
    strongest available frontier agent at high effort, or pause with the set of stuck gaps for the owner to
    hand to other model families. Detail: docs/workflow-reference.md ("Keeping the pipeline full");
    M3.6's specifics: docs/engine-components.md ("Migration and its gate").
14. **Models are downloaded once, into the NAS archive** (D-114,
    `/mnt/llm/checkpoints`; docs/model-archive.md "Downloader quickstart").
    Check first (`mise run archive:catalog -- show <word>`, `mise run archive
    -- --dry-run <org/repo>`); download a pinned `<org/repo>@<rev>` with `mise
    run archive` under `hostlock shared` (rerun to resume). `HF_TOKEN` (ignored
    `/.env`, exported by mise) is never printed, logged, committed or passed as
    an argument. Stage with `mise run stage` on `spark`, then `--peer` to
    `spark-b` over the direct link; never a second download. An artifact is
    self-contained (owner, 2026-11-16): import carries everything serving
    needs (tokenizer, templates, processor and media configs, auxiliary
    files), so the source checkpoint can be archived or deleted afterwards;
    staged checkpoints stay only while an import or reference run needs them,
    unless pinned with `.llmp-keep` (`stage-model --keep` / `--shared-link`,
    which also exposes zero-copy hardlinks under `~/shared-models/`).
    Staging is its own `spark-job --shared` job before the GPU job, never a
    step inside a `--gpu` job (owner, 2026-11-16). One copy per model/quant
    per machine (owner, 2026-11-17): slices import into the shared store and
    reference engines read the staged checkpoint, never slice-private stores
    or checkpoint copies; a new import replaces the old one (keep both only
    while an import A/B needs them). Each staged checkpoint is kept on one
    Spark; the other gets a temporary peer copy over the direct link and
    releases it (`stage --release`), unless pinned with `--keep`. Models are
    not kept pinned on the Sparks (owner, 2026-12-16): a `models` test skips
    when its artifact or staged checkpoint is absent, and check runs report
    which cases were skipped for that reason.

## Current status

**M0–M3, M3.6, M3.5, M3.7–M3.10, and M5 are done; M6 (single-node concurrency,
partial retention & switching) is next, followed by M3.11 (single-node CLI beta
release) ahead of M4 (D-144).**

**M5 closed 2026-12-12** (`26918d1f`; [record](docs/m5-record.md)):
productized `llmp-verify`, D-064 local management API (curl-free in
`llmp-runtime`) & `llmp install`, D-065 OpenSSL 3.5.10 LTS SNI TLS & cert
automation, D-050 suballocator/capacity-loss hardening, compact startup
model-index registration, the full single-node front door (Chat Completions,
stateless Responses, Messages + `count_tokens`, Gemini `v1beta`, FIM, read-only
Ollama discovery, signed protocol reasoning, real-GPU exception-free `xgrammar`
constrained output), unmodified Claude Code `2.1.341` and Codex CLI `0.177.1`
acceptance, 4-host verification (`spark` `6,143/6,143`, workstation `cpu`
`5,071/5,071`, `wsl` `sm_89` `365/365`, `spark-b` fixtures/live HTTP), and
D-055 capacity pinning ([retention-policy.md](docs/retention-policy.md#bounds-and-defaults)).

**Next ([plan.md](docs/plan.md)):**
- **M6 (Single-node concurrency, partial retention & switching):** multi-model
  concurrent execution (lifting single-resident/shared-workspace limits),
  A→B→A with partial eviction and bounded spill/restore, switching policies,
  `x-claude-code-context-compacted` release, D-055 spill write budget pinning,
  `/healthz`, `/readyz`, and vLLM-compatible + `llmp_` Prometheus `/metrics`.
- **M3.11 (Single-node CLI beta release):** beta-quality single-node CLI
  release (`0.x-beta`) on Debian/Ubuntu Linux (DGX Spark `arm64` primary,
  `amd64` discrete NVIDIA secondary) with `llmp init`/`config`/`model`/`service`/
  `chat`/`bench`/`top`, Tailscale bind/TLS ergonomics, and a signed `apt`
  repository.
- **M4 (Two-Spark fast swap):** sharded execution across both Sparks
  ([references](docs/m4-references.md) re-pinned at entry), followed by M6a–M10.
