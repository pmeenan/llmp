<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Development workflow: reference

The long sections of [workflow.md](workflow.md) (the short core every builder
reads: the loop, the heavy path and the ground rules in brief). Nothing here
changed meaning when it moved; the sections keep their original text.

## Agent coordination and escalation

Keep one builder responsible for its complete isolated worktree; the orchestrator
assigns ownership and resolves cross-worktree overlap at integration. Submit a
coherent buildable checkpoint, run its native build and focused regressions, then
open whole-change review. Review fixes target the changed delta and affected
invariants; reopen broader review when architecture, ownership or numerical
contracts change. Every slice still receives its required independent whole
review, adversarial challenge where required, and final checks on integrated
source.

Executors follow bounded, host-locked recipes with explicit stop conditions and
retain compact evidence plus full machine-readable receipts. Ask the orchestrator
promptly about unclear contracts or ownership, consequential architectural
uncertainty, or investigations repeating without new evidence; include the exact
question, compact evidence, attempts and recommendation, and continue independent
work. Mechanical executors send nonmechanical failures to the assigned builder or
debugger and notify the orchestrator instead of speculative repairs or blind
retries. This adds no arbitrary token/time quota or user-permission step.

The builder normally runs its own bounded build and focused-check loop, including
source verification and guarded synchronization to its assigned Spark. Use a
separate executor when it saves substantial work, such as an independent measurement
queue or a long check set; do not split each routine repair into builder/executor
handoffs. Neither path needs an orchestrator acknowledgment for an in-scope repair.
The orchestrator owns architectural decisions, independent review, integration and
commits. Preserve host/source ownership, job locking and the required final checks.

### Keeping the pipeline full (owner, 2026-11-12)

Cycle time is dominated by builds, model tests and gates, so overlap them:

- **Several slices at once.** Keep three or four builders active, each in its
  own worktree, with at most one exclusive-timing slice per Spark; place
  timing-heavy work on one Spark and builds and functional runs on the other.
  The current M3.5 schedule (lanes, dependencies, conflict groups, fillers)
  is [m35-schedule.md](m35-schedule.md).
- **Small slices.** One measurable change per slice, so a builder finishes
  within its context and a restart does not re-derive state.
- **Review beside gates.** Start the adversarial review on the code as soon as
  it is stable, while its speed and quality gates run, rather than after them.
- **Mechanical runs go to cheaper executors.** Gate, harness and rerun queues
  go to a smaller model so the builder keeps working on the next fix.
- **Fillers, not idling.** When a slice waits on a gate, a release or the
  owner, start a small CPU-only or short functional task from the schedule's
  filler pool; never wait idle on a non-blocking question.
- **One waiting exclusive ticket per builder per host.** Queue the next gate
  block (or exclusive models job) only when the previous one starts, so
  `--shared` builds and other builders' work interleave instead of waiting
  hours behind a pre-queued batch (seen 2026-11-12: eight queued blocks on
  spark held every build for 50 min). Blocks that must run back to back go in
  one job's `--steps`. `spark-job start` enforces it: a second waiting `--gpu`
  or `--gpu-functional` job of one owner on a host is refused (rc 4). The
  owner is `--owner`, else `$LLMP_JOB_OWNER`, else the full `-C` path; a
  plain `ssh HOST 'cd DIR && spark-job start ...'` has none and is not
  limited, and `LLMP_JOB_OWNER` set on the workstation does not cross ssh,
  so pass `--owner NAME` or `-C DIR` inside the remote command.
- **Batch integration.** Land slices on their targeted checks; run the full
  shared set at integration checkpoints every 3–5 slices (rule 10).

## Ground rules

- **Local commits allowed; pushing requires human review** (D-075, owner
  amendment 2026-12-20): the main agent may commit reviewed, checked work
  locally on the current branch without waiting for a separate commit request
  (both plan tasks and ad hoc user-requested changes). Only the main agent
  commits; subagents never commit, and no agent pushes, tags, amends or
  rewrites history — the human review gate is at push time.
- **One commit per completed task.** A plan task stays on its worktree
  through build, review, challenge, fixes, checks and docs, then lands as
  one commit. Separate commits are only for pre-registrations that a
  protocol (D-079) needs fixed before the run it governs. *Owner answer,
  2026-10-08 (M3.6):* each big plan item is split into sub-tasks in
  [plan.md](plan.md), and each reviewed sub-task lands as one squashed
  commit; main always builds and passes.
- **Sparks first, the workstation as overflow (owner, 2026-11-17; was "stays
  quiet"): an idle Spark wins; the workstation is available, never preferred.**
  Since 2026-12-16 (owner) anything that needs no Spark (GB10, its memory,
  or sparkDash) may run on the workstation or `wsl` (RTX 4080 SUPER, sm_89)
  whenever they can run it, rather than waiting in a Spark queue; workstation
  builds stay one at a time (2026-12-01 OOM) with at most 8 compile processes
  (RE-095; owner, 2026-12-17 at 6, raised to 8 on 2026-12-23 after
  `-gline-tables-only` and monolithic `.cu` splits), since nvcc's default
  `--threads 0` fans each
  unit out to every core and multiplies with `-j`. `tools/build` (`mise run
  build`/`test`) applies this on x86-64 hosts (the workstation and `wsl`):
  `--parallel 8`, local CTest at 8, `LLMP_CUDA_THREADS=1` in a CUDA build
  directory (set once; an existing directory's old default 0 is replaced once
  and its CUDA objects rebuild) and `TMPDIR=$HOME/llmp-scratch/tmp` if unset.
  `LLMP_BUILD_JOBS=N` overrides both job counts, `CMAKE_BUILD_PARALLEL_LEVEL`
  the build's default, and `cmake -DLLMP_CUDA_THREADS=N build/<preset>` the
  threads. Sparks keep Ninja's default parallelism with `LLMP_CUDA_THREADS=2`
  (applied once per build directory to avoid `22x8` thread oversubscription on
  universal builds while keeping incremental rebuilds fast) and link with the
  SDK's `lld`. Shared remote `ccache` storage is opt-in via
  `LLMP_COMPILER_CACHE_REMOTE` (e.g.
  `file:///mnt/llm/llmp-ccache|layout=subdirs|umask=002` on Sparks;
  periodically trim with `ccache --trim-dir /mnt/llm/llmp-ccache --trim-max-size 50G`,
  and always disabled for `tools/build package`). For fast local iteration,
  use the `native-local` (auto-detected Ampere+ local GPU via `nvidia-smi`) or
  `spark-local` (`sm_121a` only) presets; release packages require GPU-agnostic
  presets (D-143). `RelWithDebInfo` builds use `-gline-tables-only` / `-lineinfo`
  (`-DLLMP_FULL_DEBUG_INFO=ON` restores full DWARF), and all build types enable
  C++23 standard-library PCH (`-DLLMP_PCH=OFF` disables it). A build run with cmake or
  ctest directly sets the limits itself. Heavy local work runs under `hostlock shared`, which yields to the
  owner's latency-sensitive measurements. Light commands need no hold (file edits, version control, rsync/ssh,
  grep, quick scripts, `rm`, clang-format on a handful of changed files).
  Anything that keeps cores busy for more than a moment (builds, test suites,
  linters or formatters over many files, long scripts) runs on whichever host starts it soonest: an idle Spark first, else locally
  under the owner's shared hold (builds of every preset, CPU, qemu and
  every GPU test the RTX 3080 Ti can run), and on a Spark ([below](#long-runs-on-the-sparks))
  when it needs GB10, staged models or timing, or is a slice's final check; where
  `hostlock` is installed: `hostlock shared --label "llmp: <what>" --
  <command>`. A command that waits for a measurement is expected; never run
  it without the hold to avoid the wait, and say in the note that it ran
  there. *Owner, 2026-11-12:* when both Sparks are busy with timing work, a
  builder may also run compile-only checks (configure and build the touched
  targets, header and format tiers) on the workstation under the same hold
  rather than wait for a Spark slot; tests, gates and anything that must
  run on a GB10 still go to a Spark, and the slice's landing check still
  builds natively on a Spark.
  *Owner, 2026-11-13:* a builder may also compile the `cross` preset on the
  workstation under `hostlock shared` (about 12 minutes cold, ccache after) when
  it is free, to keep the Sparks' CPUs for tests and gates, and run the static
  `build/cross/tests/unit/*_test` binaries on a Spark with
  `tools/cross-run --name JOB [--class gpu-functional|shared|gpu] BINARY... [-- GTEST_ARGS]`.
  It rsyncs the tree and binaries, links `build/cross/cublas` to the Spark's
  own copy of the same SDK's cuBLAS (the tests' RUNPATH; without it the system
  cuBLAS loads and the pinned-version check aborts the test in its
  environment's constructor, as the first probe did), and runs under
  spark-job, never `mise run test -- cross --host` (no admission). `cross` is
  the package profile, built without libstdc++ assertions (D-083): the
  landing check still builds `spark-native` on a Spark. Say in the note
  which tests ran cross-built; speed gates compare like with like (both arms
  from the same preset).
- **Judgment calls are the agent's.** Thresholds, bounds, calibrations and
  comparison criteria are derived from measured baselines and fixed in the
  docs before the run they govern, never adjusted after a failure (D-079,
  D-085); they do not wait for the owner. The owner decides license and
  provenance permissions, pushes (D-075) and changes to a load-bearing
  constraint. Perf checks stay coarse (D-085): an idle host, a few repeats,
  "is one more than 10% slower", with memory cost reported by ordinary
  counters and the complete workload fitting the hardware. The owner
  (2026-10-13) permits more memory than the reference when performance or
  quality warrants it; exact accounting and safe admission still apply. nsys passes run only to debug a gap that ordinary
  counters found, never in a slice's checks. TensorFold's pin is refreshed
  at a milestone's entry and exit only (owner, 2026-10-06; see
  [reference comparisons](reference-comparisons.md)).
- **Subagents and models.** An agent that orchestrates others gives each the
  rules in `AGENTS.md` and this file, the host limits above, and a brief
  that states the goal and what is ruled out. It uses a smaller, cheaper
  model for mechanical work (searches and inventories, log and test triage,
  running a measurement harness, recipe-driven reruns and bisects, doc-only
  edits, light review of a small change outside the heavy path) and the
  strongest model for new design, every heavy-path review and challenge, and
  debugging a mismatch or regression. Merges and merge checks stay with the
  orchestrating agent; builders get a worktree and a Spark copy of their own.
- **Focused optimization checks.** During M3's kernel optimization run,
  use operand/model correctness and matched performance A/Bs. Do not rerun
  the full swap-performance table for arithmetic-only changes. Rerun the
  affected swap checks when paging, saved state or graph lifetime changes
  require them, and the full table at the milestone gate (owner,
  2026-09-30). A completed table remains evidence for the unchanged swap
  implementation; it is not part of every optimization test set.
  *Owner override, 2026-10-01:* defer unit suites and the routine full-check
  cycle during experimental comparisons until the source of a difference
  is understood and a change is chosen for adoption. Build the needed
  benchmark target and verify the intended inputs, configuration, paid
  work, output and successful completion. Model admission and supervised
  retirement still apply. Check the resulting production implementation
  before landing it; diagnostic experiments do not each require a full
  unit suite.
  *Owner clarification, 2026-10-01:* screen a candidate first with one
  representative shape or prompt and a short bookended A/B. Expand quality,
  state and context controls when the result warrants adoption or leaves a
  decision unresolved. Do not make full ladders, repeated historical archive
  verification or production check cycles prerequisites to this first screen.
  *Owner override, 2026-10-05:* while closing the Gemma performance gaps,
  use focused correctness, lifetime and matched performance checks for reviewed
  optimization commits. Defer the full regression suite until the performance
  changes are settled; do not run it for each incremental optimization.
  *Owner direction, 2026-10-08 (D-107):* M3.6's migration judges each
  family against its current implementation with the matched 1% gate
  ([engine-components.md](engine-components.md#migration-and-its-gate)).
  The 2026-10-05 deferral of the full regression suite carries over to
  the migration's incremental steps; each family's move still passes its
  focused correctness, state and swap controls.
  *Owner direction, 2026-10-13:* accelerate M3.6 by combining nearby,
  independent slices into one main native build and the union of affected
  checks, running each unique check once. Run independent model checks on
  both Sparks in parallel. Group related quality, state and swap controls
  into family closeout batches; reuse evidence for unchanged code and stop
  expanding experiments whose first screen finds no benefit. Avoid repeated
  intermediate check cycles and handoffs. Whole-change review, safe admission,
  positive completion, the migration gates and one commit per completed slice
  still apply.
  *Owner direction, 2026-10-21 (M3.5+):* apply four cycle-time rules to all
  ongoing milestone work:
  1. **Per-slice test scope is narrow:** while iterating and verifying a slice,
     compile only the touched targets (`ninja <target>`), run targeted unit
     tests (`ctest -R <touched>`), then run the shared `-LE 'models|timing'`
     set and **only** the `-L models -R <area>` tests for the area the slice
     touched. Defer the full all-models `models|timing` sweep and the `cpu`
     preset build to milestone closeout unless a slice directly changes cross-family
     model execution or CPU-only portability boundaries.
  2. **Batch independent slices with disjoint file sets:** when adjacent plan
     slices touch disjoint directories (e.g. format decoders vs. components vs.
     tokenizer/chat), implement them in parallel with separate builder subagents,
     run one combined `spark-native` compile/test pass and one review wave, and
     commit each slice cleanly.
  3. **Use both `spark` and `spark-b` in parallel:** do not serialize all
     builds, imports, tests, and model qualifications onto a single Spark while
     the second sits idle. Split independent `ctest` subsets, checkpoint imports,
     and model-family quality/speed screens across `spark` and `spark-b`
     simultaneously, then `rsync` published artifacts over the direct link.
  4. **Re-import only affected artifacts:** when a change affects `spec.json`
     or manifest provenance for specific families or roles, re-import only the
     affected artifacts (never the entire 350+ GB store) and `rsync` the store
     delta between `spark` and `spark-b`.
  *Owner direction, 2026-10-31 (rolling pipeline and builder concurrency):*
  - **Model split:** the orchestrating agent (or a `self` subagent at
    `Model: "inherit"`) owns all investigations, architectural decisions,
    prospective protocols, and whole-change reviews/adversarial challenges;
    implementation builders use `Model: "flash"` in isolated worktrees.
  - **Decouple CPU-heavy slices from Spark GPU slots (3–4 concurrent builders):**
    keep 2 GPU/model-heavy slices progressing across `spark` and `spark-b` while
    1–2 CPU/importer/API/spec slices progress concurrently in additional warm
    worktrees on the workstation (using `hostlock shared` for local builds/tests
    and a brief `spark-job` check at verification).
  - **Rolling pipeline, no barrier waves:** pre-investigate and pre-write the
    next prospective protocols while active builders are running; review,
    verify, commit, and re-dispatch each builder as soon as *it* finishes
    rather than waiting for all builders in a wave.
  - **Incremental target builds during iteration:** builders compile only the
    specific test target they are iterating on (`ninja -C build/native <target>_test`)
    before running the slice's final check set.
- **Don't hand off broken, and never fabricate** (owner, 2026-11-02;
  proposed as D-128).
  Correctness is the key, not expedience, no matter how long the work takes;
  make the code meet the claims rather than downgrading the claims.
  - A route, component, mapping, or feature that cannot run the real model
    computation must refuse honestly (`400` / `Rule::kUnsupported`), never
    imitate or return synthetic/surrogate output (such as `tanh` of LLM
    logits packaged as WAV/MP4, modulo-indexed token logits as decision
    scores, EOS tokens in place of multimodal encoder embeddings, or generic
    MLP stand-ins and invented tensor names for unimplemented architectures).
  - Do not mark a plan item `[x]` or a `docs/model-support.md` row
    "served/qualified" without an executed comparison against an independent
    reference (`llama.cpp`, HF, upstream decoder) on real weights, or a
    recorded speed measurement against the named comparator, as the claim
    requires. Same-author FP64 formulas on synthetic one-layer fixtures test
    internal consistency only and do not qualify a model family.
  - Never loosen a test's numerical bounds or rewrite constants as arithmetic
    products (e.g. `128 * 32` for `4096`) to satisfy a lint or a failing
    test; fix the underlying code, or report the failure plainly.
  - Reviewers and adversarial verifiers must check every claim directly
    against the committed/working code, the actual checkpoint configs and
    headers on `/mnt/llm/checkpoints`, the upstream reference sources, and the
    actual Spark job logs (`~/.local/share/llmp/jobs/` on `spark` and
    `spark-b`), never accepting an implementing agent's summary checklist on
    trust.
  - Checks pass before you end your turn; if they
  don't, say so plainly instead of papering over it. Skipped or disabled
  tests are called out by name, and a CTest summary with `Skipped` lines is
  read with `-V` or `--output-on-failure` before it is believed: a
  parameterized test that skips one parameter and fails another is listed as
  skipped (RE-053).
- **Check cadence (D-084).** Work lands in slices, each checked once on
  its final state. The per-slice set runs on a Spark: `mise run test --
  spark-native --locked` on `spark-b` (full build and every test, GPU
  included; run as a shared and an exclusive job, see
  [Long runs on the Sparks](#long-runs-on-the-sparks)), plus locally the light steps the change touches (clang-format
  on changed files, the REUSE and header checks when files are added, the
  tools/ tests it affects). The workstation tiers (`check`, `check:full`,
  `check:spark`) take 30–60 minutes each, so under D-085 they run only
  before a package ships, to chase a finding, or for a change that needs
  the Linux host, and then only the needed target: x86-64 or CPU-only builds, qemu (`check`'s cross step only builds: workstation qemu cannot
  host the cross tests, which run in `check spark`), the reference container,
  packaging, toolchain or source-lock changes, or sanitizer-only
  behaviour. *Owner direction, 2026-10-09:* the full set (every model
  test included) runs **once per slice, on its final state**, by whoever
  changes the slice's code last. Builders iterate, and review and
  challenge rounds re-verify, with targeted tests, the shared
  `-LE 'models|timing'` set (minutes) and only the model tests of the
  areas the round touched, selected with `-L models -R`:
  tokenizer and chat (`ChatTokens|ChatCorpus|Vocabularies|Nfc|ChatAssets|Agreement`),
  importer and formats (`Import|SpecModels|Exl3Trellis|DecodeProof`),
  Gemma 2/3 engine and serving
  (`Gemma2|Gemma3|GemmaEngine|GemmaNativeV1|ComponentRunnerGpu|ComponentsModels`),
  Gemma 4 and its assistants (`Gemma4|Gemma26|Gemma31|GemmaAssistantV1`),
  Qwen3.8 and DeepSeek (`Qwen38|Dsv4`, DSpark runs under `Dsv4Engine*`),
  the dense decoders (Llama, Qwen2, EXL3:
  `DenseDecoder|Qwen2|Exl3|WeightFilesServing`) and Qwen-Image
  (`ImageGeneration|ImageRequest|ImageSpatial|ImageWholeVae|ImageTimestep`).
  Suite names, not file names: list them with `ctest -N -L models`; see
  [Model tests](#model-tests) for running a single case and splitting the
  set across both Sparks. A round that finds only low-severity
  issues fixes them without another round.
  *Owner direction, 2026-10-26 (verification in batches):* builders and
  review rounds verify with targeted tests (`-R <touched>`) and the model
  tests of the areas they touched, not the full shared set. The full shared
  set and the union of the touched model areas run once, on the merged tree
  just before commit. Finished slices from the two streams are merged
  together and checked by that one run, then land as separate commits.
  Never run two check tiers on one tree at once.
  *Owner direction, 2026-11-04 (checkpoint cadence; supersedes the
  per-commit full shared set above):* a slice lands after its targeted
  tests and the `gpu` and `models` tests of the areas it touched pass on
  the merged tree. The full shared `-LE 'models|timing'` set runs at
  integration checkpoints, every three to five landed slices or at the end
  of a wave, and at milestone closeout; a checkpoint failure is bisected
  across the commits since the last checkpoint and fixed before more land.
  CPU-only tests run as `--shared` jobs; `models` (with DeepSeek or Qwen3.8),
  `timing` tests and measurements take an exclusive `--gpu` job. Slices finishing together land as a pair checked
  by one run over their union. Heavy-path code keeps its one adversarial
  review; test-, docs- and tooling-only slices get a lighter check.
  *Owner override, 2026-09-29:* during the current M3 optimization run,
  keep per-slice checks on the Sparks and defer all x86 workstation checks
  until the implementations are settled at the end. Checked, reviewed
  slices may commit in the meantime; no package ships before the owed checks.
- **Nothing over 10 minutes by default (D-085).** Any command, run,
  session or batch expected to take more than 10 minutes of wall time,
  waits included, runs only when its result is needed now: it decides a
  question in front of us, chases a bug, directly checks what a change
  touches, or precedes something shipping. It is never part of a regular
  cadence, a review round or a milestone gate by default. State its
  expected time and why it is needed before starting it. Run the
  narrowest form, and debug backwards if something surfaces later.
- **Say which checks ran where.** The workstation tiers' native builds and
  CPU tests run on the workstation, including AArch64 CPU tests under
  qemu-user (D-061). The per-slice set, and anything that needs a Spark
  (GPU, VMM, RDMA/NCCL, ARM concurrency, target I/O, performance,
  distributed), runs on `spark` or `spark-b` (see environment.md); when it
  was not run, the note says so rather than implying it passed.
- **Evidence, not adjectives.** A performance or capability claim in a note
  or doc carries the measurement and its provenance (host, driver, toolkit,
  artifact, policy) or is not made.
- **Aggregate experiment results in Git; raw output outside it.** Keep the
  measured latency/throughput tables, sample counts, conditions, limitations,
  conclusions, and enough provenance to interpret or repeat the experiment.
  Reusable harnesses and dependency pins stay in the repository. Validate raw
  samples, histograms, logs, traces, and telemetry in external scratch; do not
  add them to Git or make the checked-in report depend on a raw-result bundle.
  Captured inputs for benchmark replay also stay external; keep their verified
  identities and retrieval/supply instructions with the replay harness.
- **Tests travel with behaviour.** A behaviour change without a test needs a
  stated reason in the handoff note.
- **What to test, where** (owner, 2026-10-26). Unit tests pin a module's
  contract, in that module's test executable, on the fake backend or the
  CPU where they can. Each end-to-end behaviour (serving, a swap, a restart,
  a spill) has one integration test, which does not re-assert what the unit
  tests pin. Input variants of one code path are a table, a parameterized
  test or one helper called per case, not copied bodies. A frozen digest,
  checkpoint pin or reference value lives in one place (`tests/unit/data/`,
  a fixture header) and other tests read it from there. A skip is only an
  environment gate; a one-off diagnostic is a `benchmarks/` harness, not a
  `DISABLED_` test. Before removing or merging a test, show from coverage
  and from its assertions that another test covers it
  ([test audit](experiments/test-audit/README.md) has the coverage build).
- **At most about two streams of work at once** (D-084), each in its own
  worktree and its own copy on a Spark (synced with `rsync -rlpc
  --exclude=.git --exclude=/build --exclude=/.env`). Check `git status` first; if there
  are changes you didn't make, you're iterating on in-flight work, not
  starting fresh.
  When handing a warm Spark build between worktrees or bases, synchronize
  sources before building. The checksum comparison transfers changed bytes,
  and without timestamp preservation those files receive fresh modification
  times so the build sees the changes. Never use `-a` or `-t`: preserving an
  older source timestamp can leave a newer object from the previous tree
  in place even though its contents differ. Never copy a build directory to
  another path either: CMake's cache records absolute paths, so the copy
  builds, or worse half-builds, against the old tree. Warm a copy by
  syncing sources into the tree that holds the build.
- **Scratch files stay out of the tree.**
- **Clean up when a slice merges** (owner, 2026-11-05). When a slice's or
  spike's change lands on main (or the work is abandoned), the orchestrator
  deletes that slice's files on every host the same day, and a subagent's
  handback lists them: its git worktrees and branches, Spark source and
  build copies, raw outputs, dumps, logs and traces under
  `~/.local/share/llmp/m*-<slice>` and `~/scratch`, `/tmp` work trees,
  finished job records, and artifact stores only that slice used. Keep
  what current or later work uses (the list below). Superseded runs are
  deleted as soon as they are superseded, not at the slice's end. Then run
  `sudo fstrim -v /` on each Spark so the SSD reclaims the blocks. A slice
  whose dumps could grow past ~100 GB stores per-token scores or top-k
  rather than full logits where the gate allows, and a harness deletes
  each finished runtime's spill and state directory (`data/`, 4–25 GB a
  start) unless asked to keep it.
- **Clean up when a milestone closes** (owner, 2026-10-07). Once a
  milestone's exit is accepted, sweep for anything the per-slice cleanup
  missed: delete its work files on every host that
  was used (the workstation and both Sparks): raw experiment outputs,
  logs, traces and snapshots under `~/.local/share/llmp`, scratch
  directories (`~/scratch`, `/tmp` work trees, session scratchpads),
  Spark source and build copies, finished git worktrees, and finished job
  records (`spark-job gc`). Raw outputs need no archive; the committed
  aggregates are the record, and reports' paths to deleted outputs stay
  as history. Keep what later work uses: prepared artifacts, pinned
  source checkpoints and references, frozen oracles, captured replay
  inputs, test inputs, the SDK and the other standing stores under
  `~/.local/share/llmp` (`sdk/`, `models/`, `references/`,
  `reference-models/`, `ucd/`, `chat-templates/`), owner-pinned staged
  models (`.llmp-keep` under `~/.local/share/llmp/models/*/*` and zero-copy
  hardlink aliases under `~/shared-models/`), and the next
  milestone's work. When unsure, list the file for the owner. Model
  checkpoints no longer needed locally (and not marked `.llmp-keep`) go to
  the NAS (`/mnt/llm`) rather than being deleted. A worktree with
  uncommitted or unmerged work is
  listed for the owner, or its changes saved as a patch, never silently
  dropped.
- **Notes stay out of the docs.** Handoff and review notes live in the final
  message and the commit, not in the documents they describe. Process detail
  in a design doc costs every future reader and goes stale on commit.
- **Optimize once** (D-107, owner, 2026-10-08; replaces the 2026-10-07
  per-family transfer rule). An optimization lands in the piece of the
  engine it belongs to (a component, a fusion pattern, the format layer,
  the state lifecycle, the wave composer, prefill or decoding-mode
  orchestration, the planner or the pager), never in one model's code, so
  every model that uses that piece gets it. A change that would need
  model-specific execution code is a design question for
  [engine-components.md](engine-components.md), not a shortcut. Its
  evidence covers the models whose execution path it materially changes,
  with focused correctness and a matched comparison; models whose paths are
  unchanged reuse that evidence. The [optimization inventory](optimization-inventory.md)
  keeps the catalog of techniques, measurements and rejected kernels.
  Until a family has moved to the shared engine (M3.6), optimizations
  touch its code only as kernel-level work behind the per-operation
  contract; bug and security fixes are not restricted.
- **Fix the docs the change makes wrong** (status paragraph, plan checkbox,
  affected doc, support matrix) in the same change. Docs that describe
  capability are release artifacts; overclaiming is a defect the reviewer
  flags.
- **Keep the upstream log current.** A change that logs a rough edge in a
  third-party component, or adds or changes a patch under
  `third_party/patches/`, adds or updates that project's
  [upstream](upstream/README.md) entry in the same change.
- **Public surfaces are decisions.** Changing an on-disk format, the
  management API, the CLI, or configuration semantics gets a
  [decisions.md](decisions.md) entry and a version bump per D-062.
- **External pull requests never run locally** (D-061). Agents may read an
  external PR's diff but never check it out, build or test it on the
  workstation or the Sparks; its checks wait for hosted CI.

## Compiler cache and reference builds

Every preset compiles through the SDK's ccache (4.14.3, a pinned tool in
[toolchains/](../toolchains/README.md); D-132). One cache serves every tree
on a host: `~/.cache/llmp/ccache` (under `LLMP_CACHE_HOME` if set), bounded
at 50 GB (`-DLLMP_COMPILER_CACHE_SIZE=`), least recently used entries
evicted past it. A fresh worktree, a second worktree of the same commit or
a commit with a small change compiles only what no tree on the host has
compiled before: on `spark-b` a fresh worktree's full spark-native build
took 52 s warm against 431 s cold
([numbers](experiments/tools3a-build-cache/README.md)). On the workstation
(slice sjtune, 2026-11-21, a second worktree at main's commit, under
`hostlock shared` beside other work): the `cpu` preset took 795 s with
`CCACHE_DISABLE=1` and 139 s warm (97% hits); `native` took 1,386 s warm
(89% hits; the misses are CUDA objects no tree had built, and linking the
static test executables dominates the rest).

What makes a hit safe and path-independent is in
[sdk.cmake](../cmake/toolchains/sdk.cmake). The key covers the compilers'
bytes and the SDK identity. Inherited `CCACHE_*` settings are dropped, and
the compile runs uncached while `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`
or `CCC_OVERRIDE_OPTIONS` is set, because ccache does not hash them. Paths
inside the tree reach the compiler relative to the build directory, and
debug information names that directory `.`. A C++ hit is therefore the
object a cold compile in this tree gives. A CUDA hit differs only in
NVCC's internal-linkage name uniquifier, which NVCC derives from the
absolute source path; executable code is the same. The launcher sets
`CCACHE_NOHASHDIR=1` alongside `-fdebug-compilation-dir=.` so separate worktrees
and build directories share cache entries purely by file content, and narrow
`-DLLMP_CUDA_ARCHITECTURES=...` developer/verification builds default
`LLMP_CUDA_PTX=OFF` (while the universal D-143 default keeps `LLMP_CUDA_PTX=ON`).
Keep a persistent verification directory on each Spark (e.g. `~/src/llmp`) rather
than syncing to a new commit-named path every run so CMake, `build/sources/`, and
unchanged static links stay incremental. A source that compiles
in its own tree's path (`tests/support/golden.cc`) misses, as it should.
Debuggers resolve sources from `build/<preset>` (gdb: run it there, or
`directory build/<preset>`).

`-DLLMP_COMPILER_CACHE=OFF` or `CCACHE_DISABLE=1` builds without the cache;
`CCACHE_RECACHE=1` recompiles and replaces entries. Statistics:
`$(tools/setup-toolchain --print-root)/bin/ccache -d ~/.cache/llmp/ccache -s`.
NVCC's host-compiler script lives at a content-addressed path under
`~/.cache/llmp/toolchain/`, and CMake keeps the path a build directory
first configured with. When the script changes, configure stops and
`mise run build` configures afresh by itself. Deleting
`~/.cache/llmp/toolchain` breaks configured build directories until their
next configure (`mise run build` does one; plain `ninja` does not). A build
directory configured before the cache existed reconfigures by itself,
because its SDK changed. Receipts, versions and `--locked` checks are
unchanged.

**A gate's old arm is a reference build** ([tools/refbuild](../tools/refbuild)).
The tool exports a commit once per host into
`~/.cache/llmp/refbuilds/<digest>/`, named by the first 16 hex digits of
its [source digest](../tools/source_manifest.py) and checked against the
commit. It builds it there with the commit's own `tools/setup` and
`tools/build --locked`, and every later gate on that host reuses it. Name
the old arm by commit and build only what the gate runs
(`--target llmp-runtime`, plus any benchmark executable it needs). Never
copy a build directory, and don't rebuild an old arm in a slice's
worktree:

    tools/refbuild export e8fd6389 --host spark-b      # on the workstation: Spark copies have no Git
    ssh spark-b 'cd ~/src/llmp-wt/X && ~/.local/bin/spark-job start --shared --name refbuild-e8fd6389 \
        --timeout 1800 -- ~/.local/bin/mise exec -- python3 tools/refbuild build e8fd6389 --target llmp-runtime'
    old=$(ssh spark-b 'cd ~/src/llmp-wt/X && ~/.local/bin/mise exec -- python3 tools/refbuild path e8fd6389')
    # speed_gate.py plan ... --old "$old/src/runtime/llmp-runtime" ...

On the workstation, `mise run refbuild -- build REV --target llmp-runtime`
exports and builds in one step. The build steps take
`hostlock shared --label "llmp: refbuild <rev>"` by themselves when
`hostlock` is installed; on a Spark the `spark-job` above is the lock.
`build` prints the build directory as its last line and returns at once
when that directory exists; `--target` adds targets to it.

Retention is bounded. `gc` runs after every `build`. It deletes each entry
that is neither among the three most recently used nor used in the last 14
days, then the least recently used until the store holds at most 150 GB.
It never deletes an entry a build holds. A whole spark-native preset takes
about 55 GB; `--target llmp-runtime` takes about 3 GB. Run `refbuild gc`
with `--keep N`, `--max-age-days D` or `--max-total-gb G` to tighten it.

An old commit's `tools/setup` may provision its own SDK under
`~/.local/share/llmp/sdk/`. The entry records whether its build created
one, and `refbuild gc --sdks` also deletes the SDKs created by deleted
entries' builds that no remaining entry uses. Commits from before tools3a
build without the compiler cache, so their first reference build is a full
one; later ones hit the cache.

## Test and benchmark link size

Every test and benchmark executable links the product statically (D-060), so
a spark-native tree is large and each build relinks 387 of them. Since D-139
they link without debug sections by default (`LLMP_TEST_LINK_DEBUG=strip`);
symbols stay, and the objects keep their DWARF. To debug one test, relink it
with `cmake -DLLMP_TEST_LINK_DEBUG=compress build/<preset>` (or `full`) and
`ninja tests/unit/<name>`. Product binaries and the `cross` package are not
affected. cuBLAS exists once per host (`lib/llmp` and `cublas/` are hard links).
Numbers: [D-139](decisions.md). One worktree's tree is still tens of GB, so keep
the number of live spark-native trees per Spark low and delete a slice's `build/`
when it merges.

## Long runs on the Sparks

Every Spark build, test, lint or measurement job runs through the installed
`~/.local/bin/spark-job start` with `--gpu` (exclusive), `--gpu-functional
[--mem SIZE]` or `--shared`, then is waited on with the same installed tool. Detached runs longer than
a minute also use it. Use the installed
supervisor, not a source tree's `tools/spark-job`. Its supervisor records
how every job ended (exit code, signal, timeout, kill) and `status` reports
a supervisor that died without a record as `lost`, so a crash ends a wait
instead of hanging it. No `nohup bash q.sh &`, and no loops that wait for a
marker line in a log or for a process name to disappear: a crashed step
never writes the marker.

    ssh spark-b 'cd ~/src/X && ~/.local/bin/spark-job start --gpu --name ctx-part1 --timeout 600 --steps rungs-part1.txt'
    ssh spark-b '~/.local/bin/spark-job wait ctx-part1'    # as a background task

A job's shell has no login `PATH`, so its steps call `~/.local/bin/mise` by
that path (`~/.local/bin/mise run test -- spark-native --locked -- -LE
'models|timing'`). Download a checkpoint once, on `spark`, and copy it to
`spark-b` over the direct QSFP link
([environment.md](environment.md#jumbo-frames-on-the-direct-link-2026-09-28)),
not a second time from the internet.

- **Staging sources** (owner, 2026-11-16). A reference-engine run or import
  that needs a checkpoint stages it from the NAS as its own `spark-job
  --shared` job queued before the GPU job, never a step inside a `--gpu`
  job (a big copy must not hold the GPU lock); harnesses check with
  `tools/require-staged`, which prints the staged directory or the command
  to stage it ([model-archive.md](model-archive.md#sources-stay-on-the-nas)).
  **One copy per checkpoint** (owner, 2026-11-17): a checkpoint is staged
  permanently on one Spark; a job on the other runs the same `mise run stage --
  ORG/REPO@COMMIT` job, which pulls a temporary copy from the peer over the
  direct link (not the 118 MB/s NAS) and marks it, and the job's last step is
  `mise run stage -- ORG/REPO@COMMIT --release` (a stale one is swept after
  48 h).
- **Dropping the page cache** (owner, 2026-11-15; RE-057). A filled page
  cache on the GB10's unified memory stalls plan lowering and CUDA graph
  instantiation by seconds and halves decode in a timing run's first cells,
  so an admitted `--gpu` job drops it, in the supervisor, before its first
  step (never for `--shared` or `--gpu-functional`, which may run beside
  others). It runs `sudo -n /usr/local/sbin/llmp-drop-caches`
  ([`tools/llmp-drop-caches`](../tools/llmp-drop-caches): `sync`, then
  `1` to `/proc/sys/vm/drop_caches`, no arguments). Without that helper, or
  if `sudo -n` refuses, it falls back to `POSIX_FADV_DONTNEED` on each
  regular file under the job's `build/` and `~/.local/share/llmp` (never
  opening FIFOs, sockets or devices). The job log's first lines say which
  ran, with MemFree and Cached before and after. `start --gpu --keep-cache`
  skips the drop for a deliberately warm-cache measurement. The owner
  installs the helper once per Spark (the sudoers line is in the helper's
  header):

      sudo install -m 0755 -o root -g root tools/llmp-drop-caches /usr/local/sbin/llmp-drop-caches
      echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/llmp-drop-caches" | sudo tee /etc/sudoers.d/llmp-drop-caches >/dev/null
      sudo chmod 0440 /etc/sudoers.d/llmp-drop-caches && sudo visudo -cf /etc/sudoers.d/llmp-drop-caches
- **Pick the job's class.** Performance tests never overlap builds, but
  functional tests may (owner, 2026-10-09); model tests need memory, not
  a quiet host (owner, 2026-11-12):
  - `--gpu` (exclusive): measurements and speed or gate runs, nsys and
    other profiles, tests labelled `timing` (they bound wall-clock or CPU
    time: lags in milliseconds, cores busy), and anything else whose
    result depends on having the host to itself. An exclusive job runs
    alone.
  - `--gpu-functional [--mem SIZE]`: functional GPU work whose result does
    not depend on timing and whose peak memory was measured below SIZE
    (without `--mem`, the recorded peak; see "Reservations from recorded
    peaks" below).
    `models` groups above 80 GiB (label `models-large`: DeepSeek, Qwen3.8,
    and any group not yet measured) stay `--gpu`; the other groups are
    `--gpu-functional` with their measured peak ([Model tests](#model-tests)). SIZE is the job's peak memory
    (CPU and GPU: one budget), such as `--mem 100G`. It never runs beside
    an exclusive job; it runs beside shared jobs and other functional
    jobs while its memory fits: with `reserved` the declared memory of
    the admitted shared and functional jobs (a shared job without `--mem`
    reserves 16G) and `used` MemTotal less MemAvailable,
    `max(reserved, used) + SIZE + 8G headroom <= MemTotal`. The larger
    term counts because a job just admitted has not allocated yet, while
    memory used outside the declarations shows only in MemAvailable. A
    host with no other shared or functional job admits any SIZE (waiting
    there frees nothing). Each step runs in a systemd user scope with
    `MemoryMax=SIZE` and `MemorySwapMax=0`, so a step past its declaration
    is killed rather than swapping or starving its neighbours (without a
    user scope the job warns and the declaration is not enforced). On GB10
    the GPU driver's allocations escape that charge (RE-154): GPU memory is
    the host's RAM but outside every scope, so a job could outgrow its
    declaration unchecked (F77: a functional job declared 48G, grew to
    85G, and GPU tests in a shared job beside it failed creating CUDA
    contexts). On such a unified-memory host (nvidia-smi gives no
    `memory.total`; `$LLMP_JOBS_UNIFIED_MEMORY=1|0` overrides) each
    running shared or functional job's supervisor records its measured own
    use (session resident memory, at most the declaration where a scope
    holds the step, plus its processes' GPU memory) in `usage.json`, and admission counts the job at the larger of its
    declaration and that measured peak (in `reserved` and the backfill
    models; `busy` shows `… reserved, … measured (counted)`, and the job's
    log notes the first time it passes its declaration). Nothing is killed
    for it. Declare `--mem` from the recorded peak, GPU memory included
    (`spark-job report`), so the job is admitted against what it will
    use rather than counted only once it has grown. Steps see their
    reservation as `$LLMP_JOB_MEM` (a shared job without `--mem` sees the
    unenforced 16G); nothing reads it yet. `--mem` takes a unit and at
    least 1G.
  - `--shared`: builds, lint, and every other test, GPU tests included:
    `mise run build -- spark-native --locked`, or
    `mise run test -- spark-native --locked -- -LE 'models|timing'`.
    Up to `$LLMP_JOBS_SHARED` (default 6) shared jobs run at once on a
    host, never beside an exclusive job, and each also needs its `--mem`
    (default 16G, reserved but enforced only when given) to fit as above
    and its expected cores to fit: the admitted shared and functional
    jobs' expected cores add up to at most twice the host's (a shared
    job without history counts every core, a functional one none; slice
    SchedFill, 2026-11-17), so two unmeasured builds fill a Spark as two
    slots did, while measured light jobs stack up to the slot count.

  The per-slice check set is therefore two jobs: the build and
  `-LE 'models|timing'` as `--shared`, then
  `mise run test -- spark-native --locked -- -L 'models|timing'` as
  `--gpu` (its build step finds the tree built), or the `models` part split
  across both Sparks with `mise run test:models`. A job given none of these flags takes no lock; use that only
  for work that loads neither the CPU nor the GPU. (Until the tools3b
  `spark-job` is installed on a host, its installed tool has no
  `--gpu-functional`; run `models` tests as `--gpu` there.)
- **Reservations from recorded peaks, timing windows, the queue cap and
  timeouts** (slice sjtune, owner 2026-11-21, after 48 hours in which work
  waited 84% (`spark`) and 68% (`spark-b`) of the time, exclusive jobs held
  42-47% in 100-133 short jobs that each drained the host, and functional
  jobs used 6-12% of 48-80G `--mem` guesses).
  - *`--mem` defaults from the recorded peak.* Omit `--mem` for `--shared`
    and `--gpu-functional` jobs that ran before: `start` reserves the
    largest peak of the last five runs of the same command or steps (by
    content, so one steps file matches across worktrees; else the same name
    up to a trailing number) times 1.3, at least 4G, else 16G (shared) or 48G
    (functional; `$LLMP_JOBS_FUNCTIONAL_MEM`). A run's peak is its own: each
    step's resident memory plus its processes' GPU memory (nvidia-smi every
    15 s; never sampled in an exclusive job), recorded as `job_peak`. A run
    that started docker containers (their memory is outside its session), or
    whose GPU memory nvidia-smi did not give, records `job_peak_partial`
    instead; it and older records give the host's peak use while the job ran,
    capped at the run's enforced `--mem`. Runs that all failed are not enough
    to default from. A defaulted
    reservation is declared, not enforced (no `MemoryMax=`), so a low
    estimate never kills a step, and admission still counts the host's real
    use. `start` says what it reserved and why. A given `--mem` above 3x the
    recorded peak warns and is recorded; give one only for work that grew.
  - *Timing windows.* Fold a slice's timing arms into one `--gpu` job. Beyond
    that, once an exclusive job holds the GPU, the next waiting exclusive job
    (the first in arrival order) is admitted when it ends, ahead of the shared
    and functional jobs waiting before it, so the host drains once per window
    rather than once per job. A window holds at most 4 exclusive jobs and
    admits none once 30 minutes have passed since it began
    (`$LLMP_JOBS_WINDOW_JOBS`, `$LLMP_JOBS_WINDOW_SECONDS`; 0 jobs turns windows
    off): so shared or functional work waits behind a window at most until its
    start plus 30 minutes plus the last admitted exclusive job's `--timeout` and
    `--grace`. A window stays open 60 s after its last job ends, for the next
    to take the GPU, and closes as soon as a shared or functional job is
    admitted. Exclusive jobs keep their order among themselves; `busy` shows
    an open window, and the record (`gpu.json` `window`) its count. Jobs started
    by an older `spark-job` take no part.
  - *Queue cap.* At most 2 jobs per owner and working directory (`-C`, else
    the current one) wait on a host; a third `start` refuses with exit code 5
    and says which wait. Fold the work into one job's `--steps`, or start the
    next once one runs. A `--no-wait` start is never capped (it never
    waits). `--allow-queue` passes the cap, for the orchestrator
    only (`tools/models-split` gives each of its jobs its own owner). The older
    rule stays: one waiting `--gpu` or `--gpu-functional` job per owner (exit
    code 4).
  - *Timeouts.* `--timeout` counts from the job's admission (its first step's
    start), never from submission; `--queue-timeout S` bounds the wait (the job
    ends `timed-out` without running). `spark-job wait --timeout` only bounds
    the caller's wait.
  - *Per-test CTest timeout* (RE-089: one hung test held a shared slot about
    50 minutes). Every step sees `$LLMP_CTEST_TIMEOUT`, 900 s, or 2400 s for a
    step that runs `-L models` or `test:models` (`--test-timeout S` sets
    another; a caller's own value wins), and `tools/build test` passes it to
    ctest as `--timeout` unless the ctest arguments give one. A test with a
    `TIMEOUT` property keeps its own. So a hung test fails after 15 minutes
    and the job moves on; a `models` suite that legitimately needs longer sets
    `TIMEOUT` in CMake. `tools/models-split` runs its suites with 2400 s.
- **Start** with an explicit timeout (the process group gets SIGTERM, then
  SIGKILL): 600 seconds by default. A longer timeout is fine whenever
  splitting would repeat work (reloading a model, re-prefilling a long
  context, rebuilding) or the work is indivisible (owner, 2026-11-05).
  Size it to the expected time with margin and say why in the job's first
  log line. Split only where pieces are independent and splitting is free.
  An exclusive GPU job blocks every other slice on that host, so queue long
  ones deliberately. D-085's needed-now exception above
  still applies to a justified longer run; state its expected time and why
  it is needed before starting it. Jobs are admitted in arrival order
  (slice T1): `start` gives each `--gpu`, `--gpu-functional` or `--shared`
  job a ticket, and no job starts while one with an earlier ticket waits,
  whatever its class (a functional job waiting for memory holds the queue
  behind it, as a waiting exclusive job does).
  An exclusive job waits until no other exclusive or shared job runs;
  shared jobs whose tickets follow one another start together, up to the
  slots; a shared job that arrived after a waiting exclusive job waits for
  it, and one that arrived before it goes first. Neither class starves the
  other, and alternated A/B jobs start in the order they were submitted.
  So submit builds and CPU tests as `--shared`, never as `--gpu` to get
  ahead. The one exception is **backfill** (slice tools4, after spark
  held two builds 17 minutes behind a waiting exclusive job beside a free
  slot and an idle GPU, 2026-11-13). While the head of the queue is an
  exclusive job, it waits only for running jobs, and each running job has
  a bound, its admission plus `--timeout` plus `--grace`, by which its
  supervisor has stopped it; the latest bound is the latest moment the
  head starts without backfill. A later `--shared` or `--gpu-functional`
  job is admitted ahead of it, into a free slot and the memory left, when
  its own bound counted from now, plus the longest its supervisor may hold
  its locks afterwards (about 2 minutes: a second `--grace` for a group
  left behind and two docker calls removing its containers), ends at least
  5 s before that moment, and
  no waiting job between the head and it is itself such a candidate
  (backfills keep their own arrival order, one decided at a time under
  `.backfill.lock`). Why it cannot starve the head: only backfills are
  admitted behind it, each ends within that moment, and the moment only
  moves earlier as jobs end, so no stream of shared jobs keeps the head
  waiting past the latest start it had when it reached the head. The bound
  is the declared timeout, not the real length: a backfilled job is not
  stopped when the jobs before it end early, so the head may then wait for
  it, never past that moment (a rule on real lengths would need
  preemption, which throws work away). So give shared jobs a realistic
  `--timeout`: a short one is what lets them backfill. `start` refuses a
  `--timeout` or `--step-timeout` that is not a finite number above 0 and
  a `--grace` below 0 (unbounded or negative values made bounds lie). Nothing is
  backfilled while a running job has no bound (no `--timeout`, or a lost
  supervisor's surviving group) or while an exclusive job runs.
  Exclusive jobs are never backfilled: they keep their order among
  themselves and behind the jobs that arrived before them. Functional jobs
  take part on both sides: a running one bounds the head like a shared one,
  and a waiting one is backfilled under the same rule while its `--mem`
  fits. **Resource backfill** (slice backfill, after a functional job
  waiting for memory held a shared build and four more jobs for two hours
  beside a free slot and idle memory, 2026-11-15): when the head is itself a
  `--shared` or `--gpu-functional` job waiting for a slot or memory, the
  waiting jobs ahead are scheduled in arrival order against the running jobs'
  bounds (each starts when a slot and its memory are free, then holds them to
  its own bound), once without the candidate and once with it holding its
  slot and memory from now to its bound plus teardown and 5 s. A later
  shared or functional job that fits the resources free now is admitted only
  if no waiting job ahead starts later in that model with it, so it never
  delays the head or any job between, and a job that needs nothing the head
  needs before it ends (a functional job beside a head waiting for a slot, a
  small build beside a head that fits anyway) may run longer than the head
  waits. It is refused when in doubt: an exclusive job waits ahead (nothing
  passes it), a running or waiting job has no bound or ticket, or a lost or
  exclusive job runs. The starvation argument is the same: each admission
  leaves every modelled start no later, later decisions count it as a
  running holder, and starts only move earlier as jobs end. Real memory use
  above the reservations (a `--shared` job without `--mem` reserves 16G
  but is not capped) is the one thing the model does not see, so give
  builds that use more a `--mem`. **Expected-length backfill** (slice
  SchedFill, 2026-11-17, after both Sparks sat idle 11% and 22% of a day
  while work waited: real lengths are a median 2–16% of the declared
  `--timeout`). `start` estimates a shared or functional job from the last
  five finished runs of its kind (class, and name up to a trailing number:
  `q35c4-t1`, `q35c4-t2`) in the history every supervisor appends to
  (`.history.jsonl`, kept 14 days through `gc`): the longest length × 1.5
  + 2 minutes. Behind an exclusive head whose latest start is S, a job
  whose `--timeout` does not fit but whose expected length does is
  backfilled with a deadline S + 10 minutes (`$LLMP_JOBS_BACKFILL_OVERRUN`
  seconds; 0 turns it off): past it, while an exclusive job it passed
  still waits, its supervisor stops it as `timed-out` ("backfill
  deadline"; start it again, its history now knows it is longer). It
  counts in S at the S it was admitted under, so S never grows, and the
  head starts at most 10 minutes plus `--grace` and teardown past S;
  nothing ever runs beside it. Name repeated jobs consistently so they
  have history. A waiting candidate ahead holds a later backfill back only
  if it fits a slot, memory and cores now (2026-11-17: a 48G job waiting
  for memory held four 16G builds behind it). `spark-job report [--hours
  48]` sums up utilization from the records: time work waited on an idle
  host or beside a free slot, lengths against `--timeout`, waits,
  backfills and deadline stops, exclusive time spent on build, staging or
  `models` test steps, and functional reservations against the host's
  measured peak use while they ran. `start --gpu` warns of steps that look
  like builds, staging or imports: run those as a `--shared` job and start
  the exclusive one after it (`spark-job wait` from the workstation). `status` and `busy` mark a backfilled job and give its bound and
  the head's; `busy` gives the head's latest start or why nothing is
  backfilled, and a waiting job's log and a `--no-wait` refusal say why
  it was not. (Until T1's tool is deployed on a host, its installed tool still
  gives a waiting exclusive job writer preference: no new shared job starts
  while one waits, and exclusive jobs are not admitted in order.) A
  waiting job shows as "waiting for the GPU" (exclusive) or "waiting for a
  shared slot" in `status` and `busy`, with its ticket and place in the
  queue, logs what it waits for, then starts by itself; a waiting job whose
  supervisor died drops out of the queue; its `--timeout` counts from its
  admission (`--queue-timeout` bounds the wait), and `--no-wait` refuses at once instead (also when any job
  already waits and the job cannot be backfilled). Checking `busy` first is not enough on its own,
  since two agents can both see the host free. A queue is a `--steps`
  file, one command per line; a failed step is recorded and the queue
  moves on (`--stop-on-fail` to stop, `--step-timeout` for a stalled
  rung). The supervisor holds the job's locks without passing those
  descriptors to child commands (`close_fds=True`), so a detached daemon
  never pins `.gpu.lock` or `.shared.<i>.lock` after a job finishes. When
  a supervisor is lost, admission waits for the lost job's surviving
  process group: a lost exclusive job's group keeps every job out, and a
  lost shared job's group keeps its slot and keeps exclusive jobs out.
  `busy` reports such orphaned work and waiting jobs; `kill` retires a lost
  job's remaining process group.
- **Installing a new `tools/spark-job`** on a host replaces
  `~/.local/bin/spark-job` atomically (copy to a temporary name beside it,
  then `mv`), so a `start` launching a supervisor never reads half a file.
  Running supervisors keep the code they started with. Jobs waiting under
  the gate-lock protocol from before T1 keep their place (ordered by start
  time), so an idle host is not required; prefer one anyway. Only
  `~/.local/bin/spark-job` is ever invoked: a source tree's
  `tools/spark-job` may be older and ignore the queue (the exclusive job at
  the head still holds the gate against such a copy's shared jobs, but its
  jobs can overtake one another).
- **Docker containers and Bazel daemons a job starts are retired (T7).** The
  supervisor puts a `docker`/`sudo`/`bazel`/`bazelisk` shim first on the job's
  PATH, so every `docker run`/`create` (including `sudo -n docker run`) carries
  `--label llmp.spark-job=NAME` (and exports `LLMP_JOB_NAME` and
  `LLMP_JOB_LABEL` for scripts that call docker by path) and every `bazel` or
  `bazelisk` invocation that starts a server (ignoring `--batch`, `--version`,
  `--help`, `help`, and `shutdown`) records its workspace, binary, and
  server-selecting startup flags (`--output_base`, `--output_user_root`,
  `--bazelrc`, `--no*_rc`) for `bazel shutdown` when the job ends. A timeout,
  step timeout, `kill` or supervisor error force-removes the job's labelled
  containers; a job that ends by itself leaves containers alone, while touched
  Bazel daemons are shut down at job end to free unified memory (unless
  another active job on the host is still using the same Bazel server). Deploy
  by the install step above; jobs already running keep the old behaviour.
- **Wait** with `~/.local/bin/spark-job wait NAME` run as a background task;
  it exits 0 only for success and prints the failed steps and the log's
  tail otherwise. `status`, `tail` and `kill` cover the rest.
- **Harnesses that loop over cases** (context rungs, prompts, model pairs)
  catch each case's error, record it with the case, and continue, so one
  bad case (an HTTP 400, an out-of-memory) costs one row, not the run.
  That is per case; a broken arm still stops the job (next bullet).
- **Measurement jobs fail fast and order cases to fail early (owner,
  2026-11-12).** A long measurement that is going to fail should say so in
  minutes, and only a run that is going well should reach the full suite.
  - *Fail loudly.* A step that errors, writes no data, or produces
    non-finite or empty results exits non-zero, checked by
    `tools/step-check` where the step does not check itself, and the job runs
    with `--stop-on-fail`. `step-check jsonl FILE [--min-lines N] [--finite
    FIELD ...] [--no-key error] [--no-problems]` (a dotted field reaches into
    nested objects; `metrics.*` is every value of `metrics`) and `step-check
    log FILE [--fail-pattern REGEX ...]` (defaults: `FAILED`, `non-finite`,
    `Traceback`, `invalid_model_logits`) exit 1 on a problem. Never `|| echo FAILED` or `|| true` in a
    measurement loop: G4's first job ran 50 minutes on an arm whose first
    run returned non-finite logits.
  - *Cheapest discriminating case first.* Step 1 is a probe that would
    expose a broken arm: a smoke shape, one short-context run per arm, or
    one gate block. Long sweeps run only after it passes. When every case of
    an arm fails the same way, stop the arm.
  - *Last failure first.* A measurement records the cases that failed in
    `<out>/last-failed`; the next run of it puts those cases first, so a fix
    is checked in minutes. Reordering never drops a case: a verdict still
    needs every planned case. `step-check last-failed OUT --record CASE...`
    writes the file (replacing it; no cases empties it) and `step-check
    last-failed OUT --order CASE...` prints the cases, failures first, the
    rest as given.
  - *Stop early only on a failure.* A gate may stop once its pre-registered
    rule has clearly failed (the remaining runs cannot bring it back under
    the bound; `speed_gate.py` checks this after every block). It never
    stops early on a pass. The early-stop condition is part of the
    pre-registration (D-079, D-085): the pre-registration JSON declares
    `"early_stop": "fail_only"` and its `"family"`, and
    `speed_gate.py early-stop --prereg FILE --results DIR` exits 3 when a FAIL
    is certain (0 otherwise, 1 on bad input). Certain is conservative: even
    with every remaining block at the best value seen so far, no look up to
    `max_blocks` reaches PASS; the gate's statistics cannot bound unseen
    blocks, so this is not a proof (speed_gate.py's docstring). Invalid runs
    never stop it.

    A job's steps file, with the probe first, each check a step, and
    `spark-job start ... --steps FILE --stop-on-fail`:

    ```text
    python3 -B tools/speed_gate.py run --family qwen38 ... --block 1 --position 0
    tools/step-check jsonl out/runs/qwen38-b01-p0-old.json --finite metrics.* --no-key error --no-problems
    tools/step-check log out/logs/b01-p0.log
    python3 -B tools/speed_gate.py run --family qwen38 ... --block 1 --position 1
    python3 -B tools/speed_gate.py early-stop --prereg out/prereg.json --results out
    ```

    `jsonl` takes JSON Lines or one pretty-printed object, as the gate's run
    records are.
- **Hand a Spark over by checking `~/.local/bin/spark-job busy`**, not by
  messages alone. It lists every class's running, orphaned and waiting
  jobs and exits 1 while an exclusive job runs, waits or survives its
  supervisor, or a GPU compute process outside every shared or functional
  job runs; 3 while only shared or functional jobs run or wait (its last
  line says how many of the slots are taken and how much memory is
  reserved); 0 when the host is free. The locks cover `spark-job`
  jobs only: GPU work started outside it shows only in `busy`'s
  nvidia-smi listing.
- **Profiler completion is separate from application completion.** A
  bounded Nsight CLI capture can end while its target survives in a
  separate process group (RE-039). Keep long validation directly
  supervised; collect profiles separately with explicit target/output
  lifetime. A profiler's successful exit cannot qualify an unfinished
  model result.
- **Clean up when finishing:** kill your own jobs that are still running,
  and run `~/.local/bin/spark-job gc` to remove old finished ones.

## Model tests

The `models` tests load real checkpoints, so their cost is mostly loading.

- **One process per suite.** A `models` GPU executable without `DISCRETE`
  or `TIMING` tests registers one CTest test per GoogleTest suite
  (`unit.<Suite>`, running `<Suite>.*`), or one per `GROUPS` entry for a
  parameterized suite whose parameters load different models
  (CMakeLists.txt `llmp_gpu_gtest`). A suite's cases may then share what
  they load (a `SetUpTestSuite` or a static, reset or rebuilt where a case
  changes it, owning everything the loaded model refers to; GROUPS also
  register `unit.<Suite>.others` for whatever they leave, so no case is
  dropped). The Qwen3.8 component-runner suite shares one runner per
  artifact; the server suites do not yet, since each case configures its
  own server.
- **Generated references.** Some `models` tests read references generated on the Sparks under `<models dir>/references/<experiment>/` (`~/.local/share/llmp` by default, `LLMP_TEST_MODELS` to override). The PDF page gate needs `references/m35-docin2c/reference` (command in `docs/experiments/m35-docin2c/README.md`); it fails with that command when the pages are missing and skips only when llmp-pdf is not built.
  A case checks its model first: with the model absent it skips (below); with
  the model present and its reference missing it fails.
  Everything under `references/` is a test input, whatever its subdirectory is
  named: `m35-*` directories look like a closed milestone's output and are not.
  No slice or milestone cleanup deletes `references/` or a subdirectory of it,
  and a sweep of `~/.local/share/llmp` names the paths it deletes rather than
  deleting what it does not recognise (RE-113). A test that pins a new reference
  commits the command that makes it, including offsets, seeds and capture steps.
- **One artifact per model and quant per machine** (owner, 2026-11-17). Slices
  import straight into the shared store (`~/.local/share/llmp/artifacts`), not
  a slice-private `m35-<slice>/store`; the artifact ID is stable (D-138), so a
  re-import replaces the earlier content under the same ID
  ([artifact-format.md](artifact-format.md#identity-content-and-replacement-stableid-d-138-owner-2026-11-17))
  and IDs in tests and configurations stay valid. `llmp import --variant TAG`
  is only for an import A/B; delete the loser afterwards.
  Experiment scripts that pass `--store` keep their own choice; new ones point at the shared store.
- **Sources and artifacts** (SelfArt-2, owner 2026-11-16). A `models` test reads
  the published v1 artifacts (`LLMP_TEST_V1_STORE`, else `<models dir>/artifacts`;
  IDs from `tests/unit/data/v1_frozen/v1-ids.json`) and never a staged checkpoint.
  Models are not kept pinned on the Sparks (owner, 2026-12-16), so a case whose
  artifact is not in the store skips, through `LLMP_SKIP_UNLESS_PUBLISHED(name...)`
  (tests/support/v1_frozen.h): the message starts `model absent:` and names the
  store, the expected ID and the import command. Only a store entry that does
  not exist is absent; one that does not open or has another ID fails, as does
  a name the pinned map lacks. A new `models` case puts the macro before its
  first read of the store (in a helper, the caller checks `IsSkipped()`), and a
  case that loops over several models runs the present ones and skips at the end.
  A test whose purpose is the importer on a real checkpoint reads the staged
  source through `tests/support/staged_source.h` (`LLMP_SKIP_UNLESS_STAGED(path)`),
  which skips with `tools/require-staged`'s stage command when the copy is absent:
  stage it as its own `spark-job --shared` job queued before the GPU job, never
  inside it. So `LLMP_TEST_MODELS` pointing at a directory that holds only
  `artifacts` and `references` runs the serving and numerics tests of the models
  it holds and skips (never fails) the rest and the importer tests; read every `Skipped` with `-V`. Reference
  harnesses read the NAS archive (`/mnt/llm/checkpoints/hf`) or stage through
  `tools/require-staged` (`gpt_oss_forward.sh`, and `-` as the model directory in
  `llama_quant_forward.sh` and `llama4_nvfp4_forward.sh`).
- **Selecting cases.** `-R` matches suite names (`ctest -N -L models` lists
  them). For single cases, set `LLMP_TEST_CASES` to a GoogleTest filter:
  `LLMP_TEST_CASES='*Lookahead*' mise run test -- spark-native --locked --
  -R Dsv4EngineTarget` runs only the matching cases of that suite.
- **Reading results.** `mise run test` prints `failed cases: ...` and
  `skipped cases: ...` from the run's `LastTest.log` after every run, and a
  `skipped, <case>: model absent: ...` line per case whose model is absent. A
  suite is `Skipped` only when every selected case skipped; a partial skip
  passes, so read those lines (or `-V`) before believing it (RE-053).
  `LLMP_TEST_CASES` that selects nothing in a suite fails it: narrow with
  `-R` too.
- **Without building.** `mise run test` configures and builds first. On a tree
  that is already built, `mise run test -- spark-native --no-build -- ...` runs
  only CTest (it refuses an unconfigured build directory and does not notice
  stale binaries). Jobs that may run at once in one tree use it: two builds of
  one `build/<preset>` race.
- **Both Sparks at once, split by memory** (ModelsSplit, owner 2026-11-17).
  `mise run test:models -- --tree ~/src/llmp-wt/X [-R REGEX] [--group G]
  [--class gpu]` (tools/models-split, from the workstation, with the tree
  synced and built on both) groups the selected `models` tests by model
  (`tests/unit/model_groups.json`: a regex per group, the v1 artifacts it
  needs, and its measured `peak_gb`), puts each group on a host missing the
  fewest of its artifacts, balanced by CTest's cost data, and submits what the table says:
  one exclusive `--gpu` job per host for the groups above `large_gb` (80 GiB)
  or not measured yet, and one `--gpu-functional --mem <peak x 1.15 + 2 GiB>`
  job per remaining group, so builds and other functional work run beside
  them. `--class gpu` is the old one exclusive job per host. CMake labels
  each registered `models` suite with its group (`ctest -N -L model:dsv4`) and
  `models-large` for a large or unmeasured group (`ctest -L models-large` is the
  exclusive part); the other cases (the CPU-only import, tokenizer and
  discovered tests) are grouped by name only. The tool refuses a host whose
  tree is not built, and its jobs run with `--no-build`; build on both hosts
  again after a sync. Each job passes
  `--output-junit` (jobs of one tree run at once, so LastTest.log is not
  theirs alone), and the tool prints each job's failed tests and every skipped
  case from it, with `tests run: N of M selected`. Cases whose model is absent
  are their own category, `model absent: N cases skipped`, each with its import
  or stage command, and do not make the run incomplete. It exits 3, "incomplete",
  on any other skip outside its `EXPECTED_SKIPS` (each listed with its reason: the
  opt-in MLX publication store and the two confined ModelOpt proofs). If a job
  cannot start, the jobs already started are killed. Tests no group names go to
  `other`, on the host missing the fewest pinned artifacts.
- **Measuring a group's peak (new model or group).** Add its regex and
  artifacts to `model_groups.json` with `"peak_gb": null` (treated as large:
  exclusive, so a new model is safe before it is measured), build, then
  `mise run test:models -- --tree DIR --measure --group NAME --write` (add
  `--exclusive NAME` for one that needs the whole host). It runs each group as
  a `--gpu-functional --mem 100G` job, which spark-job admits only beside
  little else, and writes spark-job's `host_peak_used` (MemTotal less
  MemAvailable, GiB rounded up) into the table. Run it on a quiet host;
  re-measure when a group's tests or models change. A group whose tests assert
  free memory sets `needs_gb` (qwen38: 110, Qwen38JoinedMtpGpu), which keeps it
  `models-large` whatever it measures. Check the label change with
  `ctest -N -L models-large`.
- **Their class.** DeepSeek and Qwen3.8 tests drive MemAvailable to about
  3 GiB (their servers size themselves to the headroom), so they are the
  `models-large` groups and run as `--gpu`; every group whose measured peak
  is at most 80 GiB runs as `--gpu-functional` with that peak as `--mem`.
  A hand-run selection follows the same rule: `-L models-large` exclusive,
  `-L model:NAME` functional with the table's `--mem`; a plain `-L models`
  sweep by hand is a single exclusive job and wastes the host, so use the tool.


## AGENTS.md detail (moved verbatim 2026-11-15)

AGENTS.md keeps each rule in brief; this section holds the full text it was
condensed from (rules 9, 10, 11 and 13, the repository layout and the doc map
descriptions). Where the two differ in wording, AGENTS.md's rule governs and
this is its elaboration.

### Product behaviour detail (AGENTS.md rule 11, full text)
Preserves every example and parenthetical the draft trimmed (modulo-indexed logits as decision
scores; llama.cpp/HF/upstream decoder as references; "as the claim requires"; constants rewritten
as arithmetic expressions; /mnt/llm/checkpoints; engine-components.md pointer; 168 h, "configurable",
"to survive an idle weekend", "spilled, not cleared"; "calibrated", "aggregate utilization", "on a
model's next unit"; "fusion, reduction order", "a bit-exact reference path may exist where cheap",
"early development, no users", "judge by the speed gate and reference quality"; speed-policy cost
list "(shape, batch, acceptance, calibration)"; the gate parentheticals; importer examples (trailing
bytes, unscaled weights by dtype, per-tensor mixed encodings, sizes/extents/overlaps, path escapes,
"filesystem access control is the user's job", "another owner"); block-scale atom order example; the
small per-channel fold sentence). Begin with: "AGENTS.md rule 11 states each direction; this is its
full text with examples."

```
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
      running anywhere it is slower is a failed gate. Paper cuts count
      (owner, 2026-11-16): small wins add up, so by the builder's or
      orchestrator's judgement a change whose own part (the operator,
      kernel or stage it changes) measures at least 1.05x faster, with
      repeats and non-overlapping ranges, may land even when the end-to-end
      gain is under 1.05x, provided no end-to-end cell regresses (no cell
      slower than the baseline beyond its measured run-to-run range);
      record the part-level and end-to-end numbers together. The enabling
      policy is generic engine logic driven by measured costs (shape,
      batch, acceptance, calibration) first; once the shared pipeline is
      as good as it can be, a family or model override may take the last
      few percent, kept separate as an override on top and measured like
      any other cell, never the first thing reached for (owner,
      2026-11-15).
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
```

### Host limits (AGENTS.md rule 9, full text)
Draft trimmed: "(the owner's lock tool, where installed)"; the backfill clause (already covered by
the backfill paragraph in this section — keep the verbatim clause anyway); "measurement jobs"
phrasing; "early stop only on a failed gate"; "staged on spark and copied to spark-b" (now in draft
rule 14); "It runs latency-sensitive measurements".

```
9. **Hosts: the Sparks first, the workstation as overflow (owner, 2026-11-17;
   formerly "stays quiet"; widened 2026-12-16: work needing no Spark may run
   on the workstation or `wsl`).** An idle Spark wins. Heavy local work runs under `hostlock shared`; light
   commands need no hold (edits, version control,
   rsync/ssh, grep, short scripts, clang-format on a few files). Builds of every
   preset, CPU, qemu and `gpu-discrete` tests and lint run locally under the
   hold; work that needs GB10, staged models or timing, and each slice's final
   checks, run on a Spark through the installed `~/.local/bin/spark-job` (`--gpu` exclusive only for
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
   sources with `rsync -rlpc --exclude=/build --exclude=/.env --exclude=/.git`:
   the token never leaves the workstation, and a worktree's `.git` link file
   breaks configure on the copy). Job steps call
   `~/.local/bin/mise`. Checkpoints come from the model archive (rule 14),
   staged on one Spark; the other takes a temporary peer copy over the direct link (`stage --release` when done). Details: docs/workflow.md
   ("Long runs on the Sparks"), docs/environment.md.
```

### Check cadence rule (AGENTS.md rule 10, full text)
(Draft keeps all operative parts; this preserves the original phrasing and order.)

```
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
```

### Orchestration and token economy (AGENTS.md rule 13, full text)
Draft trimmed the mechanical-work examples "(searches, inventories, log and test triage, harness
runs, doc-only edits, rerun recipes)" and the worker model's slice list "(serving, API, config, importer
mappings, tools, docs, reference scripts, gate runs)". Note: builder-rules.md also says the reviewer
is a frontier model only for heavy-path changes, otherwise a worker model at medium, and mechanical
helpers a worker or the cheapest model at low effort; the orchestrator may want those lines here too.

```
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
    adversarial reviews and debugging; a worker model builds ordinary slices
    (serving, API, config, importer mappings, tools, docs, reference
    scripts, gate runs). Set effort explicitly on every agent: low for
    mechanical work, medium for everything else, frontier included; high only
    where a task is expected to really need it (a problem a medium attempt
    did not crack). Agents read logs, diffs and
    transcripts by `tail`/`grep` or through a worker subagent that returns
    only its conclusion, hand off at about 60% context with a state list,
    decide quality questions under rule 11 instead of handing back, and
    keep hand-backs under about 60 lines.
```

### Repository layout (full rows)
The draft shortened every row; these are the full originals (tools/, tests/support, tests/unit, CMake
presets with the host GNU linker on Spark and `project(VERSION)`/LlmpVersion.cmake, third_party patch
list, LICENSE detail, packaging notices, benchmarks/retained_backing, src/ module list).

```
| Path | What lives there |
| --- | --- |
| `docs/` | Vision, plan, architecture, decisions, features, rough edges, workflow |
| `docs/ideation.md` | The kickoff design brief (2026-09-20). Frozen origin document with source links; the living docs above supersede it where they differ |
| `LICENSE`, `LICENSES/`, `NOTICE` | Apache-2.0, the license for all llmpalooza-authored code (D-003; dependency policy in D-017); the text of every license a file declares; the attribution notice. Every file carries SPDX tags in its header, or in a `.license` sidecar if it cannot hold a comment (D-029, D-071) |
| `CHANGELOG.md` | Keep a Changelog; a change with user-visible effect adds its line (D-062) |
| `mise.toml`, `mise.lock` | mise tasks (`setup`, `prepare`, `doctor`, `build`, `test`, `deploy`) and the pinned Python that runs `tools/` (D-070) |
| `toolchains/` | The SDK manifest, artifact lock, host prerequisite lists and the provenance records of everything that builds llmpalooza ([README](../toolchains/README.md); D-049, D-070, D-071) |
| `third_party/` | The source lock: every third-party source component, prepared into `build/sources/` by `mise run prepare` ([README](../third_party/README.md); D-017, D-057), and in `patches/` the reviewed changes to them (GGML's, ExLlamaV3's, CUTLASS's, ds4's, FFmpeg's and dav1d's, D-077) |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | The build: presets `native` (CUDA for `sm_121` and the discrete `sm_86`, D-082; test preset `native-gpu` runs its `gpu-discrete` tests on the workstation's GPU), `cpu`, `cross` and `spark-native` (GB10 only) use the SDK (plus the host GNU linker on Spark) and the prepared sources (`LlmpSources.cmake`); `project(VERSION)` and the version derived from Git on every build (`LlmpVersion.cmake`, D-062); outputs and the build receipt go to the ignored `build/<preset>/` |
| `src/` | llmpalooza's modules, one directory per module of the [layers](architecture.md#layers-and-dependency-rules): `base/`, `platform/`, `providers/` (`fake/`, `cuda/`), `config/`, `catalog/`, `memory/`, `scheduler/`, `tokenizer/`, `chat/`, `pdf/`, `format/`, `ir/`, `spec/`, `components/`, `model/`, `execution/`, `artifact/`, `planner/`, `kernels/` (`common/`, `reference/`, `decode/`, `ggml/`, `exl3/`, `paging/`, `device/`, `compose/`), `engine/`, `runtime/`, `import/` and `cli/` |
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
```

### Doc map detail
Each doc's own content already covers these; paste only if the orchestrator wants the long
descriptions kept somewhere (e.g. optimization-inventory "consumers as of cc70d69" is kept in the
draft; runtime-serving's "chat and swap-table commands", portability's "each model's minimum
primitive set, the runners' shared skeleton", engine-components' "where each retired transfer
lands" are trimmed).

```
| Doc | Read when the task needs |
| --- | --- |
| [docs/plan.md](plan.md) | What to work on, milestone scope, exit criteria — what "done" means |
| [docs/m0-record.md](m0-record.md) | Where an M0 result came from: each planning task, spike and reference run with its evidence links and caveats. Frozen history |
| [docs/m1-record.md](m1-record.md) | Where an M1 result came from: each bootstrap item's outcome, verification hosts and hand-offs. Frozen history |
| [docs/m2-record.md](m2-record.md) | Where an M2 result came from: each resource-core and backend-proof item's outcome, commits, reports and caveats, and the gate. Frozen history |
| [docs/m3-record.md](m3-record.md) | Frozen M3 task history, accepted speed exceptions, final profile/quality and swap evidence, build/package checks and work handed on |
| [docs/m35-record.md](m35-record.md) | The in-progress M3.5 record: the memory modes, U1–U10 and the foundation review's F-series fixes with their commits, results and evidence links (frozen when M3.5 closes) |
| [docs/m36-record.md](m36-record.md) | Frozen M3.6 record: exit-criteria evidence, final speed table, owner decisions, accepted exceptions, the classified review follow-ups and work handed on to M3.5, M4 and M9 |
| [docs/vision.md](vision.md) | Why the project exists, who it's for, success criteria, non-goals |
| [docs/features.md](features.md) | The feature matrix: confirmed scope, proposed additions, open questions |
| [docs/architecture.md](architecture.md) | System map: processes, components and layers, request path, data model, memory and residency, providers, errors, pager invariants; links the detailed designs |
| [docs/environment.md](environment.md) | Workstation and Spark inventories, links, NAS and certificates, and the M0 platform measurements behind D-032–D-034 |
| [docs/decisions.md](decisions.md) | Settled choices (D-NNN). Scan headings; read only the entries your task touches |
| [docs/rough-edges.md](rough-edges.md) | Findings log (RE-NNN). Grep before adding a finding or debugging weirdness |
| [docs/upstream/](upstream/README.md) | Per upstream project, what to send upstream: fixes, limitations and llmpalooza's patches, each entry a standalone handoff |
| [docs/async-model.md](async-model.md) | The D-048 task/completion design: thread roles, submission/completion protocol, cancellation versus retirement, bounded queues; the internal contract M2 builds on |
| [docs/runtime-serving.md](runtime-serving.md) | How `llmp-runtime` serves models (D-096): the engine module, `[models]` in the configuration, registration, the full swap, turns, the `chat` and `swap-table` commands, and the chat route with its listeners, intake bounds and connections (D-097) |
| [docs/engine-components.md](engine-components.md) | M3.6's design: components, the graph IR, the format layer and its ladder, the native importer, execution, partitioning, the migration gate and where each retired transfer lands |
| [docs/engine.md](engine.md) | The engine's runner skeleton and how a new model family plugs in: what a runner holds, its life, and where the long-context work goes |
| [docs/artifact-format.md](artifact-format.md) | The experimental v0 prepared-artifact format (D-056): container, manifest/index schema, layout and page-in rules, worked examples |
| [docs/model-archive.md](model-archive.md) | The NAS model archive (D-114): downloader quickstart, layout, revision manifests, the catalog relating quantizations and versions, verification, staging, import from and install into it |
| [docs/model-support.md](model-support.md) | The model support matrix: each model and drafter llmpalooza runs, its pin, artifact, template hash, tokenizer, decoding modes, evidence, divergences and status |
| [docs/portability.md](portability.md) | Other GPU platforms and OSes: where vendor and Linux code may live (the boundary check), the device runtime and platform seams, the registry's primitive-fallback rule and each model's minimum primitive set, the runners' shared skeleton, distribution |
| [docs/optimization-inventory.md](optimization-inventory.md) | The catalog of optimization techniques with their measurements, consumers as of `cc70d69` (the per-family transfer record, frozen by D-107) and shape/format limits, including useful pieces of rejected kernels; read before proposing another kernel experiment |
| [docs/tokenizer.md](tokenizer.md) | The native tokenizer, chat renderers, stop tokens and sampling: pre-tokenizers, bounds, Unicode tables, agreement with the references, template hashes |
| [docs/tool-calls.md](tool-calls.md) | Tool-call interpretation: the protocol-neutral interpreter, the output grammar, forced spans, sampling masks, the Gemma history correction and what is qualified |
| [docs/client-api-baseline.md](client-api-baseline.md) | The M5 inference API contract: routes, client profiles, front-door, status and keepalive rules; links the Ollama, vLLM and OpenRouter assessments |
| [docs/deepinfer-assessment.md](deepinfer-assessment.md), [flare](flare-assessment.md), [flashstates](flashstates-assessment.md), [foundry-local](foundry-local-assessment.md), [humming](humming-assessment.md), [hyperkernel](hyperkernel-assessment.md), [locals](locals-assessment.md), [tensorfold](tensorfold-assessment.md) | Assessments of other engines and kernel sources: what to take, what not to, and the plan items they produced |
| [docs/xgrammar-audit.md](xgrammar-audit.md), [tilekernels-audit.md](tilekernels-audit.md) | License and source audits for XGrammar and TileKernels (no code copied; also summarized in docs/licensing.md) |
| [docs/ideation.md](ideation.md) | The full original reasoning and source links behind a constraint. Long; read the section you need, not the whole file |
```
