<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Development workflow

How AI agents and the human developer collaborate on this repository.
Complements the root `AGENTS.md` rules (especially: commits need the user's
authorization; the main agent has standing authorization to commit
completed plan tasks).

Llmpalooza is a single-developer project that is meant to be consumed externally
(D-016). The process is sized for that: heavier than a personal project,
lighter than a team with maintainers. The default path from idea to commit is
**one agent builds, a second agent reviews, the human commits** (or asks
the main agent to).

## The loop

1. **Build.** One agent implements the task (scope from
   [plan.md](plan.md)), adds or updates tests for any behaviour change, runs
   one check set on a Spark (D-084: `mise run test -- spark-native
   --locked` on `spark-b`, plus the light local steps the change
   touches; D-061's workstation tiers only where D-084 requires them),
   and writes a
   handoff note: what changed, what was verified, on which host, and what
   was not run and why. The note goes in the agent's final message, for the
   commit; the docs themselves carry at most a one-line provenance stamp.
2. **Review.** A separate agent with fresh context reviews the whole
   uncommitted diff against the handoff note. It hunts real defects — data
   loss or corruption, invariant violations, security, broken behaviour,
   claims in docs the code doesn't back, an optimization written into one
   model's code instead of the shared piece it belongs to (below), a fast path
   gated on one model's dimensions — not
   style or ceremony. Review the requested behavior and better architecture,
   not only the current implementation. Existing code, dependencies and pins,
   patch sets, interfaces and APIs, tooling, design choices, and artifact
   formats are revisable. Pins record reproducibility, not a reason to defer;
   update supporting pieces and re-import or regenerate artifacts as needed.
   Until the first version ships, migration and backward compatibility are not
   requirements for interfaces, APIs, formats, or artifacts. Challenge
   workarounds or deferrals rooted only in current implementation; require the
   supporting work and its validation. Preserve source provenance, explicit
   user direction, and license obligations. Findings are file:line claims
   ranked by severity. The reviewer fixes what it finds (or hands back to the
   builder for anything larger), re-verifies with
   targeted tests, the shared non-model set and the model tests of the
   areas it touched (see check cadence), and runs the full Spark check
   set only if it is the last to change the slice's code; it reports a
   review note the same way. A clean review is a valid result and
   is stated as such.
3. **Commit.** The human commits or authorizes the main agent to commit
   (D-075), with both notes and the diff available for review at whatever
   depth the change warrants. The owner's standing authorization covers
   completed plan tasks of the current milestone; otherwise the main agent needs a direct request
   for the change at hand. No other agent commits.

The human may explicitly waive step 2 for a specific trivial change (a typo, a
doc-only status update). Agents never waive it themselves.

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

## Blast-radius changes get the heavy path by default

Some areas are where an externally consumed runtime earns or loses trust. A
change that touches any of them gets, in addition to the loop above, an
adversarial challenge — a reviewer whose brief is to break it: construct
the input, race, cancellation, or failure that violates a pager invariant,
corrupts an artifact, or escapes a bound (D-084). *Owner direction,
2026-10-26:* one agent does the review and the challenge in a single pass and
fixes what it finds. Another round follows only when a fix changes real
logic, and it covers only that fix; the orchestrating agent may check a
small fix itself instead.

- Memory manager, catalog, reservation/lease logic, eviction — anything the
  pager invariants in [architecture.md](architecture.md) govern.
- CUDA VMM mapping, physical pool, staging, and completion tracking.
- On-disk formats: artifact schema, spill files, anything a user's disk holds.
- Import of untrusted checkpoints; any parser of external input.
- Management API authentication, binding, logging defaults, spill protection.
- License and provenance records; the copyleft-disabled build profile.
- Public interfaces: management API, CLI, configuration schema, versioning.

The human can also ask for the heavy path on anything else; agents don't
downgrade a heavy-path change to the light loop on their own.

## Ground rules

- **Commits need the user's authorization** (D-075): the main agent has
  standing authorization to commit completed plan tasks of the current
  milestone until the owner withdraws it (owner, 2026-10-04); otherwise a direct request covers the change at hand only.
  Only the main agent commits, and only reviewed, checked work. Subagents
  never commit, and no agent pushes, tags, amends or rewrites history.
  Without authorization the working tree is the handoff.
- **One commit per completed task.** A plan task stays on its worktree
  through build, review, challenge, fixes, checks and docs, then lands as
  one commit. Separate commits are only for pre-registrations that a
  protocol (D-079) needs fixed before the run it governs. *Owner answer,
  2026-10-08 (M3.6):* each big plan item is split into sub-tasks in
  [plan.md](plan.md), and each reviewed sub-task lands as one squashed
  commit; main always builds and passes.
- **The workstation stays quiet.** It runs latency-sensitive measurements.
  Locally run only light commands (file edits, version control, rsync/ssh,
  grep, quick scripts, `rm`, clang-format on a handful of changed files).
  Anything that keeps cores busy for more than a moment (builds, test suites,
  linters or formatters over many files, long scripts) runs on a Spark
  ([below](#long-runs-on-the-sparks)) or, when it needs the Linux host (the
  `cpu` preset, the discrete GPU), under the owner's shared hold, where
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
  provenance permissions, commits (D-075) and changes to a load-bearing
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
  the Linux host, and then only the needed target: x86-64 or CPU-only builds, qemu, the reference container,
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
  `reference-models/`, `ucd/`, `chat-templates/`), and the next
  milestone's work. When unsure, list the file for the owner. Model
  checkpoints no longer needed locally go to the NAS (`/mnt/llm`) rather
  than being deleted. A worktree with uncommitted or unmerged work is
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
at 20 GB (`-DLLMP_COMPILER_CACHE_SIZE=`), least recently used entries
evicted past it. A fresh worktree, a second worktree of the same commit or
a commit with a small change compiles only what no tree on the host has
compiled before: on `spark-b` a fresh worktree's full spark-native build
took 52 s warm against 431 s cold
([numbers](experiments/tools3a-build-cache/README.md)).

What makes a hit safe and path-independent is in
[sdk.cmake](../cmake/toolchains/sdk.cmake). The key covers the compilers'
bytes and the SDK identity. Inherited `CCACHE_*` settings are dropped, and
the compile runs uncached while `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`
or `CCC_OVERRIDE_OPTIONS` is set, because ccache does not hash them. Paths
inside the tree reach the compiler relative to the build directory, and
debug information names that directory `.`. A C++ hit is therefore the
object a cold compile in this tree gives. A CUDA hit differs only in
NVCC's internal-linkage name uniquifier, which NVCC derives from the
absolute source path; executable code is the same. A source that compiles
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

## Long runs on the Sparks

Every Spark build, test, lint or measurement job runs through the installed
`~/.local/bin/spark-job start` with `--gpu` (exclusive), `--gpu-functional
--mem SIZE` or `--shared`, then is waited on with the same installed tool. Detached runs longer than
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
  - `--gpu-functional --mem SIZE`: functional GPU work whose result does
    not depend on timing and whose peak memory was measured below SIZE.
    `models` selections that include DeepSeek or Qwen3.8 (plain `-L
    models` among them) stay `--gpu` ([Model tests](#model-tests)). SIZE is the job's peak memory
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
    is killed rather than swapping or starving its neighbours (the GPU
    driver's own allocations may escape that charge; without a user scope
    the job warns and the declaration is not enforced). Steps see their
    reservation as `$LLMP_JOB_MEM` (a shared job without `--mem` sees the
    unenforced 16G); nothing reads it yet. `--mem` takes a unit and at
    least 1G.
  - `--shared`: builds, lint, and every other test, GPU tests included:
    `mise run build -- spark-native --locked`, or
    `mise run test -- spark-native --locked -- -LE 'models|timing'`.
    Up to `$LLMP_JOBS_SHARED` (default 2) shared jobs run at once on a
    host, never beside an exclusive job, and each also needs its `--mem`
    (default 16G, reserved but enforced only when given) to fit as above.

  The per-slice check set is therefore two jobs: the build and
  `-LE 'models|timing'` as `--shared`, then
  `mise run test -- spark-native --locked -- -L 'models|timing'` as
  `--gpu` (its build step finds the tree built), or the `models` part split
  across both Sparks with `mise run test:models`. A job given none of these flags takes no lock; use that only
  for work that loads neither the CPU nor the GPU. (Until the tools3b
  `spark-job` is installed on a host, its installed tool has no
  `--gpu-functional`; run `models` tests as `--gpu` there.)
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
  supervisor's surviving group), while an exclusive job runs, or past a
  head that is itself shared or functional (waiting for a slot or memory).
  Exclusive jobs are never backfilled: they keep their order among
  themselves and behind the jobs that arrived before them. Functional jobs
  take part on both sides: a running one bounds the head like a shared one,
  and a waiting one is backfilled under the same rule while its `--mem`
  fits. `status` and `busy` mark a backfilled job and give its bound and
  the head's; `busy` gives the head's latest start or why nothing is
  backfilled, and a waiting job's log and a `--no-wait` refusal say why
  it was not. (Until T1's tool is deployed on a host, its installed tool still
  gives a waiting exclusive job writer preference: no new shared job starts
  while one waits, and exclusive jobs are not admitted in order.) A
  waiting job shows as "waiting for the GPU" (exclusive) or "waiting for a
  shared slot" in `status` and `busy`, with its ticket and place in the
  queue, logs what it waits for, then starts by itself; a waiting job whose
  supervisor died drops out of the queue; its `--timeout` counts from its
  admission, and `--no-wait` refuses at once instead (also when any job
  already waits and the job cannot be backfilled). Checking `busy` first is not enough on its own,
  since two agents can both see the host free. A queue is a `--steps`
  file, one command per line; a failed step is recorded and the queue
  moves on (`--stop-on-fail` to stop, `--step-timeout` for a stalled
  rung). The child inherits its job's locks: a lost supervisor does not
  admit overlapping work while that child survives. Admission also waits
  for a lost job's surviving process group, even when a wrapper's
  descendants close inherited descriptors: a lost exclusive job's group
  keeps every job out, a lost shared job's group keeps its slot and keeps
  exclusive jobs out. `busy` reports such orphaned work and waiting jobs;
  `kill` retires a lost job's remaining process group.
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
- **Docker containers a job starts are labelled and retired (T7).** The
  supervisor puts a `docker`/`sudo` shim first on the job's PATH, so every
  `docker run`/`create` (including `sudo -n docker run`) carries
  `--label llmp.spark-job=NAME`, and exports `LLMP_JOB_NAME` and
  `LLMP_JOB_LABEL` for scripts that call docker by path. A timeout, step
  timeout, `kill` or supervisor error force-removes the job's labelled
  containers; a job that ends by itself is left alone. Deploy by the
  install step above; jobs already running keep the old behaviour.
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
- **Selecting cases.** `-R` matches suite names (`ctest -N -L models` lists
  them). For single cases, set `LLMP_TEST_CASES` to a GoogleTest filter:
  `LLMP_TEST_CASES='*Lookahead*' mise run test -- spark-native --locked --
  -R Dsv4EngineTarget` runs only the matching cases of that suite.
- **Reading results.** `mise run test` prints `failed cases: ...` and
  `skipped cases: ...` from the run's `LastTest.log` after every run. A
  suite is `Skipped` only when every selected case skipped; a partial skip
  passes, so read those lines (or `-V`) before believing it (RE-053).
  `LLMP_TEST_CASES` that selects nothing in a suite fails it: narrow with
  `-R` too.
- **Both Sparks at once.** `mise run test:models -- --tree ~/src/llmp-wt/X
  [-R REGEX] [--class functional]` (tools/models-split, from the
  workstation, with the tree synced and built on both) splits the selected
  `models` tests by family across `spark` and `spark-b`, each family where
  its v1 artifacts are, balanced by CTest's cost data, runs each share as
  one spark-job (with `-C` the tree, so its owner is the tree's path, and a
  `--timeout` of twice the share's expected time plus 10 min, at least an
  hour) and prints both summaries, every skipped case among them. It exits
  3, "incomplete", on a skip outside its `EXPECTED_SKIPS` (each listed with
  its reason: the opt-in MLX publication store and the two confined ModelOpt
  proofs); a missing reference or checkpoint on a Spark is a real gap. If a
  share cannot start, the shares already started are killed. Tests no
  family names go only to a host holding the whole pinned store.
- **Their class.** DeepSeek and Qwen3.8 tests drive MemAvailable to about
  3 GiB (their servers size themselves to the headroom), so any selection
  that includes them, and so plain `-L models`, runs as `--gpu`. Only
  families whose peak was measured below their declaration run as
  `--gpu-functional` (none yet; `models-split --class functional` applies
  this rule per host).
