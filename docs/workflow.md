<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Development workflow

How AI agents and the human developer collaborate on this repository.
Complements the root `AGENTS.md` rules (especially: the main agent may commit
completed work locally; human review gates pushing, D-075).

Llmpalooza is a single-developer project that is meant to be consumed externally
(D-016). The process is sized for that: heavier than a personal project,
lighter than a team with maintainers. The default path from idea to push is
**one agent builds, a second agent reviews, the main agent commits locally, and
the human reviews before pushing**.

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
   or fusion matcher gated narrowly on one model's literal dimensions, head
   count, weight encoding, or fused-only layout (treat as P1), or unexplained
   non-zero fallback / missing-qualification counters at bring-up — not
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
3. **Commit & push.** The main agent commits reviewed, checked work locally on
   the current branch (D-075, owner amendment 2026-12-20), with both notes and
   the diff available for review. No other agent commits. Pushing, tagging,
   amending, and rewriting history remain gated on human review and explicit
   authorization.

The human may explicitly waive step 2 for a specific trivial change (a typo, a
doc-only status update). Agents never waive it themselves.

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

## Ground rules in brief

The full rules, with their owner dates, are in
[workflow-reference.md](workflow-reference.md#ground-rules); this is the summary
every builder keeps in mind.

- **Local commits allowed; pushing requires human review** (D-075, owner
  amendment 2026-12-20). The main agent may commit reviewed, checked work
  locally on the current branch without waiting for a separate commit request.
  Subagents never commit, and no agent pushes, tags, amends or rewrites
  history — the human review check is at push time. One squashed commit per
  reviewed plan task or sub-task; only a protocol's pre-registration (D-079)
  is committed apart. Main always builds and passes.
- **Sparks first, the workstation as overflow (owner, 2026-11-17).** Run work
  where it can start soonest; an idle Spark wins. The workstation is available,
  never preferred: builds (`native`, `cpu`, `cross`), CPU and qemu tests, every
  GPU test the RTX 3080 Ti can run (sm_86, 12 GB), lint and tool tests may run
  there under `hostlock shared --label "llmp: <what>" -- <cmd>`, which yields to
  measurements; never skip the hold to avoid the wait. GB10, large models,
  timing and each slice's final checks run on a Spark through `spark-job`. When both Sparks are
  timing-bound, compile-only checks, and the `cross` preset when the workstation is
  free, may build on the workstation under the hold (`tools/cross-run`
  runs the static test binaries on a Spark); the landing check still builds
  `spark-native` on a Spark. Job classes, timeouts and details:
  [Long runs on the Sparks](workflow-reference.md#long-runs-on-the-sparks).
- **Judgment calls are the agent's.** Thresholds and bounds come from measured
  baselines and are written down before the run they govern, never adjusted after
  a failure (D-079, D-085). The owner decides license and provenance permissions,
  pushes and load-bearing constraints. Perf checks stay coarse (D-085); nsys only
  to debug a gap counters found.
- **Subagents and models.** Give each the AGENTS.md rules, this file and the host
  limits. Cheaper models for mechanical work; the strongest for design, heavy-path
  review and challenge, and debugging. Merges and merge checks stay with the
  orchestrator.
- **Never hand off broken, never fabricate** (owner, 2026-11-02; proposed as
  D-128). Unsupported routes refuse honestly; no plan item `[x]` or support-matrix
  row "served" without an executed independent-reference comparison or recorded
  speed measurement; never loosen a bound; reviewers verify against code,
  checkpoints and actual job logs. Read the `Skipped` lines of a CTest summary
  (RE-053): a `models` test that skips because its checkpoint or artifact is not
  on that host has not run. A slice that changes the importer runs `-L models -R
  Import` on the Spark that stages the real checkpoints, and one that re-imports an
  artifact also runs `ApprovalsModels` on the Spark whose store holds every
  approved artifact; a re-import can move an approval's pinned inventory
  (2026-11-21: NORMW-2's and NORMW-3's misses).
- **Check cadence (D-084; owner, 2026-11-21).** Each slice is checked once, on its
  final merged tree: targeted tests and the `-L models -R` areas it touched. The
  shared `-LE 'models|timing'` set runs once, on the merged tree, only for a slice
  whose change reaches shared code (components, planner, kernels, runtime,
  importer); docs, tools, tests-only and model-scoped slices skip it, and it never
  runs twice a slice. The full shared set also runs at integration checkpoints
  (every 3-5 slices) and milestone closeout. The portability boundary check
  (`tools/llmp_boundaries.py`, the `smoke.boundaries` test) runs alone on every
  slice before landing (it first slipped past the per-slice checks, 88 problems by
  2026-11-17). CPU-only tests are `--shared` jobs; `models` with DeepSeek or Qwen3.8
  and `timing` tests take `--gpu`. Area-to-pattern table, the owner directions
  behind the cadence and focused optimization checks:
  [Ground rules](workflow-reference.md#ground-rules).
- **Nothing over 10 minutes by default (D-085)** unless its result is needed now.
- **Say which checks ran where**; a performance or capability claim carries its
  measurement and provenance; aggregates go in Git, raw output stays outside; a
  behaviour change carries a test (or a stated reason).
- **Streams and cleanup.** About two streams of work at once, each in its own
  worktree and Spark copy (`rsync -rlpc`, never `-a` or `-t`; never copy a build
  directory). Scratch stays out of the tree. When a slice merges, delete its
  files on every host the same day, then `sudo fstrim -v /` on each Spark; milestone
  closeout sweeps again.
- **Optimize once** (D-107): an optimization lands in the component, pattern or
  lifecycle piece it belongs to, never in one model's code. Fix the docs the change
  makes wrong in the same change; keep the upstream log current; public-surface
  changes get a decisions.md entry; external pull requests never run locally (D-061).
- **Check prior art and negative results before kernel/serving experiments:**
  alongside [optimization-inventory.md](optimization-inventory.md) and
  [rough-edges.md](rough-edges.md), query the CC0 1.0
  [`lxe/inference-optimization`](https://inference-optimization.lxe.co/) library
  (`GET https://inference-optimization.lxe.co/api/techniques?q=<topic>&hardware=<gpu>`)
  for measured techniques, hardware caveats, and rejected dead ends before
  designing new kernel, speculative, KV-cache, paging, or multi-GPU experiments.
  Treat external entries as measure-first leads, never as GB10/llmpalooza
  evidence (AGENTS.md rules 3 and 11).
- **Notes stay out of the docs**: handoff and review notes live in the final
  message and the commit.

## Where the rest lives

[workflow-reference.md](workflow-reference.md) holds the long sections:

- [Agent coordination and escalation](workflow-reference.md#agent-coordination-and-escalation)
  and [Keeping the pipeline full](workflow-reference.md#keeping-the-pipeline-full-owner-2026-11-12)
  (several slices at once, one waiting exclusive ticket per builder per host).
- [Ground rules](workflow-reference.md#ground-rules) in full, including the
  focused optimization checks, the check cadence and the cleanup procedure.
- [Compiler cache and reference builds](workflow-reference.md#compiler-cache-and-reference-builds)
  (ccache, `tools/refbuild`).
- [Long runs on the Sparks](workflow-reference.md#long-runs-on-the-sparks)
  (`spark-job`, admission classes, page-cache drop, `tools/cross-run`).
- [Model tests](workflow-reference.md#model-tests) (single cases, splitting across both Sparks).
