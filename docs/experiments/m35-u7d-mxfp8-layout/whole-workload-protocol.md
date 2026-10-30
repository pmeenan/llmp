<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prospective whole-workload layout adoption experiment

Status: **preregistered before any control or paid process.** Independent
whole-harness/protocol review and the sampler-fix follow-up are approved.
Main's merged native build passed on Spark; measurements remain unrun. This is a
new D-085 end-to-end product question. The original five-cell operator
transfer **failed permanently under its original bound**, as did the
subsequent repairs. The [original report](README.md#first-integrated-screen-rejected)
and its “repair before adoption” conclusion remain intact for that transfer.
No operator result is relabeled, omitted, or admitted by this protocol.

The new question is whether import-once removal of avoidable scale transforms
can be adopted for the declared native target plus matching MTP workload,
despite the known vector regressions, without a greater-than-10% loss in
**either completed cohort phase in any cell**. This knowingly evaluates a
different product tradeoff. It does not qualify every MXFP8 shape, another
checkpoint, another engine, engine/reference parity, larger contexts, or
joined MTP prefill. Failure leaves Split as the default and the import
candidate isolated. Passing does not rewrite the failed operator evidence.

## Frozen candidate and artifacts

Harness worktree: `codex/m35-mxfp8-whole-workload`, based on `2d3a3817` plus
`wave5-hcprep-mx-baseline.patch`, SHA256
`e8f7407486146ae80d1c420e4a8719e492f2915d5ab93c176bf35ee42dd9e9ff`.
This includes the reviewed HC preparation and original layout implementation,
with the selected named vector schedules. **No rejected pipeline kernel or
schedule override is included.** Main freezes the reviewed harness source,
complete patch, protocol commit, build receipt and executable SHA in an
append-only pre-measurement receipt. A build/API correction requires a
reviewed source receipt before timing; a changed workload or bound requires
a new prospective protocol, never an edit responding to results.

| Arm | Store | Target | MTP companion |
| --- | --- | --- | --- |
| Split | `/home/pmeenan/.local/share/llmp/u2-v1-artifacts` | `02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9` | `bb49b7da7edb78202a64f1f9ab049412a10f2a9f73eb4eef66608e81b011f263` |
| Atoms | `/home/pmeenan/.local/share/llmp/m35-u7d-mxfp8-layout-artifacts` | `0bab44e2dbf6d8b8456ef0593ff277759ef3683ef22de01b576fe2de2443692b` | `00b56ad1f8f10cb5962e301b44296891572f71ec5b4ce20f1d032f1b3399e3c4` |

Both derive from archived ModelOpt source
`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4`, revision
`925d7be6c14c6c9442ef83e8f05b5a3c39304f69`, staged assets at
`/home/pmeenan/.local/share/llmp/models/Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6`.
The authentic 47,172-entry draft list has SHA256
`ee819d2560b52ba1351acdd1c4a0244b77bb60694a7660c6363097a482b0afb5`.
No list bytes enter Git. Before running, verify both artifact receipts,
matching selected IDs and source receipts, full resolved vocabulary/settings,
and available paths on the assigned host. Retain the source/build and
installed library identities, OS/driver inventory and exact supervised job
names. Existing C1 measurements on earlier source are historical only.

## Six cells and production work

Cell order is plain C1, C2, C4, then MTP C1, C2, C4. In each cell the paid
process order is **Split-before / Atoms / Split-after**, on one exclusive
assigned Spark with the same binary and environment. Each process gets a
new, nonexistent scratch path, including separate spill/state directories;
persisted calibration is never reused between arms or control processes.

Each owner has context 512, prompt chunk 64, exactly 64 input IDs and 32
emitted greedy IDs, `stop=false`. For owner `i` (0-based), input position
`j` is `100 + ((13*j + 47*i) % 200)`. Thus C2/C4 owners have distinct,
deterministic prompts. All owners remain independently live and use the
actual Server-selected branches. `max_slots=C`; only context, prompt chunk
and max_slots are overridden. Default graphs, lookahead, HC preparation,
KV encoding, draft depth, adaptive wave policy, selected vocabulary and
native device-token publication remain enabled as production resolves them.
The stored MTP head has all 47,172 approved IDs, not the 32,768-ID diagnostic
fixture. Resolved settings and engine counters are included in every receipt.
Continuation prediction supplies the real remaining 31 target-input rows,
as the service does, without changing execution authority.

Plain prompts use `BeginPrompt`, `SetGenerationOutput`, independent initial
reuse/checkpoint steps, then compatible `RunPromptWave` calls. Prompt output
must be one device token per owner with no full head published. Generation
uses each `PromptSession::BeginGeneration` and `RunGenerationWave` over all
currently active owners until **every** owner is complete, then Finish for
every owner. No owner is dropped when a peer finishes or fails.

**Existing capability limit:** production `RunPromptWave` and `CanJoin`
reject speculative prompts. MTP therefore retains production serial prompt
chunks via `PromptSession::Advance`, all inside the cohort prefill clock.
C2/C4 MTP generation takes the actual shared `RunGenerationWave` path:
`RunSpeculative` supplies all owners to `DecodingOrchestrator::Step`, or the
unchanged adaptive policy selects its shared plain alternative. No fixture
switch disables speculation. The receipt must show prompt join count zero
for MTP, joined prompt count positive for plain C2/C4, and joined generation
count positive for all C2/C4 cells. Require an actually executed target plan
with at least C segments as corroboration, rather than treating session
array width as batching proof. Label these cells **MTP-configured/adaptive**. Report actual draft work,
including zero if the default policy chooses only plain steps; do not claim
joined speculative execution without observing it.
A refused or scalar-only joined decode blocks the experiment; do not narrow
the scope after observing it. Joined MTP prefill remains separate work.

## Paid clocks, controls and decisions

Each paid process runs one complete warm cohort, followed by three paid
cohorts. Each cohort clears every branch outside the phase clocks, then
uses the same inputs. Prefill wall time starts before BeginPrompt and ends
when every prompt session completes. Decode wall time starts before the
first BeginGeneration and ends after every generation Finish. These clocks
include all owners' real work, native waits, sampling/publication, and any
planning/capture/preparation that production performs inside the calls.
They exclude model import/load/activation, branch clear, host observation,
log serialization, full state copies, independent oracles and teardown.
Report the warm result separately, all three paid samples, and the median
of each phase's three paid samples; **do not divide cohort time by owners**.
No full-head or state-copy oracle runs between paid prefill and decode.

For every cell and separately for prefill and decode, let `B` and `A` be
the before/after Split process medians, `T` the Atoms process median, and
`M=(B+A)/2`. Require finite positive times and:

- `T/M <= 1.10`;
- `abs(A-B)/M <= 0.10`.

These coarse D-085 bounds are fixed before measurements. All twelve phase
comparisons must pass. Do not average across cells/phases, select the best
repeat, subtract known operator penalties, or claim wins from a slower
Split arm. Retain any failure/instability and stop adoption; the fixed
remaining cells may finish for diagnosis only if needed and explicitly
labeled, never to dilute a failure. A rerun cannot erase the first result.

Record per-owner steps/drafted/accepted, phase joined rows/waves/units,
speculative units/drafted/accepted/discarded, device choices and head-row
readbacks. Compare corresponding samples, not just total generated IDs.
Work must match across arms or its difference must be explicitly explained
before any speed claim; an unresolved work/policy mismatch blocks adoption.
The warm round does not excuse a workload mismatch in paid rounds. Print
actual resolved settings and runner lookahead/graph counters so adaptive
policy or preparation changes are visible. Timing alone is not correctness.

Use **separate `control` processes with fresh scratch**, before paid timing,
for each cell and each layout. Each performs full-head/device/full-head/device
cohorts, with no performance result admitted from these processes. Require:

- exactly 32 IDs per owner, no stop/cancel, deterministic repeat token and
  history digests, and history equal to prompt plus all but the pending last ID;
- full finite prompt heads of the actual head width, with repeated and
  cross-layout full-head digests matching;
- complete initialized state hashes per owner and stage (target, drafter,
  retained features/carry) at prompt completion and generated completion;
- a full finite continuation head after consuming that owner's pending last
  ID, plus the complete initialized continuation-state hash;
- full-head/device equality for these tokens, histories, initialized states
  and continuation heads inside each process, and matching control digests
  between Split and Atoms. Paid tokens/history must match these controls.

Device publication intentionally produces no prompt full-head digest; its
independent full-head arm supplies that oracle. Do not disable device tokens
in the paid arm to obtain full heads. These are deterministic semantic
controls against the split implementation, not an external model-quality
oracle. Any mismatch is retained and investigated before adoption.

## Transform and memory evidence

After all paid samples, the harness writes `SCRATCH/plans.jsonl` outside
clocks: typed program records and plan shape, stage, segments and eager-run
count. A cache entry alone is not execution proof: `eager_runs>0` on a
successfully completed process proves that program ran, while a capture or
lookahead-only entry is identified separately. Inspect corresponding
executed C64 prompt/target plans for the 312 bulk MXFP8 matrix scale
transforms, their layout-bearing source records and workspace bindings.
Atoms must bind retained encoded scale parts directly, removing those
`llmp.mxfp8.swizzle` programs and their temporary scale planes. Split tails
(the 72 N48 matrices) remain eligible for their existing transform; do not
claim all transforms disappeared. If final retained plans do not supply
sufficient executed evidence, obtain a bounded untimed execution observation
before deciding; absence from a cache is not proof of removal.

Report independently:

1. `required_activation` and `required_pool`: runner's exact setup needs;
2. `rounded_activation` and `rounded_pool`: runner's extent-rounded shared
   workspace prefixes, not a claim about savings in physical residency;
3. deduplicated physical weight extent bytes and currently resident weight
   bytes (catalog descriptions read on its scheduler thread);
4. catalog physical occupancy at completed-decode boundaries;
5. the existing 20ms MemAvailable sampler's **sampled system-availability
   drop**: immediately after each Reset, capture `low()` as that phase's
   baseline; at completed prefill/decode, snapshot `low()` before observation
   allocations or reports. Report `max(baseline-low, 0)` and both raw values.
   `start()` retains the sampler's construction baseline and is not a phase
   baseline; `peak()` therefore is not used. Zero raw readings mark the
   observation invalid, not an established zero memory cost. Reset uses an
   atomic store and the polling thread lowers the atomic minimum with CAS;
   there is no lock, epoch or sampling barrier between reset and polling.
   A poll may straddle a phase boundary and short peaks can be missed. This
   is approximate whole-system availability, not exact process RSS, managed
   resident backing, or a continuous catalog high-water count. Compare like
   phase/rounds and retain background drift and these precision limits.

Zero **layout-attributable** weight payload, shard, and resident-weight
backing growth is required; no duplicate scale plane, widened persistent
weight plane, or per-prefill replacement scale workspace is allowed for the
relaid bulk. Required workspace reduction does not imply extent rounding
or total model peak reduction. Report a zero or unproven peak change as such;
never infer one from a missing tensor. If memory evidence is incomplete,
qualification remains incomplete rather than claiming a peak saving.

The existing authenticated size receipt is not total disk equality:

| Item | Split bytes | Atoms bytes | Difference |
| --- | ---: | ---: | ---: |
| Target encoded payload | 103,799,140,484 | 103,799,140,484 | 0 |
| Target shards | 103,810,203,648 | 103,810,203,648 | 0 |
| Target listed files | 103,851,897,912 | 103,864,742,595 | +12,844,683 |
| MTP shards | 1,838,751,744 | 1,838,751,744 | 0 |
| MTP listed files | 1,885,211,920 | 1,885,214,562 | +2,642 |

The target increase retains four authenticated author documents (chat
template, generation config, tokenizer, tokenizer config); the companion's
increase is metadata/spec. Both are independent of zero-growth scale
relayout. Retain the per-file/source receipt audit with this itemization;
never describe total storage as unchanged. The measured import costs remain
497.76s target and 16.03s MTP, not newly measured adoption costs.

## Execution and receipt sequence

No host is assigned at registration. Main grants one explicitly; do not
sync either warm copy before that grant. Source sync uses checksum rsync
with `.git`, `/build`, `.env` excluded; never copy build directories.
Build only `llmp_model_layout_bench` with the installed `spark-job --shared`
under a 600s cap, positively wait, and retain compiler/build identity.
Run focused API/lifetime/native controls only under the assigned lock. No
local heavy work and no secret-file reads.

After independent review and main's protocol-only commit, append actual
source/executable SHA, assigned host, host inventory and planned exact job
commands to the receipt **before controls or paid performance commands**.
For each control/paid invocation use the ordinary native executable:

```text
~/.local/bin/mise exec -- build/spark-native/benchmarks/llmp_model_layout_bench STORE TARGET DRAFTER_OR_DASH NEW_SCRATCH ASSETS OWNERS control
~/.local/bin/mise exec -- build/spark-native/benchmarks/llmp_model_layout_bench STORE TARGET DRAFTER_OR_DASH NEW_SCRATCH ASSETS OWNERS paid
```

Each invocation runs alone inside installed `spark-job --gpu`, at most
600s, with positive wait. Use C=1,2,4 and the exact artifact table above;
never reuse scratch. The initial estimate is 1–6 minutes per invocation
(load plus four short cohorts), an estimate rather than current evidence.
If it exceeds the cap, retain timeout/progress and stop; no silent extension,
shortened generation, fewer owners, or recycled warm process. State controls
may be costlier than paid work; a timeout is not a performance result.

Write one aggregate row per cell/phase containing B/T/A, ratio, movement,
work-count comparison and pass/fail; link all raw receipts outside Git.
Preserve the rejected operator and repair rows alongside the new product
result. Main owns the final integrated native/shared checks, model guards,
reviewed adoption decision and any code commit. This protocol authorizes no
adoption by itself.


## Main registration receipt — 2026-10-30

The source is main `53299cc0c53e` plus the original MXFP8 layout candidate,
the reviewed standalone Sinkhorn candidate, and the reviewed workload
harness/sampler fix. The source is deliberately registered before those
production changes' final adoption commits; a Git HEAD on a warm Spark is
not its source identity. The complete pre-registration diff is retained at
`/tmp/llmp-m35-orchestrator-W5cvJM/wave6-pre-workload-complete.patch`, SHA256
`1803299ddd6a3c3bfb80b4392c11b9264ff24bed1a8ad8f2e93b7c02d403e1d6`.
The 1,485-file non-document source manifest is retained alongside it as
`whole-workload-full-source-manifest.json`, SHA256
`36434f00b6f53293da8f9a2404ff3a30954c69ce1647c152baa1cc009292995c`.
Every entry matched Spark immediately before this registration. No rejected
pipeline experiment is included.

The main merged native build `m35-wave6-main-build-a` completed successfully
with a positive installed wait. On Spark, the built
`build/spark-native/benchmarks/llmp_model_layout_bench` has SHA256
`c6cb4fa2d7dee2cfaf41b47ae0bcbc948a956b9042a7d82c076aced412166f5b`;
`build/spark-native/llmp-receipt.json` has SHA256
`6b1098c39e36e5f96e2c278b2df1e30dc6335ca053fe945c65b674a1d7b23087`.
The harness source has SHA256
`0b0337b6824b0b460f4266daefa86eb87a5de2bbd892bfb26051d43a01bd1458`.
The host reports Linux `7.0.0-1019-nvidia`, AArch64, NVIDIA GB10 and driver
`580.178.04`. Installed library identities and artifact/source/vocabulary
checks are recorded with the first invocation receipt before it starts.

Spark is assigned for these cells **after** the currently supervised merged
Sinkhorn checks release it. No control or paid process may overlap those
checks. The controls run in the declared six-cell order, Split then Atoms
per cell, with the exact CLI above and a fresh path for each invocation.
Only after semantic, work and execution evidence is inspected do the paid
Split-before / Atoms / Split-after triplets run in the declared order.
Every invocation has its own installed GPU-exclusive job, 600-second cap,
and positive wait. Main records the exact job names, expanded arguments,
source/binary identity recheck and new scratch paths before launch. This
registration changes none of the bounds or stop conditions above.

Main also passed changed-source formatting, REUSE/header checks (2,663
files), portability boundaries (744 files), and all 49 freshly rebuilt CPU
lowering tests under the workstation's shared host lock. These establish
build/source hygiene, not workload adoption. Both merged native builds
passed; the shared and affected-model checks remain in progress at
registration. No historical timing is admitted as a result of this receipt.
