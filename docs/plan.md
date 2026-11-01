<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Plan

**This is a living document.** Milestones will be re-scoped, re-ordered, split,
or added as planning conversations and findings come in. That churn is
expected; what is *not* allowed is silent change. Update scope and progress
here as work lands. Only consequential choices that change a load-bearing
constraint or are expensive to reverse get a decision-log entry; routine
scope, ordering, and implementation changes do not (AGENTS.md rule 1).

Check a box only when the item is done and verified; partially done items stay
unchecked, optionally with a note. When a milestone exits, its section shrinks
to a short summary and its task-by-task history moves to a record beside this
file ([M0](m0-record.md), [M1](m1-record.md), [M2](m2-record.md), [M3](m3-record.md), [M3.5](m35-record.md), [M3.6](m36-record.md)).

**Status legend:** `pending` · `in progress` · `done` · `parked`

## M0 — Plan the plan  `done`

Ran 2026-09-20 to 2026-09-23 and exited on the owner's approval of the plan.
M0 turned the [design brief](ideation.md) into the vision, the triaged feature
matrix, the approved architecture and decisions D-001–D-069, and gathered the
evidence they rest on: toolchain, VMM, I/O and interconnect spikes on the
Sparks; the llama.cpp, EXL3, image and MiMo reference runs; the measured A→B→A
reference cycle; the paging-feasibility study; and the v0 artifact layout
study. The [M0 record](m0-record.md) keeps each task's outcome, evidence links
and caveats. Everything M0 left open is owned by the milestone exits below.

## Milestone ladder

Rewritten from the provisional ladder at the end of M0 (2026-09-23; see the
[M0 record](m0-record.md)), then re-sequenced after M2 by the owner on
2026-09-27 (D-087): the fast full model swap, the owner's first real work,
comes first, on one Spark at M3 and on two at M4, and everything after moved
back two places (the old M3 is M5, M4 is M6, M4a is M6a, and so on to M8,
now M10). After the swap work the order is by risk: one resident model end
to end, with the importer and the full front door, at M5; the first useful
product at M6 (A→B→A with retention); configured placement at M6a;
demand-paged MoE with the first daily-driver models at M7; sharding under
pressure and failure at M8; performance and the remaining decoding modes at
M9; and the remaining product scope with the first tagged release at M10.
On 2026-10-08 the owner inserted M3.6, one engine of shared components,
ahead of M3.5's remaining work, which was parked until M3.6 exited (done 2026-10-17, D-107; see the [M3.6 record](m36-record.md)).
Each milestone leaves a usable, testable result. None has a promised date.

| Milestone | Result | Needs |
| --- | --- | --- |
| M1 Bootstrap | Pinned SDK, builds, local check gate, package skeleton, confined-job proof | M0 (done) |
| M2 Resource core | Catalog, admission and leases on a fake backend and a Spark; the backend proof settles the operation contract | M1 (done) |
| M3 Single-Spark fast swap | DeepSeek V4 Flash, Qwen3.8 Flash Next and Qwen-Image-2.1 swap A→B→A on one Spark, aiming at ~10 s to first token, as correct, fast and lean as their references | M2 |
| M3.5 Model families | The core engine runs the major open model families, MoE and dense (Gemma, Llama, MiMo and the other top-tier families), each correct, as fast as its reference and flat with context, before the system is built around it; image, video and audio file inputs on the models that take them, decision models over the Jev API, and image, video and speech generation routes (D-101); `done` (2026-11-01), see the [record](m35-record.md) | M3; parked 2026-10-08, resumed on M3.6's exit |
| M3.6 Engine components | One engine of shared components over llmpalooza's own graph IR: the format layer, one runner and serving adapter, the native importer, every current model migrated within 1% of its current speed, and capability-driven optimization/normalization without checkpoint pins (D-107 to D-110, D-123); `done` (2026-10-17, R14–R19 completed 2026-10-20), see the [record](m36-record.md) | M3 |
| M4 Two-Spark fast swap | GLM-5.3 Flash, then DeepSeek v4.1 Flash, sharded over both Sparks in the same cycle, with their image (and GLM's video) inputs | M3.5 |
| M5 One resident model | Importer, verifier, the three client protocols plus the Gemini API and code completion, TLS and management on the small fixtures | M4 |
| M6 First useful product | A→B→A with partial retention; switching policy chosen from measurement | M5 |
| M6a Configured placement | Conductor, enrolled nodes, whole-model placement and routing | M6 |
| M7 Demand-paged MoE | Exact expert paging; Gemma 4 and Ornith as daily drivers with reasoning and constrained output (their resident bring-up is M3.5's) | M6 |
| M8 Sharding under pressure | Sharded execution correct under asymmetric pressure, cancellation and failure, with coordinated admission | M6a, M7 |
| M9 Performance | D-036's benefit target on a library larger than memory; the remaining speculative and diffusion decoding | M7; M8 before exit |
| M10 Product and release | Dashboard, remaining API scope, signed apt repository, first tagged 0.x release | M9, for the release |

How to read the milestones below:

- **Exit criteria are the contract.** Scope lists say what a milestone
  builds; its entry work refines them into tasks. An exit criterion changes
  here, visibly and with the owner, never by drift.
- **Detail lives in the linked designs.** Where a gate cites a matrix or an
  acceptance section, every row that section assigns to the milestone is
  part of the gate.
- **Evidence rules apply to every gate.** Thresholds are declared before the
  measurement they judge, and inconclusive comparisons do not pass (D-036).
  Every result names the check tiers and hosts that produced it (D-061,
  [workflow.md](workflow.md)). No performance gate is met by giving up
  correctness.
- **Clean up at close.** Closing a milestone includes deleting its work files
  on every host used ([workflow.md](workflow.md), "Clean up when a milestone
  closes").
- **Heavy path.** Work in a [blast-radius area](workflow.md#blast-radius-changes-get-the-heavy-path-by-default)
  passes its adversarial challenge before the milestone exits.
- **Support is earned per checkpoint.** From M3 the
  [support matrix](model-support.md) records
  what each exit validated; a milestone exit names its configurations.
- **Release.** The first tagged 0.x release (an owner-signed tag, D-062) is
  cut at M10's exit, after every milestone has exited (owner, 2026-09-23). The
  repository is already public (D-061); until then it carries only `-dev`
  builds.

## M1 — Bootstrap  `done`

Ran 2026-09-23 to 2026-09-24 and exited on the owner's word. M1 built the
pinned SDK and its reference container (D-070), the CMake presets and build
tasks, the source lock with GoogleTest and toml++ (D-057, D-073), the local
check gate (`check`, `check:full`, `check:spark`; D-061), license and
provenance records (D-071), versioning (D-062), `llmp doctor` (D-072), the
node configuration and storage-role checks (D-073), and the arm64 package
with `llmp-runtime`, `llmp.service`, crash handling and confined jobs in
delegated cgroups (D-074), validated on `spark`. The
[M1 record](m1-record.md) keeps each item's outcome, verification and
hand-offs. What it handed on: the GPU, VMM, I/O and ARM stress suites in
`check:spark`, a system-call filter with io_uring, and a single reaper for jobs
started from other threads (M2; the last two moved to M5); front-door, TLS and switching-policy keys
(M5, M6); the importer on the confined-job mechanism and spill file names
(M5); cluster-member checks of credential files and enrollment records
(M6a); drain-before-restart upgrades and the apt repository (M10).
Milestone numbers here follow D-087's renumbering.

## M2 — Resource core and backend proof  `done`

Ran 2026-09-24 to 2026-09-27 and exited on the owner's word. M2 built the
resource core: the catalog, commitment ledger, LRU victim baseline and
materialization planning (D-006, D-007), admission with D-069's pauses
(D-050), D-048's task lanes and scheduler loop, and the providers with
their fakes, CUDA VMM and io_uring (D-026). Its backend proof (P0–P6) ran
GGML's and ExLlamaV3's kernels under llmpalooza's dispatch (D-077, D-080),
selected by plan (D-053), with cuBLAS on a llmpalooza handle (D-076): native
Qwen2.5-0.5B FP16 matches the bridge bit for bit and both EXL3 fixtures
match their approved record and bounds, paged at disk speed through a
host-VMM landing zone into device VMM (D-081), evicted, written back,
restored and relocated bit-identically, FP16 and EXL3 alternating on one
node. D-086 records the operation contract; D-033 is retained; D-068's
shapes are expressible; the `native` build also targets discrete `sm_86`
GPUs (D-082); and D-085 made performance and memory coarse end-to-end
checks, so BP-F2 did not run. The [M2 record](m2-record.md) keeps each
item's outcome, evidence and caveats, and the gate. What it handed on,
in D-087's numbering: BP-F4's per-token host cost, the D-033 handoff of an
evicted model's backing, and ReconGemm's descriptors prepared once per
bound GEMM (the swap work, M3 and M4); end-to-end parity of each engine
with its reference on the small fixtures (BP-F3), the importer,
suballocation with state blocks, D-050's moved rows (suballocation holes,
stalled-client termination, every queue full at once, capacity-loss
injection), and M1's io_uring system-call filter and single job reaper
(M5); victim selection on a miss, spill as retention with D-055's spill
format, the cohort pause with several paused peers, fork and
copy-on-write, cached-state promotion and fast-swap validation on the
discrete GPU (M6); the runtime closure-excess check (M7); repeated
speculation with prefetch (M9); and, with no milestone yet, `spark-native`
sanitizer presets and the EXL3 memory outside the catalog in the paged
harness.

<a id="m3--single-spark-fast-full-swap--in-progress"></a>
<a id="m3--single-spark-fast-full-swap-in-progress"></a>

## M3 — Single-Spark fast full swap  `done`

Completed 2026-10-04. DeepSeek V4 Flash, Qwen3.8 Flash Next and
Qwen-Image-2.1 execute natively with prepared swaps, paging, saved state
and stable-address graphs. The final 32-row/six-pair swap table passes
with a worst prepared LLM swap of 9.853 s against the 20 s bound. Both
LLMs batch chat and literal completions, and pending model switches
time-slice cohorts with exact resumed continuations. Standard-client,
long-context, numerical and memory controls pass in their named scopes.

The owner accepts remaining Qwen/DeepSeek speed gaps and defers further
tuning to **M9's full-engine optimization pass** (2026-10-04), preserving
correctness, memory and swap bounds. No speed miss becomes a parity claim.
The [frozen M3 record](m3-record.md) retains all task history, evidence,
exceptions and later work. Focused workstation, Spark and ARM package
checks pass; whole shipment tiers remain owed before publishing a package.

<a id="m35--model-families--in-progress"></a>
<a id="m35--model-families-in-progress"></a>

## M3.5 — Model families  `done`

Completed 2026-11-01 (parked 2026-10-08 for M3.6, resumed 2026-10-17). Built on
the shared component engine over llmpalooza's graph IR (D-107 to D-110, D-121 to
D-127): the M3.6 review follow-ups (R1–R19), the physical memory modes
(`dedicated` and `shared`, D-124), the generality follow-ups U1–U8 and U10
(engine seams, v0 removal, one generic mapping-driven import route D-125,
component numerics as data per device D-126, front-door/scheduling seams, the
checked IR trait table, capability-driven kernel selection without family shape
whitelists U7a–U7d, and image pipeline recipes as data D-122), the F1–F20
foundation fixes, and the pager foundations (lazy handoff, internal shared
partial-weight foundation, handle reserve and device zero-fill).

The shared engine admits, imports and runs the major open dense, MoE and hybrid
LLM families (`Qwen3.5` dense and MoE, `Qwen3.8` ModelOpt NVFP4/MXFP8, GGUF and
MLX 4-bit with the 47,172-ID `Q4_1` selected MTP draft head, `Nemotron-H` and
`Nemotron 3.5` Mamba2/NoPE/LatentMoE, `Kimi Linear` KDA, `GLM-4.7/5.1` and
`Mistral Small 4` MLA, `GPT-OSS`, `MiMo-2`, `Llama 4 Scout`, `Muse Glimmer`,
`Qwen3-Next`, `LFM2.5`, `MiniMax-M2.7`, `Tiny-Aya`, `Phi-3.5`, `Command-R`,
`Gemma 2/3/4`, and 1-bit/2-bit `Bonsai`), quantization formats (`GGUF`,
`safetensors`, `MLX affine`, `AWQ`, `GPTQ`, `compressed-tensors` asymmetric and
symmetric `pack-quantized`, `NVFP4`, `MXFP4`, `MXFP8` with CSF scale
compression, `EXL3` integer rates 1..8 and half-bit rates 2.5/3.5/4.5 bpw with
row-invariant linear and grouped mixed-width MoE, plus the `Humming` GB10
screen), and speculative drafters (`EAGLE-3`, `DFlash2`, `MTP`, `LiLiCorr`,
`Gemma 4` centroids, `Muse-Glimmer`, and confidence-budgeted verification).
Multimodal vision, audio and embedding encoders (`Qwen3-VL/Omni`, `Gemma 4`
Vision and Audio Conformer, `SigLIP`, `Llama 4`, `Pixtral`, `GLM-Vision`,
`DeepSeek` N-layout, `EmbeddingGemma 2`), `Clef` / `Clef-flash` / `Clef-omni`
decision models over `POST /v1/systemone`, speech synthesis (`Breeze-TTS-2`,
`Kokoro-82M` native G2P, `Qwen3-TTS` 12Hz) over `/v1/audio/speech` and
`/v1/audio/transcriptions`, image and video diffusion (`Qwen-Image-2.1`,
`Ming-Image-0.1-Design` RGBA, `MiniMax-H3` video), Stable Diffusion WebUI
routes, `/v1/messages` (Claude Code profile), 10-family tool-call grammars, and
the stdio MCP media server (`llmp mcp-media`) are qualified.

The [frozen M3.5 record](m35-record.md) retains the full task history,
Scope text, experimental reports, Qwen3.8 TensorFold quality isolation and
selected draft-head re-measurement, exit-criteria evidence and work handed on;
[model-support.md](model-support.md) records every supported family and profile.
Handed on: U9 (`Partitioning and per-model residency`) to **M4** entry;
the standalone artifact verifier and whole shipment tiers (`check:full`,
`check:spark`) to **M5**; adopting partial eviction as ordinary serving's
default once cold first-arrival beats full swap to **M6**; demand-paged MoE
experts to **M7**; and remaining speed tuning to **M9**.

## M3.6 — Engine components  `done`

Initial migration completed 2026-10-17; post-review capability-unification and
defect-fix slices R14–R19 completed 2026-10-20 (D-123, listed under
[M3.6 review follow-ups](#m35--model-families--in-progress) above and below).
Every model M3 served (Gemma 2, Gemma 3, Gemma 4
26B-A4B and 31B with their assistants, Qwen3.8 native with MTP and GGUF,
DeepSeek V4 Flash with DSpark, Qwen-Image-2.1) and the Qwen2 FP16 and EXL3
fixtures run from a stored spec on one engine of shared components over
llmpalooza's own graph IR, within the matched 1% speed gate of the frozen
`1facc957` baseline, bar the accepted exceptions listed in the record. The format layer keeps
weights in their source encoding and decodes on-chip, the native importer
publishes format-v1 artifacts from every migrated model's verified source,
serving is v1-only with approval as data (D-118), the legacy runners,
plans, graph builders, bindings and serving classes are deleted, and the
Python importers are out of the production path. The [M3.6 record](m36-record.md) retains the task history,
the exit criteria with their evidence, the owner's decisions, the accepted
exceptions, the classified review follow-ups and the work handed on. The
design is [engine-components.md](engine-components.md); the protocol and
baselines are [m36-baselines](experiments/m36-baselines/README.md) and the
final verification [m36-final](experiments/m36-final/README.md).

Goal (the owner, 2026-10-08; D-107 to D-110): replace the per-family
runners, plans, graph builders, bindings, serving classes and Python
importers with one engine of shared components over llmpalooza's own graph IR,
so every optimization, format and platform is written once and every model
benefits. Take the architecture hit now, before more families, formats or
platforms.

**Entry:** owner direction of 2026-10-08. M3.5 was parked at `cc70d69`; its
open families, formats and pipelines resume on this engine.

**Scope** (every box's sub-tasks, with their commits and reports, are in the
[record](m36-record.md#task-history-by-slice); the original nested scope text
is [retained there](m36-record.md#retained-scope-history)):

- [x] **Design and decisions:** [engine-components.md](engine-components.md),
      D-107 (components, IR, execution, partitioning, migration gate),
      D-108 (formats), D-109 (importer), D-110 (platform order); M3.5's
      transfer item retired with its [mapping](engine-components.md#retired-transfer-items).
- [x] **Baselines and the 1% protocol:** the matched, bookended protocol and
      the frozen `1facc957` baseline (`1facc957-fixed` with the DSpark
      cohort and swap-table continuation fixes), harness `tools/speed_gate.py`
      ([m36-baselines](experiments/m36-baselines/README.md)).
- [x] **Reference-model quality and numerical recovery** (owner, 2026-10-12):
      the numerical-policy audit, the shared teacher-forced scorer, the
      same-quantized-checkpoint references (Mia's vLLM for Qwen native, the
      old arm's per-target losses for Qwen GGUF and DeepSeek), image output
      pins per implementation, and the quality rules and bounds of the final
      verification ([audit](experiments/m36-numerical-audit/README.md),
      [m36-final](experiments/m36-final/README.md)). Comparisons against the
      original unquantized models are not required for same-quantized-model
      qualification and were not run; they stay optional for closer-to-original
      claims (M3.5, per family).
- [x] **Format layer** (D-108): encodings and layouts, CPU reference decoders,
      the fallback ladder, CUDA block decoders under shared vector, matrix,
      grouped and GLU templates, the `sm_86` proof, the EXL3 trellis through
      the same layer, and lossy state encodings end to end as a per-alias
      setting (`kv_cache_encoding = "q8_0"`, D-117) on every migrated LLM with
      its long-context quality measured (K1,
      [q8-state.md](experiments/m36-numerical-audit/q8-state.md)).
- [x] **Shared slot lifecycle, one runner interface, one serving adapter per
      pipeline kind**, with decoding modes over any number of drafters, tested
      on the fake backend with two drafters.
- [x] **IR and planner** (D-107): the op set, construction from a spec, fusion
      patterns covering the selected fused paths (the image's included), implementation
      selection, activation placement, lowering and plan keys, a CPU reference and
      fake-backend tests for every component.
- [x] **Partitioning in the planner:** TP, PP, EP and mixed layouts chosen by
      modelled traffic; equivalence on four or more fake devices. Two-Spark
      execution is M4's.
- [x] **Migrate Gemma2 and Gemma3**, then delete their runners, plans, graph
      builders, bindings and serving classes (G1).
- [x] **Migrate Gemma4** 26B-A4B and 31B with their assistants (G2).
- [x] **Migrate Qwen3.8**: native NVFP4/MXFP8 with MTP, and GGUF (G3), the
      legacy runner deleted. Open from it, moved to **M3.5**: the split NVFP4
      experts' own fast products (a grouped vector product for decode rows and
      the block-scaled grouped GEMM over split scales), and a relayout of
      MXFP4/MXFP8 routed experts and dense NVFP4 linears.
- [x] **Migrate DeepSeek V4 Flash** with DSpark (G4), the legacy runner, plans
      and graph builder deleted (G4d).
- [x] **Migrate Qwen2 FP16 and EXL3 fixtures** (G5): shared components and
      selected-operation lowerings, unserved, no speed baseline; the legacy
      executors deleted.
- [x] **Native importer** (D-109): readers for GGUF, safetensors with
      `config.json`, MLX, EXL3 and diffusers pipelines (Qwen-Image as a v1
      composition), architecture mappings, folds and relayouts recorded in the
      artifact, the v1 format (D-113), `llmp import` from the verified archive
      or a staged copy (D-114, D-116), every migrated model re-imported and
      admitted by an approval row (D-118), the adversarial challenge (N6).
      Moved to **M3.5**: the family-specific native readers (Qwen3.8's ModelOpt
      and MLX normalizers and the CLI's dispatch to them) generalized into
      mapping-driven normalizers when Nemotron NVFP4 brings a second ModelOpt
      model; MLX serving qualification (the checkpoint imports and is admitted,
      not yet qualified for serving); a Qwen3.8 drafter with another head list.
- [x] **Qwen-Image-2.1 onto the shared blocks**, with qualified numerical
      choices: the complete shared generation core, request-driven geometry and
      schedules, the fusions as planner patterns, the family as stored spec
      data; the legacy pipeline deleted. A stored per-geometry spec waits for
      M3.5.
- [x] **Structural techniques land once:** each technique landed in the
      component, pattern or lifecycle piece it belongs to as the migrations
      needed it, with every family's production selection reproduced and gated.
      The per-technique adoption audit against the retired transfer table was
      not run; the remaining adoptions move to **M9's** optimization pass
      ([optimization-inventory.md](optimization-inventory.md)), with the other
      performance leads (Qwen3.8 MTP activation sizing, about 12 against 9 ms
      of planning per new shape, the roughly 0.25 s workspace mapping in a
      Qwen3.8 swap, the decode-template leads).
- [x] **Persisted state and settings:** shared kept-state identity bound to the
      spec and the prepared execution identity, spec-bound calibration, and
      settings, applicability and defaults derived from the spec and its mapping
      (R1, `e3d7be83`; serving from data, `47cde2ed`, `d918ada4`); no
      per-architecture selector remains.
- [x] **Post-review capability unification and defect fixes (D-123, R14–R19):**
      fix the concrete IR, planner, component, spec, format, engine, importer
      and gate-tool defects found in the post-R13 review (R14, `575b04a4`); replace
      SHA-256 and geometry pins in `AdmittedNumerics`, `AdmittedImageNumerics`,
      `AdmittedPolicy` and `ResolveSettings` with capability-, format- and
      mapping-driven rules (R15, `c0cdf812`); replace family-specific dimension and `sm_121`
      whitelists in GGML capabilities, the on-chip decode ladder and EXL3 with
      true hardware/algorithmic predicates (R16, `d1356730`); unify attention placement,
      norm encodings, hybrid layer mappings and the 1D/4D spatial/token bridge
      (R17, `8936e175`); generalize parameter folds across `F32`/`F16`/`BF16`,
      role-driven `RelayoutExpertTables`, MLX MTP drafter normalization and
      single-pass chat boundary tracking (R18, `8b3eafdd`); and unify
      `BackingService` 2 MiB handle pooling (`RE-059`), 16 GiB workspace virtual
      reservations, base-leased routed expert closures and engine runner
      boilerplate with closeout verification (R19, `fa1d9073`).

**Exit criteria:** met, with the accepted exceptions (DeepSeek DSpark's C4 wall and the Gemma 3, Qwen3.8 GGUF and Qwen3.8 native quality tripwires), each with its evidence, in the
[record's mapping](m36-record.md#final-gate-and-evidence-mapping): one engine;
speed within 1% of the recorded baselines (final results in the
[record](m36-record.md#final-speed-verification)); quality and state against
the same-quantized references with the swap table and the Gemma near-8K
switch controls; formats and the `sm_86` proof; state encodings; import,
including the MLX admission and the adversarial challenge; partitioning on the
fake backend; and the Spark check set, with its skipped tiers named
(the shared set 2,839 of 2,839, the CPU-only guardrail 2,273 of 2,273 and the 214 model and timing tests all passed on `53c2610b`). Whole shipment tiers remain owed before publishing a
package.

**Handed on:** M3.5 resumes on this engine (below), physical memory modes first; M4 gains the deferred item
on concurrent models and a shared pageable workspace; M9 takes the
optimization leads.

## M4 — Two-Spark fast full swap  `pending`

Goal: the same cycle for models too big for one Spark, sharded across both.
Each node holds its shard on disk, and the conductor loads both shards at
once.

**Entry:** M3.5 exit (M3 exit before 2026-09-29). By entry, model-parallel artifact partitioning is
decided ([artifact-format.md](artifact-format.md#deliberately-open); moved
from M8's entry), and each model's checkpoint, recipe and baselines are
pinned and audited as in M3. That decision includes the partitioning
choice the planner costs for every MoE it places (moved ahead of entry by
the owner, 2026-10-20): expert parallelism with replicated attention (one
all-reduce a layer, at the cost of replicated attention weights) against
TP (two collectives a layer). Before entry, lift M3.6's rule that a TP
stage never mixes split and replicated layers, give DeepSeek's attention
component split options (V4.1 has one KV head, so by query heads with that
head replicated), and estimate both layouts for V4.1 and GLM-5.3 from
measured collective latency on the two Sparks and each model's weights
and state; M4 then confirms the choice end to end
([assessment](deepinfer-assessment.md#6-expert-parallelism-with-replicated-attention)).
First measure captured in-graph NCCL all-reduce at 8–64 KiB against a
minimal one-shot RDMA prototype on `spark` and `spark-b`
([Flare](flare-assessment.md#6-two-node-transport-and-the-ep-vs-tp-decision-m4-entry)).
If one-shot lands near the RDMA write latency (an estimate until that
measurement), the collective count stops deciding, and the
estimate prices bytes read per node (about 242 GB/s measured), the
expected busiest node's routed experts from real routing traces, foreign
expert slots, and paging granularity (EP keeps whole experts as paged
groups; TP splits each), using the planner's execution-cost objective,
not traffic alone. Entry also adds an intermediate-column split option
to the MoE component, without which TP cannot be expressed.

**Models, in this order:**

*Note, 2026-09-29:* the recipe moves fast; re-pin it at M4 entry. Its
2026-09-28 changes (#281 FP8 on most of the path with KDA in BF16:
decode 3.9–5.2% and 16K/64K prefill TTFT 11.5–12.6% faster; #292
`GLM53_MODEL_PRESET=dense-h3`: dense EXL3 "H3" targets with matched
6-bpw DFlash2 drafts, up to 16% decode, estimated; all
creator-reported, @plotarmordev on X) are techniques to study: whether
the FP8 split is a default or a quality mode under D-085's note, and
quantized drafters matched to EXL3 targets (M3.5's EXL3 work).

1. **GLM-5.3 Flash** (`MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks@c1b7d4c`;
   EXL3 at about 4 bpw, TP2, about 80 GiB of weights per node,
   creator-reported): KDA linear attention, DSA sparse MLA with an indexer,
   mHC, and 288 routed experts.
2. **DeepSeek v4.1 Flash** (Mia's EXL3 at 2.9 bpw, TP2, 99.5 GiB of weights
   per node, creator-reported): a 552B encoder-decoder with CSA2 attention
   and a hierarchical indexer, which no GGML code covers. Its ~190 GiB of
   Engram lookup tables may stay row-paged from each node's SSD (D-035).
   *Owner update, 2026-10-17:* target the updated
   [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
   (MIT), a "minor update" of V4.1 Flash with substantial reasoning, coding,
   agentic and visual gains and shorter outputs; the card names no
   architecture change (1M context; FP8/BF16 safetensors; it reports 763B
   parameters, which may count the Engram tables). At entry: confirm the
   architecture matches, pick a 1017 quant that fits two Sparks (Mia's EXL3
   if re-made from 1017, else one of the card's linked quants) with its
   same-format reference, and keep the original V4.1 Flash only as a
   fallback if no 1017 quant fits.
   *DeepInfer, 2026-10-20:* DeepSeek's own engine runs 1017; its
   [assessment](deepinfer-assessment.md#v41-flash-as-deepinfer-implements-it)
   lists the shapes V4.1 adds over V4 Flash. Each lands as a parameter or
   capability of a shared component, never a V4.1 path (D-107;
   [generalization](deepinfer-assessment.md#generalization)): compression
   ratio, position embedding and overlap as compressor parameters, the
   indexer's key source, head count and transform as parameters,
   cross-layer KV and top-k sharing as graph edges any mapping may
   declare, hierarchical candidate blocks as an indexer stage, YOCO
   consumer layers as a mapping of shared KV sources, shifted
   hyper-connections as an HC variant, Engram as a token-keyed row-table
   component, a per-modality routing bias, and DSpark stored as `mtp.*`
   through the existing drafter mapping.

*Owner addition, 2026-10-16:* a second GLM-5.3 Flash quant,
[`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local)
(NVIDIA Open Model Agreement over GLM's MIT license; recorded, never
blocking, D-087), served in the same cycle as the EXL3 target (AGENTS.md
rule 11: every quant runs). It is ModelOpt QAD: NVFP4 routed experts,
MXFP8 decoder attention, NVFP4 MTP experts with BF16 activations, and a
vision tower (MXFP8 attention, NVFP4 MLP and merger). It uses the same
lossless compression of NVFP4 scale factors (probably CSF, as
[Flare](flare-assessment.md#1-nvfp4-scale-compression-csf-for-fp4-local)
describes it; unconfirmed)
as M3.5's
[Qwen3.8 FP4-Local](m35-families.md#owner-requested-addition-qwen38-flash-next-fp4-local)
(that work lands first and is reused here). The card validates two DGX
Sparks over ConnectX with an FP8 KV cache to 2M tokens (about 166 GiB of
weights, creator-reported). Reference: the card's community vLLM
configuration, or the latest TensorFold if it supports the checkpoint at
M4's entry re-pin.

**Oracles and comparators,** under M3's rule (cross-quantization is speed
and memory only):

Also study and measure the owner's additional
[Kindling GLM reference](m4-references.md), pinned provisionally on
2026-09-29. Its NVFP4 TP2 recipe is a speed/memory comparator for the
EXL3 target; re-pin and audit it at entry, and distinguish its dense-layer
requantization from optimizations at unchanged quality.

| Model | Correctness oracle (same format) | Performance comparators | Cross-quantization (speed and memory only) |
| --- | --- | --- | --- |
| GLM-5.3 Flash | Same-format EXL3 configuration, re-pinned at entry | Latest TensorFold where the EXL3 layout matches; Mia's configuration | TensorFold (MLX affine) |
| DeepSeek v4.1 Flash | Mia's configuration | Mia's configuration | none |
| GLM-5.3 Flash FP4-Local | The card's vLLM configuration, or TensorFold if it supports it at entry | Same; the EXL3 target's results; Flare at TP2 if its CSF-QAD checkpoint is the same weights, its default quality trades stated ([assessment](flare-assessment.md#as-a-comparator)) | none |
| Flare's pinned GLM-5.3 CSF-QAD and DeepSeek V4 Flash lossless-CSF (M3.5's comparator item) | none: Flare's FP8 KV and 4-bit prefill activations make it a speed and memory comparator only | Flare at TP2 on the same checkpoint, quality trades stated | none |

**Scope:**

- [ ] **Provenance and licenses:** re-audit the GLM recipe if its baseline
      moves past the pin (HEAD is 65 commits ahead); record the GLM
      checkpoint mirror's license and the DFlash2 drafter's (CC BY-NC-ND
      4.0) for information (D-087); Mia's E3 and cooperative MoE kernels
      (AGPL or mixed, D-080); and whether Mia's ExLlamaV3 revisions'
      formats match our `6b84a21`.
- [ ] **Baselines:** Mia's two-Spark configurations and TensorFold, run by
      us, measured as in M3. Refresh TensorFold at M4's entry and exit
      under [reference comparisons](reference-comparisons.md).
- [ ] **Conductor, minimal** (pulled from M6a): one configured two-node
      topology that loads both shards at once and runs each phase on both
      ranks. Discovery, enrollment, cluster trust and general placement
      stay in M6a. It is development-only (owner, 2026-09-28; D-087): it
      runs over the direct Spark-to-Spark link, trusted like loopback, is
      off by default, and is documented as development-only, not a
      supported deployment. Mutual TLS (D-038) arrives with M6a (D-014).
- [ ] **Sharded execution** (pulled from M8): TP2 over NCCL with
      conductor-issued distributed phase IDs, a separately budgeted
      communication-buffer pool that honors NCCL's registration and
      threading contracts, ordered collective submission and completion
      fences, and per-step collective latency measured before bandwidth.
      Each model runs the expert-parallel or TP layout chosen at entry,
      confirmed end to end. Collectives go through a provider with NCCL
      and, if entry's measurement shows collective latency above about 5%
      of step time, a host-staged one-shot RDMA implementation, chosen per
      op and size by quick A/B (D-053); one transport per node, registered
      once at a stable address and bound by every model's graphs, so a
      swap never pays NCCL or queue-pair setup; a vocabulary-parallel
      greedy pick ([Flare](flare-assessment.md#6-two-node-transport-and-the-ep-vs-tp-decision-m4-entry)).
- [ ] **Coordinated readiness, minimal** (the start of M8's coordinated
      admission): no collective or execution of B begins until both ranks
      report ready, their shard loaded and its memory obtained. A
      preparation failure on either rank, or no report within the stated
      timeout (default 30 s, owner-adjustable), aborts the swap: the other
      rank releases or rolls back what it prepared within that timeout, no
      rank enters a collective alone, and the swap reports failure cleanly.
      Memory a rank has not confirmed released stays counted as held; no
      timeout proves reclaim. General recovery, prepare/commit and the
      broader pressure and failure matrix stay in M8. After Flare: ranks
      agree on identity (artifact digest, graph I/O schema, state-layout
      hash) and capacity (the minimum across ranks) before ready; a GPU
      collective wait is bounded (D-102's hang detection, well above any
      healthy wait) and writes an error word, so a dead peer becomes an
      error, not a wedged GPU (with NCCL, an async-error
      watchdog and `ncclCommAbort`); transport health is checked before
      completions are published; rank 0 stops first.
- [ ] **Kernels:** EXL3 MoE, the codebooks and rates these checkpoints use,
      sparse MLA decode and prefill on `sm_121`, KDA, the DSA indexer, CSA2
      and Engram row gathers, each the fastest correct implementation under
      D-053, chosen by a quick A/B. Also, as shared capabilities:
      - **Engram on the token-keyed row read-ahead** M3.5 measures and
        builds for Qwen3.8 (or, if Qwen3.8's share did not justify it,
        built here for Engram's 190 GiB tables): Engram's key function
        declared in its mapping, with the hash and gate formulas from
        M3.5's TileKernels audit and the compressed-vocabulary table built
        at import; across nodes, tables split by hash head, each node
        reading only its heads' rows and joining one all-reduce, as Flare
        does, so no rows cross nodes (a row-table split option)
        ([assessment](deepinfer-assessment.md#4-token-keyed-row-read-ahead),
        [Flare](flare-assessment.md#6-two-node-transport-and-the-ep-vs-tp-decision-m4-entry)).
      - **FP4 indexer scoring** (e2m1, UE8M0 per 32, BF16 logits;
        DeepSeek's production numerics) as an operand encoding of the
        shared sparse-scoring operation, selectable for every indexer that
        uses it (V4, V4.1, GLM-5.3's DSA), qualified per model against F16:
        the default only at the same quality, otherwise a per-alias mode
        (D-085; [assessment](deepinfer-assessment.md#5-fp4-indexer-scoring)).
      - **FP8 MoE activations and quantized all-to-all** (leads from
        [Humming](humming-assessment.md#m4-leads-fp8-activations-for-moe-and-quantized-all-to-all);
        vendor figures only): an MXFP4-expert product with an FP8
        activation operand for V4.1-Flash, an opt-in per-alias activation
        mode qualified against F16 (rule 11), measured after M3.5's MXFP4
        screen; an FP8 dispatch only as a measured input to the EP-versus-TP
        decision above.
- [ ] **Per model,** as in M3: graphs, state adapters, templates, the
      resident expert layout for EXL3 MoE, and speculation with M3's
      forced-rejection checks where the model supports it (for GLM, MTP or the
      DFlash2 drafter that Mia's GLM configuration uses, whichever is faster
      and correct; the
      nextn layers or DSpark head for v4.1). ReconGemm prepares its
      cuBLASLt descriptors once per bound GEMM (M2's hand-off).
      Two shared capabilities this needs:
      - **Confidence-budgeted verification** (M3.5's calibration screen
        decides whether the shared speculation scheduler has it by then):
        V4.1's DSpark reports its head's per-row confidence from its first
        run through the shared drafter mapping, and uses the scheduler's
        budgeting if it landed; if V4's head failed calibration, screen
        V4.1's head the same way
        ([assessment](deepinfer-assessment.md#1-confidence-budgeted-verification)).
      - **Row-liveness pruning of prompt rows** in the planner,
        generalizing T54: from the graph's own dependencies (which layers'
        KV each layer reads, windowed attention's reach, drafter taps and
        requested outputs, scores and in-prompt state snapshots), compute
        per layer the rows any later consumer needs and execute only
        those, exact against full prefill (no approximation). V4.1's
        YOCO consumer layers (20–39, about 2.5K rows at layer 20 narrowing
        to about 134 at layer 39; estimated up to about 2× long-prompt
        prefill) are the large case; trailing windowed layers after a
        model's last global layer (Gemma) are screened when it lands
        ([assessment](deepinfer-assessment.md#3-row-liveness-pruning-exact-yoco-truncation)).
        The same pass also offers an approximate mode, opt-in per alias
        and off by default (owner, 2026-10-20; D-085, AGENTS.md rule 11):
        a configured keep count replaces the exact cone, so windowed
        layers past the cut see only the kept rows (DeepInfer's YOCO
        truncation, which DeepSeek runs in production). It applies to any
        model the exact pass applies to, is qualified per model (long-
        context quality against the exact pass, and measured speed), and
        is offered only where it is measurably faster than the exact cone
        at an acceptable quality cost
        ([assessment](deepinfer-assessment.md#3-row-liveness-pruning-exact-yoco-truncation)).
- [ ] **Media inputs** (D-101), on M3.5's intake:
      - GLM-5.3 Flash's images and video: the GLM ViT (24 layers, patch
        14, 2D RoPE inside), video at 2 fps with per-frame timestamps;
      - DeepSeek V4.1 Flash's images: the DeepSeek-ViT with its 3×3
        aligner, at most 1,024 tokens an image in reading order.

      Both checkpoints keep their towers. Mia's V4.1 build says vision was
      not its validation target, and llama.cpp has no V4.1 architecture,
      so V4.1's oracle is its repository's own inference code. That code
      is now [DeepInfer](deepinfer-assessment.md), which runs only on SM100
      and Ascend: at entry, either obtain teacher-forced references from it
      on such hardware or use it as read-only reference code beside Mia's
      configuration, and say which.
- [ ] The minimal `/v1/chat/completions` serves the sharded models.
- [ ] **Concurrent models and the shared workspace** (deferred from M3.6,
      [record](m36-record.md#deferred-items-from-the-reviews)): the node's
      shared pageable workspace (activations and the GGML pool) pages with
      the active model and every model draws on it from its base, so a shared
      pageable workspace rules out two models executing concurrently on one
      node. Revisit with placement: a workspace per executing model, or
      disjoint ranges of one, before the conductor places two models' work on
      one node at once (D-019 to D-025). Also from M3.6's partitioning: a TP
      stage never mixes split and replicated layers (lifted before entry,
      per Entry), the device cap is 16, no
      embedding split by vocabulary, expert parallelism is local experts plus
      a mask plus one all-reduce (no all-to-all, no DP-attention mode), and
      the lowering's per-runner backend and stream assumptions
      ([engine-components.md](engine-components.md#partitioning)). The
      single-resident-model assumption is wider than the workspace
      (`Server::resident_`, the cohort model, one swapped model and its parts,
      `SwapBytes`, `SpillView`; the M3.6 review of 2026-10-20), and the
      partitioner is a CPU model nothing executes yet (no non-reference
      collectives; mqa, hc and ple declare no splits). M3.5's U9 (owner,
      2026-10-20) lands here before entry: `PlanKey::partition` as a digest
      of the assignment and device rank rather than a bare index,
      non-reference collectives, split declarations for `attention.mqa`,
      `hc.*`, GDN and the routing and pooling ops, rewrite rules for the ops
      `planner/partition.cc` cannot split today (`kGatedDeltaNet`,
      `kSsmConv`, `kPool`, `kIndexScore`, `kHc*`, `kRoute`), and per-model
      residency records replacing the single-model fields above.

**Exit criteria:**

- **Swap time,** as in M3 across both nodes, with its owner-adjustable
  defaults:

  | Item | Rule |
  | --- | --- |
  | Pairs | GLM→v4.1→GLM and v4.1→GLM→v4.1, each swap reported separately; the headline is the worse |
  | Saved context | A holds 8K tokens; its KV, recurrent and indexer state on both ranks are spilled and restored, and count. The bound applies here; a 0-context swap is reported too |
  | Graphs | As in M3: the ~10 s goal and ~20 s bound apply to previously prepared swaps; first use no worse than about 2× the bound |
  | Endpoint | From the swap request to B's first generated token for a short prompt |
  | Also per swap | Per node: bytes read, read throughput and peak memory; the time between the two ranks' ready reports |

  The report sets each swap beside the baselines, Mia's GLM among them at
  65–70 s cold (creator-reported).
- M3's correctness, speculation, performance and memory criteria against
  each model's oracle and comparators above, with memory judged per node.
  Swap and restore are bit-identical on both ranks.
- **Readiness:** a load failure and a memory failure injected on one rank,
  each on either rank in turn, start no collective, the other rank rolls
  back within the timeout, the swap reports failure cleanly, neither
  catalog keeps a lease, grant or backing from B, and the next swap
  succeeds.
- **Media inputs:** M3.5's media-input criterion holds for both models'
  modalities.

## M5 — One resident model, end to end  `pending`

Goal: import the small fixtures, serve them resident through native GGML and
EXL3 execution, and complete chats from named clients over the three
baseline protocols, with bounded, explainable memory.

**Entry:** M4 exit. The native tokenizer, stop rules and sampling come from
M3.

**Scope:**

- [ ] **Importer and verifier** (D-009, D-056, D-109): M3.6 builds the
      native C++ importer; here it becomes a product, with the standalone
      verifier, running on the workstation and on a Spark.
      Confined import jobs take sources only from the configured stores
      (the `checkpoints` role or the long-term store; D-054, D-063) or the
      Hugging Face Hub (resumable and verified; the token comes from a
      `.env` or config file and is never logged); `llmp install` fetches
      into the [model archive](model-archive.md) with libcurl, writes its
      manifest and catalog events, then imports (D-114). Hard-linked and symlinked
      sources are rejected, and the user docs say to copy them in or
      download with `--local-dir` (D-063). Removal waits for
      quiescence. Jobs keep their records, locks and grants and report
      progress, status, cancellation and retry (D-041). An install that
      lacks space fails before transferring, reporting the space it needs
      and the removal candidates.
- [ ] **Registration and first use** ([model lifecycle](architecture.md#model-lifecycle)):
      the compact installed-model index cache, shallow checks on every
      startup, and detail and plans built on first use inside an `F`
      reservation. Startup rejects an installed store that fails the
      direct-I/O probe (D-054).
- [ ] **Resident execution:** the FP16 and both EXL3 fixtures under llmpalooza
      dispatch, finite context and chunk profiles within the 8K context,
      and state block sizes and KV layouts for each adapter. Decode graphs
      and their relocation proof come from M3.
- [ ] **Tokenization and output:** D-067 renderers for both fixture
      template hashes on M3's native tokenizer, stop rules and sampling
      (moved to M3), and the tool-call parser (moved to M3.5 by the owner,
      2026-10-20, with Messages; here it serves the Responses route too);
      host versus device sampling is settled against D-052's decode
      gates.
- [ ] **Front door** ([M5 surface](client-api-baseline.md#m5-surface)),
      growing from M3's minimal Chat Completions:
      Chat Completions, stateless Responses, Messages with token counting
      and the Claude Code profile (both moved to M3.5 by the owner,
      2026-10-20; re-verified here), `/v1/models` in both shapes with
      D-046's metadata, and the discovery
      document (D-041); D-045's listener, authentication, CORS, `Host`,
      status and keepalive rules; D-047's non-streaming and storage rules;
      and explicit rejection of `transforms` and
      `plugins`. Numeric intake bounds are fixed before any external input
      is accepted, with the total input limit reconciled with named-client
      tests ([cluster design](cluster-design.md)).
- [ ] **Gemini API and fill-in-the-middle** (D-101, the owner,
      2026-10-02):
      - Google's Gemini API (`v1beta/models`, `:generateContent`,
        `:streamGenerateContent?alt=sse`, `:countTokens`, image
        `inlineData` in and out) for Gemini CLI and the google-genai SDKs
        by base URL.
      - Code completion with a suffix: `suffix` on `/v1/completions` (and
        the Ollama profile's `/api/generate` in M10), Mistral's
        `/v1/fim/completions` and llama.cpp's `/infill`, on models whose
        tokenizers carry FIM tokens, confirmed at entry.
- [ ] **Local management API and CLI** (D-064): versioned routes for import,
      listing, representation inspection, removal, jobs and node health.
- [ ] **Service hardening** (D-074; M1's hand-offs, moved from M2 by the
      owner on 2026-09-27): a system-call filter for `llmp.service`
      that admits io_uring, and a single reaper for jobs started from
      other threads.
- [ ] **TLS** (D-065): per-name certificate files selected by SNI, reload on
      change, key-match and expiry checks, the name-constrained local CA,
      the certbot deploy hook, and the Tailscale certificate timer. The
      root-run hook and timer touch only `/etc/llmp/tls/`, their units are
      sandboxed to it, and they take the heavy path.
- [ ] **Surface definitions:** front-door, alias and TLS configuration keys;
      the individual `llmp-` header and body-field names (D-062); the
      HTTP, TLS and JSON libraries, chosen under D-017, D-057 and D-066.
- [ ] Move the fixtures' rows in the model support matrix (started in M3,
      where they are listed as fixtures) to served, with their templates.

**Exit criteria:**

- Teacher-forced logits and declared intermediates for the three fixtures
  match their pinned references within bounds declared before evaluation
  ([first-slice.md](first-slice.md), [exl3-bringup.md](exl3-bringup.md)).
  Rendered bytes and token IDs match the golden fixtures.
- EXL3 resident prefill, time to first token and decode inter-token
  p50/p95/p99 meet the predeclared upstream parity bounds against upstream
  serving controls in matched and normal views, with memory inside the
  declared bounds; a regression needs a fix or an explicit owner-approved
  tradeoff (D-052).
- Each engine, served resident, is at least as fast as its reference end
  to end (GGML against llama.cpp, EXL3 against ExLlamaV3; D-085's coarse
  comparison), with BP-F3's resident timings reported in it (moved from M2
  by the owner, 2026-09-27; BP-F4's per-token host cost is measured in
  M3).
- The [M5 acceptance cases](client-api-baseline.md#acceptance-owed-in-m5)
  pass as scoped there. Gemini CLI completes a chat unmodified through
  the Gemini API, and Continue or llama.vscode completes code through
  fill-in-the-middle, with the inserted text equal to the model's greedy
  output for the same prompt. At least one named client completes a chat
  unmodified with each representation, and Cursor stays an explicit gap
  unless resolved. The context-compacted release moves to M6, which
  delivers D-041's close, and the Ollama-native checks move to M10 with the
  Ollama profile.
- Finite default context and output bounds bound every admitted request,
  and the M5 rows of D-050's matrix pass, with the parts moved to M5
  (suballocation holes, stalled-client termination, every queue full at
  once, capacity-loss injection). Memory use is bounded and
  explained by the memory breakdown.
- The importer, verifier and front-door parsers pass their adversarial
  challenge; an interrupted import never appears valid.
- Measured and recorded: startup time and metadata memory as the installed
  library grows, the cold-switch cost of on-demand detail, and both
  contexts' state bytes, from which D-055's
  [capacity values](retention-policy.md#bounds-and-defaults) are pinned.

## M6 — First useful product: A→B→A with partial retention  `pending`

Goal: two small model contexts share one local budget. Switching to B
displaces only what B needs, retained conversation state lets A resume
without a full re-prefill, and the switching policy is chosen from
measurement. Useful without MoE or sharding. M3 already restores one
model's state across a full swap; M6 adds partial retention and the
retention policy around it.

**Entry:** M5 exit with its capacity values pinned, plus everything
[M6 entry pins](retention-policy.md#what-m6-entry-pins): the frozen
transcript, budgets and reference paths among them, and the spill write
budget from the drive's rated endurance. EXL3 switching budgets come from
new matched controls ([exl3-bringup.md](exl3-bringup.md)).

**Scope:**

- [ ] **Retention** ([policy](retention-policy.md); D-024, D-031, D-055):
      prefix and continuation entries with their identity, restore
      boundaries, branches, sharing and refresh; capacity-driven expiry with
      7-day idle caps; the victim-order baseline; spill with its protected
      directory, preallocation, direct I/O, digest check on restore and
      deletion at startup; miss reasons and fallback reporting. Prefix
      sharing grows from M3.5's minimal copy-based reuse; it is generic
      over the state contract, after DeepInfer's split
      for compressed attention: state a contract marks immutable once
      written (full and compressed KV, indexer keys) is shared in blocks
      keyed by a token hash chain at the contract's grain, reference-counted
      and charged once (D-006, D-007); mutable state (windows, recurrent
      state, compressor carries) is snapshotted per boundary; a fork copies
      only the tail block; and a prefill chunk may end at a shared prefix's
      end. Continuations keep their exact-position checkpoints
      ([assessment](deepinfer-assessment.md#7-shared-prefix-cache-generic-over-state-contracts)).
- [ ] **Partial eviction** of a quiescent model, reloading only missing
      dependencies (D-008). Adopt partial eviction as ordinary serving's
      default only after its never-worse-than-full cold-switch gate passes
      (carried from M3.5: the internal shared partial-weight foundation saves
      18.3% prepared first-output time and 19.5% read bytes, while cold
      first-arrival is 11.9% slower, so ordinary default stays full until M6).
- [ ] **Swap pipelining and load order** (owner, 2026-10-02): explore
      overlapping page-in with execution, so each layer runs once its
      extents are resident instead of after the whole closure (graphs wait
      on per-layer load completion or split per layer), and order page-in
      by first use: dense and attention weights and restored state before
      later layers, a drafter (DeepSeek's DSpark, Qwen3.8's MTP) after the
      first token. Measure time to first token after a swap at several
      prompt lengths, cached continuation included, against M3's
      load-then-run full swap (DeepSeek's page-in is about 8 s of a
      9.7 s worst swap,
      [fast-swap](experiments/fast-swap/swap.md)); keep what pays.
- [ ] **Concurrency when it fits:** all-resident cohorts under
      full-envelope checks, reporting whether requests ran concurrently or
      time-sliced.
- [ ] **Switching policies** (D-069): the priority-aware default,
      run-to-completion and time-slicing with their guards, their
      configuration keys and per-alias overrides.
- [ ] **Request control** (D-042): interactive and background classes,
      maximum queue waits, cancellation and bounded progress events.
- [ ] **Release** (D-041, D-045): the final-turn flag, idempotent
      continuation close and the context-compacted release, with their wire
      names fixed here.
- [ ] **Warm jobs** (D-041): capacity-constrained, never an implicit
      download.
- [ ] **Diagnostics:** status, the admission what-if query, Perfetto trace
      export and eviction explanations; management controls for priorities,
      residency policies and trace capture; Prometheus `/metrics` with
      compatible health and load queries (D-044).
      - [ ] **vLLM-compatible Prometheus `/metrics` for sparkDash** (owner,
            2026-10-22; D-044): this item's first slice.
            [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (read at
            `df6a223`) has no plugin or push API. Its `LlmProbe` polls each LLM
            port, identifies the engine by `owned_by` on `/v1/models` and by
            endpoints unique to each engine, and otherwise treats it as vLLM,
            whose `/metrics` it diffs per poll into decode and prefill tok/s,
            requests, KV use and TTFT/ITL p95. Llmpalooza (`owned_by: "llmp"`)
            already lands on that fallback but serves no `/metrics`, so its card
            reads 0 tok/s; vLLM-named series fix that with no sparkDash change.
            - **The route:** `GET /metrics` on the chat listener (the port
              sparkDash probes), Prometheus text format 0.0.4, behind the
              listener's authentication when it has one. Rendered on the I/O
              thread from a snapshot the driver publishes at each completed unit:
              no wait on the driver, no catalog or scheduler lock (D-007). Counts
              and alias names only, never request or output text (D-014). Labels
              are bounded: `model_name` takes the configured aliases (`[models]`),
              and every registered LLM's series are written whether or not it is
              resident, so counters never vanish across swaps.
            - **vLLM-named series, only where the meaning matches vLLM's**
              (D-044). Names, types and histogram buckets are checked against a
              pinned vLLM release's metrics source when built, not from memory
              (rule 3). Where each count comes from:
              - `vllm:prompt_tokens_total` (counter): the turn's reused tokens at
                admission (`Usage::cached_tokens`, `api.h`, set from the branch's
                reuse in `service_backend.cc`), then each prefill chunk's rows as
                it completes (`RunPrefillChunks`, `prefill.cc`; joined waves in
                `llm_execution.cc`), so a long prefill shows a live rate rather
                than a jump at its end. Its total is the prompt's tokens, cache
                hits included, as vLLM counts them.
              - `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`
                (counters, in tokens): the turn's prompt tokens and its reused
                tokens, at admission. sparkDash subtracts hits, so reuse never
                reads as prefill speed.
              - `vllm:generation_tokens_total` (counter): the tokens each unit
                commits, counted at the driver's commit (a plain step's token, a
                verify's `kept`, `llm_execution.cc`), not when the response ends.
              - `vllm:num_requests_running`, `vllm:num_requests_waiting` (gauges):
                `api::Server`'s `running_` and `queue_` (`api_server.h`); a
                request yielded to a pending switch is queued again, so it counts
                as waiting.
              - `vllm:kv_cache_usage_perc` (gauge, a 0–1 fraction as vLLM's): for
                each model with live state, its active branches' committed
                positions over `slots_` × `usable_context()` (`serving.h`);
                absent for a model without live state.
              - `vllm:time_to_first_token_seconds`,
                `vllm:inter_token_latency_seconds` (histograms): from the
                channel's `queued_at` to the stream's first emission, and between
                later emissions (`api_stream.cc`).
              - `vllm:spec_decode_num_drafts_total`,
                `vllm:spec_decode_num_draft_tokens_total`,
                `vllm:spec_decode_num_accepted_tokens_total` (counters):
                `Llm::Counts`' `speculative_units`, `drafted` and `accepted`
                (`serving.h`), counted already.
            - **Not published under vLLM names** (the meanings differ):
              `num_preemptions_total` (a request yielded at a model switch keeps
              its state; it is not evicted and recomputed), `cache_config_info`
              (our KV backing commits lazily and has no fixed block pool), and
              `iteration_tokens_total`.
            - **Llmpalooza's own series** (`llmp_`, D-044's separate paging
              measurements; sparkDash ignores them): `llmp_build_info{version}`;
              `llmp_model_resident{model_name}`; `llmp_request_yields_total`;
              `llmp_swaps_total`, a `llmp_swap_seconds` histogram and
              `llmp_swap_read_bytes_total` (`SwapParts`, `serving.h`); spills,
              restores, their bytes and seconds (`Llm::SpillStats`);
              `llmp_page_in_events_total` (`Server::page_in_events()`); and the
              node budget with the memory charged against it (`Server::budget()`
              and its parts).
            - **Known limits, left to sparkDash:** it sums every label set of a
              series, so two models resident at once add their KV fractions, and
              it names the port's model after the first `/v1/models` entry
              rather than the resident one. An `llmp` backend in sparkDash keyed
              on `owned_by`, as it has for Radiance, fixes both; contributing it
              upstream is the owner's call, and the runtime's `/v1/models` order
              does not change for it. The listener binds loopback and the tailnet
              by default, so sparkDash's per-Spark `llmHost` names the tailnet
              address unless the owner binds another (runtime-serving.md).
            - **Checks:** unit tests on the exposition text (types, `HELP`, label
              escaping, counters monotonic across a swap and a yield, no request
              text), the counters against `Usage` on fixture turns, and a
              `models` test that reads `/metrics` around a short chat and a swap
              on a Spark. Heavy path: a public route on the listener.
              **Done** when a sparkDash instance pointed at a Spark's runtime
              shows decode and prefill tok/s, requests, KV use and TTFT/ITL p95
              on its LLM card (recorded with the sparkDash commit), and
              runtime-serving.md and the CHANGELOG describe the route.
- [ ] **Storage scheduling:** demand reads mixed with spill write-back,
      inside the pinned write budget.
- [ ] Add the A→B→A workload and its regression thresholds to `check:spark`.
- [ ] **Discrete GPU, secondary** (D-082; after the two-Spark swap, D-087):
      the A→B→A fast swap, one model
      active and partial retention within device memory, on the
      workstation's discrete GPU (`mise run test -- native --gpu`), with
      its PCIe restore rate reported, within a configured device budget and
      with the landing zone reported apart from it. Whole-model swaps and
      paging within device memory only; no on-demand expert paging from the
      SSD there. Not an exit criterion.

**Exit criteria:**

- D-055's [timed workload](retention-policy.md#m6-acceptance-workload)
  passes its pass rule: Qwen2.5-0.5B FP16 and EXL3 4.0 bpw in both
  orientations, six llmpalooza arms against fresh interleaved references, 72
  accepted repetitions per arm, orientation and cache condition. For each
  floor arm (J-partial, J-spill), orientation, direction and cache
  condition, at the median and at p95, llmpalooza's one-sided 97.5% upper bound
  is at most the smallest one-sided 97.5% lower bound among the valid
  reference arms; a comparison with no valid reference arm does not pass
  (D-036). The report covers latency distributions, bytes read and written,
  peak memory and spill, prompt tokens reused versus recomputed, and deltas
  against llmpalooza's whole-model control (M9's comparator).
- The [correctness gates](retention-policy.md#correctness-gates) pass: exact
  outputs and bit-identical teacher-forced logits against
  provenance-matched controls, and catalog state and events show that only
  selected extents were displaced.
- The [functional and adversarial cases](retention-policy.md#functional-and-adversarial-cases)
  and the M6 rows of D-050's matrix, with the parts moved to M6 (fork and
  copy-on-write, cached-state promotion), pass
  with an EXL3 context in the
  matrix; cache expiry never destroys admitted suspended work.
- Through at least one unmodified named client: a long conversation on A,
  B under pressure, then A resumed, over both resident reuse and forced
  spill/restore. The context-compacted release case deferred from M5
  passes.
- B arriving while A is still generating is measured under each D-069
  policy, with queue delay reported apart from paging and switch time and
  from first-token compute, together with pauses and bytes reloaded. The
  owner keeps or changes the default on these results.
- An all-resident control shows concurrent progress when both complete
  envelopes fit.

## M6a — Configured placement across nodes  `pending`

Goal: one configured conductor places whole models on enrolled nodes and
routes requests with retained-state affinity, so a subagent's model runs on
the other Spark while the main model stays resident. It follows M6,
independently of M7, and grows M4's minimal two-node conductor into the
cluster's placement layer; sharding under pressure and failure is M8.

**Entry:** M6 exit.

**Scope:**

- [ ] **Setup and discovery** (D-038, D-039, [cluster design](cluster-design.md)):
      inventory, trusted SSH, the mDNS window, layout classification,
      bounded dedicated-QSFP subnet scans, one-time enrollment and path
      re-detection for enrolled members.
- [ ] **Configuration and trust:** the shared and node-local v2 documents,
      the private CA with TLS 1.3 mutual authentication, epochs, session
      fencing and restart reconciliation, and protocol v1 with its bounded
      state, schema tests and exact per-message field catalog.
- [ ] **Conductor** (D-037): placement, affinity routing, single-attempt
      dispatch, credit-based streaming, health states and authoritative
      per-node admission; stale or aggregate reports never admit.
- [ ] **Availability** (D-041, D-046): the per-model `endpoints` shape.
- [ ] **One import per cluster** (D-054): peer replication of verified
      prepared artifacts over the cluster link, archive to and install from
      the long-term store, and the explicit archive-or-delete choice when a
      node lacks space.
- [ ] The package gains its rdma-core dependencies when llmpalooza first links
      them (D-063).
- [ ] Decide whether a worker node serves its own loopback management
      listener.

**Exit criteria:**

- The [required validation](cluster-design.md#required-validation-and-handoff)
  challenge conditions and the conductor's fake-transport and Spark
  scenarios ([architecture](architecture.md#conductor-ownership-and-admission))
  pass.
- An unmodified standard client completes A→B→A through one endpoint, with B
  placed on the other node while A stays resident. Each node enforces its
  full local budget and compatible state reuse, and models run concurrently
  when placement permits.
- Stale capacity reports, node loss and cancellation end in bounded failure
  or unwind, never in unsafe admission or silent replay of a started
  stream.
- Remote management and cluster access require authentication and
  transport protection (D-014, D-065); inference authentication stays
  optional (D-014's owner note). A replicated or archived artifact is published only after
  verification against an identity held outside its source.

## M7 — Demand-paged MoE and the first daily drivers  `pending`

Goal: exact demand-paged routed-expert execution on the named Gemma 4
26B-A4B and Ornith 1.5 35B-A3B pair, and those two models usable day to day
through the named clients, reasoning and constrained output included (owner,
2026-09-23). Resident MoE execution arrives earlier, with M3's full swaps.

**Entry:** M6 exit; M6a is independent. The pair's checkpoints and
representations are pinned, and their GGML source closures, tokenizers and
chat templates are selected and audited (D-013, D-057, D-067). Approved
before measurement: the performance protocols; a resident-performance bound
against the pinned llama.cpp reference (prefill, time to first token and
decode inter-token p50/p95/p99, matched and normal views); the named
budgets, each with its loading policy, including at least one per model at
which its routed experts do not all fit beside its other extents, state and
headroom, so selected experts miss during both prefill and decode; and the
sustained-use schedule and duration.

**Scope:**

- [ ] **Routing boundary** (D-008, [architecture](architecture.md#routing-boundary-for-moe-7)):
      selected-expert leases, asynchronous misses and resumable tasks,
      brought up on a synthetic or tiny MoE before the named pair
      (features.md). Envelopes cover the worst-case union of every allowed
      closure and assume no fixed number of positions per phase (D-068).
- [ ] **Loading policies:** eager active-model loading that keeps inactive
      extents (the feasibility study's recommended first policy) and routed
      demand paging, both selectable, compared at the named budgets.
      With M6's swap pipelining: after a swap, load the routed experts
      each layer selects ahead of a background load of the rest, demand
      reads taking priority over background reads on the shared SSD
      bandwidth, and measure time to first token for a continuation
      against loading everything first (owner, 2026-10-02).
- [ ] **Expert layout:** expert compaction and demand-paged dispatch from
      the M7 GGML proof, building on M3's initial pointer-table or
      uniform-stride choice per format, and the MoE mapping in v0 artifacts.
- [ ] **Shapes that come with these models:** hybrid sliding-window and
      global attention (Gemma 4) and recurrent or linear-attention layers
      (Ornith), with their state adapters and explicit restore coverage
      (RE-004, RE-007), building on M3's Gated DeltaNet layers and state
      adapters. M6's retention matrix extends to them.
- [ ] **Traces:** native routing-trace capture and policy replay, checked
      against the M0 reference experiment; captured traces stay outside Git
      and replay by verified hash in the gate.
- [ ] **Reasoning** (D-043, D-046, D-047): protocol-specific reasoning,
      final and tool fields and streaming, model-supported thinking
      controls, signed blocks, `reasoning` and `reasoning_details`, and
      cached-token usage from real prefix reuse.
- [ ] **Constrained output** (D-043): `response_format` JSON object and
      schema, strict tool arguments and vLLM's `structured_outputs.json`,
      over a documented schema subset with explicit rejection of the rest.
      Design from [DeepInfer](deepinfer-assessment.md#8-tool-calls-and-structured-output),
      model-independent: xgrammar's C++ core as the first candidate
      (Apache-2.0; checked against D-066's no-exceptions build);
      asynchronous compilation that fails only its request; a compile cache
      bounded by bytes; constraint starting at the chat format's trigger
      sequence so reasoning stays free; the mask filled while the step
      runs; and one mask per draft step with rollback, in the shared
      sampler and verify path.
      From [Locals](locals-assessment.md) (owner, 2026-10-22), generic
      over the grammar engine: budget-aware masking, a per-grammar-state
      minimum-completion table built when the grammar compiles (forced
      spans and the pushdown stack included) that masks any token after
      which no valid completion fits in the remaining `max_tokens`, so a
      length finish always leaves valid JSON or a closed call (check
      whether xgrammar exposes the table, else build it above it); and
      canonical forced spans (jump-forward) as certain-acceptance
      proposals in the speculation scheduler's verify rows, tokenized
      canonically with the boundary rule and healing, generalizing M3.5's
      forced begin sequence. Leads, measured after the above exist and
      only if they pay: tree decoding of a small candidate set with its
      forced spans in one pass (needs tree-masked attention rows; Locals
      has no measurement), computing the output head only for the allowed
      rows when few are allowed, and prompt-lookup drafts walked through
      the automaton and cut at the first disallowed token (beside the
      history-copy drafts above).
- [ ] **Sustained use:** a bounded multi-hour agent/subagent session on the
      pair with repeated switches, branches, cancellations (during I/O and
      while paused included), expiry by capacity and by test-shortened idle
      caps, and spill and restore.
- [ ] Demand-paged EXL3 MoE only if claimed, with its own routed-expert
      closure, kernel, quality and performance baselines (D-052); resident
      EXL3 MoE arrives with M4's models.
- [ ] Before the first shipment, define release artifact compatibility guarantees
      using the dense and MoE evidence, in a separate decision. Development
      artifacts require no migration or backward compatibility (D-018, D-121).

**Exit criteria:**

- Acceptance exercises real demand misses. At each miss-forcing budget,
  catalog state and events record nonzero selected-expert misses in prefill
  and in decode, with their count, bytes and wait time and the phase and
  layer at which each suspended. There, a measured window without misses is
  inconclusive for the paging gates, and the next two criteria are judged
  on runs with misses.
- No unselected expert loads beyond declared metadata and read-ahead, and
  no expert is substituted or its contribution dropped, verified from
  catalog state and events.
- Numerics stay correct against the pinned references after eviction and
  restoration and across within-step misses, and the M7 rows of D-050's
  matrix, with the runtime closure-excess check moved to M7, pass with
  real routes.
- D-036's generation limits hold on the pair: at most 10% added generation
  time, continuation time to first token included, and at most 20 ms p95 /
  100 ms p99 added token gaps against a resident control with matched state
  provenance, at every named budget, the miss-forcing ones included. Pause
  gaps are reported separately (D-069). M6's switching floor still holds.
- Resident prefill, time to first token and decode inter-token p50/p95/p99
  on both models meet the approved bound against the pinned llama.cpp
  reference, or the owner approves an explicit tradeoff, as D-052 requires
  for EXL3. Paging limits compare llmpalooza with itself, so they cannot stand
  in for this.
- The sustained-use run ends with every completed, cancelled and paused
  request retired and no lease, grant, task or I/O outstanding. Memory, the
  catalog and retained-entry metadata, task and job records and queue
  depths stay within their bounds and level off instead of growing with
  elapsed time; task and job records and queue depths return to their idle
  levels after each switch cycle. Spill stays within `S_spill` and the write
  budget, and the memory breakdown reconciles with OS counters at the end.
- Measured and reported: the routing boundary's resident-hit overhead, each
  routed phase kind's bound against its observed peak, and whether idle
  retained state starves weight residency.
- Named clients complete reasoning and tool round trips on both models,
  including acceptance case 7's reasoning checks, and constrained-output
  requests pass their pinned compatibility fixtures. Any OpenRouter-mode
  claim rests on D-046's pinned-client run. The support matrix records the
  client versions.

## M8 — Sharded execution under pressure and failure (two Sparks)  `pending`

Goal: a flagship model sharded across both Sparks, correct under asymmetric
pressure, cancellation and controlled failure. M4 already runs TP2 sharded
full swaps (its communication-buffer pool, collective ordering and
collective latency moved there, with a minimal ready-before-collective rule
and bounded abort), and placement-only use works at M6a.

**Entry:** M6a and M7 exits. By entry: the flagship checkpoint and its
validated parallelism recipe are named (M4's models, and the
MiMo-V2.6-Flash-RL TP=2/EP=2 reference, are the candidates); and the
two-node admission design chooses between prepare/commit and the deferred
mirrored-ledger shortcut (features.md). Model-parallel artifact
partitioning is decided at M4's entry.

**Scope:**

- [ ] Parallelism beyond M4's TP2, porting the recipe's first (TP, PP and
      EP are different plans), with conductor-issued distributed phase IDs.
- [ ] Coordinated admission, generalizing M4's minimal readiness rule:
      node-issued reservations and every rank ready before commit, with
      prepare failures unwound; an unknown completion never frees another
      rank's buffers.
- [ ] Sharded models under partial eviction and paging, not only full
      swaps.

**Exit criteria:**

- Both ranks stay correct against the pinned reference under asymmetric
  pressure, cancellation and controlled failure, including partial
  preparation, a lost commit, mismatched rank generations and node loss
  during a collective. No timeout is treated as proof of reclaimed memory.
- Sharded performance is reported against the recipe's reference deployment
  in both views.

## M9 — Performance and new decoding modes  `pending`

Goal: meet D-036's benefit target on a library larger than memory, and
execute the speculative and block-diffusion shapes designed since M0
(D-068) that M3 and M4 did not.

**Entry:** M7 exit. M9 may start before M8 exits, but MiMo's stored MTP
layers run only on M8's sharded execution, so that work waits for M8 and M9
exits after it. Before M9 planning, the bounded DiffusionGemma reference
study measures the per-step expert closures of wide phases, and untriggered
deferrals are reviewed ([features.md](features.md) and the table below).
Before the new modes execute, numerical and statistical bounds and trace
protocols for speculative sampling and diffusion decoding are declared;
manifest references to another artifact by ID are settled in M3. The named
configurations, including the over-memory library, and the
partial-retention benefit workload are pinned before acceptance runs
(D-036).

**Scope:**

- [ ] **Full-engine optimization pass** (owner, 2026-10-04): resume the
      remaining Qwen/DeepSeek prefill, decode, concurrent and long-context
      speed/scaling work accepted as M3 exceptions. Use the retained
      [comparisons and leads](m3-optimization-status.md), including whole
      producer/consumer chains, draft acceptance and state/head delivery.
      Custom kernels and new operations may replace or fuse part or all of
      library kernels, including producer/consumer work around GEMM, when
      the measured whole-engine benefit warrants them (owner, 2026-10-04).
      Re-pin profiles and comparators at entry; qualify correctness and
      paid end-to-end benefit before selecting a change. Frozen unmeasured
      prototypes carry no adoption or speed claim. Optimizations land once
      in the shared engine and reach these models as they are found, not
      held for this pass (D-107, [workflow.md](workflow.md)'s "optimize
      once"); this pass takes what remains of the accepted M3 gaps.
      M3.6 hands on these leads, all still open ([record](m36-record.md#deferred-items-from-the-reviews)
      holds their history): Qwen3.8 MTP activation sizing (8.05 GiB at four
      slots at `53c2610b`, cut by 4.53 / 4.37 GiB for native / GGUF by R7,
      `d3374c67`, against 1.42 GB in M3; the remainder), planning cost (R10
      collapsed the duplicate per-owner step builds of joined prompt batches;
      what remains is the per-new-shape plan build, about 12 against 9 ms,
      and decode-first lookahead for a new shape), the roughly 0.25 s
      workspace mapping in a Qwen3.8 swap, the decode-template leads (vector
      template register blocking at 16 rows, a grouped warp-per-row decode
      variant, multi-stage tiles), one-shape-per-band probes for the graph
      reader index in place of the 25% margin, moving turn-checkpoint capture
      off the first-token path, DeepSeek's budget cliff (about 1.1 GiB less
      `MemAvailable` took qwen3.8 to deepseek 16.1 s against 8.15 s; it did
      not recur in the final table), Qwen's long-context acceptance cost, the
      per-technique structural adoption audit against
      [optimization-inventory.md](optimization-inventory.md), kept-record
      per-drafter adaptive depths, adaptive depth and a device verdict for the
      Gemma 4 assistant, a convert-then-tensor-core prefill path for quantized
      KV caches, a full-context Q8_0 KV scoring path for Qwen3.8 and
      DeepSeek, the per-extent workspace mapping hypothesis (range-wide access
      over runs of extents), the image to deepseek first-use swap at 27.354 s,
      RE-057 (drop the artifact stores' page cache before timing) and the
      heat-soak note on timing gates. (The dedicated physical handle pool is
      M3.5's first item, not M9's.) DeepInfer's leads, each as a shared pattern selected by
      capability for every attention kind whose chain matches, not one
      model's ([assessment](deepinfer-assessment.md#10-fusion-patterns-m9-leads)):
      inverse RoPE and quantization in the decode attention epilogue (T91
      covers DeepSeek prefill only); one fused norm/RoPE/rotation/cast/store
      transform for KV and compressor writers; and merged same-input
      projections as an import relayout chosen by tensor role. Measure
      first, adopt only on a material share: two decode steps in flight,
      decode graphs keyed without context length, and wave costs
      calibrated by context depth
      ([measure first](deepinfer-assessment.md#11-measure-first)).
      Flare's lead ([assessment](flare-assessment.md#8-overlapping-one-requests-independent-branches)):
      a planner pass that runs one request's independent subgraphs on
      lanes with join edges (the shared expert beside the routed experts,
      an indexer beside QKV and the KV write, a compressor beside query
      preparation), enabled per row band by measured gain with scratch
      disjoint by lifetime; T79's fused shared expert lost 0.09% in the
      model, so measure. A bounded C1/C4 decode screen is eligible before
      M9.
- [ ] **Evaluate lossless weight compression with fused on-chip decode**
      (owner, 2026-10-17): M9 candidate, with a bounded experiment eligible
      earlier after M3.6 if measured weight-bandwidth pressure justifies it.
      Keep active weights compressed in device memory and reconstruct their
      exact values inside the consuming compute kernel; inactive-RAM
      compression and expansion into a separate bulk weight buffer are out
      of scope. Start with Qwen3.8's BF16 MTP draft head (the
      [prior lossy-head experiment](experiments/qwen38-quantized-draft-head/README.md)
      is context, not evidence for lossless speedups), then consider MXFP8
      linears. Rank further candidates by measured bytes read per generated
      token and their contribution to decode time; do not assume savings
      for Q8, low-bit GGUF, NVFP4 or EXL3 from BF16 results.
      [NWC](https://github.com/parda21/NWC) and
      [ZipServ](https://arxiv.org/abs/2603.17435) are research leads, not
      adopted dependencies or Spark performance evidence. Screen one
      representative operand on a Spark against its current kernel, counting
      metadata/alignment bytes and decoding overhead; stop if savings or
      potential whole-engine benefit do not justify further work. Adoption
      requires exact weight reconstruction, numerical and draft-acceptance
      checks, and measured end-to-end decode benefit. Production work lands
      in the shared format/kernel path (D-107/D-108), with prepared-artifact,
      paging and memory accounting, prefill and multi-token verification
      paths qualified before selection; a negative screen closes the
      evaluation without requiring a new format to ship.
- [ ] **Larger-than-memory library:** DeepSeek V4 Flash with Qwen3.8 Flash
      Next on one node is the canonical pair (D-036). M3 runs both, with
      their compressed attention and indexers, Qwen3.8's sparse n-gram rows
      and its linear-attention layers, as full swaps; M9 adds partial
      retention and paging on them. If the pair cannot be validated, name
      another whose prepared weights exceed physical memory rather than
      pass M9 on the small pair alone.
- [ ] **Speculative decoding** (D-068), beyond M3's and M4's: stored MTP
      layers for Ornith (and MiMo's once it runs sharded under M8) and
      Gemma 4 companion drafters, with speculative sampling at every
      supported setting (M3.5's shared sampled-draft verify,
      [assessment](deepinfer-assessment.md#2-speculative-sampling-with-the-drafters-distribution)),
      and draft-length and acceptance tuning; and confidence-budgeted
      verification for the remaining drafters that report a confidence
      (it lands with M3.5's calibration screen if DSpark's head is
      calibrated;
      [assessment](deepinfer-assessment.md#1-confidence-budgeted-verification)).
- [ ] **Block diffusion** (D-068): DiffusionGemma-26B-A4B.
- [ ] **Execution speed:** CUDA graphs beyond M3's decode graphs, further
      kernels and plans (D-053), and target-assisted import tuning as an
      explicit, separately keyed mode.
- [ ] **TensorFold's format** (owner, 2026-09-28; D-087; *moved to M3.5 by the
      owner, 2026-09-29, as its "MLX affine import"*): import and run
      MLX-style affine 4-bit weights (TensorFold's checkpoints; reconcile
      the group size, 32 or 64) for Qwen3.8 Flash and GLM-5.3 Flash, and
      optimize them. TensorFold is then a same-format oracle and a gated
      comparator for those models (D-085's ~10% and ~1.1× bounds). Until
      then, in M3 and M4, it is a cross-quantization comparator: reported,
      not gated.
- [ ] **Victim policy:** compare global LRU, frequency/recency and the
      cost-aware heuristic on identical recorded traces, with the confirmed
      hysteresis, minimum-residency and reload-cost refinements
      ([baseline](architecture.md#victim-selection-initial-baseline)) and
      per-model statistics so no model monopolizes reclaimable bytes. A
      candidate replaces the baseline, and the cost-aware heuristic becomes
      the default, only if replay shows fewer miss bytes and reloads.
- [ ] Deferred optimizations whose triggers have fired (prefetch, residency
      warm-start and the others in features.md), each against its
      demand-only control.

**Exit criteria:**

- D-036's benefit target: at least 25% lower median return-switch latency
  than llmpalooza's own whole-model control, with identical state handling at
  the same budget, on the agreed partial-retention workload, with at least
  one named library exceeding physical memory, while the switching floor
  and generation limits still hold.
- Measured and reported on the over-memory library: retention under
  physical pressure and whether idle retained state starves weight
  residency (D-055).
- The speculative verify path's teacher-forced logits match plain decoding
  within declared bounds, with top-1 agreement reported and free-running
  divergence reported at its first position (RE-008). These gates cover
  M3's and M4's drafters too. The targeted checks those drafters need
  (forced rejection, rollback across a swap and a coarse sampled
  distribution) moved to M3's exit and apply to M9's drafters as well.
- Speculative sampling preserves the target distribution. On recorded target
  and draft distributions, acceptance, rejection and residual resampling
  match a reference implementation of the rule exactly under fixed seeds;
  sampled outputs match plain sampling's distribution within declared
  statistical bounds, at the supported sampling settings.
- Rollback leaves exactly the accepted prefix. After rejected drafts,
  teacher-forced continuation matches a control that drafted only the
  accepted tokens, bit-identical where the plan is the same at both verify
  widths and otherwise within the declared bounds. No rejected position's
  KV, recurrent update or drafter state survives, none enters a retained
  entry (D-055, D-068), cancelling between draft and verify retires all
  draft work, and a pause there commits none of it before verify.
- Diffusion stays within declared bounds of its reference, compared step by
  step under a fixed seed. A cancelled canvas never commits, and a paused one
  commits nothing until it resumes and finishes.
- Matched and normal reference comparisons are reported, with no numerical
  or lifetime regression in any supported configuration.
- If prefetch is built, the part of D-050's
  [matrix](reservation-policy.md#worked-cases-and-implementation-gates)
  moved to M9 passes: repeated speculation keeps its full peak in `J` or
  the owning phase.

## M10 — Product and first release  `pending`

Goal: the remaining confirmed product scope, and a first tagged 0.x release
that a stranger can install from the project's package repository and run
(owner, 2026-09-23).

**Entry:** M9 exit. The owner may pull an item forward once its dependencies
exist (for example the Ollama profile or tokenization endpoints after M5, or
the dashboard after M6's management controls); the release itself waits for
every earlier exit. Each model added for embeddings or reranking is
named at entry with its pinned reference engine and numerical
bounds, declared before native evaluation.

**Scope:**

- [ ] **Dashboard** (D-064): a separate service that calls the management
      API from its own server side, including setting the Hugging Face
      token.
- [ ] **MCP management adapter** (D-042): a separate process exposing
      discovery, status and explicitly authorized actions.
- [ ] **Application permissions** (D-042): per-application credentials and
      scopes for inference, read-only status and model administration.
- [ ] **Session and hint extensions** (D-022, D-046): the optional session
      ID and release, client warm hints, and D-046's `session_id`, `user`
      and `metadata` hints. M5's front door already accepts them as
      advisory preferences, and M6 records `session_id` for release lookup.
- [ ] **Ollama subset** (D-041, D-045): listing, details, chat and
      generation with the `keep_alive` mapping, tested with a named
      Ollama-native client including its load-time bound.
- [ ] **Tokenization and diagnostics** (D-043, D-044): vLLM-compatible
      tokenize, detokenize, tokenizer information and prompt rendering; raw
      Completions with standard log-probabilities and bounded token
      diagnostics.
- [ ] **Pooled outputs** (D-042, D-044): embeddings and reranking on
      validated models named at entry, in the shapes their clients send
      (D-101): OpenAI's `/v1/embeddings`, Hugging Face TEI's `/embed` and
      `/rerank`, Cohere's `/v2/embed` and `/v2/rerank`, Jina's rerank,
      and Ollama's `/api/embed`.
- [ ] **File inputs** (D-042): text resources. Images, video and audio
      files moved to M3.5 and M4 with their families (D-101); here the
      Ollama profile carries `images` for the models validated there.
- [ ] **Packaging** (D-027): the signed arm64 apt repository and its signing
      keys, optional copyleft modules in the default install with a
      build-time opt-out (D-080), and drain-before-restart upgrades; and,
      secondary (D-098), an OCI image built from the release `.deb` with
      its published io_uring seccomp profile and documented run flags,
      checked by serving a request on a Spark.
- [ ] **Release readiness** (D-061, D-062): the release checklist, the
      published support matrix, notices and source obligations for every
      shipped profile, and user documentation.

**Exit criteria:**

- Each new route passes its pinned compatibility fixtures, including
  negative and interrupted-stream cases, with the unmodified clients its
  decision names; unsupported features fail explicitly.
- Every new model and output path meets numerical acceptance against its
  pinned reference within the declared bounds before any support claim:
  embedding vectors with the model's pooling and normalization; rerank
  scores and orderings (media inputs are judged in M3.5 and M4, D-101).
  Raw Completions log-probabilities agree with the validated
  teacher-forced logits, and tokenize and render output matches inference
  byte for byte and ID for ID.
  Generated text alone is not evidence.
- On a fresh Spark, installing from the apt repository and following only
  the checked-in docs reaches a running supported model (vision.md).
- The default and copyleft-disabled builds meet D-017 with a complete,
  audited closure; builds with optional modules enabled ship matching
  notices and source.
- The release commit passes `check`, `check:full` from a fresh clone and
  `check:spark` (D-061), and the owner tags the first 0.x release.

## Deferred delivery and proposals

Confirmed scope stays confirmed when its implementation is deferred. A
candidate stays unapproved until revisited; reaching a trigger is a reason
to evaluate it. Deferred optimization triggers (predictive prefetch,
dependency-group scoring, optimistic MoE) live in features.md.

| Item | Earliest work / revisit trigger | Scope |
| --- | --- | --- |
| Quality/performance modes: KV-cache and output-head compression (FP8 caches, TurboQuant and other algorithms; a quantized output head) and FP8 linears for Qwen-Image's DiT | After M3's speed work; earliest when long contexts or several resident conversations press on memory, or to shrink swap spill | [Per-model options with long-context quality checks](features.md#compute-backends-and-execution) (owner, 2026-09-28)  Exposed as model-mode aliases and the image endpoint's `quality` (owner, 2026-09-28) |
| Load/temperature-aware GPU operating policy | Earliest M9 evaluation, or earlier diagnosis if reproducible throttling or unexplained shutdowns occur | [Proposed telemetry and optional adaptive clock ceiling](features.md#load--and-temperature-aware-operating-policy-proposal); measure stock/fixed/adaptive policies first, no assumed fault or automatic host changes |
| Ollama registry and other management compatibility | After the basic subset and relevant native management operation, when a named client needs them | Deferred D-041 candidate; lifecycle mapping needs separate proof |
| Regex/grammar constrained output | After validated JSON/schema support, when a concrete client requires it | D-043 deferral; no automatic milestone delivery |
| LoRA adapters | Earliest M9 planning after validated base-model execution, when a concrete adapter workload needs them | D-044 deferral; no automatic delivery |
| Classification/reward/generic pooling APIs | Earliest M9 planning after validated base-model execution, when a concrete model/task workload needs them | D-044 deferral; not implied by embedding/reranking support. Decision models over the Jev API are the exception, in M3.5 (D-101) |
| Live audio/video input | Earliest M9 planning after initial file-input evidence, when a concrete workload establishes streaming/synchronization requirements | Deferred D-042 candidate; not an automatic M9 deliverable |
| Batch/background inference jobs | Earliest M9 planning after validated request scheduling, when a concrete workload justifies scheduling/storage needs | Deferred D-042 candidate; ordinary background request priority is already confirmed |
| Automatic membership changes | After M6a, when configured enrollment and explicit restart cannot reasonably serve membership churn | Candidate mechanism under D-023/D-038; bootstrap discovery and path refresh for enrolled nodes are already M6a scope |
| Conductor election | After M6a, when conductor failover becomes an explicit requirement; first define fencing and in-flight request handling | Candidate mechanism under D-023; one configured conductor initially |
| Automatic replica placement and balancing | After M6a, when measured overlapping demand on a small model causes waiting while another node has sufficient headroom | Confirmed D-023 scope with deferred delivery; preserve affinity and include duplicated weights/state in budgets |
| Apple-silicon port design notes | When the Apple port is scheduled (AGENTS.md: Apple first among later ports) | Compute dtype as a device-capability plan input (M1/M2 emulate bfloat16), row-count classes in rank data, measuring against current MLX on the target chip, per-platform relayouts for formats Metal reads natively ([Locals assessment](locals-assessment.md#apple-silicon-notes-for-the-later-port)) |
| Discrete-GPU fast swap of large models | After the two-Spark swap (D-087); small models only fit a 12 GB card | M6 validates the A→B→A fast swap on the workstation's RTX 3080 Ti (D-082); a later slice or milestone takes the swap path further there |

Review untriggered items during M9 and M10 planning; they do not
automatically enter either milestone's scope or block earlier milestone exits.
