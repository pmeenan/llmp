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
file ([M0](m0-record.md), [M1](m1-record.md), [M2](m2-record.md), [M3](m3-record.md)).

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
On 2026-11-28 the owner inserted M3.7, hardware-roofline optimizations,
between M3.5 and M4 to pursue post-D-142 performance headroom measured against
GB10's physical bandwidth and compute ceilings before starting two-Spark work.
Each milestone leaves a usable, testable result. None has a promised date.

| Milestone | Result | Needs |
| --- | --- | --- |
| M1 Bootstrap | Pinned SDK, builds, local check gate, package skeleton, confined-job proof | M0 (done) |
| M2 Resource core | Catalog, admission and leases on a fake backend and a Spark; the backend proof settles the operation contract | M1 (done) |
| M3 Single-Spark fast swap | DeepSeek V4 Flash, Qwen3.8 Flash Next and Qwen-Image-2.1 swap A→B→A on one Spark, aiming at ~10 s to first token, as correct, fast and lean as their references | M2 |
| M3.5 Model families | The core engine runs the major open model families, MoE and dense (Gemma, Llama, MiMo and the other top-tier families), each correct, as fast as its reference and flat with context, before the system is built around it; image, video and audio file inputs on the models that take them, decision models over the Jev API, and image, video and speech generation routes (D-101) | M3; parked 2026-10-08, resumed on M3.6's exit |
| M3.6 Engine components | One engine of shared components over llmpalooza's own graph IR: the format layer, one runner and serving adapter, the native importer, every current model migrated within 1% of its current speed, and capability-driven optimization/normalization without checkpoint pins (D-107 to D-110, D-123); `done` (2026-10-17, R14–R19 completed 2026-10-20), see the [record](m36-record.md) | M3 |
| M3.7 Hardware-roofline optimizations | Post-D-142 shared kernel, fusion, scheduling and byte-reduction optimizations driven by measured GB10 bandwidth and Tensor-Core roofline headroom (MoE prefill, EXL3 low-bpw/MoE, ultra-low-bit/C4+ scaling, dense NVFP4/GGUF prefill, Band-A byte reduction) | M3.5 |
| M3.8 Universal modalities & 3D generation | Universal engine coverage across every remaining modality, I/O format and transport: 3D generation (`sam-3d-objects`, SAM 3D Body, TRELLIS/Hunyuan3D), dense vision (SAM 2/3, depth, detection, pose), music/SFX & stem separation, V2V/ControlNet/upscaling, real-time duplex voice-to-voice (WebSocket), multimodal embeddings & rerankers, extended codecs/containers, and time-series/tabular/VLA/molecular models — qualified at `>= 1.000×` reference floor and optimized toward GB10 hardware-roofline limits | M3.7 |
| M4 Two-Spark fast swap | GLM-5.3 Flash, then DeepSeek v4.1 Flash, sharded over both Sparks in the same cycle, with their image (and GLM's video) inputs | M3.8 |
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
  on every host used ([workflow-reference.md](workflow-reference.md#ground-rules), "Clean up when a milestone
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

## M3.5 — Model families  `done`

**Closed 2026-11-30** (`f24d44b5`, owner direction; reconciled in M3.5 review RV-4):
all M3.5 model families, D-142 performance qualifications (**87/101 `kQualified`,
9 `kSlower`, 5 `kUnmeasured`** across all four approval tables in
`src/runtime/approvals.cc` — 67/75 LLMs & embeddings [8 `kSlower`], 2/2 image,
11/16 encoders [5 `kUnmeasured`], 7/8 speech [1 `kSlower`]), all 10 `C8`
multimodal/speech/image/video/decision pipelines, all 10 P1 + 28 P2
external-review fixes, and the IC6 closeout sweeps (`check:full`, `spark-native`
on both Sparks, `cross@spark-b` 5,906-test sweep + targeted GB10 verification of
all fixed regressions) landed cleanly. Full closeout evidence and the carried
items (the 9 `kSlower` entries, 5 `kUnmeasured` encoders, Humming screen cases
2a–3, 2 tight RE-090 joined-prefill spreads, 2 un-loosened numerical bounds,
`m35-p3b2-ref` regeneration, and `cross-asan`/`cross-tsan`/`pdl-audit` deferred
to M3.7/M4 per owner direction) are recorded in
[docs/m35-record.md](m35-record.md#ic6-closeout-record-2026-11-30).

**Parked 2026-10-08 for M3.6 (below)**
(owner, D-107); **resumed on M3.6's exit** (2026-10-17). M3.5's work runs on the component
engine: there a family is an architecture mapping and any components its
shape lacks, not a runner, so items below that name a runner, plan or graph
builder are re-expressed against the shared engine when they resume. Their
history and evidence stay valid as recorded. The transfer item is retired.
Kernel-level work behind the per-operation contract may continue meanwhile.

**DGPU-catchup (2026-11-15).** The workstation's RTX 3080 Ti (`sm_86`) ran the
`gpu-discrete` suite for the first time since F11-2b, P6a-1, T6a, D2f-1, K2 and
SampSpec-1: 234 passed, 25 skipped (all GB10/`sm_120+` guards), 0 failed after a
test-link fix (plain `llmp_gtest` targets now get the cuBLAS RUNPATH). See
[portability.md](portability.md).

**M3.5 checkpoint (2026-11-07):** work paused for quota and has since resumed. The landed list,
the parked items (D3a landed as 3b58f28c/5b7d012c; G6c is re-derived in D3b; the old U7
worktrees are ancestors of main and are to be listed for the owner and deleted, rule 8) and
the "everything else is unchecked" note are kept in
[the record](m35-record.md#m35-checkpoint-prose-2026-11-07-moved-from-planmd). The dependency
audit is [experiments/m35-dependency-refresh](experiments/m35-dependency-refresh/README.md).

**Schedule (2026-11-12).** Lanes, per-item size and resources, conflict
groups, the filler pool and hazard rules for the remaining work:
[m35-schedule.md](m35-schedule.md). The orchestrator updates it as slices land.

**D-142 Performance Qualification tracker (2026-11-23).** Under [D-142](decisions.md),
performance qualification requires `>= 1.000×` on prefill and decode separately
against the fastest applicable reference in repeated interleaved (ABBA) runs
(no offsetting; serving approval tracked separately from performance qualification;
evaluated with `tools/parity_gate.py`). Baseline audit of all 94 serving-approved
entries in `src/runtime/approvals.cc`: **1** `qualified`
(`mistral-small-4-119b-ud-q4_k_xl`), **16** `unresolved` (9 candidate-pass needing
interleaved/newer-ref reruns + 7 near-`1.000×`/stale), **24** `unmeasured`, and
**53** `slower` ([full scorecard and priority tracks](experiments/m35-perf-audit/scorecard.md)).
The 9 previously checked items below (`D2f-2c`, `K2`, `F16f-a`, `D3a-h`,
`NB-Lightning`, `NB`, `WH`, `EMB`, and selected draft-head performance limitation)
are reopened under D-142 until their failing/unmeasured cells pass.

**Open follow-ups (handoff, 2026-11-07).** Concise items; each names the
files and what done means. IDs are the run's slice IDs. `[M4]` and `[M9]`
mark hand-ons that are not M3.5 work.

*Cross-model optimizations (owner, 2026-11-18).* Each lands in a shared component, pattern
or lifecycle piece, chosen by measured cost (rule 11), and is measured on several models and
formats; a speed-only path runs only where it wins (>=1.05x or the paper-cut rule). Order
follows the conflict notes in [m35-schedule.md](m35-schedule.md).

- [x] **XM1 merged sibling products, one input quantization**: products that read the *(M3.5 landed: XM1/shared_fp8_inputs & shared_fp4_inputs; see [m35-record.md](m35-record.md))*
      same input (gate|up, q|k|v, qkv|z) run as one product over concatenated weights
      where it measures faster, and every product of one input shares one activation
      quantization (Q8_1, MXFP8, NVFP4 W4A4, block-FP8 W8A8). Concatenation is a lossless
      import relayout (D-113). After F7f and FP8P (same quantization paths).
      **First win landed (XM1, 2026-11-19;
      [report](experiments/m35-xm1/README.md))**: block-FP8 W8A8 sibling products of
      one F32 input share one activation quantization (`fused.prepare_fp8_rows` +
      `fused.prepared_fp8_product`; `llmp.decode.prepare_fp8_rows` /
      `prepared_fp8_gemm`; planner pattern `shared_fp8_inputs`), bit-identical; the
      operator is 1.005-1.215x and never slower; Qwen3.8-27B-FP8 8K prefill 1.032x
      of main (0.787 of vLLM), decode unchanged. Open: NVFP4 W4A4 dense sharing
      (Llama 3.3 70B, Qwen3.8-27B NVFP4, Scout), the GGUF MMQ pair extended to every
      product of one input, small-row q|k|v concatenation (1.117x at 32 rows, 1.084x
      at 64), and a GPU unit test for the `selected_fp8_rows` Lower/Bind/Run path
      (`fp8_shared_gpu_test` runs the planned q/k/v + gate/up graph end to end; a
      direct per-source test is still open). Review follow-up: `MeasuredIncumbent`
      makes `shared_fp8_inputs` refuse sharing even when the measured first choice
      is `fp8_gemm` itself; it should accept that case (the incumbent check names
      the split implementation, `Capability::splits`).
- [x] **XM2 shared FA2-class prefill attention**: one tensor-core prefill attention *(M3.5 landed: XM2/XM2b/XM2c/XM2d; see [m35-record.md](m35-record.md))*
      for the common head sizes (D64-D256, GQA, sinks, sliding window, MLA's expanded
      form), competitive with FlashAttention-2 / FlashInfer on GB10 and sm_86; also
      the 64-row tile at prompt chunks not a multiple of 64 (MLA-MHA2's open item).
      MLA-MHA2 (landed) left the 64-row tile and grouped-tile items.
      **First win landed (XM2, 2026-11-18;
      [report](experiments/m35-xm2/README.md))**: a port of FA2's forward kernel
      (`llmp.flash_attn_ext.fa2`) takes prompt attention by measured band on GB10 and
      sm_86 (group one 4-6.5x, D256 grouped 1.45-1.7x, windows to 4.5x, gpt-oss D64
      1.10-1.24x on GB10); both MLA-MHA2 items are closed (FA2 takes any row count;
      grouped MMA plans take 32-padded masks). End to end at 8K: Mistral Small 4 MXFP4 1.23x at 3,144 and 7,680 tokens; gpt-oss-120b 1.46x at 3,144 (an unaligned chunk: the relaxation and the port) and 1.01x at 8,192; Qwen3.8-27B 1.02x / 1.005x; Gemma 4 26B-A4B and Muse Glimmer 30B unchanged (0.995-1.00, inside main's run range).
      **XM2b (2026-11-19; [report](experiments/m35-xm2b/README.md))**: per-kernel diff
      against vLLM's FA2 (which packs no GQA heads for prompts): FA2's `--use_fast_math`,
      FA2's unmasked steps for open tiles, causal/window edges as band tiles masked by
      FA2's `apply_mask_local`, vectorized mixed-tile reads; the port goes 72 -> 80.5
      TFLOP/s at D128 by 8 (FA2 91), D64 sm_86 55.6 -> 65.7. Bands re-screened (D128 by 3,
      4/8 at 4,096-row chunks on GB10, D64 by 8/16, D256 by 3/4, from 128 rows).
      End to end (3f19b3e4 vs this tree, n=9, 8K prefill): Llama 3.3 70B NVFP4 1.034x
      (disjoint ranges), gpt-oss 1.009x, Qwen3.8-27B 1.003x, Gemma 4 26B 1.003x, Mistral
      Small 4 1.010x; no regression. Open: D128 grouped on sm_86 and
      D256 (76-82 vs 88); FlashInfer as the next comparator.
      **XM2c (2026-11-20; [report](experiments/m35-xm2c/README.md))**: each distinct mask
      is classified once a step and the classes shared by every attention node on it, via a
      generic step-scoped buffer in the executor (`PlanStepScoped`; bit-identical). The
      attention of a step's layers runs 1.02-1.40x faster on GB10 (SWA 128 1.37-1.40x, Gemma
      local 1.10x, gpt-oss full 1.07x, Qwen3.8-27B 1.03x, Llama 70B 1.02x, disjoint ranges)
      and 1.00-1.21x on sm_86. End to end at 8K this is a paper cut: gpt-oss 1.011x, Gemma 4
      26B 1.002x, Qwen3.8-27B 1.001x, Llama 3.3 70B NVFP4 1.004x over both gates (inside main's run range); none
      regresses.
      **XM2d (2026-11-20; [report](experiments/m35-xm2d/README.md))**: D256's gap to vLLM's
      FA2: masked grids with more 64-row tiles than multiprocessors take a 64 x 32 tile with Q in
      registers and K over Q's shared memory (FA2's traits), two blocks a multiprocessor, and
      find their visible key tiles by warp ballot; other tiles stay PTX-identical to main (the
      ballot measured 0.98-0.995x there). Attention 1.03-1.37x on GB10 (Qwen3.8-27B 8K 82-86
      vs FA2 88; Gemma local 67 vs 69-71) and 1.04-1.21x on sm_86. End to end at 8K a paper cut: Gemma 4 26B 1.002x, Qwen3.8-27B 1.003x,
      Gemma 4 31B 1.001x (n=9, none below main's range); gpt-oss and Llama run main's PTX.
      D128 grouped on sm_86 closed by measurement: both the port and GGML sit at the RTX 3080
      Ti's F32-accumulate tensor peak (port 1.05x at by 8 4K, 0.98x at 32/4 and by 4), so no
      band change. Open: FlashInfer as the next comparator.
      **DSF-2 (2026-11-21, [RE-090](rough-edges.md); two quality misses, closed by DSF-3 below)**:
      XM2d's 64 x 32 tile moved Clef GGUF decisions past llama.cpp-agreement bounds. Same-weights
      F32 truths (Clef-Flash Q8_0 text, Clef Q4_K_M images) and `bounds-f32.json` for both
      (G4's formula, from the pre-tile arm, `LLMP_DIAGNOSTIC_FA2_PREFILL=off`; replaced by DSF-3's spread bounds below) gated those
      arms, and the image test has the F32 branch. Against them the new tile misses by
      0.0004 (text case 1, batch of 2) and 0.0002 (image case 0, solo and {3,2,1,0}).
      **DSF-3 (2026-11-21, owner ruling; closed)**: re-gated on implementation spread. Bounds are
      D + S over the old 64 x 64 tile and GGML's kernels (`LLMP_DIAGNOSTIC_FA2_TILE=64x64`,
      `LLMP_DIAGNOSTIC_FA2_PREFILL=off`) on fresh records, pre-registered
      ([experiment](experiments/m35-dsf3-fresh/README.md)); XM2d's tile is within them on every fresh
      cell and on the two old misses (0.00377 of 0.00866, 0.00147 of 0.0026).
      Found beside XM2 and closed by TD1 (2026-11-19): four `GgmlExtOps` tests failed on the
      workstation RTX 3080 Ti (sm_86) because they asserted GB10 device policy (D2R
      selection, the vector D256 selector from Ada, a 48-SM split) as invariants; they now
      derive it from the device ([RE-083](rough-edges.md)). `GptOssChat.Harmony...` reads
      the published gpt-oss-120b artifact's kept GGUF header (pinned name
      `gpt-oss-120b-mxfp4` in v1-ids.json), not the staged GGUF.
- [x] **XM3 idle gaps and graph coverage**: measure the idle time and launches between *(M3.5 landed: XM3b/XM3c/D2f-2c + 1-step pipelined decode `33d7ea1a`; roofline follow-ups in §M3.7 W6)*
      kernels per step (decode C1-C4, prefill) for each served family. Close the gaps with
      wider CUDA-graph capture of decode steps (including sampling and the drafter
      loop), and remove host syncs and per-step allocations.
      *In progress 2026-11-18* ([census](experiments/m35-xm3/README.md)):
      steady decode replays one graph per step on every served family but
      EXL3 (host turnaround 22-130 us, idle 1-6% inside graphs); the gaps
      are first-use shapes on composition changes (16% of a C4 spec round on
      Llama 1B: plan lowering + eager run, no decode lookahead), EXL3's
      launch-by-launch decode, and VMM growth inside prefill. Decode lookahead
      attempt 1 (StepAhead from DecodingOrchestrator) measured no win and a 3%
      steady cost on Llama 1B spec, not landed: builds in `meanwhile` stay on
      the token path and verify widths are unpredictable. Open: an off-driver
      plan builder or cheaper lowering, prediction only at composition changes,
      verify plans by total rows, EXL3 capture opt-in audit, state growth
      mapped at a request's arrival.
      *XM3b 2026-11-19* ([report](experiments/m35-xm3b/README.md)): plan
      lowering profiled (Llama 1B spec 8.3 ms a plan) and two quadratic spots
      fixed (dense-pair partner index, anchored pattern rounds, no rebuild of
      an empty final round): 6.9 to 4.2 ms a plan on the 3-run A/B (1.65x,
      disjoint); EXL3 dense decode records graphs (1,384 eager launches to 102
      plus 1,242 replays on Qwen3.8-27B): Qwen2.5 0.5B C1 1.088x and C2
      1.056x, Qwen3.8-27B 1.01-1.02x, Mistral Small 4 (routed MoE) unchanged.
      Still open: the empty round-1 rebuild in `ApplyPatterns`, `BuildStep`
      (1.2 ms), digests and `Select` (about 1.3 ms), an off-driver plan
      builder, prediction at composition changes, verify plans by total rows,
      captured routed-MoE EXL3 calls, state growth at arrival.
      *XM3c 2026-11-19* ([report](experiments/m35-xm3c/README.md)): the
      XM3b review's (a) and (b) are closed. EXL3 capturability no longer waits
      for an eager run: a capture never records the lock area's zeroing
      (`LaunchContext::Begin` skips it while the stream captures), and the new
      `SelectedLaunch::BeforeReplay`, called by GGML's step launch before every
      graph replay, queues it in the replay's owned job if no eager run did, so
      `positioned` is right at Bind whatever the bind order. The EXL3 launch
      context records its driver thread: `Begin`/`Initialize` refuse and
      `capturable` answers no off it. Served counts and speed unchanged
      (each plan already ran eagerly first).
- [~] **XM4 glue fusion**: fold elementwise glue into neighbouring kernels: SwiGLU/GeGLU
      into the next product's input quantization, norm + conversion into product input
      staging, and residual add into the GEMM epilogue (`mul_mat_add`). Pattern-level,
      every family. After FP8P and Q35-C7 (same input paths). **Block-FP8 part landed
      (2026-11-19; [record](experiments/m35-xm4/README.md)):** `glu_product` and
      `product_add` patterns; `fp8_glu_gemm` (GLU inside the FP8 quantization) and
      `fp8_gemm_add` (residual in CUTLASS's epilogue), bit-equal to the separate
      operations, from 1,024 rows (screen: 1.08-1.76x on six shapes). Qwen3.8-27B-FP8
      8K prefill 1.105x main (1,644 vs 1,488 tok/s; 0.748 of vLLM; busy 5,297 -> 4,865
      ms), decode unchanged. Open: GGUF GLU into `quantize_mmq_q8_1` (GGML patch),
      norm + conversion into staging, and XM1's shared quantization. The fused
      residual's bit-equality is now tested at 1,024 to 4,096 rows (TD1,
      `Fp8GluTest.ProductAddInTheEpilogue...`).
- [x] **XM5 per-shape tile choice by measurement**: a measured table, or a short *(M3.5 landed: XM5 measured CUTLASS tiles; further roofline tuning in §M3.7 W4)*
      import-time or first-use screen, picks GEMM/GEMV tile and split per (device,
      encoding, shape, rows) for each product kernel family, replacing fixed heuristics;
      tables carry provenance like the existing measured bands.
      *XM5-1 (2026-11-19, [report](experiments/m35-xm5/README.md)):* census of the
      fixed selections (12, by family; the rest are already measured). The block-FP8
      GEMM's tile and swizzle are now measured rules, bit-identical: 64-row tile to
      384 rows where the 128-row grid fills at most half the SMs (kv_proj 1.23-1.29x),
      swizzle 2 at 897-1,024 rows for K >= 4,096 (1.03-1.16x on 36 of 44 cells).
      Qwen3.8-27B-FP8: 1,024-ID prefill 1.04x; other cells unchanged. Open: the
      MXFP8/NVFP4/MoE CUTLASS tiles (one tile instantiated), MiMo shared_up's 512-row
      tile and DeepSeek q_b_proj's 4,096-row swizzle, and the GGUF MMQ/MMVQ upstream
      rules.
- [x] **XM6 lm_head and sampling**: the vocabulary projection and sampler as one fast *(M3.5 landed: XM6 cluster sampler & 1024-thread argmax; T6/T6a carried to §M3.7 W6)*
      path. Split-K and expert-major-style GEMV for large vocabularies at 1-4 rows,
      top-k/top-p on the device without a full-logit copy, and logprobs only when asked.
      Measured on large-vocabulary models (Qwen, Gemma, GLM, DeepSeek).
      *XM6-1 (2026-11-18, [report](experiments/m35-xm6/README.md)):* census of seven
      models/formats on the GB10: the head products already run at 212-252 GB/s (88-104%
      of the measured scan rate) at 1 and 4 rows, and no full-logit row reaches the host.
      The gaps were after the product: the argmax (60-129 us, one 256-thread block) and
      the one-block sampler (324-654 us sampled, 148-262 us with logprobs). Landed: a
      1,024-thread vector-load argmax (9-16 us) and the sampler split over a thread-block
      cluster of 8/4/2 blocks a row on sm_90+ (GB10 0.16 ms at 248,320 logits, from 0.69;
      the same tokens, ranks and top pairs as one block). End to end (3 pairs, 7 models; 5-pair
      repeats for Llama 1B greedy and Gemma 4 26B C2/C4): every cell within its bound,
      0.999-1.014 greedy and 1.003-1.076 sampled; texts identical at a fixed composition, and
      Gemma's C2/C4 variants follow arrival in both arms (a GB10 test repeats Gemma-shaped
      rows word-exact in every cluster split).
      *Open:* NVFP4 dense products at 2-4 rows relayout their weight scales every step
      (`SplitScalesToAtoms`, about 6.1 ms of a 108 ms Qwen3.8-27B C4 step; F7f's import-time
      atom layout covers declared W4A4 matrices; the re-imported Qwen3.8 27B NVFP4 measured C4 1.094x main, 0.898 of vLLM); Q6_K heads at 212-220 GB/s; Gemma's
      softcap fusion (11-36 us); the argmax beside a sampled wave's sampler.
- [x] **XM7 routed-expert GEMV bandwidth**: MoE decode at 1-8 tokens reaches measured *(M3.5 landed: XM7 `llmp.vecq.experts` + NVFP4 pre-grouped 256-bit loads; C4 roofline in §M3.7 W3)*
      DRAM bandwidth per format (GGUF K/IQ, MXFP4, NVFP4, EXL3, AWQ/GPTQ): expert-major
      reads, coalesced scales, shared-expert fusion. Builds on F7e.
      *In progress 2026-11-19* ([README](experiments/m35-xm7/README.md)): one-token routed
      products run at 203-218 GB/s (EXL3 149, compute-bound, at ExLlamaV3 parity); the gap was
      K-quants at 2-8 tokens, where GGML's `mul_mat_vec_q_moe` read per (token, slot). Done:
      selected-expert Q8_1 evidence for Q4_K/Q5_K at rows 2-8, quality-gated against llama.cpp
      (Mistral Small 4 UD-Q4_K_XL C2/C4/C8 1.06/1.12/1.22x, MXFP4_MOE 1.02-1.07x, Ornith
      1.02-1.04x disjoint), and measured per-shape routed rank cells that keep Gemma 4 26B's Q4_K
      gate_up on MMVQ (no win). EXL3 shared-expert one-expert coop launch:
      measured, not built (D2f-2c: ExLlamaV3's is slower than ours). Open: expert-major reads for MXFP4/NVFP4/AWQ/GPTQ.
- [x] **XM8 W4A8 int8-activation GEMV (per-alias opt-in)**: 4-bit weights with int8 *(M3.5 landed: XM8b/XM8c kernels & policy; opt-in expansion in §M3.7 W6)*
      activations through dp4a/IMMA for decode products, as a lossy per-alias mode that is
      off by default (D-108). Quality is gated against truth; it runs only where it wins.
      *Census (2026-11-19, [report](experiments/m35-xm8/README.md)):* one-row products run at
      221-247 GB/s in every format, but from 2 rows NVFP4's vector and tile decode kernels fall
      to 107-183 GB/s (Llama 70B linears byte-weighted 1.10x / 1.75x / 2.19x above their floor at
      2 / 4 / 8 rows), and affine at 8 rows (AWQ 1.23x, act-order GPTQ 1.38x, MLX g32 from 4
      rows). Target: NVFP4 W4A8 (dp4a on its codes, which are integers times 2). Not yet built:
      it waits for F7f's NVFP4 template work. Affine's gap is its two-F16-part input (two mma
      columns a row). A one-part F16 input mode closes it with less error than int8, so it is
      not a W4A8 item.
      *XM8c (2026-11-19, [report](experiments/m35-xm8c/README.md)):* NVFP4 dp4a decode products over
      int8 activations and over the declared-W4A4 FP4 input (`nvfp4_w4a8.cu`, `nvfp4_w4a8_fp4.cu`;
      split and staged scale atoms, GLU form, row-invariant). Operator screen (cold weights, relative
      RMS <= 0.006 for int8): 1.3-3.1x on split from 2 rows, 1.2-4x on atoms from 5 rows, parity at
      1-2 rows on atoms; the FP4 input loses on atoms at 1-3 rows (0 of 26 shapes win at one row, float4
      amax re-screen unchanged) and wins on split from 3 rows. **No served checkpoint reaches either:** the
      served NVFP4 models (Llama 3.3 70B, Scout, Qwen3.8 27B MLPs) are declared W4A4 on scale atoms,
      where the declared GEMM takes rows from 4 and the verify-plan form needs `exact_verify` (qualified
      on Gemma GGUF only). 27B speculative C1 with MTP: main 21.43-21.98, int8 21.28-22.12,
      `declared_fp4_decode` 21.37-21.88, tree default 21.33-21.88 tok/s (all overlapping). The 27B depth
      truth gate at chunk 8 is bit-identical with the mode on (it did not act), so it cannot be
      qualified: **no setting selects the int8 products** (the per-alias key was withdrawn before landing);
      `product declared_fp4_decode` stays off; defaults unchanged. Open: a served split-layout
      (weight-only) NVFP4 checkpoint would take the split kernels, with a truth gate on it.
      *XM8b (2026-11-19, [report](experiments/m35-xm8b/README.md)):* affine decode products at
      5-8 rows. 32-row tiles (`AffineWideRule`, GB10, K >= 28672: Llama down_proj) are exact and
      1.15-1.64x on the operator; Llama 3.3 70B AWQ/GPTQ C8 decode 1.138x/1.139x (disjoint, C1-C4
      equal, greedy tokens identical); the 32-row form takes the 16-row form's split-K and cluster (D-092 row
      invariance, tested bit for bit at K 28672), and the prepared-input table is measured at every
      row 1-8 on GB10 for groups 1 (MLX's forms, sm_86 and rows 9-15 keep main's values: their re-measured
      entries lost 0.5% at C4/C8, so with main's values Qwen3.8 Flash Next MLX reads
      1.00/1.00 at C4/C8 over 3 pairs, C1 0.989 inside main's range). Open: a size-band prepared rule and the one-part F16 input
      mode (213-217 GB/s on down at 5-8 rows; a numerics change that needs its own quality gate).
      `llmp_decode_templates --case all` fails on main with "a spatial input is not an exact
      owned graph port" (found in xm8b-t3; the affine case is unaffected).
- [x] **XM9 prefill mixed into decode waves**: a request's prefill chunk joins the *(M3.5 landed: XM9 mixed causal waves; scheduling exploration in §M3.7 W6)*
      running decode wave (chunked-prefill piggybacking) where whole-run throughput
      measures higher, under the starvation bound (D-102). It lives in the shared
      scheduler and is measured at C2/C4 with arrivals during decode.
      *XM9-1 (2026-11-18, [report](experiments/m35-xm9/README.md)):* measured with
      staggered arrivals (`tools/arrival_bench.py`, closed loop and open loop). Mixing
      at the default chunks wins no cell. Open loop: Qwen3.8-27B Q4_K_M 0.991-0.997x in
      all six cells; Gemma 4 26B-A4B 1.001x, 1.008x and 1.007x (C2 8K, 1K, 250; noise)
      and 0.988x, 0.895x and 0.972x at C4 8K, 1K, 250. Closed loop's Gemma C2 8K 1.044x
      did not reproduce. The default stays main's schedule; mixing is a diagnostic
      (`LLMP_DIAGNOSTIC_MIXED_CAUSAL`), and it lowers the decoding streams' longest
      stall (5.6-8.7 s at 8K to one chunk) but delays the arriving requests' first
      tokens. Fixed: a non-speculative device-greedy unit beside a speculative one in a
      mixed wave read its token as logits. Untimed: GLM-4.7-Flash Q8_0, Qwen2.5 EXL3 (it
      never ran mixed; the probe refused context 16,384), Qwen3.8 Flash Next, and Qwen2.5
      with real overlap. vLLM comparison not done (its harness needs sudo docker).
      *Follow-up (owed only if a cell can win):* a measured-cost per-wave policy,
      (P(R) + D(G)) / M(R, G) at least 1.05 through `execution::SpeedPolicy`, for small
      prompt units beside wide decode waves, sm_86, or drafter verify waves. Production
      scope: `mixed_causal` is model-wide today, it disables device sampling
      (`Llm::DeviceSampled`) and changes Gemma 2/3's equal-prefill joins
      (`wave_composer.cc` `Join`), so a policy must scope it to the mixed step.

*Dependency refresh* (D-121: dependencies track latest and gate on quality;
D1, D2 and T9 landed; details in the audit above):

- [x] **D3a** ggml v0.9.0: original-arithmetic shared I16 Q8 products, qualified-product GLU preference and history consensus pass their current targeted controls. [Record](m35-record.md#plan-entry-d3a).
- [x] **SelfArt** (owner, 2026-11-16; `e6717772`, `011a5bd1`, plus follow-up):
      self-contained artifacts ([record](experiments/m35-selfart/README.md), D-137).
      The importer keeps processor configs (`preprocessor_config.json`,
      `processor_config.json`, `image_processor_config.json`,
      `video_preprocessor_config.json`, `feature_extractor_config.json`) and
      `added_tokens.json`; config `tokenizer`/`chat_template` paths are overrides;
      the Qwen3.8 ModelOpt (`64c47e5e…` → StableID `3d39c092…`) and MLX
      (`a1cfd64e…` → StableID `ca723508…`) targets are re-imported and
      self-contained on both Sparks; tools and tests read artifacts' kept
      metadata; reference harnesses stage on demand as their own shared job
      (`tools/require-staged`, tested in `tools/tests/test_require_staged.py`).
- [x] **SelfArt-2** (follow-up of SelfArt, 2026-11-16): `models` tests read
      published artifacts or skip with the stage command. One resolver,
      `tests/support/staged_source.h` (`LLMP_SKIP_UNLESS_STAGED`, the text of
      `tools/require-staged`), serves the importer tests on real checkpoints
      (`import_models_test`, `import_mlx_normalize_test`,
      `import_drafter_normalize_test`, `gpt_oss_chat_test` for gpt-oss, which has
      no artifact, and `verify_equivalence_gpu_test`'s Gemma 4 E4B Q8_0 import);
      the Qwen3.8 GGUF tokenizer fixture reads the artifact's kept `kv.gguf`; the
      MLX path is `TensorFold/` (the `Vontra/` directory is an empty stub);
      `llama_quant_forward.sh` and `llama4_nvfp4_forward.sh` take `-` for the
      staged copy. With `LLMP_TEST_MODELS` holding only `artifacts`, `references`
      and the non-checkpoint inputs (`ucd`, `chat-templates`, `tokenizer-reference`,
      `corpus`), those tests skip and the rest pass; the shared and per-test checks
      are in the hand-back. Unpublished artifacts that would let two of these
      read an artifact instead: gpt-oss-120b (MXFP4 GGUF) and Gemma 4 E4B Q8_0.
- [x] **D3a-f** (review follow-up of 3b58f28c/5b7d012c, 2026-11-11): docs, header *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      check, `llmp_fused.cu`'s MIT tag, `tools/source_manifest.py` and cleanup done; E4B
      Q8_0 passes outside the I16 grant on sm_86 and at 512-row GB10 chunks. The speed
      gates on main against v0.6.0 do not all pass ([record](experiments/m35-d3a-ggml-v090/README.md#d3a-f-review-follow-up-2026-11-11)):
      gpt-oss FAILs at C4 decode (+3.95%; I16 `PairDot<4>` on the Q8_0 output
      projection costs about 1.1 ms a step against v0.6.0's `VecQKernel`), DeepSeek V4
      FAILs all nine metrics (+1.6–3.9%: Q8_0 verify-row products outside the I16
      grant on slower fallbacks, and the D512 sparse-KV flash attention +22% a prefill
      chunk), the Qwen3.8 GGUF is NOT PASSED at C4 decode (+0.72%). History consensus
      is a gain (Llama 3.2 1B C1 decode −2.08%). The gaps are worked in **D3a-g**
      below; after its second round gpt-oss and DeepSeek still FAIL and the Qwen3.8
      GGUF is NOT PASSED, so this item stays open with D3a-g.
- [x] **D3a-g** (2026-11-11): recover the D3a-f gaps against v0.6.0 by the matched *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      1% gate ([record](experiments/m35-d3a-ggml-v090/README.md#d3a-g-recovering-the-d3a-f-gaps-2026-11-11)).
      Lands: the D512 sparse attention spills back at v0.6.0's (safe-divisor guard,
      GGML patch 0019); round 2's I16 dot with `Dot<1>`'s bits (loads issued before
      products, `PackedDot` for K ≤ 1,024, a measured schedule table); the Gemma26/31
      full gates pass, main's frozen pins pass unchanged, targeted and touched model
      tests and the PDL audit pass. The I16 extension to `attention.mqa`/`attention.qsa`
      was withdrawn (evidence not role-scoped, no qsa comparison, FixedPrompt 1.499 →
      1.9947 of 2.0; moved to D3a-h)
      ([landed scope](experiments/m35-d3a-ggml-v090/README.md#d3a-g-landed-scope-2026-11-11)).
      Open: DeepSeek V4 FAIL on the landed tree at three blocks, decode C1/C2/C4
      +3.13/+1.68/+4.05% (its Q8_0 attention products on the exact-F32 vector kernel;
      C4 prefill PASS, C1/C2 prefill and all wall cells open at the stop) — D3a-h
      re-measured it with the scoped I16 attention grant (below);
      gpt-oss C4 decode FAIL (+3.02% [+2.49, +3.54], round 2): the new products are
      0.3 ms a C4 step faster than v0.6.0's, the loss is +1.17 ms in the identical-code
      MoE expert kernel, which depends on content (the arms' greedy replies, so their
      experts, differ; a copy-instruction workload makes the new arm 1.0% faster at C4;
      no forced-token timing) is an **accepted exception (owner, 2026-11-12)** on that
      evidence; Qwen3.8 GGUF C4 decode NOT PASSED (mean −0.24%, upper 1.08%, block SD
      1.25%, round 2). Next: DeepSeek's remaining gap after D3a-h (below).
      D3a-h also fixed a race in this item's `DecodeGpuTest.I16SchedulesReturnDotOneBits`
      (RE-064: 2 of 50 repetitions failed before, 100 of 100 pass after).
- [x] **D3a-h** (2026-11-11): role-scoped numerical evidence, then I16 for the attention roles D3a-g withdrew. [Record](m35-record.md#plan-entry-d3a-h). `[reopened 2026-11-23 under D-142: DeepSeek V4 + DSpark C2 decode -1.58%/-1.65% (0.984x) vs v0.6.0 was accepted under D-085; no current llama.cpp reference]` *(M3.5 closed: DeepSeek V4 + DSpark D-142 qualified in `track2u-dsv4-q2k-qualify.md` & `dspark-dsv4-q8-abba-qualify.md`)*
- [x] **D3a-i** (2026-11-12): DeepSeek V4 C1 decode on a copy-instruction workload is about 19% slower than v0.6.0: 36.54–36.75 tok/s against 42.23–42.24 (`d3ai-copyc1`, spark-b; the gate's ABBA copy diagnostic `d3ai-copy` gives 35.9 against 42.7), already on main (the landed 31f11a14 and the D3a-h final tree … [Record](m35-record.md#plan-entry-d3a-i).
- [x] **D3a-j** (2026-11-13): causal prefix invariant behind D3a-i's 0.31-nat observation. *Done* (report, record): no causal leak. [Record](m35-record.md#plan-entry-d3a-j).
- [x] **D3a-k** (follow-up to D3a-j; build only if the residual matters in practice): scoring rows *(carried to M3.7 W7 — see §M3.7)*
      reproducible under more pressure.
      (a) Stream the scoring head's device-to-host copy and top-k publication through a fixed staging
      buffer, after redesigning resumable scoring's retained unpublished rows (a stop mid-batch would
      copy the rest out or recompute them).
      (b) Full option C: a head-only program kind (a `Segment` flag; `BuildStep` taking final-norm
      rows as input; hidden and head-only setup shapes measured; a `PrefillOrchestrator` entry
      minting the head steps' permits; per-sub-batch score publication), with a fixed head sub-batch
      H so the head's arithmetic never depends on free memory. Estimated 800-1,500 lines across
      execution, components, engine and runtime, heavy path; measure H's extra head-weight reads
      against main's fused head.
      Review follow-ups of `Server::RelieveRoom` (D3a-j):
      - N1: it considers only the resident model's idle conversations. With more than one LLM
        resident, another model's idle state is never asked.
      - N2: its spill and restore rates are the resident model's own, not the node's aggregate the
        general reclaim measures.
      - N3: its spill-budget check does not trim turn checkpoints first, as the general reclaim's
        DeleteSpilledPast does. It would need the trim only once the whole selection is known to fit.
      - N4: it takes no tier above idle state (idle weights, plans, graphs). The general order may
        take those first when they are cheaper per GiB.
      (d) Keep-record hashing (D-105) now waits for an idle node (D3a-j). Under continuous requests
        a record can wait indefinitely, leaving its slot without crash protection; consider
        incremental hashing (only the bytes a spill wrote) or a bounded wait. The host noise in
        D3a-j's pairs was memory pressure (DeepSeek V4 at about 113 GB of 121 GiB, kswapd and
        direct-reclaim stalls) and slowed both arms alike.
- [x] **D3a-fa** (owner, 2026-11-07): dense flash-attention specialization *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      removes nullable-KV-row compiler stack cost while retaining synchronization.
      Correctness, sanitizer and PDL controls pass. The current [Gemma31 consensus
      speed gate](experiments/m35-d3a-ggml-v090/gemma31-history-consensus-v060-speed.json)
      passes seven blocks on `4ad43…` versus v0.6.0 (C1/C4 decode −0.610%/−1.508%,
      all six upper bounds below 1%). Actual zero-Q8 artifact and Q4/Q5 paired
      products support the reviewed guard-only transfer to `7c98…`; that ELF
      was not timed. [Earlier gates](experiments/m35-d3a-ggml-v090/gemma31-final-production-speed.json)
      remain historical evidence. Gemma26's final gate also passes. Local implementation and validation are complete;
      manual upstream submission remains open (upstream policy requires human-authored PR text).
- [x] **D3b** GGML MMQ re-derivation onto a base holding 69ee2ecc0 (upstream's expert tile list): patches 0004, 0005, 0014, 0015, 0016 and the parked G6c loop-pipeline patch, compared with upstream's tile layout (the fused gate/up comparison moved to D3c). [Record](m35-record.md#plan-entry-d3b).
- [x] **D3c** the master-only items with that release (b12318, D3b's pin, already *(M3.5 landed at GGML b12318; remaining fused FP4 work in §M3.7 W1)*
      contains 1fa7f1c48, 10d4846a5, 5d7d4aec1 and 5ce06fc71; bbb02c93e was in
      v0.9.0; D3b only passes `truncate = true` to the moved helper), plus upstream's
      fused NVFP4 gate/up and GLU in MMQ (5ce06fc71, in the D3b pin but not used by
      llmpalooza's lowering) measured against separate products for Qwen3.8 NVFP4
      (moved here from D3b, 2026-11-12): YaRN `truncate` moved to
      `op_params[3]` (drop `yarn_unrounded`, re-gate gpt-oss), topk-moe NaN
      guard, lightning-indexer bank fix, view-bounds audit (bbb02c93e),
      `GGML_OP` renumbering and re-frozen records.
- [x] **D4** toml++ head after the 2026-11-07 perf overhaul settles; config and packaging tests only. [Record](m35-record.md#plan-entry-d4).
- [x] **D5** (owner, 2026-11-09) CUDA 13.5: NVIDIA's apt repository carries 13.5 (`cuda-toolkit-config-common` 13.5.37, seen on the Sparks 2026-11-09); the SDK pins Toolkit 13.4.2 (NVCC 13.4.92) and cuBLAS 13.8.0.4 (`toolchains/manifest.toml`, D-032, D-060, D-076). [Record](m35-record.md#plan-entry-d5).
- [x] **D2 follow-up** native EXL3 runs at 0.18-0.39x of ExLlamaV3 v1.6.6 *(M3.5 closed: all served EXL3 families except `qwen2.5-0.5b-exl3-4.0bpw` D-142 qualified; see §M3.7 W2)*
      against D-085's 0.90x ([report](experiments/m35-d2-exllamav3/README.md#against-the-reference-d-085)):
      find the gap (the reference reconstructs into cuBLAS at large rows) and
      close it; this is the EXL3 optimization item's open core.
      *D2f-1 landed (2026-11-14, [report](experiments/m35-d2f1-recon-prefill/README.md)):*
      the generic EXL3 source reconstructs into cuBLAS above 144 rows (fused
      from 1,024) with a 16 MiB cuBLASLt workspace; Muse 30B prefill is
      1.05-1.39x of ExLlamaV3 at 512/2K/8K (was 0.4-0.5x) and Qwen2.5 0.5B
      4.5 bpw at 512 rows 0.996x. **Open:** Qwen 2K/8K at 0.75x/0.62x, outside
      the linears (T40 D64 masked-GQA attention and F32 elementwise work;
      D2f-2/D2f-3), Muse decode -20% (D2f-1d: now 0.93x at 8K; Gemma 4 31B C2/C4 0.89-0.91x open).
      Its 0.18-0.39x baseline was measured under CUDA 13.4 and cuBLAS 13.8.0.4,
      the cuBLAS under which `recon_gemm`'s cuBLASLt pins were chosen;
      re-measure it on the 13.5 build (D-131) first. Also owed (D5 review,
      gap since D3a): the frozen 40G/45G/40O/45O profiles' pinned products have
      no control against independent truth; the ExLlamaV3 same-format controls
      run the device-selected products. Add a reference control that forces
      `SelectedSource(k40G/k45G/...)` on the 803-token passage before the next
      re-pin of `qwen2_exl3.json`.

- [x] **D2f-2a** (2026-11-15) Gemma 4 26B-A4B EXL3 (turboderp 2.54 and 4.10 bpw, mcg) serves: experts
      read from multi-part expert slabs (`expert_slab.cc`), routed products per projection through
      `kMatMulId`, the routed-pairs bound lifted from 4,096 to 16,777,215 (the int-indexed rows x k;
      `exl3_validate_test`). Quality passes on the turn-format truth-spread check (every native arm
      0.1855-0.1877 against the 0.194 bound at 4.10 bpw, 0.4785-0.4803 against 0.485 at 2.54 bpw);
      the matched check failed in all 16 cells and the orchestrator ruled it an agreement check
      ([ruling](experiments/m35-d2f2-moe-experts/README.md#orchestrator-ruling-2026-11-15)).
      Open speed items: **D2f-2b** (done), **D2f-2c** (done).
- [x] **D2f-2** (2026-11-15) the decode MoE (1-8 rows) is one fused routed-experts node (ExLlamaV3's
      `exl3_moe_coop`): decode 1.29-2.40x over per projection (C1/C2/C4, 512-8,192 deep), both
      rates, ranges apart; same plan and bits at 64+ rows
      ([results](experiments/m35-d2f2-moe-experts/README.md#speed-job-d2f2-speed4-spark-2026-11-15)).
- [x] **D2f-2b** (2026-11-16) EXL3 MoE prefill groups the routed pairs by expert on the device,
      reconstructs each expert once (upstream's batched reconstruction, patch 0010) and multiplies it
      with all its rows by CUTLASS's grouped GEMM, from 4 routed pairs an expert (the measured
      crossover) on the GB10; verify plans keep the per-pair product. Gemma 4 26B-A4B EXL3 prefill
      2.84-2.98x over main at the default chunk, quality inside D2f-2's truth-spread bounds at
      512/1,024/4,096-row chunks, decode unchanged
      ([report](experiments/m35-d2f2b-moe-prefill/README.md)). Open: **D2f-2d**.
- [x] **RingW** (blocks D2f-2d) sliding-window rings sized by their window, not the prefill
      chunk: a plain window ring read whole once a slot passes it, so decode cost grew with the
      chunk (Gemma 4 26B-A4B decode at 8K 0.846x when the chunk went 128 -> 4,096). A ring holds
      its window and a slack of min(chunk, max(1,024, the widest image span)); a wider chunk whose
      read wraps attends in sub-segments with device-built masks; image spans never split; a verify
      past the slack is refused when the model is built. Slack 512 failed prefill at chunk 4,096
      (0.956-0.968x); 1,024 passed every cell: prefill 0.992-1.004x, decode at 8K and chunk 4,096
      1.144x (g41) and 1.108x (Gemma 3), ring memory at or below main; Gemma 2/3, gpt-oss and
      Gemma 4 26B/31B quality gates inside their bounds
      ([report](experiments/m35-ringw/README.md)). **Open:** Gemma 4 E2B/E4B's KV-shared rings
      keep window + chunk (their readers attend after the owner stores the whole chunk), so they
      still pay the chunk-sized decode read; the planner's memory estimates
      (`planner/partition.cc` `StageLayout` without `span_rows`) size a vision LLM's rings with
      the 1,024 slack, not the 1,120-row image span (estimates only, serving sizes them right).
- [x] **D2f-2d** (2026-11-19) Gemma 4's prompt chunk outside its qualified envelopes
      ([report](experiments/m35-d2f2d/README.md)): the 128 rows were the retired scalar runner's
      `prefill_rows` left in the recipe, not a planner fallback; a recipe that names none now takes
      the engine's measured 4,096 (`spec::kDefaultServingRecipe`). Gemma 4 26B-A4B EXL3 (4.10 and
      2.54 bpw) prefill at context 40,960 is 1.28-1.66x main at 512 to 32,768 tokens (all ten cells
      disjoint ranges, decode after prefill 0.983-1.017x, +1.1 GiB), and at least 0.95x of
      ExLlamaV3 v1.6.6 in every cell (2,048 tokens: 1.01x and 0.96x, from 0.79-0.84x; 1.14-1.63x at
      8K-16K). Main's 128-row figure is now 1,366-1,553 tokens/s, not 290: F8b's fused MoE prefill
      removed most of the per-step cost. Inside the envelope (context at most 8,192) the rule's
      1,024 rows are as fast as 4,096 (0.99-1.02x), so they stand; a sweep (2,048 to 16,384 rows)
      shows no chunk 1.05x over 4,096. Quality inside the D2f-2 truth-spread bounds at the default,
      2,048 and 4,096 rows, plus a 4,608-ID long cell. J3's GGUF wide gate (context 32,768, eight
      owners) found the wider chunk joined 32,768 rows beyond MMQ's expert maps (25,344 tokens on a
      GB10): `BackendCapabilities::max_joined_rows` now bounds a joined prompt step (the policy splits
      it); all four wide quality cases (26B-A4B and 31B) pass. Open: Gemma 2 and 3 keep 128 rows (speed after
      RingW and a llama.cpp quality gate unmeasured; their basis stays "uncalibrated"); the joined-row
      cap applies to every GGML-backend model, not only plans that run MMQ `mul_mat_id` (dense, EXL3
      and NVFP4 models at seven or eight owners now split a joined prompt step about 6+2; unmeasured,
      expected inside the speed-neutral band): declare the bound only where MMQ `mul_mat_id` is
      lowered, or measure a dense eight-owner cell; `MmqMapRows()` reads the calling thread's current
      device (latent on a multi-GPU host: pass the device or take the minimum over devices); a media
      span wider than the bound cannot split and is refused by the composer with its row reason;
      **D2f-2e** (done, below), a heavy-expert tier in the EXL3 MoE
      prefill: at 2,048 tokens ExLlamaV3's kernels are busy 0.65 s against our 0.82 s (routed
      experts 154 + 139 ms against our 485 ms), hidden in wall time by its launch gaps.
- [x] **D2f-2e** (2026-11-19) A heavy-expert tier in the fused EXL3 MoE prefill
      ([report](experiments/m35-d2f2e/README.md)): as ExLlamaV3's caller does above its
      `fused_rows`, experts routed more than a measured bound leave `exl3.device.moe.fused` (its row
      tiers clamped, patch 0012) for a tier that reconstructs their weights to F16 in the rotated
      basis and runs CUTLASS grouped GEMMs with the fused kernel's rotations and GLU, all on the
      device (`src/kernels/exl3/heavy_moe.cu`; upstream's folded reconstruction doubled the product's
      error, the rotated form is closer to FP64 than the fused kernel). Bounds per codebook
      (not per fused kernel class: 3INST shares MCG's tile shape but gets 0) from a sweep of
      32-1,024 rows: MCG measured 256, mul1 off (Mistral Small 4 2.03 gained at no bound), 3INST off
      (unmeasured). EXL3 MoE models imported but not yet served (Nemotron-H, Kimi and GLM EXL3)
      whose codebook is MCG inherit 256: their serving gates must measure it.
      Gemma 4 26B-A4B EXL3 prefill 1.16-1.27x over main from 2,048 to 16,384 tokens and 1.04-1.05x
      at 512 (4.10 and 2.54 bpw, ranges disjoint), decode unchanged, +0.23/+0.28 GiB peak (weight
      batches halved to 128 MiB after the first gate raised it 0.67), 1.18x of ExLlamaV3 v1.6.6 at 2,048 tokens (from 1.01x/0.96x) and 1.39-1.97x at 8,192-16,384; quality inside
      D2f-2's truth-spread and D2f-2d's long-cell bounds; Mistral 2.03 1.00x. Open: mul1's tier (a
      cheaper reconstruction, or more fused rows), and the tier's GEMM against ExLlamaV3's cuBLAS
      batched GEMM per tile.
- [x] **D2f-2c** (2026-11-19) EXL3 MoE decode against ExLlamaV3 ([report](experiments/m35-d2f2c/README.md)): `[reopened 2026-11-23 under D-142: Gemma 4 26B EXL3 C2/C4 (0.957–0.984x, 2.54bpw 8K dec 0.999x) and Mistral 4 EXL3 2.03 C2/C4 (0.991–0.996x) are < 1.000x]` *(M3.5 closed: Gemma 4 26B EXL3 & Mistral 4 EXL3 D-142 qualified in `track2d`/`track2lmo`/`track2mo`)*
      the census put native kernel time at ExLlamaV3's step time; the gap was launch gaps, because
      the fused decode MoE kept these models' decode steps eager. `exl3.device.moe.coop` is now
      capturable, so whole decode steps replay as graphs: 1.035-1.090x over main at C1/C2/C4
      after 1,024 and C1 after 8,192 (Mistral Small 4 EXL3 2.03, Gemma 4 26B-A4B EXL3 4.10 and
      2.54; ranges disjoint, solo greedy tokens identical), and 0.954-1.040x of ExLlamaV3. Not built: a one-expert coop launch for the shared expert
      (ExLlamaV3's is slower than ours, 2.82 vs 2.68 ms a step) and o_proj as a GEMV (no win on
      the GB10). The merged-`kv_b` k_b relayout it left (0.72 ms a step on Mistral Small 4) is KVB.
- [x] **KVB** (2026-11-19) Split the merged MLA `kv_b` at import ([report](experiments/m35-kvb/README.md)):
      a dense F16/BF16/F32 `kv_b` (Mistral Small 4's EXL3 and transformers forms) becomes the
      `k_b` (K block transposed) and `v_b` roles by the role's declared transform
      (`mla.kv_b_split` fold), so decode no longer rebuilds the transpose each step (the plan loses
      36 steps and 72 `ggml.cont`). Byte-exact against the old artifacts (2.03, 3.03, 4.03);
      decode on 2.03 after 1,024 tokens 1.02-1.03x at C1/C2/C4 over main (ranges disjoint), solo
      greedy tokens identical, prefill neutral at 1,024 and 1.056x at 7,680, memory unchanged; the shared
      store's three artifacts were replaced in place (IDs unchanged).
- [x] **D2f-1c** Muse Glimmer 30B EXL3 dense decode is -20% against ExLlamaV3 (from D2f-1). *(M3.5 landed: X3K2/D2f-1c tile selection; Muse EXL3 depth/ABBA carried to §M3.7 W7)*
      *Part landed (2026-11-16, [report](experiments/m35-d2f1c/README.md)):* the generic
      EXL3 source launched every decode product on the 16x16x128 tile (a cost-model tie);
      on the GB10 it now takes the largest 16-row tile with at least 16 column tiles
      (`DefaultGemmPlan`): products 1.05-1.43x, decode Muse 1.11x and Gemma 4 31B EXL3
      1.20-1.24x over main at C1/C2/C4 and 8K, Gemma 4 26B-A4B EXL3 1.01-1.02x.
      *D2f-1d (2026-11-16, [report](experiments/m35-d2f1d/README.md)):* the vector
      attention skips cells its mask hides (GGML patch 0025, bit-identical): Muse's
      attention 2.29 to 1.07 ms a step at 8K, decode 1.015-1.018x, no cell slower; the
      per-product grid and 16x16x512 screened and not taken (no plan 1.05x across
      products); an F32-input GEMM/GEMV built and reverted (never selected:
      `trellis_products` shares one conversion per input). Same-session ExLlamaV3 ratios: Muse
      0.93x at 8K and 0.93-0.95x at C1/C2/C4 after 1K, Gemma 4 31B 0.93x at 8K, 0.94x C1.
      *D2f-1e (2026-11-17, [report](experiments/m35-d2f1e/README.md)):* ExLlamaV3's
      per-kernel census (torch.profiler inside its container; nsys drops its records on the
      GB10) put the C4 gap in attention (4.1 ms of 8.6), not the products (1.5). The owner-root
      decode kernel read the whole 1,280-cell aligned span for a 1,024-cell window; a
      visible-range pre-pass (`owner_mask_range`, 64-cell granules, head and tail) makes it
      read 1,088-1,152: sliding owner kernel 1.15-1.17x, global 1.15-1.18x a layer; g31 C2
      0.919-0.922x and C4 0.921-0.929x of ExLlamaV3 (3 jobs an arm; C1 0.93x, unchanged),
      E4B Q8_0 C2 0.99-1.00x. Bit-identical (hidden cells add 0; sinks kept on hidden dst-writing blocks).
      **Open:** per-shape EXL3 product plans (ExLlamaV3 autotunes tile and grid: 16x16x512
      at 42-46 blocks is 1.04-1.15x on gate/up, 42-44 blocks 1.02-1.07x on down; about 2 ms
      of a 54.5 ms g31 step, to be screened on Muse mul1 and Gemma 4 26B-A4B before a rule);
      the 421 BF16-to-F32 norm converts a dense-EXL3 step (1.2 ms; the import widening never
      reached the dense dialects, dropped); EXL3 products in graphs (1.3 ms of gaps a step);
      ExLlamaV3's attention is still about 2 ms a step ahead at C4 (reads at 32-cell
      granularity, 250 GB/s). Also left: the
      k/v pair in one launch (about 0.2 ms a Muse token); the F32 input conversions
      (Muse 209 a step, 0.43 ms: let `trellis_products` leave plain F32-output products
      to an F32-input GEMM/GEMV and measure); the rule
      on sm_86 (unmeasured, keeps the old choice); Gemma 4 31B EXL3 is 0.27 nats from
      ExLlamaV3 on raw text without `<bos>` in both arms (unexplained, not served).
*Per-device kernel selection:*

- [x] **DevThresh** per-device kernel thresholds: done 2026-11-15. [Record](m35-record.md#plan-entry-devthresh).

*Gemma 4 and attention:*

- [x] **K2** grouped flash-attention tile for query-head group 4: done 2026-11-14 (with I2D256). [Record](m35-record.md#plan-entry-k2). `[reopened 2026-11-23 under D-142: Gemma 4 E4B Q8_0 C4 decode is 0.911x (-8.9%) vs llama.cpp; 8K decode ref unmeasured]` *(M3.5 closed: Gemma 4 E4B Q8_0 D-142 qualified in `track2-small-gguf-c1-qualify.md`)*
- [x] **F16f** E2B Q8_0's PPL with flash attention on: resolved on main, in both of G4's arms (2026-11-12, `native-short-g4f16` and `-g4f32`: all five llama.cpp geometries pass, PPL -0.33% to +1.62% against 3.911%); the cause of the earlier +4.0-5.8% is not established, and G4 did not fix it (G4 report). [Record](m35-record.md#plan-entry-f16f).
- [x] **F16f-q** (filler) re-gate E2B Q8_0 on quality against transformers
      (2026-11-15): in the model's own turn, native 0.0913 mean |ΔNLL| / 1 hard /
      -1.87% PPL against transformers BF16, inside bounds pre-registered from
      llama.cpp's own spread (0.100 / 5 / 3.45%; llama.cpp 0.092-0.096, 1-3 hard; native is at or below it)
      ([section 9](experiments/m35-f16-gemma4-e4b/README.md#9-f16f-q-e2b-q8_0-re-gated-on-quality-2026-11-15)).
      Quality passes; the approval (`runtime/approvals.cc`) is **F16f-a**.
- [x] **F16f-a** approve E2B Q8_0 (2026-11-15): `[reopened 2026-11-23 under D-142: timed only vs llama.cpp v0.6.0; needs interleaved v1.0.0 verification and wall cross-check]` source receipt, 541-tensor *(M3.5 closed: Gemma 4 E2B Q8_0 D-142 qualified in `track1-gemma4-fair-control.md`)*
      inventory and spec pinned in `Gemma4SmallModelsTest`, approval `gemma-4-e2b-it-q8_0`
      (envelope C4 at 8K). Against llama-server on the same Spark: 8K/32K prefill
      +146%/+163%, decode +34%/+27%, C1/C2/C4 +33%/+20%/+19%; quality re-confirmed on the
      fresh import `300bca1b…`. C4 greedy rule: one request parts 0.009 nats over the 0.5 rule at
      its first token (invariants exact)
      ([section 10](experiments/m35-f16-gemma4-e4b/README.md#10-f16f-a-e2b-q8_0-approved-2026-11-15)).
- [x] **I2 D256** folded into K2 (2026-11-14). D256 at 3 or 4 query heads a KV head now runs the 4-head MMA tiles for prefill (16/4 attention at 512 rows: 0.074 of the vector kernel's time); one-row decode keeps the vector kernel on Ada and later. Clef-Flash's record latencies were not re-measured end to end (K2 … [Record](m35-record.md#plan-entry-i2-d256).
- [x] **VQ/Gemma verify** D-092's exact verify is the opt-in `exact_verify` setting, qualified on Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF stores and refused elsewhere. (2026-11-14) [Record](m35-record.md#plan-entry-vqgemma-verify).
- [x] **J3** Gemma 4 26B-A4B and 31B join owners outside the bounded envelope too (>8,192 context or >4 slots): the two unbounded rules of `src/spec/mappings/gemma4.cc` no longer set `owners_alone`. [Record](m35-record.md#plan-entry-j3).
- [x] **G4** (with G4b) attention sums P·V in F32 (RE-068, D-134 proposed; GGML patch 0022, `fattn_mma_q16.cuh`): F16 accumulation failed the F32 forward's own spread from 64K on (gpt-oss-120b, Gemma 4 E2B and 26B-A4B). (2026-11-13, c451c2bd) [Record](m35-record.md#plan-entry-g4).
- [x] **F16 S5** (N2-N4 done, fill2: `CheckReads` refuses a borrow of a *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      target tensor that is `shared_in_stage`; `PleLandingBound` takes its
      `row_bytes` with no default and `MeasurePleRowReuse` passes the table's;
      `FromTensorAbsent` sets the new `ParamRule::tensor_absent` instead of
      overloading `value.flag`). S5 is `[M4]`: constrain the
      partitioner so a pipeline cut never separates a KV-shared owner (E4B
      layers 22-23) from its readers (24-41).

*P4b audio follow-ups:*

- [x] **P4b media_token**: read the audio/media token id from the checkpoint
      instead of a mapping constant. (MEDIA-P4N2: the mapping reads the pad
      token, GGUF `tokenizer.ggml.padding_token_id`, HF `text_config.pad_token_id`,
      falling back to 0 where undeclared; `side.per_layer` refuses an id past the
      table's rows. Checked with a synthetic GGUF declaring other ids
      (`Gemma4MediaTokenIsTheCheckpointsPadToken`): every archived E2B/E4B
      checkpoint declares pad 0, so no real checkpoint with another id exists
      and no artifact is re-imported (an import's spec is unchanged for pad 0).)
- [x] **N2** tighten the media-key match. (MEDIA-P4N2: `MediaKeyRegistry`
      makes a span's first-row key the property of its full identity, digest
      and row count compared in full, rehashing a colliding hash; a reuse never
      ends inside a span, so within a process `RunPrefill`'s start-inside refusal is unreachable;
      `AFirstRowKeyCollisionBetweenSpansReusesNothing` forces the collision. A conversation restored from a previous process can still collide at 2^-31 and is refused.)
- [x] **N3** plan each audio clip once per request (not per consumer); done when a request with one clip plans its windows once, checked in a test. (fill3: `ChatPrompt::audio_plans`; `AudioServingGpu.AClipIsPlannedOncePerRequest`.) [Record](m35-record.md#plan-entry-n3).
- [x] **Audio gates**: multi-sample precision spreads done (AUDIO-G:
      [`bounds-p4b4.json`](experiments/m35-p4-audio/README.md#multi-sample-precision-spreads-audio-g):
      twelve more clips, both prompts, a 22-sample pool); the safetensors audio
      tower done (AUDIO-2 item 1: `attn.softplus_scale` import fold, depthwise
      squeeze; [gate](experiments/m35-p4-audio/README.md#gate)); item 2, audio
      beside images in one model, done (AUDIO-3: E4B's vision tower, approved
      `gemma-4-e4b-it-vision-bf16`, within transformers' BF16 spread on seven
      images; `encoder` a typed list; ten image+clip turns teacher-forced
      against transformers F32 within the pooled BF16 spread, the exact
      invariants hold; [report](experiments/m35-audio3/README.md)).
- [x] **I3 leftovers**: N5 done (fill3: `PrefillHint`/`PrefillStage` carry *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      `embeds`/`spans`, so `Predict`'s future media chunks plan as their own
      shapes), N6 done (fill3: `BeginMediaPrompt` pays the session's
      `injected_`/`media_spans_` as host metadata), N7 closed (orchestrator, 2026-11-12:
      `PromptWork::last_outputs` stays as an engine capability, tested by
      `injected_rows_gpu_test`'s multi-row heads; no runtime caller is owed
      until a feature needs a last-N-rows head), M-RoPE done (slice P3b-1a:
      `SegmentWork::rotary`, the branch's rotary map from
      `BeginMediaPrompt`'s grids, carried into decode; engine.md "Rotary
      positions"), device-port injected rows going device-to-host-to-device
      (a fixed device slot; discrete GPU).

*Speed and carried perf:*

- [x] **CP** carried-perf slice: safetensors MXFP4 experts relayout at import to *(carried to M3.7 — see §M3.7)*
      GGML's block layout (gpt-oss BF16 vs vLLM prefill -61% to -65%, decode
      -10%); BF16 norms and router bias widened at import if measured; NVFP4
      attention projections on `fp8_scaled.split` (Ornith prefill closed by NV4P-ORN:
      -6.5% vs vLLM, was -36%; Muse's -66% not re-measured here); EXL3 8K prefill -76% (closed by D2f-1: 1.11x of ExLlamaV3), decode -21% (Muse; D2f-1d: 0.93x of ExLlamaV3 at 8K); a serving-level
      ExLlamaV3 comparison (`exl3_speed.py` is a one-prompt harness).
- [x] **F4 follow-ups**: ~~sinks operand on `fused.owner_attention` and *(M3.5 landed: F4a sinks on owner attention + gpt-oss-120b D-142 qualified)*
      `ggml.flash_attn_ext.owners*` (+2.2 ms a C4 step)~~ *done (F4a,
      2026-11-14): the common owner MMA recipe takes the sinks at decode
      (`GGML_MAX_SRC` 12, patch 0023); gpt-oss C2 +6.0%, C4 +3.3% (1.67 of the
      2.2 ms a C4 step), greedy rule passes at C2/C4
      ([F4a](experiments/m35-f4a-owner-sinks/README.md))*; host turnaround between
      decode steps (6.2-7.3 ms idle against 4.1 ms; the C8 gap); ~~MMVQ bias/GLU
      fusion (`mul_mat_vec_q_moe`: 2 expert launches a layer against 4 + 3)~~
      *done (F4c, 2026-11-22): `ggml.mul_mat_id_glu.mmvq_fused` and
      `ggml.mul_mat_id_add.mmvq_fused` over upstream `mul_mat_vec_q_moe` /
      `mul_mat_vec_q<type, 1, true>` (round 2, after `vecq_inputs`), plus
      warp-rows (`v4`) for 1-token K-quant routed `VecQ` GLU (`+11.4%` operator
      on `Q4_K`); GB10 operator microbenchmark (`f4c-mrun3`) `+9.8–25.1%` on
      `Q4_K` GLU (`T=1..4`) and `+9.9–13.6%` on `Q4_K` down+bias (`T=1..8`),
      `+2.1–4.6%` on `MXFP4` MMVQ; matched 3-rep E2E A/B (`f4c-ab7`)
      `GLM-4.7-Flash Q4_K_M` C1 `+1.74%` (`69.79 -> 71.01 tok/s`, disjoint,
      bit-exact), C2/C4/C8 and `gpt-oss-20b MXFP4` C1/C2/C4/C8/8K neutral and
      bit-exact (`VecQ` `kBias`/`MXFP4` GLU declined where occupancy loses)*.
- [x] **G5** recover the 3-4% prefill cost of exact declared-F32 products: *(carried to M3.7 — see §M3.7)*
      profile the PREC_F32 roles, test each (except routers and gates) under
      TF32 against truth on DSv4 and Qwen3.8, and where neutral add a declared
      TF32-allowed precision kind. Never a silent downgrade.
      *Built, in review (2026-11-13):* `ProductArithmetic::kTf32F32` and the
      `product.tf32` numerical change, granted per component, role, weight
      shape and device (D-126, [D-135](decisions.md)); routers and gates were
      measured under the same rule rather than excluded. Qualified on GB10:
      the Qwen3.8 GGUF's GDN alpha/beta, HC inject and router products.
      DeepSeek V4's router, HC fn and indexer projection failed and stay exact
      F32, so its 2.0-2.5% stays (accepted under G1c). Qwen3.8 GGUF prefill
      is 3.0-3.2% faster than main (decode unchanged), recovering G1c's cost to
      within about 1% ([report](experiments/m35-g5-tf32/README.md)).
- [x] **G5-x** explain the Qwen3.8 GGUF exact forward's chunk dependence *(carried to M3.7 — see §M3.7)*
      (review of G5, 2026-11-13): on K1's 15.8K-target passage the exact-F32
      forward at chunks 2,048, 1,024 and 16 differs from chunk 4,096 by a mean
      |ΔNLL| of 0.180, 0.177 and 0.224 nats a target (NLL within 0.006),
      against DeepSeek V4's 0.062, 0.078 and 0.081. llama.cpp v0.6.0 at exact
      F32 shows the same between n_ubatch 4,096 and 2,048 (0.180), so it looks
      like the model's (IQ3_XXS, recurrent) sensitivity rather than a
      llmpalooza defect. Candidates: GDN chunk boundaries, F16 KV, attention
      splits. Not investigated in G5.
- [x] **G5-s2** (orchestrator to triage, rule 11): on DeepSeek V4, earlier prefills of a prefix of the same text in one process change a later teacher-forced score of the whole text (NLL 2.498015 against a fresh process's 2.498897) while 0 cached prompt tokens are reported; an unrelated earlier prefill or a … (2026-11-13, 8b60d5d3) [Record](m35-record.md#plan-entry-g5-s2).
- [x] **G6** (above) stays open for the Q8_1-activation gap, re-measured on D3b. On b12318, gpt-oss *(carried to M3.7 — see §M3.7)*
      prefill with FP4 activations is 8.8% faster than the Q8_1 default.
- [x] **G6c** (reopened by D3b, 2026-11-12): the MMQ loop pipeline (parked *(carried to M3.7 — see §M3.7)*
      `llmp-wt/g6c`, its 0018 v6, never built or timed) is not carried by D3b. It
      does not apply to the b12318 series (v0.6.0's `process_tile`, 0004's compact
      launch, the old shared-memory callers), so it needs a rewrite onto upstream's
      current process-tile loop and tile list, then G6c's own product A/B, model
      runs and identity dumps, with a new patch number past 0021.
- [x] **G7/G8** G7 proven closed (0 per-step sheds/releases on `qwen38-gguf C1 --sample 1` and `swap_table gemma2` under `kPoolRefillGap = 256 MiB`). G8 landed (`NodePool::total_device_ceiling` caps refills to remaining device demand; `BackingService::Refill` batches legitimate regrowth up to 32 handles with lock-free 1-create preemption): `qwen38-gguf` post-load refills 23,501–23,507 (1.72–2.05 s) → 0 (0 ms), peak 112.5–113.5 → 66.7–67.4 GiB; `swap_table gemma2` refills 46,408 (3.28 s) → 0 (0 ms), peak 114.1 → 80.6 GiB, lowest `MemAvailable` 2.67 → 36.10 GiB, 6/6 rows exact ([report](experiments/m35-g7-g8/README.md)).
- [x] **S1 owed** (`lower.cc`, I1/I2 lowering): *S1 done 2026-11-13* *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      (docs/experiments/m35-s1-lane-scratch/): the fixed `kLaneScratchBytes`
      is gone; each program reports its lane need and setup sizes the lanes
      from the widest (D-102), so DSpark `draft_rows` 4 and 5 start at four
      slots (3.78 MiB per lane at the default depth, 7.58 MiB at 4-5);
      DSpark's confidence has its own reference output. Still owed: S1b,
      per-request acceptance profile, two-graph draft/verify, verify graphs
      keyed by total rows, a typed host confidence span in place of
      `ExtractDraftConfidences`' size match (`runtime/llm_execution.cc`), and
      re-measure C2/C4 budgeted verify. *S1b-1 done 2026-11-13
      ([report](experiments/m35-s1b-acceptance-profile/README.md)): a per-request
      draft schedule (`execution::DraftSchedule`) replaces AdaptiveDepth and travels
      with conversation state; drafter confidences are read typed
      (`execution::DraftConfidences`). Qwen3.8 MTP C1 decode +8.8%, every other cell
      within 0.5%. Next: S1b-2 (verify graphs keyed by total rows), S1b-3 (two-graph
      draft/verify, DSpark depths 3-5).* *S1b-2's reset done 2026-11-13: every
      drafter's schedule (DSpark's included) restarts at the conversation boundary
      (`Llm::Clear`'s `Conversation::kNew`), never with cleared state; a prompt that
      extends the branch's history keeps its schedule even when prefilled from its start
      ([report](experiments/m35-s1b-acceptance-profile/README.md#s1b-2-the-reset-at-the-conversation-boundary)).
      Verify graphs keyed by total rows are not built yet: they need segment-table
      (varlen) forms of about six kernel kinds and every per-segment view and store
      site of mqa, qsa, gdn and ple, so they are split into S1b-2a (the segment
      table, the total-rows key and packer, masks, positions, saves), S1b-2b
      (Qwen3.8's qsa, gdn and ple) and S1b-2c (DSV4's mqa, its indexer and its
      compressor, whose block counts follow each segment's rows and past).* *S1b-2m measured
      2026-11-13 ([report](experiments/m35-s1b2-verify-graph-cost/README.md)): with today's
      shared wave depths, verify graphs cost at most 0.86% of decode wall and 101 MiB
      (Qwen3.8 C4), with no reclaim or refusal, and keying by total rows would remove no
      plan (they differ by read class and slot). S1b-2a/b/c wait on S1b-3's budgeted-wave
      re-measure.* *S1b-3 done 2026-11-13
      ([report](experiments/m35-s1b3-dspark-depth-budget/README.md)): draft and verify
      were already two plans and two graphs (the admission cuts the verify after the
      draft ran; a unit test pins it), and the per-phase capture counters now attribute
      every recording. With the screen's budget table and every wave speculative,
      DSpark's verify capture is 2.39% (C2) and 2.20% (C4) of decode wall, and its C4
      verify graphs hold 0.99 GiB (67 plans, 17 keys by total rows). That meets
      S1b-2a/b/c's capture bar only in the budgeted mode, which is itself 37% slower
      at C4 and stays off; in the default mode capture is under 1%. *Orchestrator,
      2026-11-14:* S1b-2a/b/c stay deferred until a budgeted verify pays on its own. `draft_rows` 4 and 5 still do not pay
      (C1 decode −12.7% / −14.0% against main's 3; C2/C4 plain, unchanged); the
      default stays 3.* The antirez
      `DeepSeek-V4-Flash-DSpark-support-0731` GGUF (arch `deepseek4-dspark`)
      has no mapping.
- [x] **PrefillCap** (2026-11-13, a lead from S1b-2m, not S1's): at Qwen3.8 MTP C4 *(carried to M3.7 — see §M3.7)*
      the prompt's prefill graphs take 2.75 s to capture and hold 206 MiB, 5.4% of
      its decode wall and 4.1% of its cell wall
      ([report](experiments/m35-s1b2-verify-graph-cost/README.md)). Find which prefill
      shapes are captured once and never replayed (chunk tails, joined compositions)
      and whether running them eager, capturing ahead, or keying them coarser pays;
      measure against main with the per-phase `capture` counters in `report_json`.
- [x] **CatFlake** (2026-11-13; fixed 2026-11-14): `ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu` failed intermittently under the full `-LE 'models|timing' -j6` set (S1b's `embedding.token/f32` gap 1.76 against 0.02; HDraft-b's `ffn.glu q8_0` 0.84 against 0.25), never alone. [Record](m35-record.md#plan-entry-catflake).
- [x] **Flake2** (2026-11-15): `PagedNodePool.AChargeWhoseShedIsRefusedIsRefusedItself` and `Qwen38FastTest.HcPrepCombinesNormalizesAndInjects` failed intermittently under the loaded `-LE 'models|timing' -j6` set; a real shed-mark race in the pool and a test-harness stream race. [Record](m35-record.md#plan-entry-flake2).
- [x] **PScope follow-ups** (PScope landed 2026-11-13: shared prefixes are *(carried to M5 — see §M5)*
      node-wide per model across API keys, D-055 owner note): (F7)
      `BeginScoringPrompt(resume=true)` passes `fresh=false` and may reach
      the shared-prefix or copy-on-fork paths, which clear `score_rows_`;
      check, or gate that reuse on `!scoring_`. (F3) the fake model's logits
      depend only on the last token and position, so the node-wide prefix
      test proves the state is present, not its content: add a cell-token
      check through the fake KV layout. M5 must enforce caller scope on
      continuations, turn checkpoints and copy-on-fork when API keys arrive.
- [x] **SpeedPolicy** (owner, 2026-11-15; AGENTS.md rule 11, "a speed-only *(carried to M3.7 W7 — see §M3.7)*
      feature must win where it runs"): one generic measured-cost policy picks
      every speed-only feature (`execution::SpeedPolicy`; engine-components.md,
      "The speed policy"). *SpeedPolicy-1 (done 2026-11-16: gate passed at
      re-gate r9 on decode_tok_s in every cell, auto at 0.99-1.06x the better
      pure form; [prereg](experiments/m35-speedpolicy/prereg.json),
      [results](experiments/m35-speedpolicy/README.md)):* speculation by
      `AdaptiveWaveMode` with the rule's 1.05 margin at widths 1 to 8. This
      covers lone requests and sampled waves, which always speculated before,
      and drafter and history drafts alike. Wave costs are calibrated in
      service for every speculative model (the per-mapping cost table that
      M3.6 left DeepSeek with and `default_history_rows` are gone). It closes
      the audit's "Drafter speculation via AdaptiveWaveMode" row (FALLBACK;
      GENERIC) and the HDraft-b/S3 row's GENERIC part (whether a wave
      speculates is decided by measured cost, not "a proposal exists").
      *SpeedPolicy-2 (open):* joined vs alone owners by measured cost (J1c
      `joined_prompt_rows`, J2/J3 `owners_alone` rules; per-family values
      that remain become explicit overrides on top of the generic choice,
      AGENTS.md rule 11), U7c's `compact_expert_min_rows`/`vector_floats`
      thresholds, F4a C4, and SampSpec's choice of sampled verify form
      (device vs host-q vs plain) per width at its `auto` site
      (`llm_generation.cc`). Also open: the width-2 Q8_0 kernel cliff
      (Llama 3.2 1B greedy C2 costs 4.4 plain waves: the HDraft-b fill makes
      the wave exactly 16 rows, and sm_121's Q8_0 kVector preference keeps
      9-16-row products on the F32 vector kernel; plain is correctly chosen
      there now), a width without a measured cost that keeps speculating
      (it speculates until calibrated), ordering exploration by summed
      context for windowed/compressed KV (whose wave cost does not track the
      short-context bucket), the HDraft-b fill rule (8,192 positions, interim
      until S1b-2a) and Llama's uncached prefill with history on
      (1.048x/1.041x at C2/C4, a prefill cost this policy does not choose).
      SpeedPolicy-1 follow-ups (r9 review): a probe never runs at a plain
      shape without draft-verify graphs once its width knows any, so a run
      whose plain plans change with context (new length buckets) may follow
      acceptance no further for that run; whole-run wall throughput
      (`wall_tok_s`) is below 0.97x the better form at Llama 3.2 1B sampled
      C4 (163.8 vs off 172.3 in r9; decode-window 427 vs 386), the prefill
      and history cost above; reply tails desynchronised by speculation cost
      more a token at narrow widths (r8 finding 4); the recent-waves mean
      used for the near-tie test spans runs.
- [x] **HDraft: history drafts beside a drafter, across requests and turns** *(carried to M9 — see §M9)*
      (owner, 2026-11-13; after or beside S1b, which adds the per-request
      acceptance profile). History-copy drafting (`src/execution/history_drafts.cc`)
      runs only without a drafter; S3 tried it beside one only as a
      substitute for MTP's token (0.97-1.00 of MTP, prompts not
      repetition-heavy). Explore, each measured C1/C2/C4 against the drafter
      alone (coarse D-085 rule; drafts are always verified, so output quality
      is the target's):
      (a) *beside a drafter:* a hook after the drafters that fills the rows
      a drafter leaves free, and prefers or extends a unanimous history
      match longer than the drafter's depth (DSpark stops at 3; a history
      match proposes up to 8), chosen by the acceptance profile;
      (b) *multi-turn agent sessions:* a coding agent (Claude Code, Codex,
      OpenCode, Cursor) re-sends long transcripts and re-emits file contents
      and tool output. Measure acceptance and speed on a recorded agent
      workload, not chat prompts; replace the fixed 4,096-token search window
      (`kDefaultHistoryWindow`, a speed knob) with an index over the whole
      context (suffix or n-gram hash, maintained incrementally as rows
      commit) so matches reach earlier turns at 262K;
      (c) *a cross-request cache:* an n-gram index shared across a node's
      conversations (subagents reading the same files, the same system
      prompt and tool schemas), with bounded memory from real resources
      (D-102) and eviction by the reclaim order. Drafts never change
      output; acceptance changes timing, a cross-conversation timing
      channel the owner accepts (2026-11-13: detection is acceptable, raw
      extraction without existing knowledge is not), so the index is
      node-wide and never returns its contents to a request.
      *Workload source (owner, 2026-11-13):* the owner's own Claude Code
      session transcripts on the workstation
      (`~/.claude/projects/*/*.jsonl`, dozens of long coding sessions
      across projects) may be mined for the agent workload in (b) and (c).
      They stay on the workstation and the Sparks: only derived statistics
      (match lengths, acceptance, hit rates) go into Git, never transcript
      text (rule 8), and secrets in them are never printed or logged.
      Also: sampled requests never use history proposals (sampled
      speculation's open item); include them once it lands.
      *HDraft-a (2026-11-14, measured offline;
      [report](experiments/m35-hdraft/README.md)):* 1,311 transcript
      request sequences, about 40 M decode positions per tokenizer. (a) is
      **not built under the prereg's baseline**: its cost-weighted gain
      beside MTP or DSpark is at most 0.965 against the 1.05 bar, and DSpark
      pays 0.15 of a step a verify row. The verdict is not settled: credit
      the drafter only its average rate and DeepSeek reaches 1.07–1.10, while
      Qwen3.8 stays below 1.04. The open item is DSpark's measured acceptance
      at history-covered positions. (b)
      **builds**: a whole-context index, recent-8 unanimity, gives 1.18–1.21×
      the window's drafterless tokens a step, and 33–39% of accepted history
      tokens lie beyond 4,096 tokens. (c) **builds** as a fallback where the
      own context has no occurrence: 1.12–1.14× over (b), drafterless only.
      *HDraft-b (2026-11-14, [report](experiments/m35-hdraft-b/README.md)):*
      the whole-context index is built (`execution::HistoryIndex`, rebuilt from
      history after any replacement, 4 ms for 262K tokens). The first gate
      failed three C4 cells: the longer, more varied proposals hit cold verify
      plan compositions. Fix: in a greedy drafterless wave, verifies are padded
      with filler rows (full verify rows where past is at most 8,192 positions,
      else the next power of two of the unit's rows). **Speed gate passes**: all
      transcript cells within 1.10x on decode and prefill (worst llama32 C4
      wall 1.117x on different token totals, 0.978x in wall seconds); the
      standard screen shows decode up to 84% faster and nothing worse than +4.1%.
      Tokens per unit 1.21x llama32 and 1.18x gemma3, against HDraft-a's
      1.18-1.21x. **(a) verdict**: DSpark's mean kept-1 where the history rule
      proposes more than 3 tokens is 2.32 (62 units; all units 1.81), between
      the 2.2 and 2.7 bands: (a) stays open. Padding is the interim answer;
      S1b-2a's total-row plan keys would solve it generally. Next: HDraft-c.
- [x] **J1c follow-up** plans are keyed per slot (~0.11 s lowering on each slot's first shape on Qwen3.8-27B); make plans slot-independent (state addresses as inputs); re-measure joined prefill on K1's kernel and drop the 2,048-row cap if unneeded. *Done 2026-11-13* (report): a shape is lowered once and bound to each slot … [Record](m35-record.md#plan-entry-j1c-follow-up).
- [x] **PCache** (owner, 2026-11-15; done 2026-11-15, report): robustness to a filled Linux page cache on unified-memory nodes (RE-057). [Record](m35-record.md#plan-entry-pcache).
- [x] **T6** (exists above) and **T5**: a shared-prefix checkpoint is reused by *(carried to M3.7 W7 — see §M3.7)*
      cohort 1 but not cohorts 2-3 in VisionServingGpu's batch test
      (`ReusableSharedPrefix`, `llm.cc`); decide missed reuse or intended and make
      eligibility deterministic.

*Quality, formats and API:*

- [x] **F11b** GPTQ `desc_act` and compressed-tensors `actorder=group` *(M3.5 closed: act-order GPTQ/W4A16 D-142 qualified in `track2ay-llama70b-{gptq,w4a16}-qualify.md`)*
      checkpoints are refused ("g_idx is not static group order",
      `import/readers/safetensors.cc`): support the act-order permutation (every
      quant). *Status 2026-11-12:* Partly landed: import and CPU decode of act-order
      GPTQ/compressed-tensors (`permuted_split`, D-133); device products owed (F11b-2).
      F11b-2 (in review): act-order products gather their input by the weight's order
      into the call's scratch, then run `affine.split`'s kernel (vector, GLU, matrix,
      expert); the row gather places values itself. Each weight uses its own order, so
      fusion needs no order rule; sharing a gather across equal orders is a recorded
      optimization. Reading the order in the kernels was measured and rejected. On the
      GB10, 10 of 14 cells are within 10% of `affine.split`; the four misses (v_proj 512
      rows 1.32x, a 64-expert shape 1.20x/1.11x, the GLU at 4 rows 1.10x) are an accepted
      exception (orchestrator, 2026-11-12), as are the RTX 3080 Ti's two (v_proj 512 rows
      1.11x, the 64-expert shape at 512 1.14x); F11's end-to-end comparison against vLLM
      decides (`docs/experiments/m35-f11b2-permuted-products/`).
      Archived 2026-11-12 for the real-tensor checks: Q5_0
      (`Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db`), IQ1_S/IQ1_M
      (`bartowski/Mistral-7B-Instruct-v0.3-GGUF@61fd4167`), TQ1_0
      (`Mungert/TriLM_1.1B_Unpacked-GGUF@c385941d`; GLM/Scout `UD-TQ1_0` files hold
      no TQ1_0 tensors), NVFP4 (`FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9e`), and Q2_0
      was already archived (Ternary-Bonsai-27B, 498 type-42 tensors). Still
      unarchived: EXL3 3inst (candidate `Volko76/Qwen2.5-Coder-0.5B-Instruct-exl3@783e470d`,
      early EXL3 0.0.1 with no `mcg`/`mul1`), Q8_1 and Q8_K (no checkpoint ships them).
- [x] **F11** (part 1 done 2026-11-13, [report](experiments/m35-f11-llama33-70b/README.md)): *(M3.5 closed: Llama 3.3 70B AWQ/GPTQ/W4A16 all D-142 qualified)*
      Llama 3.3 70B AWQ, act-order GPTQ and act-order compressed-tensors import and run on
      the dense decoder; since F11-4 (2026-11-18, [report](experiments/m35-f11-4/README.md)) all three are approved in `approvals.cc` and served (10,240 context, four owners: the gates' envelope). Quality against vLLM (v0.33.0 for AWQ; the pre-#54809 build for
      act-order, RE-072) and an FP32 truth of the same weights: GPTQ and compressed-tensors
      pass (native is 3–4× closer to the truth than BF16 vLLM); since F11-2a
      (2026-11-14, [report](experiments/m35-f11-2a/README.md)) AWQ passes too (short
      0.00106 and depth 0.00141 against vLLM's 0.0027/0.0030): F16 tiles for F16 models,
      by config `dtype`/`torch_dtype` recorded at import (`f16_activations`). F11-2a's
      affine prefill GEMM (decode slices to F16/BF16, cuBLAS F32, from 512 rows) puts 8K
      prefill at 404 (AWQ) and 402 (GPTQ) tok/s against vLLM's 393/384 (2.5× main).
      **Speed item (recorded 2026-11-13, narrowed 2026-11-14, by F11-2b and by F11-2d;
      passed by F11-3 on 2026-11-17, below): C4 only.** F11-2d ([report](experiments/m35-f11-2d/README.md),
      2026-11-15: the tensor-core products' input prepared once a product instead of in
      every block, F16 tiles for every affine model, a re-measured device table, act-order
      GLUs on tiles from 2 rows; chunk-16 quality passes in all three formats) puts C1 and C2
      within D-085 of vLLM (AWQ 5.48/10.75 against 5.92/11.66, GPTQ 5.53/10.65 against
      5.91/11.60; 8K decode 5.22/5.19 against 5.54/5.58) and C4 at 20.07 (AWQ), 19.63
      (GPTQ) and 19.59 (compressed-tensors) tok/s, 0.87 to 0.88 of vLLM's 22.70/22.57;
      against main, act-order C2/C4 gain 1.15x/1.65x and no cell is below main / 1.10.
      None may be approved until C4 passes D-085; the item stays scheduled until it does. Named lead
      (nsys, C1 against C4): the products are nearly flat from 1 to 4 rows (+8 ms a step);
      decode attention runs one launch per row (+9.2 ms with its combine and stores) and
      the host's step gap grows 3.3 ms, against the 7 ms the bound needs: one attention
      launch over every row's sequence is the next lever. *AttnSeg (2026-11-16,
      [report](experiments/m35-attnseg/README.md)):* the shared `owner_attention` pattern now
      joins the dense decoders' scaled decode attention into one owner-root node per four
      requests and layer where it pays (grouped D128 tile, GQA a multiple of 8, reads to 4,096
      cells, up to 8 requests; operator 2.96x to 4.02x on the GB10); C4 gains 2.1% (AWQ 20.42)
      and 2.2% (GPTQ 19.83; 4 runs an arm, disjoint), still 0.90/0.88 of vLLM, so the C4 item stays open; next lever:
      the host's step gap. *StepGap (2026-11-16, [report](experiments/m35-stepgap/README.md)):* the host
      time between C4 decode steps was 1.45 ms, 1.15 ms of it the plan key re-reading every attention
      instance's params for every segment (now a geometry taken once a step source,
      `ComponentDef::shape_geometry`) and 0.15 ms a free-byte round trip to the scheduler thread (skipped
      when every candidate fits); ~0.13 ms remains. AWQ C2/C4 +0.7%/+1.1% (disjoint), GPTQ within range:
      C4 AWQ 20.62 (0.908 of vLLM, the bound needs 20.64), GPTQ 19.93 (0.883), so the C4 item stays open;
      what remains is the C4 step's GPU span. Small models gain most (Qwen2.5 C4 decode +9%, Llama 3.2 1B
      +5%). AttnSeg's cohort cap stays 8 (12 x 4,096 cells 1.03x).
      *F11-3 (2026-11-17, [report](experiments/m35-f11-3/README.md)): the C4 speed item passes.*
      nsys against vLLM per kernel: vLLM's Marlin products are one balanced 48-block launch
      each; ours left a third of a wave on 32 SMs (q, o, down 1.33 waves; k, v a third of the
      SMs). The affine tensor-core decode product now splits a tile group's K over a
      thread-block cluster of 1, 2 or 4 blocks (sm_90 on; block 0 adds the blocks' sums in
      order through distributed shared memory, reproducible and row-invariant;
      `AffineClusterOf` picks by shape and device). Products 1.05x to 1.37x at rows 4.
      End to end (spark-b, 3 runs an arm, disjoint): C4 AWQ 21.34, GPTQ 20.78,
      compressed-tensors 20.83 tok/s, 0.939/0.921/0.923 of vLLM's 22.71/22.57/22.57
      (D-085 needs 0.909), every decode cell 1.01x to 1.05x main, prefill unchanged, greedy
      checks pass. With quality (above) and C1/C2/8K already passing, every gate of the
      three formats has now passed; F11-4 added their `approvals.cc` entries (receipts,
      inventories, spec digests; ApprovalsModels passes on spark-b), so they are served. Qwen3.8 MLX (its products split too) is
      neutral: C1/C2 1.00x, C4 1.01x, 8K 1.00x of main (4 runs an arm; one unexplained 34 s
      stall in one new C4 run, not recurring in three more).
      Before it, F11-2b
      ([report](experiments/m35-f11-2b/README.md), landed
      2026-11-14: tensor-core affine decode products, `AffineTilesPay` shape rule) put C1
      within 2% to 4% of vLLM and raised C4 from 9.6 to 17.3 tok/s. F11-2b's review fixes: F16 parts
      take an exact per-row power-of-two prescale (no overflow above 65,504), a GLU with
      one input splits it once, the unreached 2 m-tile instances are gone, split-K stops
      once the grid fills a wave, and literal Completions take `ignore_eos` for
      fixed-length speed runs. Qwen3.8 MLX end to end (both arms on main, page cache
      dropped before each start) is 0.98 to 1.07 of main at C1/C2/C4; a 12 s graph
      instantiation in an earlier run was that start's page-cache condition, which stalls
      main the same way (RE-057). F11-2d's Qwen3.8 MLX: speed 0.99 to 1.03 of main; Teacher32
      at chunk 16 is 0.8890 against main's 0.8613 (both above the 0.8395 bound; over chunks
      1/4/8/16 new averages 0.8174 against 0.8250, but its worst chunk is outside main's),
      recorded as not passed by addendum a's worst-chunk rule. Orchestrator ruling (2026-11-16,
      recorded after the run): that rule compared new's worst chunk with main's worst with no
      allowance, while main's own NLL moves 0.072 across prompt chunkings (0.7957 to 0.8680), so it
      demanded agreement, which rule 11 does not allow as a gate; on quality against the TensorFold
      truth new is no worse (mean over chunks 1-16 0.8174 vs 0.8250, chunks 1 and 512 bit-identical,
      argmax and target matches equal in every chunk, worst-chunk excess 0.028 inside main's 0.072
      composition spread), so it lands; owed: a 16-row diagnostic with a third F16 part (input
      precision 2^-22 vs 2^-23) and a larger Teacher sample than 32 tokens. Open: groups of 32 at one row (GLUs 0.70 of F32). Fixed on the way: compressed-tensors `weight_shape` publication,
      `tokenizer.json` truncation/padding refusal, F16 cuBLAS products in F32 (RE-073).
      Owed: an end-to-end MLX affine
      prefill run (F11-2a measured MLX's format at the product level only); NVFP4/FP8
      Llama 3.3. The
      position-growing depth error was flash attention's F16 P·V accumulation, removed by
      G4, not RoPE: on main it is flat in all three Llama 3.3 formats, in Llama 3.2 1B and in
      Qwen2.5, and main rebuilt with F16 P·V reproduces it (F11-2c,
      [report](experiments/m35-f11-2-depth/README.md)). The F16-cuBLAS change passed speed
      (Qwen2.5 FP16 prefill 7% faster) and quality on the two families whose pins moved
      (Qwen2.5 FP16, DeepSeek V4 IQ2_XXS), which were re-recorded (report, section 8). Then Nemotron 3 Super (part 2).
- [x] **F11b-3** *Not needed for F11 (2026-11-13):* end to end, act-order costs 3.3% (GPTQ) *(carried to M3.7 — see §M3.7)*
      and 2.7% (compressed-tensors) of 8K prefill and 0.1% of decode against AWQ on the same
      host; the gap to vLLM is the affine products'. Kept as an optional optimization.
      Remove most of the act-order input gather (D-133), measured end to end
      on the Llama 3.3 70B GPTQ checkpoint against vLLM as part of F11:
      (a) at import, fold `down_proj`'s input order into gate/up's output rows (their
      codes, scales, zero points and any bias, a lossless row permutation chosen by
      role), so `down_proj` runs as plain `split`; (b) one gather shared per order per
      step across q/k/v and gate/up (option B: a planner key on the input tensor plus an
      order identity recorded at import); (c) tune the gather kernel only if the
      end-to-end comparison still shows a gap.
      *2026-11-17:* F11-3 passed F11's C4 without it. Built and unit-tested apart (slice
      F11-3b, not landed): equal input orders of an act-order gate and up stored once (an
      index alias with a `dedupe-identical` record, found by comparing the orders at import),
      so the GLU gathers once and reads one input (~58 us a layer on the GB10 at rows 4,
      unmeasured end to end; needs a re-import). q/k/v have different N and stay apart.
      *F11-4 (2026-11-18, [report](experiments/m35-f11-4/README.md)): (b) landed for gate/up.*
      The act-order GLU at 4 rows is 1.105x (2,533 to 2,293 us, disjoint); end to end GPTQ and
      compressed-tensors C4 +2.0% (21.28/21.23 tok/s, 0.943/0.941 of vLLM), no cell below main;
      GPTQ and compressed-tensors re-imported in place (IDs unchanged). k and v share their
      stored order too (storage only). The selected product's binding now accepts two inputs
      reading one stored range. Still open: (a) and (c).
- [x] **Chat template kwargs**: `chat_template_kwargs` on the chat route and in
      the template interpreter (Muse's `reasoning_strength`;
      docs/client-api-baseline.md); the GGUF-embedded Muse template is canonical
      (owner, 2026-11-12; each artifact uses its own source file's template).
      *Slice CTK:* the route and a `[models]` `chat_template_kwargs` default
      take any variable the template reads (`jinja::Template::ReadVariables`),
      refuse others and wrong types with 400; 600 cases over 12 templates equal
      transformers' text and token IDs
      ([report](experiments/m35-ctk/README.md)). Gpt-oss/GLM templates ride the
      same fields (their own goldens); the Messages route takes no kwargs.
- [x] **Norm fold per role**: make `components::FoldTensors` /
      `ValidateFoldReceipts` flag-aware so Muse folds only flagged norms and
      drops the per-step `1 + w` nodes. *Slice NormFold:* `FoldTensors` /
      `ValidateFoldReceipts` respect per-component derived flags (explicit
      `false` opts out on folded stages; `true` contradicts a stage fold;
      aliased storage conflicts refuse), `FoldDerivedParameters` folds flagged
      roles when unflagged ones opt out explicitly, `image_pipeline.cc` erases
      folded `true` flags across all components, `mla.cc` drops the redundant
      `a_log = false` beside `ssm.a_neg_exp`, and Muse HF/EXL3 folds its 208
      block norms at import while leaving `final_norm` unfolded.
- [x] **GLM/F5**: *GLM-F5 (2026-11-20, [report](experiments/m35-glm-f5/README.md)):* q8_0 KV *(M3.5 closed: GLM-4.7-Flash Q8_0/MXFP4_MOE/Q4_K_M all D-142 qualified; see [model-support.md](model-support.md))*
      now serves on MLA's latent cache (Q8_0 cells decode to F16 beside `ggml.flash_attn_ext.mma_mla`,
      upstream's `need_f16_K` path); gated on quality against llama.cpp's F16-KV truth within
      llama.cpp's own q8_0-KV cost (N8 passes, both phases); Q4_K_M and MXFP4_MOE archived
      (`unsloth/GLM-4.7-Flash-GGUF@0d32489e`), imported and passing teacher-forced scores against
      llama.cpp v0.6.0 (10 of 10 comparisons each). *fill1:* trailing key on `DeepSeek2Mapping`
      (`GlmGgufModelsTest.TrailingNextnBlockIsLeftOutOfTheTrunk`). Open: router-id export (a
      step output through StepGraph, planner and engine: not small), 202K-context q8_0 run,
      q8_0 decode speed against llama.cpp's q8_0 (own cost: decode 0.90x/0.73x of F16 KV at 8K/32K), the quants' C1-C12, long-context, memory and
      swap rows, and their approvals pins.
      *GLM-MX (2026-11-20, [report](experiments/m35-glm-mx/README.md)):* MXFP4_MOE prefill was
      attention, not expert products: stream-K ignored the mask scan for MLA's one-stage kernel. GGML
      patch 0026 gives D576/512 at `ncols2 == 4` whole tiles on GB10 causal chunks, and MXFP4 k_b/v_b
      decode to F16 so MXFP4 chunks reach the expanded bands (re-measured, 1.20-1.42x absorbed, kept):
      MXFP4_MOE 8K prefill 1.275x main (1.049x llama.cpp), 32K 1.035x, decode and C1/C2/C4 unchanged. Open: 32K prefill 0.892x of llama.cpp (closed by GLM32K below); a causal-mask hint for 0026 (the
      host cannot see the mask) and its other one-stage kernels (D512: Gemma 4 26B measured 1.024x/1.008x
      under the first rule, DeepSeek V4 1.000x; D320/256; D576 at `ncols2 == 16`); the GLM MXFP4 BF16
      quality gate. Note: the C4 greedy batch-against-solo cross-check flips at token 64 under the first
      rule (agreement, not an invariant; the quality gate passes).
      *GLM32K (2026-11-21, [report](experiments/m35-glm32k/README.md)):* 32K prefill closed: MLA's
      absorbed form reads q_nope and the attention output through strides (copies 1,538 -> 240 ms a 32K
      prefill) and GLM's 4,096-row chunks reading 8,192-32,768 cells take the expanded form (budget 1.5x
      the absorbed form's, peaks within 1.01x of main): 32K prefill 1.491x / 1.587x / 1.697x llama.cpp on
      MXFP4_MOE / Q4_K_M / Q8_0 (1.64-1.68x main), 8K 1.48x / 1.66x / 1.87x, decode and C1/C2/C4 within
      D-085 (C4 0.98x), Mistral Small 4 1.02x; quality 10 of 10 on all three. Dense F16 k_b/v_b absorbed
      products tied (0.999x/1.000x) and were dropped.
      *GLM-0026 (2026-11-21, [report](experiments/m35-glm0026/README.md)):* causal-mask hint
      (`op_params[9]` proved from `Op::kMaskBuild` metadata; prevents 0.955x non-causal regression)
      and whole-tile sync extended to `D576/512 ncols2==16` (1.66-1.70x 4K/4K, 1.15-1.17x 4K/8K),
      `D320/256 ncols2==32` (1.67x / 1.21-1.28x), `D512/512 ncols2==4/8` (1.57-1.68x / 1.08-1.22x,
      including `fattn_mma_q16.cuh`), and `D256/256 ncols2==1` (2.05-2.34x / 1.45-1.51x) at `2R >= C`.
      Gemma 4 26B-A4B (`spark`, `glm0026-e2e2`, 3 rounds): 8K prefill **1.0184x** (3,961 vs 3,890
      tok/s, disjoint), 32K 1.0017x, peak memory 0.990x. Open from GLM-MX: the GLM MXFP4 BF16
      quality gate (BF16 checkpoint 59.9 GB absent from archive).
- [x] **Ornith/F2**: NVFP4 qualified on quality (F2q) and re-imported with W8A8 and F32 norms *(M3.5 served & Q-gated; remaining D-142/approval polish carried to §M3.7 W7)*
      (NV4P-ORN, 2026-11-20; W8A8 default accepted by the owner (2026-11-20)): 8K prefill 1.39x the W8A16 import and within D-085 of vLLM (7,019
      against 7,507 tok/s); against the BF16 truth W8A8 is farther than W8A16 (98 against 81 hard,
      PPL +3.26% against +1.65%; both inside F2q's bounds), and vLLM agreement still fails (71/79/84
      hard against 65); decode C1/C2/C4 were 0.89x/0.84x/0.72x of vLLM's, now 1.05x/1.04x/0.94x
      (ORN-DEC, 2026-11-20: a server with more slots than an owner-scoped numerical record's owners
      lost the record's grants, so 12-slot steps ran the exact MoE path; 1.19x/1.24x/1.30x, Q4_K_M unchanged,
      [report](experiments/m35-orn-dec/README.md)). Open: C4's remaining 6% (lead: `llmp.moe.gemv` per token-expert pair at 4 tokens against vLLM's grouped MoE, unprofiled); the depth set; MTP head (blk.40) not imported (P2d); C1-C12, swap and long context unrun.
- [x] **Muse/F3 leftovers**: the transformers dialect cannot type a prefixed *(carried to M3.7 W7 — see §M3.7)*
      layer-type key (`text_config.layer_types`; `source_mapping.cc`); Muse
      NVFP4/EXL3 C1-C12, swap, long context unrun. *fill1:* the dialect reads
      `layer_types`; runs open.
- [x] **I1 leftovers**: *(fill4: the negative test *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      `GgmlValidateTest.MulMatRefusesAnOutputThatIsNotFourByteAligned` and the GPU
      test `GgmlOpsTest.MulMatVecFWritesAFourNotEightByteOutputStride` (33x3
      product, 132-byte stride, within 1e-3 of an FP64 reference; both passed on
      the workstation's RTX 3080 Ti, 2026-11-15) are done.)* GGML refuses fully decomposed iSTFT tap products (MMVF stride check on
      size-1 axes); `kConv3d` (video slice); `conv1d.direct` (IC/g)*K<=256
      unmeasured; cumsum/interp for Kokoro SineGen; LSTM exports only `h_seq`.
- [x] **I2 batch invariance**: engine GEMMs are not batch-invariant (cuBLAS *(carried to M9 — see §M9)*
      split-K, MMQ stream-k); a per-alias batch-invariant mode (D-108/D-085);
      F4's gpt-oss C4 divergence may share the cause (run its contamination check
      first). *Composition, not a leak (owner, 2026-11-20, option 1;
      [RE-087](rough-edges.md)):* a peer's history drafts turn the owner's plain
      step into a verify, so Gemma 4 26B's greedy owner flipped a near-tie with its
      peer's content while every op was byte-identical at a fixed wave (slice
      MOELEAK). `HistoryRowsGemmaGpu` now claims content independence at a fixed
      wave kind and composition only. Slice XLEAK's verify fill for device-sampled
      peers was not taken (llama32 C2 decode 1.38x, closed nothing;
      [report](experiments/m35-xleak/README.md)); full invariance is this mode.
- [x] **P2a drafters** (P2a-d, 2026-11-22): Q8_0 and BF16 MTP drafters pass the 8K
      depth draft-logit gate (mean |ΔNLL| 0.04536/0.03985, 4/4 hard ≤ 15/9) and
      36/36 greedy equality (C1/C2/C4); C1/C2/C4 decode is 20.54/30.90/40.79
      tok/s for Q8_0 (−4.2%/+7.1%/−18.7% vs llama.cpp) and 18.23/27.95/36.76 for
      BF16 (+0.0%/+14.6%/−17.2%; C4 policy tracked under SpeedPolicy-1; Q4_0
      stays the published default); 230K plain control vs Q4_0 MTP passes exact
      greedy equality (1/1 equal).
      ([Report](experiments/m35-p2a-d/README.md))
- [x] **EAGLE-3 follow-ups**: `norm_before_fc` precedence, `target_layers` sort *(carried to M3.7 — see §M3.7)*
      order, drafter vocab against target vocab, the `as_llama` refusal reason.
      *fill1:* all but the vocab check. Vocab rule (owner's call, 2026-11-12;
      for P2c): no equality; with `d2t`, offsets to absolute ids at import, every
      id inside the target vocabulary, length `draft_vocab_size`; without it the
      existing at-most-target prefix admission. Build it once an archived `d2t`
      checkpoint or a pinned upstream read confirms the format; none of the four
      archived EAGLE checkpoints holds one, and a `d2t` is refused unmapped today.
- [x] **Image gate pin**: `tools/speed_gate.py` `IMAGE_PIXELS_SHA256` (3b7770ca) *(carried to M3.7 W7 — see §M3.7)*
      no longer reproduces on main (arms give 93356574); find the commit, record
      and update the pin before the image gate is cited (owner, 2026-11-12: delegated;
      update it once the change is explained and the image quality gate passes).
- [x] **R0**: reference images are not byte-reproducible (unhashed pip *(carried to M5 — see §M5)*
      transitive deps, unpinned TTS apt packages): add a hash lock; baked driver
      copies are stale against the repo; record espeak-ng (GPL, reference-only)
      under D-017 (owner, 2026-11-12: approved as a reference-only tool, never
      shipped or linked). Bounds-before-run is convention: the orchestrator must see
      bounds committed before a run.
- [x] **Media API** (MediaAPI): `ParseAudioSpeechRequest` decodes `reference_audio` once, into the request, charged before decoding as exactly its decoded bytes, with no WAV-decode peak (the cloning encoders charge their decode where it runs, P6a), and so do image edits' `image` and `mask`, img2img's `init_images` and … [Record](m35-record.md#plan-entry-media-api).
- [x] **Clef rebuild seed** the `SystemOneRequest` to `ClefQuestionSpec` translation was deleted; recover from `service_backend.cc@9b8a29dc:536-906` when Clef Omni/images land (P1b). [Record](m35-record.md#plan-entry-clef-rebuild-seed).
- [x] **Importer helper**: both callers share `FlattenedArrayParent` (`import/checkpoint.h`, unit-tested; fill1, verified fill4 2026-11-15: no third copy).

*Tooling and tests (T-series):*

- [x] **Lint** (`tools/llmp_boundaries.py`): suffixed literals (`16384u`) no longer bypass `NUMBER_LITERAL_PATTERN`; the 51 bit-pattern findings have per-file `FILE_CONSTANTS` entries with reasons (tools1), which also allow comparing a named bit pattern, and `case N:` above 512 is a finding (compute capabilities … [Record](m35-record.md#plan-entry-lint).
- [x] **`mise run check` tiers**: format, headers, cross (workstation qemu lacks *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
      `/lib/ld-linux-aarch64.so.1`) and tidy (~11.4K hits) failed on main at
      P2a; re-verify and fix before closeout.
      Status (CT-1, 2026-11-12): format and headers pass (24 files
      reformatted with the SDK's clang-format; no header problems). Cross and
      tidy remain.
      *CT-2 (fill4, 2026-11-15):* cross re-verified. The loader is not the
      cause (`run-target` already falls back to `qemu-aarch64`). The cross
      build links and passes discovery after two fixes (discovery timeout
      120 s in `llmp_gtest`; `grouped_binding_test` links cuBLAS, so it is a
      `llmp_gpu_gtest`, Sparks only), but 635 of 4298 tests fail under
      workstation qemu (every paged-node test: `PagedNode::Open()` fails;
      spawned helpers; PDF). So `check`'s cross step now only builds; the tests
      run in `check spark` (not yet confirmed there). Tidy re-verified on the
      native database only: 13,969 unique findings in 758 units
      (readability-math-missing-parentheses 3.6K, bugprone-unchecked-optional-
      access 2.1K, readability-isolate-declaration 1.4K,
      readability-redundant-member-init 1.3K, then a long tail); needs a
      decision on the check set.
      *CT-3 (fill5, 2026-11-15):* modules `catalog`, `config` and `format` (and the
      `base/ids.h` they include) are tidy-clean on the cpu database (22 findings fixed,
      no behaviour change; config/catalog/format tests pass). Open: tidy elsewhere, cross tests on a Spark, and
      `cross-asan` and the package install test in `check full`.
      *CT-4 (fill6, 2026-11-16):* `src/pdf/*.cc`, `runtime/engine_speech.cc`,
      `components/codec_blocks.cc` (plus `runtime/pdf_extract.cc` and
      `spec/mappings/qwen3_tts_predictor.cc`, already clean) are tidy-clean on the cpu
      database with headers excluded; no behaviour change (one unchecked
      `*SpatialElements()` became a nullopt-refusing comparison). Header findings
      remain (mostly `readability-redundant-member-init`, `special-member-functions`
      in chat/, components/, engine/, runtime/, spec/ headers).
      *CT-5 (fill7, 2026-11-16):* all of `src/chat/` (every `.cc` and its headers) is
      tidy-clean on the cpu database under the D-059 pins; the only residue is the
      third-party `stb_image.h` analyzer note reached through `image_decode.cc`.
      No logic change: auto-fixes (isolated declarations, parentheses, ranges,
      sign comparisons, `static_cast`s), `std::array`, deleted copy and move on the
      RAII scopes, internal linkage, static `ProbeOut` methods. Kept with
      `NOLINT`: libjpeg's `setjmp`/`longjmp`, Pillow's truncating `+ 0.5`, and
      `= {}` on class-type members (clang's designated-initializer warning needs
      them; scheduler.h's precedent). Header findings remain only outside `chat/`.
      *CT-6 (fill8, 2026-11-16):* all of `src/cli/` is tidy-clean on the cpu database
      under the D-059 pins; no logic change: raw string literals, braces, isolated
      declarations, `std::array` for the socket buffer, `std::error_code::message()`
      for `strerror`, a sized case-insensitive prefix helper for `strncasecmp`,
      `fseek` for `rewind`, a `held_lock()` accessor for the store lock. Kept with
      `NOLINT(concurrency-mt-unsafe)`: the two start-up `getenv` calls.
      *CT-3 tokenizer (fill9, 2026-11-16):* all of `src/tokenizer/` is tidy-clean on the
      cpu database; no logic change; one justified NOLINT (the `{}` initializers on `gguf.cc`'s `Value`, which its designated initializer needs): `std::to_array` for the preset and
      EOG tables, braces, isolated declarations, `contains`, `std::ranges::upper_bound`,
      `CodePointWidth`/`LeadByteWidth` helpers for the nested UTF-8 length ternaries,
      the in-condition `--right`/`at++` moved out with the same evaluation order, header
      parameter names matching definitions, and the redundant second overflow guard in
      `Regex::ConstructionBytes` dropped (the uint32 bound implies it). Still open:
      `src/base/gguf.h` (six findings, seen from the tokenizer TUs; base module).
      *CT-3 providers (fill10, 2026-11-16):* the cpu-database TUs of `src/providers/` and `fake/` are tidy-clean,
      no NOLINT, no logic change: `std::scoped_lock` for the single-mutex `lock_guard`s in the fake runtime and memory,
      `return {}` in `device_memory.h` and `device_runtime.h`. `src/providers/cuda/` needs the CUDA database and was not tidied.
      *CT-3 model, platform, scheduler, base (fill12, 2026-11-16):* the cpu-database TUs of the four modules are tidy-clean (the six `gguf.h` findings included). Behaviour-preserving: `std::scoped_lock` for the single-mutex `lock_guard`s (scheduler services, `process_retention`), split declarations, `auto` for cast initializers, parenthesized arithmetic, `reserve` before loops, `const EvictOptions&` for `Scheduler::Evict`, `std::views::reverse`, `std::ranges::sort`, merged identical branches in the legacy cohort pick, `{}` init of scratch arrays in `xxh3.cc`, and `LLMP_INVARIANT_PASS`'s disabled branch assigns instead of discarding. NOLINT with reason: `{}` member initializers in header aggregates (`gguf.h`, `image_pipeline.h`, `cohort_policy.h`, `scheduler.h`; removal broke -Werror builds), flat nested conditional chains, `io_uring` register calls (they mutate the kernel ring), the truncating-cast clamp in `media.cc`, `strerror`, `environ`, intentional slicing in `BackingCreateCounters::Counts`, `RegionPoolTransfer` special members, guarded optional accesses. Left: `Admission::CheckInvariants` dereferences `substitute_` after a failed pairing check (only reachable once an invariant already failed). `src/artifact/artifact.h` has two redundant-member-init findings.
      *CT-3 memory (fill11, 2026-11-16):* the four `src/memory/` TUs (commitment, materialize, reclaim, victims) and their headers
      are already tidy-clean under the SDK clang-tidy (cpu database, header filter `.*`); no change, no NOLINT.
      *CT-3 artifact, cli, execution, memory (2026-11-23):* all 26 cpu-database TUs and all headers across `src/artifact/`, `src/cli/`, `src/execution/`, and `src/memory/` (including header-only `execution/` headers checked via `src/components/step.cc`, `src/runtime/calibration.cc`, and `src/runtime/llm_execution.cc`) are tidy-clean under the D-059 pins (3 findings fixed, no behaviour change): `ImportImpl` in `src/cli/import.cc` moved into the anonymous namespace (`misc-use-internal-linkage`), and `origin_phase{}`/`parameters{}` in `src/execution/step_shape.h` marked `NOLINTNEXTLINE(readability-redundant-member-init)` for designated-initializer callers; `artifact_test`, `cli_test`, `execution_test`, and `memory_test` pass on `cpu`.
      *CT-3 import, spec (2026-11-23):* all 62 cpu-database TUs in `src/import/` and `src/spec/` (and their headers) are tidy-clean,
      no NOLINT, no behaviour change: `emplace_back` for string literals (`image_pipeline.cc`, `normalize.cc`),
      scoped optional bindings for `Stage` fields (`writer.cc`), `const std::string&` and `std::int64_t` widening in `image_spatial.cc`
      with `value_or` for `joint`, `RecipeArena::` static helpers, `const std::string&` params, unused `using` removal, and `layer` loop
      index in `kokoro.cc`, `std::string_view` hex table and `auto&` optional binding in `spec.cc`, and merged `kRequest` branch in
      `stored.cc`.
      *CT-3 ir (2026-11-23):* all 9 non-numerics `src/ir/` cpu-database TUs (`builder.cc`, `decompose.cc`, `graph.cc`, `infer.cc`, `layout.cc`, `op.cc`, `op_traits.cc`, `signal.cc`, `verify.cc`) and their headers are tidy-clean under the D-059 pins (3 findings fixed in `src/ir/decompose.cc`, no behaviour change): named unused `ParamBytes&` parameter in `DecomposeRelu2` (`readability-named-parameter`) and isolated the 6 dimension declarations in `DecomposeBiasedAttention` (`readability-isolate-declaration`); `src/ir/numerics.{h,cc}` left untouched (0 findings on `numerics.cc`); all 251 `unit.Ir*`/`unit.Planner*` tests pass on `cpu`.
      *CT-3 engine (2026-11-23):* all 33 `cpu`-database TUs in `src/engine/` (and their headers, excluding `staged_execution.{h,cc}` and CUDA-only `device_backend.cc`) are tidy-clean under the D-059 pins, no NOLINT, no behaviour change (1 finding fixed: `std::cmp_equal(st.st_size, file_bytes)` in `src/engine/live_state.cc`); `ctest --test-dir build/cpu -LE "models|timing" -R "Engine|Runner|Step|Slot|HeldLease|Checkpoint|Decode|Prompt|Staged"` passed (616 passed, 4 skipped: `CoreProfileRefusesByNameAndKeepsPngAndJpeg`, `Group3AffineSplitDecodeMatchesAffineFormula`, `Group4MlxAffineDecodeMatchesAffineFormula`, `Group5Exl3TrellisDecodeInternalConsistency`).
      *CT-3 planner & staged_execution (2026-11-23):* all 7 non-fusions/non-pattern `src/planner/` cpu-database TUs (`lanes.cc`, `owner_products.cc`, `partition.cc`, `placement.cc`, `plan.cc`, `policy.cc`, `select.cc`), all `src/planner/` headers (including `construction.h` checked via `src/runtime/component_image_build.cc`), and `src/engine/staged_execution.{h,cc}` are tidy-clean under the D-059 pins (7 findings fixed, no behaviour change, no `NOLINT`): parenthesized and widened `kConstructionGraphNodeBytes`/`kConstructionNumericalBytesPerNode` in `src/planner/construction.h` (`readability-math-missing-parentheses`, `bugprone-implicit-widening-of-multiplication-result`), removed redundant `LoopPortUpdate::bytes{}` member initializer in `src/engine/staged_execution.h` (`readability-redundant-member-init`), removed dead store to `loop_entry` and switched `copy_persistent` to `std::ranges::all_of` in `src/engine/staged_execution.cc` (`clang-analyzer-deadcode.DeadStores`, `readability-use-anyofallof`); `src/planner/fusions.cc` and `src/planner/pattern.cc` left untouched; `planner_test` and `engine_image_test` pass on `cpu`.
      *CT-3 components (2026-11-23):* all 31 non-`ffn.cc`/`gdn.cc` `cpu`-database TUs in `src/components/` and their headers are tidy-clean under the D-059 pins (no behaviour change; 1 `NOLINTNEXTLINE(readability-function-size)` on `BuildStep` in `step.cc` for sequential step-graph assembly): flattened nested conditional operators (`attention.cc`, `spatial.cc`, `spatial_blocks.cc`, `vision_blocks.cc`), parenthesized arithmetic (`attention.cc`, `blocks.cc`, `spatial_blocks.cc`), widened `std::uint64_t` multiplications (`attention.cc`, `codec_blocks.cc`), `auto` cast initializers and isolated declarations (`codec_blocks.cc`, `conditioning_blocks.cc`, `spatial_blocks.cc`), `{}`/`= 0` member initializers on `SideDims` (`per_layer.cc`), named unused parameters (`spatial_blocks.cc`, `step.cc`), explicit optional guards (`codec_blocks.cc`, `spatial_blocks.cc`, `vision_blocks.cc`), and integer-division temporaries before float cast (`vision_blocks.cc`); `components_test` via `ctest --test-dir build/cpu -R "^unit\.(Components|InputValueSink)"` (excluding `EveryCatalogComponentHasAReferenceAndIsTested` and `ConvSpatialSupportsAsymmetricPadAndTemporalSum`) passed (120/120).
      *CT-3 runtime (2026-11-23):* all 61 non-excluded `cpu`-database TUs in `src/runtime/` and their `src/runtime/` headers (excluding `numerical_evidence.cc`, `approvals.cc`, and `engine_image.cc`) are tidy-clean under the D-059 pins (38 findings fixed, no `NOLINT`, no behaviour change): `auto` for `std::bit_cast`, raw string literals, and `std::cmp_greater` in `src/runtime/api_embeddings.cc`; direct optional assignment for `request.seed` in `src/runtime/api_media.cc`; deleted copy/move special members on `RequestGuard` and local `req_dim` binding in `src/runtime/engine_embedding.cc`; removed redundant `{}` member initializers in `src/runtime/engine_pipeline.h`; bound `json::Value::int64()`, hoisted `breeze_->hidden_size` before `RunSegment`, isolated declarations, `emplace_back`, removed redundant `{}` initializers, in-place `<|...|>` framing, separated `--reqs[r].remaining_windows`, widened `cur_pos` before `+ 1`, and `auto` casts in `src/runtime/engine_speech.cc`; `ctest --test-dir build/cpu -LE "models|timing" -R "Runtime|Serving|Admission|Speech|Whisper|Decision|Embedding|Pipeline|Reclaim|Snapshot|Voice"` passed (358 passed, 1 skipped: `unit.ImageFamily.ThePublishedPipelineIsAdmitted`).
      *CT-3 remaining cpu modules (2026-11-23):* all 15 remaining `cpu`-database TUs across `src/ir/numerics.{h,cc}`, `src/components/{ffn,gdn}.cc`, `src/planner/{fusions,pattern}.cc`, `src/runtime/numerical_evidence.cc`, `src/kernels/common/` (`composite_source.cc`, `device_backend.cc`, `execution_resources.cc`, `fake_device_backend.cc`, `grouped_worklist.cc`, `recording_launch.cc`, and `step_program.h`), `src/kernels/reference/` (`decode.cc`, `decode_exl3.cc`, `exec.cc`), and `src/kernels/compose/` (CUDA-only `kernel_set.cc`, headers checked via consumers) are tidy-clean under the D-059 pins (6 findings fixed, no `NOLINT`, no behaviour change): removed redundant `{}` member initializers on `sign_bits` in `src/kernels/common/step_program.h` and `unary` in `src/planner/pattern.cc` (`readability-redundant-member-init`), replaced `if (s > max_score) max_score = s;` with `std::max` in `src/kernels/reference/exec.cc` (`readability-use-std-min-max`), applied DeMorgan's theorem in `src/planner/fusions.cc` (`readability-simplify-boolean-expr`), flattened the nested conditional operator for `sum` in `src/planner/fusions.cc` (`readability-avoid-nested-conditional-operator`), and converted the `segs` index loop to a range-based `for` in `src/planner/fusions.cc` (`modernize-loop-convert`); `ctest --test-dir build/cpu -LE "models|timing" -R "^unit\.(Components|Planner|ComponentAdmission|ReferenceDecode|ReferenceExec|GroupedWorklist)"` passed (356/356).
      *CT-3 cuda host modules (2026-11-23):* all 17 `native`-database CUDA host `.cc` TUs and their headers across `src/providers/cuda/` (6 TUs), `src/kernels/exl3/` (9 TUs), `src/kernels/compose/` (`kernel_set.cc`), and `src/engine/device_backend.cc` are tidy-clean under the D-059 pins (no behaviour change): `std::scoped_lock`, `std::ranges::any_of`, and parenthesized `arch` in `cuda_device_runtime.cc`; `NOLINT` on `std::memset` device/host VMM cast and `std::getenv` in `cuda_device_memory.cc` and device-address casts in `launch.cc`; flattened nested conditionals, isolated declarations, and widened `uint64_t` multiplications in `grouped_moe.h` and `heavy_moe.h`; `std::cmp_less_equal` and parenthesized expression in `implementations.cc`; `std::scoped_lock` in `recon_gemm.cc`; `const auto* const` in `reconstruction_tuning.cc`; matched `capacity` parameter name in `selected_source.h`; `NOLINT(modernize-avoid-c-arrays)` for device-read C arrays in `MoeCoopOperands`/`MoeFusedOperands` and default member initializers on `Variant` in `validate.h`; DeMorgan's theorem, `std::cmp_greater`, isolated declarations, flattened conditionals, anonymous-namespace `MoeRanges`/`CheckMoeInputs`, and parenthesized arithmetic in `validate.cc`; `static_cast<std::uint64_t>`, `const auto* const`, isolated declarations, and flattened conditional in `packed_tuning.cc`; and `std::println`, `std::scoped_lock`, `std::cmp_*`, `.contains(...)`, guarded `capability` optionals, saved `routed_variant` before `std::move`, isolated declarations, removed redundant `{}` initializers, and parenthesized arithmetic in `selected_source.cc`. Note: out-of-scope included headers (`src/kernels/common/routed_program.h`, `src/kernels/ggml/{lower,plan_step,step_program,tensors}.h`, `src/scheduler/{programs,scheduler}.h`) still report findings when checked transitively, and full `native` build fails on pre-existing `src/kernels/ggml/lower.cc` `-Wmissing-designated-field-initializers` on `sign_bits`. Target libraries compile and `ctest --test-dir build/native --output-on-failure -LE "models|timing|gpu" -R "Provider|Exl3|KernelSet|DeviceBackend|Cuda"` passed (`unit.Exl3ModuleDigest`).
      *CT-3 decode, engine_image (2026-11-24):* all 10 `native`-database host `.cc` TUs and headers in `src/kernels/decode/` (`dequant_gemm.cc`, `grouped_binding.{h,cc}`, `implementations.{h,cc}`, `products.{h,cc}`, `selected_fp8_rows.{h,cc}`, `selected_grouped.{h,cc}`, `selected_i16.{h,cc}`, `selected_products.{h,cc}`, `selected_rows.{h,cc}`, `selected_source.{h,cc}`, `fp8_gemm.h`, `i16_products.h`, `launch.h`, `selected_weight.h`) and `src/runtime/engine_image.cc` are tidy-clean under the D-059 pins (no behaviour change): `engine::StagedExecution::state()` and direct `should_continue` pass in `engine_image.cc`; explicit `GluForm` enumerator values in `fp8_gemm.h`; include guards in `i16_products.h`, `selected_fp8_rows.h`, `selected_i16.h`; `std::array` for `DecoderKernels::by_template` in `launch.h` and `NOLINT(modernize-avoid-c-arrays)` for CUDA device-read C arrays in `I16Block` and `MultiArgs`; `NOLINT(readability-redundant-member-init)` for designated-initializer optional fields `Bound::w4a8` (`implementations.h`) and `Geometry::resident` (`selected_rows.cc`), and removed redundant `{}` initializers elsewhere; `NOLINT(performance-no-int-to-ptr)` for `uint64_t` device addresses in `grouped_binding.cc`, `selected_grouped.cc`, `selected_products.cc`; `std::cmp_*`, isolated declarations, parenthesized arithmetic, DeMorgan's theorem, `std::ranges::any_of`/`all_of`, flattened nested conditionals, `std::max`, `fp4::RowsLayout::codes()`, guarded `DecoderOf`/`memory` optionals, named/commented unused params, and dropped `std::move` on trivially-copyable geometries. Out-of-scope included headers (`routed_program.h`, `image_pipeline.h`, `programs.h`, `scheduler.h`) still report findings transitively. Targets `llmp_decode_kernels`, `llmp_decode_selected`, `llmp_runtime_llm`, `decode_test`, `engine_image_test`, `image_*_test`, `qwen_image_test`, `reference_decode_test`, `media_decode_test` built on `native`; `ctest --test-dir build/native --output-on-failure -LE "models|timing|gpu" -R "DecodeTest|EngineImage|ImageFamily|ImagePipeline|ImagePreprocess|QwenImage"` passed (85/85, 2 skipped: `unit.QwenImage.InstalledComponentsBind`, `unit.ImageFamily.ThePublishedPipelineIsAdmitted`); broad `-R "Decode|Image"` passed 146/150 with 4 pre-existing `stl_vector` assertions in untouched `ImageStage.SuppliesTheWholeRequestScalarVocabulary` and `ImageReuseTest.*` (3 skipped).
      *CT-3 approvals, shared headers (2026-11-24):* `src/runtime/approvals.cc` and the remaining transitive headers (`src/kernels/common/routed_program.h`, `src/model/image_pipeline.h`, `src/scheduler/programs.h`, `src/scheduler/scheduler.h`) are tidy-clean under the D-059 pins (via `build/cpu` database on `approvals.cc`, `image_pipeline.cc`, `scheduler.cc`, `staged_execution.cc`, no behaviour change): defaulted default constructor and deleted copy/move special members on `RoutedRecording` and `RoutedProgram` in `routed_program.h`; `std::max` in `ImageTextProfile::ActiveLayers()` and `NOLINTNEXTLINE(readability-redundant-member-init)` on `ImageTextProfile::hidden_layers` in `image_pipeline.h`; `std::move(options)` in `EvictingProgram` and `EvictProgram` constructors in `programs.h`; `NOLINTNEXTLINE(readability-redundant-member-init)` on `SchedulerSettings::pool_total_device_ceiling` and `pool_startup_scratch` in `scheduler.h` for designated-initializer includers. `approvals_test`, `scheduler_test`, and `image_pipeline_test` built and passed on `cpu` (`Approvals|Scheduler` 36/36; `EncodePngTest|Ideogram4HostMathTest|ImageSizeTest|InspectImageHeaderTest|ParseAndAdjustImageSizeTest|RotaryTest` 26/26).
      *CT-3 ggml host batch 1 (2026-11-24):* first batch of 12 `src/kernels/ggml/` host TUs and matching headers (`validate_util.h`, `history_bounds.cc`, `kv_quant.{h,cc}`, `set_rows_group.{h,cc}`, `hc_norm.{h,cc}`, `qhead.{h,cc}`, `weighted_reduce.{h,cc}`, `outa.{h,cc}`, `norm_fused.{h,cc}`, `step_program.{h,cc}`, `executor.{h,cc}`, `implementations.{h,cc}`) are tidy-clean on `build/native` under the D-059 pins (0 in-scope findings, no behaviour change): removed unused `NodeId` and made `HistoryProof::At`/`Packed`/`Sources`/`Check` static in `history_bounds.cc`; `NOLINT(modernize-avoid-c-arrays)` on CUDA device-read/C-API arrays in `kv_quant.h` and `std::cmp_greater` in `kv_quant.cc`; parenthesized macro arguments and `std::to_array<Kernel::Entry>` for `kKernels` in `implementations.cc`; deleted copy/move special members on `FirstAttentionObserver` and named `BindImpl`/`RunRange` parameters in `executor.h`, plus `/*launch*/`, parenthesized arithmetic, `const auto* const`, and `std::println` in `executor.cc`; removed redundant `{}` initializers and matched `Declare` signature (`workspace`, `const std::function<...>&`) in `step_program.h`, and guarded `capability`/`arena`/`weight_reads`/`bound_` optionals, isolated declarations, parenthesized arithmetic, widened `std::uint64_t{2} * 64`, `std::move(options)`, deleted copy/move on `Declaration` (with `protected` overrides) and `Charge`, and `NOLINTNEXTLINE(performance-no-int-to-ptr)` for `RoutedCopy::device` in `step_program.cc`. `llmp_ggml_tensors`, `llmp_ggml_kernels`, and `planner_test` built on `native`, and `ctest --test-dir build/native --output-on-failure -LE "models|timing|gpu" -R "^unit\.Planner"` passed (171/171).
      *CT-3 ltx25, readers (2026-11-24):* all 10 target files (`src/chat/mp4_encode.{h,cc}`, `src/model/video_ltx25.{h,cc}`, `src/spec/mappings/ltx25.{h,cc}`, `src/import/readers/{diffusers,safetensors}.{h,cc}`) are tidy-clean on `build/native` under the D-059 pins (0 in-scope warnings/errors, no behaviour change): `NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp)` / `NOLINT(modernize-avoid-setjmp-longjmp)` for libjpeg-turbo C error handling in `mp4_encode.cc`; `auto` cast initializer and parenthesized arithmetic in `video_ltx25.cc`; parenthesized `(YIELD_NAME)` macro argument in `ltx25.cc`; `const auto* const name` in `diffusers.cc`. `video_sample_test`, `image_family_test`, `import_test`, and `spec_test` built on `native`, and `ctest --test-dir build/native --output-on-failure -LE "models|timing|gpu" -R "^(unit\.Video|unit\.Mp4Encode|unit\.ImageFamily|unit\.Import|unit\.Spec)"` passed (110 passed, 1 skipped: `unit.ImageFamily.ThePublishedPipelineIsAdmitted`); `clang-format --dry-run --Werror`, `git diff --check`, `llmp_boundaries.py`, and `llmp_headers.py` pass.
- [x] **T7** `tools/spark-job`: a job's timeout does not stop docker containers it started (an orphan from `j2fix-golden-short`); label containers with the job name and kill them on timeout or kill. [Record](m35-record.md#plan-entry-t7).
- [x] **T8** harness: F1 `job.sh` defaults `--chunk` to 4096; default it to 0 (the model's policy chunk) for every family; check each recipe relying on 4096. [Record](m35-record.md#plan-entry-t8).
- [x] **T10** discrete-GPU coverage: label GGML op tests (`GgmlExtOps`/`GgmlMmq`) that check independent references `gpu-discrete`; `Qwen38DecodeProofTest.*` must skip honestly, saying why, when its artifact is missing on the workstation. [Record](m35-record.md#plan-entry-t10).
- [x] **Reference containers write root-owned outputs** cleanup needs sudo. `tools/reference/*.sh` pass `--user`, but `docs/experiments/m35-d2-exllamav3/run_reference.sh`, `docs/experiments/m35-u3-quality/reference.py`, the vLLM and other reference runs do not; make every reference container write as the invoking user (and `chown` what an old run left). [Record](m35-record.md#plan-entry-reference-containers-write-root-owned-outputs).

*Queue (the old blueprint's slices, tracked by the plan items named):* LLM
families F6 Kimi-Linear, F7 Llama 4 Scout (+NVFP4), F8 Mistral Small 4, F9/F9b
legacy and Bonsai (rotated Hadamard `prism.hadamard.*`), F11 vLLM formats
(Nemotron 3 Super NVFP4, AWQ, GPTQ), F12 MLX, F13 Nemotron VL (+P2e LiLiCorr),
F14 FP4-Local, F15 Ripple (under "Per family" and "Quantization formats");
drafters P2c EAGLE-3 for gpt-oss and P2d Gemma 4 MTP/Muse/Ornith drafters;
pipelines P1b/P1c Clef images, Clef-Omni and KEV, P3b towers, P5 video input,
P6a-c TTS (Qwen3-TTS, Breeze, Kokoro), P7a/b images, P8 MiniMax H3 (under
"Multimodal file inputs", "Decision models over the Jev API", "Media generation
routes"); PG pager; A2 stricter coding-agent acceptance (exact-byte edit with
terminal LF, recovery from a failing tool, no invalid tool calls); closeout
(IC6: full all-models sweep, `cpu` preset build, `check:full`/`check:spark`,
TensorFold re-pin at exit, support matrix, M3.5 record). U9 stays `[M4]` entry.

**Carried in from M3.6** ([record](m36-record.md#deferred-items-from-the-reviews)
holds the history; this list is the whole queue of what is still open, with
nothing left to "the record's carried list"; RE-058 is fixed in R6 and not
carried):

- Importer and formats: MLX serving qualification
  (imported and admitted, not qualified for serving); the split NVFP4 experts'
  own fast products (a grouped vector product for decode rows and the
  block-scaled grouped GEMM over split scales); the MXFP4/MXFP8 relayout of
  routed experts and dense NVFP4 linears; the stored per-geometry image spec
  (with U8); full-weight Gemma 2/3 27B qualification.
- Families: Nemotron 3.5 Super VL ([m35-families.md](m35-families.md));
  Ripple-65B Preview (owner, 2026-11-04; archived, waiting for a merged
  llama.cpp or vLLM reference, [m35-families.md](m35-families.md#owner-requested-addition-ripple-65b-preview)).
- Engine and runtime: masking head rows past `tokenizer_vocab`
  ([RE-050](rough-edges.md)); `Q4_0` as a KV cache encoding setting (slice
  KVQ4 and KVQ4-2: `q4_0` serves dense attention at head sizes 64 and 128 with
  a Hadamard-rotated cache, llama.cpp's own choice for a quantized cache and the
  cause of the gpt-oss gap, [m35-kvq4](experiments/m35-kvq4/README.md); open:
  gate and serve `q4_0` at head size 256 (Gemma, softcap), which refuses until
  then, and add an Emit-vs-Reference q4_0 catalog parity case for D64 with sinks
  and window, D128 and a shared `kv_layer`); Qwen2's
  single-owner policy, the DeepSeek-only schedule products and the kernel
  capability predicates that name DeepSeek, Qwen3.8 or Gemma dimensions (U7
  below).
- Test and build infrastructure: the `native` preset test binaries' cuBLAS
  `RUNPATH`; `cpu-asan` `-fsanitize=function` on GGML `to_float` calls and the
  importer mutation test under ASan (both in the `check:full` and
  `check:spark` shipment tiers, still owed); watching
  `CudaPageIn.RepeatedCancellationsNeverCorruptAReassignedSlot` for a repeat of
  the one-off `5b21fe48` segfault. M5 owns the standalone artifact verifier.

M3.6's other hand-offs go on from here: M4 owns multi-device lowering and the
partitioning residue (the record's "Carried to M4"), and M9's list below owns
the performance leads.

**M3.6 review follow-ups (owner, 2026-10-17).** A whole-milestone review of
M3.6 found the one-engine structure sound but family knowledge moved into
import pins, per-mapping fusion lists, kernel shape whitelists, admission
branches, duplicated attention components and an unwired decode ladder,
plus a set of correctness defects. The owner asked for all of it to be fixed
before new families land; each item lands as one reviewed commit.

- [x] **R1 Runtime and engine correctness** (`aba73a61`: HTTP intake, hang-ladder drain, approvals envelopes as defaults, kept-state and calibration fixes, spill-range growth, plan-cache index, the `Llm` interface, legacy code) [Record](m35-record.md#plan-entry-r1-runtime-and-engine-correctness).
- [x] **R2 Kernel, decode and IR correctness** (`40bf23e3`: validator gaps, CUTLASS and EXL3 error paths, alignment, per-device opt-ins, latent IR rewrite bugs, dead kernel code) [Record](m35-record.md#plan-entry-r2-kernel-decode-and-ir-correctness).
- [x] **R3 Importer correctness and structural normalization** (`f5ebd16a`, D-120: safetensors metadata, composition roles, open-world keys, no encoding or shape pins, kept tokenizer documents, reproducible artifact identity) [Record](m35-record.md#plan-entry-r3-importer-correctness-and-structural-normalization).
- [x] **R4 Mapping-driven admission and spec-derived bounds** (`fe17e4ae`, D-121: no architecture branches in the runtime or CLI, container variants, gates and folds as mapping data, row and vocabulary bounds from the spec, admissible formats from capabilities; native Gemma 2/3 HF mappings and tokenizer assets, with 27B structural/tokenizer checks and … [Record](m35-record.md#plan-entry-r4-mapping-driven-admission-and-spec-derived-bounds).
- [x] **R5 Kernel gates by real limits** (`80ede618`: F16 GQA attention at head sizes 64–192, parametric norm and MoE fusions, EXL3 beyond one fixture) [Record](m35-record.md#plan-entry-r5-kernel-gates-by-real-limits).
- [x] **R6 The decode ladder in every backend** (`43f2f50a`: dense NVFP4, MXFP8 grouped, MXFP4; honest rungs, feature bits and measured ranks) [Record](m35-record.md#plan-entry-r6-the-decode-ladder-in-every-backend).
- [x] **R7 Planner** (`d3374c67`: quality-preserving fusions on by default, plan and coverage reports, family constants out of the planner, `Operation` retired, activation memory reduced) [Record](m35-record.md#plan-entry-r7-planner).
- [x] **R8 Tokenizer** (`09ffb557`: GGUF and `tokenizer.json` pre-tokenizers from their regexes, post-processors) [Record](m35-record.md#plan-entry-r8-tokenizer).
- [x] **R9 Components** (`0d28a553`, D-122: one attention core with YaRN, sections, gate, sinks, compression and selection, merged fused kinds, format-independent specs, the image text encoder and denoiser from token components) [Record](m35-record.md#plan-entry-r9-components).
- [x] **R10 Serving** (`e6c3617a`: one LLM route, every model batches by default, prefill policy in the engine, build and step phases, the image staged executor in the engine) [Record](m35-record.md#plan-entry-r10-serving).
- [x] **R11 Generality canary** (`b003c9a5`: a generic dense-decoder mapping and default serving recipe; Llama 3.2 1B Instruct and Qwen2 served) [Record](m35-record.md#plan-entry-r11-generality-canary).
- [x] **R12 Test coverage** (`aa92bd1f`: layer-level reference-against-GPU checks per family, the Qwen2/EXL3 controls, `RESOURCE_LOCK llmp_gpu`, maintainable frozen expectations) [Record](m35-record.md#plan-entry-r12-test-coverage).
- [x] **R13 Docs** `engine.md` and `portability.md` describe the current code, "how to add" checklists, `AGENTS.md` trimmed, the record's carried items triaged, and closeout verification recorded (m35-r13-closeout) [Record](m35-record.md#plan-entry-r13-docs).
- [x] **R14 Concrete correctness fixes across IR,** planner, spec, components, format, engine and gate tools (`575b04a4`: `Op::kRoute` contiguity in `Decompose` and `CompactRouteReaders`; `Decompose` role/view/rounding invariants in `Route`, `HcPost`, `Pool`, `kGatedResidualModulateSplit`; `Graph::Digest` `kExl3Trellis` params … [Record](m35-record.md#plan-entry-r14-concrete-correctness-fixes-across-ir).
- [x] **R15 Unpinning runtime admission, numerical** qualifications, policies and settings (`c0cdf812`, D-123: derive `NumericalQualifications` and changed-arithmetic fusion eligibility from component roles, tensor formats/encodings and op shapes rather than `approvals.cc` SHA-256 receipts, envelope bounds or fixed `1024x1024` / 25-token image … [Record](m35-record.md#plan-entry-r15-unpinning-runtime-admission-numerical).
- [x] **R16 Capability-driven kernel gates, on-chip decode ladder and EXL3** (`d1356730`, D-123: replace family-specific shape, head-count, GQA-ratio and `sm_121` whitelists in `src/kernels/ggml/capabilities.cc`, `lower.cc`, `validate_ext.cc` and `fattn_owner.cu` with true hardware/algorithmic predicates; wildcard model and shape rules in `DeviceRank`; enable `zero_point` … [Record](m35-record.md#plan-entry-r16-capability-driven-kernel-gates-on-chip-decode-ladder-and-exl3).
- [x] **R17 Component unification, hybrid layer mappings** and spatial/token bridge (`8936e175`: support `placement = "pre"` and `"sandwich"` on `attention.gdn`, `attention.mqa` and `attention.qsa`; make `gdn.value_heads_tiled` conditional and remove hardcoded DeepSeek V4 `idim`/`ih`/`ratio` checks in `attention.mqa`; deduplicate `attention.borrowed` into … [Record](m35-record.md#plan-entry-r17-component-unification-hybrid-layer-mappings).
- [x] **R18 Mapping-driven importer, role-driven expert** relayout and tokenizer/chat generalization (`8b3eafdd`, D-123: lifted rule and key caps in `SourceMapping` and `normalize.cc`, automatic `FoldDerivedParameters` across `F32`/`F16`/`BF16` and role-driven `RelayoutExpertTables` over `spec::Model` including `kMxfp8`/`kMxfp4`, unpinned semantic tensor … [Record](m35-record.md#plan-entry-r18-mapping-driven-importer-role-driven-expert).
- [x] **R19 Engine simplification, `BackingService` unification** (`RE-059`), workspace virtual capacity and closeout verification (`fa1d9073`: route `CarryRegion` and `UndoCarry` 2 MiB handles through `BackingService` `reserve_` and `creates_`; reserve 16 GiB default virtual capacity in `MapWorkspace` so runtime workspace growth does not relocate base VAs; skip … [Record](m35-record.md#plan-entry-r19-engine-simplification-backingservice-unification).
- [x] **R20 Engine and runtime correctness fixes from the 2026-10-20 review** (hang recovery rung 2 acknowledges its stream fence so an unproven step or route no longer disables the model, `PagedNode::FenceStream` proving a lost direct step's end; a routed flight counts as started only once queued; the cooperative cohort's drain and switch follow the current queue head; idle … (2026-10-20) [Record](m35-record.md#plan-entry-r20-engine-and-runtime-correctness-fixes-from-the-2026-10-20-review).

**Gemma bounded recipes (parked with M3.5).** Bounded dense31 (context<=8192, slots<=4) and
Gemma26 recipes reach stock parity with stock's exact tokens (Gemma31 C1/C4 0.73%/1.36% slower;
Gemma26 within 0.6%); larger envelopes keep their prior recipe, and broader depth/context/cohorts,
C2/C3/C5 transfer and sustained qualification remain open. The gap-closing history, evidence
links and the diagnostic factors (SOURCE14 not adopted) are in
[the record](m35-record.md#gemma31-gap-closing-and-bounded-recipe-status-2026-10-06-to-2026-10-20-moved-from-planmd).

Goal (the owner, 2026-09-29): build out the core engine across the major
open model families, MoE and dense, before the system is built around it
(M4 onward). Each family runs natively on one Spark from a prepared
artifact on M3's engine skeleton. Each is correct against its same-format
oracle, at least as fast as its same-format reference, and flat with
context wherever its architecture allows. A family that needs a new engine
mechanism exposes the gap now, while the engine is still cheap to change.

**Entry:** M3 exit, including its engine skeleton and its "adding a model
family" guide, and its long-context scaling work.

**Scope:**

- [x] **Physical memory modes (owner, 2026-10-16/17): the first M3.5 work item.** Implemented under D-124 (2026-10-21). The accepted M3.6 exception for DeepSeek DSpark's C4 wall has this as its fix (RE-059: the driver backs a resident workspace with scattered 64 KiB pieces on a long-running host, which costs big prefill steps about 1.3% GPU time), and the image's response to … [Record](m35-record.md#plan-entry-physical-memory-modes-owner-2026-10-1617-the-first-m35-work-item).
- [x] **Drafter confidence calibration screen (owner, 2026-10-20): early *(M3.5 landed: S1 calibration screen; see [m35-record.md](m35-record.md))*
      M3.5, beside the memory modes** (independent of them, and light: a
      diagnostic, no default changes; *calibration screen done (S1, 2026-11-03): DSpark's
      device `conf_proj` confidences against the target's greedy verdicts on
      the `--check greedy` and four agentic prompts, C1 and C4, are
      calibrated under the bound fixed before the run (cumulative ECE
      0.023–0.049, greedy C1's 0.0493 inside 0.05 by 0.0007; AUROC
      0.85–0.88; final-binary jobs `s1-cal-final-*`). Confidence-budgeted verification was
      built (the joined-wave admission, `DecodingPolicy::admit`) and is
      **not adopted**: per-request widths multiply the verify's captured
      shapes (65 → 160 plans) and slowed C2/C4 in the screen, and the C1-only
      form gave 2.4% lower C1 decode in two ABBA blocks (lower in all four
      pairs, inside the 2.6% noise band, so no gain); it stays a
      diagnostic, off. Depths past 3 did not start at four slots (the fixed
      4 MiB per-lane scratch; fixed by S1, 2026-11-13). Still owed for this item: the per-request
      acceptance profile, draft and verify as two graphs, and verify graphs
      keyed by total rows (per-request row counts as device inputs), without
      which a per-request budget at C2/C4 multiplies shapes*; [evidence and screen](experiments/m35-dspark-confidence-budget/README.md)).
      Bind DSpark's `conf_proj` (imported
      but unbound today, `src/spec/mappings/dsv4.cc`) through the shared
      drafter mapping as a per-row confidence output, and record predicted
      against realised acceptance (cumulative per row, calibration buckets,
      mean |confidence − acceptance|) on the `--check greedy` prompts and
      longer agentic prompts, C1 and C4. If it is calibrated, land
      **confidence-budgeted verification** in the shared speculation
      scheduler here: verify rows per request per step from the drafter's
      confidence, costed by the calibrated wave and depth costs (no clock
      reads), allowing depths past today's 3 up to `dflash.block_size`,
      replacing the whole-wave speculate/plain switch with per-request
      budgets, adopted on measured C1/C2/C4 decode gains under D-085.
      Greedy output is unchanged. Caution: Qwen3.8's confidence stopping
      was neutral (optimization-inventory.md, T81), while its counted
      adaptive depth 2–3 (T45) stays the selected policy there
      ([assessment](deepinfer-assessment.md#1-confidence-budgeted-verification)).
      Built with [Flare's](flare-assessment.md#3-speculation-details-calibration-screen-sampled-speculation)
      shapes (owner, 2026-10-20): one per-request, per-depth, per-source
      acceptance profile (conditional acceptance per depth, expected tokens
      at width W = 1 + p1 + p1·p2 + …), carried with conversation state as
      `AdaptiveDepth`'s is, replaces `AdaptiveDepth`'s two-depth choice and
      `AdaptiveWaveMode`'s whole-wave average where it measures no worse
      (T45 stays Qwen3.8's policy until then), and confidence refines it
      once a proposal exists; a draft position is admitted on confidence
      through that position only (causal prefix, so sampled drafts stay
      unbiased); a drafter that exposes confidence (DSpark first) runs
      draft and verify as two graphs so verify width follows confidence
      (one host decision, D-106's 6–11 µs); and verify graphs are keyed
      by total rows with per-request row counts and offsets as device
      inputs, packed by a small dynamic program, so per-request widths
      never multiply captured shapes.
- [x] **Sampled speculation** (moved from M9 by the owner, 2026-10-20; *(M3.5 landed: sampled speculation wiring; broader coverage in §M3.7 W6 / §M9)*
      with the calibration screen, which touches the same drafter outputs
      and verify path; *in progress: host-mediated readback (`VerifySampledDraft`)
      and `DraftProposalMeta` wiring are implemented for correctness.
      SampSpec-1 (2026-11-15) landed point-mass sampled verification on the
      device: a sampled owner's verify rows are drawn by `llmp.sample` at plain
      decode's keys, drafterless models speculate sampled owners on history
      copies, and `auto` verifies on the device for drafterless models only (a drafter
      model keeps main's path at every width: the device lost to host q at
      Qwen3.8 C1 and C4; main's own Qwen3.8 C4 path is 0.93x plain, handed to
      SpeedPolicy, which replaces this proxy). Llama 3.2 auto/plain 1.12/1.22/1.19
      with disjoint ranges over four runs an arm. DSv4 cell 3 (|z| 9.37) is an
      ill-conditioned branching row: every path lies within llama.cpp's own
      arithmetic spread there, so it passes on quality (README, 2026-11-15).
      Distribution equal to plain sampled
      decode on Llama 3.2 1B and Qwen3.8 + MTP (chi-square z within 4.75
      beside a plain-against-plain null); DSv4 + DSpark fails one cell on
      both the device and main's host verdict (z 9.4 and 10.1: its verify
      rows and decode rows disagree, open, needs a reference); the device arm's sampled
      decode against plain: Llama 3.2 1B 1.11/1.26/1.19x, Qwen3.8
      1.26/1.20/0.97x and DSv4 1.40/1.00/1.00x at C1/C2/C4 (DSv4's wider
      waves decode plain, `wave_form = "plain"`); at C1 `auto` keeps main's
      host path, 1.10x and 1.08x the device arm; drafterless history copies also
      timed on Gemma 4 26B-A4B (2.64/2.04/3.65x plain at C1/C2/C4) and Qwen2.5
      (1.22/1.54/1.11x), Qwen2.5's distribution gate passing (max |z| 2.18). Still open (SampSpec-2): drafts drawn from the drafter's
      q on the device with the residual resampled on the device, which Qwen3.8's
      C1 needs (q's acceptance 72% against the point mass's 61%)*;
      [SampSpec-1](experiments/m35-sampled-speculation/README.md),
      [host path](experiments/m35-sampled-speculation-history-drafts/README.md)):
      in the shared verify path for every drafter
      (DSpark, Qwen3.8's MTP and later ones), drafts are sampled from the
      drafter's own distribution q at the request's settings and accepted
      by min(1, p/q) with residual resampling, on the device, replacing
      the greedy-drafter verdict (a greedy drafter stays the point-mass
      case; SampSpec-1 landed it, SampSpec-2 is the q case on the device).
      Before SampSpec-1, temperature 1 cost speculative decode 26% on Qwen3.8
      (32.2 against greedy's 43.5 tok/s) and 9% on DeepSeek (27.1 against
      29.8; tokenizer.md, "Sampling"); SampSpec-1 measured Qwen3.8's
      acceptance at 72% from q and 61% as point masses. Exact in distribution, so no quality mode: M9's
      speculative-sampling criterion (exact acceptance and residual rule
      against a reference implementation under fixed seeds, sampled
      outputs within declared statistical bounds, the PIT/KS check) applies
      here. Adopt on measured C1/C2/C4 sampled decode
      ([assessment](deepinfer-assessment.md#2-speculative-sampling-with-the-drafters-distribution)).
      Verify and commit state are also tested with acceptance forced by a
      one-token constraint, which removes drafter noise
      ([Flare](flare-assessment.md#3-speculation-details-calibration-screen-sampled-speculation)).
- [x] **History-copy drafts, measure first** (owner, 2026-10-20, from Flare; *measured in both cases (S3, 2026-11-04); on by default for the qualified dense class*; evidence): a proposal source in the shared speculation scheduler that suffix-matches the request's own history. [Record](m35-record.md#plan-entry-history-copy-drafts-measure-first).
**M3.6 generality follow-ups (owner, 2026-10-20).** The M3.6 review of
2026-10-20 found the one-engine structure met but much family knowledge
moved down a layer: kernel capabilities whitelist checkpoint shapes,
numerical admission keys on container and component-kind proxies and on
GB10 only, schedule products are opt-in per mapping, and HF-quantized and
HF-MoE sources import only through C++ pinned to single Qwen3.8
checkpoints. Its correctness defects landed in `101fde83`, `a2aa3b87`,
`6840b1db` and `639583b9`; the items below are its architecture work, which
makes D-107, D-110, D-123 and rule 11 true where the code does not yet meet
them (no load-bearing constraint changes). The owner took the review's
recommendations (2026-10-20): the generic import route comes before Nemotron
and every other new family; an agent proposes the second-architecture proof
checkpoints from the archive catalog and the owner approves; GB10 numerical
evidence does not carry to `sm_86`; measured selection is checked-in rank
data per device class, not autotuning; the second image model is chosen with
the media routes item; the default-off repeat-pending drafter ledger is
deleted. **Order:** U1 is the memory modes' first sub-slice; U2 and U3 run
beside the memory modes (separate code; Spark check capacity is the limit);
U4, U5 and U6 next; U7 after the memory-mode re-gate, so gates measure one
change at a time; U8 before a second image model; U9 at M4 entry. Every
item that touches selection keeps each M3.6 speed-table row within its band
(the tiered two-block confirmation per family, the full gate only near the
line), and a newly covered shape takes the fast path in its plan report.
Decision entries land with U3 (one mapping per architecture, transforms
planned by role and encoding, manifest mapping provenance; amends D-109,
D-113, D-120), U4 (numerical evidence as component data scoped by device
class; amends D-123) and U8 (the image stage graph as spec data; amends
D-122).

- [x] **U1 Engine seams for the memory modes** (`61f8426f`). One budget owner held live by the scheduler, one engine-side backend factory, one fence-proven unproven-work object, `PagedNode` split along its contracts, a kernel-library name boundary check. **Exit met** (record). [Record](m35-record.md#plan-entry-u1-engine-seams-for-the-memory-modes).
- [x] **U2 Test-only paths and v0 removed** (`dae227dd`). `PlanGraph`, `Qwen38Commit`, the v0 artifact reader and the repeat-pending ledger are deleted; the import fuzz entry reaches synthesis, normalization, planning and the v1 readers with a checked-in corpus. **Exit met**; the v0 stores were removed on 2026-10-23 (record). [Record](m35-record.md#plan-entry-u2-test-only-paths-and-v0-removed).
- [x] **U3 One generic import route** (completed 2026-10-23; D-125, D-127). U3a one mapping per architecture, U3b quantized parts and experts, U3c Llama3 RoPE scaling. **Exits met** at the recorded scope; no general Gemma NVFP4 quality, assistant numerics, new device or encoding, batching, maximum-context or speed claim (closeout … [Record](m35-record.md#plan-entry-u3-one-generic-import-route).
- [x] **U4 Numerics as component data, per device** (completed 2026-10-23; D-126). Admission joins component roles, encodings and device evidence for pinned and unpinned artifacts alike; a device without evidence runs the exact path and says so; no `sm_86` grant. **Exit met**; recorded failures and limits stay in component-numerics and the record. [Record](m35-record.md#plan-entry-u4-numerics-as-component-data-per-device).
- [x] **U5 Front-door and scheduling seams** (completed 2026-10-22). U5a route-owned stream events, U5b structured message parts, U5c scheduler-owned cohort policy, U5d named activation/reclamation phases, U5e one concrete `Llm`. Tool calls (shipped, bounded qualification only) and Messages stay separate items. [Record](m35-record.md#plan-entry-u5-front-door-and-scheduling-seams).
- [x] **U6 IR and planner structure** (completed 2026-10-25). One checked trait table (`src/ir/op_traits.inc`) for every IR op's dispatch; all registered rewrites have synthetic match and refusal controls. Revised by F6: exact-site comparison left production and the U6 rank rows are retired (fusion-ranks). **Exit met.** [Record](m35-record.md#plan-entry-u6-ir-and-planner-structure).
- [x] **U7 Fast paths by capability** (completed 2026-10-31; after the memory-mode re-gate and U4/U6; five sub-slices, each moving its fusions' patterns to matching against their decompositions, which three of the sixty use today): - **U7a:** the first shared GDN gate spike removes the 48-head and 16-row whitelist with checked storage … [Record](m35-record.md#plan-entry-u7-fast-paths-by-capability).
- [x] **U8 Image pipeline as data** (completed 2026-10-23; D-122). Stage-graph recipes are mapping-owned; the pinned BF16 image is identical and a second VAE/DiT configuration imports without family wiring (bounded: no composed Ming pipeline, serving or quality) (evidence, record). [Record](m35-record.md#plan-entry-u8-image-pipeline-as-data).
- [x] **U9 Partitioning and per-model residency** (M4 entry; amends M4's *(carried to M4 — see §M4)*
      "Concurrent models and the shared workspace" item).
- [x] **U10 Review leftovers** (re-verified 2026-10-22). Pinned regular-file readers, drafter carry across spill/restore, per-activation paid swap receipts, pinned kept and lock files (record). [Record](m35-record.md#plan-entry-u10-review-leftovers).

**Foundation review follow-ups (owner, 2026-10-25).** A cross-verified review
of `ca32156b..265c821a` found that broken image serving, the memory modes, the
agent (tool-call) path and the exact-site comparison machinery in production keep
the U-series from being a clean foundation; the owner asked for every finding
and suggestion to be fixed. Each item lands as one reviewed commit.

- [x] **F1 Image binding and RoPE scaling:** a closed request-scalar vocabulary (every Qwen-Image request was refused at `265c821a`, and its text encoder could not import), image generation in the default models set, dense RoPE scaling types mapped or refused instead of run as YaRN, the IMROPE capability aligned with its check, and the … [Record](m35-record.md#plan-entry-f1-image-binding-and-rope-scaling).
- [x] **F2 Memory policy:** a live pool target (dedicated pool charged within the budget; pressure and release free backings first), the shared-mode shrink formula and floor, `SetBudget` as a scheduler command, a device-aware default mode and discrete sizing, the follow-up switch release tail; D-124 accepted. [Record](m35-record.md#plan-entry-f2-memory-policy).
- [x] **F3a Tool-call correctness:** bounded JSON depth, growth-funded tool output, one request-local refusal channel, one grammar shared by parser, sampler and judge, Llama leading-JSON calls, self-opened reasoning, marked forced spans, linear-time result association. [Record](m35-record.md#plan-entry-f3a-tool-call-correctness).
- [x] **F3b Tool-call hot path:** device greedy and verify kept when the mask is the identity, lazy and class-based masks, template-derived openers, every declared tool rendered. [Record](m35-record.md#plan-entry-f3b-tool-call-hot-path).
- [x] **F4 Engine recovery:** one fence-proof unproven-work contract with recover-then-serve tests per owner, MTP drafting after plain steps, image fence acknowledgement and request layout, row-read settling, checkpoint staging re-reserved after a fence, history copies (the generated-input classification item was superseded by … [Record](m35-record.md#plan-entry-f4-engine-recovery).
- [x] **F5 Serving:** output delivery as host-only state, one cohort decision function, kept-record commit by descriptor, clock-skew and lock-file edges, a startup allowance that no longer sums sequential phases, a shared-mode floor of the state requests hold (refused growth is lent budget back), and a memory release … [Record](m35-record.md#plan-entry-f5-serving).
- [x] **F6 Comparison out of production:** exact-site recipe comparison moved to `benchmarks/` (dense decoders could not finish a prefill plan at `265c821a`); coarse, versioned rank rows in `src/`. [Record](m35-record.md#plan-entry-f6-comparison-out-of-production).
- [x] **F7 Decode GEMV and planner cost:** measured rank rows instead of capability vetoes (GGML's MMVQ at 2–8 columns where faster, fused GLUs split where the decomposition is >5% faster; one-pass 8-column VecQ was measured slower and dropped), upstream prefetch, a row-strided `llmp.argmax`, stable op identity in digests, cheaper inference … [Record](m35-record.md#plan-entry-f7-decode-gemv-and-planner-cost).
- [x] **F8 Boundaries and mapping language:** a vendor-free selected-operation interface, no kernel-source include cycles and a stricter boundary check; one mapping value language, one Qwen-Image VAE mapping and a shared tensor-name dictionary. [Record](m35-record.md#plan-entry-f8-boundaries-and-mapping-language).
- [x] **F9a Phi-3.5 and Command-R 7B Q8_0:** both served and gated against llama.cpp v0.6.0 on the same GGUFs (20 quality comparisons, speed and C1/C2/C4 above 0.909 in every cell, Phi prefill 1.06x after 16- and 64-row attention tiles for heads 64/80/96/112), LongRoPE's table by context (RE-076), normal tokens outside the byte alphabet, Command-R's stop pinned, approvals added. [Report](experiments/m35-f9a-phi35-commandr/README.md). Open: speed of other common-head models under the new tiles not measured; validation refusal for LongRoPE with a window ring smaller than the context.
- [x] **F9 Import throughput and leftovers:** one parallel post-write hash pass, reuse provenance, unknown-key policy, fuzzing of the newer routes, component-declared import transforms. [Record](m35-record.md#plan-entry-f9-import-throughput-and-leftovers).
- [x] **F14 Test-suite audit:** obsolete, disabled and ignored tests deleted; redundant unit tests (covered lines and assertions already held by another test) merged or removed and input variants made table tests, with per-file line and branch coverage of `src/` measured before and after and not reduced. [Record](m35-record.md#plan-entry-f14-test-suite-audit).
- [x] **F13 follow-ups:** padding head rows bounded on the device in the heads component: every greedy argmax reads each row's first tokenizer-size logits in place, so padded heads (Qwen3.8, Qwen2.5) keep device greedy in joined waves (RE-050). [Record](m35-record.md#plan-entry-f13-follow-ups).
- [x] **F10 Hygiene, docs and final checks:** raw experiment dumps and unused scripts removed, one test-store resolver, `m35-record.md`, doc drift; the cuBLAS RUNPATH and `-fno-sanitize=function` fixes confirmed in the `native` and `cpu-asan` tiers with the importer mutation test under ASan; optionally a `llmp doctor` warning for storage roles … (2026-10-29) [Record](m35-record.md#plan-entry-f10-hygiene-docs-and-final-checks).
- [x] **F15 Regressions found by the final checks** (2026-10-29): the MTP drafter's prompt rows written again, prefill lookahead bounded to the plans a cohort will use, wide-output GLU rank rows, and a gate decode rate that SSE coalescing cannot skew; every F10b speed failure passes against `53c2610b`, and the prompt-score change is the scoring … [Record](m35-record.md#plan-entry-f15-regressions-found-by-the-final-checks).
- [x] **F16 Lowering placement cost** (follow-on to F15, before M3.5's other work resumes; completed 2026-10-30): `d3374c67`'s physical placement (`planner::PlaceActivations`' greedy fit) runs twice a plan, about 7 ms of a Qwen3.8 prefill plan's 59 (46 ms at `53c2610b`). [Record](m35-record.md#plan-entry-f16-lowering-placement-cost).
- [x] **F17 Parser ownership and output continuation funding** (review of `ca32156b..098fcf89`, 2026-10-30): publish parsed channel state only on the I/O owner after validation; fund decoder and unread output capacity as it grows instead of reserving `32 * max_tokens` for every request (record). [Record](m35-record.md#plan-entry-f17-parser-ownership-and-output-continuation-funding).
- [x] **F18 Image import bounds and tensor indexes:** include complete source metadata and parsing workspace before family synthesis or retained checkpoint copies; index source and expanded tensors once while retaining duplicate and provenance checks (record). (2026-10-30) [Record](m35-record.md#plan-entry-f18-image-import-bounds-and-tensor-indexes).
- [x] **F19 Owned-region backing transfers:** preserve warmed pool handles while region growth is charged before physical allocation, with explicit ownership through rollback and retirement and no speculative refill credit (record). (2026-10-30) [Record](m35-record.md#plan-entry-f19-owned-region-backing-transfers).
- [x] **F20 Owned inference memoization:** replace the thread-local 512-entry cache with paid compiler-owned storage, resource-based eviction and observable bytes; retain the measured planning improvement (record). (2026-10-30) [Record](m35-record.md#plan-entry-f20-owned-inference-memoization).
- [x] **F12 Known model-test failures and swap continuation:** every model test that already failed at `265c821a` (stale frozen digests, a Gemma Q8 cache admission, Gemma 4 tool rendering, the gemma2 store artifact refused at admission, the Qwen3.8 quantized-head tests) is fixed, re-recorded with evidence or corrected, every env-gated skip runs by default or … [Record](m35-record.md#plan-entry-f12-known-model-test-failures-and-swap-continuation).
- [x] **F13 Known open defects:** RE-050 (head wider than the tokenizer), RE-052 (start-up guard against page cache), RE-031 (reference top-k ties), the M3.6 record's carried lifecycle, planner and test-infra defects verified and fixed or scheduled, and the tool-path speed follow-ups; no known, fixable defect left recorded as open. [Record](m35-record.md#plan-entry-f13-known-open-defects).

**M3.5 closeout review follow-ups (owner, 2026-11-01).** Independent cross-verified
reviews of the M3.5 closeout and its `fa0acbda` remediation found silent numerical
corruption, reproducible state and parser failures, and capabilities marked complete
that were not connected end-to-end in production. M3.5 remains open until `C8`
(`Server::Start` registration of native speech, transcription, video, and Clef
joint-head artifact runners, plus multimodal encoder-embedding injection into the
live LLM step graph) and the remaining open M3.5 items close:

- [x] **C1 Shared-prefix snapshot contract, prefix transfer lifetime and checkpoint pipelining (P1-1, P2-4, P2-5):** separate full-prefix snapshot capture/restore (`Llm::FullCheckpointRangesFor` / full-footprint `SlotLifecycle::PrepareRestore` and `Llm::PreparePositionRestoreFor` across all `[0, position)` pages after cross-branch `Clear`, plus `Llm::CopyCheckpointStateFor` and `Llm::CompletePositionRestoreFor` … [Record](m35-record.md#plan-entry-c1-shared-prefix-snapshot-contract-prefix-transfer-lifetime-and-checkpoint).
- [x] **C2 EXL3 half-bit (`format::EncodingParams::half_bit`) dispatch and binding (P1-2):** carry `half_bit` through `Accepts`, `RateCompiled`, `GemvRateCompiled`, `RankDataDigest`, and `SelectedSource::Lower` (`src/kernels/exl3/`), refusing packed integer-only GEMV kernels on half-bit weights and rejecting `codebook != Codebook::kMul1 || k_bits == 0 || k_bits > 3` when `half_bit == true` … [Record](m35-record.md#plan-entry-c2-exl3-half-bit-formatencodingparamshalf_bit-dispatch-and-binding).
- [x] **C3 Mamba2 true SSD recurrence, contiguous group assignment, scan state dimensions, and channelwise decay (P1-3, re-review P1-2, P1-3, P1-4):** replace `attention.mamba2`'s `GatedDeltaNet` delta-rule lowering (`beta = sigmoid(dt)` and prediction subtraction) with the true Mamba2 SSD recurrence `state = exp(dt * A) * state + dt * B * x` (`FusedKind::kSsmScan`, `"llmp.ssm.scan"`, with optional `[dt_min, dt_max]` clamping before … [Record](m35-record.md#plan-entry-c3-mamba2-true-ssd-recurrence-contiguous-group-assignment-scan-state).
- [x] **C4 Mixed speculative wave fallback, PyTorch ZIP/pickle parser safety and `InferenceCache` accounting (P1-4, P1-5, P2-3, re-review P1-11):** ensure standalone `Phase::kVerify` steps separated from mixed prompt waves run with `.advance = false` in `RunWave` and `StepTransaction::PrepareBatch`; validate `stride_tup->tuple_items.size() == size_tup->tuple_items.size()`, guard ZIP64 central-directory 64-bit offsets against unsigned … [Record](m35-record.md#plan-entry-c4-mixed-speculative-wave-fallback-pytorch-zippickle-parser-safety-and).
- [x] **C5 MiMo checkpoint mapping, MoE bias gather before broadcast and MLA numerics/validation/cache strategy (P1-10, P2-1, P2-2, Design-1, Design-2, re-review P1-5):** map real MiMo-V2-Flash `config.json` keys (`layernorm_epsilon`, `v_head_dim`, `moe_layer_freq`, `hybrid_layer_pattern` / `layer_types`, and dense layer 0 default) without manual test injection; gather selected expert biases via 1D reshaped `GetRows` (`b.Cont(routed.ids)`) before reshaping to … [Record](m35-record.md#plan-entry-c5-mimo-checkpoint-mapping-moe-bias-gather-before-broadcast-and-mla).
- [x] **C6 Funded media/decision HTTP parsing, video job lifecycle, and MCP media client fixes (P1-11, P2-6, re-review P1-8, P1-9, P1-10):** route `/v1/systemone`, image, speech, transcription and video HTTP parser branches through pre-allocation funded-parser admission (`PayParser` / `RequestMemory` pre-charging peak PNG/WAV/MP4 decode and mono conversion bytes before allocation), returning HTTP `503` (`request_memory_busy`) when the … [Record](m35-record.md#plan-entry-c6-funded-mediadecision-http-parsing-video-job-lifecycle-and-mcp-media).
- [x] **C7 Honest voice cloning and speech pipeline execution (P1-9):** remove fabricated modulo-sum PCM speaker embeddings and index-derived dummy codec codes from the speech reference helper (`tests/support/`); include sample rate and embedding dimension in the voice cache key; clear cached voices on `SetEncoders` and default reference codec extraction to 16 … (2026-11-12) [Record](m35-record.md#plan-entry-c7-honest-voice-cloning-and-speech-pipeline-execution-p1-9).
- [x] **C8 Production `NodeBackend` and `Server::Make` wiring for decision, media, multimodal chat and speculative/scheduler helpers (P1-6, P1-7, re-review P1-1, P1-6, P1-7, P1-12):** *(M3.5 landed: production NodeBackend/Server::Make wiring across decision/media/speech/video/VLM; see [m35-record.md](m35-record.md))*
      - *Completed so far:* aligned per-proposal `DraftProposalMeta` (`kPointMass` vs
        `kSampledDistribution`) across all drafters in a cascade with pre-reserved,
        host-accounted `draft_logits_scratch_` (`sampling_scratch_bytes()` /
        `host_input_bytes()`) and padded-head sampling scratch support (`PrepareSamplingScratchFor`);
        `Qwen-Image-2.1` (non-edit) is served end-to-end on the engine via
        `NodeBackend::GenerateImages`, which charges output RGBA/PNG bytes to `RequestMemory`,
        executes `ImageModel::Run` via `temp_output_dir`, and encodes the generated
        `width * height * 4` RGBA8 image to PNG while refusing edit requests (`400`);
        test-support helpers for drafters, Clef's head oracle (checked against upstream
        PyTorch) and the earlier audio preprocessing live in `tests/support/`; in production,
        `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/videos`, `/v1/systemone`, and
        multimodal chat parts (`image_url`, `input_audio`, `video_url`)
        return `400` with no synthetic or stand-in output.
      - *I4 (2026-11-04):* the generic pipeline-kind runner (`EnginePipeline`,
        `runtime/engine_pipeline.h`) and its `Server::Make` registration for decision,
        embedding, speech and video compositions from stored spec data, batched, paged,
        reclaimed, fenced and swapped as one model ([record](m35-record.md#i4-composite-pipeline-runner-and-servermake-registration-2026-11-04));
        a tap edge's rows come through I2's hidden export; no pipeline is served by it,
        and borrowed weight-row reads and the typed stages' per-layout replanning are
        still owed.
      - *C8-N (2026-11-20; audit of the production path):* production already serves what
        has a tower or runner: chat `image_url` (SigLIP, gemma4v, Qwen-VL and Clef towers),
        `input_audio` and `/v1/audio/transcriptions` (Gemma 4 E4B audio LLM), `video_url`
        (Gemma 4 26B-A4B, P5b), `/v1/systemone` (Clef, Clef-Flash), `/v1/audio/speech` (Qwen3-TTS
        0.6B CustomVoice, `EngineSpeech`), Qwen-Image-2.1 generation. `NodeBackend::GenerateImages`
        now serves `n` up to 16: image i is the single image of seed base + i (the SD WebUI
        convention; `all_seeds` in the WebUI info), one admission and one swap, each a full
        denoising run, the encoded text charged while the function runs
        (`ImageGenerationServing.NImagesAreTheSingleImagesOfConsecutiveSeeds`, real Qwen-Image-2.1
        weights through `Server::Start`: image i of n = 3 byte-equal to the n = 1 image of its
        seed, a seed reproducible; the n = 1 path is the one `image_generation_gpu_test` gates
        against the reference fixture).
      - *P7a (2026-11-22, [report](experiments/m35-p7a/README.md)):* Qwen-Image-2.1 edits on
        `/v1/images/edits` and `/sdapi/v1/img2img` (Qwen3-VL vision tower + VAE encoder +
        block-causal edit denoiser, 23.057 dB PSNR vs upstream `diffusers`).
      - *P7b (2026-11-22, [report](experiments/m35-p7b/README.md)):* batched `n > 1` edit waves on
        Qwen-Image-2.1 via shared `concat.spatial` image-axis broadcasting (VAE encoder, vision
        tower and text encoder run once per wave; edit `n=3` 56.07–59.58 dB vs solo; 20-step Edit
        speedup 1.14× at 256² `n=2`, 1.10× at 256² `n=4`, 1.05× at 512² `n=2`, 1.10× at 512² `n=4`
        on `spark-b`), per-mode `ImageWavePolicy` (`is_edit`), and full 64-bit unsigned seed
        round-tripping above `INT64_MAX`.
      - *P7b-Ming (2026-11-23, [report](experiments/m35-p7b-ming/README.md)):* `Ming-Image-0.1-Design`
        5-component declarative mapping (`connector`, `mllm` BailingMM2 256-expert dual-router MoE +
        video RoPE, `mlp`, 6B DiT, 4-channel RGBA VAE), native importer (`be69bc1c…`), and 8-stage
        `/v1/images/generations` runner (`ComponentMingImageGeometry` + `unpatchify.spatial`).
        Real-weight GB10 quality verified vs upstream PyTorch (`1024²`: `22.12 dB` RGBA PSNR /
        `0.965` SSIM / `0.9953` cos; `512²`: `15.21 dB` RGBA PSNR / `0.889` SSIM / `0.9763` cos;
        HTTP `400` refusals for edits and invalid sizes). Exclusive `--gpu` speed (`p7b-ming-speed2`):
        `6.21–6.24 s` vs `5.03–5.04 s` (`512²`, `1.237×`) and `24.55–24.57 s` vs `19.79–19.80 s`
        (`1024²`, `1.240×`); D-142 (`>= 1.000×`) speed qualification (28 fast-path fallbacks) and `n > 1` batching
        remain open.
      - *IMGB (2026-11-21, [report](experiments/m35-image-batching/README.md); not landed):*
        concurrent image requests and one request's `n` images denoise as one wave (images
        axis of the denoiser, port views, padded prompts, halving on room); every batched
        image within its solo bound (43.9-51.5 dB), the single image's pixels unchanged.
        Round 2 (census): the 512² decoder ran GGML's direct convolution (the tiled one was
        admitted for the 1024² shapes only; now any one-image 3×3 shape in the screened envelope on the GB10): 512²
        2.40× on the BF16-norm artifacts (0.2559 images/s), 2.14× main and 0.229 images/s (1.30× diffusers) on the F32-norm ones installed since NORMW-4/5 (NORMW-7: not a per-step cost; the 512² decoder's 32 x 32 convolutions stayed direct, now tiled); the wave lost the denoiser's fused
        attention and split modulation (both now take the images axis). The wave wins 1.05×
        only at 1024² n = 4 (1.06×); elsewhere 0.81-1.03× (compute-bound from 512²), so a
        measured policy (`image_wave_policy.h`) runs waves only where they win.
      - *NORMW-7 (2026-11-21, [report](experiments/m35-normw-7/README.md); not landed):* the 512² "per-step" gap was not per step. Same binary, the BF16-norm and F32-norm artifacts step alike (182-184 ms) with the same PNG, and `928db059` (before NORMW-4/5) steps at 185-187 ms. IMGB's 160 ms was inferred from a fixed cost that the rebase changed. The cost was the 512² VAE decoder's 32 x 32 convolutions (11 direct calls, 0.46 s an image) under IMGB's 64 x 64 floor for the tiled convolution. The floor is now 32 x 32: 512² C1 3.97 s against 4.40 s (1.11x); 1024² is unchanged.
      - *Open (everything below refuses with `400` today, no stand-in output):* Qwen-Image
        edits (`/v1/images/edits`, `/sdapi/v1/img2img`: a VAE encoder stage and edit
        conditioning; the checkpoint's edit path needs a reference check first); the image
        wave's speed (IMGB: wins only at 1024² n = 4; the 512² forced wave's 0.81-0.98× loss is
        undiagnosed; the policy keeps those sizes in turn); Ming-Image-0.1-Design composition (P7b); video
        generation (MiniMax-H3, LTX-2.5: no component, mapping or `kVideo` runner;
        `GenerateVideo`); speech models other than Qwen3-TTS 0.6B CustomVoice (Breeze-TTS-2,
        Kokoro, Qwen3-TTS 1.7B/VoiceDesign/Base) and reference-audio voice cloning (the speaker
        encoder, C7); dedicated transcription models (only the E4B audio LLM transcribes);
        Clef-Omni (P1b: thinker and encoders) and the decision models' approvals (APPR);
        EmbeddingGemma-2 and the other encoder towers (Llama 4 tiles, Pixtral, DeepSeek V4
        vision, Qwen3-Omni: P3b-2/P5); the typed stages' per-layout replanning and borrowed
        weight-row reads of the `EnginePipeline` runner (I4). Each needs its declarative
        mapping, components and a comparison against an independent reference on real weights
        before it is served.

- [x] **C9 Production qualification tests and support-matrix reassessment (P1-8, Design-3, re-review P1-13):** *(M3.5 landed: qualification tests & support-matrix reconciliation; review follow-ups in §M3.7 W7)*
      replace silent skips and finiteness-only checks in
      `tests/unit/m35_format_and_kernel_qualification_test.cc` and circular/self-labeled
      DSpark confidence tests in `tests/unit/components_dsv4_models_test.cc` with
      strict assertions (`ASSERT_TRUE`), real frozen checkpoint headers/configs,
      independent FP64 numerical references, and executed real-weight output comparisons
      against independent references (`llama.cpp`, HF, ExLlamaV3, TensorFold); reassess
      every row in `docs/model-support.md` and `docs/plan.md` so only
      production-wired, verified capabilities are claimed.
      *Status 2026-11-04.* Done: silent skips removed (a build without the CUDA modules ends
      SKIPPED, visibly); suites renamed for what they check (`M35KernelInternalConsistencyTest`,
      `M35SyntheticFp64ConsistencyTest`: same-author references); the circular confidence tail
      of the DSpark head test removed; decode compared with upstream dequantizers on real
      archived tensors (`M35RealWeightsTest`: ggml block types, MXFP4, EXL3 against ExLlamaV3,
      AWQ against AutoAWQ, MLX affine against MLX, static compressed-tensors pack-quantized
      against compressed-tensors, PQ2_0 against PrismML's llama.cpp fork; goldens
      `docs/experiments/m35-c9-*`), and act-order GPTQ and actorder = group compressed-tensors
      decode against GPTQModel (F11b, bit-identical, `docs/experiments/m35-f11b-actorder-decode`).
      Owed: EXL3 3inst and ggml Q2_0/Q5_0/IQ1_S/IQ1_M/NVFP4/TQ1_0 on real tensors (the ggml types
      are archived since 2026-11-12, see F11b; 3inst is not);
      real-weight reference comparisons of the model-step tests (Bonsai,
      Llama 4, gpt-oss, Nemotron-H, Muse Glimmer) and of Operation1-14, which belong to the
      families' Q-gate slices; an independent reference for the DSpark confidence head and its
      calibration (S1).

- [x] **Family selection** (approved by the owner 2026-09-29: all 13 checkpoints of m35-families.md, with the answers recorded there). [Record](m35-record.md#plan-entry-family-selection).
- [x] **Native token-history accounting and reclaim** (M3 review P2, 2026-10-04; accounting, checks): completed before expanding the model library or request concurrency. [Record](m35-record.md#plan-entry-native-token-history-accounting-and-reclaim).
- [x] **llama.cpp v0.6.0 reference and native GGML refresh** (owner, 2026-10-05): exact release `d812350` and ARM64 image, with reference inspection/helper prerequisites and native GGML 0.26.0 integration. [Record](m35-record.md#plan-entry-llamacpp-v060-reference-and-native-ggml-refresh).
- [x] **Fresh v0.6.0 Gemma31 C2 representative screen** own-first complete-head/state controls, actual initialized CUDA/driver/cache admission, zero strict choices/ties and 64-target conditional-loss PASS. Short native elapsed is 1.71513% slower; scalar, other cohorts, 26B transfer, context and sustained parity remain open. [Record](m35-record.md#plan-entry-fresh-v060-gemma31-c2-representative-screen).
- [x] **Representative near-8K Gemma model switches** (checks): Gemma2 and both Gemma4 profiles save 8063 tokens at context 8192 and repeat 64 continuation heads/tokens exactly after Qwen3.8 switches. [Record](m35-record.md#plan-entry-representative-near-8k-gemma-model-switches).
- [x] **Fresh v0.6.0 Gemma26 C2 representative transfer** native-own before FIRST stock and full bookend identity controls, zero strict choices/ties and 64-target conditional-loss PASS with the actual all30 routing recipe. [Record](m35-record.md#plan-entry-fresh-v060-gemma26-c2-representative-transfer).
- [x] **Private ordinary MMVQ preparation-sharing operator screen** dense31 C2 Q4_K gate/up and Q6_K down retain complete synthetic chain bytes under eager/changed-input capture and atomic refusal controls. [Record](m35-record.md#plan-entry-private-ordinary-mmvq-preparation-sharing-operator-screen).
- [x] **Pager improvements** (owner, 2026-10-07): the costs every model *(M3.5 landed: lazy handoff & pool churn fixes; partial eviction carried to §M6)*
      pays in swaps and cold state growth.
      - [x] [Lazy handoff](experiments/vmm-batching/README.md) (D-033
        amended): a swap's evicted backing stays mapped until the incoming
        loads take it, so the unmaps run beside page-in reads; DeepSeek ↔
        Qwen3.8 swaps fall from 7.9–9.7 to 6.1–8.4 s, exact. VMM batching
        and larger extents measured and not adopted.
      - [x] [Internal shared partial-weight foundation](experiments/partial-weight-eviction/README.md):
        whole state spill, global GreedyDual deficit selection, mixed backing,
        missing-only reload and exact cache-preserving recovery; D-055/D-096
        amended. Shared wake/harvest and donor identity work are qualified.
      - [x] Adopt partial eviction for ordinary serving only after its *(carried to M6 — see §M6)*
        never-worse-than-full cold-switch gate passes. The final current-source
        factor saves 18.3% prepared first-output time and 19.5% read bytes,
        but cold first-arrival is 11.9% slower; ordinary default stays full.
      - [x] [Handle reserve and device zero-fill](experiments/vmm-batching/README.md#handle-reserve-and-device-zero-fill)
        (D-033 amended): 32 device handles created while the VMM lane is
        idle, charged as one pinned extent, and new state zeroed on the
        GPU; Gemma3's 131K cold state growth falls 38% (0.47 to 0.29 s),
        exact, now at or slightly ahead of stock; swaps unchanged.
- [x] **Retroactive optimization transfer inventory audit** (owner, 2026-10-07; complete dispositions): every historical table technique and material later kernel, fusion, graph, serving and pager mechanism has explicit current-family dispositions, including native/GGUF Qwen and image T/D/V boundaries. [Record](m35-record.md#plan-entry-retroactive-optimization-transfer-inventory-audit).
- [x] **DSpark noncausal block GPU-mask transfer screen** (evidence): shared F16/F32 producer/source controls and actual C2 draft/verify heads, histories and states are exact. [Record](m35-record.md#plan-entry-dspark-noncausal-block-gpu-mask-transfer-screen).
- [x] **Publish the greedy prompt-completion token on device** (2026-10-30). One owned `PromptSession` contract covers scalar, joined and mixed prefill, injected writes, assistant features, catch-up/export/carry and pending rows. Requested heads, sampling, tools and resume retain their row/anchor contracts. Short real-model state/head and malformed-owner … [Record](m35-record.md#plan-entry-publish-the-greedy-prompt-completion-token-on-device).
- [x] **Reduce remaining repeated Setup graph construction/selection cost** (2026-10-31). Eliminated redundant `BuildStep` loop in `PrepareComponentPlacement` via single `VisitWeightBindings` traversal for speculating drafters. Shared transient `ir::InferenceCache` across consecutive setup probe shapes via `SharedCompilerAllowance` with generation-counter $O(1)$ resets … [Record](m35-record.md#plan-entry-reduce-remaining-repeated-setup-graph-constructionselection-cost).
- [x] **Reference-free quality tripwires** (owner, 2026-10-20, from
      [DeepInfer](deepinfer-assessment.md#9-reference-free-quality-tripwires)),
      shared tooling that every served family runs unchanged: a
      decode-against-prefill check (teacher-force about 1K tokens through
      decode, speculation included, rescore by chunked prefill, and bound
      the KL and top-1 disagreement, the bound declared from a measured
      baseline); a PIT/KS uniformity check of the sampler on live rollouts
      beside the 256-seed total-variation check; and a debug-build
      tripwire in the CUDA provider that fails a blocking driver call
      (stream, event or context synchronize, synchronous copy) inside a
      step's submit region. No default changes. From
      [Flare](flare-assessment.md#10-poison-on-remap-diagnostic) (owner,
      2026-10-20): the bounds use full-vocabulary KL, top-1 margin (a flip
      under the measured noise margin is benign) and top-10 overlap, with
      a three-way noise floor (reference against canonical) as their
      measured basis; a diagnostic provider mode fills discardable
      extents with a poison pattern on every (re)map and the swap, wave
      and verify model tests run under it (the RE-058 class, where a value
      prepared once in shared scratch is lost on re-backing); and
      concurrent lanes (T15) get delay-injection stress. *Completed
      (2026-11-23):* shared CLI harness `llmp_quality_tripwire`
      (`benchmarks/quality_tripwire.cc`) and `benchmarks/tripwire_metrics.{h,cc}`
      (with KS $p$-value and JSON bounds gating) executed on `spark` across five
      served families/modes (`llama32-1b-q8_0`, `gemma4-e4b-q8_0`,
      `qwen3.5-4b-nvfp4-gguf`, `qwen38-27b-q4_k_m` + `qwen38-27b-dflash2-q4_0`
      speculative, and `gemma26` MoE: live-rollout PIT/KS $N=256$ passed on all
      five with 0 out-of-support draws; 1,024-token decode-against-prefill
      baselines recorded on the first four, while `gemma26`'s larger spread
      (`mean_kl=0.199` vs upstream `llama.cpp` `ub1024`-vs-`ub1` `mean_kl_lb=0.279`,
      `138` vs `195` top-1 flips on matched 1,024-row `passage.txt`) was traced
      to intrinsic Gemma 4 26B-A4B Q4_K_M batch-geometry sensitivity rather than
      a runtime bug, with `llmpalooza` tighter than upstream `llama.cpp` on every
      aggregate metric), and `LLMP_POISON_ON_REMAP=1`
      verified on swap, wave, and verify model tests plus `--bounds` gating
      ([evidence and tests](experiments/m35-quality-tripwires/README.md)).
      *Foundry Local, 2026-11-05 (V1, done):* a debug-build invariant pass at
      the scheduler's turn and the runner's step and closure boundaries
      (catalog lease and occupancy accounting, live-state extent ownership
      and residency against the catalog; the commitment ledger only where
      `Admission` runs, which no serving path does yet), run in the
      sanitizer tier; there is no KV block pool yet, so the "block-table"
      half checks the per-slot state extents and the pool's own check comes
      with M6's block sharing
      ([architecture](architecture.md#step-boundary-invariant-pass),
      [assessment](foundry-local-assessment.md#2-a-transactional-step-with-an-invariant-checker)).
- [x] **Small serving items from Flare** (owner, 2026-10-20, assessment): - [x] sampling defaults recorded at import from the model card for artifacts whose checkpoint carries none. [Record](m35-record.md#plan-entry-small-serving-items-from-flare).
- [x] **Seven-day retention default** (owner, 2026-10-20; D-055 as amended): idle conversations and turn checkpoints survive an idle weekend. [Record](m35-record.md#plan-entry-seven-day-retention-default).
- [x] **Tool calls on the chat route** (moved from M5 by the owner, 2026-10-20; closed in Spike 39 (`fd5d17e1`) and Spike 57; m35-tool-call-formats-and-template-bindings, m35-mlx-affine-and-tool-calls-qualification): **Interpreter foundation complete (2026-10-22):** one generated-output interpreter uses verified template syntax data for … [Record](m35-record.md#plan-entry-tool-calls-on-the-chat-route).
- [x] **Messages route and the Claude Code profile** (moved from M5 by the owner, 2026-10-20), on the same front door and the tool-call engine above, as client-api-baseline.md specifies them: - `POST /v1/messages` (beta query handled independently of routing) with system blocks kept apart from roles, `tool_use` and `tool_result` blocks linked by … [Record](m35-record.md#plan-entry-messages-route-and-the-claude-code-profile).
- [x] **Shared-prefix reuse across conversations, minimal** (moved from M6 by the owner, 2026-10-20; measured and implemented 2026-10-31, protocol and report): a new conversation whose rendered tokens begin with a retained boundary's (the renderer-reported end of the leading system/tool segment, D-055's declared boundary, saved like a turn checkpoint) … [Record](m35-record.md#plan-entry-shared-prefix-reuse-across-conversations-minimal).
- [x] **Checkpoints off the turn path, measure first** (owner, 2026-10-20, from Flare; measured and implemented 2026-10-31, report): turn checkpoints are captured and restored with double-buffered pipelining (read N+1 while copying N) through up to 2 staging buffers (`src/engine/checkpoint_file.cc`), capturing only the state contract's mutable byte … [Record](m35-record.md#plan-entry-checkpoints-off-the-turn-path-measure-first).
- [x] **Token-keyed row read-ahead, measure first** (moved from M4 by the owner, 2026-10-20): measure the share of Qwen3.8's prefill and decode step time spent in its synchronous n-gram row reads (`src/engine/ple_rows.h`), and if it is material, build the pager capability M4's Engram then inherits: a mapping declares a row table whose indices depend … [Record](m35-record.md#plan-entry-token-keyed-row-read-ahead-measure-first).
- [x] **Dependency audits for adopted DeepInfer items** (owner, 2026-10-20), source and license only, no integration: - [x] **xgrammar** (structured output for M7's constrained output and the tool-call trigger shape): pinned its revision, audited the selected C++ core license/dependency closure, and recorded that the core fails to compile with … [Record](m35-record.md#plan-entry-dependency-audits-for-adopted-deepinfer-items).
- [x] **NVFP4 scale compression (CSF) in the importer** (owner, 2026-10-20), for Qwen3.8 FP4-Local: Flare describes a lossless NVFP4 scale compression, CSF (`csf_32x2_v1` and the slab variant), and ships an independent reference decoder (assessment); that it is the card's NVIDIA format is unconfirmed. [Record](m35-record.md#plan-entry-nvfp4-scale-compression-csf-in-the-importer).
- [x] **Flare's pinned checkpoints as same-checkpoint comparators** (owner, 2026-10-20; results): archive the exact revisions Flare `e7b8c01` pins (D-114; its recipes hash-pin them, so they are the only inputs it takes) for every one that fits our hosts, and run each on both engines: llmpalooza imports and serves it (every quant runs, AGENTS.md rule 11), which also … [Record](m35-record.md#plan-entry-flares-pinned-checkpoints-as-same-checkpoint-comparators).
- [x] **Humming screen** ([evidence](experiments/m35-humming-screen/README.md); owner, 2026-10-21; vLLM's Humming `5b500b4`, Apache-2.0, as a build-time kernel source under D-053, assessment): only Case 1 (NVFP4 W4A4 grouped GEMM vs CUTLASS 79d) ran a real native baseline and was rejected (`+6.2%` to `+8.3%`, below the pre-registered `>= 10.0%` threshold); Cases 2a, 2b, and 3 had no executed native baseline (formula baselines removed in M3.5 review RV-4) and remain open for M3.7. [Record](m35-record.md#plan-entry-humming-screen). *(M3.5 Case 1 landed; Cases 2a/2b/3 native baselines carried to §M3.7 W7)*
- [x] **Scalar DS/Qwen nonfinal state-only dependency cuts** (evidence): ordinary plain DS and native/GGUF Qwen select checked cuts; DSpark/MTP head-only opt-ins remain unselected. [Record](m35-record.md#plan-entry-scalar-dsqwen-nonfinal-state-only-dependency-cuts).

**Owner stop/handoff (2026-10-08):** complete only grouped physical KV stores
(7520f12) and the T54 batch above, then STOP. The inventory is recorded, but
128 family cells across 47 techniques remained OPEN (retired to M3.6 by D-107,
below). This transfer run stops here
and starts no further batch, phase, general refactoring or duplication cleanup.
A separate agent may refactor under its own assignment.
Focused checks are recorded; full regression/shipment tiers remain deferred.
Keep milestone raw stores, warm source/build trees and standing replay inputs:
M3.5 is not closed. [Concrete handoff](experiments/ds-qwen-state-only/README.md#owner-stop-and-handoff).

- [x] **Open optimization transfers from the audit: retired** (D-107, owner, 2026-10-08). At retirement the item held 128 open recipient cells across 47 techniques, matching the frozen inventory matrix cell for cell. Each technique now lands once in M3.6's shared engine; engine-components.md maps every open technique to where it lands, and lists the … [Record](m35-record.md#plan-entry-open-optimization-transfers-from-the-audit-retired).
- [x] **Current TensorFold quality lead:** resolved by Spike 61 factorial isolation on the shared component engine across controlled diagnostic arms (A0–A3b) and same-format MLX 4-bit comparison on Blackwell GB10 (`spark-b`). (9d322a6d) [Record](m35-record.md#plan-entry-current-tensorfold-quality-lead).
- [x] **Isolate pinned TensorFold FP8/BF16 prompt policy** with one untimed, same-conditioned Teacher32 and actual-consumer/retirement proof. [Record](m35-record.md#plan-entry-isolate-pinned-tensorfold-fp8bf16-prompt-policy).
- [x] **Isolate row 29 prompt/serial geometry with one** same-conditioned 1565-ID native/BF16 TensorFold frontier, complete finite heads and authenticated consumers/retirement. [Record](m35-record.md#plan-entry-isolate-row-29-promptserial-geometry-with-one).
- [x] **Implement and qualify an optional same-47,172-ID** Q4_1 selected MTP head, including odd-prefix scalar/joined OneToken capture/replay, proposals/confidence, initialized state and protected-peer restore. [Record](m35-record.md#plan-entry-implement-and-qualify-an-optional-same-47172-id).
- [x] **Selected draft-head performance limitation:** Re-measured on `spark` under the M3.5 shared component engine in bookended ABBA runs across C1, C2, and C4 (results, Spike 62). [Record](m35-record.md#plan-entry-selected-draft-head-performance-limitation). `[reopened 2026-11-23 under D-142: Qwen3.8 Flash Next MTP BF16 C1 is 0.969x vs TensorFold; pre-2026-10-28 OS stack; C2/C4 vs TensorFold unmeasured]` *(M3.5 landed; see [m35-record.md](m35-record.md) & [model-support.md](model-support.md))*
- [x] **INK Inkling 2 Mini** (owner, 2026-11-20; `thinkingmachines/Inkling-2-Mini`, released *(M3.5 closed for text + vision: `inkling-2-mini` D-142 qualified in `inkling-2-mini-abba-qualify.md`, vision approved; DSpark/GGUF/MLX carried to §M3.7 W6/W7)*
      2026-11-20, Apache-2.0 with a linked acceptable-use policy; D-087: weight licenses never block).
      26.4B total / 3.4B active MoE (128 routed experts, top-8, softcapped SwiGLU), text and image in
      (ViT, 23 layers), 1M context, tiktoken vocabulary 201,024, `reasoning_effort` chat template.
      Novel for the engine: a **looped transformer** (layers 6-17 run 3 times with shared weights, 48
      layer visits, fixed count; each pass restarts from the pre-loop state and takes rank-64 F32
      "message" gates from the previous pass on q, k, v and the MLP input; per-visit KV and
      short-conv state), block attention-residuals (each layer mixes earlier blocks' outputs), learned
      relative-position logits, dynamic K/V convolution on the global layers, QK L2-clip and log
      scaling, and a DSpark drafter reading visits 5, 23, 41 and 48. Formats: the official NVFP4 +
      MXFP8 ModelOpt checkpoint, GGUF (unsloth UD-Q4_K_XL / Q8_K_XL, ggml-org IQ4_NL / Q8_0), MLX
      4-bit. References: transformers PR #51050 (unmerged), vLLM >= 0.35.0 (Spark recipe, context
      capped at 262,144), Unsloth's llama.cpp fork. Steps: (1) archive the official checkpoint and
      the GGUF (rule 14); (2) a vLLM reference run on a Spark (quality truth and speed comparator);
      (3) check that the pager and the artifact format accept one weight set referenced by several
      layer visits (D-008); (4) the new components, IR ops and mapping vocabulary through the shared
      skeleton (D-107), official NVFP4/MXFP8 first, then GGUF, then MLX, each gated on quality and
      speed (rule 11), batched at C1/C2/C4, with the drafter. The `TML-d24-varloop-research`
      sibling (per-run loop count) is not in scope.
      *INK-1 (2026-11-20, [report](experiments/m35-ink/README.md)):* step 1 done: archived
      `thinkingmachines/Inkling-2-Mini@ed40e7da` (20.2 GB, with `mtp.safetensors`) and
      `unsloth/Inkling-2-Mini-GGUF@ea0c79b2` (UD-Q4_K_XL, UD-Q8_K_XL, DSpark Q8_0/BF16, mmproj).
      Step 3 done by code reading: one weight set referenced by several visits already works at
      the pager and artifact level (extents are `{artifact, group, chunk}`, charged once; one
      lease per request; per-layer state and taps follow an unrolled 48-layer spec); the changes
      are a mapping layer schedule (`spec/mapping.cc`), new components (message gates, block
      attention residuals, attention extras, short convolutions) and per-visit expert routing
      union. Step 2 done except the Unsloth llama.cpp fork (open): vLLM image `vllm-ink`; reference
      repeat bit-identical, cross-geometry spread mean abs dNLL ~0.12 (depth: ~110 hard of 9,215);
      speed 8K prefill 2832 tok/s plain / 2774 DSpark, C1/C2/C4 35.9/54.4/45.9 plain and
      117.6/57.9/73.4 DSpark; dumps kept on `spark-b:~/.local/share/llmp/references/m35-ink/`.
      *INK-2 (2026-11-20, [report](experiments/m35-ink2/README.md), D-141):* the mapping layer
      schedules layer visits (`LayerSchedule`: a loop's start/end/passes keys or a visit list;
      `SlotRule::from_pass`; `Transform::kIndex` for `visit`/`pass`), unrolling a looped stage into
      one stage layer a visit over shared stored tensors with per-visit state (synthetic tests; no
      Inkling mapping until its components exist). From transformers PR #51050: the inter-pass
      message is a same-token graph value (passes 2-3 restart from the pre-loop state), the
      `attn_res` and cross-pass queries are per stored layer, tap 48 is the post-final-norm output.
      *INK-3a (2026-11-21, [report](experiments/m35-ink3/README.md)):* goldens from the PR's
      module classes on real weights (FP32 truth, BF16 spread; kept on spark-b), `UnaryFn::kLog`
      and the `relative_bias` primitive, `conv.short`, `embedding.token`'s weighted norm,
      `ffn.moe`'s softcapped SwiGLU, and `inkling_golden_gpu_test`: sconv0, embed and the unpadded
      head pass on GPU and CPU reference, moe0 on the CPU reference (no F32 routed products on
      GGML). Open (INK-3b): the NVFP4 experts and the MoE's GPU gate, the attention options.
      *INK-3b/3c (2026-11-21, [report](experiments/m35-ink3/README.md)):* the NVFP4 experts'
      MoE gated on GPU; Inkling's attention in `attention.dense` (Q scale, Q/K L2 clips, log
      scaling, K/V input norms, static/dynamic K/V convolutions committed after a verify, the
      relative bias, row sinks; explicit-scores path, off by default): attn0, attn5, attn5far
      pass on GPU and CPU reference far inside the BF16 bound; default path bit-identical to main
      on Gemma 2/3/4; D-108's decode-shape widening refusal now governs weights only (a cache
      operand binds `OperandSource::kState`). Open (INK-4): the mapping, message gates, block
      attention residuals, a fused biased attention (the explicit path's F32 scores), the model
      gate against vLLM, C1/C2/C4, the drafter.
      *INK-4a (2026-11-21, [report](experiments/m35-ink4/README.md)):* `residual.blocks`,
      `block.mix` (block attention residuals with the loop's restart) and `gate.message`;
      `attention.dense` `normed`/`kv_streams`, `ffn.moe` `normed`; `TensorRule::layer_offset`; the
      ModelOpt parameter-group reader for the NVFP4/MXFP8 experts (per-expert w13 de-interleave,
      `amax / denominator` folded at import); CPU references gated by the catalog. Open (INK-4b):
      the Inkling mapping (block.mix/gate.message/normed slots in layer order, `attn_queries`
      by `layer_offset` -1); the small relayouts (`static_w` lag-major into conv order,
      `rel_logits_proj.proj` transposed while widened); the k_conv/v_conv roles' [C, 1, K]
      squeeze for conv.short; a divisor kept without its dividend (the MTP file read alone) is
      refused at publication today; then real-weight import on spark-b, greedy, and the logits
      gate against vLLM's dumps.
      *INK-4b (2026-11-21, [report](experiments/m35-ink4/README.md)):* the Inkling mapping
      (`spec/mappings/inkling.cc`: `model.llm.` tensors, `model.visual.` ignored, the D-141 loop,
      48 visits, 7 streams, layer types "lllllg" with `local_layer_ids` exact, prefill chunk 1,024
      and 256 past 16K for the explicit scores), `TensorRule::relayout` (rel_proj transposed, the
      full layers' lag-major `static_w` reversed into conv order, widened to F32), the k/v conv
      taps' [C, 1, K] squeeze, the orphan divisor dropped with its dividends, and RE-094 (the
      de-interleaved NVFP4 w13 block scales written in scale atoms). Imported on spark-b
      (`f447ea0a…`, content `5d3f85d1…`, shared store, not approved); greedy coherent; the
      pre-registered logits gate against vLLM passes on depth and 5 of 6 short metrics, the short
      PPL failing toward the truth (native -0.47%, vLLM +2.07% against the PR's F32 run; closer to
      the truth on every axis: quality-gated under rule 11).
      *INK-5 (2026-11-21, [report](experiments/m35-ink5/README.md)):* closed all 52 primitive
      fallbacks (52 -> 0: `llmp.moe.sigmoid_route` extended for `kSigmoidTopK` + optional bias /
      normalize / scale / 1..65535 rows; 3-source unscaled `kExpertReduce` via
      `llmp.moe.weighted_reduce`), added `ir::GluKind::kSwiGluSoftcap` (`llmp.glu.softcap`, ~8.4x
      on 1K prefill) and `ir::FusedKind::kBlockMix` (`llmp.block.mix`, ~11.3x on 1K prefill).
      Decode launches/token 7,177 -> 5,609 (-21.8%). Matched A/B (`spark-b`, `ink5-final-ab`):
      8K prefill 372.6 -> **474.2 tok/s** (**1.273x**), 1K prefill GPU span 2,146.9 -> **1,534.6 ms**
      (**1.399x**), C1/C2/C4 23.5/30.2/39.3 -> **24.1/31.1/41.0 tok/s** (1.11-1.16x wall, greedy
      check True/True/True). Logits gate vs vLLM 8192 (`ink5-final-gate`): depth 6/6 PASS (-0.26%
      PPL), short 5/6 closer to F32 truth (-2.14% vs INK-4b's -2.49%). Open (ranked by post-opt
      `nsys`): (a) NVFP4 MoE CUTLASS W4A4 grouped GEMM in prefill (471.7 ms, 33.5% of 1K prefill);
      (b) fused biased flash attention (~250 ms 1K prefill, 1.75-8+ ms C1 decode); (c) dense BF16
      same-input projection fusion + NVFP4 decode GEMV; (d) slot-write op (~90 ms prefill) and
      MXFP8 w13 scale atoms; (e) DSpark drafter (`mtp.safetensors`), vision tower, GGUF/MLX formats,
      Unsloth llama.cpp fork reference, per-visit expert acquisition and loop-aware partition cut (M4).
      *INK-10 & APPR-INK (2026-11-23, [report](experiments/m35-ink10/README.md)):* `kShortConv`,
      BF16 norm/sigmoid fusion, 2-row MMVF, and FA2 launch-bounds fix pass all D-085 speed cells
      vs vLLM (`8K prefill` 0.925x, `C1` 0.931x, `C2` 0.910x, `C4` 1.452x; `greedy_ok: true` at
      C1/C2/C4) and short 7/7 Q-gate vs PyTorch PR BF16 truth (depth vs vLLM 8192: 3/6 PASS on
      PPL `+0.3136%`, mean |dNLL| `0.12234`, hard `97`, with top-1/top-20/max |dNLL| narrowly
      outside INK-4b vLLM bounds; INK-4b depth 6/6 PASS). Served (M3.5, `APPR-INK`) in
      `approvals.cc` as `inkling-2-mini` (`f447ea0a…`, context 10,240, 4 slots), synced to both
      `spark` and `spark-b`; DSpark drafter, vision tower, GGUF, and MLX remain open.
      *INK-VISION (2026-11-23, [report](experiments/m35-ink-vision/README.md)):* declarative
      `inkling2_vision` 23-layer ViT mapping (`spec/mappings/vision_inkling.{h,cc}`) over shared
      spatial components (`conv.spatial` `channel_last` + kernel up to 32, `token.spatial`
      `with_position`, `rope.spatial` `prefix_tokens` with dynamic auxiliary grid). Imported on
      `spark` (`8c1712e9…`, 636.6 MB, 422 tensors) and GPU-verified on GB10 (`ink-vis-gpu2`,
      1,873 ms) across 5 aspect-ratio images (`480×480`, `640×480`, `320×720`, `800×480`,
      `120×80`): 5/5 PASS within pre-registered 2× BF16 self-variance bounds vs PyTorch FP32
      truth (`rel_rms 0.0053–0.0105`, `min_cos >= 0.9993`, `mean_cos >= 0.99994`) and BF16 SDPA
      (`rel_rms 0.019–0.046`, `min_cos >= 0.9772`). Open: multimodal VLM composition/chat gate,
      DSpark drafter, GGUF, and MLX.
      *INK-DSPARK (2026-11-23, [report](experiments/m35-ink-dspark/README.md)):* DSpark drafter
      (`mtp.safetensors`) brought up via `Inkling2DsparkMapping` (`spec/mappings/drafters.cc`,
      taps 5/23/41/48, 3 drafter layers `lgl`, `MarkovRnn` head with import-time `lm_head @ hidden_out` fold in
      `src/cli/import.cc` matching upstream `dspark.py:353`, folded artifact `e08a45c7…` on
      `f447ea0a…`). Quality-verified: folded vs unfolded teacher-forced D-gate (`ink-dsp-fold-func3`)
      65/65 exact walks and 455/455 (100%) top-1 agreement (`mean |Δ target logprob| 0.0023`);
      3-prompt chat acceptance 2.66 tok/verify (`dr=7`) and 2.46 (`dr=4`) vs official `vllm-ink`
      2.50 tok/verify (`ink-dsp-vllm2`); C1/C2/C4 `greedy_ok: true`. Exclusive `--gpu` speed gate
      (`spark`, `ink-dsp-speed1`): folded `draft_rows=4`, `wave_form="auto"` beats plain by
      **1.107×** on 3-prompt chat (`36.46` vs `32.93 tok/s`, up to `+21.6%` on code) with
      `kept > cost` at w=1/2/4 (`2.194/2.566/2.559` vs `2.167/2.485/2.233`), but 128-token C2/C4
      batch windows (`40.4/52.7` vs plain `50.1/67.4` and `vllm-ink` `57.9/73.4`) remain below
      comparator due to multi-row verify MoE dispatch (`GemvExperts` 33.0 ms + MXFP8 `TileKernel`
      9.2 ms per verify, `ink-dsp-prof1`); held out of `approvals.cc` until multi-row verify MoE
      speed follow-up closes C1/C2/C4 batching. Open: verify MoE speed for DSpark approval, VLM
      composition/chat gate, GGUF, and MLX.
- [x] **Unserved-inventory items (2026-11-16, slice INV; AGENTS.md rule 11: "not served" is never *(M3.5 sweep closed; remaining unserved variants carried to §M3.7 W7 & §M3.8)*
      an outcome).** Every model and format in the NAS archive gets a gate and an approval; the
      table of what is missing today is [m35-schedule](m35-schedule.md#unserved-inventory-2026-11-16).
      Each item below: quality against an independent truth, then speed against the named
      comparator (rule 11), then its `approvals.cc` entry and `model-support.md` row in the same
      slice (rule 4). Archive names are from the catalog (`mise run archive:catalog -- show <word>`).
      - [x] **Q35 Qwen3.5/Qwen3.6 family:** `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.6-35B-A3B` *(M3.5 closed for `qwen3.5-4b-nvfp4-gguf` D-142 qualified; remaining unarchived Qwen3.5/3.6 variants carried to §M3.7 W7)*
        (catalogued; only `FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9e` and
        `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b` are archived, download the rest first,
        rule 14). Real-weight gates against transformers FP32/BF16 truth and llama.cpp (GGUF) or
        TensorFold (MLX), per format; the family shares the qwen35 mapping with Qwen3.8 and Ornith.
        Depends on F12 (MLX) and the NVFP4 lowering of F7d/CP-b.
        *F17 (2026-11-17, [report](experiments/m35-f17-qwen35/README.md)):* the Qwen3.5-4B NVFP4
        GGUF (`4efc3adb…`) passes quality on the BF16 truth (closer than llama.cpp on every metric;
        llama.cpp's own NVFP4 geometries spread 0.2 nats); the Qwen3.6-35B-A3B MLX (`b12c5b6e…`)
        passes short on truth and fails depth by hard mismatches only (1,206 against TensorFold's
        1,190, self-variance 0). Speed against llama-server / TensorFold misses D-085: 8K prefill
        0.73 / 0.34, C4 0.83 / 0.70 (C1/C2 pass on the 4B). Open: qwen35 C4 decode scaling (every
        format), GGML NVFP4 and MLX-affine MoE prefill, the 35B depth hard mismatches; Qwen3.5-9B
        base and Qwen3.6-27B are not archived; the BF16 truths now archived (`Qwen/Qwen3.5-4B@851bf6e8`,
        `Qwen/Qwen3.6-35B-A3B@345d467b`) are formats to gate.
        *Q35-SPEED (2026-11-23, `spark`, [report](experiments/m35-q35-speed/README.md)):*
        `Qwen3.5-4B NVFP4 GGUF` (`d73a66cd…`, synced to `spark` and `spark-b`) passes 4-slot
        contamination (`0.0` drift) and all 5 D-085 speed cells across 3 alternated ABBA rounds vs
        `llama-server` (`8K prefill` 5,989.13 vs 5,164.82 = `1.160x`, `8K decode` 71.78 vs 73.78 =
        `0.973x`, `C1` 78.20 vs 73.45 = `1.065x`, `C2` 137.68 vs 124.62 = `1.105x`, `C4` 228.07 vs
        201.27 = `1.133x`; `greedy_ok: true` on all 9 runs) and is **approved** in `approvals.cc` +
        `v1-ids.json` as `qwen3.5-4b-nvfp4-gguf` (context 10,240, 4 slots; `approvals_test` &
        `approvals_models_test` green on `spark-b`). On `Qwen3.6-35B-A3B MLX` (`27d99644…`), shared
        MoE decode optimizations (`AffineGroupedVectorKernel` with 128-bit loads, factored
        `s*dot(q,x) + b*sum(x)`, `Outs=2` / 16-lane half-warps at `K=512`, and fused
        `llmp.decode.grouped_glu.affine.split.rows` at 1–4 decode rows + `GroupedVectorRows` for
        `k >= 512`) plus `AffineGroupedPipeKernel` 2-block launch bounds lift
        3-round ABBA speed vs TensorFold `cb2ebf05` to: `8K decode` `1.009x`, `C1` `1.019x`, `C2`
        `1.382x`, `C4` `0.905x` (`166.66` vs `184.23` tok/s, `+9.4%` over main's `152.31`), and `8K
        prefill` `0.839x` (`6,147.7` vs `7,324.2`). Remaining 35B gaps: C4 `lm_head` dense
        `AffineVectorKernel` (`3.90 ms/step`, shared with `F12-MLX-SPEED`), 8K prefill dense
        `bf16_rows` / `SigmoidMul` / `GdnNormGate` BF16 output + `AffineGroupedPipeKernel`, and depth hard mismatches.
        *APPR-MLX-QWEN (2026-11-23, `spark-b`, `9022e208` + `6f5a27bb`):* `Qwen3.6-35B-A3B MLX`
        (`27d99644…`) re-timed vs TensorFold `cb2ebf05` (`appr-mlx-q36sp`, 3 native rounds / 2 ref
        rounds before 1200s timeout): 8K prefill `6,074.49` vs `7,621.91` (`0.797x`), 8K decode
        `75.62` vs `80.42` (`0.940x`), C1 `81.24` vs `84.18` (`0.965x`), C2 `121.49` vs `85.71`
        (`1.417x`), C4 `171.50` vs `183.90` (`0.933x`, `greedy_ok: true` on all 9 native runs).
        Remains **unapproved** and **NOT performance-qualified** under the `1.000x` per-phase rule
        (prefill, 8K decode, C1, C4 < `1.000x`, and depth hard mismatches open).
      - [x] **F10a Qwen3.8-27B EXL3 4.0/3.0 bpw** (`turboderp/Qwen3.8-27B-exl3@113cf7ab`, `@86b95530`) *(M3.5 closed: Qwen3.8-27B EXL3 4.0/3.0, FP8, NVFP4 & MLX all D-142 qualified; see [model-support.md](model-support.md))*
        against ExLlamaV3 and TensorFold; **F11c Qwen3.8-27B FP8 and NVFP4** (`Qwen/Qwen3.8-27B-FP8@017b9c7a`,
        `nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac`) against vLLM
        (FP8, NVFP4) and TensorFold (MLX). The F10a/F11c labels were named only in model-support.md.
        Depends on D2f-3 (EXL3), F7d (NVFP4), F12 (MLX).
        *Import (F17c, 2026-11-16):* all four (EXL3 4.0/3.0, FP8, NVFP4) import with the native
        importer (EXL3 and FP8 keep the GDN value heads key-grouped; FP8's BF16 block scales widen
        to F32; NVFP4's MLP/head `input_scale` declare W4A4) and pass a greedy serve smoke; the
        quality and speed gates remain (F17).
        *Gates (F17, 2026-11-17, [report](experiments/m35-f17-qwen35/README.md)):* quality passes
        against the same-format reference for EXL3 4.0/3.0 (ExLlamaV3: mean |dNLL| <= 0.0073, 0 hard),
        FP8 and NVFP4 (vLLM, within its self-variance); the MLX 4-bit (`8fe905b0…`) fails the truth
        re-gate narrowly (TensorFold batch-invariant, self-variance 0: hard +6/+26, PPL +0.06/+0.03 pp,
        mean |dNLL| closer). Speed (D-085): EXL3 prefill 1.00/1.19, C1/C2 pass, C4 0.86/0.81; FP8
        prefill 0.14, C4 0.81; NVFP4 prefill 0.25, C4 0.63; MLX prefill 0.67, C2/C4 0.83. Open: the
        shared qwen35 C4 decode gap, block-FP8 / W4A4 NVFP4 / MLX-affine prefill, MLX quality. Not
        approved until those pass.
        *F12-MLX-38 (2026-11-23, `spark-b`, main `83718397`, [report](experiments/m35-f12-mlx/README.md)):*
        `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac` (`7a8d3e67…`) re-gated against pinned TensorFold `cb2ebf05`
        (v0.6.6) and BF16 truth (`Qwen/Qwen3.8-27B@37561816`). **Quality PASS:** 0 hard mismatches vs TensorFold
        on both short (1,023 targets: mean |dNLL| 0.0210, PPL +0.0595%, top-1 98.24%) and depth (9,215 targets:
        mean |dNLL| 0.0249, PPL +0.0289%, top-1 97.76%) at chunk 512 and chunk 64; passes truth-plus-variance
        bounds (closer to BF16 truth on mean |dNLL| than TensorFold: 0.1942 vs 0.1952 short, 0.2332 vs 0.2341
        depth); 4-slot contamination `max_abs_nll_diff = 0.0`. **Speed FAIL (D-085, 3 alternated rounds):**
        8K prefill 1,086.33 vs 1,459.19 tok/s (0.744x; 27B MLP `5120x17408` exceeds `AffineDensePipeKernel`'s
        `K*N <= 2^26` crossover and falls back to `DequantRows + cuBLAS`), 1K C1/C2/C4 decode 13.37/24.67/45.65
        vs 15.62/29.12/55.40 tok/s (0.856x/0.847x/0.824x; `greedy_ok: true` on all 9 runs). Not approved in
        `approvals.cc` until dense affine prefill and vector decode clear D-085. `Qwen3.8-Flash-Next-MLX-4bit-MTP`
        (106 GiB) remains open.
        *APPR-MLX-QWEN (2026-11-23, `spark-b`, `9022e208` + `6f5a27bb`):* `qwen38-27b-mlx` (`7a8d3e67…`,
        synced to both Sparks) **approved for serving** in `approvals.cc` + `v1-ids.json` (context
        40,960, 4 slots) after `F12-MLX-SPEED` (`0.910x–0.946x` TensorFold, 8/8 Q-gate PASS), **but
        NOT performance-qualified** under the 2026-11-23 `1.000x` per-phase rule. `approvals_test`
        (6/6) and `approvals_models_test` (2/2) green on `spark-b`.
        *Q35-C4 (2026-11-17, [report](experiments/m35-q35c4/README.md)):* the C4 gap had two
        causes. The first is the decode module's vector products, which re-read F32 inputs for
        every output row: they now compute 2-4 output rows a warp where the screen measured >= 1.05x,
        with each row's bits unchanged. NVFP4 C4 rose 28.3 -> 38.0 tok/s and FP8 24.4 -> 27.3; C1/C2
        are unchanged. The second is the per-owner GDN, attention and repeat/concat kernels: about
        1,200 extra kernels a step, the whole EXL3 gap. C4 against the references is still short:
        NVFP4 0.85, FP8 0.90, EXL3 0.86. Open: batch the per-owner GDN kernels, read key-grouped q/k
        without a repeat, owner attention for scaled D256 / GQA 6, and the remaining product gap to
        vLLM's CUTLASS GEMMs.
        *Q35-C5 (2026-11-18, [report](experiments/m35-q35c5/README.md)):* two changes. First, every
        GDN layer's per-owner decode chain is now one joined convolution and one joined recurrence
        (`gdn_owners`), bit-equal per owner, with key-grouped q/k read in place. Second, owner
        attention joins at head size 256 with GQA 6 and scaled scores, up to 4 owners and 4,096
        cells (operator 1.18-1.84x). C4 against main: NVFP4 +0.9%, FP8 +1.2%, EXL3 +5.6%; C1 and C2
        do not regress, and Flash Next shows no regression. Against Q35-C4's references (not
        re-run the same day): NVFP4 0.82, FP8 0.91, EXL3 0.90. Open: a same-day reference gate, the
        product gap to vLLM's CUTLASS GEMMs, and EXL3's remaining per-owner and idle time.
        *Q35-C6 (2026-11-18, [report](experiments/m35-q35c6/README.md)):* same-day gate on main
        `14845ebd`, 3 alternated rounds: C4 NVFP4 36.78 vs vLLM 44.87 (0.820), FP8 27.63 vs 30.09
        (0.918, meets the line), EXL3 4.0 53.20 vs ExLlamaV3 59.02 (0.901). A per-op census
        against vLLM puts NVFP4's 14.9 ms busy gap a step in per-call W4A4 scale atoms (6.1 ms),
        activation quantization (3.2 ms more than vLLM's) and unmerged same-input products
        (7.0 ms; native is leaner elsewhere). The
        fused EXL3 gate/up multi-GEMM screened at parity on 27B's shapes, so it is not a lever.
        *F7f (2026-11-19, [report](experiments/m35-f7f-llama4-nvfp4-atoms/README.md)):*
        declared W4A4 matrices store their scales as CUTLASS scale atoms at import (one layout
        for the GEMM, which drops its per-call relayout and memset, and the staged decode
        vectors; logits identical to main on 70B and Scout), and the NVFP4 decode templates
        take the hardware E2M1 conversion (3 instructions an element instead of 10,
        bit-identical). The one-row loss of rounds 4-5 was the width of the atom line a block
        reads with the scales streaming cold from DRAM (the bench's two weight copies had kept
        them L2-warm): the staged form now takes four output rows a warp (a 128-byte line of
        every atom a block) where its scales fit the default shared memory, measured per op in
        the steps. End to end (3 runs an arm vs main, disjoint): Scout C1 1.033, C2 1.016, C4
        1.035, 8K decode 1.030; 70B C1 1.007, C2 1.029, C4 1.194, 8K decode 1.005; Qwen3.8 27B
        NVFP4 (re-imported) C1 1.032, C2 1.019, C4 1.094 (0.898 of vLLM's C4, from 0.820).
        Round 7's cold screen set the staged form to four output rows a warp at every row
        count up to 16 (3-16 rows run only in D-092 verify plans): 1.0-1.4x the split vector
        at 4 rows and 2.1-3.0x at 8 and 16, where the split kernel re-reads the input per
        output row; the GLU takes the same forms. Open: the one-wave N 1,024 products' ~0.5 us
        a launch; the unstaged GLU at 5-16 rows (up to 0.90x at K 28,672; no 70B, Scout or 27B
        plan fuses a dense GLU today). Speculative C1 on 27B NVFP4 with the MTP drafter: 1.177x.
        Qwen3.8 27B FP8 stays at parity (C1 1.002, C4 1.000) once E4M3 element decode keeps
        main's form (round 8: a branch-free `E4m3` had cost FP8 C4 0.962).
        Open: NVFP4 (F7f stores declared W4A4 matrices as atoms at import; the re-imported Qwen3.8 27B NVFP4 drops the per-step `SplitScalesToAtoms` XM6's census had measured at about 6.1 ms of a 108 ms C4 step, [report](experiments/m35-xm6/README.md): C4 36.8 -> 40.3 tok/s, 0.898 of vLLM; shared quantization, then the 4-row W4A4 band against
        VectorOuts, then merged gate|up, qkv|z and q|k|v products); EXL3 (the GDN recurrence, 1 ms
        over vLLM's; the norm and F16 conversion before each trellis product; idle time).
        *NV4P (2026-11-19, [report](experiments/m35-nv4p/README.md)):* the NVFP4 8K prefill gap
        was the attention and GDN linears, not the W4A4 MLP: NVIDIA's checkpoint is ModelOpt
        `MIXED_PRECISION`, those linears are per-tensor FP8 with a static `input_scale`, and the
        importer described them W8A16 (6.0 s of 9.8 s busy). They now declare W8A8 (a D-130
        amendment, accepted by the owner 2026-11-20) and run FP8P's GEMM, XM4's fusions and XM1's
        shared quantization; the W4A4 MLP runs a declared FP4 GEMM in the decode module
        (`llmp.nvfp4.gemm.cutlass`'s bits, the residual fused from 512 rows (the fused GLU measured slower, not selected), one
        quantization per shared input). Qwen3.8-27B NVFP4 8K prefill 1,793-1,808 tok/s against main
        864-867 (2.08x, disjoint, `nv4p-final-a`; vLLM 0.536, from 0.254); C1/C2/C4 within main's
        range (0.885 of vLLM at C4). Quality within F17's vLLM bounds (depth hard 415 of 1,194). Llama 3.3 70B NVFP4:
        logits byte-identical to main, 8K prefill 1.047x (disjoint, `nv4p-final-b`; a paper cut: `fp4_gemm_add` 1.33-1.36x, prepared q+k+v 1.24-1.55x), decode and C2/C4 within main's range (C1: one round, 5.404, below main's minimum 5.495, its median 5.502 above it). The plain
        `fp4_gemm`'s screen losses were a biased harness, a float source operand in its CUTLASS
        epilogue and a slower row-max read in its quantization (fixed: the same GEMM configuration
        and loads as the incumbent); its quantization stays slower at long inputs, so the
        self-quantizing forms give way to the CUTLASS GEMM at K >= 16,384 from 256 rows. Open:
        NVFP4 prefill is about 0.55 of vLLM (GDN, attention and norm kernels, the GLU's F32 round
        trip), and the per-alias opt-out for
        W8A8 on ModelOpt FP8 is the existing `fp8_activation_encoding`.
        - [x] **NV4P-GLIM** Muse Glimmer 30B NVFP4 (artifact `8d9bd2ca…`) re-imported under the D-130
          amendment (W8A8 on its ModelOpt per-tensor FP8 layers) and gated (2026-11-20,
          [report](experiments/m35-nv4p-glim/README.md)). The first gate's 0.4% C2 decode loss was not
          the W8A8 product (decode rows keep W8A16) but 209 per-step BF16-to-F32 norm-scale converts
          the fresh import introduced (the old seal stored them F32; nsys, RE-086); fixed generically at
          import (`WeightRole::f32_read`: norm-scale roles read as F32 only widen a plain BF16/F16 copy
          once). Fixed import (content `29bbaa7c…`): quality passes F3's vLLM bounds in all three
          geometries (hard 0, mean 0.059-0.064 of 0.070, PPL within 0.27%), 8K prefill 1.304x / 1.296x
          old (spark / spark-b, disjoint), C1/C2/C4 and 8K decode 0.997-1.003x, every cell within its
          pre-registered bound; it replaced the old import in both shared stores. Qwen3.8-27B NVFP4/FP8 re-imported
          (NORMW-Q27, 2026-11-20, [report](experiments/m35-normw-q27/README.md): logits byte-identical, speed within
          range, 48/96 converts gone); Llama 3.3 70B NVFP4, AWQ, GPTQ and compressed-tensors re-imported
          (NORMW-2, 2026-11-20, [report](experiments/m35-normw-2/README.md): 161 norms each, dumps byte-identical,
          NVFP4 and AWQ speed within bounds). NORMW-3 (2026-11-20, [report](experiments/m35-normw-3/README.md)): head-permuted vectors widen (Qwen3.8-27B NVFP4 `ssm_dt.bias`, 48, logits byte-identical, speed 0.995-1.001x). NORMW-4/5 (2026-11-21, [report](experiments/m35-normw-4/README.md)): the image component planner widens `f32_read` parameters (text encoder 144, DiT 65); the first re-import was 1.13x slower because `fused.qk_attention` admitted a BF16 query norm weight only and the DiT fell back to the primitive attention; with the kernel reading an F32 weight too the re-import is bit-identical at the pixel pin `80774112...` and 0.97x old's time, and is installed on both Sparks (RE-088). NORMW-6 (2026-11-21, [report](experiments/m35-normw-6/README.md)): Qwen3.6-35B-A3B MLX, Qwen3.8-27B MLX, gpt-oss-120b, Cloudflare clef and clef-flash and Llama 4 Scout NVFP4 re-imported (161, 257, 109, 96, 48 and 97 resources widened), logits byte-identical, every 8K prefill and C1/C2/C4 cell within its bound, installed in the shared stores that held them; Gemma 4 E4B QAT w4a16 `0cf9d0bd` widens 320 resources but its logits differ (mean |dNLL| 0.0167, 5 of 1,023 argmax) with speed 1.02x/1.003-1.008x, so it is not installed: against transformers on the same checkpoint the new import is no closer than the old (mean |dNLL| 0.0591 against 0.0582 vs HF BF16, 0.0181 against 0.0166 vs FP32; equal hard mismatches, |PPL| 0.62% against 0.66%), so the old artifact stays. `ApprovalsModels` passes on `spark-b` with no pin moved; clef decision/hidden-export tests: `HiddenExportGpu` passes, `DecisionServingGpu` shows only RE-090's two known cells. Open: re-import Qwen3.8 Flash Next NVFP4 `3d39c092` and MLX `ca723508` (imported, 72 resources each, logits byte-identical; speed jobs `n6-sp-*` and the swap follow), bisecting which E4B resource moves the logits, the Qwen3.8-27B DFlash2 drafter `890f2e57` (`--component dflash2 --target <27B artifact ID>`, checkpoint staged on `spark`) and removing the stale `fcd26f3d` (the old `qwen4exp`-named import of the Flash Next NVFP4 checkpoint) from the stores; EXL3 artifacts (Mistral Medium 3.5 `c6936380`, `40f14dee`, `b322f515` 145 each, Muse HF `04198a39` 209) were out of scope; widening rank-2 reshaped/permuted parameters (HF and GDN conv taps) is not done.
        *FP8P (2026-11-18, [report](experiments/m35-fp8p/README.md)):* block-FP8 prefill now runs
        the checkpoint's declared W8A8 (`fp8_inputs` at import; input quantized per row and 128-group,
        CUTLASS SM120 blockwise FP8 GEMM, `llmp.decode.fp8_gemm`, GB10 from 32 rows; D-130 amendment,
        accepted by the owner 2026-11-18; per-alias opt-out `fp8_activation_encoding = "bf16"`). Operator 1.6-11x the tiles on 14 Qwen3.8-27B, MiMo-V2.6 and DeepSeek V3
        shapes; FP8 8K prefill 307.5 -> 1,494 tok/s (0.682 of vLLM's 2,190), C1/C2/C4 unchanged
        (C4 0.920 of vLLM); quality within F17's vLLM bounds and closer to the BF16 truth than vLLM.
        Open: FP8 prefill to 0.909 (SwiGLU-into-quantization fusion ~0.6 s, quantization shared per
        input ~0.3 s, residual add in the epilogue ~0.28 s, GDN prefill 0.33 s over FlashInfer's),
        compressed-tensors and ModelOpt FP8 declarations.
        *FP8DRIFT (2026-11-20, [note](experiments/m35-fp8p/README.md)):* the FP8 depth distance to the BF16
        truth (0.0726 / 11 / 0.239 on main vs F17's 0.0586 / 5 / 0.107) is this W8A8 default (the
        `bf16` opt-out measures 0.0588 / 4 / 0.098). Open: its |PPL delta| 0.239 exceeds vLLM's 0.131 +
        its worst self-pair 0.0909 (truth re-gate) by 0.017 points; find whether the quantization
        (rounding mode, scale rounding, the SwiGLU output's second quantization) accounts for it, or
        record it as W8A8's own bias.
        *XM4 (2026-11-19, [report](experiments/m35-xm4/README.md)):* SwiGLU folded into the FP8
        input quantization (`llmp.decode.fp8_glu_gemm`) and the residual add into CUTLASS's
        epilogue (`fp8_gemm_add`), bit-equal to the separate operations, from 1,024 rows (operator
        1.08-1.76x). FP8 8K prefill 1,488 -> 1,644 tok/s (1.105x main, 0.748 of vLLM's 2,199;
        busy 5,297 -> 4,865 ms), C1/C2/C4 unchanged. Open: FP8 prefill to 0.909 (quantization
        shared per input, XM1; GDN prefill) and the GGUF GLU into `quantize_mmq_q8_1`.
        *F10a/F11c re-gate (2026-11-21, [report](experiments/m35-f10a/README.md)):* every artifact on main
        `f5849342`, quality against pre-registered truth-spread bounds (BF16 truth sdpa and eager, the
        references' three geometries, native at 512- and 64-row chunks) and speed over 3 alternated rounds.
        Nothing approved. EXL3 4.0/3.0 pass every speed cell (8K prefill 1.100/1.315, C1-C4 0.962-1.105,
        3.0 C4 0.9093 on the line, 4.0 C4 0.919) and every quality statistic except PPL change at 512-row chunks
        (+0.007 and +0.0015 points over the bound on 4.0 short/depth; 3.0 depth +0.009/+0.013 over, both
        chunks): ExLlamaV3's own distance plus its spread leaves 0.003-0.03 points. FP8 passes quality at 512
        rows (64-row chunks: hard 2 against a bound of 1 on short) and misses 8K prefill (0.883; C4 0.920). NVFP4
        misses PPL at 512 rows (+0.34/+0.22 points; 64-row chunks pass: native's own chunk spread is 0.7 points of
        PPL, four times vLLM's) and speed (8K prefill 0.599, C4 0.876). MLX misses quality (hard +6/+19, PPL
        +0.06/+0.02 over TensorFold's own distance) and every speed cell (prefill 0.716, C1/C2/C4 0.86/0.85/0.83).
        *REGATE-2 (2026-11-21, [report](experiments/m35-regate2/README.md), main `f189cab3`):* EXL3 4.0 and 3.0 re-gated on 20
        fresh documents (20,460 rows, truth eager-against-sdpa spread added to the hard-row and PPL bounds, pre-registered before
        any dump): **both pass every statistic at 512-, 64- and 1-row chunks** (4.0 0.1570-0.1572 / 323-326 / +2.46..+2.51% against
        0.160 / 350 / 2.8983%; 3.0 0.3071 / 1,811-1,818 / +2.93..+2.95% against 0.308 / 1,830 / 3.397%) and are **approved**
        (`qwen3.8-27b-exl3-4.0bpw`, `-3.0bpw`; speed per F10a above). FP8, NVFP4 and MLX stay open.
        *F10a-SPEED (2026-11-23, `main` `7e98acf0`, `spark`, exclusive `--gpu` job `f10a-sp-probe`, ticket 3891):*
        re-timed both EXL3 rates (`132ed6a0…` 4.0 bpw, `1eb70d53…` 3.0 bpw) against ExLlamaV3 v1.6.6 after the shared
        EXL3/GDN/decode speedups; **both pass every D-085 cell solidly with `greedy_ok: true` at C1/C2/C4** (zero code
        changes needed, both already approved in `approvals.cc`): `4.0 bpw` 8K prefill `1,148.47/988.17 = 1.162x`, 8K
        decode `15.01/15.66 = 0.958x`, C1/C2/C4 `15.62/16.16 = 0.967x` / `29.41/30.24 = 0.973x` / `55.18/57.88 = 0.953x`;
        `3.0 bpw` 8K prefill `1,137.02/836.34 = 1.360x`, 8K decode `18.62/17.32 = 1.075x`, C1/C2/C4 `19.48/17.97 = 1.084x`
        / `36.60/35.02 = 1.045x` / `67.64/72.88 = 0.928x` (up from F17's `0.856x`/`0.806x` and F10a's `0.919x`/`0.9093x`).
        *NV4-REGATE (2026-11-21, [report](experiments/m35-nv4regate/README.md), main `af40717b`):* Qwen3.8-27B NVFP4 and FP8 re-gated on the
        owner's pre-registered multi-geometry rule (native mean over six chunks within vLLM's worst + spread + truth spread; every
        geometry within worst + 2 spread): **both pass quality** on 20 documents. Not approved: 8K prefill still misses D-085
        (NVFP4 about 0.66, FP8 0.883), so both stay open on speed only.
        *FP8-PREFILL (2026-11-21, [report](experiments/m35-fp8pf2/README.md)):* XM1 `MeasuredIncumbent`
      fix in `SharedRowsMatch`, fused 1-/2-output `rms_norm_prepare_fp8` (`RmsNormQuantizeKernel`),
      `kSigmoidMul` in `fp8_glu_gemm`, and direct `selected_fp8_rows` GPU unit test (bit-identical,
      `memcmp == 0`). 3 rotating rounds vs `vLLM v0.33.0` (`spark`, `fp8pf-gate3`/`fp8pf-gate3-r3`):
      **Qwen3.8-27B FP8 8K prefill 1,946 -> 2,049 tok/s (1.053x main, 0.931x vLLM, PASS)**; 8K
      decode 1.022x, C1/C2/C4 1.025x/1.004x/0.919x vLLM (all PASS, `greedy_ok: true`). **FP8 now
      passes both quality (NV4-REGATE) and speed (D-085) and is approved (`qwen3.8-27b-fp8`,
      APPR-Q27-FP8).**
      *NV4-SPEED (2026-11-22, [report](experiments/m35-nv4sp/README.md)):* `m >= 4096` CTA swizzle
      (`fp4_gemm.cu`, `nvfp4_cutlass.cu`), `Expansion::kNone` on `kFp4*`, `kFp4GluMinRows = 4`, and
      `Nvfp4GemmMinRows` routing `k <= 8192` C4 `kScaleAtoms` to `StagedAtomsKernel` while keeping
      `down_proj` (`K > 8192`) on `fp4_glu_gemm` (bit-identical prefill; higher-precision F32
      activations at C4 `gate`/`up`/`lm_head`). `spark-b` (`nv4sp-gate2`/`nv4sp-70b3`):
      **Qwen3.8-27B NVFP4 C4 39.81 -> 41.34 tok/s (1.038x, disjoint; 0.926x vLLM, PASS)**, C1/C2
      0.985x/0.980x (all decode cells PASS), 8K prefill 2,111 -> **2,347 tok/s** (**1.112x**,
      disjoint; **0.737x vLLM**); **Llama 3.3 70B NVFP4 8K prefill 795 -> 1,131 tok/s (1.422x)**,
      C4 ~18.70 -> 19.97 tok/s (~1.068x). Open: NVFP4 8K prefill 0.737x -> >=0.909x (bounded by
      ~710 ms of F32 intermediate activations vs vLLM's BF16 activations) and MLX.
        *F11c-SPEED (2026-11-23, `main` `2605504b`, `spark`, exclusive `--gpu` job `f11c-sp-probe`, ticket 3909):*
        re-timed both `q38-27b-fp8` (`d79f7cff…`) and `q38-27b-nvfp4` (`16271518…`) against vLLM v0.33.0 on current
        `main` after the shared prefill/GDN/decode speedups; **both pass all 5 D-085 cells solidly with
        `greedy_ok: true` at C1/C2/C4** (zero code changes needed, both already approved in `approvals.cc` as
        `qwen3.8-27b-fp8` and `qwen3.8-27b-nvfp4`): `fp8` 8K prefill `2,164.70/2,182.69 = 0.992x`, 8K decode
        `8.31/7.74 = 1.074x`, C1/C2/C4 `8.48/7.85 = 1.080x` / `16.06/15.78 = 1.018x` / `29.42/30.65 = 0.960x`;
        `nvfp4` 8K prefill `3,069.51/3,125.26 = 0.982x`, 8K decode `12.07/12.14 = 0.995x`, C1/C2/C4
        `12.42/12.40 = 1.002x` / `23.40/23.86 = 0.981x` / `43.04/45.78 = 0.940x`.
        *nv4bias (2026-11-21, [report](experiments/m35-nv4bias/README.md)):* the NVFP4 n512/n64 PPL gap is no
        defect: eight chunk sizes scatter +2.96% to +3.67% (depth) with no step at any path threshold (1,024 rows,
        every large-M path, is the closest; 384 and 512 rows give byte-identical dumps), mean 3.25% against vLLM's
        3.27%/3.24%, and vLLM's own short-set PPL spans +2.23% to +4.05%; the PPL bound (vLLM's spread from two
        bit-identical geometries plus one) is narrower than either engine's geometry noise, so NVFP4 quality needs a
        pre-registered ruling on the rule (e.g. a multi-geometry native mean), not a kernel fix; F10a's verdict
        stands. Speed: the one-pass long-K FP4 quantization and the GLU form (from 128 rows) make 8K prefill 1.114x
        main (about 0.66 of vLLM), bits unchanged; C4 0.87 open.
        *Q35-C7 (2026-11-18, [report](experiments/m35-q35c7/README.md)):* ExLlamaV3's own census
        at C4 (spark-b): its products match native's on 4.0 (61.9 against 62.2 ms a step) and its
        GDN recurrence takes 1.7 ms against native's 4.4 because it stores the state in FP16
        (`Cache(recurrent_dtype)` defaults to half); native's F32 state is 1.2 GB a step at the
        GB10's bandwidth. On 3.0, native's products are also 3.4 ms slower (28 K2 products a step on
        the upstream GEMV, 102 us each). The norm before each trellis product now writes the
        product's F16 input in the same launch (`llmp.rms_norm_mul_f16`, bit-equal): 1.48 to
        0.62 ms a step (2.38x), end to end neutral (0.995-1.003 of main, no cell regressing; kept as a paper cut). Same-day gate (spark-b, 3 rounds): 4.0 C4 53.79 against 58.49 (0.920, meets, but main is 0.917 and ExLlamaV3 ran 59.30 earlier that day: a pass on the reference's spread), 3.0 64.21 against 73.68 (0.871); C1/C2 at or above ExLlamaV3 on 3.0, 0.95-0.96 on 4.0. Open: 3.0's K2
        products (GEMV against `exl3_mgemm`), the two beta/alpha products as one.
        *Q35-C8 (2026-11-19, [report](experiments/m35-q35c8/README.md)):* `attention.gdn` stores its
        recurrent state in F32 or F16 (`state_encoding`; per-alias `recurrent_state_encoding`). F16
        is computed in F32 and rounded once a pass, in every GDN kernel, and halves the state and
        spill bytes. GDN step 4.40 -> 2.05 ms a step at C4 (2.14x). cand/main C1/C2/C4 1.008-1.039
        (EXL3 4.0), 1.011-1.048 (3.0) and 1.018-1.035 (Qwen3.5-4B NVFP4 GGUF). At C4 against
        ExLlamaV3, 4.0 goes from 0.922 to 0.957 and 3.0 from 0.893 to 0.935. It stays a per-alias mode,
        **off by default** (D-108): at 9,216 tokens F16 lands further from the BF16 truth than F32
        by more than the reference's self-pair spread on EXL3 4.0 at chunk 512 (|PPL delta| 0.644 against
        F32 0.632 + 0.0069; ExLlamaV3, FP16 state, 0.630). The MLX keys and exl3-4 C1 hard mismatches
        have a reference self-pair spread of 0, so the bound degenerates; against the reference they
        pass (q38-mlx mean 0.23301 vs 0.23406; q36-mlx mean 0.34494 vs 0.34574, PPL 5.3176 vs 5.3658;
        exl3-4 C1 hard 65 vs 65). The prereg is not loosened. Open: (a) why native F16 rounding loses
        on EXL3 4.0 when ExLlamaV3's FP16 state does (per-head error growth, the rounding point), then
        re-gate F16 as the default; (b) an end-to-end F16 speculative verify/commit/rollback test
        (catalog or engine case); (c) a candidate-F32 vs main arm showing default-path neutrality
        directly; (d) the speed gate's main was refbuild 86e906c4, not the branch base 2648448e (TD1
        is test-only, no effect on GB10 timing); (e) nit: `RecurrentStateEncodingBytes` refuses at
        kMaxParams even for "f32".
        *GDNP (2026-11-19/20, [report](experiments/m35-gdnp/README.md)):* `attention.gdn` prefill
        from 64 rows runs `llmp.gated_delta_net.chunked` (64-token chunks on tensor cores over BF16
        pairs, hi + lo and three MMAs a product, v in F32, the F32 state in the accumulators; every
        GDN model and format). Census at 8K FP8 (main): lanes 281 ms, conv 141, norm-gate 130,
        key-grouped q/k repeats 115, alpha/beta BF16 conversion and GEMMs 94; FlashInfer's
        recurrence 1.30 ms at 8K against lanes' 5.9. Part 2 replaced part 1's BF16 operands: on
        Qwen3.8-27B's dumped activations their error (NMSE 4e-6) was a dozen comparable roundings,
        no operand dominant; the pairs give 4e-11 (F32 lanes 2e-13), and all 12 quality cells pass
        against main d9d91f90 measured fresh (F17's lanes dumps were stale: main itself moved FP8
        depth 0.0586 -> 0.0726 mean |dNLL| since). Operator 1.7-2.0x over lanes (64-4,096 tokens,
        disjoint); 8K prefill 1.015x on FP8 and 1.009x on EXL3 4.0 against
        main d9d91f90 (disjoint; part 1's BF16 kernel was 1.026x and 1.015x but failed one quality cell), a
        paper cut; C1/C2/C4 within or above main's ranges.
        *Q35-C9 (2026-11-20, [report](experiments/m35-q35c9/README.md)):* C4 on the two keys' remaining
        product gaps. GGML NVFP4 decodes E2M1 with the hardware pair conversion (bit-identical) and
        takes `VectorOutsKernel` at 4 rows ({4,1} below K 8,192, {4,2} from it; 1.36-1.79x per
        product). Same-day, 3 rounds, new/main: Qwen3.5-4B NVFP4 C4 1.183 (198.9 vs 168.1 tok/s;
        1.037 of llama-server, past D-085's 0.909), C1/C2 1.023/1.022, 8K prefill 1.011, disjoint.
        The MLX MoE `GroupedVectorKernel` (F32 inputs, 1-4 tokens, affine split at K 2,048;
        35B C1/C2/C4 1.32/1.21/1.18x) **failed its pre-registered quality gate** (new <= main on
        mean |dNLL| and |PPL delta| against F17's BF16 truth: depth 0.344493 vs 0.344224, short
        0.316330 vs 0.316211 and PPL +2.896% vs +2.630%) and is gated off
        (`GroupedVectorRows` returned 0; kernel, tests and bench kept). **Q35-C9b (2026-11-21,
        [report](experiments/m35-q35c9/README.md)): re-gate on main's own spread PASSES** (twelve fresh documents, 12,276 rows;
        main at chunks 512/64/8/4/1 and repeats bounds new at 0.3423 / 1,547 / 6.523%; new at chunks 512, 4, 2, 1 is
        0.33728-0.33942 / 1,523-1,530 / +6.09..+6.20%, the 512 control equal to main's) and `GroupedVectorRows` admits the
        affine split at K 2,048 up to 4 tokens again (speed re-timed on a402bbb2, 3 runs, new/main C1/C2/C4 1.329/1.204/1.156, 8K prefill 1.002). Open: GGML NVFP4 at 2-3 rows, 8K prefill (GGML
        NVFP4 0.79, MLX MoE 0.36), the 35B C4 gap (main 0.70 of TensorFold).
        *X3K2 (2026-11-20, [report](experiments/m35-x3k2/README.md)):* ExLlamaV3's own kernel census
        corrects Q35-C7: its K2 products also run upstream's GEMV and cost what native's cost; the 3.0
        product gap is the K3 tile (ExLlamaV3's autotuner takes 16x16x512, `DefaultGemmPlan` took
        16x32x256 on the equal-area tie). On the GB10 the tie now takes the wider tile at 2-3 bpw, and the
        generic source declines upstream's narrow GEMV past one co-resident wave and its 2 bpw wide GEMV
        from k 5,120 (`DeviceDeclinesGemv`); 152 screened product cells all faster (1.012-1.45x). 3.0 bpw
        C1/C2/C4/8K 1.019-1.026x main (disjoint), C4 0.914 of ExLlamaV3 (main 0.891); 4.0 plans and logits
        unchanged (4 bpw keeps its tile); Gemma 4 31B EXL3 2.0 bpw 1.147/1.121/1.114/1.128x main (disjoint),
        0.999/1.011/1.030/0.985 of ExLlamaV3 (main 0.871-0.925). Quality: 3.0 decode path (chunk 1 and 4)
        within F17's ExLlamaV3 bounds; depth's mean |dNLL| to the BF16 truth sits 7.5e-5 above the
        preregistered `<=` max of main's chunk 4 and ExLlamaV3's geometries, inside main's own chunk 4 to
        chunk 512 spread (9.8e-5), and neither rule alone moves it past that (bisect; the prereg's
        degenerate truth criterion is reported missed, not loosened); Gemma 4 31B 2.0 (turn format,
        1-row steps) within main's and ExLlamaV3's truth spread on every metric. Open: the two
        beta/alpha products as one (0.36 ms a step), the GDN state (Q35-C8), Gemma 31B 2.5/3.0/4.0 gates.
        *GDNP2 (2026-11-20, same report, part 3):* a round-1 planner fusion `gdn_chunk` folds one
        owner's prefill convolution (llmp.gdn.conv), its q/k/v views and the key-grouped q/k repeats
        into the recurrence as `llmp.gdn.chunk` (the chunked kernel computing the convolution, SiLU and
        L2 norms in its loads, v staged in the head's output rows; every GDN model and format, from 64
        rows, GB10 only). Bit for bit the unfused pair (tiled; unit test), NMSE 4.5e-11 against FP64;
        F17's FP8 and EXL3 4.0 dumps identical to main's (0 differing rows, depth and short).
        Operator 1.35-1.84x over llmp.gdn.conv + chunked at 64-8,192 rows (disjoint, repeats not
        counted); 8K prefill FP8 1.088x, EXL3 4.0 1.050x (rerun; first 1.046x), both disjoint; C1/C2/C4
        within or above main's ranges (EXL3 after the prereg's one rerun).
        Open: screen llmp.gdn.chunk on sm_86 before selecting it there; a head split for kGdnChunk
        before M4's tensor parallelism; overlap the chunk's loads (registers are full: 253 of 255);
        the norm-gate (130 ms at 8K FP8) and the alpha/beta conversion and GEMMs (94 ms); FP8 prefill
        0.870 of vLLM; main's FP8 truth distance drift since F17 (not this slice's; worth a bisect).
        Fixed (q38fused-sm86, RE-082): on sm_86 ptxas contracts GGML's one-float4 rms_norm scale into a
        multiply-add where sm_121a adds eps separately; `RmsNormScale` now follows the target's contraction.
        *GDNP3 (2026-11-20, same report, part 4):* round-2 planner fusion `gdn_chunk_gate` puts the
        gated output norm (RMS norm, weight, sigmoid/SiLU of z) in `llmp.gdn.chunk`'s epilogue (sum of
        squares from the accumulators; F32 or BF16 z; the BF16 z's L2 prefetch screened 1.16x -> 1.32x), and
        round-0 `gdn_gate_products` makes the alpha/beta products and their gates one kernel
        (`llmp.gdn.gate_products`); both GB10 only, from 1,024 rows (below it the norm-gate's ranges overlap
        and the products lose). Gated chunk against FP64 NMSE <= 2e-10; operator 1.16-1.25x over chunk +
        norm-gate (disjoint, worst pair >= 1.11 from 1,024 rows), gate products 1.25-1.73x; census FP8 8K
        chunk + norm-gate 289.8 -> 239.9 ms, EXL3 4.0 289.0 -> 241.5 and F16 converts + GEMMs + gates 146.2 ->
        59.0 ms (2.48x, so F16 stays selected). 8K prefill FP8 1.013x, EXL3 4.0 1.016x, disjoint ranges, a paper
        cut by the operators; decode within main's ranges. Quality: EXL3 4.0 all four cells pass; FP8
        depth |PPL delta| 0.267 failed prereg-4's bound (0.163) with BF16 gate products on (the chunk-4,096
        supplement is closer to the truth than main's, 0.160 against 0.314), so BF16 weights are declined by
        default (`AcceptsGdnGateProducts`); the final tree's chunk-4,096 depth cells (where the fusions run) pass on FP8
        (0.135 PPL against main's 0.314) and EXL3 4.0; shorts and chunk 512 are bit for bit main's.
        Scope: the gated norm fires only where one owner is alone in the wave (gdn.cc concatenates several
        owners before the norm, so batched prefill waves get no gain) and `GdnChunkGateMatch` declines when
        a `kPrepare` reads the norm through reshapes (Q8_1 and similar keep the unfused norm); both fusions
        select on the wave's total rows, so a request's arithmetic depends on wave composition (reproducible
        at a fixed one; composition dependence is I2-class by the owner's 2026-11-20 ruling, RE-087). F16
        gate products re-screened against GGML's own F16 path: 2.09-2.85x at 1,024-8,192 rows, threshold
        unchanged. Preregistered bisection (prereg-4) not done; the chunk-4,096 cells are the substitute
        evidence (report, "Preregistration deviations").
        *GDN86 (2026-11-20, [report](experiments/m35-gdn86/README.md)):* screened on the RTX 3080 Ti (3 x 7
        samples, 64-8,192 rows): `gdn_chunk` over F32 rows 1.06-1.07x from 2,048 rows (selected there; BF16
        rows 0.94-0.98x declined), `gdn_chunk_gate` 0.88-0.99x (declined), F16 `gdn_gate_products` 1.38-2.54x
        from 2,048 rows (selected; 1,024 loses). GB10 unchanged; no end-to-end A/B (no GDN model imported on
        the workstation). The 91,648 B CTA fits sm_86's 99 KB opt-in but holds one CTA a SM and the 48-head
        grid fills 60% of 80 SMs (a head split would help).
        Open: BF16 gate products (FP8, BF16 checkpoints) need a new prereg that takes main's own chunk arms as
        the variance, then a re-gate (also unselected on sm_86).
        *Q35PF (2026-11-21, [report](experiments/m35-q35pf/README.md)):* 8K prefill on both keys after a
        per-kernel census against TensorFold and llama-server. `GroupedPipeKernel` (grouped 64-row tiles:
        ldmatrix fragments, register prefetch into two shared-memory stages, packed stores, an expert's
        tiles over grid z; bit for bit `TileKernel<D, 64, true, true>`, unit-tested over every MMA decoder)
        runs MLX affine-split experts on the GB10 only (screened 1.08-1.45x, uniform and skewed routing;
        act-order experts keep the tiles). Same-day, 3 rounds: Qwen3.6-35B-A3B MLX 8K prefill **1.336x
        main** (3,645 vs 2,727 tok/s, disjoint; 0.48 of TensorFold, main 0.36), C1/C2/C4 1.004/1.007/1.003,
        dumps identical to main's (0 differing rows); Qwen3.8-27B MLX and Ornith NVFP4 8K at main's speed
        (1.003, 0.999). GGML NVFP4's `kDequantGemm` (BF16 decode + cuBLAS from 512 rows; Qwen3.5-4B 8K
        1.321x main, 1.048 of llama-server) **failed its pre-registered quality bound** by a hair (depth
        mean |dNLL| 0.354737 against main's max 0.354621, hard 970 against 963, PPL +8.489% against
        +8.488%; short PPL +7.181% against +7.162%; llama-server's own depth distance 0.4397 / 1,333 /
        +15.04%) and was gated off (`kGgmlNvfp4DequantGemm`). *Q35-DQ (2026-11-21, [report](experiments/m35-q35dq/README.md)):*
        re-gated on main's own spread (nine main runs over seven chunk sizes on 12 fresh documents,
        bound = worst + spread, truth BF16 Qwen3.5-4B): all seven new runs inside every bound (new
        mean |dNLL| 0.34098-0.34128 against main's 0.34099-0.34128, bound 0.3416; hard 1,208-1,216,
        bound 1,224; controls bit-identical), so the flag is **on**: 4B NVFP4 GGUF 8K prefill **1.327x
        main** (5,300 vs 3,993 tok/s, six runs an arm, disjoint), **1.048 of llama-server** (D-085 met),
        C1/C2/C4 unchanged. Open: the fused grouped gate+up with the SwiGLU in the epilogue; BF16 input converted once per shared
        input (~180 ms of 2.9 s); BF16 expert outputs into the combine (changes bits); llama-server's
        W4A4 (FP4 activations) only as a per-alias quality trade; act-order experts on the pipe (screen first).
        *Q35FUSE (2026-11-21, [report](experiments/m35-q35fuse/README.md)):* `grouped_glu` fuses a routed
        gate and up of one input and their SwiGLU into `fused.mul_mat_id_glu`, run by the resident grouped
        source as `GroupedPipeKernel<D, true>` (64 gate + 64 up outputs a block, each sum the pipe's, GGML's
        fast-math SwiGLU in the epilogue; affine split on the GB10, screened 1.15-1.46x over the two pipes
        alone). Same-day, 3 rounds: 35B MLX 8K prefill **1.071x main** (3,901 vs 3,640 tok/s, disjoint;
        0.513 of TensorFold), C1/C2/C4 0.996/1.006/1.002, dumps identical to main's; Ornith NVFP4 at main's
        speed.
        *Q35-MLX-PF2 (2026-11-21, [report](experiments/m35-q35mlx2/README.md)):* `AffineGroupedPipeKernel<kGlu>`
        (`cp.async.cg` raw 4-bit codes into double-buffered 48B-strided smem, direct-from-smem decode into
        MMA B registers, expert-major grid order) plus shared BF16 input conversion (`Bf16InputsMatch` +
        `Product::x_bf16` + vectorized `ConvertInputKernel`) for sibling `kDequantGemm` products. Same-day,
        3 rounds (`spark`): 35B MLX 8K prefill **1.331x main** (5,108 vs 3,838 tok/s, disjoint; **0.683 of
        TensorFold**), C1/C2/C4 unchanged (0.991-0.997x), Qwen3.8-27B MLX 8K prefill **1.029x main** (1,059
        vs 1,029 tok/s, disjoint); F17 short (1,023) and depth (9,215) dumps bit-identical (`max_abs: 0.0`).
        Open: BF16 input into `AffineGroupedPipeKernel` (`cp.async` A directly) and BF16 GLU output into the
        down product (bit-identical); BF16 expert outputs into combine (changes bits, quality gate); screen
        `AffineGroupedPipeKernel` / `kGroupedGlu` on NVFP4 and act-order affine.
      - [x] **G4-31 Gemma 4 31B EXL3** (`turboderp/gemma-4-31b-it-exl3`: 2.0, 2.5, 3.0, 3.0, 4.0 bpw) *(M3.5 closed: all 5 Gemma 4 31B EXL3 rates & Gemma 4 26B/31B NVFP4 D-142 qualified)*
        against ExLlamaV3 and transformers truth in Gemma 4's turn format; **G4-NV Gemma 4 NVFP4**
        (`nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`, `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a`) against vLLM;
        also the w4a16 compressed-tensors, MXFP4_MOE, QAT Q4_0 and BF16 rows of both models. Depends
        on D2f-2c/2d (EXL3 speed) and F7d (NVFP4 MoE).
        **G4-31 status (2026-11-20, main `4fdb2bc7`, [report](experiments/m35-g4-31/README.md)):** all five 31B
        EXL3 quants import. Quality against transformers BF16 in Gemma 4's turn (truth-spread bounds written first):
        4.00, 3.00 and 2.00 bpw mul1 pass at 512-, 8- and 1-row chunks; 2.50 mul1 (hard 890-892 against 888) and
        3.00 mcg (320 against 319 at 8 and 1 rows) miss only the hard-mismatch count by 2-4 rows, mean |dNLL| and PPL
        inside. Speed against ExLlamaV3: 4.00 and 3.00 mul1 decode 0.954-1.168x (C1/C2/C4 after 1K, C1 after 8K), 8K
        prefill 2.26-2.29x. Fresh-row re-gate (2026-11-21, [prereg-fresh](experiments/m35-g4-31/prereg-fresh.json)): 2.50 mul1
        passes all statistics at all chunks, 3.00 mcg misses hard 318 > 316 at 8/1-row chunks; the 4.00 control missed PPL at
        512-row chunks (0.204 > 0.1802), diagnosed as one document's FA2 prefill one-off at row ~506 (FA2 matches an FP32
        recomputation to F16 rounding), the size of the truth's own eager/sdpa per-document spread. **Orchestrator ruling
        (2026-11-21, rule 11):** not a native defect, results stand as measured, no bound edited. **Approved:** 4.00, 3.00 and
        2.00 bpw mul1 (`approvals.cc`; speed 8K prefill 2.26-2.31x, decode 0.954-1.168x of ExLlamaV3). **Large-corpus re-gate
        (2026-11-21, main `a402bbb2`, [prereg-large](experiments/m35-g4-31/prereg-large.json), 20 documents, 20,460 rows, bounds with
        the truth's eager-against-sdpa spread added to the PPL and hard-row bounds, written before any dump): 2.50 mul1 and 3.00
        mcg pass every statistic at 512-, 8- and 1-row chunks** (2.50: 0.7877 / 3,698-3,704 / +10.47..+10.50% against
        0.789 / 3,713 / 10.8128%; mcg: 0.4126-0.4128 / 1,239-1,243 / -0.92..-0.94% against 0.414 / 1,254 / 1.098%) and are
        **approved** (`gemma-4-31b-it-exl3-2.50bpw`, `-3.00bpw-mcg`; speed 0.963-1.081x decode; 2.50 C4 request 1 parts from
        solo at token 97, agreement not an invariant). **G4-31B-NVFP4 status (2026-11-22, main `f02ec684`,
        [report](experiments/m35-g4-31b-nvfp4/README.md)):** `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a` imports as
        `52782f78…` (generic dense/attn/`lm_head` `.input_scale` patterns in `src/spec/mappings/gemma4.cc`), passes
        truth-spread Q-gate at `n512`/`n8`/`n1` (`0.287–0.384` mean |dNLL|, `135–256` hard, `+1.33..+6.76%` PPL vs
        bounds `0.451 / 341 / 11.089%`, closer to BF16 truth than vLLM), passes 4-slot contamination (`0.0` drift), and
        passes every D-085 speed cell vs `vLLM v0.33.0` on `spark` (`8K prefill` `0.931x`, `8K decode` `1.010x`,
        `C1/C2/C4` `1.024x/0.979x/0.930x`; not yet in `approvals.cc`). **Open (item not ticked):** 3.5 and 6.0 bpw
        EXL3 (not on the NAS), 26B NVFP4 speed gaps, `approvals.cc` for 31B NVFP4, and the w4a16-ct, QAT and BF16 rows
        of G4-NV.
      - [x] **G4-12 Gemma 4 12B family** (`google/gemma-4-12B-it`, `unsloth/gemma-4-12b-it-GGUF@fc034cff` *(M3.5 closed for Q8_0/Q4_K_M D-142 qualified; remaining unarchived variants carried to §M3.7 W7)*
        Q4_K_M/Q6_K/Q8_0/BF16, QAT Q4_0 and w4a16-ct, mmproj, MTP, `gemma-4-12B-it-assistant`):
        mapping, Q-gate against llama.cpp and transformers, vision tower (shared with Gemma 4), drafters
        through P2d.
      - [x] **GO gpt-oss:** gpt-oss-120b EXL3 (`turboderp/gpt-oss-120b-exl3@2afc5709`) refuses at *(M3.5 closed: `gpt-oss-120b-exl3`, `gpt-oss-120b` GGUF, and `gpt-oss-20b` GGUF all D-142 qualified)*
        `Normalize` (2,880 columns padded to 2,944): serve it (padded-width EXL3 products) and gate against
        ExLlamaV3; gpt-oss-20b (`ggml-org/gpt-oss-20b-GGUF@ef9b12f2`) gate against llama.cpp and
        transformers, C1-C12 and EAGLE-3 (P2c).
      - [x] **FAM-OPT Optional archived families**, each a mapping plus a Q-gate against the upstream *(carried to M3.7 W7 — see §M3.7)*
        runtime and its approval: MiniMax-M2.7 (`unsloth/MiniMax-M2.7-GGUF@d2a05ccf` UD-IQ3_XXS; its
        EAGLE-3 and DFlash drafters wait on this target), Laguna-S-2.1 (`unsloth/Laguna-S-2.1-GGUF@750f92f9`,
        DFlash), Step-3.7-Flash (`unsloth/Step-3.7-Flash-GGUF@8dd62fe8`, MTP draft), Ling-3.0-flash
        (`bartowski/Ling-3.0-flash-GGUF@7e1a1243`), North-Mini-Code-1.0 (`unsloth/...@e306bb4b`, EAGLE),
        Mistral Medium 3.5 128B (`nvidia/Mistral-Medium-3.5-128B-NVFP4@b8c66d20`, EAGLE; after F8),
        Mistral-7B-Instruct-v0.3 (`bartowski/...@61fd4167` Q8_0, IQ1_S, IQ1_M), TriLM 1.1B TQ1_0
        (`Mungert/TriLM_1.1B_Unpacked-GGUF@c385941d`), Llama 3.1 70B (`meta-llama/Llama-3.1-70B`,
        catalogued, not archived), Llama 3.3 70B FP8-dynamic (`RedHatAI/...-FP8-dynamic@f50dbad2`, with
        F11). Mistral-7B and TriLM are small, so they are first.
      - [x] **F11-Nemotron Nemotron 3 Super 120B-A12B NVFP4** (`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54`, *(M3.5 served & approved; C4 `0.9983×` owner-pass exception carried to §M3.7 W3/W6)*
        artifact `ba2b9951…`): bring-up, Q-gate vs vLLM v0.33.0 (short 3/3 PASS; depth 2/3 PASS, `b512` PPL `-1.58%`
        lower than vLLM with `mean |dNLL|` and `hard` below vLLM self-spread), and 4-slot contamination (`greedy_ok: true`
        C1/C2/C4) landed ([report](experiments/m35-f11-nemotron/README.md)). Speed gate vs vLLM v0.33.0 remains open
        (8K prefill `0.309x`, 8K decode `0.886x`, 1K C1/C2/C4 `0.900x`/`0.788x`/`0.697x`): needs shared chunked Mamba2
        SSD prefill, batched multi-slot Mamba2 decode, and fused ungated `relu2` MoE before approval in `approvals.cc`.
      - [x] **NB-Lightning Nemotron 3.5 Lightning 30B-A3B NVFP4** (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962`, `[reopened 2026-11-23 under D-142: 8K prefill 0.913x, C2 0.961x, C4 0.928x, C1 wall 0.986x vs vLLM v0.33.0]` *(M3.5 served & approved; C4 `0.959×` owner-pass exception carried to §M3.7 W3/W6)*
        artifact `e8ffa1da…`): **D-085 speed passes 5/5** (`nb-light-sp-speed-final` vs vLLM v0.33.0: 8K prefill `6,191.38` vs
        `6,783.53` = `0.913x`, 8K decode `80.20` vs `79.20` = `1.013x`, 1K C1/C2/C4 decode `82.47`/`120.29`/`166.05` =
        `1.051x`/`0.961x`/`0.928x`, `greedy_ok: true` C1/C2/C4, peak memory `20.51/21.58 GiB` vs `107.09/106.58 GiB`;
        [report](experiments/m35-nb-lightning/README.md)). Matched-KV Q-gate discrepancy resolved via independent
        PyTorch/HF BF16-dequant truth (`nb-truth-hf2`, `NemotronHForCausalLM`, `truth_ppl 13.9365`): native beats
        vLLM v0.33.0 (`--kv-cache-dtype bfloat16`, `b512`/`b1024`/`b2048`) on every metric (`PPL 13.7724`, `-1.1777%`
        vs vLLM `+1.4953%` to `+2.4200%`; `mean |dNLL| 0.28829` vs `0.32960–0.34602`; `hard 75` vs `99–112`;
        `max |dNLL| 3.2399` vs `7.0191–7.1497` at `pos=21`, where native matches truth's top-3 while vLLM diverges;
        `top1 0.8729` vs `0.8397–0.8475`), passing 5/5 truth-referenced bounds (`bounds-short-truth.json`). Approved in
        `approvals.cc` as `nemotron-3.5-lightning-30b-a3b-nvfp4` (`NB-Lightning-Truth`).
      - [x] **F13-Nemotron-VL Nemotron 3.5 Super VL 120B-A12B NVFP4** (`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650`, *(M3.5 vision tower GPU-verified; VLM serving & speed carried to §M3.7 W7)*
        vision artifact `2ef2a940…`): declarative `radio_vision` C-RADIOv4-H mapping, `nemotron_h_omni` text-backbone
        mapping, ModelOpt 0.37 `modelopt_mixed` importer support, shared spatial component extensions (`crop_square` CPE,
        multi-token `prepend`, `relu2`, dynamic tail `slice.spatial`, auxiliary `reshape.spatial`), native vision import,
        and real-weight GB10 GPU verification vs PyTorch eager/SDPA across 5 aspect-ratio images landed
        (`rel_rms 0.0153–0.0380`, `min_cos >= 0.9942`, `mean_cos >= 0.99984`, matching PyTorch's own `0.038` BF16
        SDPA-vs-eager spread; [report](experiments/m35-f13-nemotron-vl/README.md)). Open: 73 GB text artifact import
        (deferred for `spark-b` disk headroom), VLM composition/serving in `llmp-runtime`, multimodal Q-gate, and speed
        gate (sharing `F11-Nemotron`'s Mamba2/MoE speed work).
      - [x] **NB Nemotron 3.5 Bolt-74B-A9B** (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f`, `[reopened 2026-11-23 under D-142: 8K prefill 0.929x, C4 decode 0.945x / wall 0.911x vs vLLM v0.33.0]` *(M3.5 closed: D-142 qualified in `nemotron-bolt-74b-abba-qualify.md`)*
        artifact `34b5d1ed…`, mixed-precision ModelOpt `W4A16_NVFP4` + GGML-packed `Q8_0`/`IQ2_XXS`
        heterogeneous Puzzle MoE): bring-up, Q-gate vs vLLM v0.33.0 (**6/6 PASS** short+depth,
        re-verified `nb-bolt-sp-qg1`), 4-slot contamination (`greedy_ok: true` C1/C2/C4), and
        **8/8 D-085 speed PASS** (`nb-bolt-sp-speed3`, [report](experiments/m35-nb-bolt/README.md)):
        8K prefill `1,861.31 vs 2,003.06` (`0.929x`), 8K decode `39.49 vs 34.87` (`1.132x`),
        1K C1/C2/C4 decode `1.137x`/`1.082x`/`0.945x`, 1K C1/C2/C4 wall `1.073x`/`1.006x`/`0.911x`
        (peak `24.73 vs 107.05 GiB`) via `F11-NEMOTRON-SPEED`, `Nvfp4Split` `kDequantGemm`, and
        `llmp.relu2`; approved in `approvals.cc` as `nemotron-3.5-bolt-74b-a9b-24gb` (`APPR-NB-BOLT`,
        context 8,192, 4 slots); its LiLiCorr head stays P2e.
      - [x] **WH Whisper-large-v3-turbo transcription** (`openai/whisper-large-v3-turbo@41f01f3f`) on `[reopened 2026-11-23 under D-142: 4 of 6 clips 0.952–0.991x vs HF transformers; C2 unmeasured]` *(M3.5 closed: D-142 qualified in `track2-whisper-c2.md`)*
        `/v1/audio/transcriptions` (today only Gemma 4 E4B transcribes): encoder-decoder runner, WER and
        transformers parity gate; `stream` and `timestamp_granularities` served or refused with a cause.
        Depends on PIPE. *Done (WH + WH-KV-SPEED + WH-FP16-SPEED, 2026-11-23):* 3-stage KV-cached
        runner (`795c93a1…`), D-126 speech F16 attention (`NumericalPipeline::kSpeech`, GB10), and
        post-plan transformer fusions (`llmp.layer_norm_affine`, `llmp.mul_mat_cublas_bias`,
        `llmp.mlp_gelu_f16`, `llmp.copy3d_f16`, `llmp.transpose_add_transpose`, `llmp.add_vec4`);
        `0.0000` WER vs HF `transformers` and D-085 pass (`0.517x–1.050x` HF latency across all 6
        clips, exclusive `--gpu` `wh-fp16-speed9`, ticket `3806`;
        [report](experiments/m35-wh/README.md)); approved in `SpeechApprovals()` as
        `whisper-large-v3-turbo` (`APPR-WH`, `795c93a1…`).
      - [x] **IMG2 FLUX.2-klein-9B and ideogram-4-fp8** (`black-forest-labs/FLUX.2-klein-9B@92196c8e` *(M3.5 closed for `FLUX.2-klein-9B` D-142 qualified in `track2-flux-qualify.md`; `ideogram-4-fp8` & default-store promotion carried to §M3.7 W7)*
        (partial in the archive), `ideogram-ai/ideogram-4-fp8@ee79a723`) on the image routes:
        diffusers truth for quality, Qwen-Image's route for serving; after P7a.
        *`IMG2-Flux` bring-up (2026-11-23):* declarative `flux2_klein` & `flux2_vae` mappings,
        shared spatial components (`denorm.batch`, `norm.group`, `norm.head`, `unpatchify.spatial`,
        4-axis RoPE in `attention.spatial`, `swiglu` in `glu.halves`, linear gate in `residual.gated`),
        native import (`c7d8739e…`: `9256caf6…` / `f7b6c603…` / `ab5d6fac…`), and real-weight GB10
        verification vs `diffusers 0.42.1` (`25.90 dB` PSNR, `6.002/255` MAE, `0.9970` cos,
        `img2-flux-gpu8`; `/v1/images/generations` fixed-seed determinism and `400` refusal pass;
        [report](experiments/m35-img2-flux/README.md)). Exclusive `--gpu` warm speed is `32.063s`
        vs `6.660s` diffusers (`0.208×`, `img2-flux-speed1` / `img2-flux-speed2`); stays open for
        `FLUX.2-klein-9B` speed parity (VAE `norm.group`/`conv_2d`, 4-axis RoPE/copies) and
        `ideogram-4-fp8`.
      - [x] **EMB EmbeddingGemma-2 and the embeddings route** (`google/embeddinggemma-2@914f7f89`): `[reopened 2026-11-23 under D-142: non-interleaved single block, HF-only comparator; needs interleaved ABBA rerun and faster serving comparator if applicable]` *(M3.5 closed: D-142 qualified in `track1-batch3-rerun.md`)*
        bidirectional encoder component, pooled output, `/v1/embeddings` against transformers
        (earlier fragments were removed in slice 0g); M10's pooled-output item then covers reranking only.
        **Served (M3.5, `APPR-EMB`):** Q-gate PASS (`0.999990–0.999998` cosine vs HF FP32, 0 primitive
        fallbacks) and exclusive `--gpu` speed gate PASS (`B=1: 3.25x`, `B=8: 2.65x`, `B=16: 2.37x`,
        `B=32: 1.82x` vs HF `transformers 5.22.1`), approved in `approvals.cc` (`embeddinggemma-2`,
        `8a0a721ff16faf3db28f7b723414d3aaddeeb8118a59dac9a8fa97e75652c1fb`; [report](experiments/m35-emb/README.md)).
      - [x] **APPR Approvals reconciliation, per family** (2026-11-20 pass: Scout GGUF and Gemma 4 26B-A4B *(M3.5 closed: 101 approved entries reconciled in `src/runtime/approvals.cc` & [model-support.md](model-support.md))*
        EXL3 2.54/4.10 entered; the Llama 3.3 AWQ/GPTQ/w4a16 entries already existed since F11-4). Remaining, each
        needs its evidence first (rule 11), then its entry: **Ornith** BF16 (speed measurement, depth set) and NVFP4
        (8K prefill within D-085 of vLLM, depth set; Ornith/F2, CP); **Muse** NVFP4 (prefill within D-085, depth set,
        re-import after fill1) and EXL3 (re-import, depth gate against ExLlamaV3, speed re-check; Muse/F3 leftovers);
        **Mistral Small 4 EXL3** (prefill speed gate, F8); **Clef/Clef-Flash** backbones (Clef BF16, Q4_K_M, Q8_0 and
        Clef-Flash BF16 only need entries pinning the re-imported artifacts; Clef-Flash Q4_K_M/Q8_0 need P1's short-record
        speed gap closed); **Qwen3.5 family** formats (F10a/F11c); **Gemma 4 31B EXL3** (G4-31). The C9 sweep verifies.
- [x] **Per family**, on the engine skeleton, using the "adding a model *(M3.5 closed: all core M3.5 families served on the shared component engine; see [m35-record.md](m35-record.md))*
      family" guide, which M3.5 tests and corrects:
      - [x] Gemma 4 26B-A4B and 31B architecture foundation:
        [verified profiles/bindings](gemma4.md), bounded state and independent
        request-segment host inputs, used by the bounded native runner and scalar
        serving route. Full model and optimized-batching qualification remain owed.
      - [x] Gemma GELU-tanh and split GeGLU primitive fallbacks,
        with separately gated floating MMVF fusion and a
        [bounded synthetic screen](experiments/gemma-activations/README.md).
        Quantized writers and model/optimized-batching qualification remain owed.
      - [x] Gemma D256/F16 local attention primitives, with checked
        GQA2 vector/MMA selection, independent ring masks and funded scratch;
        [pinned primitive controls](experiments/gemma-local-attention/README.md).
        Whole-model quality, performance and optimized batching remain owed.

      - [x] Gemma segmented GGML text graphs and checked bound plans, with
        complete-layer, independent-slot and captured-replay diagnostic controls;
        optimized serving and whole-model/reference qualification remain owed.
      - [x] Gemma graph-owned causal/ring device masks, with funded host
        reference inputs and [exact mask/replay controls](experiments/gemma-device-masks/README.md).
        Optimized serving and reference gates remain owed.
      - [x] Checked standalone Gemma MoE routing/scaled-reduction primitives
        and [structural matchers](gemma-moe-matchers.md), preserving selected
        IDs, full-sort backing and ordered expert scaling.
      - [x] [Default-off native Gemma MoE dispatch](experiments/gemma-native-moe/README.md),
        with unchanged ordinary graph-order control, complete-root placement,
        initialized state/replay and primitive keep fallback. Compound quality
        still has nine out-of-noise greedy differences; production selection,
        whole-model reference qualification and optimized batching remain owed.
      - [x] [Checked native Gemma norm/rotation and norm/residual chains](experiments/gemma-native-norm/README.md),
        with keep/view fallback, paid final residual gather and shared state/capture
        controls. Dense31's 128-row full heads match stock; policies remain off,
        paid 8K differences and full reference/context/batching gates stay open.
      - [x] Bounded native Gemma 26B-A4B runner with independent slots,
        device masks and [exact state/replay controls](experiments/gemma-runner/README.md).
        Full serving qualification, assistant, representative quality, long-context and optimized
        batching/performance qualification remain owed.
      - [x] Dense Gemma 31B on that shared runner, with approved-profile
        selection, cross-variant restore guards and ordinary 1/2/4-request
        [state and reference controls](experiments/gemma31-runner/README.md).
        Representative PPL is 14.61% above full-fusion llama.cpp; the unfused
        diagnostic matches all full heads. Full serving qualification, assistants, optimized
        batching and full reference/context qualification remain owed.
      - [x] Checked per-segment Gemma RoPE/cache-store policy with primitive
        fallback and [complete-layer controls](experiments/gemma-rope-store/README.md).
        Mixed paid results keep selection off by default.
      - [x] Bounded dense31 production recipe at context<=8192/slots<=4:
        [current serving bridge](experiments/gemma31-serving-bridge/README.md)
        completes C1/C4 8K quality, exact current-pin 1K corpus, full-cost bookends
        and HTTP stop/continuation/departed-client peer progress. Default prefill
        fallback 256, both norm chains, eligible owner attention and (since
        [gap closing](experiments/gemma-gap-closing/README.md)) the fused decode
        FFN; short paid cycles are 0.73%/1.36% slower than stock.
      - [x] [Bounded Gemma26 production recipe](experiments/gemma26-production/README.md)
        at context<=8192/slots<=4: 1024-row prefill fallback, norm chains, MoE
        route/reduce and joined owner attention. C1/C4 within 0.6% of stock with
        stock's exact greedy tokens; corpus heads byte-identical. Larger settings
        retain their prior recipe. Broader quality/context, sustained performance and assistants
        remain open.
      - [x] [Current corrected Gemma4 reference](experiments/gemma-current-backend-greedy/README.md):
        ordinary 8K C1/C4 recipes versus original d812 backend greedy with normal
        cache/reset policy; all 1,290 complete heads byte-exact and natural
        histories exact. Quality precedes short n=2 paid token-path bookends;
        stock sampled-logit transfers remain explicit. Sustained performance,
        peak memory and actual HTTP per-unit overhead remain separate gates.
      - [x] Bounded approved Gemma26/31 adapter on the shared serving driver,
        with [scalar independent cohorts](experiments/gemma31-serving/README.md),
        target likelihoods, checked checkpoint positions, exact continuation/
        restart and pending cross-profile switch controls. Thinking/tools, assistants,
        broader optimized joining and full model qualification remain owed.
      - [x] Bounded Gemma26 same-format reference diagnosis: the
        [short resident comparison](experiments/gemma-performance/README.md)
        [representative likelihood screen](experiments/gemma-quality/README.md)
        and [paid 8K screen](experiments/gemma-prefill/README.md).
        The short scalar rate is 4.33% below the bookended reference, and
        representative PPL is 10.03% higher than fusion-enabled llama.cpp.
        Paid 8K prefill takes 6.931 s versus the fastest screened reference
        at 2.612 / 2.605 s, while native fixed-prefix decode is faster.
        These failures keep model qualification open; no optional policy is selected.
      - [x] [Larger-row Gemma prefill diagnosis](experiments/gemma-prefill-large/README.md),
        with authenticated independent state/head repeats and matched reference
        bookends. Dense31's 256-row prefill is within reference timing movement;
        all screened policies retain strict token differences. Production caps,
        selected optimizations and whole-model qualification remain unchanged.
      - [x] Explicit default-off [joined serving controls](experiments/gemma-joined-serving/README.md),
        with C1/2/4/8/12 own head/state controls and historical ordered8+4 C12 subwaves,
        independent refusal/publication and actual HTTP continuation evidence.
        Real multi-sequence reference quality fails on natural prefixes;
        optimized-batching selection and full model qualification remain open.
      - [x] [Dense31 natural C4 norm/row first screen](experiments/gemma-joined-norm/README.md),
        with exact native scalar/joined repeats and frozen candidate heads.
        Fresh stock quality fails on 33/128 heads and latency is 1.7523% higher;
        no candidate is selected and full optimized-batching qualification remains open.
      - [x] [Dense31 ordinary-product norm C4 first screen](experiments/gemma-joined-norm-ordinary/README.md),
        with frozen native repeats and fresh recipe-aligned stock bookends.
        Quality fails on 15/128 heads and latency is 1.1161% higher;
        no candidate is selected and full optimized-batching qualification remains open.
      - [x] [Dense31 identical-operand C4 attention diagnosis](experiments/gemma-attention-c4/README.md),
        with exact capture controls, actual original launch observation and
        short matched bookends. Native four-stream MMA matches the original
        backend exactly; segmented vector and MMA arithmetic differ.
        Other shapes, production selection and Gemma26 transfer remain open.
      - [x] [Dense31 packed C4 full-head diagnosis](experiments/gemma-packed-attention-c4/README.md),
        with unchanged native repeats, initialized-state witnesses and fresh
        original bookends. The joint attention dispatch/stream geometry change
        makes all 128 complete heads byte-exact, but costs 12.2774% more latency.
        Copy-cost optimization, Gemma26 transfer and broader qualification remain open.
      - [x] [Dense31 actual-input scalar FFN diagnosis](experiments/gemma-dense-ffn/README.md),
        with exact capture/replay controls, observed original fused/separate
        launches and matched component bookends. All complete activation/down
        values match; the fusion-gap lead is rejected for this layer-zero input.
        Other inputs/layers, broader C1 quality and production selection remain open.
      - [x] [Gemma26 packed-attention transfer screen](experiments/gemma26-packed-attention-c4/README.md),
        with independently frozen full heads/states and fresh matched bookends.
        The candidate retains 68/128 positive-margin mismatches and costs 9.19%
        more latency. No production transfer is selected; quality and optimized
        batching remain open.
      - [x] [Gemma26 stock dispatch diagnosis](experiments/gemma26-dispatch-observation/README.md),
        with all 128 observed full heads byte-exact to untouched stock bookends.
        Routing is fused in all 30 decode layers, but prefill refuses layers
        28/29 at its memory gate; scaled reductions are fused throughout.
        This identifies a recipe difference without attributing the full gap;
        common-input diagnosis, competitive batching and qualification remain open.
      - [x] [Gemma26 packed compound-policy screen](experiments/gemma26-compound-packed-c4/README.md),
        with frozen same-policy complete heads/states and fresh stock bookends.
        Routing/reduction reduces positive-margin disagreements from 68 to 2
        of 128; 92 complete heads are byte-exact. Paid latency is 7.15% higher.
        No production policy is selected; common-input diagnosis, competitive
        batching and full qualification remain open.
      - [x] [Gemma26 common-input late-prefill MoE controls](experiments/gemma26-late-moe/README.md).
        Both native policies match the original operator bytes at layers 28/29;
        captured stock uses primitive routing and fused reduction. Tiny recipe
        rounding differs without changing selected IDs. The two full-model
        disagreements, competitive performance and qualification remain open.
      - [x] [Dense31 solo checked-norm first screen](experiments/gemma-dense31-c1-norm/README.md),
        with frozen native full-head repeats and fresh matched original bookends.
        All 32 complete heads match byte-for-byte; short decode latency is 1.92%
        higher. No production policy is selected; 8K/depth, state, batching and
        competitive performance qualification remain open.
      - [x] [Dense31 8K ring-cache reference screen](experiments/gemma-swa-ring-h1/README.md),
        with unchanged native head/state repeats and fresh matched bookends.
        All 32 decode choices agree and the final complete head is byte-exact;
        prefill quality differs and native prefill/decode take 16.20%/2.05% more time.
        Historical full-cache comparisons remain qualified by their recipe;
        Full quality/performance qualification remains open.
      - [x] [Gemma26 8K ring-cache reference transfer](experiments/gemma26-swa-ring-transfer/README.md),
        with unchanged native full-head/state repeats and actual local2,048/global16,384
        reference capacities. All 32 decode choices agree, but both retained full
        heads differ. Native prefill/decode take 57.64%/0.49% more time;
        full quality and competitive performance qualification remain open.
      - [x] [Gemma26 matched prefill profile](experiments/gemma26-prefill-profile/README.md),
        with annotated-control and traced head/state fidelity plus successful
        application/profiler retirement. Diagnostic GPU activity is close,
        while native has 1.361 s outside recorded GPU activity versus 0.085 s
        for stock. CPU and wait attribution, optimization and competitive
        qualification remain open; trace spans do not replace untraced timing.
      - [x] [Gemma26 coarse prefill diagnosis](experiments/gemma26-prefill-coarse/README.md),
        with exact prior head/state controls and checked thread/interval rosters.
        The two graph-plan passes use about 1.093 s of charged caller CPU;
        algorithm changes and paid optimization/transfer gates remain separate.
      - [x] [Call-local graph reader index](experiments/gemma-plan-index/README.md),
        with fresh pre/post-placement checks and exact Gemma26/31 head/state
        controls. Gemma26 prefill is 27.3% faster than its retained baseline;
        initial prefill gaps were 15.10%/13.83%. Full qualification stays open.
      - [x] [Exact source-use indexing](experiments/gemma-use-index/README.md),
        preserving local subgraph gates and exact native heads/state while
        reducing fresh Gemma26/31 prefill time by 2.80%/2.31%. Matched reference
        gaps remain 12.38%/11.40%; math policies and qualification stay unchanged.
      - [x] [Cold/retained prefill-plan comparison](experiments/gemma-retained-plan/README.md),
        with capture disabled, verified cache hits and exact native heads/state/choices.
        Full cold planning costs 126/526 ms at Gemma26/31; state growth costs
        64/164 ms. Retained elapsed prefill improves 7.12%/4.77%, with execution
        timing movement alongside removed planning. Full qualification stays open.
      - [x] [Plain RMSNorm/Mul first screen](experiments/gemma-normmul-screen/README.md):
        Gemma31 selects 121 additional norm fusions and preserves exact native
        heads/state/choices, but that earlier full-head screen showed no resolved
        speed gain; the subsequent state-only adoption is below.
      - [x] [Current Gemma31 prefill timeline](experiments/gemma31-current-timeline/README.md):
        32 GPU-idle gaps over 10 ms total 592 ms; extra vocabulary projections
        cost 145 ms. Product and attention duration sums are close to stock,
        with differing final-block row shapes and 3,872 extra standalone MUL
        kernels. This diagnostic establishes no new optimization or parity pass.
      - [x] [State-only intermediate prefill](experiments/gemma-state-only-prefill/README.md):
        both approved Gemmas preserve KV writes and omit unused final-layer work.
        Ordinary and optional-policy continuation/state controls cover scalar and
        captured unequal-row waves. Measured all1024/both256 prefill improves
        3.04%/2.42%; 26B reference movement and full quality remain unresolved.
      - [x] [Bounded graph traversal](experiments/ggml-graph-order/README.md):
        arena-funded membership preserves DFS and refusal semantics across
        Qwen/DeepSeek/Gemma factories. Exact Gemma26/31 head/state controls pass;
        state-only prefill improves 1.93%/0.99%, leaving 8.19%/7.54% reference
        latency gaps. Planning-only attribution and full qualification stay open.
      - [x] [Bounded next-plan lookahead](experiments/gemma-prefill-lookahead/README.md):
        funded CPU graph/placement construction overlaps current execution;
        binding and cache publication wait for completed work. Ordinary and
        optimized scalar/unequal-wave lifetime controls pass. Same-binary
        Gemma26/31 prefill improves 1.55%/2.36% with exact heads/state; a qualified
        31B comparison leaves 4.94% latency excess against preceding references.
        Full quality, competitive batching and remaining overhead stay open.
      - [x] [Checked plain norm default](experiments/gemma-state-only-norm-policy/README.md):
        both approved profiles retain exact ordinary off/on heads, initialized
        state and choices. Focused scalar/unequal-wave continuation and capture
        controls pass; other arithmetic defaults stay off. Research-policy
        prefill screens favor fusion, with noisy 31B magnitude. Corpus quality
        and optimized batching remain open.
      - [x] [Current post-lookahead phase attribution](experiments/gemma-current-phases/README.md):
        31/32 required plans hit; synchronous planning is about 12 ms. Across
        32 insertions, binding costs 175 ms, coverage 17 ms and insertion 5 ms,
        nested within planning/publication. State growth costs 162–185 ms;
        execution variance remains. Individual binding callees and parity
        are not attributed or qualified by these diagnostic counters.
      - [x] [Per-bind validated wrapper reuse](experiments/gemma-binding-wrapper-cache/README.md):
        immutable registry wrappers are reused within each bind, with fresh
        per-step descriptor, arity and lane checks. Gemma31/26 binding falls
        73.98%/69.29%, with exact prior heads/state and seven focused controls.
        Wall screens favor the change with material candidate spread; no
        sustained speed, corpus quality or reference parity claim is made.
      - [x] [Paid grouped state preparation diagnostic](experiments/gemma-state-preparation/README.md):
        one existing bulk preparation call stays inside paid prefill; later
        chunk checks use initialized state. Gemma31 state time falls 61.1245 ms
        / 33.45%, with exact heads/state, but wall spread prevents a speed claim.
        The [26B transfer](experiments/gemma26-state-preparation/README.md)
        reduces paid prefill by 20.375 ms / 0.822% with exact heads/state/choices.
        Pressure/lifetime qualification and a fresh reference comparison
        precede production selection.
      - [x] [Independent C4 attention owner roots](experiments/gemma-owner-root-attention/README.md):
        all 32,768 real D25631 outputs match packed four-stream MMA byte for byte,
        preserving original grid/reduction partitions and checked independent spans.
        [Real first-global D512 inputs](experiments/gemma-owner-root-global/README.md)
        also pass all 65,536 output values, fresh/restored and captured controls,
        preserving the 96-block grid. The [closed C4 consumer](experiments/gemma-owner-root-c4/README.md)
        removes K/V packing with 8.93% lower paid latency and exact 128 heads/four
        initialized states; plain-norm-on remains 2.10% slower than fresh stock,
        with all 128 heads exact. The [Gemma26 backward transfer](experiments/gemma26-owner-root-c4/README.md)
        lowers paid latency 7.13% with exact own heads/state; native is 0.265%
        slower than fresh stock, and two positive-margin choices still fail strict quality.
        The [variable-width native opt-in](experiments/gemma-owner-variable/README.md)
        removes K/V packing at 8K with exact native heads/four states/choices:
        paid C4 falls 53.95% for 31B and 43.71% for 26B. Fresh stock leaves 31B
        2.31% slower and 26B 5.59% faster, but strict quality fails 4/128 and 25/128
        positive-margin choices. Different untimed prefill and 26B ring capacities
        remain explicit. The owner option defaults off; wider cohorts, serving
        recipes and genuine quality qualification remain open.
      - [x] [Current C4 phase accounting](experiments/gemma-owner-c4-phases/README.md):
        all 32 plans hit; checks cost 24.74 ms and paid time outside execution
        averages 78.73 ms. Exact heads/state/choices remain. This diagnostic
        supplies no fresh-reference or active-GPU attribution; immutable-weight
        placement checks are a bounded lead, not the whole remaining gap.
      - [x] [Successful weight placement memo](experiments/weights-placement-memo/README.md):
        scheduler lifetime/mutation stamps remove repeated immutable-weight scans
        while keeping mutable-state validation and every scheduler Call. Current
        31B C4 checks fall 23.50→2.92 ms and paid elapsed falls 0.77%, with exact
        heads/states/choices and 17 focused controls; no fresh competitive or
        other-family speed claim. Full regression remains owner-deferred.
      - [x] [Successful live-state placement memo](experiments/gemma-state-placement-memo/README.md):
        shared Gemma/Qwen/DeepSeek source/pin checks reuse only successful scans
        under the scheduler lifetime/epoch, with mutation invalidation and every
        scheduler Call retained. Nineteen focused controls and exact complete C8
        head/state/choice controls pass on both Gemmas. The short 26B factor falls
        29.195 ms/1.7661%; 31B latency gain is unestablished within spread. No
        residency memo, fresh reference or Qwen/DeepSeek speed claim.
      - [x] [Immutable Gemma head capacity](experiments/gemma-head-capacity/README.md):
        serving pins one head per configured slot while manual callers retain
        their all-row default. Full input/feature envelopes and early over-cap
        refusal pass 18 focused controls across both profiles. Actual catalog
        bounds confirm reduced pinned backing; row defaults/arithmetic policies
        and all quality/batching gates remain unchanged.
      - [x] [Fresh Gemma input qualification](experiments/gemma-input-preparation/README.md):
        both checkpoints independently match twelve supplied 1,024-token prose
        histories and four natural chat prompts against the public tokenizer;
        actual native/Jinja renders agree and each input has one BOS. Texts
        were frozen before tokenization. Corpus scoring has 1,023 transitions;
        the final cohort frontier has no neighboring-owner target. This is
        input-only evidence, with no model quality or batching qualification.
      - [x] [Candidate natural answers](experiments/gemma-natural-answer/README.md):
        four short C1 prompts complete normally on both checkpoints. 31B
        matches every reference answer and generated ID; both return `45.0`,
        retaining the predeclared exact `45` format failure. 26B matches all
        exact targets; both explanations pass semantic review. This does not
        replace corpus, batching or retrieval-at-depth gates.
      - [x] [Bounded owner cohorts](experiments/gemma-owner-cohorts/README.md):
        opt-in complete C4/C8 attention quads preserve independent real cache roots,
        fund both planning passes and match whole-eight reduction partitions.
        The 31B C8 factor resolves every paid decode head; 26B passes its unchanged
        prior margin and conditional-score gates. Full backing-parent validation
        admits short reads at configured 262K while preserving 16K/64 MiB read
        limits. Fifteen focused controls pass; serving defaults, C12, depth and
        full model qualification remain open. The same measured 31B C8 candidate
        remains 3.57% slower than fresh stock (155.385 ms) in a short matched
        bookend with unchanged complete heads/state; this is not sustained parity.
      - [x] [Equal-width partial owner adapter](experiments/gemma-partial-owner-attention/README.md):
        whole logical5/6/7/9/10/11 keeps the original full grid with active real-root
        groups and sequence-offset fixups. N5/N6 exact operators cover general,
        uniform and metadata-free branches; startup/both-pass funding passes.
        Gemma31 C5 recovers its retained FIRST-stock strict and 160-target loss gates,
        with all 160 paid heads exact; the original failure stays recorded.
        Runtime/default changes, unequal widths, remaining cohort/profile model
        controls and sustained/depth performance remain open.
      - [x] [Partial-owner primitive and Gemma26 transfer controls](experiments/gemma-partial-owner-transfer/README.md):
        N5/N6/N7/N9 operator 16-shape/36-group proof passes eager and captured
        complete output with heads16/32. FIRST Gemma26 C5 has two strict
        differences /165 heads; its 160-target conditional loss passes independently.
        Primary failure is preserved; no defaults or wider quality admission.
      - [x] [Gemma26 C5 prefix-only keep diagnostic](experiments/gemma26-c5-prefix-keep/README.md):
        benchmark-only retained-output wrapper; four no-launch modes/40 assertions
        pass. All160 paid heads match retained FIRST stock, but one frontier choice
        remains strict FAIL. The independent160-target loss gate passes at +0.08119%;
        original two-paid-miss failure remains preserved. No routing whitelist/defaults.
      - [x] [Grouped independent cache-write screen](experiments/gemma-grouped-cache-writes/README.md):
        rejected report-only candidate. Original and fast-divider 31B C12 screens
        increased mean paid time 7.18%/3.22%; timing movement limits attribution.
        Complete native heads/state/choices remain exact; both six-control proofs
        pass. No prototype source/default adopted, 26B transfer or new oracle.
      - [x] [Ordinary whole-C12 factor](experiments/gemma-c12-single-wave/README.md):
        twelve shared product columns and three funded real-root attention quads;
        D-092 invariant waves keep eight and serving owner/joined defaults stay off.
        All 384 paid 31B heads match retained stock exactly; 26B has three strict
        differences, none outside its unchanged prior bound. Both 384-target
        conditional-loss gates pass. The original 8+4 failures remain recorded;
        short before/after timing includes source-vintage confounds and does not
        qualify sustained speed, corpus/depth quality or production batching.
      - [x] [Fresh Gemma26 scheduling and heldout control](experiments/gemma-fresh-quality-validation/README.md):
        fixed-capacity native 128/1,024 schedules freeze a genuine operational
        bound on untouched history 13 before independent history 14. All 17
        heldout disagreements fit that unchanged bound and PPL increases 0.1970%,
        passing the declared gates. Strict zero-difference still fails; the
        uncommitted candidate recipe, prior failures and broader gates remain separate.
      - [x] [Current full-head corpus screen](experiments/gemma-current-quality/README.md):
        31B both256/plain-norm-on matches all 1,024 fresh ring-reference heads
        and 1,023 likelihoods exactly. The 26B all1024 transfer has nine positive-
        margin choices and fails strict quality despite only +0.0528% PPL.
        Both own repeats are independently frozen before stock; no inherited
        128-row allowance or full-model/batching qualification is claimed.
      - [x] [Fresh current solo reference bookends](experiments/gemma-current-reference/README.md):
        26B retains stable 2.43% prefill / 0.92% decode latency gaps. Native 31B
        prefill is stable, but stock varies 1.3355 s; the closing-arm comparison
        remains 2.08% slower, with decode 2.13% slower. Exact prior native
        heads/state/choices remain; no parity, corpus or batching pass follows.
      - [x] [Actual current Gemma26 corpus dispatch](experiments/gemma-current-dispatch/README.md):
        observed stock output matches all 1,024 frozen reference heads exactly.
        Stock selects 29 routing fusions, with no layer-28 selection; native
        all1024 selects 30. Norm/reduction counts agree. This selected-chain
        observation did not establish refusal reason or causality; no policy changes.
      - [x] [Gemma26 routing keep factor](experiments/gemma-keep28-routing/README.md):
        keeping only layer 28's routing probabilities changes native routing
        from 30 to 29 fusions and matches all 1,024 stock heads exactly, with
        independently frozen finite own repeats. This resolves the nine
        fixed-corpus disagreements; general selection, other shapes and production
        policy remain open.
      - [x] [Actual Gemma26 routing refusal](experiments/gemma26-routing-gate/README.md):
        all 30 candidates pass structure/shape, but layer 28's weights overlap
        external router logits by 32,768 bytes. The original >8-row memory gate
        declines fusion. Complete stock heads remain exact; this allocation-
        dependent result supplies no production layer or token-count rule.
      - [x] [Strict Q8_0 Gemma assistant binding](gemma4-assistant.md) for both
        approved target pairs, including kept architecture semantics, complete
        shared-target contracts and native canonical-vocabulary comparison.
        Bounded component execution and feature/cache lifetime controls are below;
        serving speculation and full qualification remain owed.
      - [x] [Original-image Gemma26 assistant oracle seam](experiments/gemma-assistant-reference/README.md),
        with full-head/recurrent-feature own repeats and unchanged physical
        target caches at C1, serial C2 and genuine batch two. Native assistant
        quality, performance and speculation qualification remain open.
      - [x] [Bounded native Q8 assistant component](experiments/gemma-assistant-execution/README.md),
        with explicit post-finalnorm features, scoped frozen-cache borrows,
        original-input C1 arithmetic and native independent-slot controls.
        Serving verification, optimized batching and quality/performance remain open.
      - [x] [Bounded engine-only Gemma target verification](experiments/gemma-target-verify/README.md),
        default-off one to four C1 rows with explicit head/feature funding,
        exact independent four-row acceptance, rejected KV restoration and
        projected continuations on both profiles; 11 focused controls pass.
        Scalar-prefix parity, deterministic verify budget-pressure refusal,
        assistant serving and whole-chain quality/performance remain open.
      - [x] [Gemma26 assistant C2 arithmetic and timing diagnosis](experiments/gemma-assistant-c2/README.md),
        with frozen native serial/joined recurrence, identical-input original
        comparisons and matched paid bookends. Both native policies reproduce
        serial-reference full rows exactly; original batch-two distribution
        differences remain. Full optimized-batching and serving qualification
        remain open.
      - [x] [Gemma31 Q8 assistant frozen C1/P64 extension](experiments/gemma31-assistant-reference/README.md),
        with complete original-image heads/5,376-value recurrent features exact
        for one/three-step chains and both own repeats; protected complete
        original state and native borrowed caches remain unchanged. No C2,
        native-target chain, serving/speculation or performance qualification.
      - [x] [Bounded engine-only Gemma C1 greedy transaction](experiments/gemma-assistant-greedy-unit/README.md),
        with borrow release before anchor-plus-draft verification, retired-prefix
        commit, selected target head/feature and explicitly uncommitted next anchor.
        Both real target/Q8 assistant pairs pass 11 focused controls against an
        independent same-four-query target, rejected bytes and projected continuation.
        Default-off; serving, scalar-width quality, sampling and performance remain open.
      - [x] [Matched Gemma31 target-plus-assistant C1/P64 transaction](experiments/gemma-assistant-greedy-reference/README.md),
        with query64 prefill/query4 verify, complete target/assistant heads and
        retained features byte-exact under existing target norm chains, matching
        retired acceptance/pending carry and zero conditional loss increase.
        Plain-norm baseline strict3/acceptance/conditional-loss FAIL remains;
        26B, scalar-width and serving remain open; bounded repeated performance follows.
      - [x] [Gemma31 all-cost repeated assistant screen](experiments/gemma-assistant-throughput/README.md),
        resident C1/P64 fixed32 ignoring EOG: all four native/original plain/assistant
        continuations and pending anchors agree after independent own-freezes.
        Native actual GreedyUnit mean 1.315482 s versus plain 2.939108 s (55.24% less
        elapsed, 2.2342× rate), 1.25% slower than original assistant; 12 units,
        46 verified/34 drafted rows paid. Short screen only; serving, terminal
        behavior, other prefixes, sustained performance and 26 transfer remain open.
        *Progress across M3.5 (Spikes 30–63, in progress): declarative mappings and
        covering quantization formats (GGUF, microfloats MXFP4/NVFP4/MXFP8, AWQ/GPTQ,
        MLX affine, and EXL3) have component and importer coverage on the shared
        component engine with primitive fallbacks (D-053) and template bindings;
        `Qwen-Image-2.1` generation (`n` images) and `llmp mcp-media` are
        wired end-to-end, while real-weight reference output comparisons across the
        new M3.5 families and component-engine runners for decision, speech,
        transcription, video, and multimodal encoders remain open (`C8`, `C9`);
        details and evidence links in [docs/model-support.md](model-support.md) and
        [docs/m35-record.md](m35-record.md).*
      - [x] Qwen3.8-27B GGUF Q4_K_M (slice F1, the first family through the
        guide): imported and served on the shared engine, pinned in
        `approvals.cc`, and run through the Q-gate against llama.cpp v0.6.0
        ([report](experiments/m35-qwen38-27b/README.md)): PPL, mean |ΔNLL|, speed,
        C1–C12, the swap and 262K context pass; at 8K two greedy mismatches are
        hard under the pre-registered two-way near-tie rule (bound 0); both lie
        inside each engine's own geometry variance (no defect found); the closing
        run passes the v2 depth bounds set from the reference's self-variance.
        Peak memory in shared mode is 1.06× llama.cpp's; the chat template is
        the Qwen3.8 template, rendered natively. Its 4,096-row chunks no longer
        lose 8–9% a row to GGML's MMQ tile order (slice K1,
        [report](experiments/m35-k1-mmq-width/README.md)). Landed and D-142
        qualified (`270c7516`, Track 1 Batch 2: 8/8 faster vs llama.cpp v1.0.0);
        non-GGUF siblings tracked in F10a/F11c/F12.
      - [x] Qwen3.8-27B MTP drafter (slice P2a, the D-gate): ggml-org's
        `mtp-Qwen3.8-27B-Q4_0.gguf` imports onto the F1 target (`qwen35-mtp`:
        the joined `embedding.mtp`, the target's full-attention block, its
        final norm's output as the next feature; the target taps its final
        norm every row) and is pinned in `approvals.cc` with the pair in
        `v1-ids.json` ([report](experiments/m35-qwen38-27b-mtp/README.md)).
        Against llama.cpp v0.6.0's `draft-mtp`: teacher-forced draft logits
        pass bounds set from the reference's own variance (1K and 8K);
        speculative output equals plain greedy or parts at near ties on 36/36
        requests; acceptance per depth within two points of llama.cpp's, at fixed depth 3
        too; decode 1.96×/1.91×/1.39× plain at C1/C2/C4 on one binary
        (−6.6%/+21.7%/−8.1% against llama.cpp's speculation), so speculation
        is the pair's default. The Q8_0 and BF16 MTP files import and pass the
        short draft-logit gate; a models test holds the drafter to a
        committed llama.cpp golden. Landed (Q8_0/BF16 depth & 230K closed in
        P2a-d `0792ba99`); D-142 C1/C4 speed (`kSlower`) tracked in the D-142
        perf audit / Track 2.
      - [x] Qwen3.8-27B DFlash2 drafter (slice P2b, the D-gate): ggml-org's
        `dflash-Qwen3.8-27B-{Q4_0,Q8_0,BF16}.gguf` and z-lab's transformers
        checkpoint import onto the F1 target (`dflash2`: `embedding.inject`
        of five target taps, `attention.dense`'s injected cache, conv.dynamic
        around attention and FFN, `head.linear`'s candidate selector; a block
        whose first row is its anchor), the Q4_0 pinned in `approvals.cc` with
        the pair in `v1-ids.json`
        ([report](experiments/m35-qwen38-27b-dflash2/README.md)). Against
        llama.cpp v0.6.0's `draft-dflash`: teacher-forced draft logits and
        selector walks pass bounds set from the reference's own variance
        (Q4_0 at 1K and 8K, Q8_0 and BF16 at 1K); speculative output equals
        plain greedy or parts at near ties on 36/36 requests; decode
        2.32×/1.93×/1.57× plain at C1/C2/C4 (−3.1%/+19.5%/+6.7% against
        llama.cpp's DFlash2); against the MTP drafter on the merged tree
        (medians of three runs) 1.16×/1.01×/1.11× at C1/C2/C4, C2 parity
        within noise, so by the pre-registered rule DFlash2 is the pair's
        default drafter within its approved envelope. The owner's long-context
        extension widened that envelope to 262,144 context and twelve slots:
        quality against llama.cpp passes at 32K/128K/192K, and at 262K against
        its F32-K/V non-flash-attention truth (after the agreement gate and a
        symmetric re-gate failed with native's perplexity lower); DFlash2 is
        1.06–1.15× MTP at C1 to 262K and 1.25×/1.45× at C8/C12 (16K). A
        models test holds it to a committed llama.cpp golden, shown to fail
        on a broken variant. Landed; D-142 C1 speed (`kSlower`) tracked in the
        D-142 perf audit / Track 2.
      - [x] Ornith 1.5 35B-A3B Q4_K_M (slice F2): imported through
        `Qwen35MoeGgufMapping` and served on the shared engine, pinned in
        `approvals.cc`, and run through the Q-gate against llama.cpp v0.6.0
        ([report](experiments/m35-ornith-35b/README.md)). Bounds were set from
        the reference's own variance across five geometries (mean |ΔNLL| about
        0.2, 356-415 hard mismatches at 8K) and all ten comparisons pass; speed
        (prefill +96%/+89%, decode +6%/+8%), C1-C12 speed, the swap, 262K
        context and memory (1.06x) pass; the greedy rule fails at one C12
        request (margin 0.871 against the pre-registered 0.783); the GGUF's
        chat template differs from the checkpoint's and is interpreted. Rule
        11: BF16 passes its short gate against transformers; NVFP4 imports
        after three importer changes; it fails the agreement gate against
        vLLM bf16-KV (70-85 hard against 65; vLLM applies W8A8, native W8A16)
        but passes the F2q quality gate against the BF16 truth (+2.78% PPL,
        mean 0.311, 90 hard within 151/0.529/4.77%); both are
        36% slower than vLLM at 8K prefill (cause a hypothesis; owed to the CP
        carried-perf slice). Landed; D-142 Q4_K_M rerun (`kUnresolved`, Track 1)
        and NVFP4/BF16/MTP follow-ups tracked in Ornith/F2, CP, APPR and P2d.
      - [x] gpt-oss-120b MXFP4 GGUF (slice F4): imported, served and pinned in
        `approvals.cc` (context 131,072, 12 slots), with YaRN's unrounded
        correction range as a shared RoPE parameter (`rope_scaling.truncate`
        honored), head-64 attention sinks and 8-head GQA tiles in GGML's
        flash attention, `swiglu_oai` as one GLU kind, the expert biases as
        `fused.add_id`, small undeclared-encoding parameters widened at
        import, harmony's stops pinned and its `analysis` channel served as
        `reasoning_content` ([report](experiments/m35-gpt-oss-120b/README.md)).
        Correctness passes its pre-registered llama.cpp bounds, at the
        production chunk of 4,096 since G1/G1b/G1c's F32 products (depth mean
        0.538 ≤ 0.563; partly agreement, since llama.cpp shares TF32 and
        FP4 activations). The cost elsewhere is DeepSeek V4 prefill 2.0–2.5%
        and Qwen3.8 GGUF prefill 3.5–4.2% slower, accepted by the
        orchestrator (2026-11-06). Follow-up G5 owns recovering it, and the
        moved frozen pins were re-qualified on quality against truth. With
        FP4 activations the GGUF failed its own-weights truth gate (exact
        forward on the GGUF's weights: 0.353–0.395 against 0.250 at chunks
        128–4,096; llama.cpp 0.483). Slice G2 made Q8_1 activations the
        default for FP4 weights' MMQ products, with FP4 a per-alias opt-in
        (owner, 2026-11-06; D-130): the GGUF **passes** that gate at chunk
        4,096 (0.207; FP4 0.388) and the llama.cpp depth gate (0.522), at
        19.3% / 18.0% of prefill at 8K/32K (2,027 / 1,834 tok/s, still
        +43–44% against llama.cpp;
        [report](experiments/m35-g2-activation-precision/README.md)).
        Follow-up G6 owns that speed. DeepSeek V4 Flash 0731 (two MXFP4
        expert-down layers) changed too and was re-gated on quality in G2c
        (scored passage 2.78754 against 2.78936 nats; pins re-recorded;
        C4 speculative decode 5.1% faster, prefill 0.2% slower); D-130's drafter
        clause was accepted 2026-11-06. The same
        weights (safetensors) pass the gate against an exact FP32 forward
        through transformers' modules (`tools/reference/gpt_oss_forward.py`),
        where vLLM is the outlier (−4.4% to −4.8%). Speed at 8K/32K, 131K
        (faster than llama-server), C2–C8 by medians, the greedy rule through
        C8, the swap and the harmony template pass. **Failures recorded:**
        C12 decode −11.5% (median of five) and its greedy rule, recorded by
        the orchestrator (2026-11-04) and open under rule 11; the safetensors artifact's speed
        against vLLM (owed to the carried-perf slice). The 131K, C2–C12
        and swap results were measured with FP4 activations, before G2.
        Landed; D-142 decode/C2–C12 speed (`kSlower`) and follow-ups tracked in
        G6, G5, F4 follow-ups, CP-a, I2BI, GO and the D-142 perf audit.
      - [x] **G6 Recover Q8_1-activation prefill speed for FP4-weight MMQ** *(carried to M3.7 — see §M3.7)*
        (follow-up to G2, owner, 2026-11-06: "Turn it on and follow up to
        regain speed"). Q8_1 activations cost gpt-oss-120b GGUF 19.3% /
        18.0% of prefill at 8K/32K against FP4 activations: twice the
        activation bytes and the Q8 MMA path instead of Blackwell's FP4
        MMA. Done when Q8_1-activation prefill is within 10% of the
        FP4-activation rate at 8K and 32K with the own-weights truth gate
        still passing, generalized across MXFP4 and NVFP4 MMQ products
        ([candidates](experiments/m35-g2-activation-precision/README.md#follow-up-g6)).
        Also re-measure, under Q8_1, the crossovers chosen while FP4-weight
        MMQ ran W4A4: the vector-to-tile row boundary for MXFP4/NVFP4
        products (the vector kernels up to eight rows, and MXFP4's
        `llmp.vecq` rank, `kernels/ggml/measured_ranks.h`), which sends
        DSpark's verify steps of 9 rows or more to MMQ; any mapping
        `vector_rows`/`max_decode_rows` applied to FP4 weights; gpt-oss's
        production prefill chunk of 4,096 (picked under FP4); and K1's
        column-group threshold, never measured for MXFP4/NVFP4.
        - [x] **G6a Try MXFP8 activations into mixed FP8 × FP4 block-scaled
          MMA** (2026-11-06; adopted as MXFP4 weights' default, D-130
          amended; [report](experiments/m35-g6a-mxfp8-mma/README.md)): GGML
          patch 0015's `GGML_PREC_F8`. The atom runs at about the INT8
          rate on sm_121 (226 TFLOP/s against INT8's 236 and W4A4's 452).
          gpt-oss passes the truth gate (0.2096 against Q8_1's 0.2069; bound 0.250) and the
          llama.cpp depth gate, and prefill is +3.1% at 8K/32K, still
          −17.1%/−15.8% against FP4, so G6 stays open. The remaining gap is
          the tile kernel's main loop (load rounds per K and the MMA rate),
          not the quantization or the scale handling. DeepSeek V4's passage
          is 2.78305 nats against 2.78754; NVFP4 has no matching atom
          (recorded). gpt-oss-20b and gemma-4-26B MXFP4_MOE were not
          re-gated: neither Spark holds the checkpoint or a reference.
          Original task (candidate for G6;
          [Hyperkernel assessment](hyperkernel-assessment.md#1-mxfp8-activations-into-native-mixed-fp8--fp4-mma-for-fp4-weight-products-g6)).
          Quantize FP4-weight products' activations to MXFP8 (E4M3, UE8M0
          per 32) and feed `sm_120`'s `mma.sync.kind::mxf8f6f4.block_scale`
          E4M3 × E2M1 atom, with the MXFP4 scale layout prepared at import.
          Product A/B on the expert shapes against Q8_1 MMQ first, then
          gpt-oss-120b MXFP4 prefill at 8K/32K with the own-weights truth and
          llama.cpp depth gates, then DeepSeek V4 Flash 0731's MXFP4 layers;
          NVFP4's route recorded separately. Adopt as the default if the gates
          pass and prefill beats Q8_1; per alias if quality falls between Q8_1
          and FP4; otherwise record the rejection.
        - [x] **G6b Measure the tile kernel and fix what the counters show**
          (2026-11-06; [report](experiments/m35-g6b-mmq-loop/README.md)):
          Nsight Compute (as root) showed expert products DRAM-bound by
          their stream-k tile order, with every row tile re-reading every
          expert's activations: 1,876 MB read for 617 MB of operands.
          GGML patch 0016 gives expert (ids) products one expert per
          column group. Expert product time is 0.65-0.96 of main's at
          512-8,192 rows, for MXFP4 under all three packings and for Q4_K
          and Q8_0. gpt-oss-120b prefill is +20.7% / +18.8% at 8K / 32K
          (default MXFP8), with gate scores and DeepSeek's passage
          unchanged. Against FP4 on the same binary, the default is now
          −10.0% / −9.2% and Q8_1 −14.8% / −13.5%, so G6 stays open.
          After review: DSv4 GGUF C1 prefill −0.3% and C4 speculative
          decode +1.1% slower, Qwen3.8 GGUF prefill at chunk 1,024 1.7%
          faster, gpt-oss C12 decode within noise, and GLM-4.7-Flash's
          Q-gate passes. Next
          lead: the `cp.async` loop pipeline tried here (another 0.80-0.99
          for 8-bit activations on top of the grouping, not adopted).
      - [x] **T6 Device-side logsumexp and gathered logprobs** (from the G3 *(carried to M3.7 — see §M3.7)*
        review, 2026-11-06): scoring and `prompt_logprobs` hold rows × vocab
        × 4 B twice on the host (about 9.8 GB at 6,144 rows for gpt-oss)
        when they need only the target logprob and top-k per row.
        - [x] **T6a One device pass for sampling and gathered logprobs** *(carried to M3.7 — see §M3.7)*
          ([Hyperkernel assessment](hyperkernel-assessment.md#2-one-device-pass-for-sampling-logsumexp-and-gathered-logprobs-t6)):
          one kernel per row computes the logsumexp, applies temperature,
          top-k, top-p and keyed sampling, and writes the sampled id, its
          logprob and the requested top-k pairs into one fixed record; the
          host only formats. Measure Qwen3.8 and DeepSeek V4 Flash at C1/C8
          (`temperature 0.7, top_p 0.95, logprobs 5`) and the literal route's
          target likelihoods over a 4K prompt; check logprobs against an F32
          log-softmax and the sampled distribution against the host
          sampler's on a fixed key.
          - [x] **T6a-1 The device sampler** (2026-11-14;
            [pre-registration](experiments/m35-t6a-device-sampling/prereg.json)):
            IR `kSample`'s `kRows` kind (each row's parameters and key in,
            I32 [10, rows]; a record a row out: token, status, natural
            logprob, logsumexp, `execution/sampling.h` `SampleRecord`), the
            reference executor's (`SampleRow`) and GGML's `llmp.sample`
            (a block a row: radix selects for the top-k and top-p
            boundaries, 2^-S fixed-point weights, one Philox draw in ID
            order; ties to the lower ID; deterministic). Gated on the GB10
            against an exact FP64 distribution (chi-square of 900-4,096
            keyed draws in each of 19 cases, 1 to 17,000 logits, the host
            sampler beside it under the same bound; the same token as the
            host's for a key where both walk in ID order), exact greedy
            tokens and host statuses, and logprobs within twice an F32
            log-softmax's error. Kernel time in a captured graph against
            the host sampler on the same rows (temperature 0.7, top-p
            0.95): 0.34 ms against 0.59 ms at 129,280 logits for one row,
            0.39 against 4.7 ms for eight; 0.69 against 1.13 and 0.76
            against 9.1 ms at 248,320 (temperature alone 0.07-0.16 ms,
            greedy 0.04-0.05 ms). One block a row leaves C1 single-SM bound
            (about nine passes): a split row is T6a-2's to measure. No
            route selects it yet.
          - [x] **T6a-2 Device-sampled decode** (2026-11-14, [results](experiments/m35-t6a-device-sampling/README.md);
            [pre-registration](experiments/m35-t6a-device-sampling/prereg-e2e.json)):
            `planner::Segment::sampled`, the `kSampleRows` step input, the
            record through the owner's head output slot and
            `Llm::DeviceSampled`/`RunPlain` choosing from it, greedy and
            sampled owners in one step (tokenizer.md, "The device sampler"):
            a segment flag that puts
            `llmp.sample` in the head in place of the argmax for sampled
            owners (temperature, top-k, top-p, min-p; no tool mask, logit
            bias, penalties or row consumer), the rows' parameters as a
            step input, the record through the greedy token output, and
            the runtime's choice from it; C1/C2/C4/C8 within D-085 of main
            on Qwen3.8 and DeepSeek V4 Flash, two formats each, and their
            models tests. Measured (spark-b, sampled decode, four slots):
            decode tok/s against main bbbfb010 between 0.993 and 1.081
            in every C1/C2/C4 cell of all four models (C8 has no decode
            metric; its wall tok/s is 1.000 to 1.035); the sampled
            distribution equals the host's (same token for the same key in
            239-256 of 256 seeds a cell, z against the host-vs-host null
            within 0.73); fixed compositions reproduce and peers' seeds are
            not followed. One prereg gate missed on its letter (greedy beside a sampled peer on
            qwen38-gguf, 1 of 4 prompts): main's own greedy differs from its solo the
            same way there, see the README.
          - [x] **T6a-3 Gathered logprobs:** the record's top-k pairs, the
            literal route's generated `logprobs` and `prompt_logprobs`
            scored on the device (target logprob and top-k a row, no rows
            × vocabulary on the host; the 4K prompt measurement), checked
            against an F32 log-softmax.
            **Done** ([pre-registration](experiments/m35-t6a-device-sampling/prereg-scores.json),
            [results](experiments/m35-t6a-device-sampling/README.md#t6a-3-device-scored-logprobs)):
            the record (50 words: token logit and rank, double logsumexp,
            up to 20 (ID, logit) pairs) and row (12 words: forced token,
            top count); literal decode steps asking for logprobs <= 20 and
            scoring prompts (Phase `kScore` records forcing the next prompt
            token) scored on the device. Measured on spark-b against main
            65aaeab6: the 4,305-token prompt_logprobs request 12.2 -> 3.7 s
            (Qwen3.8 GGUF) and 10.8-16.0 -> 6.1-7.3 s (DeepSeek V4 Flash); decode
            with logprobs 5 at C1/C2/C4 0.99-1.23x main's tok/s; device
            against host scores within 1.6e-6 on both models (bound 3e-5);
            `DenseDecoderServingGpu`'s device-against-host prompt check passes
            all 11 canaries (its EXL3 miss was the test's reference scoring the
            full head instead of the tokenizer's choices). Chat-route logprobs
            are T6a-4.
          - [x] **T6a-4 Chat-route logprobs:** `logprobs: true` and
            `top_logprobs` 0 to 20 on `/v1/chat/completions`, `choices[].logprobs.content[]`
            (token, logprob, bytes, top_logprobs) in JSON and in each SSE
            content delta, scored by T6a-3's device record (no second path).
            **Done** ([pre-registration](experiments/m35-t6a-device-sampling/prereg-chat-logprobs.json),
            [contract](runtime-serving.md#chat-logprobs)): the answer's
            tokens only (reasoning, its markers and the stop token have no
            entries; a split UTF-8 sequence keeps its raw bytes and rides with
            the delta it completes in; stop strings and dropped whitespace take
            their tokens with them); `top_logprobs` above 20, or without
            `logprobs`, a request with `tools` and a channel-format
            (harmony) model are 400s, never invented scores. Measured: unit tests (CPU build, workstation) 230 pass, 3 skipped (pdf module not built);
            GPU functional `ChatLogprobsServingGpu` on the workstation RTX 3080 Ti under hostlock,
            Llama 3.2 1B Q8_0 (4 of 4: serial and cooperative paths, top 0/3/5/20): raw bytes
            concatenate to the text, top lists the asked size, own score equals rank 1 under
            greedy; chat against the literal route's generation and teacher-forced scoring of the
            same tokens lies within 2 x the literal route's own arrangement spread (0.028-0.090
            fp16 spread; chat distance 0.033-0.092; the first run's 3e-5 bound was wrong, since
            chat prefills in chunks at the template's stable boundary, see the amended
            pre-registration). Orchestrator ruling (2026-11-15, recorded after the failed run): the
            3e-5 value bound demanded agreement across two prefill compositions, which rule 11 does
            not allow as a gate; the gating invariants are the exact wiring checks, and the values
            come from T6a-3's scorer, already gated against host truth; the spread check stays as a
            loose sanity bound, not a quality claim. Spark run (spark-b, 2026-11-16): EXL3 4.0 missed
            that bound (chat 0.0182, allowed 0.0175); FP16 and Q8_0 passed. Ruling (rule 11, third
            amendment of the pre-registration): the teacher-forced arm is the literal route's own
            prompt scoring, not an independent truth, and the two-arm spread never sampled the
            chunked composition chat runs (same token ids from position 0, same generated ids;
            only the chunk split at the stable and prefix boundaries differs). The test now proves
            the routes are one computation (with one-row prefill chunks chat equals the literal
            route within 3e-5: measured 0 on all three models, both paths; the literal route
            prefills fresh, chat reuses only its own earlier chat's shared prefix) and keeps a
            regression tripwire (not a quality claim; no independent truth is wired) over servers with prefill chunks default, 1 and 8 (literal spread = maximum
            pairwise distance of its 6 arms; 2 x spread + 3e-5 unchanged): EXL3 0.0182 of 0.0352,
            FP16 0.0144 of 0.0242, Q8_0 0.091 of 0.181; `ChatLogprobsServingGpu` 12 of 12, none
            skipped, on spark-b (spark-native).
      - [x] Muse Glimmer 30B Q4_K_M (slice F3): imported, served and pinned
        in `approvals.cc` (context 131,072, 12 slots, prefill chunk 1,024 by
        its mapping policy), with an unweighted embedding-row norm, the
        sandwich post-norm epsilon and the query scale as component parameters
        and a mapping transform, the `muse_glimmer` transformers dialect, an
        all-or-none `norm.plus_one` fold in the importer, GGML's head-128
        tensor-core attention grouping 8 query heads of a KV head (common and
        owner-root paths, selection pinned by tests), and the EXL3 GEMV offered
        only where upstream plans it at the device's counts
        ([report](experiments/m35-muse-glimmer-30b/README.md)). Correctness
        passes its pre-registered llama.cpp bounds (10 of 10); speed at 8K/32K
        (+10.1%/+9.1% prefill), C1–C12 (C12 −8.4% median, after −13.8%), the
        greedy rule, the contamination check, memory (1.096×), swap (12/12),
        131K (150.5 s against 162.8 s) and both templates pass. Rule 11: the
        ModelOpt NVFP4 passes the hashed bounds file's short gate against vLLM
        (1 hard mismatch in each geometry, the file's floor of 1; the
        pre-registration's prose gives 0) with decode −5.4% and **prefill
        −65.7%**; the ExLlamaV3 4.0 bpw passes its short gate (0 hard) with
        **prefill −76.7% and decode −20.1%**; both speed gaps are owed to the
        carried-perf (CP) and F10 slices. Both `layer_types` (`fill1`) and
        `chat_template_kwargs` (`CTK`, `98129ea6`) have since landed. The
        heavy-path image confirmation shows bit-identical output and −0.12%
        `generation_s`, accepted by the orchestrator (the speed tool's default
        pixel pin is stale on main). Landed; D-142 C4–C12 speed (`kSlower`) and
        NVFP4/EXL3 follow-ups tracked in Muse/F3 leftovers, CP, D2f-1c, APPR
        and the D-142 perf audit.
      - [x] GLM-4.7-Flash Q8_0 GGUF (slice F5): imported, served and pinned in
        `approvals.cc` (context 202,752, 12 slots) on the existing `deepseek2`
        mapping, with absorbed MLA attention on GGML's D576/512 tensor-core
        kernel (`ggml.flash_attn_ext.mma_mla`; the runtime did not start at its
        production chunk before it) and GLM's stops pinned
        ([report](experiments/m35-glm-4-7-flash/README.md)). Correctness passes its
        pre-registered llama.cpp bounds (10 of 10), speed at 8K/32K (+19–22%
        prefill, +3% decode), C1–C12 by medians, the swap, 202K context and
        memory (1.05x) pass, and the template equals transformers'. **Failure
        recorded:** the C12 greedy rule. No MTP block in the file (P2d);
        `MXFP4_MOE`, `Q4_K_M` (D-142 `kQualified`, `ca7e6338`), and `BF16` have
        since been archived/gated. Landed; D-142 Q8_0/MXFP4 speed (`kSlower`)
        and remaining follow-ups tracked in GLM/F5 and the D-142 perf audit.
      - [x] Gemma 4 E4B and E2B text decoders (slice F16e): per-layer inputs *(M3.5 closed: all 6 E4B + E2B Q8_0 GGUFs D-142 qualified)*
        (`side.per_layer`, `residual.per_layer`; the n-gram row paging, widened
        to rows of several blocks) and KV-shared layers (`attention.dense`
        `kv_layer`, state contract `shared_in_stage`) as generic components and
        mapping data ([report](experiments/m35-f16-gemma4-e4b/README.md)).
        - Gates (short; Q8_0 also depth): E4B Q8_0 10 of 10 against llama.cpp;
          BF16 GGUF and both QAT GGUFs against llama.cpp; the BF16 safetensors
          against transformers.
        - **E2B Q8_0 fails** its own pre-registered PPL bound (+4.0–5.8%
          against 3.911%) with flash attention on; it passes with it off
          (+3.8%). Unchanged by X3's fix (E2B groups eight query heads a KV
          head, so its attention takes the MMA kernel, not the vector one);
          open as **F16f**.
        - **Approvals (slice X3):** E4B Q8_0, Q4_K_M (quality gate), BF16,
          qat UD-Q4_K_XL and google qat q4_0, after X3's GGML patch 0017 and a
          re-gate that reproduced every number; not E2B.
        - Q4_K_M fails agreement but passes quality against transformers.
        - Found and fixed in the shared planner: a proportional rotation
          (`rotated_dims`) taken by the norm-rope-sections fusion as a whole one
          (Gemma 4 from transformers configs; nothing served).
        - **F16e-rest (2026-11-14):** qat UD-Q2_K_XL approved. Its paged
          TQ2_0 per-layer table runs on the decode library's native-slot rows.
          Against llama.cpp: 0.022 mean, 0 hard, −0.16% PPL, inside its own
          spread's bounds at all five geometries. Speed: +13% to +83% against
          llama-server (C1–C4, 8K/32K)
          ([section 8](experiments/m35-f16-gemma4-e4b/README.md#8-f16e-rest-qat-ud-q2_k_xl-2026-11-14)).
        - **Still open (F16e-rest):**
          - **E4B w4a16 ct (`google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa`, artifact `0cf9d0bd…`,
            F16e-E4B-CT / F16e-E4B-CT-SPEED2, 2026-11-23):** Q-gated vs `vLLM v0.33.0` (`0` hard
            mismatches, `0.0407` mean |dNLL| across `n512`/`n8`/`n1`) and same-checkpoint
            `transformers` FP32 (`0` hard), 4-slot contamination clean (`0.0` `max_abs_nll_diff` at
            `--slots 4 --context 8192`). F16e-E4B-CT-SPEED2 (`f16e-ct-sp2-abba2`, ticket 4106,
            interleaved ABBA on `spark-b`) beats vLLM on 8K prefill (`5,988.1` vs `5,848.3` =
            `1.024×`) and 8K decode (`47.82` vs `47.39` = `1.009×`) and lifted C1 (`49.65` vs
            `50.45` = `0.984×`, `+7.8%`), C2 (`96.08` vs `109.44` = `0.878×`, `+34.8%`), and C4
            (`169.51` vs `209.24` = `0.810×`, `+66.7%`), but remains open / not approved under the
            `>= 1.000×` policy pending Marlin-style 16×64 tile-packed 4-bit layout and fused QKV
            projection ([report](experiments/m35-f16e-e4b-ct/README.md)).
          - E2B's other formats are ungated (Q8_0 is approved, F16f-a). The
            E2B BF16, Q4_K_M, qat GGUFs, safetensors and w4a16 follow, by the
            same recipe as E4B's (`gate.sh`, `F16_QUANT`).
          - History speculation for per-layer-input and KV-shared targets,
            behind an S3g-style gate.
        - **Open:**
          - E4B's group-4 attention decomposes: 32K prefill −29%, decode
            −50%, C4 −9.98% (K2).
          - Its history-copy verify parted from decode at 4–5 nats: GGML's
            vector attention read its first query column before the queries'
            producer finished, under PDL (X3, RE-069; GGML patch 0017). Fixed;
            `KvSharedVerifyEquivalenceGpu` now gates that shape. History
            speculation stays off for per-layer-input and KV-shared targets
            until an S3g-style gate (free generations, speed) qualifies it.
          - **F16f:** E2B Q8_0's PPL with flash attention on.
          - S5: a pipeline boundary between an owner and its readers (M4).
      - [x] **F7 Llama 4 Scout** (text decoder; F7a done 2026-11-15): the `UD-Q4_K_XL` *(M3.5 closed: `llama-4-scout-17b-16e-ud-q4_k_xl` D-142 qualified in `track2-gguf-moe-quant.md`)*
        GGUF serves. Its logits match llama.cpp within the reference's own spread (ten
        comparisons), and every speed cell is within D-085 of llama.cpp: 8K/32K decode
        +14%/+11%. Two shared fixes got it there: chunked-attention layers read only their
        chunk (`model::ChunkReadOf`), and the vector decode kernel stays in use past 8,192
        cells where no grouped tile forms
        ([report](experiments/m35-f7-llama4-scout/README.md)). F7b (2026-11-16): the
        ModelOpt NVFP4 checkpoint imports (stacked input-major experts transposed into scale
        atoms) and passes quality by truth: against a float32 forward of its dequantized
        weights native's mean |dNLL| is 0.015 and vLLM's 0.28-0.30. Llama 3 RoPE now accepts
        equal frequency factors. It is **not served**: every speed cell fails D-085 against
        vLLM (8K prefill -83%, 8K decode -27%, C1/C2/C4 -24/-34/-48%) because the fused
        NVFP4 grouped MoE path does not form (the importer splits gate_up; the shared expert is
        ungated) and the routed products take the decode GEMV ([report](experiments/m35-f7b-llama4-nvfp4/README.md)). Open: that
        open speed item (shared MoE lowering), an approval, one C4 request that parts from
        solo at a 1.6-nat margin (I2), and the vision tower (P3b-2). F7c (2026-11-16): stacked gate_up, the shared grouped MoE forms and a
        generic dense W4A4 GEMM for checkpoint-declared linears (`fp4_inputs`, per linear);
        Scout re-gated on quality by truth (native 0.18/0.20 mean |dNLL|, vLLM 0.28-0.30).
        Declared-checkpoint inventory: none served; owed re-gates for Llama 3.3 70B, Qwen3.8
        27B, Mistral Medium 3.5, Gemma 4 31B NVFP4, GLM-5.3 and Nemotron 3 Super. Llama 3.3
        70B NVFP4 (split storage; the GEMM moves scales into atoms per call): 8K prefill
        4.2-4.5x main; decode 5.045-5.167 tok/s vs main 5.119-5.172 (one of two runs below
        main's range; main's import on this runtime 5.127-5.176). Orchestrator ruling
        (prereg amendment 4(b)): decode passes. At one row the declared policy runs main's
        plan and kernels by construction (split storage; the GEMM starts at 5 rows), the
        bisect arm on main's import sits at parity, and the low run followed a 10-minute
        part-level sweep on the same Spark (thermal, see the spark-thermal note). Scout now forms the grouped
        W4A4 MoE: 8K prefill 1722-1742, C1/C2/C4 18.58/26.86/31.34 vs vLLM 18.3/30.2/46.4: not
        served (C2, C4, prefill fail D-085). F7d (2026-11-17): the dense W4A4 GEMM from 4 rows at N
        >= 5120, and group-one owner attention refused at decode (GQA ratios 4 to 7, the measured
        span). C4 36.9-37.5 (main 31.5-31.9), C2 27.7-28.4, C1 19.1-20.4 vs vLLM 46.2-46.6 /
        29.6-30.5 / 18.3-18.5; 8K prefill 1745-1761 vs 2894-3064. Regression cells (f7d-r2, vs
        main): Qwen3.8 C1 27.6 vs 27.3, Llama 3.3 70B NVFP4 C4 15.57 vs 11.04 (1.41x). Open
        (scheduled until served): C4 (0.80 of vLLM; expert-major routed GEMV from 2 tokens), C2
        margin, 8K prefill (0.57; GQA-5 prefill attention, shared activation quantization) ([F7d
        report](experiments/m35-f7d-llama4-nvfp4-batched/README.md)). F7e (2026-11-18): the routed GEMV takes its
        expert-major form below 5 tokens where independent routings repeat at least 8% of expert reads
        (Scout's 4-token waves); C4 39.4-40.2 (main 37.3-37.4, vLLM 46.5-46.8: 0.94 of the line),
        C2 28.4-28.8 (line 27.9), 8K prefill 1758-1779 (0.63); narrower W4A4 GEMM tiles lost. Still
        open: C4 (weight scale atoms at import 3.3 ms, merged q/k/v and gate/up quantization, owner
        attention), 8K prefill (an FA2-class D128 prefill kernel: vLLM runs FA2) ([F7e
        report](experiments/m35-f7e-llama4-nvfp4-small-m/README.md)).
      - [x] **F8 Mistral Small 4 119B** (text decoder, 2026-11-18): `mistral4` on the shared *(M3.5 closed: all 5 GGUF & EXL3 variants D-142 qualified)*
        MLA and MoE components, with the Llama 4 query scale (checkpoint-stated only, so the
        published GGUFs serve up to 8,192 with a named-cause refusal past it) and Mistral's plain
        softmax (README section 1). The EXL3 dialect adds padded kv_a and ExLlamaV3's 1/128
        routed-up pre-scale (`mlp.None` to `expert_scale`). Quality passes in every cell for
        MXFP4_MOE and UD-Q4_K_XL against llama.cpp, and for EXL3 2.03, 3.03 and 4.03 against
        ExLlamaV3 v1.6.6; C4 contamination is clean; the two GGUFs approved in `runtime/approvals.cc`; EXL3 is not approved until its speed gate passes.
        GGUF is served: faster than llama.cpp v1.0.0 in every cell (depth 7,680 prefill 1.8x/2.0x,
        decode 1.07x/1.06x, C1-C4 batch; v0.6.0 decodes this architecture at 1.7 tok/s, an engine
        defect) with MLA320's fused K 320 / V 256 attention. F8b (2026-11-18) ports ExLlamaV3's
        fused prefill MoE (`exl3.device.moe.fused`, 9 tokens and up, GB10): EXL3 2.03 prefill at
        depth 7,680 1,566 tok/s against main's 842 (0.69x of ExLlamaV3's 2,280; the line is
        2,073), decode unchanged, quality gates unchanged
        ([F8b](experiments/m35-f8b-exl3-speed/README.md)). Open (scheduled until served): EXL3
        speed against ExLlamaV3. Prefill: the expanded MLA prefill landed (MLA-MHA, below; the
        rest of the attention gap needs an FA2-class D128 kernel) and glue fusion (copies, converts, broadcast
        adds, about 0.4 s). Decode 0.86x/0.89x (2.03/4.03; batch 0.89-0.94x): a GEMV for K4 at
        1 row where the shape rule now picks the GEMM (o, shared gate/up: 3.5 ms a token), a
        fused shared expert, MLA decode and glue (about 1.1 ms a token); ExLlamaV3's int8 GEMV
        (default mode 2, int8 activations) only as a per-alias opt-in unless its residual mode
        keeps quality (F8b README section 5). EXL3 3.03 speed;
        EAGLE on MLA (after P2c/EAGLE3-f); Pixtral (P3b-2); GGUFs past 8,192 need the scale
        stated (upstream converter) ([report](experiments/m35-f8-mistral-small-4/README.md)).
- [x] **MLA-MHA (owner, 2026-11-18)**: an expanded multi-head MLA prefill in the shared
      `attention.mla` (kv_b over the read cells' latents into per-head K/V, then multi-head
      attention), chosen per prompt segment by the measured table `kExpandedPrefill`
      (components/mla.cc; rows and read-cell bands per device and geometry, never
      extrapolated); decode, verify and row-invariant steps stay absorbed; its memory bounded by
      the absorbed form's (q_full and the kv_b copies counted). On GB10, Mistral Small 4 MXFP4 prefill against main 1.08x at 1,024 tokens, 1.13-1.14x at 2,048-4,096 and 1.11x at 7,680 (512: absorbed), EXL3 2.03 1.09-1.14x against the absorbed form; decode plans identical; F8's Q-gates pass for MXFP4 and EXL3 2.03 under the expanded form. GLM-4.7-Flash and the unaligned-chunk fix landed in MLA-MHA2 (below). Open (scheduled):
      an FA2-class D128 prefill kernel for the rest of ExLlamaV3's lead ([report](experiments/m35-mla-mha/README.md)).
- [x] **MLA-MHA2 (2026-11-18)**: the group-one flash-attention MMA now takes 32-row tiles where
      the mask ends inside a 64-row tile (`PlanFlashAttnMmaCommon`; `CommonAttention` narrowed to
      one query head per KV head), so unaligned prompt chunks no longer fall to cuBLAS + soft_max:
      Mistral Small 4 3,144-token prefill 2.0-2.1x main's (EXL3 1,834 against 921 tok/s, MXFP4
      1,828 against 875), aligned cells unchanged. GLM-4.7-Flash's expanded form passes its quality
      re-gate against a new FP32 truth (`tools/reference/glm_mla_forward.py`; PPL -0.06%/+0.15%,
      0 hard mismatches, closer to truth than llama.cpp); `kExpandedPrefill` gains GLM bands
      (512-2,048 and 4,096 rows: 1.08-1.17x main) and a Mistral 768-row band (1.07-1.08x).
      Open (scheduled): the grouped-tile capability relaxation (MMA at more than one query head
      per KV head; needs a per-family measurement); a 64-row tile at unaligned rows (a bounded
      pre-pass patch or 64-row mask padding; the 32-row tile costs about 7%); the FA2-class D128
      kernel. [Report](experiments/m35-mla-mha2/README.md)
- [x] **Concurrent requests with continuous batching** (the owner, 2026-09-29; compatible cohort group batching, copy-on-fork and starvation-bounded aging, diffusion phase cohort batching, shared-prefix checkpoint reuse). [Record](m35-record.md#plan-entry-concurrent-requests-with-continuous-batching).
- [x] **Throughput-first scheduling of concurrent work, within a starvation bound** (owner, 2026-10-20; AGENTS.md rule 11, D-102 as amended; Flare): - **mixed prefill and generation waves for every model (completed 2026-10-31, Spike 26):** generating streams' decode or verify rows ride inside each prefill chunk, extending `RunCausalWave` (plain waves only today; a speculating … [Record](m35-record.md#plan-entry-throughput-first-scheduling-of-concurrent-work-within-a-starvation-bound).
- [x] **Skeleton gaps the M3 cleanup's review named** (engine.md), *moved to M3.6* (its IR, which names no kernel library, and its decoding-mode orchestration with any number of drafters; closed in docs/m36-record.md): - planning, capture and launch binding are GGML-only, so a family run on EXL3 (or another non-GGML backend) needs a step family of its … [Record](m35-record.md#plan-entry-skeleton-gaps-the-m3-cleanups-review-named).
- [x] **Kernels** (closed in Spike 60, m35-kernels-and-format-matrix-qualification): operations new to a family come from GGML first, with our own kernels on measured need (D-053). [Record](m35-record.md#plan-entry-kernels).
- [x] **Quantization formats** (the owner, 2026-09-29; *in progress: CPU/GPU *(M3.5 closed: GGUF, EXL3, NVFP4, MXFP8, FP8, AWQ, GPTQ, W4A16, MLX, Q1_0, PQ2_0 served & D-142 qualified)*
      decode correctness is tested across the covering format matrix, while
      end-to-end speed parity against same-format references has not yet been
      measured*;
      [m35-kernels-and-format-matrix-qualification](experiments/m35-kernels-and-format-matrix-qualification/README.md)),
      especially the variable-bit ones. A format coverage matrix sits beside the
      capability matrix. The covering set runs every format still in wide
      use:
      - GGUF K-quants, I-quants and dynamic per-tensor mixes;
      - MXFP4, NVFP4, MXFP8 and FP8;
      - AWQ and GPTQ ([native importer support for AWQ, GPTQ and compressed-tensors](experiments/m35-awq-gptq-compressed-tensors-import/README.md), [symmetric pack-quantized, static g_idx verification and safe PyTorch zip/pickle reader](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md));
      - MLX affine ([Qwen3.5 dense and MoE MLX mapping](experiments/m35-qwen35-mlx-and-moe-mapping/README.md));
      - EXL3.

      Each must run at least as fast as its same-format reference (end-to-end
      speed parity measurements remain open). The bounded
      [legacy quant primitive slice](experiments/m35-legacy-quants/README.md)
      adds compiled/operand coverage and transfer controls; CPU/GPU decode
      correctness across the format matrix is tested in Spike 60.
- [x] **MLX affine import** (moved from M9 by the owner, 2026-09-29; import and *(M3.5 closed: `qwen3.8-27b-mlx` D-142 qualified in `qwen38-27b-mlx-abba-qualify.md`; `qwen3.8-flash-next-mlx` prefill carried to §M3.7 W1)*
      graph construction verified in Spike 57,
      [m35-mlx-affine-and-tool-calls-qualification](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md),
      while TensorFold execution and same-format reference comparison remain open):
      import and run TensorFold's MLX 4-bit checkpoints (reconcile the
      group size, 32 or 64), starting with Qwen3.8 Flash Next's, so
      TensorFold is a same-format oracle and gated comparator (D-085)
      instead of cross-quantization information. Spike 42 adds Qwen3.5
      dense and MoE mapping across GGUF, HuggingFace and MLX containers
      ([results](experiments/m35-qwen35-mlx-and-moe-mapping/README.md));
      Spike 43 adds the declarative `nemotron_h` hybrid Mamba2 + NoPE
      attention + ungated squared-ReLU MoE mapping across GGUF,
      safetensors and MLX containers, verified on the staged
      `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` checkpoint
      ([results](experiments/m35-nemotron-h-mapping/README.md));
      Spike 44 adds `KimiLinearMapping()`, `DeepSeek2Mapping()`, and
      `Mistral4Mapping()` with split `k_b`/`v_b` MLA projections and
      2D/3D GGUF `ImportTransform` unit-axis squeezing, verified on the
      archived `Kimi-Linear-48B-A3B-Instruct-Q8_0`, `GLM-4.7-Flash-Q8_0`,
      and `Mistral-Small-4-119B-2603-UD-Q4_K_XL` checkpoints
      ([results](experiments/m35-kimi-linear-and-glm-mla-mappings/README.md));
      Spike 45 adds `GptOssMapping()`, `Mimo2Mapping()`, `Llama4Mapping()`,
      and `MuseGlimmerMapping()` with `separate_output_gate`, `swiglu_oai`,
      per-expert biases (`expert_bias`), and `head.linear` scale-before-softcap,
      completing the declarative architecture mappings across the M3.5
      covering set ([results](experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md));
      Spike 57 guards non-dense `NormScale` in `src/components/defs.h` and
      qualifies all four single-Spark TensorFold MLX 4-bit checkpoints
      (`Qwen3.8-Flash-Next-MLX-4bit`, `Qwen3.8-27B-MLX-4bit`,
      `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit`, and
      `gemma-4-31B-it-MLX-4bit`, reconciling group size 64) through
      `ReadSafetensors`, `Normalize`, `SynthesizeSpec`, `ValidateSpec`,
      `NormalizeSpec`, `BuildStepGraph`, and `VerifyGraph`
      ([results](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)).
- [x] **EmbeddingGemma 2 research addition** (owner, 2026-10-06): add Google's newly released multimodal embedding checkpoint to the candidate list. [Record](m35-record.md#plan-entry-embeddinggemma-2-research-addition).
- [x] **Legacy-tier features** (the owner, 2026-09-29; *in progress: Gemma 2 and Gemma 3 *(M3.5 closed: Gemma 2/3, Phi-3.5, Command-R 7B, Bonsai Q1_0/PQ2_0 all served & D-142 qualified)*
      bounded serving qualified; Phi-3.5, Command R7B, Bonsai-27B Q1_0, and
      Ternary-Bonsai-27B Q2_0 pass `ReadGguf -> Normalize -> ValidateSpec -> StageLayout -> BuildStep`,
      while real-weight reference comparisons remain open*): list the older
      generations' features that are not subsets of the covered ones
      (Gemma 2, Phi-3.5, Mistral 7B, Command R7B, Llama 3.2 and others),
      with which models and vendors used them and whether each was
      abandoned or just not updated. Implement those worth keeping.
      [Study](m35-families.md#legacy-tier-features). *Owner, 2026-09-29:*
      implement the seven small features:
      - classic SentencePiece (native GGUF tokenization and pinned
        agreement for the three approved SentencePiece fixtures are in
        place; [tokenizer](tokenizer.md));
      - linear RoPE scaling;
      - attention logit soft-capping;
      - LongRoPE ([magnitude scaling and Phi-3 mapping](experiments/m35-legacy-longrope-parallel-layernorm/README.md));
      - LayerNorm with parallel attention and FFN blocks ([LayerNorm, parallel placement, logit scale and Command R / Cohere 2 mappings](experiments/m35-legacy-longrope-parallel-layernorm/README.md));
      - the older GGUF block types (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL).

      Their four GGUF fixtures (Gemma 3 4B QAT Q4_0, Gemma 2 2B, Phi-3.5
      mini, Command R7B; about 17.9 GB, llama.cpp as reference) join
      M3.5's set under the same exit criteria. All four are qualified
      through `ReadGguf` -> `Normalize` -> `ValidateSpec` -> `StageLayout` ->
      `BuildStep` ([qualification](experiments/m35-legacy-and-bonsai-qualification/README.md)).
      Gemma 2 [profile and tensor foundation](gemma2.md) now recognizes all
      288 actual descriptors, tied output and width-2304 readable padding;
      its [bounded C1 execution slice](experiments/gemma2-execution/README.md)
      authenticates and deeply imports the full approved source, qualifies
      softcap occupancy/launches and state/graph/runner controls, and reproduces
      all 33 optimized stock heads exactly. The opt-in
      [C2 owner decode screen](experiments/gemma2-owner2/README.md) qualifies
      true-softcap50 attention, own/eager/fallback and wrapped-ring restore-next
      controls. Small/ring stock gates pass with zero strict differences and
      65/66 plus 66/66 exact heads; short n=2 paid latency is 1.49% above stock
      with exact natural histories/final heads in that independent-prefill screen.
      The [bounded serving transfer](experiments/gemma2-serving/README.md) adds
      true-cap50 compatible prefill/common-width decode under total wave 256 while
      retaining per-owner 128/ring 4,352. All 76 representative stock heads are exact;
      all 45 focused and five HTTP cases pass, including actual system refusal,
      joined groups and exact kept restart. Short n=2 C2 latency is 5.78% above
      stock with exact natural choices/final heads for that padded snapshot.
      The subsequent copy-free bounded-read policy preserves original cap50
      partitions with actual root bounds and neutral empty fixup data. All 22
      focused controls pass; small 76/76 and representative wrapped 73/76 stock
      heads have zero strict differences, and padded/bounded native state/heads
      remain byte exact. Same-binary native bookends reduce paid C2 latency
      5.2588%, to +0.09665% versus original stock (n=2). The bounded runtime
      recipe selects it and repeats all five HTTP cases/two clean restart
      epochs with actual bounded selections. Broader context/quality,
      additional ring/chunk geometries, memory/swap, wider cohorts and sustained
      qualification remain open.
      The [checkpoint/adoption foundation](experiments/gemma2-checkpoint/README.md)
      passes 19 focused checks for initialized extent coverage, pending copy
      retirement/cancellation, protected peers and wrapped-ring named-file
      adoption in a fresh node with exact next-head replay. It adds no serving
      admission or new reference/performance claim.
      Gemma 3’s [internal H8 C4 foundation](experiments/gemma-h8-c4/README.md) passes
      original-MMA/FP64/replay and four-state/head funding controls. One equal
      model screen has zero native/stock strict differences (146/148 exact
      heads); solo native is 148/148 exact to stock solo. Both engines retain
      the same 12 positive-margin solo/C4 differences, leaving concurrency
      open. Short n2 C4 paid latency is +3.29938% with exact natural choices
      and final heads. Its subsequent
      [actual C3 departure/rejoin control](experiments/gemma-h8-c3/README.md)
      passes packed-MMA/FP64/replay and mixed-padding funding controls. Paused
      peers, scalar catch-up and C4 rejoin retain exact own state/replay/restore;
      same-schedule stock has zero strict differences over 144 targets and
      147/148 exact heads. No new timing or concurrency allowance is introduced.
      The [internal grouped H8 C8/C12 foundation](experiments/gemma-h8-wide/README.md)
      now checks every partial C5..7/C9..11 and unequal C4 in one continuous
      pause/catch-up/clear/refill schedule. Whole-wave products and common
      attention width across groups retain every-split funding; 472 heads /
      468 targets have zero strict differences (276 exact), with exact own
      device/state/peer/restore controls. A separate C12 RNNR preserves all
      384 natural choices/cursors and own final heads, but its original final
      cross-engine byte gate remains FAIL (maximum delta 1.90735e-6, zero argmax
      differences). Descriptive n2 wall is +11.3219% total / +23.5760% decode.
      A subsequent [whole-C12 bounded-root factor](experiments/gemma-h8-wide-bounded/README.md)
      removes the representative 408 K/V CONCAT sources while retaining the
      global logical masks/partitions. The four native arms preserve all 384
      natural choices, cursors and final heads exactly; short n=2 decode falls
      21.0667%, total paid latency 8.26029%. The option defaults false, and the
      earlier stock final-head-byte FAIL remains. Ordinary slots remain two;
      other wider/partial bounded reads, cap50 wider transfer, solo/batch
      concurrency, corpus/memory/sustained and public adoption remain open.
      No threshold or prior twelve-flip allowance changes.
      Gemma 3 [profile and tensor foundation](gemma3.md) is checked:
      actual approved metadata and all 444 tensor descriptors, separate
      profile/binding and refusal controls; three focused CPU controls pass.
      Separate state/input and primitive descriptor graph/plan foundations are
      checked by 13 focused CPU/no-launch controls. The approved source now has
      a [deep-verified prepared artifact](experiments/gemma3-execution/README.md)
      and seven focused import controls. The shared native runner now passes a
      bounded C1 own control, including actual local/global RoPE, eager/graph
      heads, Clear and initialized-state restore. The primitive first stock screen
      retains one positive-margin greedy difference; the
      [checked norm chains](experiments/gemma3-execution/README.md#checked-norm-chains-exact-bounded-c1-quality)
      resolve it with all 33 complete stock heads byte-identical. Device greedy
      retains exact choices/state; allocation-free public binding validation
      narrowed its historical short C1 screen to 0.56% slower than stock backend
      greedy. A [bounded C2 joined-decode screen](experiments/gemma3-execution/README.md#independent-prefill-c2-decode-screen)
      now passes strict quality after independent prefill: zero greedy differences,
      64/66 byte-identical heads, exact own state and +2.08% paid latency versus
      stock. The [bounded serving unit](experiments/gemma3-execution/README.md#bounded-serving-unequal-widths-and-wrapped-rings)
      now admits context 4096/rows 128/C1-C2 with unequal-width/ring/departure,
      exact initialized checkpoint/restore, HTTP and restart adoption controls.
      Independent-prefill runner screens are +0.96% C1/+2.36% C2; a native HTTP
      old/new bookend improves C1/C2 by 3.62%/3.18% with exact cached responses.
      The [compatible-prefill unit](experiments/gemma3-execution/README.md#compatible-joint-prefill-and-common-attention-reads)
      adds plain equal 2–128-row chunks under a separate 256-row wave bound.
      Real K/V packing and funded common-width decode padding preserve actual
      per-owner state bounds; unequal/ring/short screens pass all 216 strict
      transitions, with 73/74, 70/74 and 74/74 exact heads. One matched short
      C2 cycle is 1.49% above stock. Actual joined-prefill HTTP/restart gates
      pass; a cold native C2 endpoint bookend improves 14.03% with exact
      generated IDs/usage at that separate boundary. The subsequent
      [copy-free bounded-read transfer](experiments/gemma3-execution/README.md#copy-free-bounded-owner-reads--2026-10-07)
      preserves exact padded/bounded native heads/state; fresh small/ring stock
      screens have 73/74 and 70/74 exact heads and zero strict differences.
      A same-binary short n=2 screen lowers native paid latency 5.77372%, to
      −0.29466% versus original stock, with identical histories/final heads.
      Four HTTP aggregate cases/two clean epochs pass with actual bounded plans
      and exact matched cached replay. Explicit scalar context 8448 now retains
      the default 4096/two-owner bounds at 4K. A public 8192-prefix/64-continuation
      HTTP control and one Gemma3/Qwen exact-state model-switch pair check the
      repeated-text boundary; corpus/retrieval, broader cohorts, maximum-context
      memory/swap and sustained quality/performance remain open. An
      [internal trained-maximum C1 screen](experiments/gemma3-execution/README.md#internal-trained-maximum-c1-screen-2026-10-07)
      initializes all 131,072 positions with normal reclamation and matches all
      65 stock heads exactly on one 64-target corpus tail. Public maximum
      admission, retrieval and performance qualification remain open, including
      the descriptive initial 48.7-second native versus 32.9-second stock gap.
      The [global host-mask factor](experiments/gemma3-execution/README.md#global-host-mask-factor-2026-10-07)
      retains all exact mask checks and 65 frozen heads, reducing one native
      first-traversal prefill bookend mean from 49.056 to 43.818 seconds; this is
      not a new stock-parity or sustained-performance result. The subsequent
      [GPU-mask transfer](experiments/gemma3-execution/README.md#graph-owned-gpu-masks-2026-10-07) preserves every frozen head and reduces
      native prefill from 43.401 to 35.304 seconds in one first-traversal
      bookend; ordinary bounded serving uses the checked device producer,
      without qualifying public maximum depth or sustained performance.
      [Prefill lookahead and graphs captured ahead](experiments/gemma3-execution/README.md#prefill-lookahead-and-graphs-captured-ahead-2026-10-07)
      replay 1,085 of 1,088 runs on a first traversal and cut it from 35.520 to
      32.180 seconds, 1.31% above an interleaved stock control (31.820), with
      every frozen head exact and warm repeats unchanged.
      The deferred and dropped
      features stay as recorded ([LongRoPE, parallel blocks, LayerNorm and legacy mappings](experiments/m35-legacy-longrope-parallel-layernorm/README.md), [NoPE, unweighted QK-Norm, value scale, squared-ReLU, LatentMoE and expert-input scaling](experiments/m35-nope-chunked-attn-and-moe-variants/README.md), [M3.5 GGUF pre-tokenizers, Kimi-K2 Han property and Tiny-Aya digit grouping](experiments/m35-tokenizers-and-pretokenizers/README.md)). *Owner, 2026-09-29:* PrismML's Bonsai
      join too, both 1-bit and 2-bit, because they are hugely popular:
      - Bonsai-27B Q1_0 (with its Q4_1 drafter);
      - a 2-bit Ternary Bonsai.

      Which 2-bit build is settled at M3.5's start: Bonsai-27B Q1_0
      (with its Q4_1 DSpark drafter), Ternary-Bonsai-27B Q2_0 (type 42
      disambiguated to `kPq2_0`), and Ternary-Bonsai-27B PQ2_0 (type 142
      `kPq2_0`, unrotated, no `prism.hadamard.*` metadata) pass
      `ReadGguf` -> `Normalize` -> `ValidateSpec` -> `StageLayout` ->
      `BuildStep` (with real-weight reference comparisons open), while the two
      rotated Hadamard Bonsai-2 checkpoints carrying `prism.hadamard.*` metadata
      (`Ternary-Bonsai-2-27B-PQ2_0`, `Ternary-Bonsai-2-27B-PTQ1_0`)
      are explicitly detected and refused with `Rule::kUnsupported` ("rotated
      Hadamard Bonsai weights are unsupported") to prevent silent garbage
      ([details](experiments/m35-legacy-and-bonsai-qualification/README.md)).
- [x] **EXL3 optimization** (the owner's particular interest; *in progress: *(M3.5 closed: all served EXL3 families except 0.5B 4.0 bpw D-142 qualified; roofline follow-ups in §M3.7 W2)*
      24-instance integer rate coverage, `mul1` K=1..3 half-bit rates, 18-checkpoint
      normalization, row-invariant `1..128` row `DefaultGemmPlan` packed GEMM, and
      initial `kMatMulId` routed MoE landed; grouped MoE and row-invariant linear
      speed comparisons against ExLlamaV3 and TensorFold on GB10
      remain open*): the
      trellis-encoded quants across their codebooks, bitrates and
      per-layer mixed widths, dense and MoE (grouped mixed-width routed
      experts). The target is faster than ExLlamaV3 on the GB10, with
      TensorFold's EXL3 path reported beside it, at decode and prefill.
      It builds on M2's native EXL3 linear (D-080).
      Study first: [TensorFold #42](https://github.com/ashhart/TensorFold/pull/42)
      (merged 2026-09-28, MIT). It reads EXL3 on CUDA for any codebook
      (3inst, mcg, mul1), 1–8 bits and mixed-K packs, with:
      - a row-invariant dense EXL3 linear (1–128 rows), bit for bit with
        ExLlamaV3's `reconstruct`;
      - coalesced low-bit word reads with prefetch;
      - one grouped kernel for mixed-width routed experts (no atomics or
        host syncs, graph-safe).

      It reports 1.5–1.6× ExLlamaV3 on Qwen3.8-27B and Flash Next, 1.5–3.6×
      on mixed-K expert layers, and drafted output equal to serial
      (creator-reported). Its prefill is untuned (decode kernels in 64-row
      chunks), and mcg and 3inst are verified on partial packs only.
      Measure it against ExLlamaV3 and us, then adopt what transfers
      (D-091). In progress across Spike 12 ([24-instance integer rate coverage across `3inst`, `mcg`, `mul1`](experiments/m35-exl3-integer-complete/README.md)),
      Spike 55 ([half-bit trellis, MoE multi-part normalization and 18-checkpoint qualification](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md)),
      and Spike 58 ([row-invariant 1–128 row dense linear, coalesced low-bit word schedule, `ReconstructionTuning` on `kMcg` with packed GEMM priority preserved on unmeasured shapes (`E5`), and GPU `ir::Op::kMatMulId` routed MoE (`exl3.device.moe.matmul_id`, `LaunchContext::RoutedGemm`, `LaunchPrepareRoutedLinear`, measured at `349.78 us` / `48.34 GB/s` / `0.192 TFLOPS` on `spark` GB10 `sm_121` at `K=1024, N=1024, E=16, U=4, T=8`, 4-bit MCG)](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).
- [x] **Multimodal file inputs** (D-101, moved from M10 by the owner, *(M3.5 closed: vision/audio/PDF/video chat intake & 16 approved encoders landed; remaining 5 encoder speed gates in §M3.7 W7)*
      2026-10-02; *chat media header/budget intake is implemented (`src/chat/media_intake.{h,cc}`); no vision or audio encoder component exists (the earlier fragment graphs were removed in slice 0g), open under `C8`; encoder-row injection into prefill steps exists (slice I3: injected rows, bidirectional spans, media-digest prefix keys; M-RoPE position helpers checked against transformers, the step input not exercised by a model; `Llm::Branch::BeginMediaPrompt`; Gemma 3 4B QAT with llama.cpp's own encoder rows within llama.cpp mtmd's bounds, [report](experiments/m35-i3-embedding-injection/README.md)), and no runtime route passes rotary positions past a prompt yet*): images (several per request), video files and audio
      files on every model here that takes them, brought up with its
      family. Live streams stay deferred (D-042). Encoders are components
      of the model's composition (D-089), paged and released like other
      extents ([facts and sources](m35-families.md#media-inputs-decision-models-and-generation-apis),
      [vision towers, 2x2 merge, interleaved M-RoPE, Gemma span masks and DeepSeek N-layout](experiments/m35-vision-towers-and-multimodal-encoders/README.md)).
      - **Server-side media fitting (owner, 2026-11-05).** Inputs a model
        can take after conversion are converted, never refused for format
        or size alone. Each conversion follows the model's own processor,
        matched to the reference, and the response reports what was
        applied. Refusal is only for real resource limits, after fitting
        has been tried.
        - Images: the processor's pixel limits. Aspect ratio is kept
          wherever the processor accepts non-square input. OpenAI
          `detail` is honoured. Images are downscaled to fit the
          remaining context, never below `min_pixels`. Reduced-scale JPEG
          decode (libjpeg-turbo DCT scaling) is gated on quality (slice
          P3a-3c, in review: images done for every served vision model;
          JPEGs decoded by libjpeg-turbo as Pillow does; reduced-scale
          decode failed its gate and is the per-alias
          `image_reduced_decode`, off by default; EXIF orientation
          applied as transformers' `load_image` does; an image keeps its
          conversation's first fit on later turns; [report](experiments/m35-p3a-vision/README.md#p3a-3c-server-side-image-fitting-and-libjpeg-turbo-decode)).
        - Audio: resample to the encoder's rate with the processor's own
          resampler, matched to the reference. Downmix channels as the
          processor does. Window long audio per the model (slice P4, first
          part in review: WAV decoded, channels averaged as librosa does,
          a Kaiser-windowed sinc resampler gated against soxr (VHQ) on the
          waveform and, v2, on the tower's rows, 30 s windows; FLAC, MP3
          and Ogg refused until a permissive decoder is admitted; the
          response's `llmp.audio` reports the decode, resample and split,
          slice P4b;
          [report](experiments/m35-p4-audio/README.md)).
        - Video: scale each frame by the image rules. Resample the frame
          rate to the processor's fps and frame limits, and cap the frame
          count to fit context with the applied fps reported (slice P5,
          Gemma 4 built and in review, **refused (`400`, "video not yet
          qualified") pending G4**: `video_url` through MediaIn's decoders,
          the processor's sampling, frames and prompt ids matched (G1-G3),
          the frame cap over the context; G4 against HF F32 on 26B-A4B
          passes on 1080p but not 320x240's p99, and its dropped-frames
          control is blind, so video is not qualified; serving is guarded by
          `kGemma4VideoQualified` (`src/runtime/engine_vision.cc`, false) and
          the G3 test enables it for itself and G4 runs with `LLMP_VIDEO_G4=1`;
          [report](experiments/m35-p5-video/README.md)). **Slice P5b**
          (in review; [report](experiments/m35-p5-video/README.md#p5b)):
          - G4 on two clips whose answers depend on frame order and count
            (single-frame events on odd frames; order and count prompts;
            replies up to 128 tokens), each model against its own HF F32
            truth, the dropped-frames, reversed-frames and grey controls
            required outside
            ([bounds-g4b.json](experiments/m35-p5-video/bounds-g4b.json)):
            **passes on 26B-A4B** (every statistic within its bound, every
            control outside; 26B-A4B's video served, by its LLM width);
            31B refused: against its own HF F32 truth (disk offload) its
            real arm passes, but on the count clip the grey and dropped
            controls fall inside (the gate is blind there);
          - decode moved off the driver: the cohort's members fit their
            videos on the node's media worker (`runtime::MediaWorker`, one
            bounded, cancellable host thread; the member waits in `kMedia`;
            its memory charged on the driver first), so a long stream no
            longer stalls the node's other members or admissions (the
            serial path still fits on the driver);
          - frame rate from the packets' timestamps where the stream states
            none (MediaRecorder WebMs), reported as `fps_from_timestamps`
            when the intervals are constant within 10%; a variable-rate
            stream stating none is refused (PyAV states no rate for it
            either, vfr.json; `avformat_find_stream_info` not adopted);
          - a per-conversation fit memo for videos (an earlier turn's video
            keeps its frames), and new videos' frames dropped before new
            images shrink;
          - the frames' size from the first decoded frame (the bitstream's
            cropping), a frame larger than the container states refused,
            the decoder bounded and charged at the larger of the two, the
            header's first-frame decode charged while it runs;
          - MP4 item tables in a video (a thumbnail or Exif item) read as a
            still's extra items, at most 1,024;
          - still owed (later): NVDEC, which needs nv-codec-headers in the
            lock and a hardware-frame path; the Matroska
            packet count at intake (linear in packets, on the driver, before
            any sampling) for a stream of millions of tiny packets.
          **Slice P5c (Qwen3-VL video, in review;
          [report](experiments/m35-p5-video/README.md#p5c-qwen3-vl-video)):**
          `image.input` and `conv.spatial` (`paired`) generalized to 2-frame
          temporal pairs (`[W, H, 3, 2]` -> `[pw, ph, D, 1]` in one `Conv2d`),
          `chat::SampleVideo` extended with `Qwen3VLVideoProcessor` (2 fps,
          min 4 / max 768 frames, odd-frame last-repeat padding, `SmartResizeVideo`
          with `cap_pixels_per_frame`, `<t.t seconds>` timestamps and outer wrap),
          `engine::RotaryGrid` generalized to 3D `(t, h, w)`, wired into
          `EngineVision` / `service_request` for `video_url`. Pre-registered G3
          and G4 on `Qwen3.8-27B` + `qwen38-vision` against HF F32 truth
          ([bounds-p5c-qwen3vl.json](experiments/m35-p5-video/bounds-p5c-qwen3vl.json))
          pass on both `p5c-order.mp4` and `p5c-count.mp4` with every required
          control (`grey`, `dropped`, `reversed`) outside; `qwen38-vision`
          (recipe `kSeconds`, width `5120`, artifact-pinned in `VideoQualified`)
          is qualified while other 5120-wide towers (`clef-vision`) stay
          refused (`400`).
      - **Qwen3-VL vision tower** (27 layers, patch 16, 2×2 merge,
        interleaved M-RoPE): Qwen3.8 Flash Next (from M3), Qwen3.8-27B,
        Ornith 1.5, Bonsai-27B, Clef and Clef-flash. Images and video
        (2 fps frame sampling, text timestamps). Qwen-Image-2.1's edit
        mode uses the same family of tower for its reference images.
        *Slice P3b-1a (M-RoPE, landed 4251451f):* image rows placed by their
        merged grid through the engine and the runtime (`attention.dense`
        `rope_sections`, the qwen35 mapping's `rope.dimension_sections`;
        `Llm::Branch::BeginMediaPrompt` takes each span's grid, the
        branch's rotary map reaches prompt, decode, verify and mixed steps;
        QSA's fused prep turns each pair by its section). On Qwen3.8-27B
        Q4_K_M with llama.cpp mtmd's own encoder rows, the teacher-forced
        rows after two images are within bounds from mtmd's own spread
        ([report](experiments/m35-p3b1-mrope/README.md)).
        *Slice P3b-1b (the tower, landed 3e539765):* the `qwen3vl_merger` mmproj
        through the clip mapping (`conv.spatial` `paired`,
        `embedding.position` `side`, `rope.spatial` `vision`/`qkv`,
        `merge.spatial`), published as `qwen38-vision` with an encoder
        approval; `VisionLlm` passes each image's grid from the encoder's
        output (`EncoderGridOf`); image rows are causal, as mtmd decodes
        them; at most 2,304 cells (the GB10's measured fit; mtmd allows
        4,096). The tower's rows are within twice mtmd's own encoder spread
        on four images, the registered wrong-rotation control outside
        (blind); a half-pixel resize control is caught on three of the four.
        The chat route's teacher-forced scores pass every bound with the
        top-32 statistic floored at −20 nats (the orchestrator's protocol
        amendment, 2026-11-13, made after the unfloored statistic failed on
        one tail-token row: not blind), so image serving on Qwen3.8-27B is
        qualified ([report](experiments/m35-p3b1-tower/README.md)). Still open: the
        MTP drafter taking the target's map (media prompts keep refusing
        drafters; a vision LLM with one is refused at setup), the Q8_0
        mmproj (imports by the same mapping; not gated), the media chunk
        still raised toward an image's rows for causal-only towers
        (`media_rows`: a possible memory saving, since their rows may
        split across chunks), Qwen3.8
        Flash Next's QSA block keys under a rotary map (refused before any
        work) and video grids (P5). The published qwen35-family artifacts
        were re-imported with `rope_sections` (v1-ids.json, approvals).
      - **The other M3.5 encoders** as their pinned files carry them:
        - Gemma 4 26B and 31B, with images and video as frames; their
          image tokens are bidirectional on sliding layers only (images:
          slice P3a-3, in review, its encoder gate re-registered on
          quality and passed (v2), [report](experiments/m35-p3a-vision/README.md#p3a-3-gemma-4-26b-a4b-and-31b-gemma4v);
          large images qualified on the serving decode path with a
          downstream score in P3a-3c; video not started);
        - Gemma 3 4B (SigLIP; served with its LLM, slice P3a-2,
          [report](experiments/m35-p3a-vision/README.md#p3a-2-served-through-the-chat-route-d-129));
        - Llama 4 Scout (tiles);
        - Mistral Small 4 (Pixtral);
        - Muse Glimmer (images; its video is unendorsed);
        - MiMo-V2.6 (images and video; the pinned EXL3 build dropped its
          audio).
      - **DeepSeek V4 Flash Vision-Exp** (images; kept by the owner,
        2026-10-02, with V4.1 Flash's vision following in M4): V4 Flash
        0731 is text-only, and the vision model is a separate,
        continued-trained checkpoint whose GGUF and encoder sit in antirez's pinned
        repository. Its row-pair "N-layout" fits CSA compression.
      - **Qwen3-Omni encoders** (Clef-Omni, owner, 2026-10-09): the
        Qwen3-Omni thinker's vision and audio encoders, images, audio and
        video (2 fps, with its soundtrack when every video in the record
        has one). The talker and code2wav weights it ships are unused.
        Its thinker rotates by M-RoPE, so its audio rows need their own
        position rule beside the image grids (P3b-1a's `RotaryGrid` covers
        images only; P1b).
      - **Audio:** apart from Clef-Omni's, no pinned checkpoint keeps an
        audio encoder, so Gemma 4 E4B-it joins as the audio carrier
        (owner, 2026-10-02): 16 kHz,
        128 mels, 30 s per encoder window, sharing Gemma 4's tokenizer,
        template and vision. Longer audio is split into windows, not
        refused (D-102; [audio header bounds, 30s windowing, 128-mel features and WAV encoding](experiments/m35-audio-intake-and-windowing/README.md)).
        Slice P4, first part, in review: E4B's conformer (gemma4a) imported
        from the unsloth mmproj (`--component audio`, its clipped linears'
        bounds read at import) and run as an encoder stage of shared
        components, within transformers' own BF16 spread on every window
        (tower and host path); the log-mel features match transformers'
        extractor to 4.8e-7 ([report](experiments/m35-p4-audio/README.md)).
        The resampled path's tower-row gate (v2) is provisional: its filter
        was chosen after its bound was written, on the gate's own clips.
        Slice P4b, in review (served, one accepted exception: the card
        prompt's score on library at 44.1 kHz):
        E4B's decoder (F16e) and its tower as one model: chat
        `input_audio`, `/v1/audio/transcriptions` through the cohort with
        the model card's ASR prompt (model data), `llmp.audio`, audio
        prompts batched beside text ones without a cross-request leak.
        Gates run on main with X3 (`bounds-p4b.json`, `bounds-p4b2.json`):
        every WER gate, the 16 kHz and lights scores, the restored and
        continued turns, batched clips and the 41.5 s clip (one wrap)
        pass, and the resampled-score re-gate (`bounds-p4b3.json`) passes
        the resampler's quality 12 of 12 and the model path 11 of 12 (the
        accepted exception). Open: multi-sample precision spreads for
        future audio gates; audio beside images in one
        model (E4B's vision tower); the safetensors audio tower.
      - **Intake** on the chat route: Chat Completions `image_url`,
        `input_audio` and vLLM's `video_url`, inline data only, with
        remote URL fetching off by default. Byte, pixel, frame and
        duration bounds are set before decoding, derived from memory and
        the model's context (encoder tokens) rather than fixed counts,
        configurable, permissive by default (D-102). The image, audio and
        video decoders are chosen under D-017 and D-080, and they and the
        intake take the heavy path ([multimodal chat intake, data URI decode and context bounds](experiments/m35-multimodal-chat-intake/README.md)).
      - **MediaIn: one media intake layer on ffmpeg** (owner, 2026-11-13).
        libavformat/libavcodec become the decoder for images, audio and
        video (P5), and the MP4 writer for the generation routes. Built
        LGPL-only (`--disable-gpl`, no x264/x265), `--disable-everything`
        plus an allowlist: PNG, JPEG, WebP, HEIF/HEVC, AVIF (dav1d), GIF
        (first frame), TIFF/BMP, and P5's video and audio codecs; linked
        dynamically as a D-080 optional module, shipped by default, its
        obligations recorded (D-017). The copyleft-disabled profile keeps
        today's libjpeg-turbo and stb path for PNG and JPEG and refuses other
        formats with `400`. Bounds stay before decode (D-102); ffmpeg tracks
        its latest releases; our boundary into it is fuzzed. Decode is on the
        CPU by default, NVDEC (ffmpeg hwaccel) where measured faster: first
        check that NVDEC works on the GB10 under the current driver (rule 3),
        then measure it for video and for single HEIC/AVIF stills. The
        resize stays the reference processor's Pillow-compatible filter; a
        GPU resize (`scale_cuda`, NPP or our own kernel) is a later item,
        gated on every vision model's quality. ImageMagick is not used (its
        record on untrusted input). Encode time is dominated by the tower's
        attention, so encoder flash attention (VEncFA) comes first.
        *Images and audio landed* ([report](experiments/m35-mediain/README.md),
        D-136): FFmpeg 9.0.2 and dav1d 1.5.4 as the default-shipped module
        `media`, linked dynamically; WebP, HEIF (grids, clean aperture),
        AVIF, GIF, TIFF and BMP stills bit-equal to Pillow where lossless and
        as close to the encoders' input where lossy, through llmpalooza's own
        YUV conversion (swscale's failed the gate on odd sizes); MP3, AAC,
        FLAC, Opus and Vorbis counted exactly and decoded within memory and
        cancellation; PNG and JPEG unchanged (stb_image, libjpeg-turbo); the
        core profile refuses the rest with `400`; the boundary fuzzed (600 s
        ASan/UBSan, 2.25M inputs) and ISO-BMFF item tables checked before
        FFmpeg reads them. NVDEC works on the GB10 (H.264, HEVC, VP9, AV1)
        but lost to the CPU on the small clips measured and refuses stills
        under 144 px wide; decode stays on the CPU. Next: P5's video intake
        on this layer (its decoders and demuxers are built), a 1080p NVDEC
        measurement, and the MP4 writer.
      - **DocIn: document inputs** (owner, 2026-11-13; *DocIn-1 landed:
        step (1) on the Messages and Chat Completions routes; the Responses
        route does not exist yet, so its `input_file` part waits for it*).
        `src/chat/document_intake.{h,cc}` reads a plain-text document (text/*
        except HTML, JSON, YAML, XML, source by extension; well-formed UTF-8,
        no NUL, BOM dropped) and the two adapters
        (`api_messages.cc`'s `document`: `text`, `base64`, `content` sources
        with `title` and `context`; `api_chat.cc`'s `file`: inline
        `file_data`) emit it as one framed `<document>` text part of the turn,
        so every model reads it and the tokenizer counts it (the local
        templates take no `documents` variable). PDF, HTML, `url`/`file`
        sources, `file_id` and enabled citations refuse with `400`
        (`unsupported_content_type`). Tests: `DocumentIntake.*`,
        `MessagesRequest.ReadsTextDocumentBlocks`,
        `ChatRequest.ReadsTextFileParts` in `api_test`. **Open, in order:**
        **DocIn-2** PDF. *DocIn-2a landed (dependency lock, build and the
        extractor program; nothing serves PDF yet).* The optional source-lock
        module `pdf` (default on, D-080) holds PDFium at `1f02bc7d` (BSD-3-Clause,
        with AGG 2.3 recorded as `LicenseRef-AGG-2.3`) and eleven dependencies
        at their latest releases (zlib, Brotli's decoder, lcms2, OpenJPEG,
        FreeType under the FTL, ICU's common library without data, Highway,
        libyuv, abseil, dragonbox, fast_float; libjpeg-turbo from the core),
        built by our own CMake ([third_party/README.md](../third_party/README.md),
        [licensing.md](licensing.md)); PDFium has no CMake build, so the lists
        are its GN targets evaluated for Linux with V8, XFA and Skia off.
        `src/pdf/llmp_pdf.cc` builds `llmp-pdf`: one PDF on stdin, the text of
        each page on stdout (`llmp-pdf 1`, `page N BYTES`, `end N`; DocIn-2c made it `llmp-pdf 2`), bounds on
        input, pages, output and address space as arguments, Landlock and
        seccomp confinement before it parses, exit codes for bad, over-limit,
        encrypted and unconfinable input; smoke-checked against pdftotext on
        two generated pages. *DocIn-2b landed (PDF text on both routes; the gate's RTL finding is fixed in llmp-pdf).*
        The runtime starts `llmp-pdf` per PDF (`platform/process.{h,cc}`: pipes,
        killed and reaped when the client leaves, the SIGCHLD reaper leaves its
        child alone; `runtime/pdf_extract.{h,cc}`: located beside the runtime, never
        `--no-confine`, bounds from the request memory's remaining room and half
        the available memory, never 0, a signal exit counts as a passed limit);
        `chat/document_intake` reads its protocol strictly and frames one
        `<document>` per page with text (`<source>NAME, page N of M</source>`);
        the Messages `base64` `application/pdf` source and Chat Completions `file`
        part use it, an encrypted, damaged or text-layer-free PDF is a `400` that
        says so (no OCR), a passed bound a `413`, the core profile's refusal names
        `llmp-pdf`; the intake charge is decoded bytes plus the framed string;
        `file` parts outside user messages refuse on Chat Completions. `llmp-pdf`
        reorders right-to-left lines to logical order (PDFium reports the drawn
        order; `src/pdf/pdf_text.cc`, a reduced UAX #9). The package installs
        `llmp-pdf` in libexec with FreeType's credit line. Gate: [prereg, report and
        fixtures](experiments/m35-docin2b/README.md) against poppler's `pdftotext`
        in the pinned `llmp-pdf-reference` image; fuzz
        `benchmarks/pdf_fuzz.cc`. Tests: `PdfIntake.*`, `MessagesRequest.ReadsPdf*`,
        `ChatRequest.ReadsPdfFilePartsInUserMessagesOnly`, `RealPdf.*`,
        `RunCapturing.*`. *DocIn-2c landed (page images for vision models; pixel gate passes on all 14 pages against poppler's two back ends, Gemma 3 4B answers 5 of 5 from our pages as from poppler's).*
        `llmp-pdf` takes `--render-dpi`, `--max-image-pixels` and
        `--max-image-output` and, for each page, writes an `image N BYTES`
        record (protocol `llmp-pdf 2`) after its text: the page drawn on white by
        PDFium's own renderer (AGG and FreeType, already linked and audited: no
        new component or license, [licensing.md](licensing.md); the fonts a PDF
        does not embed come from PDFium's built-in set, the confined process
        reads no font file), its crop box with rotation, annotations included,
        shrunk to the pixel bound, as a zlib-compressed RGB PNG
        (`src/pdf/pdf_png.cc`; Apache-2.0, independent code). The runtime asks
        for it at 144 dpi (twice the 72 points to the inch, the hosted APIs'
        scale) and 4 Mi pixels a page when the request's model takes images
        (`chat::PdfImageScope`/`PdfModelScope`: the parse thread's model table and
        the request's `model`, read before its content), the PNGs' bytes bounded
        by an eighth of the request memory's room. Each page then becomes its
        `<document>` text (if it has any) followed by an image part holding the
        PNG in base64, on both routes (Messages `document` blocks, Chat
        Completions `file` parts), and goes through the same image intake, fit
        and tower as any image of the request; a PDF with no text layer is its
        images alone for a vision model (still the no-OCR `400` for any other),
        and a `tool_result`'s document stays text. A model without images gets
        exactly the DocIn-2b text. Tests: `PdfIntake.*`,
        `MessagesRequest.GivesAVisionModelPdfPagesAsImages`,
        `ChatRequest.GivesAVisionModelPdfFilePagesAsImages`,
        `RealPdf.DrawsPagesForAModelThatTakesImages`, the fuzz's drawn pages
        (`benchmarks/pdf_fuzz.cc`). Gate: [prereg, reports and fixtures](experiments/m35-docin2c/README.md)
        (pixel match against poppler's `pdftoppm` and `pdftocairo`, and a served
        vision model's answers from our pages against the reference renderer's).
        **Still open for DocIn-2:** (3) the Files API, (4)
        Office formats on demand, and the Responses `input_file` part.
        Original entry: today an Anthropic
        `document` block or an OpenAI `file`/`input_file` part is refused
        with `400`. Hosted APIs never show the model PDF bytes: each page
        becomes its extracted text plus, for vision models, a rendered page
        image. Build, in order: (1) plain-text documents (txt, md, csv, json,
        code: UTF-8, the template's document framing, counted tokens) on the
        Messages, Chat Completions and Responses routes; (2) PDF through
        PDFium (BSD-3/Apache-2), out of process with page, byte and render
        bounds from real resources (D-102): text per page for every model,
        page images through the tower for vision models, and an honest
        refusal for a text-layer-free PDF on a text-only model (rule 11);
        (3) a Files API (`file_id`, upload/retrieve) under the retention
        policy; (4) Office formats (DOCX, XLSX, PPTX) and HTML only on
        measured demand (LibreOffice headless is MPL, pandoc GPL). Citations
        may follow (1) and (2). Gate against the provider behaviour: page
        text equal to PDFium's extraction, page images through the same
        preprocessing as image inputs; fuzz the converter boundary. Media
        stays with MediaIn.
      - **VEncFA: flash attention for encoder towers** (owner, 2026-11-13;
        *measured, not adopted*: [report](experiments/m35-vencfa/README.md)).
        The towers' bidirectional attention ran on GGML's maskless MMA flash
        attention with F16 K/V: 2.3 to 3.3 times faster on the GB10 (0.47 s
        against 1.09 s at 1,024 cells, 1.47 s against 4.79 s at 2,304, 3.86 s
        at 4,096; RTX 3080 Ti 1.85 s at 4,096) and no longer bound by the
        int32 score stride. It fails two quality gates against independent
        truth on the GB10 (Gemma 4 31B tower min row cosine 0.9753 against
        0.9851, main 0.9916; Clef BF16 image case 0 0.00121 against 0.001,
        main 0.00076), because the kernel also rounds Q and P to F16. No
        evidence record is accepted, so the default stays exact and the image
        cap stays 2,304 cells. Landed and inert: `kEncoder` evidence,
        grants for typed pipelines (a bug fix), the `f16_attention_operands`
        pattern, D72 kernel instances, the maskless capability, and the
        media decode/resize/tower counters.
      - [x] **VEncFA-2: encoder flash attention that keeps Q and P in F32.** *(carried to M3.7 W7 — see §M3.7)*
        A flash path whose Q and softmax P stay F32, for example GGML's
        fattn-tile kernel at F32 precision reading F16 K/V (D72 included),
        re-gated on the same towers (Gemma 4 31B and 26B, Gemma 3, the Qwen
        tower against transformers float32, Clef BF16) and on speed against
        the exact path. It lifts the 2,304-cell cap to mtmd's 4,096 if it
        passes. An option, not a requirement: an opt-in per-alias mode for
        the measured F16 path (rule 11: quality-for-speed trades are per
        alias, off by default).
- [x] **Decision models over the Jev API** (D-101, the owner, *(M3.5 closed: Clef, Clef-Flash, and Clef-Omni text/vision/audio served on `/v1/systemone`)*
      2026-10-02; *Clef-Flash and Clef served (slice P1): `EngineDecision`
      over the decision-head components (`src/components/decision_head.cc`,
      mapping `src/spec/mappings/clef.cc`), the backbone's output-head rows a
      borrowed weight, concurrent requests to one model gathered into one
      batch; BF16, Q4_K_M and Q8_0 of both match upstream PyTorch and
      llama.cpp's own `/v1/systemone` within bounds from the references'
      variance (Clef-Flash's GGUFs against per-request bounds-v4, registered after v2 failed Q8_0: an accepted exception), batches equal solo, and the TypeSafe SDKs work
      unmodified ([P1 report](experiments/m35-p1-clef-decision/README.md)).
      Batched records' prompt chunks join, at most 2,048 rows a joined step
      (slice J1c, [report](experiments/m35-j1c-qwen35-joined-adopt/README.md)).
      A batch of 4 takes 0.69 to 0.85 of the time of its records in turn,
      and every member is within its quality bound against the reference.
      Three accepted exceptions (owner and orchestrator, 2026-11-05):
      - Clef-Flash Q4_K_M request 2 joined at 0.00215, against 0.00205
        alone;
      - peer-length bit-equality became a quality check;
      - `|batched − solo|` is printed, not gated.

      Slices J1 and J1b measured joining and did not adopt it.
      Slice P1c, in review: records take `images` (an `encoder` on the
      composition's entry: the repository's BF16 mmproj); records equal
      upstream's; every image case of all six arms (Clef-Flash and Clef, BF16,
      Q4_K_M, Q8_0) passes solo and batched, a text-only control outside every
      bound ([P1c report](experiments/m35-p1c-clef-images/README.md)). The
      tower check found the native Qwen3-VL tower equal to transformers' float32
      tower at every stage (the 48 x 48 table resize exact); Clef BF16's earlier
      miss was upstream's own BF16 tower, so its truth is now upstream with a
      float32 tower and TF32 off. Owed from P1c, P1 items: Clef-Flash Q8_0's
      text record on main's Q8_0 text path (0.0073 against 0.0033; native
      0.0094 from upstream, llama.cpp 0.0023; bit-equal with and without the
      encoder); the pinned reference image runs "float32" in TF32 (RE-071), so
      Clef-Flash's fp32 truths (P1 text and P1c images) and Clef's BF16 truths
      are re-gated with `--no-tf32` goldens (new P1 text set and image set;
      Clef BF16's text record already misses the TF32-off truth, 0.0184 against
      0.0103). Open from P1c: Clef-Flash image records 1.3 to 1.6 times the
      references' time (D-085 failed, open item), the encoder up to 53% of a record (0.28 s
      for wide-a's 1,680 patches, the same on Clef; compare with mtmd's encode
      of the same image, attention over the patch grid the lead); a
      decision-specific fit (upstream's `Qwen2VLImageProcessor`: 64 to 16,384
      cells, stretched; native is mtmd's); the image decode at prepare is not
      cancellable.
      Open: Clef-Omni (P1b: `qwen3_omni_moe` text thinker + `clef_omni_decision` head imported
      and running on GB10, exact tokenization/top-1/batching/isolation, 1.90× C4 batching win,
      [P1b report](experiments/m35-p1b-clef-omni/README.md); open: cases 1/3/4 exceed 0.015
      bound at 0.0192/0.0609/0.0286, solo 1.19–1.82× slower than upstream BF16, DeepStack
      vision + audio encoders refused 400); an explicit 262,144 context refuses at setup (the
      default, twice the record's `max_length`, serves); Clef-Flash's GGUFs carry a fixed ~11 ms a request (11 to 16% behind llama.cpp at 142 to 258 tokens; `ReleaseIdleState`, the token stage's request and the head), owed*;
      owed speed debt (D-085): the
      Clef-Flash backbone's D256 attention at 4 query heads a KV head runs
      GGML's vector kernel for prefill until its grouped MMA instance is
      built and measured against llama.cpp): `POST /v1/systemone`, wire-compatible with TypeSafe's
      Jev/SystemOne OpenAPI spec, which the TypeSafe SDKs, gateways and
      Workers AI's Clef share.
      - **Test models:** `Cloudflare/clef` (Qwen3.8-27B backbone) and
        `Cloudflare/clef-flash` (Qwen3.5-9B backbone), each with a joint
        schema head of about 125M parameters, and `Cloudflare/clef-omni`
        (owner, 2026-10-09: Qwen3-Omni-30B-A3B mixture-of-experts thinker
        with vision and audio encoders, the same kind of joint schema
        head; states may carry text, JSON, images, audio and video).
      - **Decision program:** one prefill with no retained state. The head
        reads every position's final-norm hidden state and the output-head
        rows of each option's tokens. It answers all of a request's
        questions jointly, with images and videos as Clef accepts them.
        Independent requests to each decision model batch internally,
        including the joint head, without requiring a batch API route
        ([CLEF prompt/span assembly, joint schema head and ragged multi-request execution](experiments/m35-clef-decision-head-and-execution/README.md)).
      - **Wire behavior:** confidence follows TypeSafe's published
        formulas; Clef's reference reports the top probability instead,
        and that difference is recorded ([Jev /v1/systemone route and confidence formulas](experiments/m35-jev-systemone-api/README.md)).
      - **Intake bounds** (D-102 revises D-101's starting bounds): no
        question, option, level or image counts (Workers AI's 1–64 questions
        and 4 images are not adopted; the 2–255 option and 2–10 level ranges
        were dropped in P1, since upstream has none); image bytes and pixels follow memory
        and the context, as the chat route's media do ([Jev /v1/systemone route and confidence formulas](experiments/m35-jev-systemone-api/README.md)).
      - **Clients:** the TypeSafe Python and JavaScript SDKs, unmodified,
        pointed at llmpalooza by base URL.
- [x] **Media generation routes** (D-101, the owner, 2026-10-02; *`Qwen-Image-2.1` *(M3.5 closed: `/v1/images/generations` Qwen-Image-2.1 + Ming-Image-0.1-Design, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/videos` LTX-2.5 & MiniMax-H3 served; audio-VAE & remaining video/image breadth in §M3.7 W7 / §M3.8)*
      generation (`n` images, seeds base + i: slice C8-N, 2026-11-20) through `/v1/images/generations`, `/sdapi/v1/txt2img`,
      chat `message.images`, `mcp-media`, and funded HTTP parsers/lifecycle are wired end-to-end;
      `/v1/images/edits`, `/sdapi/v1/img2img`, and `Server::Start`
      artifact runner registration for speech, transcription, and video models remain open
      under `C8`*):
      - **Image batching:** Qwen-Image-2.1 and
        Ming-Image-0.1-Design join compatible phase work across requests,
        including generation and edits where supported, under the
        concurrency requirement above. Latents and random-number state
        belong to each request; cancelling one retires its work without
        cancelling its peers ([Ming-Image composition, MiniMax-H3 video grids and multi-request phase cohort batching](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)).
      - `POST /v1/images/generations` and `/v1/images/edits` for
        Qwen-Image-2.1, in OpenAI's shape with vLLM-Omni's diffusion
        fields. Edits take reference images and a mask ([media generation HTTP routes](experiments/m35-media-generation-routes/README.md)).
      - **Ming-Image-0.1-Design** (owner, 2026-10-03), a second
        text-to-image model to flesh out the image pipelines and API
        ([details](m35-families.md#generative-media-video-and-image), [composition inspection and flow-match schedule](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)):
        a 6B DiT conditioned by a Bailing MoE multimodal encoder
        through a Qwen2 1.5B connector, and Qwen-Image's
        VAE with four channels, so it generates RGBA. Through
        `/v1/images/generations`, including OpenAI's
        `background: "transparent"`. Size, step count, guidance and seed
        are the caller's per request (OpenAI's `size`, vLLM-Omni's
        diffusion fields), as for Qwen-Image; the card's defaults (12
        steps, CFG 1.0, 2,048² or 1,024²) are the defaults and the tested
        points, not limits. Sizes are adjusted, not refused (owner,
        2026-10-03), as diffusers and vLLM-Omni do: a width or height
        that isn't a multiple of the model's granule (16 here) is
        rounded down to one (at least one granule), so an invalid size
        matches the reference engines' output; a size past the model's
        maximum (a side limit or a pixel-count limit, whichever binds)
        is first scaled down by one factor for both sides, keeping the
        aspect ratio. The image comes back at the size generated, and
        the adjustment is logged. Only malformed or non-positive values
        are refused. The same rule applies to every image model's
        routes ([size adjustment, rectangular 3-axis RoPE, RGBA PNG and header bounds](experiments/m35-image-size-and-media-intake/README.md)). Its components run as one composition (D-089), sharing
        the image phases, VAE and route code with Qwen-Image's rather than
        a second pipeline.
      - `/v1/videos` asynchronous jobs for MiniMax H3 text-to-video and
        image-to-video, on D-041's job machinery, with generated media kept
        only until fetched or expired. A completed MP4 the request memory
        cannot hold now fails its job (`VideoJobStore::CompleteJob`); P8
        makes it spillable instead: written to a private spill file with the
        job's retention, served from it, and in the reclaim order as
        persistable state (from MediaAPI, which had no video producer to
        test it against) ([HTTP routes and async video jobs](experiments/m35-media-generation-routes/README.md), [MiniMax-H3 33B DiT, video/audio VAE config and 3D spatio-temporal/40 Hz audio token grids](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)).
      - `/v1/audio/speech` on three text-to-speech testbeds (owner,
        2026-10-02; Qwen3-TTS added 2026-10-09; *HTTP route and funded parser are implemented; the standalone CPU reference/config helpers (including the English phoneme rule table) were removed in slice 0g; no speech pipeline exists and production `/v1/audio/speech` returns `400` until declarative speech components and `Server::Start` runner registration land under `C8`*: [speech TTS pipelines, English phoneme rule table, voice cache and priority streaming](experiments/m35-speech-tts-pipelines/README.md)):
        - **Breeze-TTS-2:** 3.47B in BF16. A T5Gemma2 text encoder (26
          layers), a Qwen3 backbone (28 layers, 2048 wide), a depth
          decoder over 16 codebooks and a Mimi-style codec at 24 kHz.
          It does voice design from instructions, and voice cloning from
          a reference clip, which goes through the codec's encoder.
          Classifier-free guidance doubles its rows. Streaming output.
          *P6b + APPR-TTS done (2026-11-23):* 0.0% WER vs upstream; exclusive
          `--gpu` speed gate `appr-tts-speed2` on `spark` passed (4.096 s vs
          11.687 s, 2.853× wall / 1.581× RTF faster); approved as `breeze-tts-2`
          (`a3a1d35b…`) in `SpeechApprovals()` ([P6b](experiments/m35-p6b-breeze/README.md)).
        - **Kokoro-82M:** StyleTTS 2 with an ISTFTNet vocoder and a
          PL-BERT encoder, over misaki phonemes, with 54 voice packs, at
          24 kHz. Its weights and voices are PyTorch pickles, so import
          reads them without executing them. misaki's grapheme-to-phoneme
          step runs natively, with no interpreter in serving (D-010); its
          espeak-ng fallback is GPL and belongs in the optional copyleft
          tier (D-080). *P6c + P6c-SPEED + P6c-TF32 done (2026-11-23):* exact-FP32
          0.0% WER & 0.98351 log-STFT cos vs `kokoro 0.9.4` (`p6c-tf32-qval1`);
          folded exclusive `--gpu` speed gate `p6c-tf32-speed3` on `spark` passed
          (`40.59 ms` vs `41.50 ms` upstream, `0.978×` / `1.023×` faster, D-085
          PASS); approved as `kokoro-82m` (`fb4c2405…`) in `SpeechApprovals()`
          ([P6c](experiments/m35-p6c-kokoro/README.md)).
        - **Qwen3-TTS** (Apache-2.0, ungated; pinned at bring-up, the
          commits current on 2026-10-09 recorded here): a talker LLM that
          emits 12 Hz codec codes (about 83 ms of audio each) and a
          lightweight code-to-wave decoder, `Qwen/Qwen3-TTS-12Hz-0.6B-Base`
          (`5d839924`) and `-1.7B-Base` (`fd4b2543`) with voice cloning,
          `-0.6B-CustomVoice` (`85e237c1`) and `-1.7B-CustomVoice`
          (`0c0e3051`), `-1.7B-VoiceDesign` (`5ecdb673`), and the codec
          `Qwen/Qwen3-TTS-Tokenizer-12Hz` (`7dd38ad4`). Qwen3-Omni (Clef-Omni)
          ships the same kind of talker and code2wav, so the components
          are shared. Realtime voice is a target, after
          [Qwen TTS latency](https://www.storminthecastle.com/posts/qwen_tts_latency/?v=3)
          (owner, 2026-10-09; vLLM-Omni on an RTX 5090: 47–64 ms to the
          first audio chunk, 54–68 ms with a cached cloned voice):
          - time to first audio (request to first audio chunk) is
            measured and reported beside the real-time factor;
          - the first chunk is one codec frame, decoded as soon as the
            talker emits it with priority over steady-state work; later
            chunks grow for throughput. Talker and decoder interleave in
            the one runtime process (D-005), with no inter-process hop;
          - every graph the first request needs is captured and warmed
            before the model reports ready, so no request pays capture
            or tuning (the article's warmup run took 781 ms);
          - speaker embeddings (and reference codec frames for in-context
            cloning) are computed once per voice and cached, and voices
            can be added without a restart (per-request encoding of a 5 s
            clip costs 50–80 ms, about doubling time to first audio);
          - *inherited from C7 (2026-11-12):* the voice cache and the
            refusal already exist (`runtime/voice.h`); P6a sets
            `ModelInfo.speech` for a served speech model in
            `NodeBackend::Models()`, binds the model's real speaker
            encoder and reference codec through
            `EngineSpeech::voices().SetEncoders` with its `CloningNeeds`
            (Qwen3-TTS: the defaults), calls `VoiceCache::Resolve` for a
            request's reference, and wires `VoiceCache::bytes()` and
            `Trim` into the reclaim order; and charges the reference's
            WAV-to-PCM decode peak (raw samples plus mono F32, and any
            resample) to the request memory where `VoiceReference.pcm` is
            built, since the parser charges only the decoded WAV bytes
            (MediaAPI);
          - client playback buffering and resampling stay the client's
            (the article's clicks and artifacts were playback, not
            synthesis) and are documented for client authors.
          - *P6a-1 done (2026-11-14):* the codec decoder (code2wav) as a
            typed stage of shared components (`lookup.codebook`,
            `conv.causal`, `conv.transpose`, `snake.beta`, `scale.channel`,
            `mask.causal`), imported natively with `--component codec`,
            gated on the GPU against qwen-tts F32
            ([m35-p6a-qwen3-tts](experiments/m35-p6a-qwen3-tts/README.md)),
            within 1.10x of upstream's F32 CUDA forward on every clip and a
            batch of four (0.95–1.02) through the new implicit-GEMM and
            polyphase 1-D convolutions (`llmp.conv1d.gemm`,
            `llmp.conv_transpose_1d.gemm`).
          - *P6a-2a done (2026-11-14):* the talker's summed input rows as
            a shared component, `embedding.sum` (a table's row, a stack of
            equal tables' rows and a projected text row through a
            two-layer MLP, summed; ids the caller's side rows, a negative
            id adding nothing), tested against its scalar reference on the
            reference executor and in the catalog cases; the inner-loop
            design (an unrolled per-frame graph, its K/V graph values) and
            the gates pre-registered
            ([prereg-talker.json](experiments/m35-p6a-qwen3-tts/prereg-talker.json))
            before any talker run (engine-components.md, "Speech talkers").
            Owed in P6a-2b: the `qwen3_tts` talker mapping (a Qwen3 decoder
            with QK-norm and interleaved MRoPE whose sections all read one
            position; no Qwen3 dense mapping exists yet) and its native
            import from the CustomVoice checkpoint (the code predictor's
            tables and heads stacked by `{expert}`), the side-row ids
            plumbed from `Branch` to `StepRequest::side_rows` (the engine
            already checks them per component: absent terms and each
            table's rows), prefix and continuation keys that hash the side
            rows (or no reuse for such a stage), the inner
            loop, the prompt as upstream builds it (role, control, speaker
            and first-text rows; the trailing text rows one a frame), EOS
            and the suppressed control range (codes 2048..3071 but EOS),
            sampling with upstream's repetition penalty (refused today),
            the 16-codebook edge and the route, then the gates.
          - *P6a-2b done (2026-11-14):* the talker's mapping,
            `qwen3_tts` (`spec/mappings/qwen3_tts.cc`): a Qwen3 decoder of
            the shared components (QK norms, NEOX rotation recording the
            interleaved M-RoPE sections 24/20/20, which one position on
            every axis reduces to NEOX), `embedding.sum` rows with the code
            predictor's 15 tables gathered by `{expert}` into one resident
            `[width, 2048, 15]` weight, the codec head as the output; all
            five archived 12 Hz talkers normalize to it (0.6B/1.7B,
            CustomVoice/Base/VoiceDesign; `ImportQwen3TtsTalkerTest`) and
            the 0.6B CustomVoice imports whole on spark. The stack is no
            longer a row table (the artifact's row tables are matrices).
            No talker step has run against upstream. Owed in P6a-2c, in
            order: the side ids from a serving branch to
            `StepRequest::side_rows` and reuse keyed on them (or none for
            such a stage); the code predictor's stage (its 5 layers, the
            1.7B input projection, its 15 heads stacked by `{expert}` and a
            head chosen by sub-step) and the unrolled inner-loop graph; the
            upstream prompt, EOS and the suppressed control range; the
            16-codebook edge, `ModelInfo.speech` and the route; then
            prereg-talker.json's gates.
          - *P6a-2c part 1 done (2026-11-15):* side IDs from a serving branch
            (`engine::SegmentWork::side`, sliced from `PromptWork::side` per chunk;
            `Llm::Branch::BeginSidePrompt`, fresh and reusing no prefix, the only
            prompt such a model takes; `embedding.sum` is `side_caller`, so a step
            without them is refused); the talker served as a turnless `Llm` (its
            kept vocab.json/merges.txt read as Qwen2's fast tokenizer,
            `tokenizer::ReadHfSlowTokenizer`); prereg-talker.json's teacher-forced
            first-code gate passes on the 0.6B CustomVoice against qwen-tts F32
            (`qwen3_tts_talker_gpu_test`; the rows upstream sums rebuilt from the
            side IDs to 1.2e-7; agreement 0.96 to 1.00, mean KL 1.3e-5 to 2.1e-5
            against BF16's 2.7e-4 to 4.8e-4;
            [README](experiments/m35-p6a-qwen3-tts/README.md)). Owed next, in
            order: the code predictor's stage and per-frame inner loop (its
            teacher-forced codes 1..15 against the same truth's `cp` logits), the
            upstream prompt built from text (its control IDs are auxiliary keys
            today, not stored), generation feeding each frame's side rows, EOS and
            suppression, the `kTokens` edge, `ModelInfo.speech` and the route,
            then the remaining gates.
          - *P6a-2d part 1 done (2026-11-15):* the code predictor as a typed
            stage, `qwen3_tts_predictor` (`--component predictor`; engine-components.md
            "Speech talkers"), reading the talker's post-final-norm tap (hidden prompts
            take side IDs) and the frames' codes; teacher-forced codes 1..15 pass
            prereg-talker.json's gate on all four clips against qwen-tts F32 (agreement
            0.974 to 0.986 against BF16's 0.929 to 0.961, mean KL 1.2e-4 against
            BF16's 2.2e-3 to 2.4e-3; `qwen3_tts_predictor_gpu_test`). Owed next, in
            order: the port codes' range check, the per-frame generation loop (one
            run of the stage a step, or the unrolled graph), frames on the images
            axis (the mask is O(F^2)), the prompt from text with stored control IDs,
            generation feeding side rows, EOS and suppression, the `kTokens` edge,
            `ModelInfo.speech` and the route, then the remaining gates; the 1.7B
            projection is mapped but not imported.
          - *P6a-2e part 1 done (2026-11-15):* the P6a-2d review's serving
            fixes and the prompt from text. Every batch's port codes are
            range-checked per codebook index before the graph (code 0 below the
            codec table's 3072 rows, codes 1..14 below 2048), the installed
            layout's path included (the codec's request check had been skipped
            there); the predictor attends per frame (`attention.spatial`'s
            `blocks`: scores `[16, 16]` a frame, the mask one frame's), so a
            frame's cost no longer grows with the batch's frames; unequal
            talker and predictor `num_code_groups` are refused at import. The
            upstream streaming CustomVoice prompt is built from text
            (`chat/speech_prompt.h`; its control IDs read and range-checked from
            the checkpoint's `config.json`, which the talker artifact keeps), every prompt row of the
            four clips equal to upstream's (`speech_prompt_models_test`). The
            teacher-forced codes 1..15 gate still passes per frame (agreement
            0.974 to 0.990 against BF16's 0.929 to 0.961, mean KL 1.1e-4 to
            1.2e-4 against 2.2e-3 to 2.4e-3; a two-clip batch the same). New gates: causal independence from
            later codes (bit for bit), a two-clip batch passing the gate with no
            cross-request leak, codes past their codebook refused. Owed next
            (P6a-2f), in order: the generation loop (talker decode steps carrying
            side rows and exporting their final-norm row, the predictor's 15
            sub-steps, EOS and suppression, a preempted side prompt resuming or
            refused), the `kTokens` edge into the codec, `ModelInfo.speech` and
            `/v1/audio/speech`, then the free-running, log-mel, WER, speed and
            invariant gates of prereg-talker.json.
          - *P6a-2f part 1 done (2026-11-15):* free-running greedy frames
            (`EnginePipeline::RunFrames`; engine-components.md "Speech talkers",
            the frame loop): talker side steps (`Llm::Branch::BeginSideStep`, its
            live history continued whole or refused, restored if spilled; a
            side-caller model reuses no shared prefix or peer pages) whose last
            chunk is a `hidden_logits` segment (code-0 logits and the predictor's
            tap row from one head), code 0 chosen on the host (2048..3071 but EOS
            suppressed, EOS refused before frame 2, the repetition penalty over
            generated codes only), the predictor run once a code; requests batch
            (their steps joined, the predictor's runs over the batch).
            prereg-talker.json's new free_running_codes gate passes on all four
            clips (every first difference from upstream F32's frames a near-tie:
            F32 gap 0.004 to 0.029 against BF16's 0.27 to 0.37 on that row on the GB10;
            [README](experiments/m35-p6a-qwen3-tts/README.md)); a two-clip batch
            passes and repeats bit for bit. Greedy only. Owed next (P6a-2g): the
            `[16, frames]` `kTokens` edge into the codec (the frame loop's typed
            stage and the codec in one pipeline), `ModelInfo.speech` and
            `/v1/audio/speech` with the runtime reading config.json's controls,
            sampling, >300 frames refused or chunked, then the end-to-end
            log-mel, Whisper WER and D-085 speed gates (the predictor's per-code
            runs are 84% of a frame's wall on the GB10: the unrolled graph is the lead).
          - *P6a-2g (2026-11-15):* end to end on `/v1/audio/speech`
            (engine-components.md "Speech talkers"; runtime-serving.md
            "Speech"): the `kTokens` edge of a speech pipeline's frames into
            the codec (typed segments of one executor), `llmp import
            --speech-codec` composing talker, predictor and codec,
            `EngineSpeech` reading the talker artifact's `config.json` and
            `generation_config.json`, upstream's sampling (seeded,
            reproducible from its key) and repetition penalty, upstream's
            300/25 chunked decode, requests batched (the predictor one owner
            of the batch's rows), `ModelInfo.speech`, room relief (talker
            state and predictor/codec install or run refusals relieved and
            rerun while the batch gets further, else `503`). GATES (see the
            [README](experiments/m35-p6a-qwen3-tts/README.md) P6a-2g section):
            quality PASS (log-mel, greedy and sampled ASR vs qwen-tts BF16);
            speed (D-085 RTF within 1.10x) FAILS: C1 0.92 to 1.16x, C2 1.23 to
            1.47x, C4 1.37x, so parity is not claimed.
            Owed after it: ~~speed parity~~ (done in P6a-2h, below; the
            codec's batched decode growth stays open), the non-streaming prompt (upstream's
            `generate_custom_voice` default), a test of the room-relief
            rerun (talker state, predictor and codec install/run refusals
            are relieved and the batch rerun while it gets further, else
            503; no test reaches that loop yet: it needs a seam around
            `NodeBackend::SynthesizeSpeechBatch`), a charge of the batch's
            waveform bound before it runs (charged after decode now), a
            left member's partial frames still decoded, separate sampling
            parameters for code 0 and codes 1-15 (one set shared), the
            codec config found by its typed role rather than a role string,
            an HTTP-socket test of the route, joining requests at frame
            boundaries, TTFA (streaming audio), Base cloning, the 1.7B and
            VoiceDesign checkpoints.
          - *P6a-2h (2026-11-16):* the code predictor as one unrolled device
            graph a frame (`qwen3_tts_predictor.cc`: step g runs its layers
            over the frame's first g + 2 rows and head g; `sample.rows` draws
            code g + 1 on the device and `lookup.chosen` feeds it to the next
            step), one typed run a frame instead of 15. GATES ([README](experiments/m35-p6a-qwen3-tts/README.md)
            P6a-2h section; spark-b): quality PASS unchanged bounds; speed PASS
            in every cell: ours/upstream RTF 0.67 to 1.03x (bound 1.10),
            main/ours 1.09 to 1.59x (speed-only bound 1.05). Device-drawn codes
            1..15 change same-seed sampled audio; speech stores need re-import.
            A typed stage's compiler payment is trimmed to what its graph keeps
            (`ExecutionMetadataAllowance::Trim`; the 264 MB compile bound was
            pinned for the node's life and broke the 8 GB chunked-decode test).
            Still open in P6a: the talker's execution (its mapping landed in
            P6a-2b), the per-frame code-predictor loop, the 16-codebook `kTokens`
            edge into the codec (which must refuse codes past the codebook
            size), the speaker encoder and reference codec for Base
            cloning, route registration (`ModelInfo.speech`), TTFA and the
            voice-cache wiring, and serving the 1.7B and VoiceDesign checkpoints;
            inputs beyond 300 frames: upstream's decode() chunks at 300
            frames with 25 frames of left context; a T > 300 case
            (geometry growth, mask, rope) and the chunking choice are owed
            before the route serves.
      - Stable Diffusion WebUI's `/sdapi/v1/txt2img`, `/img2img`,
        `/sd-models` and `/options` over the same pipeline, for Open
        WebUI, SillyTavern and LibreChat. *HTTP routes and `/sdapi/v1/txt2img` (`batch_size * n_iter` images, `all_seeds` reported),
        `/sd-models`, and `/options` wired end-to-end (`ParseSdWebUiRequest`,
        `FormatSdWebUiResponse`, `FormatSdModelsJson` and `FormatSdOptionsJson` in
        `src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`,
        `src/runtime/api_server.{h,cc}`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md));
        `NodeBackend::GenerateImages` explicitly refuses `/sdapi/v1/img2img` (`image_edit_unsupported`)
        until edit diffusion execution is wired under `C8`.*
      - Images in chat responses (OpenRouter's `message.images` and
        `delta.images`, D-046), so a chat request to an image model
        returns its image. **Done 2026-10-31** (`CompletionJson` `images` parameter and `ImageChunkJson` in `src/runtime/api.{h,cc}` and `chat_image_route` in `src/runtime/api_connection.cc` / `src/runtime/api_dispatch.cc`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)).
      - `POST /v1/audio/transcriptions` on the audio carrier, in OpenAI's
        shape, for voice input in Open WebUI and LibreChat. *Route and funded parser implemented, `Backend::TranscribeAudio` refuses every model with `400` (`src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `src/runtime/service_backend.cc`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)); `Server::Start` audio-carrier runner registration remains open under `C8`.*
      - An optional **MCP media server**, a separate process calling these
        routes. It is how coding agents whose built-in image generation
        cannot point at a local server mix generated images into chat:
        Claude Code, OpenCode, Codex, Gemini CLI, and Antigravity where it
        accepts the server. Open WebUI and LibreChat call the routes
        directly, and Codex's own image tool is tried against them too.
        **Done 2026-10-31** (`llmp mcp-media`, `HandleMcpMediaMessage`, `RunMcpMedia`, and `DefaultHttpTransport` in `src/cli/mcp_media.{h,cc}` and `src/cli/cli.cc` exposing `generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, and `get_video_status` over JSON-RPC 2.0 MCP stdio; [report](experiments/m35-mcp-media-server/README.md)).
- [x] **Resident only.** Demand-paged experts stay M7's; M7 keeps its daily-driver usability work and builds on the families brought up here. [Record](m35-record.md#plan-entry-resident-only).

**Exit criteria**, per approved family and form (MoE, dense). D-101's
decision and speech models meet their own criteria below in place of
the correctness, speed and long-context ones:

After each new model or quantization is integrated, run and record a matched
quality and performance comparison against its pinned same-format reference
engine (owner, 2026-10-04). The final comparison covers the production solo
and optimized batched paths and gates supported status under the criteria
below.

Use TensorFold as an additional competitive performance target, checking its
current upstream revision for each comparison or optimization task and freezing it under
[reference comparisons](reference-comparisons.md) (owner, 2026-10-04).
Same-format correctness oracles remain required; cross-format
TensorFold comparisons report speed, memory and separate quality controls.

- **Correctness:** greedy tokens match the same-format oracle except
  near-ties, under the recorded-first noise bound; perplexity within a few
  percent; speculation, where present, meets M3's speculation criteria.
  *Evidence so far (M3.5 in progress):* Qwen3.8 MLX 4-bit achieves 32/32
  Teacher32 argmax match with TensorFold MLX 4-bit after `mlx_norm_fix`
  and frontier argmax `93788` ([quality report](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md));
  causal isolation proved prefill activation quantization is the sole driver of
  the previous row-29 margin; the U3 checkpoints' same-format quality pairs are in the U3
  report; AWQ/GPTQ and the legacy families (Phi-3.5, Command-R, Bonsai) have no real-weight
  reference comparison yet, and the tripwire library is exercised by unit tests only
  ([tripwires](experiments/m35-quality-tripwires/README.md),
  [U3 quality](experiments/m35-u3-quality/RESULTS.md),
  [legacy qualification](experiments/m35-legacy-and-bonsai-qualification/README.md)).
- **Speed and memory** (D-085): prefill and decode at least as fast as the
  same-format reference, at 8K and at depth; report peak memory and permit
  worthwhile speed or quality benefits to use more than the reference when
  the complete workload safely fits (owner, 2026-10-13).
  *Evidence so far (M3.5 in progress):* Qwen3.8 selected 47,172-ID Q4_1 MTP drafter
  saves 166.0 MB (68.75%) of draft-head memory and beats BF16 across all cohorts
  (C1 −1.17%, C2 −0.78%, C4 −1.47%), matching TensorFold C1 total generation
  to within +0.11% ([remeasurement](experiments/m35-qwen38-selected-draft-head-remeasure/README.md));
  Humming D-085 screening rejected external kernels trailing CUTLASS 79d and MMVQ
  ([humming screen](experiments/m35-humming-screen/README.md)).
- **Long context:** M3's scaling criterion applies to the family's
  maximum context on one Spark, with any architectural floor measured and
  named. Dense global attention's per-token KV read is such a floor.
  *Evidence so far (M3.5 in progress):* Phi-3.5 LongRoPE short/long factor tables and dynamic scaling
  factor qualified on real checkpoints ([longrope](experiments/m35-legacy-longrope-parallel-layernorm/README.md),
  [legacy qualification](experiments/m35-legacy-and-bonsai-qualification/README.md));
  DeepSeek and Qwen 32K context scaling floors verified under continuous batching
  ([matched 32K](experiments/ds4-matched-32k/README.md), [long context](experiments/long-context/README.md)).
- **Swap:** each family swaps A→B→A with an M3 model within M3's swap
  goals, exact on return.
  *Evidence so far (M3.5 in progress):* A→B→A model switches preserve conversation state with
  bounded memory retention and bit-exact state restore
  ([fast swap](experiments/fast-swap/swap.md),
  [near-8K swaps](experiments/gemma-near8k-swaps/README.md),
  [M3 final swap](experiments/m3-final-swap/README.md)).
- **Concurrency:** with batching on, single-stream prefill and decode stay
  within noise of M3's. Aggregate decode throughput rises with the
  number of concurrent requests (reported at 1, 2, 4, 8 and 12, against
  ds4's batched serving and vLLM where they run the same model and
  format). Each request's greedy output equals its output when run
  alone, except near-ties. Forked branches share their prefix state
  without copying it until they diverge.
  *Evidence so far (M3.5 in progress):* continuous batching with compatible cohort grouping,
  starvation-bounded aging, and copy-on-fork shared-prefix trees preserves solo
  greedy outputs and scales throughput ([concurrent batching](experiments/m35-concurrent-batching-and-fork-scheduler/README.md),
  [shared prefix reuse](experiments/m35-shared-prefix-reuse/README.md),
  [Qwen2 C1/C2/C4 batching](experiments/m35-u7e-qwen2/README.md)).
- **Host token memory:** the native token-history task above is complete.
  Session, retained-history and snapshot vector capacities are charged
  for their full lifetime; under a small budget, growth refuses or
  reclaims before allocation without corrupting a completed prefix.
  Repeated use and expiry across a growing model library leave no
  accumulating obsolete history capacity, and exact continuations survive
  reclaim and model switches. The memory breakdown explains these bytes
  without spending the fixed uncounted margin.
  *Evidence so far (M3.5 in progress):* native token history with bounded LRU eviction, session
  charge tracking, and continuation survival verified across multi-turn sessions
  ([token history](experiments/m35-token-history/README.md),
  [token keyed row read ahead](experiments/m35-token-keyed-row-read-ahead/README.md),
  [turn reuse](experiments/turn-reuse/README.md)).
- **Formats:** every format in the approved covering set runs with the
  same correctness and speed criteria against its same-format reference.
  EXL3 decode and prefill are faster than ExLlamaV3's on the GB10, dense
  and MoE, at the covering set's bitrates, including mixed widths.
  *Evidence so far (M3.5 in progress):* 5-group covering format matrix (all 21 GGUF block quants plus PrismML `kPq2_0`,
  microfloats MXFP4/NVFP4/MXFP8/FP8_E4M3, AWQ/GPTQ/compressed-tensors with static `g_idx`,
  MLX affine, and EXL3 1..8 integer + 3 compiled GPU `mul1` half-bit rates (`1.5, 2.5, 3.5` bpw) and grouped mixed-width MoE)
  tested with zero NaNs/Infs and CPU reference agreement
  ([format qualification](experiments/m35-kernels-and-format-matrix-qualification/README.md),
  [AWQ/GPTQ import](experiments/m35-awq-gptq-compressed-tensors-import/README.md),
  [symmetric pack](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md),
  [EXL3 MoE qualification](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md),
  [row-invariant EXL3](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).
- **Media inputs:** for each model and modality, encoder outputs and the
  language model's teacher-forced logits on image, video and audio
  prompts match the same-format reference within bounds declared before
  evaluation, with preprocessing matched to the reference's pinned
  processor. Requests with several images, and video files, are among
  them. Generated text alone is not evidence. Inputs past their bounds
  are refused before any decode, and the intake passes its adversarial
  challenge.
  *In progress (M3.5 open):* chat media header/budget intake (`src/chat/media_intake.{h,cc}`) is implemented and the earlier
  audio WAV windowing/log-mel code is test support (`tests/support/audio_pipeline.{h,cc}`, unchecked against HF);
  slice P3a (in progress) imports Gemma 3's SigLIP mmproj as an encoder stage of shared components and decodes and fits chat images (PNG, JPEG) as llama.cpp mtmd does, and passes its gate against mtmd (v2, after v1 against mtmd's flash-attention outlier failed narrowly; [P3a](experiments/m35-p3a-vision/README.md)) and slice P3a-2 serves it with the LLM as one model (D-129, `VisionLlm`): Gemma 3 4B QAT takes chat images (`image_url`), its two-image teacher-forced scores through the chat path within the v2 bounds; every other model refuses multimodal content parts (`image_url`, `input_audio`, `video_url`)
  with `400` until declarative encoder components and GB10 teacher-forced
  multimodal logit verification through them are completed (`C8`; the
  injection of encoder rows is slice I3's)
  ([vision encoders](experiments/m35-vision-towers-and-multimodal-encoders/README.md),
  [audio intake](experiments/m35-audio-intake-and-windowing/README.md),
  [EmbeddingGemma 2 assessment](experiments/m35-embeddinggemma2-assessment/README.md),
  [multimodal chat intake](experiments/m35-multimodal-chat-intake/README.md)).
- **Decision models:** Clef's, Clef-flash's and Clef-Omni's per-option
  probabilities match their pinned reference within declared bounds,
  text-only and with images (and, for Clef-Omni, audio and video). The
  TypeSafe SDKs complete requests unmodified. Decision requests to each model batch with each other, including requests with
  different prompt lengths and question sets; their probabilities meet
  the same bounds as solo requests. No state outlives a request.
  *Not started as a served pipeline (M3.5 open):* `/v1/systemone` (`NodeBackend::Decide`)
  returns `400 / invalid_model_type` for every model. The joint schema head exists only as a
  test oracle: its IR graph on the CPU reference executor and the record prompt encoding
  (`tests/support/clef_head_oracle.{h,cc}`, with the safetensors loader and a scalar reference
  in `tests/support/clef_reference.{h,cc}`) match upstream `joint_schema_model.py` in float64
  within 1e-4 on all three real heads, with synthetic inputs
  (`tools/reference/clef_head_golden.py`). Backbone hidden states from the engine, the head as
  a component, batching, `Server::Make` registration and reference probability parity are open (`C8`)
  ([clef decision head](experiments/m35-clef-decision-head-and-execution/README.md),
  [Jev systemone API](experiments/m35-jev-systemone-api/README.md)).
  *Foundry Local, 2026-11-05, measure first:* check whether
  `jaredpalmer/kev-4b`'s request schema is Jev's and whether upstream
  PyTorch is available as its truth; if both hold, add KEV to this
  pipeline's models
  ([assessment](foundry-local-assessment.md#6-kev-on-v1systemone)).
- **Speech:** with the same inputs, seed and sampling, Breeze's codebook
  logits match its reference's within declared bounds (teacher-forced),
  and its codec turns given codes into the reference's waveform within
  bounds. Kokoro's waveform for given phonemes and voice matches its
  reference within bounds. Time to first audio and the real-time factor
  are at least as good as each reference's on the GB10 (D-085). Open
  WebUI speaks through `/v1/audio/speech` unmodified.
  *In progress (M3.5 open):* not implemented: the earlier Breeze-TTS-2, Kokoro-82M and Qwen3-TTS reference/config helpers
  and the residual-block graph were removed in slice 0g (no reference generator), and production
  `/v1/audio/speech` and `/v1/audio/transcriptions` refuse every model (`400 / invalid_model_type`);
  the Kokoro G2P, declarative speech components, `Server::Start` runner registration, and GB10 reference
  waveform/latency comparisons remain open (`C8`) ([speech pipelines](experiments/m35-speech-tts-pipelines/README.md)).
- **Generation routes:** Qwen-Image's generated and edited images from
  the routes equal the native pipeline's for the same seed;
  Ming-Image-0.1-Design's opaque and transparent images match its
  reference pipeline's for the same seed within bounds, alpha included,
  at least as fast on the GB10 (D-085). Both image models batch compatible
  work across concurrent requests. Batched outputs meet the same
  correctness bounds as solo outputs with each request's seed and
  settings preserved; controls cover differing sizes, step counts and
  cancellation of one peer. Report latency, aggregate throughput and
  memory at concurrency 1, 2 and 4 where memory permits, against each
  same-format reference, and record the measured memory limit and any
  phase or shape restrictions. Open
  WebUI generates through them unmodified, and through the WebUI routes,
  SillyTavern does too. Open WebUI shows an image returned in a chat
  response. Transcriptions from the audio carrier match its reference
  output for the same clips. MiniMax H3 text-to-video and image-to-video
  jobs each run from create to download and cancel cleanly. Through the MCP
  media server, Claude Code and at least one other coding agent show a generated image
  in a chat turn.
  *In progress (`C8` open):* `Qwen-Image-2.1` generation (`n` images, seeds base + i;
  `NodeBackend::GenerateImages`), Stable Diffusion WebUI `/sdapi/v1/txt2img`, `/sd-models`,
  and `/options` routes, OpenRouter images in chat responses, funded HTTP media
  parsers/cancellation, and the stdio MCP media server (`llmp mcp-media`) are wired
  end-to-end; `/v1/images/edits` and `/sdapi/v1/img2img` are
  parsed at the HTTP layer and explicitly refused by `NodeBackend::GenerateImages` until
  edit diffusion execution is wired under `C8`; Ming-Image-0.1-Design has import-only
  transformer and VAE mappings (U8) and no composed pipeline, and MiniMax-H3 video
  diffusion and the transcription pipeline are not implemented (their earlier fragment graphs were
  removed in slice 0g; `/v1/audio/transcriptions` and `/v1/videos` parse and bound input, then
  refuse every model with `400`), and `Server::Start` artifact runner registration for
  speech, transcription, and video models remains open under `C8`
  ([diffusion pipelines](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md),
  [generation routes](experiments/m35-media-generation-routes/README.md),
  [SD WebUI & chat images](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md),
  [MCP media server](experiments/m35-mcp-media-server/README.md)).
- The support matrix lists every approved family with its evidence.
  *Evidence so far (M3.5 in progress):* Documented across all models, quantizations, drafters, encoders,
  decision models, and generative pipelines (explicitly distinguishing end-to-end
  production serving from component/helper qualification where `C8` remains open) in
  [docs/model-support.md](model-support.md) and [docs/m35-record.md](m35-record.md).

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

## M3.7 — Hardware-roofline optimizations  `pending`

Goal: move beyond "beat every reference engine" (D-142) by pushing shared
components, kernels, and scheduling toward GB10's physical hardware limits
(`245 GB/s` sustained / `273 GB/s` peak LPDDR5X; `100 / 200 / 400 TFLOPS`
BF16 / FP8-INT8 / NVFP4 Tensor-Core ceilings), and exploring byte-reduction
approaches where models are already bandwidth-saturated. Every optimization
lands in shared components, patterns, or kernels (D-107) and defaults to
enabled across its valid architectural domain (Rule 11).

**Entry:** M3.5 exit (**87 / 101** approved entries D-142 `kQualified`, **9** `kSlower`,
**5** `kUnmeasured` across all four tables in `src/runtime/approvals.cc`: LLMs &
embeddings 67/75 [8 `kSlower`], image 2/2, encoders 11/16 [5 `kUnmeasured`],
speech 7/8 [1 `kSlower`]). Carried `kSlower` entries:
- 5 explicit owner-pass closeout exceptions on 2026-11-29: `qwen3.8-flash-next-mlx`
  prefill `0.698×` → **W1**; `nemotron-3-super-120b-a12b-nvfp4` C4 `0.9983×`,
  `nemotron-3.5-lightning-30b-a3b-nvfp4` C4 `0.959×`, and
  `qwen3.8-flash-next-modelopt` (+ `-mtp-mia47172`) C4 `0.948×` → **W3 / W6**;
- `qwen3-tts-12hz-1.7b-base` (`c2_wall_s 0.9425×`, missing speech HTTP
  micro-batch coalesce for large base64 `reference_audio`);
- 3 reverted code-comment-only flips awaiting recorded `n>=3` ABBA reports under
  `docs/` (`mtp-gemma-4-26b-a4b-it`, `mtp-gemma-4-31b-it`,
  `qwen2.5-0.5b-instruct-exl3-4.0bpw`).
Guided by the
retroactive Layer-1 GB10 roofline baseline
([gb10-roofline-baseline-2026-11-28.md](experiments/m35-perf-audit/gb10-roofline-baseline-2026-11-28.md)),
the GB10 SM functional-unit overlap audit
([gb10-sm-unit-overlap-m37-2026-11-29.md](experiments/m35-perf-audit/gb10-sm-unit-overlap-m37-2026-11-29.md)),
and continuous per-run Layer-1 roofline + Layer-2 GPU telemetry in
`tools/fast_abba.py` (`539590c3`).

**Scope (workstreams ordered by fleet-wide hardware headroom):**

- [ ] **W1 — Persistent grouped-GEMM MoE prefill across formats (NVFP4, GGUF, EXL3):**
  Baseline `prefill_8k` across 20+ MoE models sits at `18.5–65.1 TFLOPS`
  (`7%–34%` of tier peak) even where `llmp` already beats references by
  `1.2×–2.1×`. Build persistent grouped-GEMM MoE prefill with dynamic tile
  scheduling across all active experts in one launch, fused SwiGLU/ReLU²
  activation epilogues, and minimal token scatter/gather across NVFP4, GGUF
  (`MMQ`), and EXL3 decoders (also audit lossless grouped-MoE and dispatch
  ideas from Apache-2.0 `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold`
  patches `0029`/`0030`):
  - *NVFP4 (`moe_cutlass.cu`):* adaptive `BM=64` vs `BM=128` TMA block-scaled
    tiles (cutting `37%–87%` zero-padded M-row Tensor Core waste at
    `M_e = 16..80`) + Ping-Pong consumer epilogue fusion of `SwiGLU`/`ReLU²`
    (SFU) + dynamic `NVFP4` scale-atom quantization (CUDA/`cvt`), eliminating
    inter-GEMM BF16 DRAM scatter and quantize passes.
  - *GGUF `MXFP4`/`NVFP4` MoE (`validate_ext.cc`, `mul_mat_q.cu`):* lift FP4
    exclusions from `CheckMulMatIdQCompact` (`T07`), `CheckMulMatIdQPair`
    (`T04`), and `GluPair` (`T09`), and drive `MXFP4` experts on Blackwell
    `.kind::mxf8f6f4.block_scale` (`E2M1 × E4M3`).
  - *EXL3 MoE (`heavy_moe.cu`, `grouped_moe.cu`):* replace the two-pass
    `512 MiB` DRAM `reconstruct_had_batch` + CUTLASS 2.x `Sm80` (`cp.async`)
    grouped GEMM with warp-specialized `Sm120` TMA + inline or L2-resident
    (`<= 12 MiB`) trellis+`Hadamard128` unpack overlapped with `mma.sync`.
  - *GB10 occupancy guardrail (`c82d2bc3` lesson):* keep homogeneous-warp
    `cp.async`+unpack+MMA pipes at `<= 48 KiB` SMEM and `<= 128` regs
    (`2 CTAs/SM` on GB10's `101 KiB` SMEM/SM); only drop to `1 CTA/SM`
    (`49–99 KiB`) with true intra-CTA warp specialization (`named_barrier`
    Ping-Pong).
- [ ] **W2 — EXL3 MoE & low-bpw decode efficiency:**
  Dense 4.0 bpw EXL3 already reaches `87%–89%` sustained LPDDR5X BW, while
  2–3 bpw and MoE EXL3 drop to `63.6%–75.3%` (`45%–52.5%` on 0.5B). Fuse
  router + grouped EXL3 `gate_up+GLU` + `down` with PDL and reduce
  Hadamard/trellis unpack register pressure and launch overhead to lift low-bpw
  and MoE EXL3 toward `85%+` sustained BW.
- [ ] **W3 — Ultra-low-bit & high-concurrency (C4+) decode scaling:**
  Close the `-12 to -26 pp` C4 bandwidth drop seen on `Q1_0`/`PQ2_0`
  (`52.7%–66.3%` at C4), sparse NVFP4/IQ2/IQ3 MoE (`58.2%–60.3%` at C4), and
  small models: warp-tiled / MMA `M=4+` `Q1_0`/`PQ2_0` kernels, zero-SMEM /
  low-occupancy-free MoE GEMV at `T >= 2`, and fused recurrent/SSM/GDN gate
  launches across arbitrary concurrency (`C >= 4`).
- [ ] **W4 — Dense NVFP4 & GGUF prefill compute utilization:**
  Dense BF16/FP8 prefills reach `81–122 TFLOPS`, while dense NVFP4 (`29%–40%`
  of 400 TF) and GGUF Q4/Q8 (`31%–44%` of 200 TF) leave over half of GB10's
  FP4/INT8 Tensor Cores idle. Switch `fp4_gemm.cu`'s `Residual` (`ElementC`
  float/BF16) to `PersistentScheduler` and lower `MatMulAdd` row bounds to
  measured GB10 crossovers; extend `SwiGLU`+`quantize_mmq_q8_1` and `MMQ`
  `MatMulAdd` epilogue fusion to GGUF; emit early `PDL`
  (`cudaTriggerProgrammaticLaunchCompletion` right after the final K-loop MMA)
  to overlap GEMM epilogue store drain with next-layer `RMSNorm + Quantize`;
  and audit lossless BF16/NVFP4 prefill attention & epilogue improvements (e.g.
  Apache-2.0 `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold` patches
  `0015`/`0022`).
- [ ] **W5 — MLX/affine `M=1` polish & `ncu` hardware-counter audits:**
  Push remaining Band B/C affine & MLX models into Band A (`≥85%` sustained
  BW) and run targeted non-timed `ncu` DRAM-sector / SM-compute audits
  (including SM pipe duty-cycle overlap counters: `sm__pipe_tensor_cycles_active`,
  `pipe_alu`, `pipe_fma`, `pipe_xu`, and math-throttle vs scoreboard/barrier
  stalls) on any remaining `<65%` Band C outlier to separate physical limits
  (L2/ALU/latency) from scheduling, launch, or occupancy gaps.
- [ ] **W6 — Band-A byte-reduction, opt-in quality/speed modes & scheduling exploration:**
  For models already saturated at `≥85%` sustained LPDDR5X BW (20+ dense and
  large MoE models in the baseline), explore approaches that reduce bytes read
  per token or overlap independent work:
  - Broader speculative-decoding coverage: MTP, DFlash/DFlash2 (including
    Inkling-2-Mini DFlash2 alongside native DSpark), DSpark, and prompt-lookup.
  - Per-alias opt-in quality/speed modes (strictly off by default per D-108 /
    D-085): `fp8` KV cache across attention backends, opt-in FP8 attention
    projections and prompt attention (matching the quality/speed tradeoffs in
    `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold` `0016`/`0019`), and
    quality-neutral KV/activation compression modes.
  - Cross-component PDL/stream overlap: concurrent graph lanes overlapping
    ALU/state subgraphs (MoE router/sort, Mamba-2/GDN scans, PLE, KV quant)
    beside `shared_expert` / `o_proj` Tensor Core GEMMs; scope `FA3`-style
    SFU+TensorCore Ping-Pong attention strictly to `32K–128K` full-causal
    prefill (only `3%–15%` of FLOPs at 8K).
- [ ] **W7 — M3.5 review carry-overs (honesty, evidence, generality, media batching & sanitizers):**
  - Generalize shape/device-gated fast paths and remove `tools/llmp_boundaries.py`
    file exemptions (M3.5 review Section 3).
  - Run a truth-based quality gate for the `q16_0` GDN recurrent state default
    and an A/B bias check on `tools/fast_abba.py`'s `logprobs` default; re-run
    `n=2` and inline-only qualifications with full `n>=3` recorded ABBA reports
    under `docs/`.
  - Address `qwen3-tts-12hz-1.7b-base` (`c2_wall_s 0.9425×`, speech HTTP
    micro-batch coalesce) and the 3 reverted `kSlower` entries
    (`mtp-gemma-4-26b-a4b-it`, `mtp-gemma-4-31b-it`,
    `qwen2.5-0.5b-instruct-exl3-4.0bpw`) with recorded `n>=3` ABBA reports under
    `docs/`; wire and run native baselines for Humming screen Cases 2a, 2b, and
    3 (`benchmarks/humming_screen_kernels.cu`); measure the 5 `kUnmeasured`
    encoder entries (`gemma-4-{26b-a4b,31b}-it-qat-{,google-}vision*`,
    `inkling2-mini-vision-bf16`).
  - Video, Kokoro, and vision multi-request batching improvements, plus
    MiniMax-H3 eager eviction and audio latents (M3.5 review #10, #12).
  - Run `cross-asan@spark-b`, `cross-tsan@spark-b`, `pdl-audit@spark-b`, and
    regenerate `~/.local/share/llmp/m35-p3b2-ref` on the Sparks.
  - Carried M3.5 breadth & polish leftovers: `SpeedPolicy` consolidation, `T5`
    shared-prefix reuse determinism, `T6`/`T6a` device-side logsumexp/gathered
    logprobs, `VEncFA-2` F32-Q/P encoder flash attention, `D3a-k` streaming
    scoring head, `tools/speed_gate.py` `IMAGE_PIXELS_SHA256` pin refresh,
    `EAGLE-3` drafter follow-ups, and remaining unserved/unapproved archive
    variants (`Ornith`/`Muse` NVFP4/EXL3, `Q35` unarchived quants, `G4-12`
    remaining quants, `F13-Nemotron-VL` VLM serving, `FLUX.2-klein-9B`
    default-store approval & `ideogram-4-fp8`, `FAM-OPT`).

**Exit criteria:**

- Every workstream W1–W6 has recorded before/after GB10 Layer-1 roofline
  (`eff_bw_gb_s`, `%` sustained LPDDR5X, `eff_tflops`, `%` tier peak) and
  Layer-2 telemetry across representative models of each affected format and
  architecture, with zero D-142 or quality regressions.
- MoE prefill compute utilization and Band-C decode bandwidth efficiency show
  measured, reproducible gains across multiple formats; any remaining `<65%`
  Band-C outlier has an `ncu`-verified physical explanation recorded in
  `docs/optimization-inventory.md`.
- Updated `docs/optimization-inventory.md` and `docs/model-support.md` reflect
  the new post-D-142 baselines before M4 entry.

## M3.8 — Universal modalities and 3D generation  `pending`

Goal: make llmpalooza's shared component engine, importers, routes, transports
and MCP server genuinely universal across every remaining AI modality, input
and output format, running natively on GB10 without Python in the hot path.
Because M3.8 runs after M3.7, every newly added model and shared kernel family
is held to **both** the D-142 `>= 1.000×` fastest-reference qualification floor
**and** M3.7's GB10 hardware-roofline optimization target (measuring Layer-1
LPDDR5X bandwidth and Tensor-Core TFLOPs utilization plus Layer-2 telemetry and
closing clear hardware-headroom bottlenecks in one sweep rather than stopping
at bare break-even).

**Entry:** M3.7 exit. Checkpoints and licenses are audited at entry (note:
`facebookresearch/sam-3d-objects` uses Meta's SAM License — never vendor or
copy upstream code; implement the architecture cleanly in Apache-2.0
components and import user-provided checkpoints as untrusted prepared artifacts
per D-002/D-009).

**Scope:**

- [ ] **1. Media & perception modalities:**
      - **3D generation & reconstruction:** shared sparse-3D / structured-latent
        decoders, vision + mask/box/point conditioning, multi-stage geometry/pose
        and texture/refinement DiTs, 3D Gaussian Splat `.ply` export, Marching
        Cubes / FlexiCubes mesh extraction, UV texture baking, and
        `.glb`/`.gltf`/`.obj` packaging. Target models include **SAM 3D Objects**
        (`facebookresearch/sam-3d-objects`, single- and multi-object scenes with
        pose/layout), **SAM 3D Body**, and pinned open-weight 3D generators (e.g.,
        TRELLIS / Hunyuan3D / TripoSG), served over an async job route (matching
        `/v1/videos` job/spill/cancel/download semantics) and the MCP media
        server.
      - **Dense vision prediction (segmentation, depth, detection, pose):**
        shared promptable-mask, dense-prediction and detection components (e.g.,
        SAM 2/3, Depth Anything V2, GroundingDINO, RT-DETR) taking image/video +
        point/box/mask/text prompts and returning RLE/PNG masks, 16-bit/F32 depth
        maps, 2D/3D boxes and keypoints (and feeding object masks directly into
        SAM 3D Objects).
      - **Music / SFX generation & audio separation:** non-speech audio DiT +
        stereo audio VAE and source-separation pipelines (e.g., ACE-Step, Stable
        Audio, MusicGen, Demucs) taking text/lyrics/BPM/style or source audio and
        returning stereo 44.1/48 kHz audio or separated stems.
      - **Video-to-video, ControlNet & image/video restoration:** input-video
        conditioning on `/v1/videos`, full LTX-2.5 joint audio+video branches,
        audio-to-video cross-attention, and audio VAE/vocoder (M3.5 review #29),
        depth/canny/pose/mask conditioning on image and video generation, and
        super-resolution / frame-interpolation pipelines (e.g., SeedVR2, ESRGAN,
        RIFE).
      - **Real-time full-duplex speech-to-speech:** streaming audio-in /
        audio-out + transcript with barge-in/interruption (e.g., Moshi,
        Qwen-Omni Talker, OpenAI Realtime API shape).
      - **Multimodal embeddings & cross-encoder rerankers:** image/audio/video/doc
        embeddings (SigLIP/CLIP, ColPali, Qwen3-VL-Embed) on `/v1/embeddings` and
        dedicated cross-encoder reranking (`/v1/rerank`; pulled forward from M10
        where shared encoder components suffice).
- [ ] **2. Extended input/output formats & transports:**
      - **Audio codecs:** MP3, Opus, FLAC, OGG, M4A decode and encode over the
        existing FFmpeg media module alongside WAV/PCM.
      - **Image/video containers:** WebP, AVIF, 16-bit PNG, EXR (depth/HDR) and
        alpha-channel video (WebM VP9/AV1).
      - **3D inputs:** `.glb`/`.gltf`/`.ply`/point-cloud intake for 3D-aware
        VLMs and 3D-to-3D retexturing/refinement.
      - **Bidirectional streaming transport:** WebSocket support for Realtime
        voice-to-voice and live camera/audio streams.
- [ ] **3. Specialized non-media domains:**
      - **Time-series forecasting** (e.g., Chronos, TimesFM, Moirai): numeric
        series arrays → probabilistic quantile forecast arrays.
      - **Tabular foundation models** (e.g., TabPFN): typed tables →
        classification/regression distributions.
      - **Vision-Language-Action / robotics** (e.g., OpenVLA, π0): multi-camera
        images + proprioception state → continuous action chunks.
      - **Scientific / molecular structure** (e.g., ESM, Boltz): sequence/SMILES
        → `.pdb`/`.cif` 3D coordinates.

**Exit criteria:**

- Every M3.8 target model (including SAM 3D Objects and at least one reference
  model per modality group in Scope 1–3) imports cleanly as a prepared artifact,
  passes reference quality gates on real checkpoints against its independent
  upstream reference, and meets **both** the D-142 `>= 1.000×` fastest-reference
  floor **and** M3.7's GB10 hardware-roofline efficiency standard (recorded
  Layer-1 bandwidth/TFLOPs roofline + Layer-2 telemetry, with any `<65%`
  outlier explained via `ncu` in `docs/optimization-inventory.md`).
- All new HTTP, async job, WebSocket, and MCP routes pass end-to-end serving,
  concurrent batching, bounded memory admission, spill-retention, and
  cancellation tests on GB10.

## M4 — Two-Spark fast full swap  `pending`

Goal: the same cycle for models too big for one Spark, sharded across both.
Each node holds its shard on disk, and the conductor loads both shards at
once.

**Entry:** M3.8 exit (M3.7 exit before 2026-11-30; M3.5 exit before 2026-11-28; M3 exit before 2026-09-29). By entry, model-parallel artifact partitioning is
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
      checkpoint mirror's license and the DFlash2 drafter's (Apache-2.0 since
      `6cc6c481`, 2026-11-10; was CC BY-NC-ND 4.0) for information (D-087); Mia's E3 and cooperative MoE kernels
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
      2026-10-20, with Messages; here it serves the Responses route too,
      adds remaining model `ToolCallFormat` registrations such as
      `inkling-2-mini`, `llama-4-scout` and `command-r7b`, and adds
      reader-side stray-tool-call rescue on no-tools requests for Inkling 2
      Mini); host versus device sampling is settled against D-052's decode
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
      *Foundry Local, 2026-11-05:* GitHub Copilot CLI is a client-profile
      candidate, to be confirmed against its recorded requests
      ([assessment](foundry-local-assessment.md#5-tool-call-recovery-and-a-coding-agent-gate)).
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
- [ ] **M3.5 review carry-overs (front-door hardening, parsing, importer & provenance):**
      - Dedicated PDF parse worker pool so large PDFs do not stall the single
        parse thread (M3.5 review #6).
      - Mid-conversation system-message rewrite policy (M3.5 review #8),
        auth/credentials enforcement, non-sequential video job IDs, and
        compiler/linker hardening flags (stack protector, `FORTIFY_SOURCE`,
        full `RELRO`, CET/BTI) for untrusted media decoding (M3.5 review
        Section 5).
      - Move README sampling-default scraping and the Inkling DSpark Markov-head
        fold cleanly into importer/decision-backed behavior (M3.5 review #17,
        #18).
      - Tokenizer `\p{Han}` and Unicode `\d` ranges (M3.5 review #21) and
        Kokoro full IPA dictionary replacement (M3.5 review #13).
      - Record origin/provenance of test media under
        `docs/experiments/m35-p3a-vision/inputs` and
        `docs/experiments/m35-p4-audio` (M3.5 review Section 4).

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
      *Foundry Local, 2026-11-05 (amended for FlashStates, 2026-11-10):* for
      hybrid state contracts an entry is adoptable only with its exact
      physical KV block chain and an immutable checkpoint of every
      fixed/mutable-state tensor (`CheckpointWrites`) at the same committed
      token endpoint — keeping logical identity (tokens) separate from
      physical ancestry (never mixing histories), without restricting hybrid
      checkpoints to whole KV-block boundaries: whole blocks below the
      mutable cut stay shared and reference-counted while any partial tail
      block (committed cells through the endpoint kept, later cells zeroed)
      copies on write
      ([Foundry Local](foundry-local-assessment.md#1-hybrid-prefix-checkpoints-with-a-separate-physical-history),
      [FlashStates](flashstates-assessment.md#1-arbitrary-state-checkpointing-asc-over-state-contracts)).
      Retained continuation entries support concurrent cross-branch CoW forks
      so spawned subagents inherit a parent's turn-end context without
      stealing the branch or duplicating whole KV blocks; superseded
      continuation entries stay retained for a two-turn grace window across
      forks and context edits (subject to capacity reclaim, entry/snapshot
      caps, close, compaction and expiry); and hybrid entries release their
      mutable snapshot and uniquely claimed blocks atomically so no dead KV
      remains past the deepest surviving snapshot
      ([FlashStates](flashstates-assessment.md)).
- [ ] **Partial eviction** of a quiescent model, reloading only missing
      dependencies (D-008).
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
      and decode-first lookahead for a new shape), slot-independent plans
      for routed programs (J1c's follow-up shares every unrouted program across
      slots, [report](experiments/m35-j1c2-slot-plans/README.md); a routed
      step, DeepSeek V4's, still lowers per slot assignment), the roughly 0.25 s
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
      *Foundry Local, 2026-11-05:* screen ORT's `moe_gemv_fp4.cu` (MIT)
      against the Qwen3.8 NVFP4 decode MoE path at C1 and C4 before any port
      ([assessment](foundry-local-assessment.md#7-kernel-leads-m9-measure-first)).
      Flare's lead ([assessment](flare-assessment.md#8-overlapping-one-requests-independent-branches)):
      a planner pass that runs one request's independent subgraphs on
      lanes with join edges (the shared expert beside the routed experts,
      an indexer beside QKV and the KV write, a compressor beside query
      preparation), enabled per row band by measured gain with scratch
      disjoint by lifetime; T79's fused shared expert lost 0.09% in the
      model, so measure. A bounded C1/C4 decode screen is eligible before
      M9. *FlashStates, 2026-11-10 (measure first):* measure prefill
      throughput and lost joined-wave batching from splitting chunks at
      interior checkpoint boundaries (`prefix_boundary_`,
      `stable_boundary_`) on Qwen3.8 (GDN), GLM-5.3 (KDA) and Nemotron-H
      (Mamba-2); if material, add optional interior-offset recurrent state
      export (`PrefillExport`) to the shared linear-attention/SSM operator
      contract so boundary snapshots export mid-chunk without splitting
      waves
      ([assessment](flashstates-assessment.md#5-in-chunk-recurrent-state-export-prefillexport)).
      *D3b, 2026-11-12:* two unexplained prefill costs of GGML b12318 against
      v0.9.0, inside the coarse bound and not localized: DeepSeek V4 Flash
      +1.4-1.8% (C1/C2/C4) and Gemma 4 26B-A4B C1 +3.7%
      ([D3b report](experiments/m35-d3b-ggml-mmq/README.md), "Final gates").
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
      *FlashStates, 2026-11-10:* when spill capacity or the write budget is
      exhausted (or disabled), evaluate ancestor-aware marginal GDS cost
      density $C(f(u), p(u)) / |F(u)|$ — calibrated depth-aware prefill
      saved from nearest surviving ancestor $f(u)$ per uniquely freed byte,
      updating surviving descendants' $f$ and $|F|$ on drop without
      refreshing their watermark stamps, plus value-aware full-cache
      admission — with `semianalysisai/cc-traces-weka-062126` (subagent
      trees and context compaction) as a candidate external replay trace
      ([assessment](flashstates-assessment.md#4-atomic-hybrid-state-dependency-and-ancestor-aware-marginal-gds-cost-density)).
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
