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
file ([M0](m0-record.md), [M1](m1-record.md), [M2](m2-record.md), [M3](m3-record.md), [M3.5](m35-record.md), [M3.6](m36-record.md), [M3.8](m38-record.md), [M3.9](m39-record.md), [M3.10](m310-record.md), [M5](m5-record.md)).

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
On 2026-12-09 the owner re-sequenced the ladder for a single-Spark beta ahead
of two-Spark work (D-144): M3.10 narrows to the project-validated text LLM &
drafter fleet (moving 3D generation, universal modalities, Ideogram 4.6 dev,
and FITQ to post-beta M9.5), M5 (single-node front door, importer, Gemini API,
FIM, read-only Ollama discovery, protocol reasoning & basic JSON-schema
constrained output, TLS, and client acceptance) and M6 (single-node concurrency,
partial retention, switching, and `/metrics`) move ahead of M4, and M3.11 ships
the single-node CLI beta release directly on top of M5 and M6. M4 (two-Spark
fast swap) follows M3.11 into the post-beta multi-Spark track.
Each milestone leaves a usable, testable result. None has a promised date.

| Milestone | Result | Needs |
| --- | --- | --- |
| M1 Bootstrap | Pinned SDK, builds, local check gate, package skeleton, confined-job proof | M0 (done) |
| M2 Resource core | Catalog, admission and leases on a fake backend and a Spark; the backend proof settles the operation contract | M1 (done) |
| M3 Single-Spark fast swap | DeepSeek V4 Flash, Qwen3.8 Flash Next and Qwen-Image-2.1 swap A→B→A on one Spark, aiming at ~10 s to first token, as correct, fast and lean as their references | M2 |
| M3.5 Model families | The core engine runs the major open model families, MoE and dense (Gemma, Llama, MiMo and the other top-tier families), each correct, as fast as its reference and flat with context, before the system is built around it; image, video and audio file inputs on the models that take them, decision models over the Jev API, and image, video and speech generation routes (D-101); `done` (2026-11-30), see the [record](m35-record.md) | M3; parked 2026-10-08, resumed on M3.6's exit |
| M3.6 Engine components | One engine of shared components over llmpalooza's own graph IR: the format layer, one runner and serving adapter, the native importer, every current model migrated within 1% of its current speed, and capability-driven optimization/normalization without checkpoint pins (D-107 to D-110, D-123); `done` (2026-10-17, R14–R19 completed 2026-10-20), see the [record](m36-record.md) | M3 |
| M3.7 Hardware-roofline optimizations | Post-D-142 shared kernel, fusion, scheduling and byte-reduction optimizations driven by measured GB10, `sm_86`, and `sm_89` bandwidth and Tensor-Core roofline headroom (MoE prefill, EXL3 low-bpw/MoE, ultra-low-bit/C4+ scaling, dense NVFP4/GGUF prefill, quantized KV, adaptive speculative decoding, capability-gated dispatch, live self-tuning); `done` (2026-12-04, `6a670582`) | M3.5 |
| M3.8 Qwen4-35B-A3B support & optimization | Full native support, quality verification, and GB10 roofline optimization for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) across all checkpoint formats (GGUF, BF16, official FP8, RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3, MLX-4bit), 128-part `0 B`-VRAM SSD/page-cache n-gram PLE, ViT vision tower, native `1207` MTP and external DFlash2 drafters, and shared lossless optimizations across 5 waves + correctness hardening; `done` (2026-12-09, `353c8063`), see the [record](m38-record.md) | M3.7 |
| M3.9 Hybrid drafter + history-copy adaptive speculation | Combine neural drafters (MTP / assistant / block) with adaptive history-copy speculation (`AdaptiveDraftController`) per slot: opportunistic history-first on strong exact n-gram hits and automatic fallback when drafter acceptance drops or $K$ shrinks, with bounded verify-row budgets, clean stateful-drafter catch-up, principal-isolated cross-conversation history pooling, canonical `H=15` buckets across all 7 qualified LLM/VLM formats & Whisper ASR, and verified throughput gains on code-editing and tool-calling workloads without regressing prose or exact verification; `done` (2026-12-10, `38ee23c5`), see the [record](m39-record.md) | M3.8 |
| M3.10 Text LLM & drafter fleet | Bring-up, drafter pairing, D-142 qualification (`>= 1.000×`), and GB10/`sm_86`/`sm_89` hardware-roofline optimization across the 37-checkpoint project-validated text LLM/drafter fleet (`LFM2.5-8B-A1B`, `MiniCPM5-2B`/`15B-A2.5B`, `Granite-4.2-8B`, `Mistral-Small-4-119B` NVFP4+EAGLE, `Nemotron-3.5-Bolt` GGUF+`LiLiCorr`, `Nemotron-3.5-Lightning` DSpark [owner-accepted isolated `c4 0.940×` tap-overhead exception], `Inkling-2-Mini` GGUF+DSpark, `Ternary-Bonsai-27B` DSpark, `Clef`/`Clef-Flash`/`clef-2`, `Gemma-4` 13/13, `Qwen4-35B-A3B` standing-store pins + `IQ3_XXS`), plus 6-model `ml-drift` roofline sweep and 9 external-review correctness fixes — universal modalities, 3D generation, Ideogram 4.6 dev, and FITQ moved to M9.5 (D-144); `done` (2026-12-12, `eb138093`), see the [record](m310-record.md) | M3.9 |
| M5 Single-node front door, importer & client acceptance | Productized importer/verifier, the three client protocols (`/v1/chat/completions`, `/v1/responses`, `/v1/messages` + `count_tokens`), `/v1/models` (OpenAI + Anthropic shapes), Gemini API (`v1beta`), FIM (`/infill`, `/v1/fim/completions`), read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`), protocol reasoning & basic JSON-schema constrained output (`xgrammar`), D-064 management API, D-065 TLS, D-055 capacity pinning, service hardening, and unmodified Claude Code / Codex / Gemini / FIM acceptance (moved ahead of M4, D-144); `done` (2026-12-12, `26918d1f`), see the [record](m5-record.md) | M3.10 |
| M6 Single-node concurrency, partial retention & switching | Multi-model concurrent execution (lifting single-resident/shared-workspace limits), A→B→A with partial eviction and bounded spill/restore, switching policies, `x-claude-code-context-compacted` release, `/healthz`, `/readyz`, and vLLM-compatible + `llmp_` Prometheus `/metrics` (moved ahead of M4, D-144); `done` (2026-12-20, `f86942a40`), see the [record](m6-record.md) | M5 |
| M3.11 Single-node CLI beta release | Pre-beta `NVIDIA-Nemotron-3.5-Decision-8B` (BF16 & NVFP4) decision-model support & roofline optimization, plus beta-quality single-node CLI release for Debian/Ubuntu Linux (DGX Spark `arm64` primary, `amd64` discrete NVIDIA secondary) built on M5 + M6: self-documenting CLI & shell completions, `llmp init`/`config`/`model`/`service`/`chat`/`bench`, `llmp top` live console monitor, Tailscale bind/TLS CLI ergonomics, signed Debian/Ubuntu `apt` repository, and clean-machine install verification (`0.x-beta`) | M6 |
| Pre-M4 Single-Spark DeepSeek-V4.1-Flash, Mistral 5 Nano, Muse Glimmer 1.5 & Nemotron Cascade 3 | Single-Spark `DeepSeek-V4.1-Flash-1214` bring-up on `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw` (~90.6 GiB active weights; plus `1.00bpw` at ~81.2 GiB: shared external Engram shard resolution + TFQ6 `*.tffp6` importer & GPU kernels), `Mistral 5 Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3`, 63.33 GB MXFP4+MXFP8 hybrid MoE/DSA/GDP/wide-residual/vision/MTP; plus exploring the best optimized quantized checkpoint to add to the matrix), `Muse Glimmer 1.5 30B` (`meta-models/Muse-Glimmer-1.5-30B@4bc2b405`, 59.58 GB BF16 dense 1M-context multimodal + archived official QAD NVFP4/GGUF/INT4 & DFlash-2 companions, 1.5 vision/video `use_ij_pos_encoding`, hybrid 4-bit global / BF16 SWA KV cache), and `Nemotron-Labs Cascade-3-30B-A3B` (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672`, 63.18 GB BF16 `nemotron_h` 52-layer Mamba-2/MoE/Attention 1M-context agentic-coding model; plus quantized/drafter companions once released), with quality verification and GB10 roofline optimization | M3.11 |
| M4 Two-Spark fast swap | GLM-5.3 Flash, then DeepSeek v4.1 Flash (plus Ergo / Inkling-2-Small / Mistral 5 Flash candidates), sharded over both Sparks in the same cycle, with their image (and GLM's video) inputs (pushed behind the single-Spark beta, D-144) | Pre-M4 |
| M6a Configured placement | Conductor, enrolled nodes, whole-model placement and routing | M4, M6 |
| M7 Demand-paged MoE | Exact expert paging; Gemma 4 and Ornith as daily drivers under demand misses, plus advanced grammar masking/jump-forward and discrete-GPU host-RAM MoE overflow | M6 |
| M8 Sharding under pressure | Sharded execution correct under asymmetric pressure, cancellation and failure, with coordinated admission | M4, M6a, M7 |
| M9 Performance | D-036's benefit target on a library larger than memory; the remaining speculative and diffusion decoding | M7; M8 before exit |
| M9.5 Universal modalities, 3D generation & FITQ | Remaining non-beta modalities split from M3.10 (D-144): Ideogram 4.6 dev (`bf16`/`fp8`/`nf4` + NF4 + dynamic LoRA), 3D generation (`sam-3d-objects`, SAM 3D Body, TRELLIS/TRELLIS.2, `grog3d`, Hunyuan3D, `apple/FLiTo`), dense vision (SAM 2/3, depth, detection, pose), SVG/OCR, diarization/VAD, `ColQwen2`/`ColPali` MaxSim, talking-head & world-model video, `LLaDA`/`Dream` diffusion LLMs, matting, music/SFX & stems, duplex voice WebSocket, extended codecs/containers, time-series/tabular/VLA/molecular, and FITQ audit | M3.11 (independent of two-Spark track; required before M10 GA) |
| M10 Product and release | Dashboard, remaining API scope (full Ollama chat/generate profile, MCP management, embeddings/rerankers), OCI image, first tagged 0.x GA release | M9, M9.5 |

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
- **Release.** The first single-node CLI beta (`0.x-beta`, owner-signed tag,
  D-062) ships at M3.11's exit via the signed Debian/Ubuntu `apt` repository
  (owner, 2026-12-09). The full 0.x GA release (two-Spark sharding, conductor,
  demand-paged MoE, dashboard, remaining API surface) is cut at M10's exit,
  after every milestone has exited (owner, 2026-09-23). The repository is
  already public (D-061); before M3.11 it carries only `-dev` builds.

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

Closed 2026-11-30 (`f24d44b5`, owner direction; reconciled in M3.5 review RV-4).
Parked 2026-10-08 for M3.6 (D-107) and resumed on M3.6's exit (2026-10-17) on
the shared component engine. Delivered physical memory modes (D-124), the M3.6
generality follow-ups (U1–U10) and foundation review fixes (F1–F20), the major
open model families and quant formats (GGUF, NVFP4, MXFP4/MXFP8, FP8, EXL3,
MLX/affine, AWQ/GPTQ/`compressed-tensors`, ultra-low-bit `Q1_0`/`PQ2_0`),
speculative drafters (MTP, DSpark, DFlash/DFlash2), all 10 `C8` multimodal,
vision, speech, transcription, image, video, embedding, and SystemOne decision
pipelines, and all 10 P1 + 28 P2 external-review fixes.

Under D-142 performance qualification, M3.5 exited at **87/101 `kQualified`,
9 `kSlower`, 5 `kUnmeasured`** across all four tables in
`src/runtime/approvals.cc` (67/75 LLMs & embeddings [8 `kSlower`], 2/2 image,
11/16 encoders [5 `kUnmeasured`], 7/8 speech [1 `kSlower`]), with IC6 closeout
sweeps (`check:full`, `spark-native` on both Sparks, `cross@spark-b` 5,906-test
sweep, and targeted GB10 verification) passing. The [frozen M3.5
record](m35-record.md) retains the full task history, closeout evidence
([IC6 closeout](m35-record.md#ic6-closeout-record-2026-11-30)), and
[retained scope history](m35-record.md#retained-scope-history); carried items
(the 9 `kSlower` entries, 5 `kUnmeasured` encoders, Humming Cases 2a–3,
sanitizers, and polish items) move to **M3.7**, **M3.8**, **M4**, and **M5**.

## M3.6 — Engine components  `done`

Initial migration completed 2026-10-17; post-review capability-unification and
defect-fix slices R14–R19 completed 2026-10-20 (D-107 to D-110, D-123). Replaced
the per-family runners, plans, graph builders, bindings, serving classes, and
Python importers with one engine of shared components over llmpalooza's own
graph IR, a compressed-weight format layer with on-chip decode (plus `q8_0`
opt-in KV state, D-117), a native format-v1 importer (D-109, D-113–D-116), and
approval as data (D-118). Every M3 model and the Qwen2 FP16/EXL3 fixtures
migrated within the matched 1% speed gate of the frozen `1facc957` baseline
(bar accepted exceptions in the record), with all legacy runners deleted and
Spark checks passing on `53c2610b`.

The [frozen M3.6 record](m36-record.md) retains the task history, exit evidence,
accepted exceptions, and [retained scope history](m36-record.md#retained-scope-history);
design in [engine-components.md](engine-components.md). Handed on: M3.5 resumed
on this engine; M4 takes concurrent models and a shared pageable workspace; M9
takes the remaining structural optimization leads.

## M3.7 — Hardware-roofline optimizations  `done`

Goal: move beyond "beat every reference engine" (D-142) by pushing shared
components, kernels, and scheduling toward GB10's physical hardware limits
(`245 GB/s` sustained / `273 GB/s` peak LPDDR5X; `100 / 200 / 400 TFLOPS`
BF16 / FP8-INT8 / NVFP4 Tensor-Core ceilings), and exploring byte-reduction
approaches where models are already bandwidth-saturated. Every optimization
lands in shared components, patterns, or kernels (D-107) and defaults to
enabled across its valid architectural domain (Rule 11).

**Exit criterion (owner direction, 2026-12-01, 2026-12-02, 2026-12-03 & 2026-12-04):** **Optimize until
genuine diminishing returns — never stop early at bare `1.000×` parity or try to
close M3.7 while waves are still delivering clear wins.**
Continue pushing GPU utilization, **true** memory bandwidth limits (`>= 90%` of
each platform's measured pure-DRAM streaming ceiling from `bw_ceiling.cu` —
**`235.0 GB/s`** pure read / **`215.3 GB/s`** R+W copy on GB10 `sm_121a`,
**`849.7 GB/s`** pure read / **`801.7 GB/s`** R+W copy on RTX 3080 Ti `sm_86` —
and never declare a kernel memory-bound just because DRAM utilization approaches
the ceiling: verify that transferred bytes themselves are minimized so it is not
a *false* memory limit caused by avoidable intermediate activation round-trips,
L2-overflow corridor passes, redundant expert weight reads, or unnecessary state
re-reads/writes), compute-bound Tensor-Core utilization (`85.4 TFLOPS` BF16-F32
cuBLAS on GB10; `71 / 142 / 272` BF16 / FP16 / INT8 TFLOPS on RTX 3080 Ti),
cross-op register/SMEM value reuse, and generalizing static limits into explicit
device/shape/budget-derived calculations (plus bounded in-memory startup
micro-tuning) across all major shared formats (GGUF, NVFP4, MXFP8, FP8, EXL3,
MLX/AWQ/GPTQ, BF16) on **both GB10 (`sm_121a`) and RTX 3080 Ti (`sm_86`,
fitting `<12 GB` models under `hostlock shared`, unlocking Ampere-compatible
optimizations like `cp.async` FP16/INT8 MMA, packed ops, and 80-SM saturation)**
until remaining hardware-roofline headroom is genuinely marginal.

**Edge-case retrospective & generalization rule (owner direction, 2026-12-03):**
Whenever profiling uncovers an edge-case bottleneck or missed optimization on
one model, shape, or GPU, perform a brief root-cause retrospective before
closing the wave: ask *why* it was missed, whether a hardcoded/configured
threshold should become a runtime calculation from queried hardware and tensor
properties (`sms`, `l2_bytes`, `optin_smem`, `M/N/K/group/experts`), and
whether the same pattern exists across sibling kernels or other
quant/attention/planner paths — fixing the underlying calculation once so all
models and architectures benefit automatically even when their pipelines differ.

**Status (2026-12-04, post-audit fixes):** **100 / 101** approved entries are D-142 `kQualified`, **1** `kUnresolved` (`mtp-gemma-4-26b-a4b-it`), **0** `kSlower`, **0** `kUnmeasured` across all four tables in `src/runtime/approvals.cc` (**LLMs & embeddings 74/75 `kQualified` + 1 `kUnresolved`**, **image 2/2**, **encoders 16/16**, **speech 8/8**), up from M3.5 exit's 87/101 (`9` `kSlower`, `5` `kUnmeasured`) after qualifying 13 of the 14 remaining models in M3.7 (`nemotron-3-super-120b-a12b-nvfp4`, `nemotron-3.5-lightning-30b-a3b-nvfp4`, `qwen3.8-flash-next-modelopt`, `qwen3.8-flash-next-modelopt-mtp-mia47172`, `qwen3.8-flash-next-mlx`, `qwen2.5-0.5b-instruct-exl3-4.0bpw`, `mtp-gemma-4-31b-it`, `qwen3-tts-12hz-1.7b-base`, all 4 Gemma-4 QAT vision encoders, and `inkling2-mini-vision-bf16`; `mtp-gemma-4-26b-a4b-it` passed `prefill_8k 1.5387×` and `decode_8k 1.2759×` but remained `kUnresolved` on `c1/c2/c4_decode` in full 8-cell ABBA; [m37-roofline](experiments/m37-roofline/)). Full final roofline, cross-GPU (`sm_121a`, `sm_86`, `sm_89`), capability-gated dispatch, and self-tuning summary lives in [optimization-inventory.md](optimization-inventory.md#m37-final-roofline--self-tuning-summary-2026-12-04):
- **W1 (done):** GGUF `MXFP4`/`NVFP4` MoE compact/pair/`GluPair` + F8 `occ=2` (`3f2b6d74`, `glm-4.7-flash-mxfp4_moe` `pf8k +8.99%`), low-bit MoE `GluPair`/`Prequant` up to `E=1024` (`c026befd`, `glm-4.7-flash-q4_k_m` `pf8k +6.50%`) and all 9 remaining MMQ types (`0abdf4af`, `glm-4.7-flash-q8_0` `+3.89%`, `kimi-linear-48b-q8_0` `+2.04%`), custom Blackwell `cp.async` INT8 MMA for `Q4_K`/`Q8_0` (`b30c60c0`, `qwen3.8-27b-q4_k_m` `+8.8%`, `glm-4.7-flash-q4_k_m` `+4.4%`, `gemma-4-12b-q8_0` `+1.9%`), EXL3 MoE MCG `M32/64` & `128×128×32` 3-stage GEMM (`acbc8c8b`, Gemma-4 26B EXL3 `pf +8.4%–10.8%`) + 2-CTA/SM `FSTAGE_1BAR` prefill (`a8e24ad3`, `mistral-small-4-119b-exl3-2.03bpw` `4k_c1_prefill +6.08%`), fused MXFP8 MoE + `kGateUp` scale-atoms relayout (`3f65dfa5`, `inkling-2-mini` `pf8k +2.51%`, Waves 24A–38 `+3.52%`), NVFP4 MoE `QuantizeRows`/`GluQuantizeRows` vectorization (`c30ad441`), uniform W8A8 FP8 `ScaleGranularityN=16` (`27d32518`, `nemotron-3.5-lightning-30b` `pf8k +48.85%`), Gemma-4 `prefill_chunk` cap lift (`31d30871`, 31B `+37.1%`, 26B `+9.2%`), Inkling-2-Mini 8K chunk + tiled `DualGate` (`e4bad1ec`, `pf8k +9.36%`), MLX `kStages=2` (`a38d7df8`), `GdnChunkedKernel` & `SsmChunkedKernel` zero-spill `TileMt`/`TileNp` (`18c89dcc`, `644b4da0`), `FA2 K128w` 35/35 wins + analytical position masks + half-width `F16 Q`/`BF16 O` (`5b5fe680`), `qwen4exp` 8K prefill chunk + rounded-only `HcMixBf16` + BF16 compact HC streams (`02e9bb27`) + state-aware PLE residency (`d05af4b7`), `max_prefill_capture_rows=512` (`569a9b8a`), and Waves 24A–38 prefill/MoE wins (`gemma-4-e4b-it-q8_0` `+11.82%` PF8K, `ornith-1.5-35b-a3b-q4km` `+9.74%` PF8K / `+5.0%` C4, `gemma-4-26b-a4b-nvfp4` `+7.30%` PF2K / `+6.25%` PF8K, `qwen3.8-flash-next-ud-iq3xxs` `+6.72%` PF2K / `+10.34%` C4, `qwen3.8-flash-next-modelopt` `+6.10%` PF8K, **`qwen3.8-flash-next-mlx` `QUALIFIED`** in paired `n=3` ABBA).
- **W2 (done):** EXL3 PDL decode chain + Blackwell 0-SMEM 2/3-bit wide-GEMV fallback (`acbc8c8b`, `mistral-small-4-119b-exl3-2.03bpw` dec `+1.69%`), fused gate+up coop decode and `HALF=true` wide GEMV (`a8e24ad3`, `mistral-small-4-119b-exl3-2.03bpw` `1k_c4_decode +8.35%`), lifting EXL3 decode to `93.3–98.6%` of measured GB10 pure-read BW.
- **W3 (done):** Sparse NVFP4 MoE C4 scaling (`75de59bf`: Humming Case 3 flipped to `Reject` at `1.10×–1.71×` faster than Humming), shared Mamba-2 `q16_0` `ssm_state` (`d26015f3`: **`nemotron-3-super-120b-a12b-nvfp4` `QUALIFIED`**), cooperative HTTP micro-batch coalescing + balanced Mamba-2 joined-prefill + fused NVFP4 MoE GEMV `prequant` (`5d7df2d1`: **`nemotron-3.5-lightning-30b-a3b-nvfp4`**, **`qwen3.8-flash-next-modelopt`**, and **`qwen2.5-0.5b-instruct-exl3-4.0bpw` `QUALIFIED`**), batched-MTP C2/C4 fixes (`e3cce838` + full 8-cell ABBA `w40d-mtp-gemma4-abba3b`: **`mtp-gemma-4-31b-it` `QUALIFIED`**, `mtp-gemma-4-26b-a4b-it` `kUnresolved` on C1/C2/C4 decode; **`qwen3.8-flash-next-modelopt-mtp-mia47172` `QUALIFIED`** `2254cef1`), `Q1_0`/`PQ2_0` multi-row `uint4` & INT8 MMA (`98b587b6`, `PQ2_0 94.0%`), `kPleOwnersMax` `3 -> 4` (`31d30871`), GGUF `VecQ` `P=4` (`c026befd`), and Tensor-Core split-KV absorbed MLA decode (`7205c0db`, `glm-4.7-flash-mxfp4_moe` C1/C2/C4 `+7.9%–8.4%`).
- **W4 (done):** Persistent FP4 `Residual` + BF16 `ElementC` + lowered `MatMulAdd` bounds (`798a8bd5`), uniform W8A8 FP8 `ScaleGranularityN=16` (`27d32518`), GGUF MMQ `MatMulAdd` + direct `Q8_1` GLU epilogue (`e758723b`), custom `cp.async` INT8 MMA (`b30c60c0`), fused MXFP8 MoE + `kGateUp` scale-atoms (`3f65dfa5`), fused `llmp.mla.kv_prep` (`7205c0db`), and `kHwFp8` non-TMA FP8 `m16n8k32` (`+29.0%` PF2048 on `sm_89`).
- **W5 (done):** MLX/affine `M=1` 32B decode + `AffineGroupedVector256Kernel` (`66599fd4`), `GdnChunkedKernel`/`HcMixBf16` (`7fc8fe00`), GB10 `ncu` SM pipe-overlap audit ([audit](experiments/m37-roofline/ncu-sm-pipe-overlap-audit.md)), and cross-GPU roofline sweeps on GB10 (`sm_121a`, `90–98.8%` across major decode formats), RTX 3080 Ti (`sm_86`, 6-model fitting-format scorecard), and RTX 4080 Super (`sm_89`, Blind Step 1 → Step 2 → Step 3 6-model fitting-format scorecard), with Round 16 audit confirming genuine diminishing returns.
- **W6 (done):** Opt-in quantized KV cache (`q8_0`, `q4_0`, `fp8`) with on-chip MMA prefill/decode, warp stores, and vectorized `KvDecodeF16` (`606e41e8`, `20c7f8d0`, `5c850211`, `644b4da0`: `-50%` GQA / `-43.1%` MLA KV footprint; `q8_0` KV `+31.4%` PF2048 beating `f16` KV by `+4.4%` and `fp8` KV `+52.36%` `DEC8K C1` on `sm_89`), adaptive lossless speculative decoding (`AdaptiveDraftController` with overshoot probing beyond `K=5`, `4.500×` code/JSON speedup, `0.0%` prose overhead, `C×K` harmonization), unified live self-tuning (`RuntimeTuningStore` + expanded `kernel_autotune`), cooperative HTTP micro-batch coalescing (`5d7df2d1`), stage-local `RunChainedDraft` + state-aware PLE residency (`d05af4b7`), and pruned/extended concurrent graph lanes (`<=16` rows).
- **W7 (done):** Speech HTTP micro-batch coalesce (`d2a3e3c2`, `qwen3-tts-12hz-1.7b-base` `QUALIFIED` 6/6 faster), Humming Cases 2a/2b/3 native baselines (`d2a3e3c2` + `75de59bf`), all 5 `kUnmeasured` encoders qualified (`gemma-4` QAT × 4 `1.64×–1.65×`; `inkling2-mini-vision-bf16` `c6fad5d2` `0.64× → 1.37×`), 13 of 14 remaining M3.5 `kSlower`/`kUnmeasured` entries qualified (**`100/101 kQualified`**, `1 kUnresolved` `mtp-gemma-4-26b-a4b-it`, `0 kSlower`, `0 kUnmeasured`), capability-gated planner/selection dispatch (`execution::Feature`, `(rung, priority)` monotonicity test, `tools/llmp_boundaries.py` `ARCH_GATING` permanent lint with downward-ratcheting legacy allowlist), `pdl_audit.py` **`0`** production violations across `13,617` functions, **`0`** ASan/UBSan/LSan/TSan bugs, `q16_0` GDN truth quality gate PASS, `fast_abba.py` `logprobs=1` bias audit + paired `--unique-prompts` fix, and all test suites green across `native`, `native-gpu`, `cpu`, `spark-native`, `cross-asan`, and `cross-tsan` (remaining unserved/unapproved archive variants and media breadth carry forward to M3.8/M4/M5).

Guided by the
retroactive Layer-1 GB10 roofline baseline
([gb10-roofline-baseline-2026-11-28.md](experiments/m35-perf-audit/gb10-roofline-baseline-2026-11-28.md)),
the GB10 SM functional-unit overlap audit
([gb10-sm-unit-overlap-m37-2026-11-29.md](experiments/m35-perf-audit/gb10-sm-unit-overlap-m37-2026-11-29.md)),
and continuous per-run Layer-1 roofline + Layer-2 GPU telemetry in
`tools/fast_abba.py` (`539590c3`).

**Scope (workstreams ordered by fleet-wide hardware headroom):**

- [x] **W1 — Persistent grouped-GEMM MoE prefill across formats (NVFP4, GGUF, EXL3):**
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
- [x] **W2 — EXL3 MoE & low-bpw decode efficiency:**
  Dense 4.0 bpw EXL3 already reaches `87%–89%` sustained LPDDR5X BW, while
  2–3 bpw and MoE EXL3 drop to `63.6%–75.3%` (`45%–52.5%` on 0.5B). Fuse
  router + grouped EXL3 `gate_up+GLU` + `down` with PDL and reduce
  Hadamard/trellis unpack register pressure and launch overhead to lift low-bpw
  and MoE EXL3 toward `85%+` sustained BW.
- [x] **W3 — Ultra-low-bit & high-concurrency (C4+) decode scaling:**
  Close the `-12 to -26 pp` C4 bandwidth drop seen on `Q1_0`/`PQ2_0`
  (`52.7%–66.3%` at C4), sparse NVFP4/IQ2/IQ3 MoE (`58.2%–60.3%` at C4), and
  small models: warp-tiled / MMA `M=4+` `Q1_0`/`PQ2_0` kernels, zero-SMEM /
  low-occupancy-free MoE GEMV at `T >= 2`, and fused recurrent/SSM/GDN gate
  launches across arbitrary concurrency (`C >= 4`).
- [x] **W4 — Dense NVFP4 & GGUF prefill compute utilization:**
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
- [x] **W5 — MLX/affine `M=1` polish & `ncu` hardware-counter audits:**
  Push remaining Band B/C affine & MLX models into Band A (`≥85%` sustained
  BW) and run targeted non-timed `ncu` DRAM-sector / SM-compute audits
  (including SM pipe duty-cycle overlap counters: `sm__pipe_tensor_cycles_active`,
  `pipe_alu`, `pipe_fma`, `pipe_xu`, and math-throttle vs scoreboard/barrier
  stalls) on any remaining `<65%` Band C outlier to separate physical limits
  (L2/ALU/latency) from scheduling, launch, or occupancy gaps.
- [x] **W6 — Band-A byte-reduction, opt-in quality/speed modes & scheduling exploration:**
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
- [x] **W7 — M3.5 review carry-overs (honesty, evidence, generality, media batching & sanitizers):**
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

**Exit criteria (`100/101` qualified: measurements at `b55b3c84`, approval-table correction at `cd8448f3`, 2026-12-04; `mtp-gemma-4-26b-a4b-it` remains `kUnresolved`):**

- [x] **All 3 NVIDIA targets audited & ≥ 90% roofline (or verified physical floor):** Every major shared format (GGUF `Q4_K`/`Q8_0`/`IQ2`/`IQ3`/`PQ2_0`, `NVFP4`, `MXFP8`/`MXFP4`, `FP8`, `EXL3`, `MLX`/`AWQ`/`GPTQ`, `BF16`) has recorded hardware-roofline numbers against measured device ceilings on **GB10 (`sm_121a`: `234.99 GB/s` pure read / `215.29 GB/s` copy, `85.4 TF` BF16-F32 — `90–98.8%` across all major decode formats)**, **RTX 3080 Ti (`sm_86`: `849.74 GB/s` pure read — final 6-model scorecard)**, and **RTX 4080 Super (`sm_89`: `714.29 GB/s` pure read — Blind Step 1 → Step 2 → Step 3 final 6-model scorecard)** recorded in [optimization-inventory.md](optimization-inventory.md#m37-final-roofline--self-tuning-summary-head--6a670582-2026-12-04).
- [x] **No premature closeout while big wins remain:** Genuine diminishing returns (`< ~1–2%` remaining recoverable headroom) confirmed by the Round 16 roofline audit across GB10, `sm_86`, and `sm_89`.
- [x] **D-142 qualification (`100 / 101`):** **`100/101 kQualified`**, **`1 kUnresolved`** (`mtp-gemma-4-26b-a4b-it`, `C4 decode 0.9660×`), **`0 kSlower`**, and **`0 kUnmeasured`** across all four `src/runtime/approvals.cc` tables (including `qwen3.8-flash-next-mlx` and `qwen3.8-flash-next-modelopt-mtp-mia47172`), with zero quality regressions.
- [x] **Capability-gated dispatch & `ARCH_GATING` lint (owner direction, 2026-12-04):** Replaced hardcoded architecture-number gates with queried `DeviceCapabilities` / `execution::Feature` flags (`kF16Mma`, `kBf16Mma`, `kInt8Mma`, `kHwFp8`, `kHwFp4`, `kClusters`, `kPdl`, `kTma`, plus `forbids` for software fallbacks), backed by the `(rung, priority)` monotonicity test and permanent `ARCH_GATING` lint guardrail in `tools/llmp_boundaries.py`.
- [x] **Quantized KV (`q8_0`/`q4_0`/`fp8`), adaptive speculative decoding & live self-tuning:** On-chip MMA prefill/decode + warp-store fast paths for `q8_0`/`q4_0`/`fp8` KV caches, lossless `AdaptiveDraftController` (overshoot probing beyond `K=5`, `4.500×` code/JSON speedup, `0.0%` prose overhead, `C×K` harmonization), and unified live self-tuning (`RuntimeTuningStore` + expanded `kernel_autotune`).
- [x] **Clean verification across all hosts & presets:** Binary-wide `tools/pdl_audit.py` (**`0`** production PDL violations across `13,617` functions), **`0`** ASan/UBSan/LSan/TSan bugs, **`0`** stack spills on hot kernels (`GdnChunkedKernel`/`SsmChunkedKernel`), `100%` green test suites across `native`, `native-gpu`, `cpu`, `spark-native` (CPU + GPU), `cross-asan`, and `cross-tsan`, plus updated [optimization-inventory.md](optimization-inventory.md) and [model-support.md](model-support.md).

## M3.8 — Qwen4-35B-A3B support and optimization  `done`

Ran 2026-12-07 to 2026-12-09 and exited on `main` at `353c8063` on the owner's
approval. M3.8 delivered full native support for `Qwen4-35B-A3B` (`qwen4_moe` /
`qwen4_moe_text`) across GGUF, Official FP8, RadixArk NVFP4, Kenwaylabs
NVFP4+FP8-Attn, EXL3 (`2.65`/`4.17`/`6.08` bpw), and MLX-4bit, with 128-part
`0 B`-VRAM n-gram PLE, ViT vision (`qwen3vl_merger` with `preprocessor_config.json`
resize bounds and GB10 GPU multimodal parity), native `1207` MTP and external
DFlash2 drafters (`VerifyWidthSelector` + `TapPoint::kLayerMixed`), five waves
of shared lossless GB10/`sm_89` roofline optimizations jointly `nsys` signed off
at `52d11ae8` (`0` PDL violations across `14,783–14,973` functions, `5,880`
shared tests passing, formal D-142 `QUALIFIED` on GGUF `Q4_K_M` and EXL3 `4.17
bpw`), and post-review correctness hardening (`b1cdb5f8..353c8063`). The
[M3.8 record](m38-record.md) and
[optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8)
keep the full history, numbers, and verification; standing-store publication,
`approvals.cc` registration, and remaining formats' formal `n >= 3` ABBA runs
are tracked in M3.10.

## M3.9 — Hybrid drafter + history-copy adaptive speculation  `done`

Ran 2026-12-10 and exited on `main` at `38ee23c5` across 12 slices
(`30f92704..38ee23c5`) with joint frontier-agent sign-off. M3.9 lifted
drafter/history mutual exclusion (`verify_rows() = max(drafter, history) + 1`)
with wave-level preemption, drafter-drop fallback, post-drafter suffix chaining,
Prefix-Rollback Tail Splice, stateful MTP `catch_up` preservation, and
principal-isolated `CrossHistoryPool` (32-tok backward-suffix `HistoryIndex`,
`CrossHistoryRing`, HMAC-SHA256 `principal_scope`), enabled canonical
`{0, 1, 3, 7, 15}` multi-row verify defaults across all 7 qualified LLM/VLM
formats (validated via `llmp_verify_equiv_check` on GB10) plus `VisionLlm` and
Whisper ASR (`{1, 4, 8, 16}` single-pass verify), and qualified on GB10 in
formal interleaved ABBA (`Qwen4-35B-A3B` GGUF+MTP `code_edit 1.917×` / `prose
1.055×`; `Qwen4-35B-A3B` NVFP4+DFlash2 `code_edit 1.3310×` / `prose 1.0465×`;
`Gemma-4-26B-A4B` GGUF+Assistant `code_edit 1.197×–2.63×` / D-092 100%
bit-identical SHA; 7/7 drafterless formats `1.022×–2.64×` wall; `VisionLlm`
`3.93×` decode; Whisper ASR `2.12×–2.55×`). The [M3.9 record](m39-record.md)
keeps the full slice history, GB10 numbers, and verification summary.

## M3.10 — Text LLM & drafter fleet  `done`

Ran 2026-12-10 to 2026-12-12 and exited `done` on `main` at `eb138093` across
59 commits (`81a15d35..eb138093`) with joint frontier-agent sign-off
(`444aaeac`) and owner acceptance (2026-12-12) of the single isolated `kSlower`
overhead exception (`dspark-nemotron-3.5-lightning-30b-a3b-nvfp4` `c4_decode 0.940×`
from `0.84 ms/step` DSpark target-feature tap injection on plain C4 waves;
plain `Lightning-30B-NVFP4` remains `kQualified`). M3.10 delivered native
support, drafter pairing, D-142 ABBA qualification (`>= 1.000×`), and
cross-GPU hardware-roofline optimization (`sm_121a` GB10, `sm_86` RTX 3080 Ti,
`sm_89` RTX 4080 SUPER) across all 37 fleet checkpoints, `Qwen4-35B-A3B`
`IQ3_XXS`, `Cloudflare/clef-2`, the 6-model `ml-drift` roofline sweep
(`Q40Q51Int8MmaKernel`, capability-gated vec FA, `kQ4_0` `kQ8VectorReduction`,
multi-owner absorbed MLA decode, NVFP4/FP8 `STACK:0` + 8-CTA/SM), and all 9
external-review correctness fixes (`cpu` `4,990/4,990`, universal `spark-native`
`6,066/6,066`). The [M3.10 record](m310-record.md) keeps the full qualification
tables, roofline numbers, accepted exception, and verification summary.

## M3.11 — Single-node CLI beta release (Debian / Spark)  `pending`

Goal: ship a beta-quality, standalone single-node CLI release of `llmp` on
Debian/Ubuntu Linux (DGX Spark `arm64` primary; `amd64` discrete NVIDIA
secondary) that a user can install via `apt`, configure and manage entirely
from the `llmp` CLI, and run as an always-on multi-model inference service
ahead of M4's two-Spark work (owner direction, 2026-12-09; D-144). Builds
directly on **M5** (front door, importer/verifier, TLS, client acceptance) and
**M6** (multi-model concurrency, partial eviction, spill/restore, switching,
`/metrics`), focusing here on CLI ergonomics, `llmp service`, `llmp top`,
signed Debian/Ubuntu `apt` distribution, and clean-machine install
verification.

**Entry:** M6 exit (`M3.10 → M5 → M6 → M3.11`; D-144).

**Scope:**

- [ ] **0. Pre-3.11 decision model support & roofline optimization (`NVIDIA-Nemotron-3.5-Decision-8B`, BF16 & NVFP4):**
  - Native importer & declarative `ministral3` / `NemotronForDecision` backbone mapping (34 layers, hidden 4096, 32 Q / 8 KV heads, `head_dim=128`, YARN RoPE with `llama_4_scaling_beta=0.1`, SwiGLU MLP 14336) for `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`23d5cfcf`) and `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`ef1a265d`, ModelOpt mixed FP8/NVFP4 `group_size=16`).
  - Shared-state non-causal structured decision attention (`is_causal=false`, `mask_token_id=100`, `state_end_token_id=101`, shared-state reads without dense masks / question-to-question isolation) and `lm_head`-logit option scoring over `decision.json` / `decision_template.jinja`, served on `/v1/systemone` alongside Clef.
  - Independent-reference quality verification (BF16 and NVFP4 vs PyTorch/Transformers `NemotronForDecision` on real weights, solo and batched) plus D-142 qualification (`>= 1.000×`) and GB10/`sm_86`/`sm_89` hardware-roofline optimization (shared-state KV/prefill reuse and concurrent batching) for direct comparison with Clef ahead of the M3.11 beta.
- [ ] **1. Self-documenting CLI & ergonomics (`llmp`):**
  - Comprehensive `llmp --help`, `llmp <subcommand> --help`, and `llmp help <topic>` covering every command, flag, config key, and example; `--version` (commit, build profile, CUDA/capability summary).
  - Shell completion generators (`llmp completion bash|zsh|fish`), shipped man pages (`llmp(1)`), consistent exit codes, `--json` machine-readable output across inspection/list commands, and actionable error messages.
  - Expanded `llmp doctor` pre-flight diagnostics (CUDA driver/VMM, unified vs discrete memory budget, direct-I/O store probe, port availability, cgroup/systemd permissions, and Tailscale status).
- [ ] **2. Native model management CLI ergonomics (`llmp model` / top-level aliases, over M5's importer & management API):**
  - Interactive/flag-driven variant & quant picker on `llmp install <hf-repo>[@rev]` / `llmp download` / `llmp archive`, `llmp auth hf` (mode-`0600` secret file or `HF_TOKEN` env; never printed, logged, or passed on argv), and `llmp verify`.
  - Inventory & lifecycle commands: `llmp ls` / `llmp info <model>`, `llmp rm <model>`, `llmp prune` (unused partials/spill/orphaned artifacts), and `llmp ps` (live resident vs paged-out models, active slots, VRAM/RAM breakdown, spill bytes, and recent swap times).
- [ ] **3. CLI-based configuration (`llmp config` & `llmp model`):**
  - Manage `/etc/llmp/llmp.toml` (or user config) without hand-editing TOML: `llmp config show|get|set|unset|check|reset`, with atomic write + schema validation before apply.
  - Model routing & per-model settings: `llmp model enable|disable|set <alias> ...` (context length, max slots, KV cache encoding, drafter pairing, memory budget/pinning, default sampling/reasoning overrides).
  - Networking & security CLI: configure listener ports, bind interfaces (loopback default, explicit LAN/interface bindings, D-014), CORS, and optional bearer API keys (`llmp auth key create|revoke|list`).
  - **Tailscale CLI integration (over M5's TLS):** `llmp config tailscale enable|disable|status` — auto-detect `tailscale0` IP/MagicDNS name, bind inference to tailnet without exposing public LAN interfaces, optional `tailscale cert` HTTPS provisioning + reload-on-change (or `tailscale serve` helper).
  - Live reload (`llmp service reload` / `SIGHUP`) to apply safe config/model changes without dropping in-flight requests.
- [ ] **4. Always-running service lifecycle (`llmp service`):**
  - `llmp service install` (idempotent setup of `llmp.service` systemd unit, `llmp` system user/group via `sysusers`, `/var/lib/llmp` & `/etc/llmp` via `tmpfiles`, cgroup delegation, and optional `--user` systemd mode).
  - `llmp service start | stop | restart | reload | status | enable | disable` and `llmp service logs` (`journalctl -u llmp` wrapper with `-f`, `-n`, `--since`).
  - `llmp service update`: checks the apt repository/release channel, drains active requests gracefully (`SIGTERM` drain window), upgrades packages, restarts cleanly, and runs a post-upgrade `/readyz` health check (with clear rollback instructions on failure).
- [ ] **5. Debian/Ubuntu packaging & `apt` distribution (Linux only; Spark `arm64` primary, `amd64` secondary):**
  - Signed Debian/Ubuntu `apt` repository (GPG-signed `InRelease`/`Release`, `arm64` for DGX Spark Ubuntu 24.04 + `amd64` for Ubuntu 24.04/26.04 discrete NVIDIA GPUs), one-line repo setup snippet, and direct `.deb` download fallback.
  - Production `.deb` packages via CPack: `llmp` + `llmp-runtime`, preserved `/etc/llmp/llmp.toml` `conffiles`, drain-before-restart `prerm`/`postinst`, clean `apt remove` and `apt purge` behavior, and complete license/NOTICE/SPDX compliance closure (D-017/D-080, default + copyleft-disabled build verification).
- [ ] **6. Beta-release essentials (onboarding, TUI monitor & docs):**
  - **First-run onboarding (`llmp init`):** guided or non-interactive setup that runs `llmp doctor`, configures storage paths (direct-I/O check), optional HF token & Tailscale, installs a starter model, and starts the service.
  - **Built-in terminal smoke tools:** `llmp chat <model>` (interactive terminal chat / one-shot prompt) and `llmp bench <model>` (quick local prefill/decode sanity check) so users can verify installs immediately without external clients.
  - **Live console monitor (`llmp top`):** interactive `btop`-style terminal TUI backed by M6's `/metrics` and management endpoints showing real-time GPU utilization/clocks/power/temperature, memory & VMM catalog breakdown (resident weights, KV/recurrent state, spill, reclaimable/free), loaded vs paged-out models and recent swap timings, active request queues/slots/batch widths, and live prefill/decode throughput & TTFT sparklines (with keyboard controls and a non-TTY `--once`/`--json` mode).
  - **Beta release docs & checklist:** public quickstart `README.md`, CLI reference, troubleshooting guide, `CHANGELOG.md` entry, published support matrix snapshot, and signed `0.1.0-beta.1` (or `0.x-beta`) release tag.

**Exit criteria:**

- On a clean DGX Spark (`arm64` Ubuntu 24.04) and an `amd64` Ubuntu discrete-GPU host, adding the signed `apt` repo, running `apt install llmp`, and following only the checked-in quickstart + `llmp --help` reaches a running `llmp.service` serving real models over loopback and Tailscale without hand-editing TOML or running Python scripts.
- Concurrent execution of multiple resident models and A→B→A page-in/page-out switching (with state spill/restore, from M6) plus unmodified client runs (Claude Code, Codex, OpenCode, Gemini CLI, FIM, Ollama-discovery clients, from M5) pass on the packaged service with clean cancellation/drain on `llmp service reload|restart|update`.
- `apt upgrade`, `llmp service update`, `apt remove`, and `apt purge` all succeed cleanly with config preservation and no orphaned processes, broken systemd units, or leaked spill files.
- All license/provenance checks (D-017/D-080, default and copyleft-disabled profiles) and release-gate tests pass.

## Pre-M4 — Single-Spark DeepSeek-V4.1-Flash-1214 (TFQ-Micro), Mistral 5 Nano, Muse Glimmer 1.5 & Nemotron Cascade 3  `pending`

Goal: bring up four new frontier single-Spark models ahead of M4's two-Spark
sharding, landing shared backbones and infrastructure reused by M4:

1. **`DeepSeek-V4.1-Flash-1214`** on a **single 128 GB DGX Spark** using
   `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw` (`8ad7784b`, ~90.6 GiB
   active weights: 73.46 GiB TFQ6 MoE + 17.17 GiB FP8/BF16 non-MoE & MXFP4 DSpark
   MTP; plus `1.00bpw` `0332ca7c` at ~81.2 GiB) paired with external NVMe-streamed
   Engram tables, landing the shared DeepSeek-V4.1-Flash backbone and
   external-Engram machinery that M4's two-Spark
   `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`deadcf39`) also reuses.
2. **`Mistral 5 Nano`** (`mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3`,
   *owner addition 2026-12-17*, archived on NAS at 63.33 GB; Mistral 5 Ecosystem
   Open-Weight License, modified MIT — recorded per D-087): 95.2B total / 6.7B
   active multimodal MoE (`dim: 3072`, 72 layers, 512 routed experts `top_k: 10`,
   `expert_latent_dim: 768` + `expert_latent_rms_norm`, `squared_relu` with
   `tanh_clamp_scale: 16.0`, `PackMxfp4RoutedExperts` MXFP4 routed experts +
   block-32 MXFP8 `ue8m0` non-MoE/attention projections, DSA sparse attention
   `16Q/1KV` `head_dim: 256` `nope` with 4-head FP8 indexer + `fp8_kv_cache`,
   GDP linear layers `24H` `num_householder: 3` with Mamba-2 output gate,
   `wide_residual` `num_residuals: 3`, 30-layer `patch_merge` vision encoder,
   1-layer `depth: 3` MoE+DSA MTP, Tekken `n4-v6` 262k vocab, 1M context),
   landing the shared NemoChonk components that M4's two-Spark Mistral 5 Flash
   also reuses.
3. **`Muse Glimmer 1.5 30B`** (`meta-models/Muse-Glimmer-1.5-30B@4bc2b405`,
   *owner addition 2026-12-18*, archived on NAS at 59.58 GB BF16; Apache 2.0):
   29.6B dense multimodal causal transformer (`MuseGlimmerForConditionalGeneration`
   / `muse_glimmer_text`, 52 layers, `hidden_size: 6656`, `intermediate_size:
   19968`, 32Q/2KV GQA `head_dim: 128`, 3:1 `sliding_attention` [window 2048,
   RoPE θ=500,000] / `full_attention` [NoPE], gated attention,
   `final_logit_softcapping: 20.0`, `qk_scale_factor: 3.87`, `vocab_size:
   202048`, 1M+ context `max_position_embeddings: 1048576`, `reasoning_effort`
   `low`/`medium`/`high`/`xhigh`), paired with the 1.5 ViT-G/14 perception
   encoder (~1.8B, 50 layers, width 1536, `patch_size: 14`, `patch_temporal: 2`,
   `use_ij_pos_encoding: true`, `video_compression_ratio: 4`, max 4,096 visual
   tokens/image). Official companion releases in the same Apache-2.0 collection,
   also archived on NAS: QAD ModelOpt NVFP4
   (`meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`, 17.43 GB +
   `Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`, 1.87 GB DFlash-2), QAD GGUF
   INT4 `Q4_K` (`meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6`, 19.23 GB with
   bundled DFlash-2 + `mmproj`), BF16 DFlash-2
   (`meta-models/Muse-Glimmer-1.5-30B-assistant@f8417c12`, 5.54 GB), and
   canonical packed INT4 (`meta-models/Muse-Glimmer-1.5-30B-INT4@a40eef96`,
   16.05 GB + `Muse-Glimmer-1.5-30B-INT4-assistant@1966a87a`, 1.75 GB DFlash-2).
4. **`Nemotron-Labs Cascade-3-30B-A3B`** (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672`,
   *owner addition 2026-12-18*, archived on NAS at 63.18 GB BF16; OpenMDW License
   Agreement v1.1 `openmdw-1.1`, `license: other` — recorded per D-087): 31.6B
   total / ~3B active agentic-coding hybrid Mamba-2 + MoE + Attention model
   (`NemotronHForCausalLM` / `nemotron_h`, post-trained from
   `NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` with Cascade RL + MOPD; 52 layers
   `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` = 23 Mamba-2, 23 MoE,
   6 Attention; `hidden_size: 2688`, 128 routed experts `top_k: 6`
   `moe_intermediate_size: 1856` + 1 shared expert `3712`, `relu2`, 32Q/2KV
   `head_dim: 128`, 64 Mamba heads `mamba_head_dim: 64`, `ssm_state_size: 128`,
   `vocab_size: 131072`, 1M context `max_position_embeddings: 1048576`, ChatML
   `<think>...</think>` with `nano_v3` reasoning and `qwen3_coder` tool-call
   parsing). No official quantized or drafter companions are published yet in
   the `nvidia/nemotron-cascade-3` collection; archive and add the best
   calibrated quantized checkpoint(s) (NVFP4, GGUF, EXL3, MLX) and any
   compatible drafter once available.

**Entry:** M3.11 exit (`M3.11 → Pre-M4 → M4`).

**Scope:**

- [ ] **1. Shared external Engram resolution (`llmp import` & runtime):**
  - Teach `llmp import` to resolve absent/external Engram shards (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`, ~189 GiB) from an explicit `--engram <path>` or automatically by matching their SHA-256s (`d2f2b00b1913d0c5`, `56f2a0e34e77d02c`) against archived/staged `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa`, without duplicating 203 GB on the NAS or Spark NVMe.
  - Stream/row-page Engram lookups directly from NVMe (`O_DIRECT` / `mmap`, zero RAM bloat) with `engram-token-map.bin`, shared across both single-Spark TFQ-Micro and M4's two-Spark EXL3 checkpoints.
- [ ] **2. DeepSeek-V4.1-Flash backbone & TFQ6 (`*.tffp6`) support:**
  - Declarative `DeepSeek-V4.1-Flash-1214` mapping (CSA2 attention, hierarchical indexer, non-MoE FP8/BF16 shards `nonmoe-00001..00004.safetensors`, and MXFP4 DSpark MTP `mtp.0..2`).
  - Native importer support for TFQ6 (`tfq6_manifest.json`, `moe_L00..L39.tffp6`) and GPU kernels for TFQ6 v6 (zero-LUT pure-ALU IH-4 SWAR, `0.50–4.50 bpw` mixed precision, A8 Hadamard) fitting cleanly in one 128 GB Spark with KV headroom.
- [ ] **3. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) bring-up & shared NemoChonk components:**
  - Declarative NemoChonk mapping and shared components (`src/components/`, `src/spec/mappings/`, `src/import/`): `PackMxfp4RoutedExperts` + block-32 MXFP8 (`ue8m0`) import, latent-projected MoE with `expert_latent_rms_norm` and clamped `squared_relu`, DSA sparse attention (`16Q/1KV` `nope`, FP8 indexer with cross-layer sharing), GDP linear-attention layers (`num_householder: 3`, Mamba-2 gate), `wide_residual` (`num_residuals: 3`), 30-layer `patch_merge` vision encoder, Tekken `n4-v6` tokenizer, and 1-layer `depth: 3` MoE+DSA MTP drafter.
  - **Quantized checkpoint exploration (owner note, 2026-12-17):** explore what the best optimized quantized checkpoint(s) for Mistral 5 Nano would be to add to the support matrix alongside the official 63.33 GB MXFP4+MXFP8 checkpoint (e.g., NVFP4, EXL3, GGUF, TFQ-Micro, or other calibrated community/official releases that improve GB10 decode bandwidth or memory footprint without unacceptable quality loss).
- [ ] **4. Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`) bring-up, QAD quant formats, vision/video & DFlash-2:**
  - Extend the existing `muse_glimmer` mapping (`src/spec/mappings/frontier.cc`) and shared components for Muse Glimmer 1.5's 1M+ context, 1.5 ViT-G/14 vision/video encoder (`use_ij_pos_encoding`, `patch_temporal: 2`, `video_compression_ratio: 4`, mixed-precision PTQ NVFP4+MXFP8 / `Q4_1`+`Q8_0` projector), `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) chat-template handling, and 4-bit embeddings / `lm_head` in the official QAD NVFP4 checkpoint.
  - Support hybrid per-layer KV-cache quantization (4-bit NVFP4 or `Q4_1` on the 13 global layers + BF16/FP16 on the 39 SWA-2048 layers) with DFlash-2 drafter compatibility, and bring up the archived official QAD NVFP4, GGUF `Q4_K`, packed INT4, and DFlash-2 companion checkpoints alongside the BF16 reference (`meta-models/Muse-Glimmer-1.5-30B@4bc2b405`).
- [ ] **5. Nemotron-Labs Cascade-3 (`Nemotron-Labs-Cascade-3-30B-A3B`) bring-up & companion exploration:**
  - Verify `nemotron_h` (`src/spec/mappings/nemotron_h.cc`) import, serving, ChatML `<think>...</think>` (`enable_thinking` / `truncate_history_thinking`, `nano_v3` reasoning), and `qwen3_coder` tool-call parsing on `nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672` (BF16, 1M context).
  - Explore and archive the best calibrated quantized checkpoint(s) (e.g., official/community NVFP4, GGUF, EXL3, or MLX) and any compatible speculative drafter once available, and qualify alongside the archived BF16 checkpoint.
- [ ] **6. Independent-reference quality & roofline verification:**
  - Verify numerics/quality against TensorFold / `deepseek-ai/DeepSeek-V4.1-Flash-1214` (with external Engram active), vLLM / `mistralai/NemoChonk-Nano-95B-A7B-Preview`, transformers/SGLang/vLLM/llama.cpp on `meta-models/Muse-Glimmer-1.5-30B` (BF16, QAD NVFP4 + DFlash-2, GGUF `Q4_K` + DFlash-2, text + image/video), and vLLM on `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (BF16 + any archived quants), solo and batched, and run D-142 qualification + GB10/`sm_86`/`sm_89` hardware-roofline optimization.

## M4 — Two-Spark fast full swap  `pending`

Goal: the same cycle for models too big for one Spark, sharded across both.
Each node holds its shard on disk, and the conductor loads both shards at
once.

**Entry:** M3.11 exit (`M3.8 → M3.9 → M3.10 → M5 → M6 → M3.11 → M4`; pushed
behind the single-Spark beta on 2026-12-09, D-144). By entry, model-parallel artifact partitioning is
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

*Single-Spark GLM-5.3 head start (2026-12-12 to 2026-12-15, owner):* a side
quest ahead of M4 brought up GLM-5.3-Flash EXL3 2.5 bpw with its DFlash2
drafter on one Spark (served, D-126 quality gates pass; D-142 not qualified:
prefill 8K `0.992×`, speculative decode `0.72–0.80×` vs Mia,
[record](experiments/glm53-d142-abba-20261214.md)). The owner accepted its
current performance on 2026-12-15; closing the decode gap is M4 work.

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
   *Owner update, 2026-12-01:* archived the 1-Spark and 2-Spark `1017` lineup
   onto the NAS (`/mnt/llm/checkpoints/hf/`): `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF@65d53bc8`
   (`IQ2_XS` 155.2 GB + `IQ2_XXS` 138.2 GB + `Engram-IQ4_NL` 110.6 GB + `mmproj`),
   `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF@54229d38` (1-Spark
   192E pruned, 72.1 GB backbone), `unsloth/DeepSeek-V4.1-Flash-1017-GGUF@dfcee0ec`
   (`dspark` Q8_0 7.98 GB), and `Plus-Ten/DeepSeek-V4.1-Flash-1017-TensorFold-EXL3-2.9bpw@3273823e`
   (210.8 GB) + `deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f` Engram shards 47–48.
   *Owner update, 2026-12-14:* prefer the newer
   [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
   (`@8108c1f4`, MIT; same `deepseek_v41` architecture and tensor layout as
   `1017`, 763B total / 510.3 GB base checkpoint including ~203 GB FP8 Engram
   shards 47–48, with parallel tool calling and large agent/coding gains). At
   M4 entry, pin and archive calibrated 1-Spark and 2-Spark `1214` quants
   (EXL3 / GGUF / GSQ-RCO + `1214` Engram shards 47–48 + `1214` DSpark drafter
   and `mmproj`; day-one `PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw` is
   223.0 GB uncalibrated), keeping the archived `1017` lineup only as a
   fallback.
3. **Amazon Ergo** (`Amazon-FMR/Ergo@5700ec7d`, *owner addition 2026-12-01*,
   candidate to evaluate at M4 entry once Spark-fitting quants appear): a
   ~1.1T-total / 55B-active coding MoE (`ErgoForCausalLM`, `model_type: "ergo"`,
   64 layers, `hidden_size: 8192`, 1 dense block + 63 MoE layers with
   `num_experts: 256`, `top_k: 8`, `moe_intermediate_size: 4096`,
   `shared_intermediate_size: 8192`, `sigmoid_topk` routing with
   `moe_routed_scaling_factor: 2.8284`, `moe_expert_output_rms_norm: true`,
   GQA 64Q/8KV `head_dim: 128`, 3:1 local `window: 512` / global attention
   every 4th layer, 1M context, `vocab_size: 262144`). The released base
   checkpoint is `mxfp4` (~550–600 GB, too large for two Sparks); watch for
   ~1.5–2 bpw community quants (EXL3 / GGUF IQ2 / GSQ-RCO) that fit two Sparks
   (~200–220 GB) and audit its `license: other` terms at M4 entry (D-002).
4. **Inkling 2 Small** (`thinkingmachines/Inkling-2-Small@885d78bf`,
   `apache-2.0`, *owner addition 2026-12-02*): a ~594B-total / ~17–18B-active
   multimodal MoE in the same Thinking Machines Inkling-2 family as
   `Inkling-2-Mini` (`hidden_size: 4608`, `num_hidden_layers: 48`,
   `num_experts_per_tok: 8`, `vocab_size: 201024`, text + image). Evaluate
   Spark-fitting quants (e.g., `unsloth/Inkling-2-Small-GGUF@42593c63` IQ2/Q2
   and any 2-Spark EXL3/NVFP4 releases) at M4 entry.
5. **Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview@bc99044e`,
   *owner addition 2026-12-17*, candidate to archive once Spark-fitting
   checkpoints appear): a 422.1B-total / 24.1B-active multimodal hybrid MoE in
   the same NemoChonk family as Pre-M4's Mistral 5 Nano (`dim: 5632`, 92 layers,
   512 routed experts `top_k: 10`, `expert_hidden_dim: 7168`,
   `expert_latent_dim: 1536`, 1 shared expert, `PackMxfp4RoutedExperts`,
   DSA sparse attention `32Q/1KV` `head_dim: 256` `nope` with 8-head FP8
   indexer, GDP linear layers `40H` `num_householder: 3`, `wide_residual`
   `num_residuals: 3`, 30-layer vision encoder, 1-layer `depth: 3` MoE+DSA MTP,
   Tekken `n4-v6` 262k vocab, 1M context). The released MXFP4 base checkpoint
   is 258.31 GB (too large for two 128 GB Sparks with KV/activation headroom);
   **wait to archive until Spark-fitting quantized checkpoints become
   available** (e.g. calibrated ~2–3 bpw EXL3, GGUF IQ2/IQ3, TFQ-Micro, or
   other ~160–210 GB quants), and record its Mistral 5 Ecosystem Open-Weight
   License (`license: other`) at M4 entry (D-002/D-087).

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
- [ ] **Multi-node partitioning and U9** (deferred from M3.6,
      [record](m36-record.md#deferred-items-from-the-reviews); note that the
      single-node per-model residency and shared-workspace lift moved to M6
      ahead of the M3.11 beta, D-144): from M3.6's partitioning, a TP
      stage never mixes split and replicated layers (lifted before entry,
      per Entry), the device cap is 16, no
      embedding split by vocabulary, expert parallelism is local experts plus
      a mask plus one all-reduce (no all-to-all, no DP-attention mode), and
      the lowering's per-runner backend and stream assumptions
      ([engine-components.md](engine-components.md#partitioning)). The
      partitioner is a CPU model nothing executes yet (no non-reference
      collectives; mqa, hc and ple declare no splits). M3.5's U9 (owner,
      2026-10-20) lands here before entry: `PlanKey::partition` as a digest
      of the assignment and device rank rather than a bare index,
      non-reference collectives, split declarations for `attention.mqa`,
      `hc.*`, GDN and the routing and pooling ops, and rewrite rules for the ops
      `planner/partition.cc` cannot split today (`kGatedDeltaNet`,
      `kSsmConv`, `kPool`, `kIndexScore`, `kHc*`, `kRoute`).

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

## M5 — Single-node front door, importer & client acceptance  `done`

Ran 2026-12-12 and exited `done` on `main` at `26918d1f` across 16 slices /
17 commits (`8db1fc1a..26918d1f`) including frontier-agent review (`444aaeac`)
P0/P1 fixes (`81f49c73`, `5de1da8e`, `26918d1f`), ahead of M4 per D-144. M5
productized the standalone artifact verifier (`llmp-verify`), importer & D-074
service hardening (`io_uring`-admitting syscall filter, single job reaper),
D-064 local management API (wired curl-free into `llmp-runtime`), confined job
runner & `libcurl`-backed `llmp install`, D-065 OpenSSL 3.5.10 LTS SNI TLS
serving & cert automation (`llmp-tailscale-cert`, `certbot-deploy-hook`,
`llmp-tls-reload`), D-050 suballocator hole accounting & capacity-loss
injection, compact startup model-index cache & on-demand detail registration,
and the full single-node front door (OpenAI Chat Completions & stateless
Responses, Anthropic Messages + `count_tokens`, Google Gemini `v1beta`, FIM
`/infill` & `/v1/fim/completions`, read-only Ollama discovery, HMAC-signed
protocol reasoning with persistent signing key, and real-GPU exception-free
`xgrammar` constrained output), plus M3.5 review carry-overs (PDF worker pool,
build hardening flags, Unicode `\p{Han}`/`\d`, remaining `ToolCallFormat`
registrations, full Kokoro IPA lexicon). Verified across 4 hosts (`spark`
`6,143/6,143` + `sources.closure` + curl-free `llmp-runtime` + real-GPU
`DenseGrammarServingGpu`, `spark-b` fixtures/templates/live HTTP + D-055
`m5-w4-d055-bench3`, workstation `cpu` `5,071/5,071`, `wsl` `sm_89`
`365/365`), unmodified Claude Code `2.1.341` (`POST /v1/messages?beta=true`)
and Codex CLI `0.177.1` (`POST /v1/responses`), and pinned all 5 remaining
M5-exit D-055 parameters in [retention-policy.md](retention-policy.md#bounds-and-defaults).
The [M5 record](m5-record.md) keeps the full slice history, client acceptance,
D-055 measurements, 4-host verification, and explicit hand-offs (Cursor stays
an explicit gap; `x-claude-code-context-compacted` release moves to M6;
advanced grammar moves to M7; full Ollama `/api/chat` moves to M10).

## M6 — First useful product: A→B→A with partial retention  `in progress`

Goal: two small model contexts share one local budget. Switching to B
displaces only what B needs, retained conversation state lets A resume
without a full re-prefill, and the switching policy is chosen from
measurement. Useful without MoE or sharding. M3 already restores one
model's state across a full swap; M6 adds partial retention and the
retention policy around it.

**Entry:** M5 exit with its capacity values pinned, plus everything
[M6 entry pins](retention-policy.md#what-m6-entry-pins): the frozen
transcript, budgets and reference paths among them, and the spill write
policy. *Owner, 2026-12-15:* the write policy is device-agnostic, not pinned
from one drive's rated endurance: writes are minimized but available when
needed (write only under pressure, never write a block twice, a value gate,
and a capacity-proportional burst-and-refill budget; R5 in
[m6-schedule.md](m6-schedule.md) records it as a D-055 amendment). EXL3 switching budgets come from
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
      *Mechanism (R0, 2026-12-15):* immutable state is shared by aliasing
      its 2 MiB extents into each branch's region, with no kernel or
      layout change ([state-block-sharing.md](state-block-sharing.md), D-146).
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
      *R6 (2026-12-18):* the victim-order baseline across both classes,
      `M_state`'s full ceiling with `[memory] retained_state_gib`, the cap
      ending entries in victim order, the retention sweep at maintenance
      and on admission pressure, and entries in the node's reclaim order
      for blocks only they hold
      ([as built](retention-policy.md#victims-spill-and-exhaustion)); the
      entry spill on those takes is R5b2's.
- [x] **Partial eviction** of a quiescent model, reloading only missing
      dependencies (D-008). *(M6 P2, 2026-12-16: the default; the whole-model
      control stays as a measurement arm; against it, faster or at parity
      in every gated cell (5 runs per arm, `parity_gate.py`), cold first
      arrival included; per-switch displacement record;
      [evidence](experiments/partial-weight-eviction/README.md#m6-p2-default-on-the-re-planning-cause-the-gate-2026-12-16))*
- [ ] **Swap pipelining and load order** (owner, 2026-10-02): explore
      overlapping page-in with execution, so each layer runs once its
      extents are resident instead of after the whole closure (graphs wait
      on per-layer load completion or split per layer; any layer-sliced
      `StepProgram` mechanism designed here should be shared with M7's
      layer-major prefill under paging pressure), and order page-in
      by first use: dense and attention weights and restored state before
      later layers, a drafter (DeepSeek's DSpark, Qwen3.8's MTP) after the
      first token. Measure time to first token after a swap at several
      prompt lengths, cached continuation included, against M3's
      load-then-run full swap (DeepSeek's page-in is about 8 s of a
      9.7 s worst swap,
      [fast-swap](experiments/fast-swap/swap.md)); keep what pays.
      *(M6 P5, 2026-12-19: measured by part on GB10,
      [README](experiments/m6-p5-swap-pipelining/README.md): per-layer
      overlap bounds 1.13-1.57x, a drafter-last bound up to 1.43x on a
      return; the swap's synchronous prewarm is most of a return's setup
      (up to 2.5 s); the deferred prewarm is an off-by-default arm, not yet
      qualified (RE-155); overlap, drafter-last loading and the re-gate are
      P5b in [m6-schedule.md](m6-schedule.md). P5b1 fixed RE-155; P5b2
      re-gated the deferred prewarm at n = 4 on three shapes, and it is on by
      default (4.1x to the first token where a swap's canonical plans are
      rebuilt, no cell slower). Per-layer overlap is P5c, and drafter-last
      loading is still P5b's.)*
- [ ] **Concurrency when it fits (lifting single-resident & shared-workspace
      limits, D-144):** replace the single-resident-model fields
      (`Server::resident_`, the cohort model, one swapped model and its parts,
      `SwapBytes`, `SpillView`) with per-model residency records and per-model
      (or disjoint-range) workspace backing so multiple models that fit in
      memory run concurrently on one node without evicting each other;
      all-resident cohorts run under full-envelope checks, reporting whether
      requests ran concurrently or time-sliced.
      *P4a (2026-12-17):* co-resident placements: an activation that fits
      beside the active models keeps them active (state resident, nothing
      written back or evicted; a switch back reads nothing), one that does
      not time-slices; every active model's idle state is in the reclaim
      order; `llmp-progress` `loading` only for the model being loaded
      ([runtime-serving.md](runtime-serving.md#registration-and-the-swap)).
      *P4b1 (2026-12-17):* concurrent cohorts as a measurement arm
      (`ServingOptions::interleaved_lanes`, off by default): per-model
      workspaces mapped in serving (each LLM's own, counted in the startup
      check), a request for another active model running as a lane of its
      own, the lanes' units interleaved (`RunLane`, no activation), every
      running lane protected from the reclaim order; each completion
      reports `execution.concurrent` / `time_sliced`; a co-resident switch
      skip (after-load checks and prewarm, places still checked) measured
      as an off-by-default arm (not qualified; its cold cell showed the full
      switch's prewarm costing ~0.54 s on a switch back after reclaim, a
      switching-policy follow-up); GB10 concurrent-serving `models` tests. Interleaving failed its
      throughput gate against time-slicing (C1/C2 on GB10, lost decode
      pipelining at each lane change), so the default keeps time-slicing
      ([concurrent-cohorts](experiments/concurrent-cohorts/README.md)).
      *P4b2 (2026-12-18):* overlap measured and removed: leaving each
      lane's pipelined decode step in flight on its own stream over its
      own workspace measured no faster than time-slicing at C1/C2/C4 on GB10
      over three pairs (no cell `faster`, none near 1.05x; no decode step
      was left in flight at a lane change, the one driver waiting on each
      unit, and small-batch decode shares one memory system), so the lanes, their API and `execution.concurrent` were
      removed and co-resident models time-slice; per-model workspaces stay
      an internal option (`ServingOptions::model_workspaces`), the switch
      skip an off-by-default arm (its warm cell unresolved at n = 8; the
      cold cell, a switch back after reclaim, 3.4x faster without the
      synchronous prewarm, is a switching-policy follow-up)
      ([concurrent-cohorts](experiments/concurrent-cohorts/README.md)).
      No unit actually overlapped (`pipelined_hits` 0 in every cell), so
      the verdict covers interleaving without the drain, not concurrent
      execution: the item stays open for P4c (cross-model overlap, the
      driver issuing units without waiting on each, after F48 finds why no
      decode step pipelined), which builds on the per-model workspaces.
      *P4c (2026-12-18):* cross-model overlap built and measured, an
      off-by-default arm (`ServingOptions::overlapped_lanes`). The lanes
      are back. Decoding lanes' steps are in flight together on their own
      streams over per-model workspaces, issued from a step hook. The
      slowest lane runs outermost, and the others repeat while its fence is
      pending. Prefills run alone. Overlapped models' host-timed samples are
      held. GB10 ABBA, n = 4 (n = 12 for the 1B pair): wall `faster` with
      separated ranges at C1/C2/C4 on Qwen2.5 FP16 + EXL3 (1.027-1.037x),
      Command R7B + Phi-3.5 (1.026-1.071x) and Llama 1B + Gemma 26B NVFP4
      (1.039-1.048x), decode rate faster everywhere. It did not qualify on
      Llama 3.2 1B Q8_0 + Q4_K_M: 0.991x and 1.005x unresolved, 1.034x at
      C4 without separation. TTFT was faster except on the Gemma pair
      (0.87-0.93x, cross-lane prefill order), and mean completion over all
      requests rises (the work finishes sooner, the first model's requests
      later). On the reviewed final tree Command R7B + Phi-3.5 still
      qualified at every C, the other pairs at one C each; each cell that
      no longer resolved had one slow overlapped block, the first after the
      single warm-up (a warm-up per arm is due before the next run). The
      item stays open until three things are settled: a measured
      default policy that overlaps where it qualifies, shortest prefill first
      across lanes, and the per-model workspace memory, with the shared set
      run with overlap on ([concurrent-cohorts](experiments/concurrent-cohorts/README.md#overlapped-lanes-against-time-slicing-m6-p4c), RE-143).
      *P4d (2026-12-18):* shortest prefill first across lanes (an
      output-only lane before another's prefill, a lane past the
      starvation bound first); a measured gain policy was built and
      dropped (its cost-alone estimate never tracked the walls, its probes
      cut P4c's decode gains; RE-151). GB10 ABBA, n = 6, two warm-ups per
      arm, four pairs, overlap against time-slicing: wall 1.014-1.069x
      faster with separated ranges on Qwen2.5, Command R7B + Phi-3.5 and
      Gemma C1 (Gemma C2/C4 1.03x without separation; the Llama 1B Q8_0 +
      Q4_K_M pair's C1/C2 unresolved, C2 0.964x, C4 1.061x); mean TTFT
      1.21-2.10x faster and the Gemma pair's TTFT loss gone, but the first
      model's own TTFT is later in every cell (0.48-0.99x), so by the
      bounds written before the run the default stays off. Extra memory
      when overlapping: the smaller model's workspace (raw
      activation-plus-pool requirements of 296-652 MiB, not a measured
      mapped difference).
      *P4e (2026-12-19):* the cross-lane order is a cohort's with lanes in
      place of members (prompts before decode, the oldest-admitted lane's
      prefill first, output-only lanes before it), a later model's request
      waits in the route's queue while another lane's prompt is pending
      (RE-157), and lanes age in calibrated unit time. GB10 ABBA, n = 6,
      P4d's bounds: wall 1.015-1.087x, mean TTFT 1.28-2.44x, second
      model's TTFT 1.31-3.22x faster; the first model's own TTFT is level
      (medians within 1-2 ms) but unresolved at the 1% bound on Qwen2.5 and
      Llama 1B C1 and Gemma C2/C4, and 0.966x on a Gemma C1 re-run; the
      Qwen2.5 and Llama 1B pairs' C2 wall `parity`. Five cells pass every
      bound; the default stays off. Per kernel (nsys, Llama 1B pair): both
      arms host-bound (GPU idle 43-47%), co-running kernels about 17%
      slower at C2, so overlap there gains only hidden host gaps. Open:
      a first-model TTFT measurement that resolves 1%, the Gemma pair's
      C1 cost, a measured crossover so overlap runs only where it wins,
      and the host gaps common to both arms (graph exec destroys and
      event polling per decode step)
      ([concurrent-cohorts](experiments/concurrent-cohorts/README.md#an-order-that-keeps-the-first-models-ttft-m6-p4e)).
- [ ] **Switching policies** (D-069): the priority-aware default,
      run-to-completion and time-slicing with their guards, their
      configuration keys and per-alias overrides.
      *S2 (2026-12-18):* each request's breakdown (queue, paging with bytes
      read and written, first-token compute, compute, pauses and the
      remainder) in its log line, the trace capture and
      `llmp_request_part_seconds` ([runtime-serving.md](runtime-serving.md#request-breakdown)),
      for S3's B-while-A measurement and D-055's acceptance runs.
      *S3 (2026-12-18):* B-while-A measured under each policy on GB10
      (`tools/switching_bench.py`, 3 alternating blocks, DeepSeek V4 Flash with
      Nemotron Bolt over memory, Bolt with Gemma 2 co-resident, C1/C2,
      [switching-policies](experiments/switching-policies/README.md)):
      every policy does what it is for. Run-to-completion wins A, wall and
      bytes (37.16 against 39.13 s, 8.4 against 16.0 GiB over memory at C1)
      and loses B's TTFT (33.28 against 29.09 s); the default equals
      time-slicing within a class (0.2%) and serves an interactive B over a
      background A after the minimum run (3.93 s over memory, 2.96 s
      co-resident); the per-alias quantum and the starvation bound hold to
      the expected second. Over memory a pause costs A a 4.6–5.0 s round
      trip (16 GiB), so it pays only when A has more than that left at the
      quantum (C2: B gains 17.1 s; C1: 4.2 s for A's 4.9 s). Weighing the
      two in every pause would be a switch-cost-aware policy change beyond
      D-069, which weighs remaining work against both switch costs only in
      its deadline guard; the catalog knows the switch cost, but A's
      remainder is generally unknown (`max_tokens` is a loose bound outside
      `ignore_eos`). A suggestion for the owner, not made in S3; nothing
      argues for moving the 30 s quantum or 5 s minimum run. The defaults
      stand on this evidence, for the owner to keep (D-069).
- [ ] **Request control** (D-042): interactive and background classes,
      maximum queue waits, cancellation and bounded progress events.
      *B3 (2026-12-17, D-149):* `llmp-request-class`, a model's
      `max_request_class`, the client's `llmp-max-queue-wait` (streams
      included; refuses only work that never started) and `llmp-progress`
      SSE comment events (queue place, loading, running, paused); cancellation is a
      client leaving, as before ([runtime-serving.md](runtime-serving.md#request-control)).
- [x] **Release** (D-041, D-045): the final-turn flag, idempotent
      continuation close and the context-compacted release, with their wire
      names fixed here.
      - [x] **Release machine** (slice B1): `runtime/retention_release.h`'s
            ledger: lineage handles, close, compaction, final and no-retain,
            publication suppression (host-only).
      - [x] **Wire contract** (slice B2, D-148): `llmp-continuation`,
            `llmp-retain`, `POST /llmp/v1/continuations/close`, the
            compaction signal into the backend (runtime-serving.md
            "Continuation release").
      - [x] **Serving issues handles:** the node backend tracks its requests
            in the ledger from arrival (so a close covers queued turns) and
            answers closes. *R4 (2026-12-17):* cooperative chat turns are
            tracked from admission, return their handle and closes apply.
            *B2b (2026-12-18):* chat-shaped requests are tracked from their
            arrival (as received, before parsing; a close's matches kept
            for the admission's rendering), so a close or compaction covers
            turns queued for a swap or a slot (runtime-serving.md
            "Continuation release"). *B2c (2026-12-18):* the serial chat
            path (`NodeBackend::Complete`/`Resume`, the fallback when an
            empty cohort's first Start defers) admits, retires, parks and
            drops its turns with the cohort's code, from their arrival's
            record (`Exchange::arrival`), so every chat turn on either path
            carries its handle and is covered by closes and compaction
            (Llama 3.2 1B `DenseDecoderRetentionGpu` serial cases and the
            API `ReleaseWireTest` serial-queue cases on spark-b). By design
            (D-055 "Identity") literal prompts and non-text input carry no
            handle on either path.
- [ ] **Warm jobs** (D-041): capacity-constrained, never an implicit
      download. *Lead (2026-12-12, measure first):* in single-node over-memory
      A→B→A switching, once a turn ends (`finish_reason` `tool_calls` or
      `stop`) and GPU/SSD are completely idle during the client/tool
      round-trip, evaluate strictly idle-only, spare-headroom, preemptible
      warm-back of the most recently suspended model's evicted extents
      (yielding immediately on any incoming request; client-agnostic — no
      client execution-graph inference, active-turn eviction, or cross-Spark
      speculative prefill).
      *W1 (2026-12-18, measured; it does not pay):* over memory (DeepSeek V4
      ↔ Nemotron Bolt on `spark-b`, both orientations, 12 tool gaps of 10 s)
      the gap is wholly idle, but B's switch and turn leave 0.005–0.35 GiB of
      the 111 GiB budget free against the 7.4–7.7 GiB A's return reads back,
      so a spare-headroom warm-back could take at most 1.0003–1.0254x off
      A's time to first token, below rule 11's 1.05x; nothing is built
      ([experiment](experiments/m6-w1-warm/README.md)). Warming all of A's
      bytes would win 1.26–2.12x only by evicting B's cache on a guess of
      the next model (D-007 forbids it; a policy question for the owner).
      *W2 (2026-12-19), the D-041 job surface:* explicit warm jobs on the
      management API (`/llmp/v1/node/warm`, D-150 as amended;
      [runtime-serving.md](runtime-serving.md#warm-jobs)): a model's weights
      read into the budget's free room only (never evicting, D-007), never
      a download; an id, progress, status with the reason it stopped,
      cancellation and idempotent retry; stepped by the idle driver a
      bounded chunk at a time, yielding to any request. Open: warming a
      retained conversation's state (its spilled blocks) ahead of its
      continuation; the `llmp` CLI's `warm` command (M3.11's CLI).
- [x] **Diagnostics:** status, the admission what-if query, Perfetto trace
      export and eviction explanations; management controls for priorities,
      residency policies and trace capture; Prometheus `/metrics` with
      compatible health and load queries (D-044).
      - [x] **`/healthz` and `/readyz` on the chat listener** (D-145; slice
            A1): liveness and readiness probes without credentials, fixed
            bodies, rendered on the I/O thread (runtime-serving.md).
      - [x] **Perfetto trace export and trace capture** (slice D2, D-147):
            management-API start/stop/status/list/fetch/delete of a bounded
            capture of the driver's units, swaps, page-ins/outs, reclaims,
            spills and requests, written as Chrome JSON (0600) for Perfetto
            ([runtime-serving.md](runtime-serving.md#trace-capture)); an
            A→B→A capture (Qwen2.5-0.5B FP16 ↔ EXL3 4.0bpw) validated on
            `spark` 2026-12-15: 1,993 events, no drops, 16 page-in rows.
      - [x] **Status, the admission what-if, eviction explanations and
            management controls** (slice D1, D-150): `/llmp/v1/node/`
            `status`, `what-if` (a model's activation or a new prompt's
            room, from the activation's sizing and the reclaim order's
            selection, taking nothing), `evictions` (each reclaim's
            explanation, recorded from its selection, bounded) and the
            runtime overrides `priority` (`max_request_class`) and `memory`
            (`retained_state_gib`)
            ([runtime-serving.md](runtime-serving.md#node-diagnostics));
            validated 2026-12-18 on Qwen2.5-0.5B FP16 ↔ EXL3 4.0bpw
            (`NodeDiagnosticsGpu`, `spark` and the RTX 3080 Ti): the
            what-if's path, outgoing model, written-back bytes and weights
            read match the activation that follows, and the order's
            selection matches the reclaim it then records.
      - [x] **vLLM-compatible Prometheus `/metrics` for sparkDash** (owner,
            2026-10-22; D-044): this item's first slice. The snapshot and
            its text (slice A2), the route with its counting hooks (slice
            A3, runtime-serving.md#metrics), and the sparkDash `df6a223`
            observation (2026-12-19, `spark-b`) are in: all `/metrics` series
            populate `LlmProbe`'s LLM card cleanly (`prefillTps`, `generationTps`,
            `requestsRunning`, `kvCacheUsage`, `ttftP95Seconds`, `itlP95Seconds`),
            and an upstream sparkDash conflict was recorded
            ([docs/upstream/other.md](upstream/other.md): `LlmProbe._probeIsOllama()`
            matches llmpalooza's `/api/tags` route before reaching the vLLM
            `/metrics` fallback).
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
              (rule 3): vLLM main `7ba3df63cbe2` (2026-09-28; the local
              checkout has no release tag), `runtime/metrics.h`. Where each count comes from:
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
                channel's `queued_at` to the first unit that commits one of its
                tokens, and between later such units (`Exchange::Generated`
                from the backend's token callback, `api_stream.cc`), so a tool
                call's or a stop string's held-back tokens time as vLLM's
                engine times them.
              - `vllm:spec_decode_num_drafts_total`,
                `vllm:spec_decode_num_draft_tokens_total`,
                `vllm:spec_decode_num_accepted_tokens_total` (counters):
                `Llm::Counts`' `drafts` (the speculative units that proposed
                any: vLLM counts a draft only where tokens were proposed),
                `drafted` and `accepted` (`serving.h`).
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
- [x] **Storage scheduling:** demand reads mixed with spill write-back,
      inside the pinned write budget. *(M6 R5b2d, 2026-12-19: entry spills
      are gated on the bytes they newly write. R5b2e, 2026-12-19: their
      writes and reads run on the storage lane, pipelined through pinned
      staging slots, the entry published only once every write retired;
      R5b2f1, 2026-12-19: an idle conversation whose whole state is its
      entry moves onto the entry store instead of its slot's file;
      R5b2f2, 2026-12-19: multi-stage entries and shared-block group credit;
      R5b2f3, 2026-12-19: remaining conversations and swap/eviction
      write-backs moved onto the entry store, per-slot spill files /
      `StateKeeper` / D-105's kept record retired — closes R5.)*
- [x] Add the A→B→A workload and its regression thresholds to `check:spark`. *(M6 M2, 2026-12-20: `aba-check@<host>` in `tools/check` `spark` tier with M1 thresholds, 33/33 `test_check.py`, live `spark` 4/4 in 36 s.)*
- [ ] **Discrete GPU, secondary** (D-082; runs here on the single-node track
      ahead of M4 per D-144):
      the A→B→A fast swap, one model
      active and partial retention within device memory, on the
      workstation's discrete GPU (`mise run test -- native --gpu`), with
      its PCIe restore rate reported, within a configured device budget and
      with the landing zone reported apart from it. Whole-model swaps and
      paging within device memory only; no on-demand expert paging from the
      SSD there. Not an exit criterion. *(M6 G1, 2026-12-19: RTX 3080 Ti
      `sm_86` bounded `budget_gib = 8` `swap-table` 12/12 exact/`state_exact`
      and HTTP A→B→A with `entries/` spill/restore, partial weight retention,
      `staging` landing zone reported apart, and `idle_release_seconds` VRAM
      release verified; fixed `budget_gib` clamping host `startup_cap_` on
      discrete GPUs; [report](experiments/m6-g1-discrete-gpu/README.md). Full
      `mise run test -- native --gpu` suite not yet re-run.)*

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
      *STBLarge leads (2026-12-16; [joyzhang14-14/STBLarge](https://github.com/joyzhang14-14/STBLarge),
      AGPL-3.0 — ideas only, zero code reuse per D-003; measure first):*
      (1) **piece-level (`2 MiB`) I/O coordinator** with strict priority queues
      (`demand > predicted > background`), in-flight caps on non-demand pieces,
      early issue of `L+1` predictions as soon as `L`'s demand reads are queued,
      and settlement on real routing (hit / takeover / promote remaining pieces
      / cancel / abandon / demote landed mispredictions to eviction tail) —
      generalizes per transfer link for both Spark SSD paging and discrete-GPU
      3-tier VRAM ← pinned host RAM ← SSD overflow;
      (2) **stall-time lookahead + compute-as-pieces-land**: when estimated
      miss stall exceeds an adaptive threshold, run `L+1` attention + router on
      a low-priority GPU stream over partial state solely to queue predicted
      reads (restoring attention state before exact `L+1` execution, preserving
      D-008), and launch expert matmuls as weight pieces land with fixed-order
      reduction;
      (3) **online I/O-aware dynamic verification**: extend
      `AdaptiveDraftController` to fit `T_verify(n) = a + s·(n + 1)` online
      over timed forward passes (including miss stalls) so speculative depth
      shrinks automatically when extra draft positions trigger I/O misses.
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
- [ ] **Reasoning** (D-043, D-046, D-047): baseline protocol reasoning fields
      and streaming moved to M5 (D-144); here validate them end-to-end under
      demand-paged MoE on Gemma 4 and Ornith (acceptance case 7).
- [ ] **Constrained output** (D-043): basic `response_format` JSON object/schema,
      strict tool arguments, and `xgrammar` integration moved to M5 (D-144);
      here extend to one mask per speculative draft step with rollback in the
      shared sampler/verify path, and from [Locals](locals-assessment.md)
      (owner, 2026-10-22), generic over the grammar engine: budget-aware
      masking, a per-grammar-state minimum-completion table built when the
      grammar compiles (forced spans and the pushdown stack included) that
      masks any token after which no valid completion fits in the remaining
      `max_tokens`, so a length finish always leaves valid JSON or a closed
      call (check whether xgrammar exposes the table, else build it above it);
      and canonical forced spans (jump-forward) as certain-acceptance proposals
      in the speculation scheduler's verify rows, tokenized canonically with
      the boundary rule and healing, generalizing M3.5's forced begin sequence.
      Leads, measured after the above exist and only if they pay: tree decoding
      of a small candidate set with its forced spans in one pass (needs
      tree-masked attention rows; Locals has no measurement), computing the
      output head only for the allowed rows when few are allowed, and
      prompt-lookup drafts walked through the automaton and cut at the first
      disallowed token (beside the history-copy drafts above).
- [ ] **Sustained use:** a bounded multi-hour agent/subagent session on the
      pair with repeated switches, branches, cancellations (during I/O and
      while paused included), expiry by capacity and by test-shortened idle
      caps, and spill and restore.
- [ ] Demand-paged EXL3 MoE only if claimed, with its own routed-expert
      closure, kernel, quality and performance baselines (D-052); resident
      EXL3 MoE arrives with M4's models.
- [ ] **Layer-major prefill under paging pressure** (2026-12-12): when a
      multi-chunk prompt runs on an MoE model whose active weight working set
      exceeds the available residency budget (primary targets: discrete-GPU
      host-RAM MoE overflow below and >100 GB MoEs on one Spark in M9; never
      used when resident), reverse prefill from chunk-major to layer-major
      order over a bounded group of `G` chunks in causal order so each cold
      layer's experts load once per group rather than thrashing across chunks
      ([M0 feasibility study](experiments/paging-feasibility/full-study.md#consequences-for-the-implementation-plan)).
      Share the layer-sliced `StepProgram` design with M6's swap pipelining;
      preserve exact causal attention, recurrent/SSM state and
      `shared_in_stage` KV; charge the `[group_tokens, hidden_dim]`
      inter-layer activation buffer to `R_i`/`E_i` and honor D-050/D-069
      preemption at group boundaries.
- [ ] **Discrete-GPU host-RAM MoE overflow (secondary; reopens D-082 host-RAM
      tier, owner 2026-12-03):** after M7's Spark demand-paged MoE lands,
      extend the routed-expert catalog and pager on discrete NVIDIA GPUs (e.g.
      workstation 12 GB RTX 3080 Ti with 64 GB host RAM) with a pinned
      host-RAM overflow tier for cold routed experts. Keep dense weights,
      attention, KV cache, shared experts, and the hot expert working set
      resident in device VMM while paging cold experts from pinned host RAM
      over PCIe (with async prefetch/overlap; requires `iommu=pt` on Intel
      VT-d hosts for full Gen4 ×16 ~24–26 GB/s H2D). Measure PCIe streaming vs
      hybrid CPU execution for cold `C=1` overflow experts (where host DDR
      bandwidth exceeds PCIe weight streaming), and validate on a >12 GB MoE
      (e.g. `Qwen4-35B-A3B`). Not an M7 Spark exit criterion.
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
      [NWC](https://github.com/parda21/NWC),
      [ZipServ](https://arxiv.org/abs/2603.17435), and
      [STBLarge](https://github.com/joyzhang14-14/STBLarge)'s bit-exact 12-bit
      BF16 packing (with outlier list) and 2 MiB-chunk entropy-coded SSD +
      7-bit in-cache FP8 layout (AGPL-3.0 — ideas only, zero code reuse per
      D-003) are research leads, not adopted dependencies or Spark performance
      evidence for llmpalooza. Screen one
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
      *Pre-M5 structural review leads (2026-12-12, measure first):*
      - **Transformation-aware history drafting (2-tier):** (1) a `< 5 µs`
        token-ID-only prefix-strip probe (` `, `+`, `-` after `\n`) on a
        history miss with zero retokenization, staying inside M3.9's `27.8 µs`
        host bubble; (2) a volatile, budgeted, `principal_scope`-isolated
        raw-text ring invoked only on misses at line or JSON-string boundaries
        to strip line numbers, escape/unescape short continuations, and bridge
        models with different tokenizers (no 4× eager token indexes or
        per-step hot-path `Decode`+`Encode`). Gate on paired GB10 end-to-end
        A/B against M3.9's hybrid on both drafterless and neural-drafter
        models across JSON tool-call edits and diffs.
      - **Acceptance-profile polish:** thread already-computed
        `HistoryMatch::agreeing` into history scoring; if raising
        `AcceptanceProfile::kMaxDepth` from `7` to `15`, seed unwarmed depths
        `8..15` from the deepest warmed depth rather than the `0.50` prior.
        (Heterogeneous per-slot `Segment::rows` in `C >= 2` waves remains
        excluded unless M9 adopts row-independent `PlanKey`s + varlen ragged
        attention; 32–256 prefill-path verify is rejected.)
- [ ] **Shared-prefix batched decode attention (Hydragen-style, post-M6 paged
      KV, measure first)** (2026-12-12): for `C >= 2` concurrent sibling
      branches sharing a long physical KV prefix (16K–128K tokens) on
      global-attention and MLA layers (not GDN/SWA-majority layers), batch
      queries over shared physical prefix blocks and merge private tails via
      two-pass `(O, LSE)` online softmax. Gate on a standalone `C=2/4` kernel
      microbenchmark measuring actual DRAM-byte and wall-time savings before
      modifying the planner.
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
- [ ] **Victim policy:** compare global LRU, frequency/recency (including
      decayed use count within an LRU window, as in STBLarge's expert cache)
      and the cost-aware heuristic on identical recorded traces, with the confirmed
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

## M9.5 — Universal modalities, 3D generation & FITQ  `pending`

Goal: extend llmpalooza's shared component engine, importers, routes, and
transports across every remaining AI modality, input and output format, running
natively on GB10 without Python in the hot path, plus the FITQ trellis
quantization audit (split from M3.10 on 2026-12-09 per D-144 so the single-Spark
beta ships with the text LLM fleet without waiting on long-tail modalities).

**Entry:** M3.11 exit (independent of the two-Spark M4/M6a/M8 track; required
before M10 GA). Checkpoints and licenses are audited at entry (note:
`facebookresearch/sam-3d-objects` uses Meta's SAM License — never vendor or
copy upstream code; implement the architecture cleanly in Apache-2.0 components
and import user-provided checkpoints as untrusted prepared artifacts per
D-002/D-009).

**Scope:**

- [ ] **1. Media & perception modalities:** 3D generation & reconstruction (SAM 3D Objects, SAM 3D Body, TRELLIS/TRELLIS.2/Hunyuan3D/TripoSG, **Grog3D** [`facebook/grog3d@2ab6dfc7`]: multi-view VGGT-Ω point/camera reconstructor + DINOv3 ViT-L/16 + point-to-voxel local cross-attention + 3× 1.35B sparse-voxel flow-matching DiTs + TRELLIS.2 sparse-voxel shape/PBR VAEs + mesh repair & PBR `.ply`/`.glb` baking; `FAIR Noncommercial Research License` / `DINOv3 License` / `MIT`, imported as untrusted artifacts via safe `pytorch_zip`/safetensors readers per D-002/D-009, and **FLiTo** [`apple/FLiTo@71f2c7ac`]: 1-step & 4-step distilled plus 25-step flow-matching teacher single-image `518×518` DINOv2-conditioned latent-token generators over LiTo's Surface Light Field Tokenizer decoding to view-dependent 3D Gaussians and SDF/PBR meshes via `lito_new_ft_voxel.ckpt` + `lito_ovoxel_head.ckpt`; `apple-amlr` non-commercial research license, imported as untrusted artifacts via safe `pytorch_zip` checkpoint readers per D-002/D-009 without vendoring upstream code), dense vision prediction (SAM 2/3, Depth Anything V2, GroundingDINO, RT-DETR), image-to-SVG / OCR (**Unlimited-SVG** [`baidu/Unlimited-SVG@b6398465`, MIT]: `UnlimitedSVGForCausalLM` / `DeepseekOCRForCausalLM` declarative mapping, `DeepEncoder` SAM ViT-B 16× conv downsampler + CLIP-L-14 vision tower + `2D` tile tags + `2048×2048` alpha-on-white pad preprocessor over existing `DeepseekV2` non-MLA MoE decoder; also unlocks DeepSeek-OCR), music/SFX & stem separation (ACE-Step, Stable Audio, MusicGen, Demucs), V2V/ControlNet/LTX-2.5 audio+video/super-resolution (SeedVR2, ESRGAN, RIFE), real-time full-duplex speech-to-speech (Moshi, Qwen-Omni Talker, OpenAI Realtime), and multimodal embeddings & cross-encoder rerankers (`/v1/embeddings`, `/v1/rerank`).
- [ ] **1b. Ideogram 4.6 dev (`ideogram-ai/Ideogram-4.6-dev@3293483f` `bf16`, `ideogram-ai/Ideogram-4.6-dev-fp8@ba43c51b` `fp8`, & `ideogram-ai/Ideogram-4.6-dev-nf4@9de727a4` `nf4`, `Ideogram46Pipeline`):** Full T2I + precise reference-image editing, shared `bitsandbytes` NF4 support, and shared runtime LoRA support (superseding the open `ideogram-4-fp8` carry-over; gated weights under `LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL`, imported as untrusted user-provided artifacts per D-002/D-009, Apache-2.0 reference code in `ideogram-oss/ideogram4.6`):
  - 3-component no-CFG `Ideogram46Pipeline` mapping (12-step `V4_6_TURBO_12` flow-matching schedule, dropping `unconditional_transformer/`),
  - `AutoencoderKLFlux2` VAE encoder import + 4×4 latent patch packing (`ref_in_channels=512`), `ref_latent_proj`, `INPUT_IMAGE_LATENT_INDICATOR`, multi-reference MRoPE grids, and optional `diff_snapback` pixel-preserving blend for `/v1/images/edits`,
  - Shared dynamic LoRA adapter attach/toggle on the engine + enabling the `Qwen3-VL-8B-Instruct` vision tower in the Ideogram text encoder so the bundled `magic_prompt_lora/` (+ `lm_head.safetensors`) runs natively without loading a second LLM,
  - Shared `bitsandbytes` 4-bit NF4 container import (`quant_state.bitsandbytes__nf4`, `absmax`, `quant_map`, optional double-quant `nested_absmax`/`nested_quant_map`, and mixed `bf16` keep lists like `nf4_keep_bf16.json`) + on-chip NF4 decode/GEMM kernels,
  - D-142 quality & ABBA speed qualification + GB10 roofline optimization against `ideogram-oss/ideogram4.6` across all three quants (`bf16`, `fp8` `ideogram_fp8_weight_only`, and `nf4`).
- [ ] **1c. Additional high-impact capability models (audio diarization, visual RAG, document layout/OCR, talking-head & world-model video, diffusion LLMs, matting):**
  - **Speaker diarization & streaming VAD:** `pyannote/speaker-diarization-3.1` / `community-1` and `Silero VAD` — stateful streaming VAD, sliding-window speaker segmentation + speaker-embedding clustering, and speaker-attributed `/v1/audio/transcriptions` output.
  - **Full-page document OCR & dedicated table/layout parser:** `DeepSeek-OCR` (via `DeepEncoder`), `olmOCR` / `Unlimited-OCR-2`, and dedicated layout + table-structure parsing (`Granite-Docling` / `Docling` / `PaddleOCR-VL` / `PP-Structure`-class reading-order, bounding-box, formula, and HTML/Markdown table extraction).
  - **Late-interaction multi-vector visual retrieval:** `ColQwen2` / `ColPali` — per-patch multi-vector document/page embeddings and fast GPU **MaxSim** late-interaction scoring on `/v1/embeddings` and `/v1/rerank`.
  - **Audio-driven talking-head / lip-sync video:** `Wan2.2-S2V` / `Hallo3` / `LivePortrait` — frame-aligned audio cross-attention into temporal video DiTs, reference portrait identity preservation, and synchronized A/V muxing.
  - **Interactive / causal-chunk video world models:** `Matrix-Game` / `HY-World` — causal / block-causal KV-cached streaming video diffusion over WebSocket conditioned on live per-chunk action/camera inputs.
  - **Open masked / block-diffusion LLMs:** `LLaDA` / `Dream` — bidirectional non-causal iterative parallel unmasking, confidence-guided remasking, and block-diffusion KV caching on concrete open weights (exercising D-068's diffusion-decoding path).
  - **High-res foreground matting & alpha extraction:** `BiRefNet` / `RMBG-2.0` — multi-scale high-resolution matting decoders producing 4-channel RGBA / alpha-matte outputs (paired with bucket 2's alpha-channel image/video containers).
- [ ] **2. Extended input/output formats & transports:** MP3/Opus/FLAC/OGG/M4A codecs, WebP/AVIF/16-bit PNG/EXR/alpha-video containers, `.glb`/`.gltf`/`.ply`/point-cloud 3D inputs, and WebSocket bidirectional streaming.
- [ ] **3. Specialized non-media domains:** Time-series forecasting (Chronos, TimesFM, Moirai), tabular foundation models (TabPFN), VLA/robotics (OpenVLA, π0), and scientific/molecular structure (ESM, Boltz).
- [ ] **4. FITQ (`Morrowmake/fitq`):** Audit open spec, license (D-003/D-017), container layout, conformance vectors, and checkpoint ecosystem; if approved, add native import + branchless LUT-free decode kernels and qualify on GB10 and RTX 3080 Ti.

**Exit criteria:**

- Every M9.5 target model imports cleanly as a prepared artifact, passes
  independent reference quality gates, and meets D-142 `>= 1.000×` and GB10
  hardware-roofline targets; all new HTTP, async job, WebSocket, and MCP routes
  pass end-to-end serving, batching, memory admission, spill, and cancellation
  tests on GB10.

## M10 — Product and first release  `pending`

Goal: the remaining confirmed product scope, and a first tagged 0.x GA release
that a stranger can install from the project's package repository and run
(owner, 2026-09-23).

**Entry:** M9 and M9.5 exits. The owner may pull an item forward once its dependencies
exist (for example the Ollama chat/generate profile or tokenization endpoints
after M5, or the dashboard after M6's management controls); the GA release
itself waits for every earlier exit. Each model added for embeddings or
reranking is named at entry with its pinned reference engine and numerical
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
- [ ] **Ollama subset (remaining inference routes)** (D-041, D-045): read-only
      discovery (`GET /api/tags`, `POST /api/show`, `GET /api/version`, `GET /`)
      already landed in M5 (D-144); here add `/api/chat` and `/api/generate`
      with the `keep_alive` mapping, tested with a named Ollama-native client
      including its load-time bound.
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
- [ ] **Packaging (GA promotion & OCI)** (D-027): promote the signed Debian/Ubuntu
      `apt` repository (`arm64` + `amd64`, shipped for beta in M3.11) to GA with
      optional copyleft modules in the default install + build-time opt-out
      (D-080) and drain-before-restart upgrades; and, secondary (D-098), an OCI
      image built from the release `.deb` with its published io_uring seccomp
      profile and documented run flags, checked by serving a request on a Spark.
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
