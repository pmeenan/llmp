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
| M3.8 Qwen4-35B-A3B support & optimization | Full native support, quality verification, and GB10 roofline optimization for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) across all checkpoint formats (GGUF, BF16, official FP8, RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3, MLX-4bit), 128-part `0 B`-VRAM SSD/page-cache n-gram PLE, ViT vision tower, native `1207` MTP and external DFlash2 drafters, and shared lossless optimizations qualified against Ferrite-Qwen4 v6, Djordje 3-patch vLLM, Mia TensorFold Zig, llama.cpp, ExLlamaV3, vLLM, SGLang, and TensorFold v1.4.0 | M3.7 |
| M3.9 Hybrid drafter + history-copy adaptive speculation | Combine neural drafters (MTP / assistant / block) with adaptive history-copy speculation (`AdaptiveDraftController`) per slot: opportunistic history-first on strong exact n-gram hits and automatic fallback when drafter acceptance drops or $K$ shrinks, with bounded verify-row budgets, clean stateful-drafter catch-up, and verified throughput gains on code-editing and tool-calling workloads without regressing prose or exact verification | M3.8 |
| M3.10 Text LLM & drafter fleet | Bring-up, drafter pairing, D-142 qualification (`>= 1.000×`), and GB10 hardware-roofline optimization across the 37-checkpoint project-validated text LLM/drafter fleet (`LFM2.5-8B-A1B`, `MiniCPM5-2B`/`15B-A2.5B`, `Granite-4.2-8B`, `Mistral-Small-4-119B` NVFP4+EAGLE, `Nemotron-3.5-Bolt` GGUF+`LiLiCorr`, `Nemotron-3.5-Lightning` DSpark, `Inkling-2-Mini` GGUF+DSpark, `Ternary-Bonsai-27B` DSpark, `Clef`/`Clef-Flash` GGUF, `Gemma-4` remaining quants/MTPs, `Qwen4-35B-A3B` standing-store pins) — universal modalities, 3D generation, Ideogram 4.6 dev, and FITQ moved to M9.5 (D-144) | M3.9 |
| M5 Single-node front door, importer & client acceptance | Productized importer/verifier, the three client protocols (`/v1/chat/completions`, `/v1/responses`, `/v1/messages` + `count_tokens`), `/v1/models` (OpenAI + Anthropic shapes), Gemini API (`v1beta`), FIM (`/infill`, `/v1/fim/completions`), read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`), protocol reasoning & basic JSON-schema constrained output, TLS, service hardening, and unmodified Claude Code / Codex / OpenCode / Gemini CLI / FIM acceptance (moved ahead of M4, D-144) | M3.10 |
| M6 Single-node concurrency, partial retention & switching | Multi-model concurrent execution (lifting single-resident/shared-workspace limits), A→B→A with partial eviction and bounded spill/restore, switching policies, `x-claude-code-context-compacted` release, `/healthz`, `/readyz`, and vLLM-compatible + `llmp_` Prometheus `/metrics` (moved ahead of M4, D-144) | M5 |
| M3.11 Single-node CLI beta release | Beta-quality single-node CLI release for Debian/Ubuntu Linux (DGX Spark `arm64` primary, `amd64` discrete NVIDIA secondary) built on M5 + M6: self-documenting CLI & shell completions, `llmp init`/`config`/`model`/`service`/`chat`/`bench`, `llmp top` live console monitor, Tailscale bind/TLS CLI ergonomics, signed Debian/Ubuntu `apt` repository, and clean-machine install verification (`0.x-beta`) | M6 |
| M4 Two-Spark fast swap | GLM-5.3 Flash, then DeepSeek v4.1 Flash (plus Ergo / Inkling-2-Small candidates), sharded over both Sparks in the same cycle, with their image (and GLM's video) inputs (pushed behind the single-Spark beta, D-144) | M3.11 |
| M6a Configured placement | Conductor, enrolled nodes, whole-model placement and routing | M4, M6 |
| M7 Demand-paged MoE | Exact expert paging; Gemma 4 and Ornith as daily drivers under demand misses, plus advanced grammar masking/jump-forward and discrete-GPU host-RAM MoE overflow | M6 |
| M8 Sharding under pressure | Sharded execution correct under asymmetric pressure, cancellation and failure, with coordinated admission | M4, M6a, M7 |
| M9 Performance | D-036's benefit target on a library larger than memory; the remaining speculative and diffusion decoding | M7; M8 before exit |
| M9.5 Universal modalities, 3D generation & FITQ | Remaining non-beta modalities split from M3.10 (D-144): Ideogram 4.6 dev (`bf16`/`fp8`/`nf4` + NF4 + dynamic LoRA), 3D generation (`sam-3d-objects`, SAM 3D Body, TRELLIS/TRELLIS.2, `grog3d`, Hunyuan3D), dense vision (SAM 2/3, depth, detection, pose), SVG/OCR, diarization/VAD, `ColQwen2`/`ColPali` MaxSim, talking-head & world-model video, `LLaDA`/`Dream` diffusion LLMs, matting, music/SFX & stems, duplex voice WebSocket, extended codecs/containers, time-series/tabular/VLA/molecular, and FITQ audit | M3.11 (independent of two-Spark track; required before M10 GA) |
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

## M3.8 — Qwen4-35B-A3B support and optimization  `in progress`

Goal: deliver first-class native support and GB10 hardware-roofline performance
for **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, Apache-2.0) across every archived
checkpoint format, vision tower, and speculative drafter (native `1207` MTP and
external DFlash2), held to **both** the D-142 `>= 1.000×` fastest-reference
qualification floor (against Ferrite-Qwen4 v6, Djordje 3-patch vLLM, Mia
TensorFold Zig, llama.cpp, ExLlamaV3, vLLM, SGLang, and TensorFold v1.4.0)
**and** M3.7's GB10 hardware-roofline optimization standard. Every optimization
lands in shared components, patterns, or kernels (D-107). (Universal modalities,
3D generation, and FITQ moved to M3.10 by owner direction on 2026-12-07 so M3.8
focuses exclusively on Qwen4.)

**Scope (progress as of `2026-12-09`, `HEAD 52d11ae8` — Wave 1 [15 slices] + Wave 2 [`03b885a3..ba7746a5`] + Wave 3 [`2a74b3cc..1eb8c5e1`] + Wave 4 [`43c47ef6..603c9c27`] + Wave 5 [`c9f674a7..52d11ae8`] landed, jointly `nsys` roofline-signed-off):**

- [x] **1. Core `qwen4_moe` / `qwen4_moe_text` mapping, 128-part `0 B`-VRAM PLE & Safetensors/GGUF import (`ace5971f`, `e04735e3`):**
      - Mapped `qwen4_moe` / `qwen4_moe_text` (`Qwen4MoeForConditionalGeneration`)
        onto shared `qwen4exp`, normalized 1-based `ple_layer_ids: [2]` →
        0-based `layers.1.ple.*`, and added 128-part split n-gram PLE (`0 B`
        VRAM SSD/page-cache + resident, BF16 / scalar-scale FP8 / GGUF
        `per_layer_token_embd`).
      - Added native Qwen4 `tiktoken.model` / `tokenizer-compat/` discovery,
        GGUF `"qwen4"` pre-tokenizer preset (`10/10` bit-exact vs `llama.cpp
        b13043` and HF `transformers 5.27.0`), and all 3 archived chat template
        SHA-256 hashes.
      - Imported and verified end-to-end on GB10 with zero overrides:
        `Qwen/Qwen4-35B-A3B-FP8@aeea6b31` (official block-FP8),
        `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` (`modelopt` NVFP4 + FP8 PLE),
        `kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn@629eca16` (`compressed-tensors`
        NVFP4 experts + block-FP8 dense/attn), `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9`
        (`Q4_K_M`, `Q8_0`), and `unsloth/Qwen4-35B-A3B-GGUF@252c8a4e` (`UD-Q4_K_XL`).
        *(Note: `Qwen/Qwen4-35B-A3B@e45bb952` BF16 truth mapping, tokenizer, and
        ViT tower are verified on CPU; full-model GB10 BF16 truth execution is
        not yet run.)*
- [x] **2. Native `1207` MTP, external DFlash2 (`K=7`/`B=8`) & QSA indexer ring fix (`53ecb2e5`, `e71a56ac`, `ecf2f050`):**
      - Native 1-layer hybrid `full_attention` `1207` MTP across safetensors
        (fused BF16 & split FP8), GGUF (standalone `mtp-*.gguf` & unsloth
        `blk.40`), EXL3 (`mtp{2,4,6}.safetensors`), and MLX (`model-mtp.safetensors`),
        with `kMtpFolds` / `kMtpNativeFolds` verified on GB10.
      - External **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55`,
        Apache-2.0, `block_size=8`, `selector_top_k=16`) generalized to `qwen4exp`
        with `TapPoint::kLayerMixed` (`attn_mix` output at `tap_layer + 1`,
        lifting code greedy AL `2.54 → 4.506`) and shared `VerifyWidthSelector`
        adaptive verify trimming (`+23.9%` C1 prose vs fixed `K=7`).
      - **Power-of-2 QSA indexer ring alignment** (`QsaCellAlign(ratio)`) landed
        and verified across unit and GB10 speculative runs. *(Note: D-092
        bit-exact `exact_verify=true` mode remains gated to Gemma 3/4 GGUF; under
        `exact_verify=false`, plain `M=1` vs `+MTP`/`+DFlash2` `M>1` can diverge
        on near-tie logits.)*
- [x] **3. EXL3, MLX-4bit & ViT vision tower (`qwen4_moe_vision` / `qwen3vl_merger`):**
      - **EXL3 (`9239f132`, `f377c83c`, `bc0cfcfe`, `30887869`, `97f33fcd`, `02acbd19`, `b4f21648`, `603c9c27`, `c9f674a7`) — done:**
        `turboderp/Qwen4-35B-A3B-exl3` (`2.65`/`4.17`/`6.08` bpw) with
        `exl3_ngram_trellis` 128-shard PLE (`Exl3RingRowsKernel`), standalone
        `mtp{2,4,6}.safetensors`, `4.17 bpw` on GB10 **formally D-142
        `QUALIFIED`** (`n=3` ABBA `tools/parity_gate.py --equiv-bound 0.01`,
        `rc=0` vs `ExLlamaV3 v1.7.1`: `prefill_8k_warm` `1.0359×` [`3,844–3,882`
        vs `3,683–3,754`], `decode_c1_vs_ctx0` `1.0250×` [`62.11–62.29` vs
        `59.62–61.26`], `decode_c1_vs_ctx256` `1.0238×` at `b4f21648`; lifted
        in `c9f674a7` to **`63.17 tok/s`** C1 ABBA [`+1.30%` vs `62.36`,
        `62.68` single-run] and **`172.92 tok/s`** C4 Agg ABBA [`+1.79%` vs
        `169.88`, wall `+2.19%`, **`176.17`** decode-only], `190/190` 8-bit
        projections at `M=4` on `exl3_gemv_128_pdl`, `0`
        `exl3_mgemm<8>`/`exl3_gemm<8>`), and `2.65 bpw` on `wsl` RTX 4080 Super
        (`sm_89`, 16 GB, `budget_gib=0`, `0 B` VRAM PLE: `5,486.2 tok/s` 4K pf
        `+35.9%`, `96.6–98.0 tok/s` C1 `+8.7–10.2%`, `ModelRunner::Setup()`
        passing at all chunks `4096/2048/1024`, `max_slots=4`).
      - **MLX-4bit (`9239f132`, `04fbc48d`, `e2b41a29`, `730b3468`, `1eb8c5e1`, `ba8b9dae`, `52d11ae8`) — done:**
        `unsloth/Qwen4-35B-A3B-MLX-4bit@ee9d2107` (`language_model.model.*`,
        general `{4,5,6,8}`-bit `AffineGroupedPipe` + L2-tiled HC corridor
        `DequantAffineToHalfKernel<HalfT>` + zero-SMEM streaming warp &
        intra-CTA Warp-K-Reduce 8-bit affine decode `M=1..8` + `kWidth=8` 5-bit
        MoE, 128-shard affine PLE, `qwen4_moe` zero-centered norm fold,
        `model-mtp`) verified end-to-end on GB10 (**`4,278.7 tok/s`** warm 8K pf
        on `7,904`-tok ABBA [`+1.5%` vs `4,213.9`], **`4,451.4 tok/s`** median
        on `8,108`-tok bench prompt, `HcMixBf16` `158` calls `106.8 ms` → `4`
        calls `1.21 ms`; **`58.98 tok/s`** plain C1 [`+31.1%` vs `45.0`,
        `77.7–79.0%` of 235 GB/s overall; 8-bit dense kernels `~92–94%` of 235
        GB/s], **`135.9` cold / `144.41 tok/s` warm** C4 Agg [`+39.0%` vs
        `103.9`], `+MTP` **`75.21 tok/s`** code [`+19.4%` vs `63.0`], `66.33`
        prose, `83.38` 8K decode).
      - **ViT vision tower (`4228be55`, `d334f38e`) — done:** wired across
        Safetensors, GGUF `mmproj`, MLX, and EXL3 (`14/14` `vision_mapping_test`,
        `32/32` `vision_blocks_test` on CPU); end-to-end GB10 GPU multimodal
        parity verified against `llmp-llamacpp-reference:20261207` golden
        reference (`shapes-a.png` + `photo-a.png`) across **GGUF (`mmproj`),
        Official FP8, and EXL3 Trellis** (`side.ngram` media rows + multi-part
        typed encoders + F16 `conv.spatial`).
- [x] **4. Shared lossless GB10 & cross-GPU optimizations (default-on, D-107, `0` PDL / `0` `ARCH_GATING` violations):**
      - **Wave 1 (`ace5971f..30887869`):** `0 B`-VRAM 128-part n-gram PLE;
        exact FP32 2×16 Schur-complement WY `GdnChunkedKernel` + 4-way
        `QsaAttnPrefill4Kernel` + `QsaSelectStreamKernel` (`ef984238`);
        fused BF16/F16 Hyper-Connection corridor (`5ba9a132`, `30887869`);
        Block-FP8 MoE W8A8 TC prefill & streaming GEMV decode (`96cc2e25`);
        `M=1..8` BF16 streaming GEMV/siblings + NVFP4 batch crossover
        (`019d81be`); shared `VerifyWidthSelector` (`ecf2f050`).
      - **Wave 2 (`03b885a3..ba7746a5`):** overlapped paged-PLE prefetch +
        discrete-GPU `StartupBudgetCap` (`03b885a3`); L2-resident HC corridor
        strip-mining + 8-wide `MoeCombineSortedHcPrepFast8` (`52a7eca6`,
        `e2211b60`, `d52ce415`); Block-FP8 MoE 2-CTA/SM pipelining + sorted
        inline-quant corridor + `bf16_moe_down` (`a51d2214`, `cb3a5e64`);
        EXL3 L2 sub-chunking, descending `order`, F16 scratch & high-bit decode
        tuning (`97f33fcd`, `02acbd19`); GDN chunked SMEM staging (`1.16×`) +
        capability-gated 2-CTA cluster split (`608eb073`); NVFP4 `BM=64` fused
        GLU+quant with CUTLASS-swizzled scales + L2 gate (`d230aea0`); MLX
        `{4,5,6,8}`-bit `AffineGroupedPipe` + `AffineGroupedVector`/`M1`
        (`e2b41a29`, `730b3468`); mixed-quant `hc_attn` fusion (`-339 ms`) +
        `Q80Int8MmaKernel` tuning + `kPreparedI16ProductGlu` (`ba7746a5`).
      - **Wave 3 (`2a74b3cc..1eb8c5e1`):** `ProductPolicy::compact_expert_min_rows`
        `2048 → 256` + `Q5_K` `bf16_moe_down` evidence (`2a74b3cc`, `UD-Q4_K_XL`
        8K warm pf `2,994 → 3,195 tok/s` `+6.7%`, `40/40` fused GLU); separate
        discrete-GPU `"host"` catalog domain for host-pinned PLE landing/cache
        buffers + capability-gated Ada `sm_89` FP8 corridor tolerance (`3781a01b`);
        4-deep HC decode prefetch (`hc_down` `233.4 GB/s` = `99.3%` ceiling),
        128-thread `GemvBf16HcFoldKernel` (`235.8 GB/s` at `t=1`, `+5.4%` at
        `t=4`), vectorized `HcLoadInject8<kGeneric>` (`82a878ae`); non-coop PDL
        `128`-col `K=8` `exl3_gemv_128_pdl` + wave-balanced `CTA_WK=4`
        `exl3_moe_coop` (`b4f21648`, qualifying `EXL3 4.17 bpw`); zero-SMEM
        streaming warp + intra-CTA Warp-K-Reduce 8-bit affine decode (`1eb8c5e1`,
        lifting `MLX-4bit` C1 plain decode `+31.1%` to `58.98 tok/s`).
      - **Wave 4 (`43c47ef6..603c9c27`):** pre-draft `VerifyWidthSelector` +
        separate `plain_ms` cost model (`43c47ef6`, `Kenwaylabs +DFlash2` warm
        C4 Agg `100.4 → 130.46 tok/s`, `99.4%` of plain `131.2`); PDL on all 5
        grouped routing kernels (`0` violations) + fused `down_proj` descriptor
        emission in `RouteKernel` eliminating `40`
        `RouteDescriptorsOnlyKernel` launches/tok (`7c418142`); capability-gated
        `PairListJ = 128` for custom `STACK:0` `128×128` INT8 MMA
        `Q4K`/`Q5K`/`Q6K`/`Q80` routed MoE GLU (`c1dfea09`, ABBA `+0.67%`
        `Q4_K_M`, `+0.97%` `UD-Q4_K_XL`, `+1.69%` `Q8_0`); zero-SMEM 8-bit
        streaming warp + Warp-K-Reduce decode `M = 2..8` + `kWidth = 8` for
        5-bit MoE `K <= 512` (`ba8b9dae`, `MLX-4bit` C4 Agg `+39.0%` to `135.9`
        cold / `144.41` warm, `+MTP` code `+19.4%` to `75.21`); `exl3_gemv_128_pdl`
        `K = 6/8` & narrow `M = 1..8` + `fused_gu` `ksplit_a >= 1` + 3× faster
        partial `rotate_chunk` (`603c9c27`, `EXL3 4.17 bpw` C1 `62.51–62.58
        tok/s` `1.032×` `ExLlamaV3 v1.7.1`, C4 Agg `170.59 tok/s` / `162.01`
        wall).
      - **Wave 5 (`c9f674a7..52d11ae8`):** EXL3 partial-K slice rotation in
        `exl3_gemv_128_pdl` + compact per-CTA `sh_A` & full `M<=8` gate
        (`c9f674a7`, `0022-llmp-m38-exl3-pdl-partial-k-rot.patch`, `190/190`
        8-bit projs at `M=4` on `exl3_gemv_128_pdl`, `0`
        `exl3_mgemm<8>`/`exl3_gemm<8>`, `EXL3 4.17 bpw` ABBA C1 `62.36 → 63.17
        tok/s` `+1.30%` [`62.68` single-run], C4 Agg `169.88 → 172.92 tok/s`
        `+1.79%`, wall `+2.19%`, `176.17` decode-only); memoize
        `cudaFuncSetAttribute` via `PerDeviceMaxSmem` across 23 kernel & CUTLASS
        3.x sites (`fd525c0f`, `src/kernels/device/cuda_smem_cache.cuh`, `0`
        calls / `0 ms` across all warm 8K runs); L2-tiled HC corridor prefill
        for quantized GGUF and affine weights (`52d11ae8`, `llmp.gemm.bf16_q`,
        `llmp.gemm.bf16_q.hc_fold`, `HcInjectKind::kQ8_0`,
        `DequantAffineToHalfKernel<HalfT>`: `GGUF UD-Q4_K_XL` `7,903–7,904`-tok
        warm 8K pf `3,163.6 → 3,864.5 tok/s` `1.222×` `+22.2%` `-453 ms` TTFT
        ABBA [`4,039.3` final `52d11ae8` run vs `3,293.9` at `603c9c27`,
        `+22.6%`], `HcMixVec+HcNormBf16In` `275.4 → 2.15 ms`; `GGUF Q4_K_M`
        `7,903–7,904`-tok warm 8K pf `3,761.8 → 4,203.1 tok/s` `1.117×` `+11.7%`
        `-221 ms` TTFT ABBA [`4,336.7` final `52d11ae8` run vs `3,912.3` at
        `603c9c27`, `+10.8%`], `HcMixVec+HcNormBf16In` `133.9 → 1.11 ms`;
        `MLX-4bit` `7,904`-tok warm 8K pf `4,213.9 → 4,278.7 tok/s` `+1.5%`
        ABBA [`4,451.4` median on `8,108`-tok bench prompt], `HcMixBf16` `158`
        calls `106.8 ms` → `4` calls `1.21 ms`).
      - **Verification & Joint `nsys` Sign-Off (`52d11ae8`):** `spark-b`
        `-LE 'models|timing'` (**`5,872` passed [`4,901` CPU + `971` GPU], `0`
        failed, `5` verified skips**), `tools/pdl_audit.py` on `llmp-runtime`
        (`-arch sm_121a`: **`14,973` functions, `0` violations**),
        `tools/llmp_boundaries.py` (`0` problems), fresh `52d11ae8` `nsys`
        sanity re-profiles across all 6 Qwen4-35B-A3B formats on both Sparks
        (`0` `*Synchronize`, `0` `cudaFuncSetAttribute`, `0`
        `RouteDescriptorsOnlyKernel`, `0` `op_silu`, `0`
        `exl3_mgemm<8>`/`exl3_gemm<8>` on decode) — **jointly signed off as
        hardware-roofline complete**; `wsl` `sm_89` (`3781a01b`) `AffineGrouped`
        `8/8 PASS`, `fp8_moe_gpu_test` **`9/9 PASS`**, and
        `ModelRunner::Setup()` passing at all chunks `4096/2048/1024`
        (`max_slots=4`, `budget_gib=0`). Full GB10 & `sm_89` numbers recorded in
        [optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8).
- [ ] **5. Opt-in quality-tradeoff modes (off by default, D-108/D-130), remaining follow-ups & D-142 qualification:**
      - `fp8` and `q8_0` QSA KV modes supported across the new QSA prefill/decode
        kernels (`ef984238`); **open:** `nvfp4` QSA KV cache mode (`7.1 GiB` for
        1M ctx).
      - **Qualification progress:** **`ggml-org` GGUF `Q4_K_M` formally D-142
        `QUALIFIED`** (`n = 3` interleaved ABBA `tools/parity_gate.py
        --equiv-bound 0.01`, `rc = 0` vs `llama.cpp b13043`: `2.05×` `[2.01,
        2.09]` pre-W2-12, `2.42×` pf / `1.13×` C1 post-W2-12, lifted further in
        `52d11ae8` to `4,203.1` warm 8K pf ABBA [`+11.7%`] / `4,336.7` final
        `52d11ae8` run); **`EXL3 4.17 bpw` formally D-142 `QUALIFIED`** (`n = 3`
        interleaved ABBA `tools/parity_gate.py --equiv-bound 0.01`, `rc = 0` vs
        `ExLlamaV3 v1.7.1`: `prefill_8k_warm` `1.0359×`, `decode_c1_vs_ctx0`
        `1.0250×`, `decode_c1_vs_ctx256` `1.0238×` at `b4f21648`; lifted in
        `c9f674a7` to `63.17` C1 ABBA [`+1.30%`] / `172.92` C4 Agg ABBA
        [`176.17` decode-only]); GB10 sweeps and joint final `nsys` roofline
        sign-off completed across all 6 GPU-profiled formats (see
        [optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8)).
      - **Open:** formal `n >= 3` interleaved ABBA qualification for remaining
        formats, standing v1 store publication (`selfart-v1-artifacts` /
        `v1-ids.json`) and approval-table registration in
        `src/runtime/approvals.cc` (`0` Qwen4-35B-A3B rows pinned yet), and
        full-model GB10 BF16 truth run.

**Exit criteria:**

- Every archived Qwen4-35B-A3B checkpoint format (GGUF, BF16, official FP8,
  RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3, MLX-4bit), ViT vision tower,
  native `1207` MTP, and external DFlash2 imports cleanly as a prepared artifact,
  passes independent reference quality gates (and D-092 exact-verify parity for
  drafters), and meets **both** the D-142 `>= 1.000×` fastest-reference floor
  **and** M3.7's GB10 hardware-roofline efficiency standard (recorded Layer-1
  bandwidth/TFLOPs roofline + Layer-2 telemetry in `docs/optimization-inventory.md`
  and `src/runtime/approvals.cc`).
- All checks (`check:full`, `smoke.boundaries`, `pdl_audit.py`, `spark-native`
  on both Sparks, and Qwen4 model tests) pass with zero regressions on existing
  models.

## M3.9 — Hybrid drafter + history-copy adaptive speculation  `pending`

Goal: allow models with a configured neural drafter (stored MTP layers,
companion autoregressive drafters, or block drafters) to combine neural
drafting with adaptive history-copy speculation (`ema_history_` /
`AdaptiveDraftController`) per slot, capturing zero-drafter-compute speedups on
code-editing, diff, verbatim-quote, and tool-calling workloads where prompt and
recent-history matches outperform or complement the drafter.

**Scope:**

- [ ] **Lift the mutual-exclusion constraint cleanly (`src/engine/decoding.cc`,
  `src/runtime/component_build.cc`, `src/runtime/llm_execution.cc`):**
  - Allow `DecodingMode::history_depth > 0` alongside `!mode.drafters.empty()`
    when configured as per-step **alternatives** (not concatenated), so
    `DecodingMode::verify_rows()` sizes to `max(drafter_rows, history_depth) + 1`
    rather than summing them and inflating verify graph shapes or workspace.
  - Wire `DecodingPolicy::history_propose` on drafter-equipped `Llm` instances
    and preserve D-092 exact-verify / greedy bit-for-bit guarantees and
    stochastic rejection-sampling correctness.
- [ ] **Dual trigger & adaptive arbitration (`AdaptiveDraftController` /
  per-slot arbiter):**
  - **Fallback on drafter drop:** when the drafter's adaptive controller
    (`ema_draft_` or `DraftSchedule`) shrinks $K$ or pauses to $K = 0$, allow
    `ema_history_` to supply proposals if a history match exists (backing off
    automatically when history acceptance is also low).
  - **Opportunistic history-first on strong exact matches:** when CPU history
    lookup finds a match meeting a minimum match-length threshold (tuned so
    stateful-drafter catch-up never outweighs the saved draft passes), let
    history propose directly and skip the GPU drafter pass for that step.
  - Keep `ema_draft_` / `DraftSchedule` and `ema_history_` accounting strictly
    isolated so steps handled by one proposer never bias the other's EMA or
    probe cadence; optionally extend `DrafterChoice`-style expected
    accepted-tokens-per-ms arbitration when both are active.
- [ ] **Stateful drafter KV / feature-tap catch-up:**
  - Verify zero-overhead switching for `borrows_target` / `anchored` drafters
    (no private drafter KV).
  - For stateful autoregressive drafters (`catch_up = true`, e.g., Qwen3.8 MTP),
    ensure committed tokens from history-handled steps advance/catch up
    `cursor_` and drafter KV cleanly on the next drafter step without stale
    state or extra full-prompt re-prefill, and measure the exact catch-up
    break-even threshold.
- [ ] **Unit tests & real-model ABBA qualification (GB10):**
  - Unit tests covering hybrid mode validation, `verify_rows()` sizing,
    isolated EMA updates, fallback on drafter collapse, opportunistic
    preemption, stateful-drafter catch-up, greedy bit-for-bit parity (D-092),
    and stochastic sampling (`temperature > 0`) under C1/C2/C4 batching.
  - Interleaved ABBA benchmarks on GB10 with real drafter-equipped models
    (e.g., Qwen3.8 MTP, DeepSeek V4 DSpark) across three workload classes:
    code-editing / diff traces, structured tool-calling traces, and
    high-entropy prose (no-regression check).

**Exit criteria:**

- Hybrid drafter + history-copy speculation is enabled by default for
  compatible drafter-equipped models, passes all unit and D-092 exact-verify
  correctness checks (greedy and sampled, C1/C2/C4), and achieves measured
  ABBA throughput gains on code-editing and tool-calling traces on GB10 while
  staying within the 1% parity bound (`>= 0.990×` 95% lower bound, `ci_high >= 1.000×`)
  on high-entropy prose where history rarely matches.

## M3.10 — Text LLM & drafter fleet  `pending`

Goal: deliver full native support, `approvals.cc` qualification (`>= 1.000×`
D-142 ABBA vs fastest reference), speculative drafter pairing, and GB10
hardware-roofline optimization across all 37 distinct project-validated text
LLM and drafter checkpoint revisions (46 staged copies across `spark` and
`spark-b`) ahead of the single-Spark beta. *(Owner direction, 2026-12-09,
D-144: non-text universal modalities, 3D generation, Ideogram 4.6 dev,
diffusion LLMs, and the FITQ audit moved to post-beta **M9.5** so the beta
ships with the full daily-driver text LLM fleet without waiting on long-tail
modalities.)*

**Entry:** M3.9 exit. Checkpoints and licenses are audited at entry (D-002/D-009).

**Scope:**

- [ ] **Project-validated 37-checkpoint text LLM & drafter fleet bring-up, drafter pairing & GB10 roofline optimization:**
  - **New model families (declarative mapping + native import + quality/speed qualification):**
    - `LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831` (`Q8_0`) + `LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF@7ba04ee5` (`F16` DSpark drafter)
    - `openbmb/MiniCPM5-2B-GGUF@8ad02b78` (`F16`, `Q8_0`) + `magnitudedev/MiniCPM5-2B-DSpark-GGUF@fbc306af` (DSpark drafter, archived as `MiniCPM5-2.6B-DSpark`)
    - `openbmb/MiniCPM5-15B-A2.5B-GGUF@9f0e57b2` (`Q8_0`) + `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF@fbb7871f` (DSpark drafter)
    - `ibm-granite/granite-4.2-8b-GGUF@40810e10` (`Q8_0`)
  - **New quants, drafters, and native/GGUF variants on existing families:**
    - `mistralai/Mistral-Small-4-119B-2603-NVFP4@084d6258` (`NVFP4`) + `mistralai/Mistral-Small-4-119B-2603-eagle@9a8ea22d` (EAGLE drafter) + `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721` (`MXFP4_MOE`, already approved; pair with EAGLE + roofline check)
    - `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f` (native 24GB, already approved), `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF@e0fecb69` (24GB GGUF), `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd47806` (native LiLiCorr), `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF@182d2987` (LiLiCorr GGUF)
    - `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962` (`NVFP4`, already approved) + `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark@8a017711` (DSpark drafter)
    - `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54` (`NVFP4`, already approved; verify roofline)
    - `thinkingmachines/Inkling-2-Mini@ed40e7da` (native, already approved), `unsloth/Inkling-2-Mini-GGUF@8078d149` (`UD-Q8_K_XL` + DSpark `Q8_0`, `.gguf_file`), `unsloth/Inkling-2-Mini-GGUF@ea0c79b2` (`UD-Q8_K_XL` + DSpark `Q8_0`)
    - `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34` (`PQ2_0`, `Q2_0`, already approved + `DSpark Q4_1` drafter pairing)
    - `ggml-org/Clef-Flash-GGUF@4a192915` (`Q8_0`) and `ggml-org/Clef-GGUF@63840a1a` (`Q8_0`)
    - `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` (`NVFP4`), `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55` (DFlash2 drafter), `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` (`Q8_0` + `Q8_0` MTP) — standing-store `approvals.cc` pin & full D-142 qualification
    - `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` (`NVFP4`, verify parity/roofline against qualified ModelOpt NVFP4)
    - **Gemma 4 fleet (remaining quants, QAT, and MTP/assistant drafter pairings; also resolve `mtp-gemma-4-26b-a4b-it` `kUnresolved`):**
      - `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` (`NVFP4`, approved), `google/gemma-4-26B-A4B-it-assistant@6e5aaaf4` (MTP assistant, approved), `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48` (`Q8_0` + MTP, `MXFP4_MOE`, `UD-Q4_K_M`)
      - `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a` (`NVFP4`, approved), `google/gemma-4-31B-it-assistant@627c5ec1` (MTP assistant, approved), `unsloth/gemma-4-31B-it-GGUF@c1ac76e9` (`Q8_0`, `UD-Q4_K_XL`, MTP)
      - `google/gemma-4-12B-it-qat-q4_0-gguf@29d09777` (`QAT Q4_0`), `unsloth/gemma-4-12b-it-GGUF@fc034cff` (`Q8_0` + `Q8_0` MTP)
      - `unsloth/gemma-4-E4B-it-GGUF@bfc15c38` (`Q8_0` + `Q8_0` MTP)
      - `unsloth/gemma-4-E2B-it-GGUF@0314792d` (`Q8_0` + `Q8_0` MTP)

**Exit criteria:**

- Every M3.10 text LLM and drafter checkpoint imports cleanly as a prepared
  artifact, passes independent reference quality gates, and meets D-142
  `>= 1.000×` and GB10 hardware-roofline targets (including resolving
  `mtp-gemma-4-26b-a4b-it`).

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

## M5 — Single-node front door, importer & client acceptance  `pending`

Goal: productize the native importer/verifier and serve resident models through
the full single-node client front door (OpenAI Chat Completions & Responses,
Anthropic Messages, Gemini `v1beta`, FIM, read-only Ollama discovery, protocol
reasoning & basic JSON-schema constrained output, TLS, and hardening) with
bounded, explainable memory and unmodified client acceptance ahead of M6 and
the M3.11 beta (moved ahead of M4 on 2026-12-09, D-144).

**Entry:** M3.10 exit (D-144). The native tokenizer, stop rules and sampling
come from M3.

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
- [ ] **Read-only Ollama discovery** (pulled from M10, owner 2026-12-09,
      D-144; D-041/D-045): `GET /api/tags`, `POST /api/show` (truthful
      metadata/capabilities only, no invented Modelfile), `GET /api/version`,
      and `GET`/`HEAD /` liveness so Ollama-aware clients (Zed, Continue,
      Cline, Roo Code) auto-discover models without manual config. Full Ollama
      `/api/chat`, `/api/generate` (`keep_alive`, `images`), and Ollama-native
      inference acceptance stay in M10.
- [ ] **Protocol reasoning & basic JSON-schema constrained output** (pulled
      from M7, owner 2026-12-09, D-144; D-043, D-046, D-047):
      - Protocol-specific reasoning fields and streaming (`thinking` on
        Messages, `reasoning` / `reasoning_details` on Chat Completions &
        Responses), model-supported thinking controls, signed thinking blocks,
        and cached-token usage from real prefix reuse.
      - Basic constrained output (`response_format` JSON object and JSON
        schema, strict tool arguments, and vLLM's `structured_outputs.json`)
        over a documented schema subset via `xgrammar`'s C++ core (Apache-2.0,
        checked against D-066 `-fno-exceptions`, async compilation, byte-bounded
        compile cache, trigger-sequence start so reasoning stays free, mask
        filled while the step runs, explicit rejection of unsupported schema
        constructs). Advanced grammar optimizations (budget-aware masking,
        jump-forward forced spans, speculative draft-step rollback, and
        demand-paged MoE validation) remain in M7.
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
- [ ] **Concurrency when it fits (lifting single-resident & shared-workspace
      limits, D-144):** replace the single-resident-model fields
      (`Server::resident_`, the cohort model, one swapped model and its parts,
      `SwapBytes`, `SpillView`) with per-model residency records and per-model
      (or disjoint-range) workspace backing so multiple models that fit in
      memory run concurrently on one node without evicting each other;
      all-resident cohorts run under full-envelope checks, reporting whether
      requests ran concurrently or time-sliced.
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
- [ ] **Discrete GPU, secondary** (D-082; runs here on the single-node track
      ahead of M4 per D-144):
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

- [ ] **1. Media & perception modalities:** 3D generation & reconstruction (SAM 3D Objects, SAM 3D Body, TRELLIS/TRELLIS.2/Hunyuan3D/TripoSG, and **Grog3D** [`facebook/grog3d@2ab6dfc7`]: multi-view VGGT-Ω point/camera reconstructor + DINOv3 ViT-L/16 + point-to-voxel local cross-attention + 3× 1.35B sparse-voxel flow-matching DiTs + TRELLIS.2 sparse-voxel shape/PBR VAEs + mesh repair & PBR `.ply`/`.glb` baking; `FAIR Noncommercial Research License` / `DINOv3 License` / `MIT`, imported as untrusted artifacts via safe `pytorch_zip`/safetensors readers per D-002/D-009), dense vision prediction (SAM 2/3, Depth Anything V2, GroundingDINO, RT-DETR), image-to-SVG / OCR (**Unlimited-SVG** [`baidu/Unlimited-SVG@b6398465`, MIT]: `UnlimitedSVGForCausalLM` / `DeepseekOCRForCausalLM` declarative mapping, `DeepEncoder` SAM ViT-B 16× conv downsampler + CLIP-L-14 vision tower + `2D` tile tags + `2048×2048` alpha-on-white pad preprocessor over existing `DeepseekV2` non-MLA MoE decoder; also unlocks DeepSeek-OCR), music/SFX & stem separation (ACE-Step, Stable Audio, MusicGen, Demucs), V2V/ControlNet/LTX-2.5 audio+video/super-resolution (SeedVR2, ESRGAN, RIFE), real-time full-duplex speech-to-speech (Moshi, Qwen-Omni Talker, OpenAI Realtime), and multimodal embeddings & cross-encoder rerankers (`/v1/embeddings`, `/v1/rerank`).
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
