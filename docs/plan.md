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
On 2026-12-23 the owner inserted M4.5 after M4 to systematically falsify and
explore order-of-magnitude prefill and decode optimizations (ordered from best
impact-to-complexity and broadest prompt-type generality down to narrower or
research-horizon bets) before M6a–M10.
Each milestone leaves a usable, testable result. None has a promised date.

| Milestone | Result | Needs |
| --- | --- | --- |
| M1 Bootstrap | Pinned SDK, builds, local check gate, package skeleton, confined-job proof | M0 (done) |
| M2 Resource core | Catalog, admission and leases on a fake backend and a Spark; the backend proof settles the operation contract | M1 (done) |
| M3 Single-Spark fast swap | DeepSeek V4 Flash, Qwen3.8 Flash Next and Qwen-Image-2.1 swap A→B→A on one Spark, aiming at ~10 s to first token, as correct, fast and lean as their references | M2 |
| M3.5 Model families | The core engine runs the major open model families, MoE and dense (Gemma, Llama, MiMo and the other top-tier families), each correct, as fast as its reference and flat with context, before the system is built around it; image, video and audio file inputs on the models that take them, decision models over the Jev API, and image, video and speech generation routes (D-101); `done` (2026-11-30), see the [record](m35-record.md) | M3; parked 2026-10-08, resumed on M3.6's exit |
| M3.6 Engine components | One engine of shared components over llmpalooza's own graph IR: the format layer, one runner and serving adapter, the native importer, every current model migrated within 1% of its current speed, and capability-driven optimization/normalization without checkpoint pins (D-107 to D-110, D-123); `done` (2026-10-17, R14–R19 completed 2026-10-20), see the [record](m36-record.md) | M3 |
| M3.7 Hardware-roofline optimizations | Post-D-142 shared kernel, fusion, scheduling and byte-reduction optimizations driven by measured GB10, `sm_86`, and `sm_89` bandwidth and Tensor-Core roofline headroom (MoE prefill, EXL3 low-bpw/MoE, ultra-low-bit/C4+ scaling, dense NVFP4/GGUF prefill, quantized KV, adaptive speculative decoding, capability-gated dispatch, live self-tuning); `done` (2026-12-04, `6a670582`), see the [record](m37-record.md) | M3.5 |
| M3.8 Qwen4-35B-A3B support & optimization | Full native support, quality verification, and GB10 roofline optimization for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) across all checkpoint formats (GGUF, BF16, official FP8, RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3, MLX-4bit), 128-part `0 B`-VRAM SSD/page-cache n-gram PLE, ViT vision tower, native `1207` MTP and external DFlash2 drafters, and shared lossless optimizations across 5 waves + correctness hardening; `done` (2026-12-09, `353c8063`), see the [record](m38-record.md) | M3.7 |
| M3.9 Hybrid drafter + history-copy adaptive speculation | Combine neural drafters (MTP / assistant / block) with adaptive history-copy speculation (`AdaptiveDraftController`) per slot: opportunistic history-first on strong exact n-gram hits and automatic fallback when drafter acceptance drops or $K$ shrinks, with bounded verify-row budgets, clean stateful-drafter catch-up, principal-isolated cross-conversation history pooling, canonical `H=15` buckets across all 7 qualified LLM/VLM formats & Whisper ASR, and verified throughput gains on code-editing and tool-calling workloads without regressing prose or exact verification; `done` (2026-12-10, `38ee23c5`), see the [record](m39-record.md) | M3.8 |
| M3.10 Text LLM & drafter fleet | Bring-up, drafter pairing, D-142 qualification (`>= 1.000×`), and GB10/`sm_86`/`sm_89` hardware-roofline optimization across the 37-checkpoint project-validated text LLM/drafter fleet (`LFM2.5-8B-A1B`, `MiniCPM5-2B`/`15B-A2.5B`, `Granite-4.2-8B`, `Mistral-Small-4-119B` NVFP4+EAGLE, `Nemotron-3.5-Bolt` GGUF+`LiLiCorr`, `Nemotron-3.5-Lightning` DSpark [owner-accepted isolated `c4 0.940×` tap-overhead exception], `Inkling-2-Mini` GGUF+DSpark, `Ternary-Bonsai-27B` DSpark, `Clef`/`Clef-Flash`/`clef-2`, `Gemma-4` 13/13, `Qwen4-35B-A3B` standing-store pins + `IQ3_XXS`), plus 6-model `ml-drift` roofline sweep and 9 external-review correctness fixes — universal modalities, 3D generation, Ideogram 4.6 dev, and FITQ moved to M9.5 (D-144); `done` (2026-12-12, `eb138093`), see the [record](m310-record.md) | M3.9 |
| M5 Single-node front door, importer & client acceptance | Productized importer/verifier, the three client protocols (`/v1/chat/completions`, `/v1/responses`, `/v1/messages` + `count_tokens`), `/v1/models` (OpenAI + Anthropic shapes), Gemini API (`v1beta`), FIM (`/infill`, `/v1/fim/completions`), read-only Ollama discovery (`/api/tags`, `/api/show`, `/api/version`), protocol reasoning & basic JSON-schema constrained output (`xgrammar`), D-064 management API, D-065 TLS, D-055 capacity pinning, service hardening, and unmodified Claude Code / Codex / Gemini / FIM acceptance (moved ahead of M4, D-144); `done` (2026-12-12, `26918d1f`), see the [record](m5-record.md) | M3.10 |
| M6 Single-node concurrency, partial retention & switching | Multi-model concurrent execution (lifting single-resident/shared-workspace limits), A→B→A with partial eviction and bounded spill/restore, switching policies, `x-claude-code-context-compacted` release, `/healthz`, `/readyz`, and vLLM-compatible + `llmp_` Prometheus `/metrics` (moved ahead of M4, D-144); `done` (2026-12-20, `f86942a40`), see the [record](m6-record.md) | M5 |
| M3.11 Single-node CLI beta release | Pre-beta `NVIDIA-Nemotron-3.5-Decision-8B` (BF16 & NVFP4) decision-model support & roofline optimization, plus beta-quality single-node CLI release for Debian/Ubuntu Linux (DGX Spark `arm64` primary, `amd64` discrete NVIDIA secondary) built on M5 + M6: self-documenting CLI & shell completions, `llmp init`/`config`/`model`/`service`/`chat`/`bench`, `llmp top` live console monitor, Tailscale HTTPS endpoint/serve & TLS CLI ergonomics, tag-triggered GitHub Actions release automation (GitHub Releases, signed Debian/Ubuntu `apt` repository, multi-arch Docker Hub/GHCR images), and clean-machine install verification (`0.x-beta`) | M6 |
| Pre-M4 Single-Spark DeepSeek-V4.1-Flash, Mistral 5 Nano, Muse Glimmer 1.5, Nemotron Cascade 3, Nemotron 3 Nano 30B & FITQ | Single-Spark `DeepSeek-V4.1-Flash-1214` bring-up on `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw` (~90.6 GiB active weights; plus `1.00bpw` at ~81.2 GiB: shared external Engram shard resolution + TFQ6 `*.tffp6` importer & GPU kernels) and `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c7` (EXL3 `mul1` `1.55 bpw` + adaptive `1.50 bpw` DSpark + BF16 Vision, `108.5 GiB` / `107.6 GiB` active weights, MIT), `Mistral 5 Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3`, 63.33 GB MXFP4+MXFP8 hybrid MoE/DSA/GDP/wide-residual/vision/MTP; plus exploring the best optimized quantized checkpoint to add to the matrix), `Muse Glimmer 1.5 30B` (`meta-models/Muse-Glimmer-1.5-30B@4bc2b405`, 59.58 GB BF16 dense 1M-context multimodal + archived official QAD NVFP4/GGUF/INT4 & DFlash-2 companions, 1.5 vision/video `use_ij_pos_encoding`, hybrid 4-bit global / BF16 SWA KV cache), `Nemotron-Labs Cascade-3-30B-A3B` (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672`, 63.18 GB BF16 `nemotron_h` 52-layer Mamba-2/MoE/Attention 1M-context agentic-coding model; plus quantized/drafter companions once released), `NVIDIA-Nemotron-3-Nano-30B-A3B` (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317`, 63.17 GB BF16 + archived official ModelOpt `NVFP4@6efb4a2a` 19.36 GB & `FP8@9bee1944` 32.70 GB companions, `nemotron_h` 52-layer Mamba-2/MoE/Attention), and **FITQ (`Morrowmake/fitq` FITQ 1.0 & FITQ 2.0)** trellis quantization support (pulled forward from M9.5: spec/license audit, native `.fitq` + FITQ 2.0 `safetensors`/`fitq_manifest.json` import + branchless LUT-free decode kernels, `peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3ca` 4.0 bpw + DFlash2 6.0 bpw, `karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@2fbd9748` 3.25 bpw, and FITQ 2.0 `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw@934a62a7,3bpw@06976b6e,K3.5@7d4ab381}`), with quality verification and GB10/`sm_86`/`sm_89` roofline optimization | M3.11 |
| M4 Two-Spark fast swap | GLM-5.3 Flash, then DeepSeek v4.1 Flash (plus Ergo / Inkling-2-Small / Mistral 5 Flash candidates), sharded over both Sparks in the same cycle, with their image (and GLM's video) inputs (pushed behind the single-Spark beta, D-144) | Pre-M4 |
| M4.5 Order-of-magnitude prefill & decode exploration | Falsification-first exploration and landing of paradigm-shift prefill and decode optimizations for memory-bandwidth-limited DGX Sparks, ordered from highest impact-to-complexity and broadest cross-prompt generality (fused register-argmax verify, online + cross-session evolving 4K sub-vocab micro-drafter, causal mid-network MoE verify funneling, canonical-stub + fused-prefill speculation, thought-tail / plan-seeded parallel decode, FuseSpec fused verify+draft with cross-session adapter evolution, materialized conversation views, cancellable MoE faults, extent-sketch KV, relocatable KV linking + decode-under-prefill) down to coding/protocol specialists and two-Spark/research-horizon bets | M4 |
| M6a Configured placement | Conductor, enrolled nodes, whole-model placement and routing | M4, M6 |
| M7 Demand-paged MoE | Exact expert paging; Gemma 4 and Ornith as daily drivers under demand misses, plus advanced grammar masking/jump-forward and discrete-GPU host-RAM MoE overflow | M6 |
| M8 Sharding under pressure | Sharded execution correct under asymmetric pressure, cancellation and failure, with coordinated admission | M4, M6a, M7 |
| M9 Performance | D-036's benefit target on a library larger than memory; the remaining speculative and diffusion decoding | M7; M8 before exit |
| M9.5 Universal modalities & 3D generation | Remaining non-beta modalities split from M3.10 (D-144; FITQ moved forward to Pre-M4, 2026-12-22): Ideogram 4.6 dev (`bf16`/`fp8`/`nf4` + NF4 + dynamic LoRA), 3D/4D generation (`sam-3d-objects`, SAM 3D Body, TRELLIS/TRELLIS.2, `grog3d`, Hunyuan3D, `apple/FLiTo`, `facebook/ActionMeshV2`), dense vision (SAM 2/3, depth, detection, pose), SVG/OCR, diarization/VAD, `ColQwen2`/`ColPali` MaxSim, talking-head & world-model video, `LLaDA`/`Dream` diffusion LLMs, matting, music/SFX & stems, duplex voice WebSocket, extended codecs/containers, and time-series/tabular/VLA/molecular | M3.11 (independent of two-Spark track; required before M10 GA) |
| M10 Product and release | Dashboard, remaining API scope (full Ollama chat/generate profile, MCP management, embeddings/rerankers), GA hardening of OCI/apt distribution, first tagged 0.x GA release | M9, M9.5 |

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

Exited `done` on 2026-12-04 (`6a670582`; measurements at `b55b3c84`,
approval-table correction at `cd8448f3`). Pushed shared components, kernels,
and scheduling toward measured hardware ceilings across GB10 (`sm_121a`:
`234.99 GB/s` pure read, `90–98.8%` across major decode formats), RTX 3080 Ti
(`sm_86`: `849.74 GB/s` pure read), and RTX 4080 Super (`sm_89`: `714.29 GB/s`
pure read) until Round 16 confirmed genuine diminishing returns (`< ~1–2%`
remaining headroom). Lifted D-142 qualification from 87/101 to **`100/101`
`kQualified`** (`1 kUnresolved` `mtp-gemma-4-26b-a4b-it`, `0 kSlower`,
`0 kUnmeasured`), landed capability-gated dispatch (`execution::Feature`,
`ARCH_GATING` lint in `tools/llmp_boundaries.py`), opt-in quantized KV
(`q8_0`/`q4_0`/`fp8`), lossless `AdaptiveDraftController`, and unified live
self-tuning (`RuntimeTuningStore`), with `0` production PDL violations across
`13,617` functions and `0` ASan/UBSan/LSan/TSan bugs across all presets. The
[M3.7 record](m37-record.md) and
[optimization-inventory.md](optimization-inventory.md#m37-final-roofline--self-tuning-summary-2026-12-04)
hold the full W1–W7 wave history and cross-GPU scorecards.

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

## M3.11 — Single-node CLI beta release (Debian / Spark)  `done`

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

- [x] **0. Pre-3.11 decision model support & roofline optimization (`NVIDIA-Nemotron-3.5-Decision-8B`, BF16 & NVFP4):**
  - Native importer & declarative `ministral3` / `NemotronForDecision` backbone mapping (34 layers, hidden 4096, 32 Q / 8 KV heads, `head_dim=128`, YARN RoPE with `llama_4_scaling_beta=0.1`, SwiGLU MLP 14336) for `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`23d5cfcf`, `7bb0180e…`) and `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`ef1a265d`, `8d9d0345…`, ModelOpt mixed FP8/NVFP4 `group_size=16`).
  - Shared-state non-causal structured decision attention (`is_causal=false`, `mask_token_id=100`, `state_end_token_id=101`, zero-dense-mask `MaskKind::kDecision` with analytical FA2 tile classification & question-to-question isolation) and sparse `lm_head`-logit option scoring over `decision.json` / `decision_template.jinja`, served standalone on `/v1/systemone` alongside Clef with LRU shared-state KV reuse and `750 µs` coalescing.
  - Verified (`3adb00e49`, [report](experiments/m311-0-nemotron-decision/README.md)): `0/35` tokenization mismatches; BF16 GB10 `69/69` (`0` flips, `worst |dp| = 0.0143`); NVFP4 GB10 `W4A4+W8A8` (`0` `noul`/`choice` flips vs `nvfp4_fp32`, `1` `score` flip on bimodal `q09_financial_risk`, `worst |dp| = 0.2796` / `|ds| = 0.5479`), NVFP4-only on `sm_89` `W4A16+W8A8` (`69/69`, `0` `noul`/`choice` flips) and `sm_86` `W4A16+W8A16` (`63/63`, `0` `noul`/`choice` flips); D-142 `n=3` 3-block ABBA (`m311-b3b-abba2`, `--equiv-bound 0.01`, `QUALIFIED` 55/55 `faster`): BF16 `1.1355–5.8725×` e2e (`1.1038–5.7907×` vs ref `model_ms`), NVFP4 `1.6282–10.6890×` e2e (`1.6218–10.5401×` vs ref `model_ms`) and `1.4310–2.1222×` vs `llmp` BF16; non-interleaved Clef head-to-head (`m311-b3b-clef3` on `spark` vs `m311-b3b-abba2` on `spark-b`) shows NVFP4 `2.00×` faster than `clef-flash-q8_0` on cold 1K (under explicit `state_sees_no_questions`), `9.20×` on warm 4K, and `3.84×` on `c4_shared`. Both checkpoints pinned `kQualified` in `src/runtime/approvals.cc` (`max_context = 25,344`).
- [x] **1. Self-documenting CLI & ergonomics (`llmp`):**
  - Comprehensive `llmp --help`, `llmp <subcommand> --help`, and `llmp help <topic>` covering every command, flag, config key, and example; `--version` (commit, build profile, CUDA/capability summary).
  - Shell completion generators (`llmp completion bash|zsh|fish`), shipped man pages (`llmp(1)`), consistent exit codes, `--json` machine-readable output across inspection/list commands, and actionable error messages.
  - Expanded `llmp doctor` pre-flight diagnostics (CUDA driver/VMM, unified vs discrete memory budget, direct-I/O store probe, port availability & conflict detection, active `ufw`/`firewalld` checks with copy/paste allow rules when LAN binding is enabled, cgroup/systemd permissions, and Tailscale status).
- [x] **2. Native model management CLI ergonomics (`llmp model` / top-level aliases, over M5's importer & management API):**
  - Curated, hardware-aware model catalog (`llmp catalog` / `llmp install <short-name>`): recommends qualified checkpoints, optimal quant formats (NVFP4/EXL3/GGUF), and compatible drafters (MTP/DFlash2/DSpark) sized to the detected VRAM/unified-memory budget, while continuing to accept arbitrary `<hf-repo>[@rev]`.
  - Interactive/flag-driven variant & quant picker on `llmp install <short-name|hf-repo[@rev]|local-path>` / `llmp download` / `llmp archive` with upfront free-space preflight, resumable downloads by default, live progress/ETA (`--background` + `llmp jobs` for long pulls), local-directory/GGUF and `~/.cache/huggingface/hub` import without re-downloading, `llmp auth hf` (mode-`0600` secret file or `HF_TOKEN` env; never printed, logged, or passed on argv), and `llmp verify`.
  - Inventory & lifecycle commands: `llmp ls` / `llmp info <model>`, `llmp rm <model>`, `llmp prune` (unused partials/spill/orphaned artifacts), `llmp warm <model>` (completing M6's W2 handoff, including conversation-state warming) / `llmp unload <model>`, and `llmp ps` (live resident vs paged-out models, active slots, VRAM/RAM breakdown, spill bytes, and recent swap times).
- [x] **3. CLI-based configuration (`llmp config` & `llmp model`):**
  - Manage `/etc/llmp/llmp.toml` (or user config) without hand-editing TOML: `llmp config show|get|set|unset|check|reset`, with atomic write + schema validation before apply.
  - Model routing & per-model settings: `llmp model enable|disable|set <alias> ...` (context length, max slots, KV cache encoding, drafter pairing, memory budget/pinning, default sampling/reasoning overrides), default model selection (`llmp model default <alias>`), and user-defined short aliases (`llmp model alias set|rm|ls`, e.g. `fast`, `code`, `vision`).
  - Networking & security CLI: configure listener ports, bind interfaces (loopback default, explicit LAN/interface bindings with active `ufw`/`firewalld` allow-rule hints, D-014), CORS, and optional bearer API keys (`llmp auth key create|revoke|list`).
  - **Tailscale CLI integration (`llmp config tailscale enable|disable|status`):**
    - *Managed `tailscale serve` HTTPS endpoint & port routing:* directly manage `tailscale serve` routing from a Tailscale HTTPS port (default `443`, or custom `--https <port>`) to `llmp`'s loopback listener (`http://127.0.0.1:<llmp-port>`), letting `tailscaled` handle TLS termination and automatic cert renewal without `CAP_NET_BIND_SERVICE` or `llmp-tailscale-cert.timer`. Support optional custom HTTPS endpoint names via **Tailscale Services** (`--service <name>` → `tailscale serve --bg --service=svc:<name> --https=<port> http://127.0.0.1:<llmp-port>`, serving `https://<name>.<tailnet>.ts.net[:<port>]`). Keep the `tailscale serve` route in sync when `llmp`'s local port changes, cleanly tear it down on `disable`, and surface live endpoint URLs and Tailscale Service approval/availability status in `llmp config tailscale status` and `llmp doctor`.
    - *Direct tailnet bind + `tailscale cert` mode (over M5's D-065 TLS):* auto-detect `tailscale0` IP/MagicDNS name, bind inference directly to the tailnet without exposing public LAN interfaces, and manage `llmp-tailscale-cert.timer` HTTPS provisioning + reload-on-change when a user prefers no reverse-proxy hop.
  - **Local CA trust bootstrap (`llmp tls ca-install` / `GET /.well-known/llmp-ca.pem`, over M5's D-065 `local_ca`):**
    - Complete `local_ca` SAN & `NameConstraints` coverage across all of a node's addresses and names: include short hostname, PTR reverse-DNS FQDNs, canonical FQDN (`getaddrinfo(AI_CANONNAME)` / `/etc/hosts`), DNS search-domain FQDNs (`<hostname>.<search-domain>` when resolving to a local interface IP, e.g. `spark.meenan.us`), optional user-configured extra SAN names (`tls.extra_names`), and all concrete non-loopback interface IPs even when binding to a wildcard (`0.0.0.0` / `::`).
    - Expose only the public `local_ca` X.509 certificate (no private key, never executable scripts, no extra unrequested LAN HTTP port) at `GET /.well-known/llmp-ca.pem` on the existing front-door listener when `local_ca` is active.
    - Add `llmp tls ca-install [--os windows|macos|linux|all] [--inline] [--uninstall]` (and surface it from `llmp init` and `llmp client ...` when serving over a `local_ca` LAN/IP endpoint) to emit ready-to-paste **Windows PowerShell**, **macOS**, and **Linux** commands that fetch `/.well-known/llmp-ca.pem` (or embed the ~1 KB public PEM inline with `--inline`), **verify its exact SHA-256 fingerprint** before trusting it, install it into the OS trust store (`Cert:\CurrentUser\Root` / `login.keychain-db` / `/usr/local/share/ca-certificates/` + `update-ca-certificates`, with system-wide and distro variants), and export `NODE_EXTRA_CA_CERTS` for Node/Bun clients (Claude Code, OpenCode), plus matching uninstall commands.
  - Live reload (`llmp service reload` / `SIGHUP`) to apply safe config/model changes without dropping in-flight requests.
- [x] **4. Always-running service lifecycle (`llmp service`):**
  - `llmp service install` (idempotent setup of `llmp.service` systemd unit, `llmp` system user/group via `sysusers`, `/var/lib/llmp` & `/etc/llmp` via `tmpfiles`, cgroup delegation, and optional `--user` systemd mode).
  - `llmp service start | stop | restart | reload | status | enable | disable` and `llmp service logs` (`journalctl -u llmp` wrapper with `-f`, `-n`, `--since`).
  - `llmp service update`: detects the install method (`apt` repository vs. GitHub Releases `install.sh` tarball), checks for updates, drains active requests gracefully (`SIGTERM` drain window), upgrades packages or replaces binaries atomically (verifying GPG/`SHA256SUMS.txt`), restarts cleanly, and runs a post-upgrade `/readyz` health check (with rollback / clear status on failure).
  - **Idle-only auto-updates (default on, opt-out via `service.auto_update = false`):** separate `llmp-update.timer` + `llmp-update.service` (keeping `llmp-runtime` unprivileged per D-005; daily with randomized jitter; automatic no-op inside Docker/OCI containers) that invokes `llmp service update --auto` against `service.update_channel` (`beta` / `stable`) only when there are zero active inference requests, streams, or import/video jobs (deferring cleanly to the next tick when busy), and reports last-check/update state in `llmp service status` and `llmp doctor`.
- [ ] **5. Debian/Ubuntu packaging, OCI images & tag-triggered GitHub Actions release automation (Linux only; Spark `arm64` primary, `amd64` secondary)** *(implemented & `arm64` `.deb`/`.tar.gz`/signed-`apt`/OCI verified; copyleft-disabled `--modules ''` package check & Ubuntu 24.04 `amd64` release build pending)*:
  - Signed Debian/Ubuntu `apt` repository (GPG-signed `InRelease`/`Release`, `arm64` for DGX Spark Ubuntu 24.04 + `amd64` for Ubuntu 24.04/26.04 discrete NVIDIA GPUs), one-line repo setup snippet, and direct `.deb` download fallback.
  - Production `.deb` packages via CPack: `llmp` + `llmp-runtime`, preserved `/etc/llmp/llmp.toml` `conffiles`, drain-before-restart `prerm`/`postinst`, clean `apt remove` and `apt purge` behavior, and complete license/NOTICE/SPDX compliance closure (D-017/D-080, default + copyleft-disabled build verification).
  - Self-contained GitHub Releases binary tarballs (`arm64` + `amd64`) & one-line installer (`scripts/install.sh`): relocatable `.tar.gz` archives bundling required CUDA runtime shared libraries (`$ORIGIN` RPATH, requiring only the NVIDIA driver — no system CUDA Toolkit), plus `curl -LsSf .../install.sh | sh` (auto-detecting arch, verifying `SHA256SUMS.txt`, installing to `~/.local/share/llmp` + `~/.local/bin` without `sudo`/`apt`, and pairing with `llmp service install --user` to support Fedora/Arch/RHEL and other non-Debian Linux distros).
  - Multi-arch CUDA OCI/Docker image (`linux/arm64` + `linux/amd64`) built from the production binaries with documented GPU/volume/config flags, published to Docker Hub (and/or GHCR) with version, `beta`, and `latest` tags as appropriate.
  - **Tag-triggered GitHub Actions release pipeline (`.github/workflows/release.yml`):** triggered on version tags (`v*`) plus `workflow_dispatch` (with `publish: false` dry-run mode and `prerelease` toggle, modeled on `fast-llama.cpp`'s release workflow) to build universal CUDA `arm64` (`ubuntu-24.04-arm`) and `amd64` (`ubuntu-24.04`) `.deb` packages and tarballs, generate `SHA256SUMS.txt` and release notes, publish the GitHub Release, rebuild and GPG-sign/publish the `apt` repository metadata, and build/push the multi-arch Docker Hub/GHCR manifest.
- [ ] **6. Beta-release essentials (onboarding, TUI monitor & docs)** *(CLI commands & docs implemented and tested; owner-signed `0.x-beta` tag pending D-075)*:
  - **First-run onboarding (`llmp init`):** guided or non-interactive setup that runs `llmp doctor`, configures storage paths (direct-I/O check), optional HF token & Tailscale, installs a hardware-recommended starter model from `llmp catalog`, and starts the service.
  - **Built-in terminal smoke tools:** `llmp chat [model]` (interactive terminal chat / one-shot prompt, defaulting to the configured default model) and `llmp bench [model]` (quick local prefill/decode sanity check) so users can verify installs immediately without external clients.
  - **Live console monitor (`llmp top`):** interactive `btop`-style terminal TUI backed by M6's `/metrics` and management endpoints showing real-time GPU utilization/clocks/power/temperature, memory & VMM catalog breakdown (resident weights, KV/recurrent state, spill, reclaimable/free), loaded vs paged-out models and recent swap timings, active request queues/slots/batch widths, and live prefill/decode throughput & TTFT sparklines (with keyboard controls and a non-TTY `--once`/`--json` mode).
  - **Beta release & installation docs (`README.md`, `docs/install.md`, CLI reference & checklist):** public quickstart `README.md` and dedicated installation guide covering every distribution path (`apt` repository setup & upgrades on DGX Spark `arm64` and `amd64` Ubuntu, one-line `install.sh` GitHub Releases binary install for any Linux distro, direct `.deb`/tarball install, Docker/OCI with NVIDIA Container Toolkit + volumes/compose, build from source, post-install `llmp init`, Tailscale HTTPS & LAN `local_ca` trust setup on Windows/macOS/Linux, client wiring, `llmp service update`, and clean uninstall/purge), plus CLI reference, troubleshooting guide, `CHANGELOG.md` entry, published support matrix snapshot, and signed `0.1.0-beta.1` (or `0.x-beta`) release tag.
- [ ] **7. Remote client, HTTPS/Skill & OpenCode harness integration (MCP server, HTTPS parity, `SKILL.md`, discovery & client config)** *(implemented & live-verified 30/30 on `spark-b` including `/mcp`, `SKILL.md`, Claude Code `claude-local-<id>`, and OpenCode chat-only `/v1/models`; live `opencode` CLI `experimental.image_generate` run pending)*:
  - **Full HTTPS parity for every MCP capability (`/v1/*` + `/llmp/v1/*`):** ensure every operation exposed over `/mcp` is also directly callable over the front-door HTTPS endpoint with identical auth scoping — inference & media on `/v1/*` plus introspection & lifecycle on `/llmp/v1/*` (`status`, `warm`, `release`/`close_continuation`, `install`/`import_status`, and admin-key-gated `remove`) — so `/mcp` is a thin adapter over HTTPS and `curl`/skill-based callers have 100% parity.
  - **Remote MCP server (Streamable HTTP at `/mcp`, same host/port/TLS/auth as `/v1`):** separate-process Streamable HTTP MCP adapter (D-005) calling `llmp`'s inference, discovery, and management routes so remote clients (OpenCode on another Linux/macOS/Windows machine, Claude Code, Codex, Cursor) need zero local `llmp` install:
    - *Inference, subagent chat & media tools (enabled by default):* full-capability access to every installed `llmp` model from any cloud-backed client (Claude Code, Codex, Antigravity, Gemini CLI, OpenCode, Cursor) over a single `/mcp` connection without reconfiguring the client's main chat provider:
      - *Discovery:* `list_models` / `list_media_models` (installed chat/VLM/image/video/speech/transcription/embedding/decision models, input/output modalities, context limits, reasoning support, and TTS voices).
      - *Full-capability chat & subagent tool (`ask_model`):* supports both stateless `messages[]` and stateful multi-turn `conversation_id` sessions (reusing `llmp`'s KV/continuation state across turns and releasable via `close_continuation`), multimodal inputs (images, video, audio, PDF/text documents via base64, data URI, bounded artifact handle from prior MCP calls, or local path on stdio), full generation controls (`system`, `reasoning_effort`, `json_schema` / structured output via `xgrammar`, `max_tokens`, `temperature`, `top_p`, `seed`, optional `tools`/`tool_choice`), all output types (text, separated `reasoning`, structured JSON, tool calls, and generated image/audio artifacts for multimodal-output models), token/timing metadata, and MCP progress notifications during long prefills/generations so clients do not time out.
      - *Dedicated media & specialist tools:* `generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, `get_video_status`, `cancel_video`, `decide` (`/v1/systemone`), and `embed` (`/v1/embeddings`), with bounded artifact retrieval instead of giant inline base64 blobs.
    - *Live introspection & non-destructive lifecycle tools (enabled by default for local/trusted environments; owner direction, 2026-12-20):* MCP resources `llmp://models` and `llmp://status` (resident vs. paged-out models, VRAM/RAM/spill breakdown, active slots/queues, recent swap times), plus `warm_model`, `release_model` / `close_continuation`, `install_model` (HF download/import job), and `import_status`. Destructive operations (such as `remove_model`) are hidden/refused for anonymous and inference-scoped callers, and are exposed automatically without additional MCP config when the caller authenticates with an admin/management-scoped key.
    - Bring stdio `llmp mcp-media` up to parity (`list_media_models`, `cancel_video`, local file-path I/O, and `https://` TLS support).
  - **Zero-MCP Skill distribution (`GET /llmp/v1/skill.md` / `/.well-known/llmp-skill.md` + `llmp client skill`):**
    - Serve a live-configured standard `SKILL.md` (YAML frontmatter + concise `curl` recipes for `/v1/models`, multi-turn `/v1/chat/completions` & `/v1/responses` with continuation reuse, multimodal inputs, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/systemone`, `/v1/embeddings`, and `/llmp/v1/*` status/warm/install, pre-filled with the server's live URL and `$LLMP_API_KEY` env-var header without embedding raw secrets) so agents can invoke every `llmp` capability on demand with minimal idle context/token overhead instead of loading all MCP tool schemas into every turn.
    - Add `llmp client skill [claude-code|codex|opencode|antigravity|gemini|cursor|agents|all]` to print ready-to-paste `curl` (Linux/macOS) and PowerShell (Windows) commands that download and install `SKILL.md` into the remote client's skills directory (e.g. `~/.claude/skills/llmp/SKILL.md`, `~/.codex/skills/llmp/SKILL.md`, `~/.config/opencode/skills/llmp/SKILL.md`, `~/.gemini/antigravity/skills/llmp/SKILL.md`, or `.agents/skills/llmp/SKILL.md`) with zero local `llmp` install.
  - **Easy MCP & client discovery:**
    - Expose `/.well-known/mcp/server-card.json` (SEP-1649) advertising `/mcp`, `streamable-http` transport, auth mode, and capabilities.
    - **Agent-ready MCP self-documentation:** emit a concise, live-capability-aware `instructions` field on MCP `initialize` (plus an `llmp://guide` resource) teaching agents optimal usage — discover real installed IDs/modalities via `list_models`/`llmp://models` first, reuse `conversation_id` across multi-turn `ask_model` subagent calls for KV-cache hits, call `close_continuation` when done to free memory, pass bounded artifact handles between tools instead of inline base64 blobs, and route to specialist tools (`decide`, `embed`, VLM, media) only for modalities actually installed on the server. Ship self-documenting `tools/list` JSON Schemas with clear descriptions/examples and accurate MCP tool `annotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`) so clients can safely auto-approve read-only/inference calls.
    - Add `llmp client <opencode|claude-code|codex|gemini|antigravity|cursor|openai|ollama|env>` (and `llmp client config` / `GET /llmp/v1/client-config?client=...`) to emit both ready-to-run **client CLI commands** (`claude mcp add --transport http ...`, `codex mcp add ...`, `opencode mcp add ...`, `gemini mcp add ...`, `agy mcp add ...`, plus Claude Code's full `env` bundle — `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`, `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`, `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` — and generic `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OLLAMA_HOST` exports for Open WebUI, Aider, Continue, Zed, and Python SDKs) and ready-to-paste config snippets (`opencode.jsonc`, `~/.claude/settings.json`, `~/.codex/config.toml`, `~/.gemini/config/mcp_config.json` + Antigravity Python SDK `LocalOpenAIAgentConfig`, Cursor), pre-filled with the server's live Tailscale HTTPS endpoint (including configured `tailscale serve` port or Tailscale Service name) or LAN URL, auth header placeholder (never echoing raw secrets), `/mcp` endpoint, and model filters.
  - **Client-aware `/v1/models` discovery & OpenCode modality verification:**
    - *Automatic Claude Code discovery aliasing:* when `GET /v1/models` detects Claude Code (`User-Agent: claude-cli/...`, `x-app: cli`, or `x-claude-code-session-id` with `anthropic-version`), automatically omit non-chat models and expose installed chat models whose IDs lack `claude`/`anthropic` under truthful `claude-local-<id>` aliases (`display_name`/`description` naming the real model; never hijacking real Anthropic model names per D-045), resolving `claude-local-<id>` back to `<id>` on `/v1/messages`, `/v1/messages/count_tokens`, and `/v1/models/{id}`.
    - *OpenCode chat-only `/v1/models` filtering:* when `GET /v1/models` detects OpenCode (`User-Agent` / `X-Title` / `HTTP-Referer` matching `opencode`, or an explicit header/query filter set in the generated `opencode.jsonc` if `opencode-models-discovery` uses a generic fetch `User-Agent`), omit non-chat models (image, video, speech, transcription, embedding, decision) so the chat picker stays clean while the full model catalog remains exposed over `/mcp` (`list_models` / `llmp://models`) and unfiltered `/v1/models`.
    - Test `opencode-models-discovery` against `llmp`'s `GET /v1/models` (OpenRouter metadata mapping, chat-only filtering, `"pdf"` vs `"file"` input modality handling) and test OpenCode's native `experimental.image_generate` against `/v1/images/generations`; document the verified `opencode.jsonc` config in the beta quickstart.

**Exit criteria:**

- On a clean DGX Spark (`arm64` Ubuntu 24.04) and an `amd64` Ubuntu discrete-GPU host, adding the signed `apt` repo, running `apt install llmp`, and following only the checked-in quickstart + `llmp --help` reaches a running `llmp.service` serving real models over loopback and Tailscale without hand-editing TOML or running Python scripts.
- Concurrent execution of multiple resident models and A→B→A page-in/page-out switching (with state spill/restore, from M6) plus unmodified client runs (Claude Code, Codex, OpenCode, Gemini CLI, FIM, Ollama-discovery clients, from M5) pass on the packaged service with clean cancellation/drain on `llmp service reload|restart|update`.
- `apt upgrade`, `llmp service update`, `apt remove`, and `apt purge` all succeed cleanly with config preservation and no orphaned processes, broken systemd units, or leaked spill files.
- All license/provenance checks (D-017/D-080, default and copyleft-disabled profiles) and release-gate tests pass.

**Verified (Waves 1–5 + published `v0.2.0-beta.1` release — `done`, 2026-12-23):**
- Wave 1 (`1927ffd6d`): config schema/editor, platform/TLS probes, and front-door HTTPS parity (`config_test` 75/75, `tls_test` 12/12, `api_test` 318/318, `management_install_test` 47/47, `llmp-runtime` curl-free).
- Wave 2 (`12a3a59a1`): model/config CLI, separate-process Streamable HTTP `/mcp` server (`llmp-mcp`), and packaging/release pipeline (`cli_test` 28/28, `mcp_test` 14/14, `mcp_media_test` 13/13, `test_package` + `test_headers` + `test_source_closure` 107/107, `derive_test.py` 21/21).
- Wave 3 (`b563e1cdd`): `llmp service`/`doctor`/`client`/`init`/`chat`/`bench`/`top`, `llmp-mcp` supervision, and beta docs (`cli_service_doctor_test` 9/9, `cli_top_smoke_test` 8/8, `test_doctor` 10/10).
- Wave 4 (`52358041b`): restored `sizeof(llmp::ir::Node) <= 208` (`src/ir/graph.h`), added native SDK notice resolution in `tools/llmp_package.py` (`test_package.py` 36/36), and narrowed `tools/build package` to shipped targets. Verified on `spark-b` (`arm64` Ubuntu 24.04): `llmp_package.generate` + `cpack` + `build_tarball` + `check_package()` reported `0` problems (`llmp_0.2.0~dev+unknown-1_arm64.deb`, `llmp-0.2.0-dev+unknown-linux-arm64.tar.gz`), clean `ubuntu:24.04` `arm64` signed-`apt` install/upgrade/remove/purge + `$ORIGIN`-RPATH tarball checks passed, and live `llmp-runtime` + supervised `llmp-mcp` walkthrough passed **30/30** (`Qwen3-1.7B` + `Nemotron-3.5-Decision-8B-NVFP4`, `local_ca`, RBAC, Claude Code/OpenCode discovery, `/mcp`, `SIGHUP`). Verified on workstation (`amd64` RTX 3080 Ti): live `doctor`/`catalog`/`top` NVML telemetry, `llmp_boundaries.py` (`1,165` files, `0` problems), `tools/tests` (`1,154` passed).
- Wave 5 (`69a268c90`): root web discovery (`GET/HEAD /` MD/JSON/HTML, `GET/HEAD /llms.txt`, `GET /llmp/v1/openapi.json` 3.1.0 with 52 paths), active/imported & archive inventory (`GET /llmp/v1/models[/{id}]`, `GET /llmp/v1/catalog[/{id}]`, `GET /llmp/v1/archive[/{repo...}]`), enriched `/v1/models` with `huggingface_url`/`default`/capabilities, route-compatible `"model": "default"`, `llmp run` (one-shot/`@file`/`--batch`/`--stdin`/`--keepalive` NDJSON/`--output-dir`/`--standalone` + `FileLock` + `--anchor`), `llmp mcp` (full stdio MCP, 21 tools including `get_model_info`/`list_archive`/`get_archive_info`), `llmp describe`, `llmp skill [cli|http]`, `llmp archive ls|info`, and expanded `packaging/llmp.1` bundled in `.deb` & `.tar.gz`. Verified on workstation (`llmp_boundaries.py` 1,175 files 0 problems, `groff -man -ww` 0 warnings, `test_package`+`test_doctor` 46/46, `cli_test` 28/28, `cli_run_mcp_test` 14/14, `cli_service_doctor_test` 9/9, `cli_top_smoke_test` 8/8, `mcp_test` 14/14, targeted `api_test` 17/17) and live on `spark-b` GB10 (`m311-w5-live7`, `rc 0`: root discovery, `/v1/models`, `/llmp/v1/models` active+imported, `/llmp/v1/catalog`, `/llmp/v1/archive`, `llmp run --op decide` daemon + `--batch` + `--standalone` on real `Nemotron-3.5-Decision-8B-NVFP4`, `llmp mcp` stdio 21 tools, `llmp describe`/`skill`/`archive ls`).
- Closeout verification (2026-12-21):
  - **Copyleft-disabled core profile (`-DLLMP_MODULES=`, D-080)** on `spark-b` (`arm64`): built `llmp`, `llmp-runtime`, `llmp-mcp`, `llmp-verify`, packaged `.deb` + `.tar.gz`, `check_package()` reported `0` errors, `llmp --version` confirmed `license profile: core`.
  - **`arm64` D-098 OCI container (`--gpus all` + `packaging/oci/llmp-seccomp.json`)** on `spark-b`: built from `.deb` (`check_package()` `0` errors, `share/man/man1/llmp.1` verified in `.tar.gz`), ran `llmp --version`, `/usr/libexec/llmp/llmp-mcp --version`, and `/usr/libexec/llmp/llmp-runtime --help` cleanly with GPU passthrough.
  - **`amd64` native packaging & clean container** on workstation (`tools/build package --preset native --format both`): `check_package()` reported `0` errors, verified `./usr/share/man/man1/llmp.1` in `.deb` and `share/man/man1/llmp.1` in `.tar.gz`; clean `ubuntu:26.04` `amd64` container (`--gpus all`) installed `.deb`, ran `llmp --version`, `llmp-mcp --version`, `llmp-runtime --help`, purged with `dpkg -P llmp`, and verified relocatable `.tar.gz`.
  - **Full `build/cpu` build & shared CTest sweep (`-LE 'models|timing|gpu'`)**: fixed `x86_64` signed-`char` `-Wsign-conversion` in `tests/unit/tokenizer_test.cc:914`; all 5,771 tests passed (0 failures; 7 expected CPU-profile/models-absent skips), including `tokenizer_test` (156/156), `version.llmp`, `DecisionLmHeadTest` (8/8), and `sources.closure`.
  - Cleaned temporary `spark-b:~/src/llmp-m311-b1` & slice job records and trimmed 49.4 GiB via `sudo fstrim -v /`.
- Published release verification (`v0.2.0-beta.1` @ `b5919a1f3`, GitHub Actions run `51072915640`, 2026-12-23):
  - All 7 CI jobs passed (`prepare`, `build (arm64)` via `cross`+`lld`, `build (amd64)` via `native`, `copyleft-disabled core profile (D-080)` in 5m 38s reusing `amd64` `ccache`, `release`, `apt-repo`, `oci`), publishing all 7 release assets (`llmp_0.2.0~beta.1-1_{arm64,amd64}.deb`, `llmp-0.2.0-beta.1-linux-{arm64,amd64}.tar.gz`, `SHA256SUMS.txt`, `llmp-seccomp.json`, `docker-compose.yml`), GPG-signed `llmp-apt-repo-beta`, and multi-arch `ghcr.io/pmeenan/llmp:0.2.0-beta.1` / `:beta`.
  - **Published `amd64` (`ubuntu:24.04` clean containers, `hostlock shared`):** `scripts/install.sh --version v0.2.0-beta.1` downloaded, SHA-256 verified, and installed `llmp 0.2.0-beta.1` + `llmp-mcp 0.2.0-beta.1` + `share/man/man1/llmp.1` (`llmp describe --json`, `llmp skill cli` passed); GPG-signed `llmp-apt-repo-beta` verified `llmp-archive-keyring.asc` + `apt-get update` + `.deb` install/purge cleanly; public `ghcr.io/pmeenan/llmp:0.2.0-beta.1` ran with `--gpus all --security-opt seccomp=./packaging/oci/llmp-seccomp.json`.
  - **Published `arm64` (`spark-b` GB10, `m311-rel-arm64`, `rc 0`):** `scripts/install.sh --version v0.2.0-beta.1` installed `0.2.0-beta.1` + man page; live GB10 serving of `Nemotron-3.5-Decision-8B-NVFP4` with the published release binaries passed daemon `/readyz`, root discovery (`GET /`), OpenAPI 3.1, `llmp run --op decide` (`model="default"`), and `llmp run --standalone` (`--anchor` + `/readyz` + `FileLock`); public `ghcr.io/pmeenan/llmp:0.2.0-beta.1` (`arm64`) pulled and ran cleanly with `--gpus all`.

## Pre-M4 — Single-Spark DeepSeek-V4.1-Flash-1214 (TFQ-Micro & EXL3 1.55 bpw), Mistral 5 Nano, Muse Glimmer 1.5, Nemotron Cascade 3, Nemotron 3 Nano 30B & FITQ  `pending`

Goal: bring up five new frontier single-Spark models and FITQ trellis
quantization support ahead of M4's two-Spark sharding, landing shared
backbones, quantization infrastructure, and kernels reused by M4:

1. **`DeepSeek-V4.1-Flash-1214`** on a **single 128 GB DGX Spark** using both:
   - `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw` (`8ad7784b`, ~90.6 GiB
     active weights: 73.46 GiB TFQ6 MoE + 17.17 GiB FP8/BF16 non-MoE & MXFP4 DSpark
     MTP; plus `1.00bpw` `0332ca7c` at ~81.2 GiB); and
   - `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c7` (*owner addition
     2026-12-21*, archived on NAS at 116.58 GB / `108.5 GiB`; MIT): EXL3 `1.7.1`
     `mul1` codebook `1.55 bpw` mixed-width (including 1-bit `K2=2` routed experts)
     + `2.86 GiB` adaptive `1.50 bpw` DSpark MTP + `0.90 GiB` BF16 ViT+Aligner
     (`107.6 GiB` active LLM+DSpark weights, `98.8%` of 2× Spark 2.9 bpw accuracy;
     reference recipe `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`),

   both paired with external NVMe-streamed Engram tables, landing the shared
   DeepSeek-V4.1-Flash backbone, EXL3 `mul1` 1-bit (`K2=2`) & tight-budget
   single-Spark memory handling (on-demand Vision, compact workspace/headroom),
   and external-Engram machinery that M4's two-Spark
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
5. **`NVIDIA-Nemotron-3-Nano-30B-A3B`** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317`,
   *owner addition 2026-12-20*, archived on NAS at 63.17 GB BF16; NVIDIA
   Nemotron Open Model License `nvidia-nemotron-open-model-license`, `license:
   other` — recorded per D-087): 31.6B total / ~3B active hybrid Mamba-2 + MoE
   + Attention model (`NemotronHForCausalLM` / `nemotron_h`, same 52-layer
   `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` geometry as Cascade 3:
   23 Mamba-2, 23 MoE, 6 Attention; `hidden_size: 2688`, 128 routed experts
   `top_k: 6` `moe_intermediate_size: 1856` + 1 shared expert `3712`, `relu2`,
   32Q/2KV `head_dim: 128`, 64 Mamba heads `mamba_head_dim: 64`,
   `ssm_state_size: 128`, `vocab_size: 131072`, `max_position_embeddings:
   262144`, `nano_v3` reasoning). Official NVIDIA ModelOpt quantized companions
   also archived on NAS: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a`
   (19.36 GB, ModelOpt `NVFP4` `group_size: 16` with attention/conv1d/selected
   Mamba layers excluded) and `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee1944`
   (32.70 GB, ModelOpt `FP8`).
6. **FITQ ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 1.0 & FITQ 2.0)
   trellis quantization** (*pulled forward from M9.5, owner direction
   2026-12-22*):
   - **FITQ 1.0** (`FORMAT.md`, container v1, `meta.snapshot = "1.0"`, magic
     `FITQ`; code/C99 reference decoder Apache-2.0, spec & §6.8 test vectors
     CC BY 4.0 — core-compatible under D-003/D-017) defines 7 unified `V=4`
     phase-4 trellis codes (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`,
     branchless LUT-free decode into 8-bit integer arithmetic) across 6 storage
     kinds (`packed` 16×16 tiles, `plain8`, `int8row`, `packedrow`, `exact`,
     `signs`) with Hadamard block rotations (`rot_in`/`rot_out`) and
     self-verifying headers (`weights_sha256`, `meta.source_files`).
   - **FITQ 2.0** ([`tpurtell/cuteafd`](https://github.com/tpurtell/cuteafd),
     MIT): stores packed trellis codes (`fq2p5`, `fq3p5`, `fq4p5`, `fq6`) with
     input signs (±1), FP32 row scales, and 128-wide rotations inside standard
     `.safetensors` shards described by `fitq_manifest.json` (plus optional
     `cuteafd.json` and `reply-ref-*.safetensors`).
   - Audit both revisions and add native import + GPU decode/GEMM kernels
     validated on five archived checkpoints:
     - `peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3ca` (30.66 GB, Apache 2.0, FITQ
       1.0): `Qwen4-35B-A3B-FITQ-4.0bpw/model.fitq` (30.17 GB, 4.0 bpw with
       built-in MTP draft head and 10.56 GB 4-bit n-gram PLE table;
       creator-reported mean KL divergence `0.0372` vs BF16) +
       `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/drafter.fitq` (455.7 MB, 6.00 bpw
       DFlash2 drafter from `RadixArk/Qwen4-35B-A3B-Dflash2`).
     - `karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@2fbd9748` (106.78 GB,
       `qwen-community-1.0`, `license: other` — recorded per D-087, FITQ 1.0):
       hardware-portable `3.25 bpw` `model.fitq` (106.75 GB) of
       `Qwen/Qwen3.8-Flash-Next` (sized for hybrid 2× 12 GiB / 256k `q8` KV,
       and single-Spark resident on a 128 GB DGX Spark).
     - `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw@934a62a7` (41.49 GB, Apache
       2.0, FITQ 2.0): 11 safetensors shards, routed experts half `fq3p5` / half
       `fq4p5` (4.0 bpw), `fq6` dense core + `lm_head`, source BF16 vision/PLE.
     - `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw@06976b6e` (37.36 GB, Apache
       2.0, FITQ 2.0): 10 safetensors shards, routed experts half `fq2p5` / half
       `fq3p5` (3.0 bpw), `fq6` dense core + `lm_head`, source BF16 vision/PLE.
     - `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5@7d4ab381` (39.42 GB, Apache
       2.0, FITQ 2.0): 10 safetensors shards, all routed experts `fq3p5` (3.5
       bpw), `fq6` dense core + `lm_head`, source BF16 vision/PLE.

**Entry:** M3.11 exit (`M3.11 → Pre-M4 → M4`).

**Scope:**

- [ ] **1. Shared external Engram resolution (`llmp import` & runtime):**
  - Teach `llmp import` to resolve absent/external Engram shards (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`, ~189 GiB) from an explicit `--engram <path>` or automatically by matching their SHA-256s (`d2f2b00b1913d0c5`, `56f2a0e34e77d02c`) against archived/staged `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa`, without duplicating 203 GB on the NAS or Spark NVMe.
  - Stream/row-page Engram lookups directly from NVMe (`O_DIRECT` / `mmap`, zero RAM bloat) with `engram-token-map.bin`, shared across single-Spark TFQ-Micro, single-Spark EXL3 `1.55 bpw`, and M4's two-Spark EXL3 checkpoints.
- [ ] **2. DeepSeek-V4.1-Flash backbone, TFQ6 (`*.tffp6`) & EXL3 `1.55 bpw` support:**
  - Declarative `DeepSeek-V4.1-Flash-1214` mapping (CSA2 attention, hierarchical indexer, non-MoE FP8/BF16 shards `nonmoe-00001..00004.safetensors` / `dense-*.safetensors` + `native.safetensors`, BF16 Vision tower `vision.safetensors` streamed/paged on demand, and DSpark MTP `mtp.0..2` in MXFP4 or EXL3 adaptive `1.50 bpw`).
  - Native importer support for TFQ6 (`tfq6_manifest.json`, `moe_L00..L39.tffp6`) and GPU kernels for TFQ6 v6 (zero-LUT pure-ALU IH-4 SWAR, `0.50–4.50 bpw` mixed precision, A8 Hadamard) fitting cleanly in one 128 GB Spark with KV headroom.
  - EXL3 `mul1` 1-bit (`K2=2`) routed-expert prefill/decode support and tight-budget single-Spark fit for `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c7` (`107.6 GiB` active weights + on-demand `0.90 GiB` Vision + compressed MLA KV within headless GB10 `MemAvailable`; evaluate whether `kUncountedMargin` tuning or optional `spark-attic` backing is needed for full 1M KV + DSpark + Vision).
  - *`lxe/inference-optimization` lead (CC0 1.0, measure first):* `cross-layer-kv-source-layers` — allocate and cache compressed KV rows only at the checkpoint's declared KV-source layers rather than duplicating across consumer layers.
- [ ] **3. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) bring-up & shared NemoChonk components:**
  - Declarative NemoChonk mapping and shared components (`src/components/`, `src/spec/mappings/`, `src/import/`): `PackMxfp4RoutedExperts` + block-32 MXFP8 (`ue8m0`) import, latent-projected MoE with `expert_latent_rms_norm` and clamped `squared_relu`, DSA sparse attention (`16Q/1KV` `nope`, FP8 indexer with cross-layer sharing), GDP linear-attention layers (`num_householder: 3`, Mamba-2 gate), `wide_residual` (`num_residuals: 3`), 30-layer `patch_merge` vision encoder, Tekken `n4-v6` tokenizer, and 1-layer `depth: 3` MoE+DSA MTP drafter.
  - **Quantized checkpoint exploration (owner note, 2026-12-17):** explore what the best optimized quantized checkpoint(s) for Mistral 5 Nano would be to add to the support matrix alongside the official 63.33 GB MXFP4+MXFP8 checkpoint (e.g., NVFP4, EXL3, GGUF, TFQ-Micro, or other calibrated community/official releases that improve GB10 decode bandwidth or memory footprint without unacceptable quality loss).
  - *`lxe/inference-optimization` leads (CC0 1.0, measure first):* `replay-ssm-verify-rollback` (read-only GDP recurrent state during verify with compact per-token replay rows — note the recorded pitfall that `all_rep_k` must stay FP32 rather than BF16 for Householder-3 GDP to remain bit-exact) and `constant-b-adaptive-two-branch-tree-recurrent-replay` (constant-`B` adaptive 2-branch speculative tree with NoPE + SMEM recurrent-state replay when step-0 top-2 draft margin is low).
- [ ] **4. Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`) bring-up, QAD quant formats, vision/video & DFlash-2:**
  - Extend the existing `muse_glimmer` mapping (`src/spec/mappings/frontier.cc`) and shared components for Muse Glimmer 1.5's 1M+ context, 1.5 ViT-G/14 vision/video encoder (`use_ij_pos_encoding`, `patch_temporal: 2`, `video_compression_ratio: 4`, mixed-precision PTQ NVFP4+MXFP8 / `Q4_1`+`Q8_0` projector), `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) chat-template handling, and 4-bit embeddings / `lm_head` in the official QAD NVFP4 checkpoint.
  - Support hybrid per-layer KV-cache quantization (4-bit NVFP4 or `Q4_1` on the 13 global layers + BF16/FP16 on the 39 SWA-2048 layers) with DFlash-2 drafter compatibility, and bring up the archived official QAD NVFP4, GGUF `Q4_K`, packed INT4, and DFlash-2 companion checkpoints alongside the BF16 reference (`meta-models/Muse-Glimmer-1.5-30B@4bc2b405`).
  - **Tool-calling & chat-template notes (2026-12-21):** register Muse 1.5's template hash (`ea996e9c…`, plus GGUF) in `ToolCallsForTemplate()`, verify `AtemToolCalls()` `.trim_wrapping_newline` against Muse 1.5's no-strip string-parameter contract and multi-message recipient headers (`to=self`/`to=commentary`/`to=user`/`to=<func>`, `<|eom|>`/`<|eot|>`), and add a unit test for string-typed JSON/int/bool args (`package.json`, `"90210"`, `"true"`). Evaluate a hardened/native Muse 1.5 serving renderer that drops the official template's over-broad `esc()` rewrites (`<|` → `< |`, `<image>` → `< image>`, `<video>` → `< video>`, which corrupt coding `edit_file` tool outputs and are redundant under `EncodeMarked`), while keeping the unmodified upstream template for reference-parity verification.
  - *`lxe/inference-optimization` leads (CC0 1.0, measure first):* `overlapped-side-stream-dflash-context-commit` (capture DFlash-2 `fc + norm + k/v_proj` on a side stream after the last tapped layer inside the verify graph, and skip context commits on early prefill chunks `>2048` tokens before prompt end), `zero-entropy-speculation-tree-verify` (lossless deterministic Gumbel-max ZE 16-node tree verify over the DFlash-2 lattice inside the fixed-width verify graph; opt-in MZE), and `nvfp4-qat-matched-kv-cache`. Recorded negative result to avoid: `two-bit-q2-lm-head-screen-rescore` (degrades `T=1.0` DFlash-2 acceptance even when greedy top-1 matches).
- [x] **5. Nemotron-Labs Cascade-3 (`Nemotron-Labs-Cascade-3-30B-A3B`) & Nemotron 3 Nano (`NVIDIA-Nemotron-3-Nano-30B-A3B`) bring-up (Pre-M4 Streams A3–A5):**
  - Verified `nemotron_h` (`src/spec/mappings/nemotron_h.cc`) import, serving, live `approvals.cc` admission (`llmp-runtime settings --json`, `warnings=[]`), and D-151 quality gates vs independent HF BF16 truth (with `vLLM b512/b1024/b2048` spread-excess) across all 4 archived checkpoints (`16,384` ctx, `4` slots). D-142 interleaved ABBA under `--unique-prompts` (`--equiv-bound 0.01`, `cache_n_violations=0`): `nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672` BF16 ([A3](experiments/prem4-nemotron-a3/README.md): `n=3` swap, `8/8 faster`) and `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317` ([A4](experiments/prem4-nemotron-a4/README.md): `a4-abba-b8`, `n=5` swap, `greedy_ok=true`, `4 faster + 1 parity` req, `c4_decode 1.0317×`) are `PerformanceStatus::kQualified`.
  - [A5](experiments/prem4-nemotron-a5/README.md) qualified `nano-fp8@9bee1944` (C4 decode 1.0190× faster, C4 wall 1.0089× parity) and `nano-nvfp4@6efb4a2a` (1.0142× faster, 0.9964× parity). Both were faster in all five required cells with zero cache violations in `a5-joined` (five swap blocks, unique prompts, 1% equivalence bound). FP8 passed the greedy diagnostic. NVFP4 differed from solo outside the near-tie band in two cells (`greedy_ok=false`).
  - *(Optional future expansion: community quantized/drafter companions for Cascade-3 and Nemotron 3 Nano once released; not blocking archived-checkpoint qualification.)*
- [ ] **6. FITQ ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 1.0 & FITQ 2.0) format audit, native importer & decode kernels (pulled forward from M9.5, 2026-12-22):**
  - Audit FITQ 1.0 (`FORMAT.md`, container v1, `meta.snapshot = "1.0"`; Apache-2.0 code/C99 reference decoder + CC BY 4.0 spec/§6.8 test vectors under D-003/D-017) — self-verifying header (`weights_sha256`, `meta.source_files`), all 6 storage kinds (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`), all 7 trellis codes (`t2`/`t2p5`/`t3`/`t3p5`/`t4`/`t5`/`t6`), Hadamard block rotations (`rot_in`/`rot_out`), and §6.8 / `vectors/` conformance vectors — plus FITQ 2.0 (`tpurtell/cuteafd`, MIT; `fitq_manifest.json` + `.safetensors` shards, `fq2p5`/`fq3p5`/`fq4p5`/`fq6` codes, 128-wide rotations, FP32 row scales).
  - Add native FITQ 1.0 (`.fitq`) and FITQ 2.0 (`fitq_manifest.json` + `.safetensors`) container parsing in `llmp import` (and `.fitq` / FITQ 2.0 variant detection in `tools/llmp_archive.py`), preserving source weights without widening (D-108) and supporting per-expert routed records, embedded `packedrow` or source-BF16 n-gram PLE tables, `int8row`/`exact` vision towers, and bundled/standalone MTP/DFlash2 drafters.
  - Implement shared branchless LUT-free FITQ 1.0 and FITQ 2.0 decode/GEMM kernels (A16 and A8 paths, capability-gated across GB10, `sm_86`, and `sm_89`) and bring up `peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3ca` (4.0 bpw + built-in MTP + 6.00 bpw DFlash2), `karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@2fbd9748` (3.25 bpw), and `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw@934a62a7,3bpw@06976b6e,K3.5@7d4ab381}`.
- [ ] **7. Independent-reference quality & roofline verification:**
  - *Pre-M4 E6 status (2026-12-23, [report](experiments/prem4-dsv41-e6/README.md)):* live single-Spark GB10 import, `llmp verify`, and generation smoke passed for `TFQ-Micro-1.15bpw`, `TFQ-Micro-1.00bpw`, and `Mia One-DGX-Spark@79cfc0c7` (`kUncountedMargin = 6.0 GiB` intact), and `.tffp6`/`.tfq6` are now included in `IsWeightSourceName` (re-import needed to assign distinct IDs). D-151/D-142 qualification stays open: `llmp-tensorfold-reference:20261207` (`1.4.0`) refuses `deepseek_v41`, and `llmp-exl3-reference:20261207` lacks a mixed-K2 fast path (`no_reconstruct=True` fallback ran coherently at `0.82 tok/s`, unmatched 52 vs 41 prompt tokens).
  - Verify numerics/quality against TensorFold / `deepseek-ai/DeepSeek-V4.1-Flash-1214` and `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` (with external Engram active), vLLM / `mistralai/NemoChonk-Nano-95B-A7B-Preview`, transformers/SGLang/vLLM/llama.cpp on `meta-models/Muse-Glimmer-1.5-30B` (BF16, QAD NVFP4 + DFlash-2, GGUF `Q4_K` + DFlash-2, text + image/video), vLLM on `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (BF16 + any archived quants) and `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` (BF16, NVFP4, FP8), and `Morrowmake/fitq` conformance vectors + Project Maya / CuteAFD FITQ references on `peasantsmith/Qwen4-35B-A3B-FITQ@29ddf3ca`, `karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2@2fbd9748`, and `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-{4bpw@934a62a7,3bpw@06976b6e,K3.5@7d4ab381}`, solo and batched, and run D-142 qualification + GB10/`sm_86`/`sm_89` hardware-roofline optimization.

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
      *`lxe/inference-optimization` leads (CC0 1.0, measure first):*
      `shared-expert-overlap-with-cross-gpu-hop` (early `ROUTE` signal to hide
      the cross-node hop behind shared-expert compute),
      `symmetric-memory-epoch-flag-barriers`,
      `device-initiated-expert-pair-push-combine`,
      `hybrid-dual-resident-pp2-prefill-tp2-decode` (if prefill all-reduces
      dominate over the interconnect), and
      `distributed-rank-divergence-hang-traps` (hang-avoidance checklist);
      recorded negative result to avoid:
      `lossless-activation-compression-for-collectives`.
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

## M4.5 — Order-of-magnitude prefill & decode exploration  `pending`

Inserted after M4 (owner, 2026-12-23) following a multi-model blue-sky
exploration (Astra 6.3 High, Carbon High, Opus 5.6 High) targeting 2×–100×
prefill and decode breakthroughs on memory-bandwidth-limited DGX Sparks
(235 GB/s measured read bandwidth, 85.4 TFLOPS BF16 / ~340 TFLOPS NVFP4,
~15 GB/s NVMe, `GPUDirect RDMA = 0` on 200GbE RoCE). Because single-kernel
decode is already at 90–99% of GB10's bandwidth ceiling (M3.7), order-of-magnitude
gains live above the kernel boundary: eliminating redundant model evaluations,
amortizing weight/KV reads across GB10's 91–256-row compute ridge point,
harvesting idle tool-wait windows, and defeating MoE coupon-collector fan-out.

Items are ordered **from best impact for the given complexity to the least**,
with **preference to optimizations that span different prompt types** (general
chat, reasoning, tool use, long-context, and coding) ahead of coding-only,
opt-in protocol, or research-horizon bets. Every item is **falsification-first**:
run a cheap offline replay or microbenchmark gate before writing runtime code,
and drop or park items that fail their predeclared threshold.

**Wave 1 — Highest impact-to-complexity, broadest prompt-type reach (exact / target-verified):**

- [ ] **Fused tile-register verify head (wide-verify enabler, all prompts):**
      replace full `(M, V)` BF16 logit materialization (`134 MiB–1.07 GiB` on
      large-vocab models like Gemma `V=262K`) during speculative verification
      with a fused SM tile-register reduction writing only
      `(row_max, row_argmax, draft_logit)` (`12 B/row`, `43,000×` less DRAM
      write), paired with lazy unpinned VMM scratch and Q-tiled prefill
      attention for `M ∈ {16, 64, 128}` verify waves. *First gate:* benchmark
      `M = 16, 64, 128` verify step time and LM-head DRAM traffic on dense and
      MoE checkpoints.
- [ ] **Online & long-running cross-session self-distilled tiny micro-drafter
      with 4K active-session sub-vocab + library-wide byte/lexeme cold-start
      prior (all uncopied text):** harvest already-computed `spec::FeatureTap`
      hidden states and top-32 target logprobs from prefill and verify passes to
      train a ~1–16 MiB Rank-32 MTP/LoRA adapter + 128-dim bottleneck
      4,096-token dynamic active-session sub-vocab head (97.4% empirical session
      lexeme coverage) in `~3 ms` native C++/CUDA bursts during short idle gaps;
      extend with **long-running cross-session training/evolution** over actual
      user prompt/response trajectories cached locally across sessions (bounded
      opt-in replay state / distilled target summaries honoring `D-014`/`D-097`
      privacy and retention limits, never logging raw prompts by default),
      continuously evolving versioned `(model, user/workspace)` adapters during
      longer idle windows and promoting checkpoints only when beating static and
      previous-generation drafters on held-out traffic (with automatic rollback
      on acceptance drift), seeded by a tiny tokenizer-agnostic byte/lexeme
      drafter shared across the model library for instant cold-start on
      switches. *First gate:* offline trace replay over 20 sessions measuring
      single-session and multi-session acceptance lift over base MTP and
      `HistoryIndex`.
- [ ] **Causal mid-network MoE verify funneling, costed per-layer width &
      drafterless hot-slab self-drafting (all fine-grained MoE prompts):**
      defeat M3.9's MoE coupon-collector wall (`1.24×–1.92×` vs. `8.57×` dense)
      by starting wide (`M = 32..64`) and running tiny exit probes at Layers
      `L/6, L/3, L/2` trained on *future avoided bytes* to prune doomed draft
      tails/branches via device-side masked worklists inside a single captured
      CUDA graph (bit-exact on surviving prefixes by causal masking, extending
      M9's `in-graph-verify-truncation-moe-masking` lead); evaluate the
      U-shaped MoE expert-union saturation crossover at high useful-row counts
      and pair with drafterless Top-1 hot-working-set-slab / stride-2
      self-drafting for MoEs without companion drafters. *First gate:* replay
      recorded `Qwen4-35B-A3B` and `DeepSeek-V4.1` verification routes to
      measure Layer `L/6`/`L/3` survival probe AUC and avoidable expert bytes.
- [ ] **Canonical-stub idle speculation + fused final-prefill verification +
      counterfactual & multi-turn extensions (all tool-using / agentic
      prompts):** on `finish_reason: "tool_calls"`, fork a preemptible
      `MapAlias` branch (`D-146`), inject a tiny canonical outcome stub
      (`"Applied cleanly."` / `"Exit 0: all checks passed."`), and pre-decode
      `128–256` next-turn tokens during idle tool wait. When real stdout
      arrives, **discard the stub KV** and fuse `[real_stdout +
      speculative_reply]` into the final real-prompt prefill wave
      (`PromptWork::last_outputs`) to verify for near-zero marginal weight/MoE
      traffic (100% exact conditioned on real stdout). Extend with
      **counterfactual differential speculation** (run pass/error/empty stubs
      with shared RNG to compile late-bound holes bound from real stdout) and
      **multi-turn pipelining** (`stub → reply → stub → next reply`) during
      long (>10 s) tool waits. *First gate:* replay 50 logged slow tool calls
      on 1 dense and 1 MoE model measuring accepted length and exposed wall
      time.
- [ ] **Thought-tail forks & `<think>`-plan-seeded out-of-order parallel
      section decoding (all reasoning-model prompts):** fork `MapAlias` shadow
      rows at reasoning milestones with forced `</think>` to pre-decode the
      post-thinking answer/action in spare dark-FLOP rows and wide-verify when
      real `</think>` lands (exact; optional opt-in early thinking exit when
      successive forks converge); generalize out-of-order multi-hunk decoding
      to brand-new multi-section output by extracting planned section anchors
      from `<think>` (or a 1-pass surprise map over an edited file), decoding
      sections concurrently in dark batch rows, and retiring left-to-right via
      wide verification (greedy exact; Gumbel-shared for sampling). *First
      gate:* replay reasoning turns measuring fork convergence depth and
      multi-section survival rate on retirement.

**Wave 2 — High impact, moderate complexity, multi-model / long-context / multi-turn reach:**

- [ ] **FuseSpec-style fused verify + selective next-round parallel drafting &
      cross-session adapter evolution ([arXiv:2612.37709](https://arxiv.org/abs/2612.37709),
      dense/hybrid & selective MoE, exact):** combine exact target verification
      (`h_t = 0`, causal mask) and $M$ selective next-round length-$B$ parallel
      drafts (`h_t = 1`, row-gated LoRA on Q/K/V/O + hybrid GDN projections,
      block-bidirectional draft mask) in a single $B + M \cdot B$ target forward
      pass (`48–96` rows, below GB10's dense compute ridge point), guided by a
      tiny 4-layer causal micro-verifier (`~2.5–3.3M` params) for prefix
      selection and a top-256 bigram correction head (`~2.4–4.2M` params) for
      logit refinement and partial tail reuse (eliminating separate drafter
      forward passes and separate drafter KV cache, with dynamic $M$ backoff at
      `C > 1`). Support both upstream released checkpoints once public and
      license-cleared under `D-013`/`D-017` (`nvidia/FuseSpec-Qwen3.8-27B`,
      `nvidia/FuseSpec-Gemma4-26B-A4B`, `Qwen3-8B/14B`) and **long-running
      cross-session idle training/evolution** of the row-gated LoRA adapter,
      micro-verifier, and bigram head on actual user prompt/response
      trajectories cached across sessions (specializing released adapters to the
      user's domain/codebase or bootstrapping/evolving adapters for models
      without upstream checkpoints, with bounded local replay storage under
      `D-014`/`D-097` and held-out acceptance promotion gates). *First gate:*
      benchmark GB10 forward latency at `N = 16` vs. `48, 64, 96` (+ synthetic
      row-gated rank-512 LoRA overhead) on `Qwen3.8-27B` and `Gemma4-26B-A4B`
      (testing the MoE coupon-collector wall) to compute break-even $\tau$ vs.
      DSpark/MTP, and track upstream checkpoint release & license.
- [ ] **Materialized multi-model conversation views, outgoing-model switch
      drafting & unified idle-time scheduler (all model-switching workloads,
      `D-019`):** maintain a predicted working set of library models' 4-bit KV
      states incrementally on NVMe during long idle gaps (`~0.22 s` load vs.
      `19 s` prefill for 100K 8B KV), admitted by expected ROI
      `P(switch before invalidation) × ms_saved / (bg_cost + displacement_cost)`;
      if a switch hits a stale view, let the still-warm outgoing model draft
      the reply while the incoming model catches up and wide-verifies. Arbitrate
      all background consumers under one preemptible (`D-069`) idle scheduler
      (short gaps → micro-drafter bursts; long gaps → canonical stubs →
      materialized views → KV object compilation → long-running cross-session
      micro-drafter & FuseSpec adapter evolution). *First gate:* replay
      multi-model session logs with a next-model predictor to measure fresh-view
      hit rate and NVMe write budget.
- [ ] **Cancellable speculative expert faults at causal boundaries (all
      partially-resident / demand-paged MoE workloads; feeds M7):** at each
      layer during speculative verification, split the block at the longest
      prefix whose complete expert closure is resident, advance that prefix
      immediately, suspend remaining tail positions, prioritize cold NVMe
      expert reads by survival probability, and cancel pending `io_uring` reads
      when an ancestor rejects (no expert substitution, `D-008` exact). *First
      gate:* replay verification routes under simulated partial residency to
      compute oracle avoidable cold-expert bytes.
- [ ] **VMM-coupled head-role decomposition, 4-KiB extent-sketch paged KV &
      diffuse-head attention-function caching (all 256K–1M long-context &
      BF16-KV prompts):** classify global heads at `llmp import` into
      Sink/Local, Lexical/Symbol-Index, and True Retrieval; attach a pinned
      4 KiB L2 multi-centroid/hypercube upper-bound key-sketch to each sealed
      2 MiB VMM KV extent (`2–4 MiB` total for 1M tokens) to support both
      100%-exact sparse-KV self-speculation (`M=16` full-KV verify) and opt-in
      bounded demand-paged NVMe KV (honoring Pager Invariant 1); apply
      anchor/derivative attention-function caching only to low-$\beta$ diffuse
      summary heads. *First gate:* measure head-role split, hypercube recall,
      and 256K–1M decode KV-bandwidth savings on long-context models.
- [ ] **Relocatable line-run KV/state linker + decode hidden under exact
      prefill + demand-exact precision paging (cold starts, subagents,
      post-compaction & repeated templates):** compile content-addressed NVMe
      KV objects for arbitrary line runs (matching repeated Bash/tool templates
      as well as files), apply RoPE rotation once at link time to keep
      attention kernels contiguous (avoiding paged-attention prefill
      penalties), compose associative SSM/GDN chunk summaries `(A, B)` for
      hybrids, and evaluate optional `O(N·|Δ|)` forward-influence dirty-token
      delta-prefill with extent-aligned masked slack. Deploy with zero quality
      risk by using linked/approximate state strictly to draft the full reply
      while exact prefill runs concurrently, then wide-verifying; optionally
      expose opt-in demand-exact precision paging for TTFT. *First gate:*
      measure linked-state draft acceptance and repair fraction on multi-file
      and repeated-log prompts.

**Wave 3 — High impact, coding/agent-specific or opt-in protocol scope:**

- [ ] **Multi-escape Bash-payload automaton, Myers diff-shadow re-entry &
      workflow command transducer + structural AST/refactoring drafters
      (coding & shell-heavy prompts, exact):** extend M9's
      `suffix-automaton-shadow-view-drafting` lead into a Grace CPU streaming
      transducer (`Raw File → Python/Sed Escape → JSON Escape → Incremental
      BPE`) that fires inside `Bash` (`python3 -c`, heredocs) as well as `Edit`
      calls; add Myers diff-shadow re-entry proposals (sharing the CPU proposal
      generator while keeping target verification paths causally distinct after
      divergence), a session-local workflow command transducer learning
      normalized command→result transitions with variable provenance, De Bruijn
      alpha-normalized AST skeleton forest drafting, and disagreement-refined
      refactoring rule synthesis for bulk migrations. *First gate:* score
      proposal coverage lift over `HistoryIndex` on logged Bash/coding turns.
- [ ] **Reversible differential log folding (`@log_span`) & tail-announced
      cost-driven protocol macros (opt-in agentic / tool-heavy prompts,
      especially MoE):** at the HTTP front door (opt-in, unmodified clients),
      fold repetitive zero-anomaly tool stdout runs into compact summary spans
      while keeping 100% of errors, warnings, diffs, and exit codes verbatim,
      backed by server-handled `@expand(...)` on demand; for decode, log the
      token spans costing the most verifier passes and introduce transparent
      Protocol JIT shorthand or parameterized repo-transformation macros
      announced **at the prompt tail** (never mutating the system prompt
      prefix), prioritizing MoE models where copying remains expensive. *First
      gate:* task-success A/B on agent benchmarks confirming zero quality
      regression.

**Wave 4 — Niche, hardware-specific, or research-horizon bets (gate tightly, explore last):**

- [ ] **Executable sampling decisions (fixed-point inverse-CDF interval
      caching):** retain exact `device_sampler` inverse-CDF `[lo, hi)`
      boundaries for VMM-aliased forks, best-of-`N` retries, and thought-tail
      forks to skip GPU evaluation on bit-identical causal prefixes and serve
      as the exact shared-randomness layer for sampled verification.
- [ ] **Two-Spark ping-pong speculative pipeline parallelism (`470 GB/s` at
      `C=1`):** split dense flagships at Layer `L/2` with a mid-network
      speculative exit head on Spark A overlapping lower-half continuation
      forests with Spark B verification using 1 async RoCE hop instead of 120
      host-bounced TP AllReduces. *First gate:* measure actual `C=1` small-AllReduce
      overhead vs. PP=2 transfer + exit-depth prediction accuracy on both
      Sparks.
- [ ] **Remote executable KV on the second Spark (`>1 GiB` / `256K–1M`
      contexts only):** dispatch attention queries over 200GbE to compute
      partial attention + online-softmax merge on remote resident KV, migrating
      lazily only when expected decode length exceeds transfer cost (skipped
      for `<=100K` 4-bit KV where one-shot RoCE migration is `~0.15 s`).
- [ ] **Anderson-accelerated continuous-embedding Jacobi-lookahead:**
      norm-rescaled Top-4 soft-embedding Anderson relaxation + 96-row discrete
      2D verification pool inside `M=128` dark-FLOP waves on drafterless
      dense/hybrid models (only if Wave 1's micro-drafter leaves meaningful
      cold-start headroom).
- [ ] **Incremental repository attention (trained exported-interface module
      states):** research-horizon opt-in execution mode encoding modules in
      local coordinates with compact exported interface states and semantic
      invalidation on implementation-only edits (requires model adaptation /
      training).

**Exit criteria:**

- Every Wave 1–4 item has either (a) a recorded falsification measurement
  documenting why it was dropped or parked (with data, not speculation), or
  (b) a landed, capability-gated implementation that preserves exactness (or
  passes its opt-in task-success gate) and beats the pre-M4.5 baseline in
  interleaved GB10 A/B measurements across both general and coding prompt
  suites without regressing non-target workloads.
- Landed idle-time features share one preemptible (`D-069`) scheduler with
  bounded background memory, NVMe write, and thermal budgets, and zero
  foreground latency regression.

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

## M6 — First useful product: A→B→A with partial retention  `done`

Ran 2026-12-15 to 2026-12-20 and exited `done` on `main` at `f86942a40`
(closeout `97c2afd9a`), ahead of M4 per D-144. M6 delivered extent-level
partial eviction (`P2`), per-model residency and disjoint workspaces (`P1`,
`P3`), shared-pipeline host-overhead fixes (`P4a`–`P4g`: batched `SetAccess`,
5 µs spin interval, lazy `RebindPlansOf`, fence-gated deferred graph destroy
resolving RE-159), deferred idle-time prewarm on by default (`P5b2`, up to
4.12× faster TTFT; RE-155 fixed in `P5b1`), off-by-default per-layer swap
overlap (`P5c`/`P5c2`) and drafter-last loading/reclaim (`P5b4`), per-tensor
VMM extent aliasing (`R0`–`R6`, D-146) for per-position, packed snapshot-contract
(Qwen3.8 hybrid, DeepSeek V4), multi-stage drafter, and cross-scope `kPrefix`
entries, and one unified XXH3-checked block-granular entry spill store
(`entries/`, retiring per-slot durable spill files, `StateKeeper`, and
`kept_record`, amending D-105). It also landed lineage-bound `llmp-continuation`
handles, `/llmp/v1/continuations/close`, and `x-claude-code-context-compacted`
release (`B1`–`B2c`, D-148), request classes & progress events (`B3`, D-149),
D-069 switching policies & breakdown (`S1`–`S3`), `/healthz`/`/readyz` (D-145),
vLLM-compatible + `llmp_` Prometheus `/metrics` with `sparkDash` `df6a223`
observation (`A1`–`A3`, D-044), `/llmp/v1/node/` diagnostics & explicit warm
jobs (`D1`, `W2`, D-150), Perfetto trace export (`D2`, D-147), universal
reference-spread grading (`F76`, D-151), and discrete-GPU A→B→A + `entries/`
spill on RTX 3080 Ti (`G1`, `045dfb6bd`). Verified by D-055 lean acceptance
(`M0b`/`M0d`/`M0p`/`M1`: `m6-m1-o1` on `spark` + `m6-m1-o2` on `spark-b`,
96/96 trials accepted, 0 correctness failures, 16/16 exact 97.5% binomial
median cells pass by 2.49×–16.64×), `aba-check@<host>` in `check:spark` (`M2`),
7/7 live client-protocol A→B→A & compaction/close checks (`M3`), `spark`
shared CTest sweep (`6,886/6,886`), and workstation `cpu` build (`1,365/1,365`).
The [M6 record](m6-record.md) holds the full slice history, evidence, and
carried-forward non-blocking items (`F36` `clang-tidy` debt, `F75`/`F78`, `W2`
CLI/state-warm → M3.11, `P5c2`/`P5b4`/`P4g` default-off arms → M7/follow-up).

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
      *`lxe/inference-optimization` leads (CC0 1.0, measure first):*
      `elastic-kv-shared-with-expert-cache` (grow VMM KV mappings on demand
      while the expert cache yields slots back),
      `dual-size-traffic-proportioned-moe-arena` (per-arena LRU/LFU
      hysteresis), `batched-expert-dma-cudamemcpybatchasync`,
      `hugepage-pinned-host-arena`, and
      `mincore-residency-adaptive-stager-threads`.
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
      *`lxe/inference-optimization` leads (CC0 1.0, measure first):*
      `hadamard-q4-and-k8v4-kv-formats` (256-pt Walsh-Hadamard rotated `q4_0`
      and asymmetric `K8V4` opt-in KV encodings),
      `replay-ssm-verify-rollback` (generalized across GDN/GDP/SSM layers),
      and query `https://inference-optimization.lxe.co/api/techniques` before
      new kernel sweeps (noting recorded negative results such as
      `moe-last-wave-tail-splitting`).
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
      - *`lxe/inference-optimization` speculative leads (CC0 1.0, measure first):*
        `in-graph-verify-truncation-moe-masking` (GPU-computed surviving draft
        length masking cut rows' expert IDs inside a fixed-width verify graph
        so MoE dedup skips unused expert loads),
        `suffix-automaton-shadow-view-drafting` (linear-time Suffix Automaton
        over JSON-escaped and `+/-` diff-prefixed shadow views + numeric
        progressions, complementing the 2-tier transformation-aware history
        drafting lead above), and `zero-entropy-speculation-tree-verify`
        (lossless deterministic Gumbel-max tree verify over drafter lattices).
        Recorded negative result to avoid:
        `speculative-riders-cold-chunk-lru-eviction-trap`.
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
      *`lxe/inference-optimization` leads (CC0 1.0, measure first):*
      `protected-lru-prefix-cache-segment` (capped protected LRU segment for
      multi-request shared prefixes) and
      `radix-tree-partial-prefix-eviction` (page-aligned suffix eviction of
      long cached prefixes instead of whole-conversation eviction).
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

## M9.5 — Universal modalities & 3D generation  `pending`

Goal: extend llmpalooza's shared component engine, importers, routes, and
transports across every remaining AI modality, input and output format, running
natively on GB10 without Python in the hot path (split from M3.10 on 2026-12-09
per D-144 so the single-Spark beta ships with the text LLM fleet without
waiting on long-tail modalities; FITQ was pulled forward to Pre-M4 on
2026-12-22).

**Entry:** M3.11 exit (independent of the two-Spark M4/M6a/M8 track; required
before M10 GA). Checkpoints and licenses are audited at entry (note:
`facebookresearch/sam-3d-objects` uses Meta's SAM License — never vendor or
copy upstream code; implement the architecture cleanly in Apache-2.0 components
and import user-provided checkpoints as untrusted prepared artifacts per
D-002/D-009).

**Scope:**

- [ ] **1. Media & perception modalities:** 3D/4D generation & reconstruction (SAM 3D Objects, SAM 3D Body, TRELLIS/TRELLIS.2/Hunyuan3D/TripoSG/TripoSplat, **Grog3D** [`facebook/grog3d@2ab6dfc7`]: multi-view VGGT-Ω point/camera reconstructor + DINOv3 ViT-L/16 + point-to-voxel local cross-attention + 3× 1.35B sparse-voxel flow-matching DiTs + TRELLIS.2 sparse-voxel shape/PBR VAEs + mesh repair & PBR `.ply`/`.glb` baking; `FAIR Noncommercial Research License` / `DINOv3 License` / `MIT`, imported as untrusted artifacts via safe `pytorch_zip`/safetensors readers per D-002/D-009, **FLiTo** [`apple/FLiTo@71f2c7ac`]: 1-step & 4-step distilled plus 25-step flow-matching teacher single-image `518×518` DINOv2-conditioned latent-token generators over LiTo's Surface Light Field Tokenizer decoding to view-dependent 3D Gaussians and SDF/PBR meshes via `lito_new_ft_voxel.ckpt` + `lito_ovoxel_head.ckpt`; `apple-amlr` non-commercial research license, imported as untrusted artifacts via safe `pytorch_zip` checkpoint readers per D-002/D-009 without vendoring upstream code, and **ActionMeshV2** [`facebook/ActionMeshV2@d0f256c0`]: video-to-4D and `{video + .glb/.ply} → 4D` self-supervised 3D shape factorization [fixed identity + 128 sparse surface deformation nodes per frame] with DINOv2-L video encoder, TripoSG/TripoSplat first-frame initializers, learned decoupler/coupler, representation-agnostic motion diffusion model, and native isosurface/animated `.glb` & 4D `.ply` Gaussian export; `FAIR Noncommercial Research License` / `Apache-2.0` / `MIT`, implemented cleanly in Apache-2.0 components and imported as untrusted artifacts per D-002/D-009 without vendoring upstream code), dense vision prediction (SAM 2/3, Depth Anything V2, GroundingDINO, RT-DETR), image-to-SVG / OCR (**Unlimited-SVG** [`baidu/Unlimited-SVG@b6398465`, MIT]: `UnlimitedSVGForCausalLM` / `DeepseekOCRForCausalLM` declarative mapping, `DeepEncoder` SAM ViT-B 16× conv downsampler + CLIP-L-14 vision tower + `2D` tile tags + `2048×2048` alpha-on-white pad preprocessor over existing `DeepseekV2` non-MLA MoE decoder; also unlocks DeepSeek-OCR), music/SFX & stem separation (ACE-Step, Stable Audio, MusicGen, Demucs), V2V/ControlNet/LTX-2.5 audio+video/super-resolution (SeedVR2, ESRGAN, RIFE), real-time full-duplex speech-to-speech (Moshi, Qwen-Omni Talker, OpenAI Realtime), and multimodal embeddings & cross-encoder rerankers (`/v1/embeddings`, `/v1/rerank`).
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
- *(Moved to Pre-M4 on 2026-12-22: FITQ `Morrowmake/fitq` audit, native import, and decode kernels.)*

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
- [ ] **MCP management adapter (scoped admin extensions)** (D-042): extend
      M3.11's Streamable HTTP `/mcp` server (which enables media, introspection,
      and non-destructive lifecycle tools by default and exposes destructive
      tools automatically to admin-scoped keys) with full config/cluster admin
      mutations tied to M10's per-application permissions.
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
