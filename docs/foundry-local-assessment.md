<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Foundry Local assessment

On 2026-11-05 the owner asked two things about Microsoft's
[Foundry Local](https://github.com/microsoft/foundry-local). Should it
join llama.cpp, vLLM and the [other references](m4-references.md) as a
reference or comparator engine? And does anything in it deserve adopting?

This page is a source review of three repositories:
- Foundry Local at
  [`62ddc21`](https://github.com/microsoft/foundry-local/tree/62ddc21fdc1b72e1b5279f59f178fb4a014bf8cf)
  (2026-11-05);
- the two runtimes it pins in `sdk_v2/deps_versions.json`:
  [ONNX Runtime GenAI `v0.19.0`](https://github.com/microsoft/onnxruntime-genai/tree/d01b2441a72d4e3223415b9b08474c6e65fbc028)
  ("GenAI" below) and
  [ONNX Runtime `v1.31.0`](https://github.com/microsoft/onnxruntime/tree/402979ac1bef89dcd55add41eaa7277c407599eb)
  ("ORT"). Only ORT's CUDA contrib operators, its CMake files and its
  packaging pipelines were read.

Nothing was built, downloaded or run. Foundry and GenAI publish few speed
numbers, and those are measured on an H200. Any number below is labelled
with whoever reported it.

## What it is

Foundry Local is three layers. The project's own code is the thinnest of
them.

- **Foundry Local SDK** (`sdk_v2/cpp/`, about 64K lines of C++17 under a
  C ABI, MIT). It handles:
  - the catalog (Azure-hosted, with a local registration index);
  - downloads;
  - detection and download of execution providers (EPs);
  - model load and unload;
  - typed sessions (chat, embeddings, audio);
  - tool-call parsing;
  - an optional oatpp web service;
  - an optional shared host process that several applications join over
    IPC.

  The SDK loads models and does nothing else with them: `inferencing/`
  calls GenAI's `OgaEngine` or the classic `Generator`.
- **Foundry Local CLI** (`foundry`). It is binary-only, under Microsoft's
  proprietary terms (the second half of `LICENSE`: no redistribution, no
  reverse engineering).
- **GenAI** (MIT) does the model work:
  - **Engine** (`src/engine/`): paged KV, continuous batching, prefix
    caching and speculation (MTP, DFlash2, DSpark, LiLiCorr, n-gram);
  - **model builder** (`src/python/py/models/`): Python and torch export
    from checkpoints to ONNX;
  - a few CUDA kernels of its own: sampling, top-k, and an opt-in Qwen3.8
    data plane.
- **ORT** (MIT) executes the ONNX graphs. Its CUDA EP holds the real
  kernels (below).

**Model format.** Every model is an ONNX GenAI package: `genai_config.json`,
the ONNX graphs, `tokenizer.json` and `tokenizer_config.json`. Foundry's
catalog serves prebuilt packages; "BYOM" registers a local package. The
model builder makes packages from:
- HF safetensors;
- ModelOpt and compressed-tensors NVFP4 and FP8 (`loaders/modelopt.py`, `qwen3_8.py`);
- AWQ, GPTQ, Quark and Olive;
- GGUF, read by `loaders/gguf.py` straight from `GGUFReader` tensor data
  with no GGML dequantizer. So only unquantized (F32, F16 or BF16) GGUFs
  are usable. That is read from the code, not tried.

**Quantization.** In GGUF terms, everything is requantized at export:
- **Dense layers:** weight-only `MatMulNBits` at 2, 4 or 8 bits, from
  round-to-nearest or k-quant, with per-node mixed precision
  (`quantization/QUANTIZATION.md`). None of the methods uses calibration
  data.
- **MoE layers:** `QMoE` at int4/int8, plus native NVFP4 and FP8, and
  MXFP4 for gpt-oss.
- **KV:** optional INT8/INT4 per-channel quantization from a calibration
  file.

None of the GGML block types survives, and EXL3, MLX and the rest of
llmpalooza's format ladder have no counterpart.

**Execution providers.** CPU, CUDA, TensorRT-RTX, WebGPU, DirectML,
OpenVINO, QNN, AMDGPU and the WinML catalog. CUDA works like this
(`ep_detection/cuda_ep_bootstrapper.cc`, `cuda_ep_manifest.cc`):
- NVML must report compute capability 5.0 or higher.
- Foundry then downloads a hash-pinned zip from its CDN. It holds
  `libonnxruntime_providers_cuda.so` and `libonnxruntime-genai-cuda.so`;
  manifests exist for win-x64, win-arm64, linux-x64 and linux-arm64.
- The CUDA toolkit and cuDNN are user-installed prerequisites.
- Linux arm64 needs glibc 2.34 or later (`sdk_v2/cpp/README.md`); the
  Sparks' Ubuntu 24.04 meets that.

**GB10 (`sm_121`) and the workstation's `sm_86`:**
- ORT's CUDA-plugin packaging defaults to `…;120-real;121-real` on Linux
  aarch64 and `…;86-real;…;120-real` on x64
  (`tools/ci_build/github/azure-pipelines/stages/plugin-cuda-packaging-stage.yml`).
- Foundry's own zips are built outside this repository, and their
  architecture list was not checked.
- So "runs on a Spark" is plausible from the sources, and so is "runs on
  the workstation's GPU". Neither is verified.
- ORT's NVFP4×NVFP4 grouped MoE GEMM goes through CUTLASS's SM120
  block-scaled path (`llm/moe_gemm/moe_gemm_kernels_fp4_fp4.cu`). It is
  built only with `onnxruntime_USE_FP4_QMOE` and CUDA 12.8 or later.
  Whether that path runs on `sm_121`, and whether Foundry's zip includes
  it, is unknown.

**Workload.** Foundry is scoped to embedding in client applications: "a
single user accesses the model at a time … it isn't designed as a server
inference stack" (README FAQ). The catalog is curated; its contents live in
Azure and are not in the repository.

## How it serves

- **Routes** (`service/web_service.cc`, bound to `127.0.0.1` by default):
  - OpenAI: `/v1/chat/completions`, `/v1/responses` (with a server-side
    response store: list, get, delete, input items), `/v1/embeddings`,
    `/v1/audio/transcriptions`, `/v1/models`;
  - Foundry's own: `GET /models/load|unload|loaded/{name}`;
  - non-generative: `/catalogs/local/v1/rank` (CLM ranking) and
    `/catalogs/local/v1/systemone` (KEV decisions, `jaredpalmer/kev-4b` on
    Qwen3.5-4B-Base; GenAI `docs/NonGenerativeRuntime.md`).

  It has no literal `/v1/completions` and no Messages API.
- **Batching:**
  - **With `engine.dynamic_batching` in the package's config:**
    `OnnxChatEngine` drives one `OgaEngine` on a single owner thread. It is
    continuous batching with:
    - a paged KV pool;
    - a decode-first scheduler;
    - limits `max_batch_size` and `max_scheduled_tokens` (default 2,048).
  - **Otherwise:** the classic `Generator`.

  Concurrency is per package, not per runtime.
- **KV and state:**
  - A `ChatSession` is stateful and sends only new input on each turn
    (`sdk_v2/INFERENCING.md`).
  - Target KV and hybrid fixed state stay device-resident in a pool sized
    at load (`num_blocks` or automatic).
  - Retained prefix blocks share that pool and are reclaimed LRU under
    admission pressure.
  - Only DFlash drafter rings can tier to RAM or disk (see the
    [snapshot item](#4-a-tiered-snapshot-store-not-adopted-as-built)). No
    conversation state is spilled.
- **Model switching:**
  - Loads and unloads are explicit. Unload refuses while sessions hold
    the model.
  - No code evicts one model for another or budgets memory across models
    (a search of `model_load_manager.cc` and `model.cc` finds only
    explicit `Unload`). Several models may be loaded at once, and their
    sum is the user's problem.
  - The shared host lets several applications use one runtime. It admits
    up to 64 clients and 64 concurrent operations; excess calls are
    refused, not queued.
- **Privacy:**
  - Telemetry (1DS) is on by default in official packages
    (`docs/Privacy.md`). `ORT_DISABLE_TELEMETRY=1` or
    `DisableNonessentialTelemetry` turns off the non-essential part.
  - Prompts and outputs are stated not to be collected.

## Kernels and their licenses

All of these are in ORT's CUDA EP (`onnxruntime/contrib_ops/cuda/`):

| Kernel | Use | Provenance (file headers) |
| --- | --- | --- |
| `llm/fpA_intB_gemm`, `fpA_intB_gemv`, `moe_gemm` | Weight-only int2/4/8 GEMM and GEMV, grouped MoE GEMM (BF16/FP16 × int, FP8, FP4) | TensorRT-LLM ports, Apache-2.0 NVIDIA headers, over CUTLASS (BSD-3-Clause) |
| `bert/xqa` | Decode attention for GQA | NVIDIA, Apache-2.0 SPDX headers |
| `bert/flash_attention` | Prefill attention, sm80 instantiations | Tri Dao's FlashAttention 2, BSD-3-Clause |
| `llm/deep_gemm_matmul_sm90.cu`, `moe_gemm/deep_gemm_sm90.cu` | FP8 GEMM, SM90 only, named after DeepGEMM | Microsoft MIT header on the one read; DeepGEMM provenance not traced |
| `bert/group_query_attention*`, `paged_attention`, `sparse_paged_attention`, `lean_attention`, `quantization/matmul_{2,4,8}bits*`, `moe/qmoe_kernels.cu`, `llm/moe_gemm/moe_gemv_fp4.cu` | GQA glue and workspaces, paged attention, blockwise dequantize and GEMV, small-batch FP4 MoE GEMV | Microsoft, MIT |

GenAI's own CUDA code (MIT):
- sampling and top-k sorts (`src/ep/cuda/`);
- `src/qwen38_plane/qwen38_plane.cu`, a graph-capturable MTP(1) data plane
  for Qwen3.8 Flash. It does row prep, PLE (per-layer embedding) n-gram
  gather from a host-registered FP8 table, a deterministic argmax, and
  verify/commit epilogues. Its build option `ENABLE_QWEN38_PLANE` is off
  by default (`cmake/options.cmake`), so the packages probably lack it
  (not checked).

Nothing here is GB10-specific, and nothing shows these kernels are ahead
of llmpalooza's own. They are generic weight-only and attention kernels,
tuned on H200 and SM120 consumer parts. The TensorRT-LLM code among them
is available directly or through FlashInfer (licensing.md, "Mia's NVFP4
and MXFP8 path").

## Where it overlaps llmpalooza

| Concern | Foundry Local and GenAI | Llmpalooza |
| --- | --- | --- |
| Workload | One user per app, in-process; curated small models | One user switching among a library larger than memory (D-019) |
| Process | In-process SDK, or a shared host per configuration | One native runtime process per node (D-005) |
| Formats | ONNX packages from an export step; requantized | Prepared artifacts that keep the source encoding (D-108) |
| Several models | Explicit load and unload; no budget across models; no eviction | Node-wide catalog; partial eviction by restore cost (D-006, D-008) |
| State across turns | Stateful sessions; device-resident KV; LRU prefix blocks | Spill and restore of initialized state; seven-day retention; independent prefix entries (D-031) |
| Batching | Continuous batching per package; decode-first | Every model batches; aggregate completion (rule 11) |
| Kernels | ORT's, chosen by graph operator | Llmpalooza owns dispatch; several backends per operation (D-028) |
| Local-first | Loopback by default; telemetry on by default | Loopback and tailnet; nothing logged by default (D-014) |

The overlap is shallow. Foundry has the same local, privacy-minded
posture, but it has no memory-pressure policy and no larger-than-memory
library, and it does not swap models. Those are llmpalooza's core.

## As a reference or comparator

**Verdict: do not adopt Foundry Local as a reference or comparator.**

Reasons:
1. **It adds no engine of its own.** Every token comes from GenAI and ORT,
   so a Foundry comparison measures GenAI plus Foundry's overhead and
   telemetry. Its pinned EP zips and its Azure catalog are opaque
   binaries, and the CLI's terms forbid reverse engineering.
2. **Its formats rarely match ours.** It cannot run llmpalooza's GGUF,
   EXL3 or MLX artifacts, so any comparison runs a model requantized to
   another format. Under rule 11 that is a speed and memory comparison
   across quantizations, never a correctness oracle. The only cases that
   can match are native NVFP4/FP8 checkpoints and BF16.
3. **Its model coverage misses our flagships:**
   - **No target:** DeepSeek V4 Flash. ORT ships CSA operators but "not a
     complete DeepSeek V4 exporter" (`docs/model-specific-options.md`).
     Nemotron-H has no target either.
   - **Exportable:** Gemma 2, 3 and 4; Llama 3.2; Qwen2.5; Qwen3.5;
     Qwen3.8 (`Qwen4ExpForConditionalGeneration`, native NVFP4/FP8);
     gpt-oss. Muse Glimmer was not checked.
4. **It does not run on our hosts as shipped.** Nothing confirms that the
   GB10 runs any of it, and it is not meant to serve several clients.

**Secondary option, not proposed now: GenAI on its own.** It is MIT,
buildable from source with explicit `CMAKE_CUDA_ARCHITECTURES`, and runs
without Foundry. It could later become a Qwen3.8 Flash Next NVFP4
comparator on one Spark. That would need:
- a torch export environment, with export over ten minutes for that model
  (an estimate);
- a source build of ORT and GenAI for `sm_121`;
- a check of which quality trades its export applies. LiLiCorr's
  log-partition comes from the top-k (below), and KV quantization is
  optional.

vLLM (Mia's recipe), Flare and TensorFold already cover Qwen3.8 on the GB10, so this is
lower priority than every comparator already in the plan.

## Takeaways

Each item states how it lands in the shared engine (D-107). Nothing is
taken in GenAI's per-model form; `qwen38_plane` is an example of the form
not to copy.

### 1. Hybrid prefix checkpoints with a separate physical history

**Source:** GenAI `docs/paged_attention_engine.md` ("Prefix caching") and
`src/engine/prefix_cache.cpp`. They answer how a prefix cache stays exact
for hybrid models, whose state is paged KV plus recurrent or convolution
state:
- **When a match counts:** a paged-block match is usable only if the same
  prefix identity also owns an immutable checkpoint of every fixed-state
  tensor. Checkpoints are taken only at block-aligned boundaries that a
  prefill step has committed.
- **Logical and physical identity:**
  - logical identity checks the token content;
  - physical ancestry identifies the exact KV chain behind a checkpoint.
- **What a hit adopts:** the deepest boundary where both components
  survive. It never mixes blocks from two histories, and it never splices
  recomputed KV into another history.
- **Branches:** reclamation prefers intermediate checkpoints over separate
  deep endpoints, so two warm branches survive within a fixed budget.

**Lands in:** the prefix store over state contracts (D-031, D-055). This
matters for Qwen3.5, Qwen3.8 and Nemotron-H, whose state contracts carry
recurrent state. The minimal prefix reuse that M3.5 shipped copies a whole
turn checkpoint, so these rules matter only when M6's block sharing comes.

**Effort/benefit:** medium effort. High benefit for hybrid families once
blocks are shared, none before.

### 2. A transactional step with an invariant checker

**Source:** each GenAI Engine step runs plan → reserve paged and fixed
state → checkpoint request and sampler state → run → stage → commit. The
steps before publication roll back; publication itself is fail-stop: a
failure after partial publication marks the Engine permanently unhealthy
rather than exposing torn state. `engine_invariants.cpp` re-checks pool,
block-table and request accounting.

**Lands in:** llmpalooza's scheduler and speculation transactions, which
already have the same shape. The new part is a debug-build invariant pass
over the catalog's lease and occupancy accounting and the KV pool at each
step boundary, run in the existing sanitizer tier.

**Effort/benefit:** low effort. Moderate benefit: it catches accounting
drift that no output test sees.

### 3. DFlash2, LiLiCorr and DSpark: a second implementation to read

**What is open:** DSpark has been served since M3, and DFlash2 is being
qualified in slice P2b (against llama.cpp, not yet on main). LiLiCorr is
still refused ("math not implemented" in model-support.md); its earlier
component was removed because its formulas were not upstream's. GenAI's
code is therefore a read for LiLiCorr and a cross-check for DFlash2.

**What GenAI has:** an MIT implementation of all three block drafters:
- exporters `builders/dflash2.py`, `lilicorr.py`, `dspark.py` and
  `block_drafter.py`;
- runtime `src/dflash2_drafter.{h,cpp}`;
- docs `docs/LiLiCorrDrafter.md` and `SpeculativeDecodingArchitecture.md`.

**The contracts it spells out:**
- **Inputs:** the target taps (`aux_hidden_state_layers`; for Bolt-74B,
  layers 1, 18, 35, 51, 68, 85), the anchor row (`anchor_row_index`), and
  the drafter sharing the target's embedding and LM head.
- **Output:** a lattice of `top_k` candidates per step with
  `[top_k, top_k]` edge scores, walked by a greedy path search shared by
  DFlash2's selector, LiLiCorr's lattice head and DSpark's Markov bigram
  head.
- **Windowed drafters:** a windowed drafter's ring is rebuilt from
  recomputed target rows after a prefix hit.

**Lands in:** the drafter components and the speculation scheduler, the
DFlash2 and LiLiCorr row of the drafter families. Under rule 11, GenAI is
*another engine*, not truth. The golden values must still come from the
checkpoint authors' PyTorch code (SpecForge for DSpark and DFlash; NVIDIA's
release for LiLiCorr), run in the pinned reference containers. GenAI's
code shows which tensors and taps to read, which shortens the mapping
work. Where it differs from upstream, upstream wins.

**Effort/benefit:** reading costs little and probably saves time on the
mapping. The components themselves are a medium-to-large job, already
owed.

### 4. A tiered snapshot store (not adopted as built)

**Source:** GenAI's `snapshot_cache` gives drafter-ring snapshots one
Engine-owned policy:
- budgets per tier: VRAM, then RAM, then disk;
- leases protect a snapshot in use;
- on demotion, the copy to the lower tier is staged before the source is
  released;
- a failed disk write disables the disk tier and is logged as a warning.

**What to take:** two details for llmpalooza's spill path (D-055):
- the stage-before-release ordering on demotion;
- "disk failure disables further spill writes, keeps reads".

**What not to take:**
- The RAM tier is the same physical pool on a Spark (D-004).
- Its disk I/O and pinned allocation run synchronously on the engine loop
  and "can delay unrelated decoding requests". Llmpalooza's pager keeps
  waits off the scheduling lock (D-007).

**Effort/benefit:** low effort for the two details. Low benefit: the spill
path may already behave this way, and that should be checked first.

### 5. Tool-call recovery and a coding-agent gate

**Sources:**
- **Guided retry:** an invalid tool call not yet published gets at most
  one guided retry, with a bounded schema diagnostic and the remaining
  output budget. Text already streamed keeps its exact prefix, and when
  the retry is exhausted the response is an explicit error, never an
  empty success (`sdk_v2/cpp/README.md`, `toolcalling/`).
- **Coding-agent gate:** `test/manual/coding_agent_gate.py` drives the
  real GitHub Copilot CLI through a seeded repair. It passes only on an
  exact-byte `edit` with a terminal LF, a real failing tool, passing tests,
  and no invalid calls in the recorded SSE.

**What to take:**
- **The retry:** probably unnecessary, because llmpalooza forces calls
  with sampling masks and forced spans (tool-calls.md), which keep invalid
  calls from forming. Keep only the rule that exhaustion is an explicit
  error, if any unforced path remains.
- **The gate:** its pass conditions (exact bytes, a real tool error that
  is recovered from) are stricter than the
  [Flare](flare-assessment.md#5-tool-calls-and-the-messages-profile)
  Claude Code test and should be added to the client acceptance runs.
  Copilot CLI is also a candidate for M5's client profiles.

**Effort/benefit:** low effort. Moderate benefit for agent-client
confidence.

### 6. KEV on `/v1/systemone`

GenAI and Foundry serve a second decision model, `jaredpalmer/kev-4b`
(PEFT on Qwen3.5-4B-Base, a q/k decision head, temperature 2.406;
`builders/kev.py`). It uses the same route name that llmpalooza's Jev route
serves Clef on.

**Lands in:** the decision pipeline's model list (M3.5, after Clef-Omni).
Two checks come first:
- that KEV's request schema is Jev's (GenAI documents `state` and
  `questions` with typed questions);
- that its upstream PyTorch is available as the truth.

**Effort/benefit:** low to medium effort, if the decision components
generalize. Small benefit: one more decision model.

### 7. Kernel leads (M9, measure first)

- **Small-batch FP4 MoE GEMV:** `moe_gemv_fp4.cu` (Microsoft, MIT) is a
  small-batch NVFP4 MoE GEMV. Compare it with llmpalooza's decode MoE path
  for Qwen3.8 NVFP4 at C1 and C4 before reading further.
- **`fpA_intB` and XQA:** both are TensorRT-LLM code, available upstream
  or through FlashInfer. Nothing Foundry-specific.
- **Log-partition from top-k:** a numerical point from
  `docs/LiLiCorrDrafter.md`. GenAI derives LiLiCorr's log-partition from
  the sorted top-k, because cuDNN's `ReduceLogSumExp` is about 100× slower
  (GenAI-reported, H200). That is an approximation of the full-vocabulary
  log-softmax.
  - Llmpalooza owns its reductions and has no reason to inherit it.
  - Any comparison against GenAI's LiLiCorr must state it.

**Effort/benefit:** low effort to screen; the benefit is unknown until it
is measured.

## Not adopted

| Item | Why |
| --- | --- |
| Foundry Local as a reference or comparator | It wraps GenAI and ORT; its binaries and catalog are opaque; the CLI is proprietary; no flagship coverage; GB10 support unverified |
| ONNX as an artifact format, the Python model builder, export-time requantization | D-009 and D-108: prepared artifacts keep the source encoding, and the importer is native with no interpreter |
| ORT as a backend | Dispatch inside a third-party runtime breaks D-028. Its kernels that are worth having are TensorRT-LLM's, reachable directly |
| Per-model data planes (`qwen38_plane`), per-model exporters | D-107: shared components, never one model's code |
| Explicit load and unload with no budget across models | Llmpalooza's node-wide catalog and reclaim by restore cost do more |
| The RAM snapshot tier and synchronous spill on the engine loop | One physical pool on Spark; never wait under the scheduling lock (D-004, D-007) |
| A 30 s capacity watchdog; refusing operations above 64 | D-102: limits come only from real resources |
| Telemetry on by default | D-014: local-first, nothing collected by default |
| Download-and-register EP bundles | Toolchains and runtimes are declared and pinned at build time (D-012) |

## License notes

- **Foundry Local SDK** (`sdk_v2/`, `sdk/`): MIT, copyright Microsoft.
  Usable in the core (D-091). A port keeps `MIT AND Apache-2.0` and the
  upstream copyright line (rule 12). Nothing is proposed for porting.
- **Foundry Local CLI:** Microsoft's proprietary license terms (`LICENSE`,
  second section). They forbid redistribution and reverse engineering, and
  they say models are governed by their own licenses. Do not bundle it,
  vendor it or study its binaries. Running it as an external tool on a
  workstation would be allowed but is not proposed.
- **GenAI and ORT:** MIT, copyright Microsoft. Their vendored kernels keep
  their own terms:
  - TensorRT-LLM and NVIDIA files: Apache-2.0;
  - FlashAttention 2 and CUTLASS: BSD-3-Clause;
  - the SM90 DeepGEMM-named files carry Microsoft MIT headers; their
    upstream provenance was not traced (SM90 only, irrelevant to our
    hosts).

  All are permissive, so the core may use them (D-091), with each file's
  notice recorded. Reading for technique (items 1 to 5) copies no code. An
  implementation written after reading is Apache-2.0 alone unless it ports
  code.
- **Catalog models:** each carries its own license (Foundry `LICENSE` §3).
  It is recorded for information only (D-087).
- **Prebuilt EP zips:** Microsoft binaries from a CDN, bundling
  third-party code under `ThirdPartyNotices`. Not inspected and not
  proposed for use.

## Proposed plan items

Worded for docs/plan.md; plan.md itself is not edited here.

- **M3.5, drafter families (LiLiCorr; DFlash2 as a cross-check):**
  > Before writing the drafter mappings, read ONNX Runtime GenAI v0.19.0's
  > block-drafter exporters (`builders/{dflash2,lilicorr,dspark,block_drafter}.py`)
  > and `src/dflash2_drafter.cpp` (MIT) for the tap layers, anchor row,
  > shared embedding and LM head, and lattice walk. Goldens still come from
  > the checkpoint authors' PyTorch in the pinned reference containers;
  > GenAI is a second implementation, not truth, and its top-k
  > log-partition is an approximation to state wherever it is compared
  > ([assessment](foundry-local-assessment.md#3-dflash2-lilicorr-and-dspark-a-second-implementation-to-read)).
- **M3.5, quality tripwires or sanitizer tier:**
  > A debug-build invariant pass at each scheduler step boundary: catalog
  > lease and occupancy accounting and KV pool and block-table
  > consistency, run in the sanitizer tier
  > ([assessment](foundry-local-assessment.md#2-a-transactional-step-with-an-invariant-checker)).
- **M3.5, tool calls and client acceptance; M5, client profiles:**
  > Add the stricter coding-agent pass conditions (exact-byte edit with
  > terminal LF, a real failing tool recovered from, no invalid calls in
  > the recorded stream) to the Claude Code acceptance run, and list
  > GitHub Copilot CLI as an M5 client-profile candidate
  > ([assessment](foundry-local-assessment.md#5-tool-call-recovery-and-a-coding-agent-gate)).
- **M3.5, decision models (after Clef-Omni), measure first:**
  > Check whether `jaredpalmer/kev-4b`'s request schema is Jev's and
  > whether upstream PyTorch is available as its truth. If both hold, add
  > KEV to the decision pipeline's models
  > ([assessment](foundry-local-assessment.md#6-kev-on-v1systemone)).
- **M6, block sharing:**
  > For hybrid state contracts, a shared block is adoptable only with an
  > immutable checkpoint of every fixed-state tensor at the same
  > block-aligned, committed boundary. Keep logical identity (tokens)
  > separate from physical ancestry (the KV chain), never mix histories,
  > and prefer reclaiming intermediate checkpoints over separate deep
  > endpoints
  > ([assessment](foundry-local-assessment.md#1-hybrid-prefix-checkpoints-with-a-separate-physical-history)).
- **M9, kernel leads:**
  > Screen ORT's `moe_gemv_fp4.cu` (MIT) against the Qwen3.8 NVFP4 decode
  > MoE path at C1 and C4 before any port
  > ([assessment](foundry-local-assessment.md#7-kernel-leads-m9-measure-first)).

No comparator item is proposed. If one is wanted later, it is GenAI from
source on one Spark for Qwen3.8 Flash Next NVFP4, behind the existing
comparators.
