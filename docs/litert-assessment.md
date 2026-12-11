<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# LiteRT / LiteRT-LM contribution assessment

On 2026-12-11 the owner asked whether llmpalooza has optimizations worth
contributing to [LiteRT](https://github.com/google-ai-edge/LiteRT) — used by
Antigravity to run open models locally — or whether LiteRT's architecture
leaves little room for llmpalooza's kinds of optimizations.

This assessment is based on public repository and documentation review on
2026-12-11 across the three Apache-2.0 repositories in that stack:
- [`google-ai-edge/LiteRT`](https://github.com/google-ai-edge/LiteRT): core
  on-device runtime (`CompiledModel`, `TensorBuffer`, hardware delegates);
- [`google-ai-edge/LiteRT-LM`](https://github.com/google-ai-edge/LiteRT-LM):
  LLM orchestration, `.litertlm` packaging, KV cache, session management,
  speculative decoding and executors;
- [`google-ai-edge/ml-drift`](https://github.com/google-ai-edge/ml-drift):
  cross-platform GPU shader engine (Unified Compute Language / runtime shader
  generation for WebGPU/Dawn, Metal, OpenCL and OpenGL ES).

Nothing was cloned, built or benchmarked. Reported timings and issue numbers
below are from upstream public issues and docs, not local measurements. Before
opening any PR, verify against upstream `main` and check each repository's
contribution guidelines.

## Summary

- **`LiteRT` core:** little room for llmpalooza's kernel or VMM work. It is a
  thin portable model/delegate layer over opaque `TensorBuffer` handles, not a
  native CUDA kernel or VMM runtime.
- **`LiteRT-LM`:** highest leverage. Several of llmpalooza's backend-agnostic
  systems and algorithmic wins directly address open bottlenecks in
  `LiteRT-LM` (slow session/KV switching, larger-than-RAM MoE execution,
  model-agnostic speculative drafting for coding/agentic workloads).
- **`ml-drift`:** moderate leverage. Our CUDA code does not port directly, but
  several decode-path fusions and copy-avoidance patterns can be expressed as
  portable shaders.

## Architecture and where llmpalooza does not fit

LiteRT targets cross-platform edge/client hardware (mobile, browser, desktop).
In Antigravity, `LiteRTAgentConfig` loads `.litertlm` checkpoints into an
in-process `litert_lm.Engine` backed by `LiteRTBackend.GPU` (Metal on Apple
Silicon, WebGPU/ML Drift or vendor TensorRT-RTX on Linux/Windows, OpenCL/Vulkan
on Android).

Three structural differences rule out direct transfer of llmpalooza's low-level
CUDA stack:

1. **No native CUDA / Tensor-Core kernel layer.** GPU execution goes through
   `ml-drift` shaders or vendor delegates (QNN, TensorRT-RTX). Our PTX /
   CUTLASS / GGML / EXL3 micro-kernels (Blackwell `mma_block_scaled`, MMQ/MMVQ
   occupancy tuning, PDL, CUDA graphs) do not apply directly.
2. **No explicit VMM.** `litert::TensorBuffer` wraps portable API buffers
   (`OpenClBuffer`, `WebGpuBuffer`, `Metal`, `Vulkan`, host memory) and does
   not separate virtual address reservation from physical backing mapping
   (`cuMemAddressReserve` / `cuMemMap`). Extent-level CUDA VMM paging and
   zero-copy host-VMM staging cannot drop straight into LiteRT core.
3. **Interactive single-user focus.** `LiteRT-LM` targets local client/agent
   sessions rather than high-concurrency server batching, so llmpalooza's
   multi-owner continuous batching (C4/C12) is largely outside its target
   workload.

## Actionable contribution candidates

### 1. Fast session switching and KV-cache lifecycle (`LiteRT-LM`) — highest leverage

- **Upstream gap:** `LiteRT-LM` pre-allocates static KV blocks sized to
  `max_num_tokens`. Switching, closing or resetting conversations (`Reset()`,
  `CloneContext`, `RestoreContext`) has triggered full KV resets or deep copies
  reported at ~430 ms on Metal up to ~1.46 s on mobile Adreno GPUs (upstream
  issues `#4407`, `#4933`). That directly impacts Antigravity's multi-turn and
  subagent workflows.
- **Llmpalooza techniques to port:**
  - Separate **identity, residency and release**: releasing a session changes
    eviction eligibility without clearing or copying backing
    ([architecture.md](architecture.md#fixed-points-from-decisions)).
  - Reuse an unchanged held slot/cohort without re-clearing the KV buffer.
  - Distinguish shared prompt prefixes from conversation continuations with
    independent bounded reuse and optional spill/restore to disk.
- **Why it fits:** Pure `ResourceManager` and KV-allocator logic in C++; does
  not require CUDA VMM.

### 2. On-demand MoE expert caching and streaming (`LiteRT-LM`)

- **Upstream gap:** Larger open MoE models (e.g., Qwen-MoE variants) exceed
  physical RAM on laptops and edge devices; SSD-backed expert streaming is an
  open feature request (`#4941`).
- **Llmpalooza techniques to port:**
  - Routing-authoritative, on-demand expert acquisition (never substituting or
    dropping a selected expert) paired with cost-per-byte / LRU eviction across
    a bounded resident pool.
  - Execution-ready packed weight extents in `.litertlm` (avoiding runtime
    repacking on page-in) with async prefetch separated from authoritative
    routing.
- **Why it fits:** The scheduler, residency table and prefetch/eviction policy
  work over standard host/GPU buffer pools without needing driver-API VMM.

### 3. Zero-weight history-copy speculative drafting (`LiteRT-LM`)

- **Upstream gap:** `LiteRT-LM` already supports GPU-colocated speculative
  decoding and verification for models with Multi-Token Prediction (MTP) heads
  (such as Gemma 4), but models without MTP heads get no speculative speedup.
- **Llmpalooza techniques to port:**
  - Generic **history-copy consensus drafting**
    ([optimization-inventory.md](optimization-inventory.md#L32-L34)): propose
    the common continuation of all same-length longest matches in prompt and
    generation history, avoiding ambiguous guesses while feeding the existing
    target verification path.
- **Why it fits:** Zero extra model weights, pure host/orchestrator logic, and
  especially strong on Antigravity's coding/agentic workloads where file
  contents, diffs and tool outputs repeat heavily.

### 4. Portable decode-path fusions and copy avoidance (`ml-drift`)

- **Upstream gap:** Decode on client GPUs is memory-bandwidth and
  dispatch-overhead bound; several of llmpalooza's measured wins are graph- or
  shader-level rather than CUDA-specific.
- **Llmpalooza patterns to port to ML Drift's UCL / shader generator:**
  - **Device-side greedy/argmax selection** returning a token ID instead of
    copying full vocabulary-sized logit rows back to host every decode step
    ([optimization-inventory.md](optimization-inventory.md#L65-L75)).
  - **Fused `RMSNorm + RoPE`, `RMSNorm + residual ADD`, and quantized
    `GeGLU`/`SwiGLU`** sharing activation preparation across paired gate/up
    projections.
  - **Bounded-read attention metadata** so unequal-length K/V views avoid
    materializing padded/concatenated K/V copies.
  - **Capability-driven tile/kernel selection** gated on queried device
    features and memory budgets rather than hardcoded GPU/SKU whitelists.

### 5. Completion-aware GPU buffer lifetime (`LiteRT` / `LiteRT-LM`)

- **Upstream gap:** Repeatedly creating and tearing down conversations on the
  OpenCL GPU delegate has leaked per-conversation GPU scratch/KV allocations
  until OOM (upstream issue `#2699`).
- **Llmpalooza techniques to port:** Explicit allocation cataloging and
  completion-aware retirement (fencing GPU work before freeing or recycling
  buffers; never treating a C++ destructor as proof GPU work finished).

## Next steps when picking up this work

1. Clone `google-ai-edge/LiteRT-LM` (and `google-ai-edge/ml-drift` if pursuing
   shader fusions) into a scratch directory outside this repo.
2. Inspect `LiteRT-LM`'s `ResourceManager`, KV-cache allocator, `Reset()` /
   `CloneContext` / `RestoreContext`, and speculative verification entry points
   at current `main`.
3. Pick one self-contained, measurable first PR — **history-copy consensus
   drafting** (smallest surface area, pure `LiteRT-LM`, easy to benchmark on
   coding prompts) or **avoiding redundant KV resets / copies on session reuse**
   (directly addresses open issues `#4407` / `#4933`).
4. Check upstream `CONTRIBUTING.md` and CLA requirements before submitting.
