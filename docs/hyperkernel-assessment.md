<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Hyperkernel assessment

On 2026-11-06 the owner asked whether anything in
[Hyperkernel](https://github.com/Hyperstitioncc/Hyperkernel)'s LLM kernels is
worth trying in llmpalooza. This page reviews commit
[`2220b7e`](https://github.com/Hyperstitioncc/Hyperkernel/tree/2220b7e337ab0b89726425dbf16a2868c90d74cb)
(2026-11-06, "hyperserve demos"). That is the repository's only commit; its
history is squashed.

Nothing was built or executed. The kernel bundles were decompressed and read
as data: their JSON metadata, the shipped SASS listings, and the ELF headers
and symbol strings of the cubins. File references are relative to that
commit. Hyperkernel publishes no speed numbers, so this page has none.

## Verdict

**Nothing can be taken as code, and no kernel here is shown to beat ours.**
- **No kernel sources.** The repository holds only compiled bundles and
  hyperserve, a Rust host that loads and drives them. The kernels come from
  a closed generator ("the Hyperkernel"). Its sources are not published.
- **Wrong hardware.** Every cubin targets `sm_103a` (B300) and is built
  around `tcgen05`, tensor memory (TMEM) and NVLink multicast. GB10
  (`sm_121`) has none of these, and `sm_86` lacks FP8/FP4 MMA altogether.
- **No benchmark results.** The repository ships a benchmark harness but no
  results.

Its value to llmpalooza is three things:
- a second, independent production DeepSeek V4.1 Flash implementation, read
  at the numerics level;
- an existence proof of fully device-side sampling and top-k logprobs for
  a 129,280-entry vocabulary (relevant to T6);
- a sharper statement of one G6 candidate. That candidate is our own
  inference: Hyperkernel's statically visible products do not contain it.

Two cheap experiments and one measurement follow. Neither experiment
depends on Hyperkernel's code.

## What it is

- **Product:** hyperserve 0.2.0 (`Cargo.toml`). About 12,600 lines of Rust in
  `src/`, the host side only: an OpenAI-compatible server, tokenizer and
  chat template, a prefix cache, lane scheduling, the checkpoint-to-bundle
  weight fill and the CUDA driver calls. It depends on cudarc 0.19.10 and
  needs CUDA 13.0 and driver R580 or newer.
- **Kernels:** `kernels/b300/<model>/`, about 95 MB of zstd-compressed bundles.
  Each bundle holds:
  - `entry.cubin`: one persistent, cooperative kernel, `mega_main`;
  - `loaderN.cubin`: load-time relayout kernels, for example `pt_codes` and
    `pt_codes4`, which pre-tile weight codes when the weights are loaded;
  - `entry.sass`: the disassembly listing;
  - `blobs.bin`: initial data;
  - `reference.json` and `rankN.json`: memory homes, ring message layouts,
    pool geometry and the per-rank tensor fill plan.
- **LLM scope:**
  - DeepSeek-V4.1-Flash only, at TP4 on four B300s, with about 203 GB of host
    RAM for the Engram tables.
  - One bundle per maximum concurrency: `c1`, `c2`, `c4`, `c5` and `c8`
    (`c6` and `c7` reuse `c5`), all at 1M context.
  - `qwen30b-train` is a training bundle for Qwen3-30B on eight GPUs.
- **Other bundles:** openpilot, Evo 2 7B, Matrix-Game 3.0, ACT, π₀-FAST and
  ESMFold. ESMFold is compiled once per protein length, and any other length
  is refused. None of these is an llmpalooza workload.
- **Maturity:**
  - The README calls it alpha.
  - The GitHub page showed 136 stars, 14 forks, no releases and no
    description on 2026-11-06.
  - Tests cover the host only (`tests/`).
  - Quality is checked by known-answer string prompts
    (`scripts/dsv41/known_answers.py`: "Paris", passkeys). That is not a
    quality gate in rule 11's sense.

### Kernel structure, from the c1 bundle

`reference.json` gives the launch shape:

```text
grid 148 (one CTA per SM), cluster 16, 384 threads, 232,448 B dynamic smem,
cooperative, multicast, params: arena, maps, replay, symmetric, progress
model: dsv41f, ranks 4, block 6 (one token plus five drafted), chunk 2048,
       vocab 129,280, context 1,048,576
point: "layers=dsv41 batches=1 context=1048576 drafter=true moe_image=single
        window_keep=2048 prefill_attention=rows"
pool:  page_rows 256, window 4,097, window_keep 2,048
```

- **Command rings.** The host drives the resident kernel through rings
  (`src/gpu/ring.rs`, `src/gpu/feed.rs`). It pushes messages such as
  `chunk` (prefill), `drafting` (decode with MTP) and `start`; the kernel
  writes replies and commits back.
- **No launches after start.** Nothing is launched per step: TP all-reduces
  go through symmetric memory and NVLink multicast inside the kernel.
- **Every weight resident.** Each memory home is `hbm`, so the bundle never
  pages.
- **Component names.** The symbol strings name the generator's building
  blocks: `DenseStream`, `DenseStage`, `DnPrefill`, `RouteCore`, `EgkvCore`,
  `SeamEngram`, `SpineCompress`, `SpineSampleOf`, `SpineNucleusOf`,
  `Markov<129280>` and others.

The c1 SASS has 377,300 instructions. Its tensor-core instructions:

| Opcode (c1) | Count | `tcgen05` kind |
| --- | --- | --- |
| `UTCHMMA` | 68, plus 48 `.WS` | `kind::f16` |
| `UTCQMMA` | 84 | `kind::mxf8f6f4`, block-scaled |
| `UTCOMMA` | 12 (30 in c8) | `kind::mxf4`, block-scaled |
| `HMMA.16816.F32[.BF16]` | 22 | warp-level, F32 accumulate |

## Numerics

The instruction descriptors were decoded from the immediates loaded into
each MMA's `idesc` register, using the PTX ISA's descriptor layout. 44 of
the 212 `tcgen05` MMA sites in c1 compute their descriptor at run time, so they
could not be decoded.

- **BF16/F16 products always accumulate in F32.** All 108 decodable
  `UTCHMMA` descriptors set D = F32, with A/B either BF16/BF16 or F16/F16.
  Shapes are M 64 or 128 and N 16 to 256. The F16 descriptor with A
  transposed is the probable P·V product. On `tcgen05`, F32 accumulation
  costs no throughput, so this says nothing about G4's cost question on
  GB10's `mma.sync` (see "Relevance to open follow-ups").
- **FP8 activations.** Every decodable `UTCQMMA` is E4M3 × E4M3 with UE8M0
  scales (MXFP8), M 128, and N 8, 16, 24 or 128. N tracks the token columns:
  N=8 for one lane's block of six, padded. So FP8-weight products also
  quantize their activations to FP8. The SASS holds 609 (c1) and 849 (c8)
  `F2FP.SATFINITE.E4M3.F32` conversions.
- **FP4 activations.** Every `UTCOMMA` is E2M1 × E2M1 with UE8M0 scales
  (MXFP4 × MXFP4, W4A4), with N 32, 128 or 192, beside 71 (c1) and 83 (c8)
  `F2FP.SATFINITE.E2M1.F32` conversions. Which operations use W4A4 is not
  recoverable from the SASS. Candidates are the routed experts or the
  indexer's scoring, which DeepSeek's design runs in FP4
  ([DeepInfer item 5](deepinfer-assessment.md#5-fp4-indexer-scoring)).
  No E4M3 × E2M1 mixed descriptor appears among the immediates. The 36
  computed `UTCQMMA` descriptors are undetermined.
- **KV cache.** The per-layer inputs `lN.window.cache`, `cache_scale` and
  `cache_rope`, plus `pooled.cache` and its scale, indicate a scaled
  (quantized) cache with a separate RoPE part. That is the layout of
  DeepSeek's own reference. ds4's defaults are similar
  ([model-support.md](model-support.md)).
- **Lossy shortcuts.** W4A4, FP8 activations and a quantized KV cache are
  all quality trades under D-108. Hyperkernel validates them only by
  known-answer prompts. Its choices are therefore not evidence that FP4
  activations are acceptable. G2's measurement against the own-weights
  truth is the evidence llmpalooza has, and it rejected W4A4 as a default
  (D-130).

## License and provenance

- **The repository is MIT** ("Copyright (c) 2026 The HyperKernels Authors").
  `THIRD_PARTY_NOTICES.md` states that no third-party source is vendored and
  that the bundles are binaries "HyperKernels compiled from its own
  sources".
- **The cubins show no upstream library.** There are no CUTLASS, CuTe,
  FlashInfer, GGML, DeepGEMM or FlashMLA symbols. The only toolchain strings
  are NVCC's (`Cuda compilation tools, release 13.0, V13.0.88`) and the
  CUDA `tcgen05` guardrail helpers.
- **What that does not prove.** Without sources, the absence of those
  symbols does not establish that no code was copied. Equally, nothing
  suggests it was.
- **Consequence for llmpalooza.**
  - Nothing is ported or vendored: there is no source to port, and the
    binaries cannot run on our targets.
  - Ideas taken from this page are independent reimplementations,
    Apache-2.0 alone under rule 12.
  - Reading the SASS for technique is study, not reuse.
  - If a future release publishes kernel sources, a port would carry
    `MIT AND Apache-2.0` with "Copyright (c) 2026 The HyperKernels Authors",
    and the source would need its own audit first.
- **The host's dependencies** come from crates.io under their own licenses.
  None is relevant: llmpalooza takes no Rust code.

## Comparison with llmpalooza

| Hyperkernel piece | llmpalooza today | Judgement |
| --- | --- | --- |
| One persistent megakernel per model and concurrency, host command rings, no per-step launches | One engine of shared components over our IR (D-107); captured graphs, request steps on the driver (D-106), programmatic dependent launch already in `src/kernels/ggml/launch.h` and the fused, vector and MoE kernels | Not adoptable. It is compiled per model, per batch width and, for ESMFold, per input length; fixes every address; keeps every weight in HBM; and dispatches nothing that could be swapped. It contradicts D-008 (on-demand experts), D-028/D-080 (swappable kernels under one contract), fast swaps and rule 11's "every model batches" |
| In-kernel TP4 all-reduce through NVLink multicast | M4's collective provider over the Sparks' network | Not applicable: two Sparks share no NVLink fabric |
| `tcgen05`/TMEM block-scaled MMAs (MXFP8, MXFP4) | `sm_120`-family `mma.sync` block-scaled paths: CUTLASS MXFP8 × MXFP8 (`mxfp8_cutlass.cu`), NVFP4 × NVFP4 grouped (`moe_cutlass.cu`), GGML MMQ | Does not exist on GB10. The formats coincide, the instructions do not |
| W4A4 MXFP4 products | Q8_1 activations by default for FP4 weights (G2, D-130); FP4 per alias | Already decided on measured quality; Hyperkernel offers no counter-evidence |
| F32 accumulation in every half-precision product | GGML's `mma_common` flash attention accumulates P·V in F16 (RE-068) | Agrees with G4's direction. The cost on GB10 is G4's measurement to make |
| Device sampling: temperature, top-p, top-k and a seeded key (`key_lo`/`key_hi`), with the top-16 (id, logprob) pairs plus the chosen token's own logprob written per row (33 floats, `rings.logprobs`) | Greedy decode picks tokens on the GPU; other sampling and likelihoods involve the host (T6) | A design point for T6. See experiment 2 |
| Load-time weight pre-tiling kernels (`pt_codes`, `pt_codes4`) | Platform relayouts at import, recorded as layouts (rule 11, D-108, D-113) | Not adopted: llmpalooza does this at import, never at load |
| MTP block of six; three draft layers (`d0`–`d2`, `draft.main_proj0..2`) | DSpark and MTP drafters, with speculation calibrated per pair | Nothing new at kernel level. Its fixed block of five drafted tokens is a compile-time constant, not a calibrated choice |
| Batching as a compile-time width (`c1`–`c8`), with the prefill budget pacing in `src/engine/pacing.rs` | Shared-skeleton batching, mixed waves | Nothing for J2 (Gemma 4 batching): it has no general mechanism |
| Prefix cache with LRU pages (`src/engine/cache.rs`) | Planned prefix store over state contracts (DeepInfer item 7, Flare item 4) | Covered |

## Experiments worth running

Ranked by expected value over effort. None comes from Hyperkernel code; the
first sharpens an existing G6 candidate, the second takes a design point for
T6. Expected benefits are hypotheses, not measurements.

### 1. MXFP8 activations into native mixed FP8 × FP4 MMA for FP4-weight products (G6)

- **Hypothesis.** G2's Q8_1 activations cost gpt-oss-120b GGUF 19.3% and
  18.0% of prefill at 8K and 32K. The cost comes from twice the activation
  bytes and from GGML's integer MMQ path: MXFP4 codes widened to INT8 in
  registers, plus a float scale epilogue per 32-value block.
  - **The proposed path.** Block-scaled MXFP8 (E4M3 values, UE8M0 scales
    per 32) activations into `sm_120`'s `mma.sync.kind::mxf8f6f4.block_scale`
    with E4M3 × E2M1 operands (`m16n8k32`). CUTLASS's
    `cute/arch/mma_sm120.hpp`, already in our prepared sources, has these
    atoms.
  - **What it saves.** The hardware applies both scales and reads the FP4
    weights unchanged, with no widening to INT8 and no scale epilogue.
    Activation bytes stay the same as Q8_1.
  - **What it does not save.** It runs at the FP8 MMA rate, not the FP4
    rate, so it cannot fully reach the W4A4 rate.
  - **Hyperkernel's part.** It contributes only the observation that a
    production DeepSeek V4 kernel feeds block-scaled E4M3 activations to
    its FP8 products. Its FP4-weight products, where visible, are W4A4.
- **Quality.** E4M3 with UE8M0 scales per 32 values is not the same
  arithmetic as Q8_1. E4M3 is relative-precision; Q8_1 is uniform INT8 with
  an F16 scale. It has to pass the own-weights truth gate that Q8_1 passed
  (gpt-oss at chunk 4,096: 0.207 against FP4's 0.388) and the llama.cpp
  depth gate. If it falls between Q8_1 and FP4, it is a per-alias mode
  (D-108), not a default.
- **Measurement that decides it.**
  - Model and shapes: gpt-oss-120b MXFP4 GGUF, prefill at 8K and 32K, chunk
    4,096, medians of 3.
  - Comparators: the current Q8_1 default and the FP4-activation opt-in.
    G6's done rule is within 10% of the FP4 rate.
  - Generality: the same comparison on DeepSeek V4 Flash 0731's two MXFP4
    expert-down layers and on one NVFP4 checkpoint, Qwen3.8 NVFP4 or Ornith
    NVFP4. NVFP4 needs E4M3 × E2M1 with UE4M3 scales per 16, which
    `kind::mxf8f6f4` does not take. Record NVFP4 separately: either a
    scale-conversion variant or the INT8/FP8 dequantize route of G6's
    candidate list.
  - Before any end-to-end run, a focused product A/B on the expert
    gate-up and down shapes.
- **Effort.** Medium.
  - The activation side reuses `mxfp8_quant.cuh`.
  - The product is either a mixed-element instance of the existing `sm_120`
    block-scaled CUTLASS collective (`mx_float8_t<float_e4m3_t>` ×
    `mx_float4_t<float_e2m1_t>`) or a GGML MMQ tile variant using the
    atom. Grouped experts need the `moe_cutlass.cu` structure.
  - The MXFP4 weight scale layout must match the atom. That is an import
    relayout by role and encoding (D-113), never a load-time one.
- **Lands in.** `src/kernels/ggml/` (a new product implementation selected
  by the plan per format and shape), the format layer's activation
  encodings, and the importer's layout for MXFP4 expert scales. It is
  format-generic across MXFP4 and, with the variant above, NVFP4. It fits
  the kernel contract as one more implementation of the quantized-product
  operation.

### 2. One device pass for sampling, logsumexp and gathered logprobs (T6)

- **Hypothesis.** Hyperkernel's ring replies show one design:
  - one device pass over the 129,280 logits does the temperature, top-k,
    top-p and keyed-random sampling;
  - the same pass yields the row's logsumexp, so the chosen token's
    logprob and the top-16 (id, logprob) pairs are written together into
    a 33-float record;
  - the host only formats (`src/api/logprobs.rs`).

  For llmpalooza this would replace host-side log-softmax and gathers on
  non-greedy and likelihood requests with one kernel and a K+1-pair copy.
  The benefit grows with batch width and vocabulary size. Its size is
  unmeasured.
- **Measurement that decides it.**
  - Workloads: Qwen3.8 (a larger vocabulary) and DeepSeek V4 Flash
    (129,280).
  - Requests: C1 and C8 decode with `temperature 0.7, top_p 0.95,
    logprobs 5`, plus the literal-completions target-likelihood route over
    a 4K prompt.
  - Signals: wall time per step and per request against the current path,
    by ordinary counters.
  - Correctness: logprobs equal an F32 log-softmax reference within F32
    reduction tolerance, and the sampled distribution matches the host
    sampler's on a fixed key (chi-square over many draws).
- **Effort.** Small to medium: a reduction kernel, one per-row record
  layout and the route's consumer.
- **Lands in.** The shared sampling component and the decode head, with
  nothing per model.

### 3. Measure F32 P·V accumulation on GB10 before choosing (G4, measurement only)

- **What Hyperkernel shows.** Its attention accumulates every
  half-precision product in F32. That is free on `tcgen05` and says nothing
  about `mma.sync` on GB10.
- **G4's measurement.** F32 `VKQ` accumulators in `mma_common`. Their
  cost is extra registers and accumulator tiles, not MMA rate on this part;
  the speed is to be measured, not assumed.
- **Shapes.** 8K, 32K and 131K prefill on gpt-oss and Gemma 4 31B, with the
  F16 kernel as comparator. Quality at 32K–262K against RE-068's direct
  evaluation.
- **Status.** Already G4's plan. This page adds only that an independent
  production implementation makes the same choice.

## Relevance to open follow-ups

| Follow-up | What Hyperkernel offers |
| --- | --- |
| G6 MXFP4 × Q8_1 MMQ prefill speed | Indirect: experiment 1. Its own W4A4 choice is not evidence on quality |
| G4 F16 P·V accumulation | Its half-precision products all accumulate in F32 (decoded descriptors). No information on GB10's cost |
| G5 F32 product cost | Nothing. Its float products (`DenseStream<…, OutF32>`) run BF16 inputs with F32 output on `tcgen05`; no TF32 or F32-input product is visible |
| J2 Gemma 4 batching | Nothing. It batches by compile-time width for one model |
| T6 device-side log-softmax and gather | Experiment 2: a working layout of one pass, sampled id, own logprob and top-16 pairs, at a vocabulary of 129,280 |

## Not adopted

| Item | Why |
| --- | --- |
| The megakernel model: one resident kernel per model, concurrency and input shape; fixed addresses; every weight in HBM | Contradicts on-demand experts and partial eviction (D-008), swappable kernels (D-028, D-080), shared components (D-107) and fast swaps; any change of batch width needs a new compile |
| Its cubins, as references or comparators | `sm_103a` only; they cannot load on GB10 or `sm_86`. As a comparator, it would need four B300s and 203 GB of host RAM |
| W4A4 MXFP4 and FP8 activations as defaults | Quality trades under D-108 and D-130. G2 measured W4A4 failing the own-weights truth gate. Hyperkernel validates only by known answers |
| Load-time pre-tiling kernels | Relayouts are import work in llmpalooza (rule 11) |
| In-kernel NVLink multicast all-reduce | No such fabric between two Sparks; M4's transport is explicit object transfer |
| The fixed MTP block of six | Speculation depth is calibrated per pair in llmpalooza |
| Studying its SASS further for kernel tricks | Without source, and on an architecture GB10 lacks, the cost is high and the yield speculative; the decoded numerics above are what transfers |

## Proposed plan items

Worded for [plan.md](plan.md), M3.5, beside G6 and T6. This page does not
edit the plan.

- [ ] **G6a Try MXFP8 activations into mixed FP8 × FP4 block-scaled MMA**
  (candidate for G6, from the [Hyperkernel assessment](hyperkernel-assessment.md#1-mxfp8-activations-into-native-mixed-fp8--fp4-mma-for-fp4-weight-products-g6)).
  Quantize FP4-weight products' activations to MXFP8 (E4M3, UE8M0 per 32),
  fused into the producer where possible. Feed `sm_120`'s
  `mma.sync.kind::mxf8f6f4.block_scale` E4M3 × E2M1 atom, with the MXFP4
  scale layout prepared at import.
  - First a product A/B on the expert gate-up and down shapes against the
    Q8_1 MMQ default.
  - Then gpt-oss-120b MXFP4 GGUF prefill at 8K and 32K (chunk 4,096,
    medians of 3) against Q8_1 and the FP4 opt-in, with the own-weights
    truth and llama.cpp depth gates.
  - The same on DeepSeek V4 Flash 0731's MXFP4 layers; record NVFP4's
    route separately.
  - **Adopt** as the default for FP4 weights if the gates pass and prefill
    beats Q8_1. **Offer** it per alias if it passes speed but its quality
    falls between Q8_1 and FP4. Otherwise record the rejection in
    optimization-inventory.md.
- [ ] **T6a One device pass for sampling and gathered logprobs** (design
  input to T6, from the [Hyperkernel assessment](hyperkernel-assessment.md#2-one-device-pass-for-sampling-logsumexp-and-gathered-logprobs-t6)).
  - The pass: one kernel per row computes the logsumexp and does the
    temperature, top-k and top-p and keyed sampling. It writes the sampled
    id, its logprob and the requested top-k pairs into one fixed record.
  - The host formats only.
  - Measure step and request time against the current path:
    - Qwen3.8 and DeepSeek V4 Flash at C1 and C8, with
      `temperature 0.7, top_p 0.95, logprobs 5`;
    - the literal route's target likelihoods over a 4K prompt.
  - Check logprobs against an F32 log-softmax and the sampled
    distribution against the host sampler's on a fixed key.

G4 needs no new item; it may cite this page as an independent
implementation that accumulates P·V in F32.
