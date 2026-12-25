<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Engine components

The design M3.6 builds: one engine assembled from shared components, which
runs any model the importer can describe, in any weight format the format
layer can decode, on any backend that implements the operations (D-107 to
D-110). It replaces the per-family runners, graph builders, bindings and
serving adapters that M3 and M3.5 grew one model at a time. The owner set
its direction on 2026-10-08; this document is the contract the M3.6 tasks
in [plan.md](plan.md) build against, and [engine.md](engine.md) describes
the code as it lands.

## Why

M3's cleanup ([portability.md](portability.md#the-runners-shared-skeleton))
shared the *mechanisms*: paging, live-state regions and spill files, plan
caches, graph capture, runner resources. Each family still writes its own
*orchestration*, graph and binding. Measured on 2026-10-08 (`main` at
`cc70d69`):

- About 35.5k lines are family-specific (`src/engine/*_runner`, `*_plan`,
  `src/model/<family>`, `src/kernels/ggml/*_graph`), against about 8.3k of
  shared skeleton. `runtime/serving.cc` adds one serving class per family
  (about 2.8k lines), chosen by an architecture-string `if` chain.
- Gemma2's and Gemma3's runner, plan and serving class differ by about 100,
  19 and 32 lines after their names are normalized. The copies have drifted: only
  Gemma2 refuses a selection that drops a peer with a pending restore and
  refreshes closures inside `Restore`; only Gemma3's graph bounds the packed
  mask at 131,072 cells, and only Gemma2's marks row padding readable.
- Slot-lifecycle methods are 80–99% similar across families (`Restore`
  0.99 and `PrepareRestore` 0.96 between Gemma3 and Gemma4; `SplitForSpill`
  0.95, `CheckPlaces` 0.94 and `RecoverInPlace` 0.88 between Qwen3.8 and
  DeepSeek), with no common interface: every runner is its own
  `final : PagedModel` exposing the same twenty-odd verbs.
- One concept is implemented several times: hyper-connections twice
  (`llmp.hc.mix` for Qwen3.8, `llmp.dsv4.hc_mix` for DeepSeek), MoE
  three ways.
- Formats are woven into families: Gemma2's graph carries its Q8_0 paths,
  Qwen3.8's binding its own `Qwen38Mxfp8` (codes, scales, BF16, matrix).
- Each runner admits one checkpoint by profile equality (`Gemma3_4BQat()`),
  so another size of a known architecture is a code change.
- The importers are per-checkpoint Python scripts under `docs/experiments/`
  that apply family-specific folds.

The 2026-10-07 transfer rule made every optimization a per-family port; the
open transfer item held 128 open cells across 47 techniques, and 114 of
those cells belonged to 33 techniques each open for two to eight recipients. The rule existed because duplicate
implementations kept missing work already done elsewhere. The fix is to
have no duplicates: an optimization is written once, in the component,
pattern or lifecycle it belongs to, and every model that uses that piece
has it.

## Goals

The owner's requirements (2026-10-08):

- **Optimize once, benefit everywhere.** Every mechanism, kernel, fusion
  and format exists once. A model is a description, not code.
- **Every family, every quant, every container format, within reason.**
  Adding a model of a known shape is a mapping entry; a new shape is a new
  component; a new format is a decoder and a layout; a new container is a
  reader.
- **All pipelines share the building blocks**: decoder LLMs, drafters,
  vision and audio encoders, image diffusion and VAEs, embeddings and
  rerankers, decision models and, later, speech synthesis.
- **Speed and quality, not bit-exactness with today's code.** During the
  migration no family may get more than 1% slower than its current
  implementation, and should be at least as fast; quality must be equal or
  better ([migration](#migration-and-its-gate)). New models later must be
  within 1–2% of the best competing engine, and faster where possible.
- **Reuse, simplicity and resource cost also count** (owner, 2026-10-12).
  At equal quality and speed, prefer a simpler shared implementation. A
  measured reduction in CPU work or memory traffic can justify adoption
  even when another bottleneck hides the end-to-end benefit; retain the
  migration gates and distinguish resource savings from observed speedups.
- **Weights stay compressed.** Resident weights never grow beyond their
  source encoding; when hardware lacks a format, execution gets slower,
  not bigger ([formats](#weight-and-state-formats)).
- **Sharding of any shape**: tensor, pipeline and expert parallelism, any
  split count, mixed, chosen to minimize cross-device traffic.
- **Every platform eventually**: NVIDIA (GB10, then discrete), Apple, Intel,
  AMD; Linux, macOS, Windows. The core names no vendor and no kernel
  library.

## Layers

| Layer | Owns | Replaces |
| --- | --- | --- |
| Importer (native C++) | Container readers, format recognition, the architecture mappings, folds, the prepared artifact with its model spec | Per-checkpoint Python importers |
| Artifact | Encodings and layouts of every tensor, dependency groups, the model spec, per-target layout variants | v0's library-named representation families |
| Component catalog | Each component's graph fragment, weight roles, state contract, batching capability and partitioning options | Per-family profiles, bindings and graph builders |
| Graph IR and planner | One model graph from the spec; fusion patterns; implementation selection; activation placement; partitioning; capture keys | GGML-graph planning, per-family plan files |
| Execution | One runner over the skeleton: slot and state lifecycle, wave composition, prefill orchestration, decoding-mode orchestration, graph runs | Per-family runners and wave planners |
| Serving | One adapter per pipeline kind (LLM, image, embedding, speech, decision) | One serving class per family |

The resource core (catalog, memory, scheduler, artifact reader, tokenizer,
chat) is unchanged and still names no architecture (D-068).

## The graph IR

Llmpalooza's own IR (D-107), modelled on GGML's graph and taking the best of
the other engines; GGML becomes one source of kernel implementations, not
the graph runtime.

- **Nodes** are operations from one versioned op set: products (dense,
  vector, grouped/indexed), attention (with variant parameters), norms,
  rotations, elementwise and reductions, routing, recurrences, convolutions,
  gathers and scatters, cache stores, sampling, collectives. An op set
  change is a reviewed change, like an artifact schema.
- **Tensors** carry shape, strides and views, a role (weight, state,
  activation, input, output), and for weights and state an
  [encoding and layout](#weight-and-state-formats). No vendor or library
  type appears in the IR.
- **Construction** comes from the model spec: the planner walks the spec's
  layer list and asks each component to emit its fragment for the step's
  shape (rows per request, past length, phase kind). Families have no graph
  code.
- **Fusion is a rewrite**: patterns match subgraphs (norm then rotation,
  residual add then next norm, gate/up/GLU, attention with its masks and
  cache stores, routed experts with their reduction) and replace them with
  a fused node when an implementation exists for the matched encodings,
  shapes and device. Matching is by dataflow, not by component, so a
  component boundary does not itself block a pattern (a match still needs
  its intermediates unread outside it). A
  pattern that does not match leaves the primitive graph, which is always
  correct (the registry's primitive-fallback rule, portability.md).
- **Selection** stays D-053's: per op, encoding and layout, shape range,
  device capability and build profile, by correctness then measured speed,
  bound into the admitted plan and visible in diagnostics.
- **Lowering** binds each node to its implementation and the planner's
  activation placement, then records it as a launch sequence the device
  runtime can capture and replay (`RecordedWork`; CUDA graphs today, the
  launch-by-launch fallback elsewhere).
- **Not a tensor compiler** (vision.md's non-goal): the IR selects among
  explicit, compiled implementations and generates no kernels.
- **Plan keys** are the spec's digest, the step shape and the selected
  patterns, so capture-ahead, plan caches and `PlanAccount` work unchanged
  for every model.

Which GGML pieces to adopt as the IR's starting point, and which ideas to
take from MLX, vLLM/FlashInfer, SGLang, ExLlamaV3 and TensorRT-LLM, is
[surveyed below](#survey-of-other-engines).

**As built** (`src/ir`, `kernels/reference/exec.h`). Op set v1's
semantics are written in `ir/op.h`: GGML's at the pin wherever GGML has
the op (shapes, broadcasting, `nb` strides and views), and the cited model
definitions for the composites. A node has up to eleven sources (ten before F4a) and four
outputs (routing's ids and weights, the gated delta rule's attention and
state); a store's output is a view of its cache, and node
order is execution order. Shape rules are one function the builder makes
outputs from and the verifier checks recorded outputs against; the
verifier also holds GGML's int32 extents and strides (RE-037). The digest
names leaves by what they bind and excludes names, so declaration order and
names do not change a plan key; node order does. Every fused kind (but
`grouped_stores`, a batch key, below) and composite op has a primitive
decomposition (`ir/decompose.h`, `Expand`),
and the reference executor runs every op over host buffers in their
formats, fused kinds through their decompositions, collectives over
simulated devices. Where GGML's kernels differ from the definition (a
fully masked row is 0, not NaN; top-k and argsort order among ties),
`op.h` says so, and a port's comparison allows for it.

Exact selection has separate primitives (G4b2b2a): `VisibleTopK` reads
F32 scores and an I32 visible-prefix count per row, clamps the count, ranks
numeric values above NaNs with lower-cell ties, and returns ascending
selected IDs followed by -1 padding. `SelectedMask` copies raw F16 mask
bits, fills padding and compressed cells with literal -Inf, and sets each
valid selected compressed cell to +0. Duplicate IDs are idempotent; every
other integer is ignored. These definitions cover all input bit patterns
without changing ordinary `IndexScore` or `TopK`. Their scalar executors
are independent sorting and mask construction; the native selection shares
the existing radix routine, and the native mask uses a duplicate-safe
membership bitset with one writer per output half. The standalone forms
do not establish a score recipe, a Lid fusion or a new component version.

`RoundedIndexScore` is a separate mathematical composite: explicit half-query
rounding, head-weighted ReLU dots (a NaN dot becomes zero), and literal -Inf
outside an I32 visible prefix. Its independent scalar uses wider sums. The
portable graph funds both F32→F16→F32 query conversions, ordinary products,
head weighting/reduction and `PrefixOverwrite`. That exact primitive copies
visible F32 representations and writes literal fill bits outside the prefix,
including for NaN/Inf inputs. Per-node F32 intermediate rounding can differ
from the direct wider formula; exact selection consumes whichever scores its
numerical implementation produced. The optional native score implementation
uses the existing Lid score kernel and its original group, row-block and key-tile
choices. A paid full-output literal -Inf fill precedes its visible score writes;
all declared key rows remain in the read closure even when the visible count is
zero. The native recipe retains half query conversion, the device MMA reduction,
and the compiled head reduction/FMA order. Its D-053 numerical relation to the
wider scalar and ordinary products does not promise identical near-cutoff CPU
selection; native standalone/fused equivalence is checked against a retained
original producer. No whole-indexer fusion is registered. `IndexScore`, `TopK` and default
mapping policies retain their definitions; the opt-in component consumer below
uses the separately declared rounded recipe.

Native score admission uses optional operand strides, root-relative offsets and
explicit root-allocation alignment guarantees. `GraphRootAlignments` owns those
facts, the canonical graph digest and an exact numeric-root-to-semantic-binding
seal: canonical digest alone deliberately ignores leaf declaration order.
That exact-graph helper remains conservative across rewrites. The planner now
forwards external leaf facts through authenticated per-pass tensor maps and
semantic bindings, including pattern rounds and repeated decomposition. Equal
shapes or canonical digests alone cannot lend an old root ID another allocation's
promise. Hypothetical descriptors and absent facts remain unknown.

The provider separately declares physical reservation-base alignment (unknown by
default), as distinct from backing/offset granularity. Component execution passes
the activation reservation's guarantee and exact state-root guarantees derived
from the owned or borrowed region and item offset. Independently placed roots
and actual staged inputs get the arena/placement guarantee; contained outputs
stay unknown without a checked inner-offset contract. Commit-row inputs bind to
saved buffers and do not inherit the arena promise, even while their legacy
placement reservation remains. Final placement and actual binding recheck these
promises; residency and full operand coverage remain independent requirements.
The default-off `rounded_indexer` policy now lets the bounded target component
emit `RoundedIndexScore` → `VisibleTopK` → `SelectedMask`. Its one full mask
preserves the raw window bits and adds only the compressed IDs actually selected
from this candidate's scores, in the same raw/compressed order as the key bank.
`ComponentStepSource` requires the real owned backend, prepared readiness and a
complete single-target numerical domain before emission; actual mode/shape and
cached-use checks enforce one owner, ordinary phases, at most eight rows and
context 4–4096. The policy participates in existing source/plan/state identity.
Default component emission remains unchanged.

The [bounded consumer evidence](experiments/m36-dsv4-rounded-consumer/README.md)
separates real component/source admission host controls from a small declared
backend GPU corridor with changed-input capture replay. A bounded synthetic
mapped attention prefix also passes actual `ComponentStepSource` construction,
its literal owned lower callback, eager execution and retained replay: 320 finite
output values and 376832 initialized state bytes match same-implementation
results. Full model admission, full-mask fusion and family quality, state and
speed qualification remain open.

`StepContext::VisibleCells` declares an ordinary staged I32 input for each
owner's completed positions-basis blocks. Counts use the owner's past and
local row, block ratio, scored width and explicit real-cell capacity;
the latter excludes padding and dummy storage from `CellKey.capacity`.
Only zero-based, non-ring, non-frozen positions blocks are accepted.
The runner refreshes these bytes on every execution, including graph
replay; visibility does not reduce the state backing required by readers.

Op-set changes after the first review (2026-10-09; still version 1, as
nothing has been released): products (`kMatMul`, `kMatMulId`) carry
`ProductParams`, the accumulation (`kDefault`, or `kF32`: GGML's
`ggml_prec_set_acc`) and a hint (`kHadamard`: GGML's
`GGML_HINT_SRC0_IS_HADAMARD`, a square matrix only); attention's
parameters add the same accumulation, `n_kv_max` (a promise on the finite
cells of every mask row, which needs the mask) and `sparse_any` (which
needs `n_kv_max`). These are hashed, so a lowering reproduces production's
graphs node for node, and the reference executor ignores them. A RoPE
angle is defined as GGML's CUDA kernel forms it, each step rounded to F32
(`theta_scale`, its power, the position times it, the frequency factor,
the YaRN mix and magnitude); only the rotation by that angle is exact, and
a port allows for the device's fast-math `powf`, `sinf`, `cosf` and FMA
contraction (a test pins the F32 angles near position 2^20, where they are
0.004 to 0.1 radians from the exact ones). `fused.mul_mat_glu` takes
(gate weight, up weight, input), as GGML's `ggml_glu_split(gate, up)` over
its two products and the decode declarations do, and
`fused.prepared_products` takes its weights first too (w0, …, input). `fused.moe_combine`'s
shared-expert gate is optional (DeepSeek V4's shared expert has none).
`kExpertReduce`'s scale may be one already gathered per slot [1, U, T]
(slice G2b: llama.cpp gathers the experts' scales with get_rows before
its products, and GGML's fused Gemma reduce reads them so), the ids then
only naming each slot's expert for expert parallelism (which masks such a
scale with its device's experts gathered by the ids); a scale per expert
[E] still needs the ids. The decompositions of `kRoute` and
`kExpertReduce` are llama.cpp's `build_moe_ffn` sequences in its order
(the probabilities' rows before the sort; every slot's view before the
ordered adds onto the first, without a copy), so a plan that runs them as
primitives launches today's GGML nodes.
A routing scale is the factor itself and above zero: a checkpoint's unset
0 is written 1. Every composite op now decomposes for every shape the
verifier admits: pooling over several matrices along dim 3, and the gated
delta rule where each q and k sequence serves several value sequences;
the latter stores each token's output at its own row of one buffer and
gathers them back (copying linear in the tokens), so any permutation from
its argsort serves as the rows. `fused.owner_attention` (amended with the
planner, 2026-10-09) lays its owners on dim 3: queries [D, R, H, owners],
a mask matrix an owner [C, >= R, 1, owners] read through its first C_o
cells and R rows, and the result [Dv, H, R, owners]. Its first form put
the owners' rows one after another on dim 1, with mask rows at o · R;
but each owner's mask (the framework's `kMaskBuild`, or GGML's producer)
pads its rows to 32 on its own, which that layout cannot hold without a
copy of every mask a layer, and GGML's owner carriers (`fattn_owner.h`:
Q [D, 1, heads, N], masks [cells, 32, 1, N]) and the builders' joined
masks (padded to a common width and concatenated on dim 3) are this
layout already, so the lowering binds views and copies nothing. Its
parameters gained the node's cohort and offset (slice G1b, 2026-10-09; a
reviewed op-set change, still version 1): a step joining more than four
owners runs as several nodes of up to four (GGML's four-root carriers),
each naming every joined owner (the cohort, up to 64) and its first
owner's place among them, which an implementation partitions its grid by
and the reference executor ignores; 0 and 0 is a lone node.
DeepSeek V4 (slice G4a, 2026-10-10; still version 1) adds a mask kind
and lets a hash route take its ids already looked up: `MaskKind::kAhead`
(cell c seen from position p where c > p or p − c < window, a window of
0 every earlier cell: DSpark's block drafter, whose rows see their whole
block and the window before it; GGML's `MaskPolicy::kBlock` producer),
beside `kBlock`, which keeps its meaning; and `kRoute` `kHash` without
tokens, its table then the rows' ids I32 [used, rows] (a token-hash side
input's), which decomposes to no lookup. The builder's mask validation
now requires a window for `kWindow`, a block for `kBlock`, and no
window for `kCausal` or `kBlock`.

**Media ops** (M3.5 slice I1, 2026-11-03; still version 1). The minimal
set the media pipelines need, chosen from the real graphs: llama.cpp's
`tools/mtmd` builders for Gemma 4 vision (`gemma4v.cpp`) and audio
(`gemma4a.cpp`), Whisper-style encoders (`whisper-enc.cpp`) and the
Qwen3-TTS codec decoder (`qwen3tts-gen.cpp`'s `code2wav`), Kokoro's
ISTFTNet decoder and LSTMs, and the LTX-2.5 VAE. Every op has its
definition in `ir/op.h` (PyTorch's, in GGML's axis order: time
innermost), a trait row, an FP64 reference in `kernels/reference/exec.cc`,
and a primitive decomposition or GGML lowering; each is held to upstream
PyTorch or Hugging Face transformers on the CPU and the GPU
(`tests/unit/ir_media_ops_test.cc`, `media_ops_gpu_test.cc`, over the
[golden](experiments/m35-media-ops/README.md) that
`tools/reference/media_ops_golden.py` writes in the registered hf
reference image, loaded through `tests/support/golden.h`; both as built
and fully decomposed).

| Op | Model need | Decomposition (primitive fallback) | GGML |
| --- | --- | --- | --- |
| `UnaryFn::kSin`, `kCos` | SnakeBeta `x + sin²(αx)/β` (codec, Kokoro; five primitive nodes: GGML's fused `snake.cu` exists only in its own graph fusion, which llmpalooza's dispatch does not run, so no `ggml.snake` implementation is wired yet), iSTFT phases, SineGen | none needed (primitive) | `ggml_sin`, `ggml_cos` in `ggml.unary` |
| `kPad` (`kConstant` value, `kReflect`; per-axis sides) | reflection pads (Kokoro), causal left pads (codec, Gemma 4 audio's `pad_ext`) | per axis: concatenations of fills, or of one-wide views in reflected order | `ggml.pad` (zeros, any axes), `ggml.pad_reflect_1d` (axis 0, packed source); other forms decompose |
| `kConv1d` (stride, padding, dilation, groups, bias) | the codec's dilated causal and depthwise convolutions, Kokoro's, Whisper's | the padded input's time rows per group, one product per tap over rows `stride` apart (GEMMs), summed | `llmp.conv1d.gemm` (own implicit GEMM: 64-channel × 128-position tiles, the group's channels × taps gathered into shared memory, F32 FMA, weights read in place) once a group has 16 inputs and 16 outputs, within the device's measured gate (`kConvGemmGates`, [DevThresh](experiments/m35-devthresh/README.md): on the GB10 fields to 896 at any tile count (was two tiles an SM, [P6a-1's timing](experiments/m35-p6a-qwen3-tts/README.md#speed-d-085-prereg-speed)); on sm_86 fields to 896, at most 384 outputs and at least 32 inputs a group; other devices keep the decomposition); `llmp.conv1d.direct` (a thread an output) where (IC/g)·K ≤ 224, the [measured crossover](experiments/m35-media-ops/README.md#the-direct-1-d-convolutions-gate-llmpconv1ddirect), or a group has under 16 outputs and F ≤ 896; otherwise (few tiles, wide channels) the decomposition's cuBLAS GEMMs |
| `kConvTranspose1d` (stride, padding, output padding, dilation, groups, bias) | codec upsampling (K = 2s), Kokoro's (depthwise, output padding 1) | per tap: a product, its rows spread `stride` apart and shifted by k·d, summed, the padding cropped | `llmp.conv_transpose_1d.gemm` (polyphase: one implicit GEMM an output phase over only the taps that reach it, K and stride ≤ 64) once a group has 16 inputs and 16 outputs; else `llmp.conv_transpose_1d` (own gather kernel, any group: depthwise ones, the iSTFT's overlap-add) |
| `FusedKind::kLstm` (one direction, optional h0 and c0) | Kokoro's bidirectional LSTMs | step by step: w_hh · h, the four gates, the cell, each h concatenated at its own t | `llmp.lstm` (own kernel: a block a sequence, a warp a gate row; H ≤ 2048) |

Not new ops, by the same reading:

- **iSTFT** (`ir/signal.h`): the inverse real DFT as one product with a
  windowed basis `[2F, n_fft]` over `concat(re, im)`, the overlap-add as a
  transposed convolution with an identity kernel (stride hop; padding
  n_fft/2 is torch.istft's centre crop) and a division by the window's
  envelope; `MakeIstftConstants` computes the constants. No FFT op: at
  Kokoro's n_fft 20 the basis product is 22 · 20 multiply-adds a frame
  (not measured against an FFT; one is owed only if a larger n_fft
  measures slow).
- **2-D vision RoPE.** Gemma 4's (HF `Gemma4VisionRotaryEmbedding` with
  `apply_multidimensional_rope`) is two `kRope` NEOX rotations of half the
  head each, x positions at offset 0 and y at offset D/2 (llama.cpp's
  `add_pos`); Qwen3-VL's (`Qwen3VLVisionRotaryEmbedding`) is
  `RopeMode::kVision` with sections D/4, D/4 over positions [h, w, 0, 0],
  which now lowers to GGML's `rope_multi` VISION mode (a head of exactly
  2 · dims, no offset). Both match HF on the golden; no new mode.
- **Norms.** With time innermost, InstanceNorm1d is `kLayerNorm` over
  ne[0]; GroupNorm is `kLayerNorm` of a `[T · C/G, G, N]` reshape, then the
  affine; AdaIN applies the style's scale and shift with `kMul` and
  `kAdd`. LeakyReLU is `relu(x) - a · relu(-x)`. Gemma 4's vision pooler
  (a k × k average pool) is two `kPool` means with permutes.
- **3-D convolutions** (LTX-2.5, MiniMax VAE) are not an op: a causal one
  with stride 1 in time is K_t `kConv2d` nodes over views of the frames
  (frames on ne[3]) and the kernel's tap planes, summed; the causal
  replicate pad is a `kConcat` of `kRepeat`ed first frames (the image
  VAE's first-frame form already reads the strided tap view). Unmeasured
  against GGML's `conv_3d`: the video pipeline slice measures it before a
  `kConv3d` is added.
- **Still open, for their slices:** Kokoro's SineGen needs a cumulative
  sum (no IR op yet) and linear interpolation.

**The planner, as built** (`src/planner`, 2026-10-09). `Plan(primitive
graph, registry, device facts, policy, options)` gives a `StepPlan`: the
rewritten graph, its steps (`Selected`: an implementation over one node
or a batch of consecutive ones, with the capability's group, which the
lowering resolves inside its module), the lanes' regions, the activation
placement, the rewrites applied and the maps from the primitive graph's
nodes and tensors (the step's inputs, weights and state keep their
primitive ids). It is deterministic. The steps:

- **Patterns** (`pattern.h`): one fixed table whose order is priority,
  each pattern applied over the whole graph before the next. A rewrite
  matches by dataflow (any component's nodes; every intermediate read
  once, by the match, and neither returned nor kept) and only where the
  registry has a candidate for its result on the device under the policy,
  and emits the replacement at the match's last node. The table:
  `rms_norm_mul_rope`, `rms_norm_mul_add`, `mul_mat_glu`, `glu_product`
  and `product_add` (XM4: `fused.glu_mul_mat`, a product of a private
  two-source GLU, `w · glu(gate, up)`, with its sole same-shape residual
  add when the implementation takes four sources, and `fused.mul_mat_add`
  for a product and its sole same-shape add in either order, F16 weights
  excepted; the block-FP8 GEMM computes the GLU inside its input
  quantization and adds the residual in its epilogue, bit-equal to the
  separate operations), `rope_store`,
  `rms_norm_mul`, `owner_attention` (below), `prepared_inputs` (two or
  more products of one F32 input share one Q8_1 `kPrepare`, each product
  reading it: the builders' shared Q8, kept as primitives in the
  builders' order rather than `fused.prepared_products`, which would
  move the products to one place;
  placement keeps the prepared input's source live with it, as GGML's
  prepared product reads both), `shared_fp8_inputs` (XM1, round 2:
  two or more block-FP8 W8A8 products of one F32 input whose first
  choice is the quantizing `fp8_gemm` share one `fused.prepare_fp8_rows`,
  the E4M3 codes and F32 group scales `fp8_gemm` wrote into its scratch,
  each read by a `fused.prepared_fp8_product`; bit-identical, so no
  numerical change is declared), `shared_fp4_inputs` (NV4P: the same
  matcher, `SharedRowsMatch<K>`, over declared-W4A4 NVFP4 products whose
  first choice is `fp4_gemm`: one `fused.prepare_fp4_rows` writes the FP4
  codes and scale atoms, each product's `fused.prepared_fp4_product` reads
  them; bit-identical) and the batch `grouped_stores`
  (consecutive independent cache stores under one implementation of the
  `fused.grouped_stores` key whose capability declares a `batch`, up to
  16 as `set_rows_group.h` and `llmp.set_rows.grouped_quant` take; the
  stores stay nodes). That key is now a batch key only (amended
  2026-10-09): its first form, a fused node of two or three stores, held
  none of GGML's groups and had no user, so it was dropped; the builder
  and verifier refuse such a node, it has no decomposition, and a
  capability of it describes one member store (GGML's quantizing group
  declares `batch` 16). A rewrite is refused where emitting it at its
  last node's place would move a read past a store into the same bytes
  (a cache, or an activation a store targets); every pass that orders
  reads against writes takes a node's write set from one definition,
  `ir::ForEachWrittenSource` (a cache store's cache and each fused kind's
  `AliasedSource`). A match whose emission the builder refuses is
  dropped and its round applied again without it, so its nodes stay
  primitive and the step still plans (`StepPlan::dropped_rewrites`
  reports it); only an error no match made fails the plan. Matchers find
  typed step inputs by their `ir::InputParams` fact (QSA's four-section
  positions: `InputFact::kPositions`, 4 sections), which the graph's
  digest holds, never by name. Slice G2b added a
  composite kind and option entries, which a policy disables by name as
  any pattern: `route_reduce` (the selection may take an implementation
  of `kRoute` and `kExpertReduce` themselves, GGML's fused Gemma routing
  and scaled reduce; disabled, they decompose into llama.cpp's
  primitives); `owner_bounded_roots`, `owner_padded_reads` and
  `owner_chained_masks` (owner_attention's forms, below); and
  `narrow_final` (the step builder's narrowed final layer, below).
  Slice G3b added initially opt-in rewrites (`Pattern::opt_in`) and a
  second round over the first round's fused nodes (`Pattern::round`), in
  `fusions.cc`. Opt-in is not a synonym for changed bits or lower-precision
  storage: same-quality recipes can become defaults after qualification.
  The current table has 60 patterns: 58 are available by default;
  `rounded_indexer` and the caller's `owner_row_invariant` requirement remain
  explicit (`Pattern::opt_in`). Patterns that carry a `NumericalChange`
  (`bf16_glu`, `qk_attention`, `bf16_branch` and the other changed-arithmetic
  rewrites) apply only where that change is qualified for the site. Availability always requires the complete semantic matcher,
  observer closure, capability, device, shape and final-selection checks.
  The mappings retain independent product choices and measured row bounds,
  rather than inherited per-family fusion enable/disable lists.

  Exact structural rewrites and sharing of an incumbent's already mandatory
  preparation need no model-specific quality grant. BF16 input sharing asks
  the actual incumbent for its BF16 RNE input conversion and F32 accumulation.
  Q8 sharing additionally fixes the original MMVQ reduction, 32-value
  quantizer grouping, FP16 scales/sums, `roundf` conversion and padded row
  geometry; VecQ's different reduction cannot claim that equivalence.
  `ProductParams::arithmetic` seals these facts through graph copies, CSE and
  final selection. Priority or another source cannot bypass the constraint.

  Newly rounded intermediate stores or a different reduction require typed
  `NumericalQualification` facts, attached once during admission. Components
  declare semantic sites, anchors, roles, stored encodings and parameter
  conditions; admission joins these to explicit measured device evidence
  (`components/numerics.h`, `runtime/numerical_evidence.cc`, D-126). Each
  evidence record also carries a scope (D3a-h): the component kinds and exact
  weight roles its report names (an entry without roles covers that
  component's activation-only sites). A site joins a record only when the
  change, semantic, scope (its component and role), device and stored
  encoding all match (`EvidenceJoinsSite`), so a semantic's evidence never
  transfers to a component or role it does not list; declaring an existing
  semantic on another component grants nothing until a record names it. Pinned
  approval rows, container names and component-kind proxies supply no grant.
  Effective device facts include an owned backend; absent device evidence
  preserves exact arithmetic and reports the missing requirement. These bind
  nonzero source-receipt, semantic-spec and accepted-evidence identities to
  an actual stage, component, anchor, architecture, role and exact K/N, with
  explicit row bounds or sets. Retaining an accepted incumbent recipe over
  its established pipeline envelope is reported as
  `ACCEPTED_INCUMBENT_RECIPE`; it is not a claim that every tail shape had an
  independent quality measurement. Native chunk limits derive from 4096
  rows times admitted owners and actual stream/expert multiplicities. Its
  existing 262144-context path remains covered. Block-quantized product
  evidence names explicit row sets: 1/2/3/4 for the vector record and 1–5
  for the final M3.6 encoding inventory, excluding the separate row-16
  operand witness. U4 transfers those semantic/encoding domains between
  checkpoints, including GGUF's five-row Q6_K/Q8_0 control; context/slot
  configuration never multiplies an explicit row set. Image evidence uses
  algorithm-qualified row classes and actual device/head/layout limits,
  rather than the historical 1024-square, 25-text-row benchmark geometry.
  [U4 results](experiments/m35-component-numerics/LLM-RESULTS.md) retain the
  transferred-domain controls and unchanged strict Mia failures explicitly.
  Facts use counted, prepaid immutable storage and remain alive with their
  source owners. A shared weight in an unavailable other artifact receives
  no guessed geometry grant.

  Shared-input preparations qualify every changed product separately; a
  qualified sibling does not authorize another role, stage or geometry.
  Eligible readers may share preparation while unqualified siblings keep their
  original path. Grouped VecQ and fused QSA gating qualify the actual product
  whose input/reduction changes, rather than a reshape, permutation or Mul
  anchor. When a full-leaf weight qualification is read through a proven
  closed canonical grouped product (`fusions::GroupedProductOf`), lookup
  projects a copied qualification to the per-group K/N while retaining the
  original full-leaf authority (`qualified_leaf_envelope`) alongside the
  derived operation dimensions (`qualified_envelope`). Applied records retain
  each original product site, actual geometry and complete grant; paid compact
  reports copy that inventory and stream its individual evidence/source/semantic
  identities on demand. Separate report-only
  observations use the same weight-operand resolver as qualification to retain
  actual WeightRefs, input/weight formats and the source's bound-model/spec
  identities. Unknown or foreign observations remain explicit; these facts
  never authorize a candidate or fill its zero grant evidence. Equivalent Q8/BF16
  preparations retain their incumbent arithmetic constraints through CSE and
  final selection. Prepared ordinary MMVQ may prefetch only proven immutable
  dense weights before its existing dependency wait; predecessor-written
  activations, IDs, biases and scales remain after the wait. A programmatic launch
  signal after the unchanged dot loop permits dependent launch overlap while
  preserving reduction/write order. Execution leases retain the weights;
  existing CUDA/PTX capability checks preserve pre-Hopper fallback
  ([upstream adaptation](upstream/ggml.md#prepared-ordinary-mmvq-dependency-overlap)).

  Missing qualification preserves the original arithmetic and appears in
  coverage and detailed reports. An explicit typed diagnostic
  `candidate_numerics <change>` may propose only that transformation after
  the same complete matching and R6 automatic-qualification gates. Applied
  proposals are reported as `UNQUALIFIED_CANDIDATE`, with an ordinary
  registration warning and no evidence grant. They require fresh quality
  and speed evidence before adoption. Policy text alone cannot manufacture
  authenticated facts. Source/output value IDs and root producer IDs link
  logical placement to concrete launches. Routed preparations enter the final
  owned descriptor inventory before its paid bound is checked. Their ordered
  continuation records identify each actual preparation at its graph cut,
  original IDs descriptor and storage, complete readback/upload copies with
  source-relative offsets and pitched rows, pinned slices and validation
  scratch; they never serialize addresses or route values. Backend descriptor ordinals, source
  edges and storage IDs preserve concrete node/read order and multiplicity;
  they expose no process addresses, source tensor names or payload values.
  Effective production policy is compiled from the
  current mapping; v1 artifacts store their semantic specs rather than old
  fusion policy text, so these defaults need no artifact migration.
  A rewrite may emit at several
  of its nodes' places (`Emissions`) and pull leaves made after its
  first place. Round 0: `hc_prep` (a mix as `llmp.hc.prep`, the BF16
  products, `llmp.hc.lo` and `llmp.hc.mix_bf16`, with the combine before
  it and the next combine's logits), `hc_mix` and `hc_combine` (the
  reference form's), `gdn_conv` (with the next history,
  `llmp.gdn.history`, and a verify's save of its result), `gdn_gates` (a
  verify's), `gdn_step` (up to 16 rows, the state written in place),
  `gdn_norm_gate` (folding the output product's MXFP8 preparation),
  `qsa_prep`, `qsa_pool` (each block's pooled key stored at its cell),
  `qsa_select` (the selection and the attention over the kept cells,
  reading the cached block keys), `qsa_gate` (the output gate with the
  output product's preparation), `moe_router`, `moe_experts` (the
  CUTLASS layout's whole routed block), `moe_glu` and `moe_combine`
  (GGML's NVFP4 blocks), `vecq_glu` (a GGUF's decode GLUs, the shared
  expert's only beside routed ones that take it), and `mxfp8_inputs`
  (the MXFP8 tensor-core products' inputs prepared once). Round 1:
  `hc_fold_inputs` (a fold's prepared and rounded rows stand for the
  preparations and BF16 conversions of its result), `bf16_inputs`,
  `bf16_rows` (a product whose rows only a convolution or a gated norm
  reads records them in BF16; its owners' views made again over them),
  `vecq_inputs` and `gdn_owners` (a decode's per-owner `gdn_conv` and
  `gdn_step` chains of one layer, owners of equal rows, as the owner
  cohort's two kernels: `llmp.gdn.owners_conv` writing every owner's
  history and `llmp.gdn.owners_step` every owner's state, each owner's
  arithmetic its per-owner kernels' bit for bit, at most seven owners a
  node; a verify keeps the per-owner forms) and `gdn_chunk` (GDNP2: one
  owner's prefill `gdn_conv`, its q/k/v views, the key-grouped repeats and
  the recurrence as `llmp.gdn.chunk`, the convolution in the chunked
  recurrence's loads; the history and its store follow it; from 64 rows,
  GB10 only), `gdn_chunk_gate` (GDNP3, round 2: a `gdn_chunk` whose
  attention only `gdn_norm_gate` reads becomes `llmp.gdn.chunk` with
  `GdnChunkParams::gate` and the norm's z and weight, the RMS norm, weight
  and sigmoid/SiLU gate computed in the recurrence's epilogue; not where the
  norm writes MXFP8 rows; GB10, from 1,024 rows) and `gdn_gate_products`
  (GDNP3, round 0, before `gdn_gates`: the alpha and beta products of one
  input and the gates chain as `llmp.gdn.gate_products`; GB10, from 1,024
  rows, F16 weights only: BF16 weights are declined by default, README part
  4). An opt-in option, `owner_row_invariant`, makes a
  step of several owners compute each owner's rows as its lone step does
  (`StepPlan::owner_row_invariant`: today's Qwen3.8 waves; the lowering's
  forms below). Each new fused kind (`ir/op.h`: `kHcPrep` to
  `kMatMulIdGlu`) is defined by its decomposition; a fused output may be
  recorded prepared (`ir::PreparedRows`: MXFP8 rows in CUTLASS's scale
  atoms), and capability queries see a node's outputs as operands from
  `execution::kOutputOperand`.
  Prepared routed vector products preserve the primitive's input geometry:
  `[K,1,T]` broadcasts one row to selected experts; `[K,U,T]` reads a separate
  row per selected slot. Other repeating-slot counts retain their ordinary
  fallback. Native fused vector GLUs preserve the exact SwiGLU, clamped SwiGLU
  or GELU-tanh formula; GELU-erf and unsupported variants retain primitives.
  These implementation contracts do not grant any new source or row envelope.
- **Policy** (`policy.h`): disabled patterns, the decode-row bound, the
  vector forms' row bound, row-invariant plans (D-092), the lossy opt-in,
  independent product choices (`product <choice>`: expert and GLU pairing,
  compact experts, quantized GLU pairing, dense pairing, D2R experts and
  vector float products, each still subject to backend eligibility),
  step rules (`when <any|solo|joined> <past|under> <n> <action>`: a
  pattern off or a tighter bound for some steps only, by owners and rows,
  which the component step source applies per step with `ForStep`; the
  planner holds no family's row gates) and measured ranks per
  device class, as canonical text whose digest is a plan key's input. The
  bit-identical schedule products (`compact_experts`, `dense_pair`,
  `pair_experts`, `pair_glu`, `pair_glu_q8`) default on in `ProductPolicy`
  ([U7c screen](experiments/m35-u7c-schedule-products/README.md)); `no_product
  <choice>` opts out when a mapping or diagnostic needs to disable one, while
  `d2r_experts` (non-bit-identical reduction order, rule 11) and `vector_floats`
  (measured slower on 2,560×512 routers) default off and take `product <choice>`.
  `compact_expert_min_rows <n>` sets an alias's
  compact-expert crossover (1–65,536 rows). Its default is 256 (matching
  `kDsv4StagePairMinRows` so `256..2047`-row prefill chunks use compact expert
  scheduling and fused `pair_glu_q8`);
  the directive is omitted at that default, preserving canonical
  policy bytes and digests. The planner resolves this bound against the step
  shape before lowering. DeepSeek and DSpark mappings select `product
  d2r_experts` and `product vector_floats` explicitly; Gemma 4 26B-A4B sets
  `compact_expert_min_rows 1024` on its MoE rules to match its 1,024-row prompt
  chunk. A neighboring attention or routing operation does not enable them.
  Existing artifact spec identities are unchanged. Each family's default
  policy text lives in its architecture mapping (`spec::Mapping::policies`),
  selected by source values and the serving context/owner envelope unless an
  alias supplies an override. Gemma 2/3 retain the decode-row bound rather
  than per-family fusion disables. Gemma 4 retains declarative context/owner
  rules for prompt scheduling, lookahead and owners-alone execution, plus
  `disable owner_padded_reads` (which added 20 serial `concat_cont` KV-padding
  launches per C4 decode wave across the 5 global layers at unequal owner
  reads, slowing Gemma 4 26B C4 decode by +4.715% before disabling it). Qwen3.8
  and its MTP drafter retain the explicit `owner_row_invariant` requirement.
  Shared matchers, capabilities, physical formats and numerical facts choose
  the applicable fast forms; mappings no longer enumerate their fusion lists.
  Owner attention's Gemma 4 forms (16 or 32 heads, D 512) are selectable
  on the GB10 alone, as the M3 runner kept independent attention on
  other devices (`llmp.flash_attn.owner_roots`' capability).
- **Repeats and unread nodes** (`plan.cc`, 2026-10-16): after the
  patterns, a node that repeats an earlier one (the same operation and
  parameters over the same sources, its outputs of the same formats,
  strides and segments, from any component) runs once, its readers
  reading the earlier node's outputs; then a node nothing needs (no
  output the step returns or keeps, none read by a needed node) is
  dropped. Neither drops or joins a leaf, a write in place (a cache
  store, a fused node's aliased output) or communication, and no node
  that reads or makes a root written in place (a store's cache, a state,
  what communication reads or makes) is joined: the same read before and
  after a write is two values. The image's first block joined its input rows twice and its
  split modulations left their conditioning rows unread; Qwen3.8's steps
  built one equal mask per layer.
- **Prologue** (`PlanOptions::invariant`, 2026-10-16): inputs the caller
  keeps the same between consecutive runs of the plan make the steps that
  read only them, weights and each other a prologue (`StepPlan::prologue`)
  whose results placement keeps for the whole step, shared with nothing;
  a warm run (`StepProgram::RunWarm`) skips the prologue and the
  invariant inputs' copies. A node with an effect, or a value a root
  written in place holds, is never the prologue's, and an invariant input
  it cannot hold fixed (one a store or communication reads) is copied
  every run (`StepPlan::invariant` keeps only those it holds); a root
  placed inside another (`RootWithin`) is the prologue's only with it; a
  lowered step that
  stands for prologue and per-run steps together (a pair, a norm and its
  mul run as one) is refused. Not with lanes. `KeyOf` does not hold the
  invariant inputs: a caller whose steps share plan keys must add them
  first. The image's denoiser declares its text rows, positions and mask.
- **Selection** (`select.h`): each node's first candidate from
  `Candidates()`, asked with the device's architecture, features, tuning
  data (an implementation that `needs_tuning` is offered only for a shape
  the device has data for: EXL3's pinned reconstruction) and measured
  ranks for its class; a node without a candidate is replaced by its
  decomposition where it has one (the primitive-fallback rule) and the
  plan refused otherwise. A backend's coarse fusion rows
  (`execution::FusionRank`, the GGML backend's in `measured_ranks.h`) key a
  fused implementation's measured speed against its own decomposition on
  the device class, the fused operation, the implementation and its kernel
  version (`Implementation::version`, which its author bumps), operand 0's
  encoding and layout and inclusive bands of the query's rows and width
  (its k). Within 5% keeps the incumbent; a fusion more than 5% slower
  is not a candidate, so the node decomposes; one more than 5% faster
  qualifies a fusion that `fusion_needs_measurement` (5%: beyond the
  measurements' repeat noise, [vecq columns](experiments/vecq-columns/README.md)). A row of another
  kernel version decides nothing, and `fusion_ranks_test` fails on any
  shipped row naming a missing or other-version implementation.
  `benchmarks/fusion_ranks.cc` measures a case planned with and without
  `disable <pattern>` ([fusion ranks](experiments/fusion-ranks/README.md)).
  Planning never compares exact sites or relowers alternatives: one
  ordinary plan and one lowering per step shape.
  Backend construction owns the compiled decode and EXL3 sources; runtime
  assembly does not scan policy strings to attach them. Decoder declarations
  enumerate supported template arithmetic and instantiated mixed GLUs;
  F32-only decoders omit MMA and use F32 grouped tiles. Physical
  part layouts, index and stride bounds, device features and per-matrix batch
  broadcasting remain capability requirements. Resident row gathers cover all
  decoders; authenticated paged rows remain limited to split NVFP4 and affine.
  Operand facts retain the actual stacked-matrix count. Row-interleaved NVFP4
  parts preserve absent and per-stack tensor scales; the specialized native
  gather accepts only its single-scale, unbatched representation. Measured
  preferences include the stacked count and never rank another scale geometry.
  Native MXFP8 vector products and short-block row gathers require their
  two-dimensional physical operands; batched forms select the generic decoder.
  GGML NVFP4 expert products consume only their native Data part; optional
  separate tensor scales select the generic grouped decoder.
  EXL3 execution supports MCG K2/3/4/5/6/8 with four physical parts and
  3inst K2/3/4 with three and mul1 integer K1..8 with four. Batched EXL3
  products and multipart weight alias views remain unsupported.
  Selected sources receive separate per-backend memory from the runner's
  cataloged Runtime/Pinned kernel allocations, retained across model switches
  and shared scratch eviction. The automatic source set requires 21,015,040
  bytes per backend, rounded to 22 MiB backing at 2 MiB granularity; explicit
  sources add their own requirements. This backing is funded for pure-GGML
  plans too, while unused EXL3 sources create no CUDA context. Scratch accounting
  excludes this state. Positive completion precedes destruction of recordings
  and launches, then release of the pinned memory; live-context overlap checks
  remain enforced. See RE-058 in [rough edges](rough-edges.md).
  Host metadata is paid separately: owned device/tuning facts, temporary
  declaration copies and each stage's execution seal charge one retained
  catalog extent before allocation. Ordinary LLM setup grows that payment
  from actual live demand within the startup or running budget and physical
  headroom; explicit diagnostic caps remain limits. The payment retains
  its construction high-water across retries, reports peak and retained host
  bytes separately, and joins automatic startup accounting after source sealing.
  A typed stage's graph compiler (`BuildSpatialStep`) charges its bound while
  it compiles and keeps only its graph's retained bytes; the pipeline then
  trims its payment to the live charge (`ExecutionMetadataAllowance::Trim`),
  so a large stage's compile bound (the unrolled code predictor's 264 MB,
  P6a-2h) is not pinned for the node's life.
  Measured preferences require the actual device model and SM count, operation,
  encoding/layout and measured shape band. Unmeasured cases retain the existing
  ladder. Every automatic rewrite, including batch and helper queries, uses
  the same qualification view. New decode GLUs and occupancy-derived EXL3
  paired products require measured preference before replacing primitive
  operations; direct typed operations remain available. Exact historical
  scalar EXL3 pairs retain their cache, shape, rate and output eligibility.
  Final implementation selection retains each rewrite's qualification intent
  through both pattern rounds, pruning and fallback decomposition. Repeated
  explicit and automatic nodes remain separate because their eligible
  implementation sets can differ. Occupancy proves capacity, not speed or
  quality. Pattern digest v3 includes this qualification contract. See
  [the decode-ladder measurements](experiments/decode-ladder-r6.md).
  The backend declares its future lane count before measurement. Sources
  generate owner-lane tags only for that execution domain; the count enters
  plan/backend identity, configures the launch, and is checked at binding.
  Binding never silently changes a planned lane schedule. A lane's scratch is
  in no plan: each program reports its widest lane's need
  (`StepProgram::lane_scratch_bytes`), the runner sizes the launch's lanes
  from the widest its setup and commit shapes measured, with the pool's 25%
  margin (`RunnerConfig::size_lanes`, `DeviceBackend::SizeLanes`; D-102), and
  reserves those slices at the pool's end beside the measured stream scratch.
  A later step needing more is refused before binding (`ModelRunner::Planned`,
  a private batch's resources), and binding still holds each plan's lane need
  against the launch's slices.
  **Step-scoped buffers** (XM2c; `executor.h` `PlanStepScoped`,
  `LaunchContext::Scoped`): steps whose implementations derive the same bytes
  from the same input (an FA2 node's mask tile classes, `ops_ext.h`
  `ScopedKey`: the mask's storage, view, rows, cells and tile) share one buffer
  a run. The first writes it, the later ones read it, so a step classifies
  each distinct mask once instead of once a layer. Sharing needs a plan without
  lane steps, steps outside the prologue, within one routed segment and with no write of the
  input's storage between; anything else derives its own from the pool. The
  buffers sit above the plan's widest pool scratch in the stream's pool,
  selected-source calls' included (`StepScopedBase`; those calls are then
  bound to the pool below them), which the program's reported pool includes;
  while the graph runs, a step declaring more stream scratch than that is
  refused rather than overwrite them, and a launch whose pool lacks the room
  binds without them. Captured graphs replay them at
  the pinned workspace place. `LLMP_DIAGNOSTIC_STEP_SCOPED=off` is the A/B arm.
- **Lanes** (`lanes.h`) and **placement** (`placement.h`): ports of
  `AssignLanes` and `PlaceActivations` onto the IR's steps (largest first,
  lowest free offset, step lifetimes, regions live for their spans). The
  fit (`FitIntervals`) finds a short-lived tensor's neighbours by step and
  scans the placed tensors in offset order only for long lifetimes (lanes'
  regions); both give the same offsets. A plan places three times: the
  planner's logical placement (reports, staged roots) and the GGML
  lowering's physical one before and after its schedule, which share one
  storage contract and each root's backend facts (`WithinRoot`,
  `WrittenBytes`): the second drops the reads of what the schedule does not
  launch and refits over the scheduled steps and regions. The
  implementations that stay on the stream (a borrowed library handle) are
  the caller's `on_stream`: unlike `AssignLanes`, which keeps cuBLAS and
  the BF16 GEMM there by default, the planner knows no module's names, so
  a lowering with such implementations must pass it. One exception remains:
  `CompactRouteReaders` (`plan.cc`) finds `ggml.gemma.route.fused` by its
  implementation name to patch its output pitch.
- **Keys**: `KeyOf` makes `PlanKey` from the spec's bound digest, the
  shape, the enabled patterns' digest, the policy's and the partition, with the
  implementation registry, backend identity and capture requirements. Registry
  identity is canonical by implementation name and covers complete declarations.
  Backend identity also covers device facts, tuning, measured preferences and
  explicit supplied-source preferences, retaining the execution-domain seal.
  Immutable backend facts are hashed once at construction.
- **Plans across slots** (slice J1c, `engine/plan_share.h`): a step's
  program depends on its slots only through the state and verify-save
  addresses it binds (`Addresses::state`, `Addresses::save`), so a shape is
  lowered once for every slot assignment. The GGML lowering records what it
  bound from them and what it derived (state banks, fused rope-store
  operands, views, tensor uses: `LoweredStep::rebinding`);
  `StepProgram::Rebind` moves a program to another assignment's addresses
  (host work, no lowering), checks every bound launch as a lowering does,
  refuses a descriptor left in a range only the old binding held, and
  leaves the program to be bound again. The runner keeps each lowered,
  rebindable, unrouted program by its slot-free key (`SlotFree`: each
  segment's slot replaced by its ordinal) and makes another assignment's
  plan from it (`ModelRunner::Share`) when the two assignments' regions
  have the same residues modulo the reservation alignment (`Residues`),
  the only other way an address reaches a lowering decision (alignment
  facts, overlap tests). Plan-cache entries stay per assignment, so each
  keeps its own recordings: a captured graph holds the addresses it was
  captured with and is replayed only for its entry. Each entry's
  `SlotProgram` binds the shared program for its own assignment whenever it
  binds, runs, positions or records it, and holds its assignment's tensor
  uses for the coverage check. Each is charged the shared program's whole
  bytes, as when every assignment lowered its own. Routed programs are not
  shared (a routed step queues its segments across host continuations).
  `RunnerConfig::share_plans` turns it off (the tests' fresh-lowering
  control); the runner's report gives `shared_plans`.

On the Gemma 2 and Gemma 3 specs (`planner_gemma_test`, CPU), at every
shape the runners measure at setup with the serving defaults (Gemma 2 at
8,192 with two owners, 322 shapes; Gemma 3 at 4,096 with two and 8,448
with one, 378), with a fake registry declaring what the recipe selects and
the same model of the GB10's product routing on both sides (upstream's
`ggml_cuda_should_use_mmvq` at the DGX Spark's compute capability: MMVQ
through 8 columns for Gemma's Q4_0 and Q8_0, and `MulMatVecQGluFusible`'s
fused GeGLU at one), the planned steps' fusions (by kind and node set,
each node paired with the builders' by operation, and each product's and
weight multiply's by weight resource) and shared Q8 groups (by weight)
equal those of `PlanGraph` (GGML's native planning pass, removed with
M3.5's U2) for the recipe, and the activation extent is no more
than `PlaceActivations`' over the builders' graphs (54% to 100% of it), with
the owner-attention forms or without, with no two live tensors sharing
bytes. (Those comparisons were made before the M3 builders and runners were
deleted, slice G1d; `planner_gemma_test` now checks that the recipe's
fusions and shared Q8 groups apply at every shape and that no two live
tensors share bytes.) A capability query carries the node's parameters
(`CapabilityQuery::params`), so a predicate can refuse what its kernel does
not take (a rotation's mode and dimensions; the owner kernel's softcap,
G1b), and a pattern asks with its match's parameters; an operand's
extents ride along (`OperandFormat::ne`) for a kernel whose conditions
are on them (the owner kernel's heads, cells and each owner's cache).
A pattern also sees the step's shape where the planner is given it
(`PlanOptions::shape`).

**Owner attention** (`owner_attention`, slice G1b). One match covers a
whole step: every layer's per-owner attention of all the step's owners
(each owner's query view, cache views, attention and result rows, and
their joins), in one of the forms GGML's owner kernel takes: one row an
owner with every owner returning its row (the builders' owner decode, 2
to 12 owners; a state-only step keeps per-owner attention, as they do), or
two owners of equal rows and reads (owner prefill, 2 to 512 rows, the
flexible tiles included). Every layer joins or none does, as the
builders chose a step's form. The rewrite keeps the owners' masks and,
after the last, joins each cell rule's masks once on dim 3 (each padded
with -inf cells to the widest: the builders' `join_mask`), then at each
layer's place emits the queries as [D, R, H, owners], a
`fused.owner_attention` node per group of up to four owners (views of the
queries and the joined mask on dim 3 for more than four, with the cohort
and offset), each owner's cache views, and the groups' rows joined. Each
owner's cache is read at its own width where an implementation takes
that (bounded roots: GGML's for two owners alone), else padded to the
mask's with zeros made once per owner and rule (the builders' zero tails,
Gemma 3's three to twelve owners). The builders' copying packed prefill
(two owners' caches concatenated for flash attention past 512 rows or
131,072 cells) is not ported: no serving envelope plans it (chunks are at
most 128 rows), and the IR keeps per-owner attention there; nor is the
whole-twelve bounded carrier (`bounded_whole12`, a default-off factor),
which the capability does not declare.

Slice G2b extended it for Gemma 4: each layer its own head sizes and KV
heads (the local layers' D 256, the global layers' D 512), and three
options a policy may leave off: `owner_bounded_roots` (each owner's
cache at its own width where an implementation takes that),
`owner_padded_reads` (narrower caches padded with zeros to the widest);
with both off owner attention joins only owners whose reads are equal in
every kind (Gemma 4's recipe within 8,192 cells and four owners); and
`owner_chained_masks` (the masks joined one after another; off, in
pairs, the pairs then joined, at most four owners: Gemma 4's owner
transform, once `gemma4_attention.cc` over the builder's graph, now the
planner's pattern, `planner/pattern.cc`). Gemma 4's transform post-processes
the per-owner graph and leaves the views it replaced in it, and orders
the later owners' stores and the joined masks where its traversal
reaches them; the rewrite emits the same launches over the same operands
in the IR's order (stores, then the joins after the masks, then each
layer's owner node), which only the structural comparison sees.

**The narrowed final layer** is the components' (below): with a head,
the stage's last component that mixes rows gathers its output rows
(`narrow_final`, the runners' `frontier_head`, which serving keeps on),
and the existing `rms_norm_mul_add` matches the norm-add over the
gathered residual (`GemmaNormAddGatherFusionAt`'s nodes), the gather
between its mul and its add. A policy that disables `narrow_final`
(Gemma 4 within its envelope, whose serving turns `frontier_head` off)
has `BuildStep` keep every row to the final norm (`StepOptions::narrow`)
and the head gather its rows there.

**The GGML lowering, as built** (`kernels/ggml/lower.h`,
`capabilities.h`, `step_program.h`; 2026-10-09). The GGML module declares
a capability for every implementation the Gemma 2 and Gemma 3 recipes
select and the other one-node operations the lowering launches
(`capabilities.h`, a table every profile builds, so a CPU build plans for
the module; `implementations.cc` attaches it to the declarations). Each
carries its kernel's conditions: operand encodings and layouts, the build's
SASS architectures, the fused norms' widths and full NEOX D 256/512
rotation, the quantized GLU's one column past Pascal over gate and up
weights of one type, a GLU's kind, and upstream's routing where the planner's choice depends on it (`MmvqRouted`,
`ggml_cuda_should_use_mmvq` at the pin, for the shared Q8_1 preparation and
the fused quantized GLU). The product and flash-attention families are
groups (`ggml.mul_mat`, `ggml.flash_attn_ext`): the plan records the
group, and the lowering resolves it by upstream's routing. The grouped KV
store declares its batch (16). `LowerStep` makes the planned graph's
tensors in a `TensorArena` in node order, expanding a fused node into the
primitive nodes its rewrite replaced (GGML's fused implementations run
over those, in the selected recipe), makes each mask on the device
(`llmp.gemma4.mask`) or, by option, as a host-built input, binds the
activations at the IR placement and the intermediates a fused kernel
never writes at its result's place (so it refuses a fused RoPE store,
whose result is a view of the cache and leaves its rotation no place: the
Gemma 2 and 3 recipes disable `rope_store`, and Gemma 4's migration owes
it one), emits the selected implementations' explicit
launch recipes, resolving only declared groups (a group's member by
upstream's routing). It runs no independent native planning pass: until
M3.5's U2 it also ran GGML's `PlanGraph` without upstream's fusion and
refused a step whose steps were not the selection's, a check that went with
that pass. One placement input is the module's: MMVQ's prepared Q8_1
input is written with each row padded to 512 values (`Q8Bytes`), more than
the tensor's own bytes, so a kernel source gives the planner what its
implementations write (`PlanOptions::written`, `WrittenBytes`) and the
lowering refuses a tensor its place does not hold. `GgmlBackend` makes
programs of lowered steps (binding as `BindPlanned` does, running the bound
graph) and a `GgmlStepLaunch` over the launch context, whose captures are
the context's CUDA graphs; the engine reaches it as a `StepBackend`
(`kernels/common/lower.h`) through `engine/component_source.h`.

The U7a [common owner MMA spike](experiments/owner-attention-capability/README.md)
adds a separate compiled group-one owner recipe with actual KV-head/GQA geometry
and F32 softcap. The qualified owner recipe retains ordinary priority. Native
validation is pending; arbitrary runtime head widths and broader common carriers
remain open.

Slice G1b added: `fused.owner_attention` lowers to GGML's owner-root node
(`FlashAttnOwnersNode`, `llmp.flash_attn.owner_roots`, whose capability
carries `CheckFlashAttnOwners`' contract over the node's extents), with its
cohort, its offset for a partial cohort's groups only (the builders give
whole eight- and twelve-owner carriers offset 0), its softcap as the
original F32 parameter and bounded roots where an owner's cache is narrower
than the mask. A fused node GGML runs over its primitive nodes makes each
of them at its own place in the primitive graph where its sources are
made, else at the fused node's: the builders' order, with the narrowed
final layer's residual gather between the norm-add's mul and its add,
where the fused norm-add is deferred. A view's offset, which the IR
counts from the root, is passed to GGML from the viewed tensor.

Checked: at every Gemma 2 and Gemma 3 setup shape above, and Gemma 3's
joined one-row steps of 2 to 12 owners with every count of long owners
(its runner's four-root carriers, beyond the serving envelope), with
device and with host masks (644 and 1,218 lowered steps, 66 and 374 of
them with owner attention), the step planned under its mapping's policy
and lowered is `BuildGemma2Graph`'s or `BuildGemma3Graph`'s under the
serving recipe (owner decode with bounded roots, owner and flexible owner
prefill, `narrow_final`, and the fusions above), node for node
(operation, type, extents, strides, view offset, operation parameters,
flags, every source), and `PlanGraph`'s steps over it were the builders'
(`ggml_lower_test`, CPU; `PlanGraph` went in M3.5's U2; the comparison went with the builders in slice
G1d, and the test now checks that every one of these shapes lowers to
well-formed graphs with the plan covering each node that launches). On
spark-b, the model runner over the component
source runs two owners of the real Gemma 2 2B and Gemma 3 4B QAT artifacts
through one script of waves (joined prefill chunks of 128, 37 and 2 equal
rows, ragged and single-owner chunks, state-only chunks, one owner past
its ring until it wraps, joined one-row decodes returning logits and
device-chosen tokens over unequal reads), each owner's outputs bit for bit
those of the M3 runners under the full serving recipe, the repeated
decode shapes captured and replayed (`component_runner_gpu_test`, which
since the runners' deletion checks the script's outputs finite and exact
from one runner to the next).

Slice G2b added Gemma 4 (2026-10-09). The lowering makes `kMatMulId`
GGML's `mul_mat_id` (capabilities `ggml.mul_mat_id.mmvq` and `.mmq`, the
group `ggml.mul_mat_id` resolved by upstream's routing), an expert
array's leaf (its `WeightRef::expert_array`, which `BuildStep` now sets
from the binding) at the runner's slab pitch
(`LowerOptions::expert_stride`),
and the composites where the plan selected their own implementation
(`route_reduce`): `kRoute` as the ten nodes GGML's fused Gemma routing
takes (`ggml.gemma.route.fused`: a normalized softmax top 8 of 128,
scale 1, at most 8,192 rows; its ids a view of the whole sort, which
their place holds, `WrittenBytes`, and which its capability declares,
`Capability::pitched_output`, so the planner gives byte-layout readers
and exposed ids a compact copy without knowing its name) and `kExpertReduce` with each slot's
gathered scale as the seventeen the fused scaled reduce takes
(`ggml.gemma.scaled_reduce.fused`: 8 slots of 2,816; its products and
partial sums take its place); otherwise the planner decomposed them into
llama.cpp's primitives. `fused.rms_norm_mul_rope`'s capability takes the
rotation's frequency factors (upstream's fused launcher reads them:
Gemma 4's global layers), and `rms_norm_mul_add` matches only a norm, its
mul and its add one after another (leaves aside) or with the residual's
gather between, as upstream's graph evaluation fuses them (where Gemma 4's
routed and dense sums meet, the later one). Unfused, upstream runs an RMS
norm and the mul after it as one launch, which the lowering takes
as the IR's two steps (the assistant's plain plans). A drafter's features
are a features input (`InputKind::kFeatures`, never staged: the engine
copies them in on the device from its stage's tap or its carry, slice
G2c); a target's tap cells a store-cells slot of the segment's last
`outputs` rows (`InputSlot::outputs`), which the engine stages as those
rows' cells; a frozen read's mask the producer's frozen policy
(`MaskPolicy::kFrozen`: the cells hold the positions before the segment's
first row) or a host mask whose slot says so (`InputCells::frozen`, which
the engine's staging honours; serving's backend sets
`LowerOptions::frozen_host_masks`). A drafter head's next features are
each owner's output slot after its logits, marked `features` (the
engine carries them to the slot's next pass).

Slice G3b added Qwen3.8's fast form (2026-10-10). The fused kinds
lower to `qwen38_graph.cc`'s kernels over the same operands
(`MakeDirect`): `llmp.hc.prep` (its blob's later outputs within the
first's place, `WithinRoot`, which placement honours), `llmp.hc.lo`,
`llmp.hc.mix_bf16`, `llmp.gdn.conv`, `.history`, `.step` (written in
place), `.chunk` (its attention and new state one blob, as
`ggml_gated_delta_net`'s), `.gates` and `.norm_gate` (its I8 rows the output product's
MXFP8 input), `llmp.qsa.prep`, `.pool` (its marker past the positions'
bytes), `.topk` and `.attn` (the selection's two kernels for one
`kBlockSparseAttention`), `llmp.qsa.gate_quantize`, `llmp.moe.router`, the
CUTLASS experts' gemv or grouped-GEMM chains for one `kMoeExperts`,
`llmp.moe.glu` and `.combine`, and `llmp.vecq`. A weight of several
parts (MXFP8 codes and scales, the NVFP4 table's rows and scale, the
CUTLASS slab) is a leaf a part (`LoweredLeaf::part`); MXFP8 products
are `llmp.mxfp8.mul_mat_vec` up to 8 columns, else the swizzle and the
tensor-core GEMM over prepared rows (`RowsLayout`'s bytes,
`WrittenBytes`); a capability whose node launches several or other
steps says which (`Capability::launches`). Intermediates of a kernel
chain sit in its result's place after it (`KernelBytes`). Nodes nothing
needs are not made (a fused selection's masks and block-cell inputs).
The new inputs lower: side rows (`kSideRows`, the caller's), block
positions, fixed, per-block and per-row cells, positions in four
sections, a verify's saves stored at `Addresses::save` by their rows and
a commit's saved rows read from there (`kCommitRows`); masks with
`MaskParams::exact_rows` the producer's exact rows over their proved
position source: the replicated first section or original plain positions
(`CausalMaskRows::kExact`, as today's). GGML's own convolution
(`ggml.ssm_conv`, a policy without `gdn_conv`) pads its input past 32
tokens to whole windows (RE-032), as the unfused builder does. The
primitive form keeps each owner's block keys every step (its complete
blocks' and, unread, its incomplete ones'); `llmp.qsa.pool` writes only
the blocks a chunk completes, which is all a selection reads. Under
`owner_row_invariant`, a step of several owners' rows (their products
joined) keeps each owner's results its lone step's: `llmp.vecq` one token
a pass (`SetVecQOneToken`, as today's waves), the hyper-connections' BF16
products on their vector kernel at every width it takes
(`SetGemvBf16Wide`), and GGML's float products of up to 8 columns on the
row-invariant vector kernel (`DeviceChoices::vector_floats`).

The specialized QSA lowerings require the component step's typed staging
contract. Before creating a program or eliding operands, the lowerer
checks `StepInput` declarations and graph producers: positions are four
copies of each row's position, block positions and cells follow
`InputValues`, stores target the owner's non-ring caches, and causal,
block-seen and attention masks derive from those same positions and cells.
Views must describe the full cache prefixes the kernels read, and inferred
inputs and masks must not be overwritten. Input declarations must name
unique leaves. Tensor names provide no proof. Generic IR with arbitrary
external position tables, masks or indices remains defined and reference
executable, but these GGML specializations refuse unsupported staging
semantics during lowering; this refusal does not select a primitive fallback.
Exact device masks that remain primitive also prove their plain owner
positions. They reuse replicated positions only when one unchanged typed
input proves the same first section; otherwise they stage the original
plain input and produce the same exact row shape.

Checked (`ggml_lower_qwen38_test`, CPU): for each import (CUTLASS
experts, GGML's NVFP4 blocks, a GGUF quantization's) at the shapes
today's runner measures at setup and the fast kernels' row limits
(prompt chunks of 512 at 0 and at the context's end, the widest chunk
that does not select, decodes at 0 and at the end, their token shapes,
8, 9, 16, 17, 33 and 40 rows, each state-only), with the MTP drafter
(each step's streams for it, verifies of three rows at 0, 40 and the
end, the drafter's prefill and draft passes), the step planned under the
mapping's policy and lowered launches `BuildQwen38Graph`'s and
`BuildQwen38MtpGraph`'s fast-form nodes (96 steps), compared as
multisets (the n-gram layer's and the routed experts' independent nodes
are ordered otherwise), every operand by its root's description (so
reshapes compare as what they describe), nodes nothing kept or written
depends on aside (today's drafter prefill pass computes its queries),
and a state-only step's last mix compared through its readers (today's
also computes the next combine's unread logits); commits of 1 to 3
kept rows of one and two owners lower (llmp.gdn.step written); several
owners' decodes, chunks, verifies and drafter passes lower, each owner
its own pool, convolution and recurrence. On spark-b
(`component_runner_qwen38_gpu_test`), the model runner over the component
source runs two owners of each installed import through one script
(prompt chunks, short chunks at the row limits, a state-only chunk, one
owner past the indexer's budget, joined decodes of logits and
device-chosen tokens, captured and replayed) against today's runner's
fast form: all 31 output rows or tokens and all 242 state tensors are
bit-identical in each of the three imports, with two captured replays.
G3b covers verify, commit and drafter lowering structurally. G3c1 adds
native target verify parity and generated commits from actual verify saves
in all three forms; G3c2a adds the durable drafter execution contract and
scalar native MTP comparisons ([the model runner](engine.md#the-model-runner)).

Checked (`ggml_lower_gemma4_test`, CPU; the node-for-node comparison with
`BuildGemma4Graph` and `BuildGemma4AssistantGraph` was made before slice
G2d deleted the builders, and the test now checks structure: every
leaf binds a weight, a cache or a step input, the plan covers the nodes,
and the policy's patterns apply):
at every shape the M3 runner
measured at setup under each Gemma 4 serving recipe (within 4,096 and two
owners, within 8,192 and four, and outside the envelope, at the recipes'
chunk bounds), with device and host masks (324 lowered steps of each of
the 26B-A4B and 31B, 60 with owner attention), the step planned under the
gemma4 mapping's policy for that envelope and lowered launches
`BuildGemma4Graph`'s GGML nodes over the same operands (each view's
extents, strides and offset of the same storage) with the same operation
parameters and flags, and (until U2 removed it) `PlanGraph`'s steps over
them were the builder's, in order (as multisets where the builder's owner transform reorders
independent nodes); the assistant's draft steps lower to
`BuildGemma4AssistantGraph`'s with its host masks (frozen), and with
device masks to the frozen producer. On spark-b, the model runner over
the component sources runs the real 26B-A4B and 31B through one script
of waves per recipe (joined prefill, ragged, single-owner and state-only
chunks, one owner past its ring, joined one-row decodes of two or four
owners returning logits and device-chosen tokens, captured and
replayed), each owner's outputs bit for bit the M3 runner's; and, as
stage 1 of the same runner with the target's state borrowed, two joined
draft passes of each assistant over its target's cache from the M3
assistant's first feature and anchors, each pass's logits and next
features bit for bit its (`component_runner_gemma4_gpu_test`, which since
the deletion checks the outputs finite and exact from one run to the
next, including the verify and draft cases; the engine's served
assistant has `Gemma4AssistantServingGpu`).

## Components

A component is everything one building block needs, declared once:

1. **Graph fragment**: the ops it emits for a step shape, with its
   parameters (head counts, dimensions, window, softcap, rotation variant).
2. **Weight roles**: the tensors it binds, each with its accepted encodings;
   the importer's mapping fills them.
3. **State contract**: what state it keeps per request (none, KV cache,
   ring, compressed cache, indexer cache, recurrent or convolution state,
   drafter ring), its size rule against context and rows, its encoding,
   which ranges a step reads and writes, and whether the state supports
   truncation, snapshot or neither for speculative rollback. The live-state
   skeleton derives regions, backing, spill, restore, snapshot and adoption
   from this contract; no runner writes them. Each mask use also declares
   whether indexer selection supplies it, so an enabled indexer policy
   leaves other components' causal masks intact without reading their
   private parameters.
4. **Batching capability**: which ops join rows across requests (products,
   routed experts, heads) and which stay per owner (attention over one
   request's cache, recurrences), so the wave composer can join any model.
5. **Partitioning options**: how it splits across devices (heads, columns,
   rows, experts, whole layer) and what each split communicates per step.
6. **Patterns** it takes part in, and its **CPU reference**: a slow scalar
   implementation of its fragment, the oracle for tests and ports.

### Initial catalog

What today's families use, from the source inventory of 2026-10-08 (G2,
G3, G4 = Gemma2, Gemma3, Gemma4 26B-A4B and 31B; Asst = Gemma4 assistant;
Q2 = the Qwen2 FP16 and EXL3 fixtures; Q38 = Qwen3.8 with MTP; DS =
DeepSeek V4 Flash; DSp = DSpark; Img = Qwen-Image-2.1). The last column is
what exists more than once today and becomes one component.

| Component | Used by, with variants | Implemented more than once today |
| --- | --- | --- |
| Token embedding | all; scaled by √width (G2–G4), host lookup (Q2, DS), into hyper-connection streams (Q38, DS) | host and device lookups in `model/qwen2.cc`, `engine/dsv4_plan.cc` (both retired), `kernels/image/ops.cu` |
| RMS norm | all; weighted, unweighted (DS heads), L2 (Q38 GDN), gated output norm (Q38), BF16-rounded (Img), true `(1 + w)` only in Img (GGUF folds Gemma's offset into the weight) | a `Norm` helper in every graph builder and in `kernels/exl3/qwen2.cc` |
| Norm placement | pre (Q2), sandwich pre/post with a layer output scale (G2–G4, Asst), inside the residual mix (Q38, DS), adaLN (Img) | inline per graph builder |
| Rotation | NEOX (Gemma, Q2, Img text encoder), NORM pairs with YaRN (DS), interleaved multi-section, partial (Q38), proportional frequencies (G4 global), 3-axis complex (Img DiT); base and scaling per layer type | wrappers in `qwen2_graph`, `exl3/qwen2.cc`, `dsv4_graph`; literal bases in `gemma3_graph` |
| QK norm and rotation, fused | G3, G4, Asst, Q38, DS, Img | four kernels: `ggml.rms_norm_mul_rope.fused`, `llmp.qsa.prep`, `llmp.dsv4.qhead`, `image.head_norm_rope.*` |
| Dense attention | GQA with softcap (G2), sliding ring and global layers (G2–G4), tied K=V and V-norm (G4 global), MQA with sinks and window (DS), query-only reading the target's cache (Asst), small causal (Img text encoder), bidirectional FA2 (Img) | Q2 uses shared component emission and per-operation GGML/EXL3 lowering; image attention separate |
| Owner-root attention (joined requests reading their own caches) | G2 (two owners), G3 (2–12), G4 (rewrite pass) | inline in two builders plus Gemma 4's rewrite pass (now `planner/pattern.cc`) |
| Masks | causal/ring producer (G2–G4, Q38, DS), noncausal block (DSp), host-built (Asst, Q2) | adapter per `*_plan.cc`; hand-written ring in the assistant plan |
| Sparse attention with an indexer | QSA top-k over pooled blocks (Q38), lightning indexer top-512 (DS) | top-k masks in both builders |
| Compressed KV | QSA block-key pooling (Q38), CSA/HCA gated pooling (DS) | `llmp.qsa.pool`, `llmp.dsv4.compress` |
| Linear attention | gated delta net with convolution state (Q38) | one, with fixed head count |
| Attention output gate | Q38 | one |
| Hyper-connection residual | four streams: sigmoid mix (Q38), Sinkhorn mix (DS, DSp); head mix | three kernel sets; stream init and head in both builders |
| Dense GLU | GeGLU-tanh (Gemma), SwiGLU (Q2, Q38 shared expert, Img), clamped SwiGLU (DS), GELU-tanh (Img) | image and GGML versions |
| MoE router | softmax top-8 of 128 with expert scales (G4), softmax top-10 of 512 (Q38), √softplus with selection bias, scaled (DS), token-hash layers (DS) | three routers and three plain-graph copies |
| Shared or parallel experts | parallel dense FFN (G4), sigmoid-gated shared expert (Q38), ungated (DS) | Q38 and DS copies |
| Routed products and combine | `mul_mat_id`, CUTLASS NVFP4, `llmp.vecq`, compact MMQ, D2R | four combine/reduce kernels; vecq MoE in two builders |
| Per-layer side input | n-gram embedding table with its own convolution state (Q38, layer 1), token-hash routing table (DS) | one each |
| Heads | tied or untied, final softcap (G2, G4), hyper-connection head mix (Q38, DS), selected draft heads (Q38) | per builder |
| Drafters | in-checkpoint MTP over the target's streams (Q38), companion assistant reading target KV and features (Asst), block drafter with feature injection and a Markov head (DSp) | `Inject` and `InjectWave` copies in `dsv4_graph` |
| State | F16 KV and rings (Gemma, Q2, DSp), raw plus compressed caches and compressor state (DS), QSA KV, index and block keys, GDN convolution and recurrent state (Q38), prefix KV (Img) | layout and chunk code nearly identical across `model/gemma{2,3,4}.cc` |
| Image blocks | adaLN, gated residual, 3×3 and 1×1 convolution, channel RMS norm, upsampling, flow-match step (Img) | BF16 rounding points follow diffusers; a component carries a rounding policy |

Constants that become parameters on the way: Gemma3's literal local
rotation base and query scale, Gemma2's literal softcap 50 in its owner
attention, the width whitelist of `ggml.rms_norm_mul_add.fused`, Gemma's
route/reduce shape (128 experts, top-8, width 2816), the gated delta net's
48 heads, DeepSeek's 4096×4 hyper-connection norm and the QSA dimensions.

**As built** (`src/components`, 2026-10-09). `component.h` holds the
compiled catalog (`Catalog`, `Find`): a `ComponentDef` per kind and
version with its parameters (typed, ranged, defaulted; `Params`), weight
roles with the encodings each accepts and, per instance, the roles in use
and their shapes; a per-instance `model::StateContract`; its own
`model::Batching` limits (the emitted IR nodes carry their batch ownership);
split options as data (the
roles and state tensors each divides, its collective and the bytes it
joins per step, [Partitioning](#partitioning)); the
masks it reads; `emit`, its primitive IR fragment for a step; and
`reference`, a scalar CPU implementation written from the op set's
definitions, independent of `emit`. `step.h` makes a spec usable:
`ValidateSpec` (the spec's own rules, then every component a known kind
and version with parameters in range, every role it uses bound once to a
tensor of the bound artifact in an accepted encoding and the implied
shape, no binding of an unused role, the catalog's width and layer
bounds, one stream, reads of state naming a state tensor);
`StageLayout` (a layer's contract is its components' contracts in order),
`StageBatching`, and `BuildStep`, which asks each component for its
fragment for a `planner::StepShape` and returns the verified graph with
its interface: the step's inputs (tokens, positions, the head's rows, each
owner's store cells and its read cells' positions; `InputValues` computes
them), weight leaves (one per bound tensor, so a tied head reads the
embedding's leaf) and state leaves (stage, the layer's contract tensor,
layer, owner). Masks are the framework's: per owner, before the
embedding, causal first, `kMaskBuild` over a view of the positions and the
positions the read cells hold once the step's rows are stored, with
Pad(rows, 32) rows. A state-only step (no outputs) emits only the last
layer's state writes. The catalog holds what Gemma 2 and Gemma 3 use:
`embedding.token` (rows of a table, scaled), `norm.rms`,
`attention.dense` (pre or sandwich norms, Q/K/V products, optional
per-head Q and K norms, NEOX or normal rotation at the instance's base and
frequency scale, queries scaled after the rotation and attention at scale
1 with F32 accumulation, an optional logit softcap, a ring for a sliding
window and a cell per position otherwise, F16 K and V), `ffn.glu` (pre or
sandwich, GELU-tanh or SiLU) and `head.linear` (the output rows, the
product, the stage's final softcap as scale, tanh, scale, and the
host-greedy argmax on a greedy step).

**Multi-section rotation** (slice P3b-1a). `attention.dense` takes an
optional `rope_sections` (three or four section widths in rotated pairs,
their pairs the rotation's: GGML's IMROPE, M-RoPE; the qwen35 mapping
reads `rope.dimension_sections`, transformers' `mrope_section`), only on a
plain NEOX rotation of a cached attention. Such an instance reads the
step's four-section rotary positions (`StepContext::Positions(4)`, which
the engine writes from the slot's rotary map, engine.md "Rotary
positions"): a step holding media rows (an injected segment) rotates by
`RopeMode::kInterleavedMulti`; any other step's rows are text, every
section one position, so it rotates NEOX at the first section's
positions, the same rotation with the same kernels as before (on
Qwen3.8-27B a short text chat's paid plans select the same kernel
multiset before and after, `ggml.rope.neox` and `ggml.rope_set_rows.fused`
among them; slice P3b-1a's report). Masks keep the one-section positions, the cells. QSA's fused
prep (`llmp.qsa.prep`, both schedules) turns each pair by its IMROPE
section's positions (`PackedSections`), so a media step that selects it
for this rotation is exact; an exact device mask takes the four-section
input's first section as its positions only in a step that reads block
positions (QSA's), where the engine refuses rotary maps.

The Q1 image foundation adds stateless `norm.channel`: channels occupy the
shared stream width and each pixel is one independent row. It emits
`L2Norm(x, eps) * sqrt(channels) * weight`, optionally followed by SiLU;
the denominator is `max(sqrt(sum(x*x)), eps)`, with default `eps=1e-12`.
F32/BF16 learned scales remain source-encoded and widen only as transient
operands. Output and intermediate arithmetic are F32; no legacy BF16
rounding policy is imposed. This catalog/CPU-IR foundation does not install
image GPU lowering, select a serving recipe or qualify the image pipeline.

The next Q1 component pair is `norm.adaptive` and `residual.gated`. The first
applies mean-subtracting LayerNorm with epsilon inside the variance, multiplies
by `1 + scale` (no shift), and retains the original stream as a carry. The
second adds `tanh(gate) * branch` to that saved stream. Both consume explicitly
named, matching F32 conditioning rows through the existing side-input contract;
no owner or row broadcasts are implicit. They introduce no weights, persistent
state, opcode or runtime interface. Existing image timestep projections remain
the source of dynamic modulation; they are not reclassified as static weights.
The current slice qualifies only `BuildComponent` composition and independent
scalar/primitive behavior. Main native build and all 99 affected host cases pass
on Spark B (2026-10-12); whole-stage conditioning, image GPU lowering and pipeline
admission remain open. Future wiring can broadcast per-owner
conditioning on device: this row-shaped arithmetic contract does not require
CPU expansion or extra host traffic. Legacy BF16 intermediate rounding is not
imposed; source weights remain encoded in their producer.

The spatial graph foundation uses typed WHCN graph ports instead of token
rows or a new execution phase. `BuildSpatialStep` composes the catalog's
`upsample.nearest` (factor two) and `conv.spatial` (1x1 or 3x3, unit stride/dilation,
explicit zero padding and bias), including different input/output channel
counts and ragged owner geometry. F32/BF16 weights retain their source formats;
activations are F32 without a forced intermediate-rounding policy. Its
synchronous, paid graph owner retains complete input/output dimensions and
uses the common native binding visitor for role ownership. Every supported
spatial component declares its shape, emission, reference, operand encodings,
carry geometry and temporary-storage bound through `ComponentDef::spatial`.
Stream-backed definitions choose shared layout adapters beside their arithmetic;
the spatial compiler does not recognize kind names or infer missing hooks.
The flow/VAE runtime uses stored stage wiring with explicit geometry bindings.
Import-time topology synthesis and quantized image formats remain M3.5 U8 work.

`PlanComponentGraph` is the same graph/fact-to-plan helper now used by the
existing `ComponentStepSource`; it retains actual physical alignment facts,
separate placement/alignment input sets and tensor rewrite mappings. The
spatial host controls use that helper and the existing CPU reference executor.
They add no alternate production dispatcher or backend declaration. Main native
build and all 239 affected host cases pass on Spark B (2026-10-12), including
the three spatial controls and 45 planner controls. Source quality checks and
the existing mapped DeepSeek source execution control also pass.

The next execution slice passes typed `GraphBuildIO` ports through the existing
`LowerInput`, with token/state metadata present only for token callers. The common
`BuildComponentProgram` path retains real backend selection and the read-only
validator. Spatial lowering reuses `PlanAndCompare`, the owned GGML backend,
`StepProgram` and `StepRuns`; it introduces no image-family dispatcher or fake
token shape. Existing pinned F32 convolution and nearest2 kernels consume actual
source VAE parts without mandatory legacy BF16 intermediate casts. BF16 weights
remain valid in the logical component contract but unsupported by this selected
physical convolution implementation. Nearest output coordinates are bounded to
exact F32 integer representation before dispatch.

The full main Spark A native build and 129 affected host controls pass, followed by
one actual VAE-span case: the decoder prefix at its real 64x64 geometry and a
reduced 288-channel nearest/resample span. All 4,737,024 outputs are finite and
within the predeclared CPU-reference arithmetic enclosures; both spans complete
eager execution, capture and same-selected replay. Source quality checks also pass. Whole VAE/flow/timestep composition, original-image quality, matched
speed and pipeline serving remain open; this screen does not establish a winning
whole-pipeline arithmetic policy. See the
[scoped report](experiments/m36-shared-spatial-execution/README.md).

The complete first-frame decoder composition reuses this path. Owner-local
backward value links preserve saved residual inputs without copying them or
inventing token state. Shared `residual.spatial`, `residual.upsample` and
`attention.spatial` fragments compose with channel normalization, convolution
and nearest upsampling; the existing GGML clamped-L2 kernel supplies normalization.
The source-defined gamma ranks and F32 resident weights remain intact. Logical
clamping is not replaced with RMS normalization or legacy BF16 rounding.

`VaeDecoderSpec` (since retired: the decoder is its mapping's recipe, and
tests select its components from the recipe's expansion,
`tests/support/image_recipes.h`) consumed the existing stored decoder plan and
common role visitor. Its 113 source steps become 109 components because four saved copies
are immutable aliases. GPU graph construction can explicitly omit unused scalar
reference buffers while retaining complete prepaid compiler/source metadata;
CPU reference callers keep the prior default payment. The 2x2-latent diagnostic
covers the complete 32x32x4 decoder output and a separate small source-reference
prefix. Focused native compilation and 52 host controls pass; the full main Spark B
build and 227 host cases across 17 targets also pass. The actual first-frame
case passes all 4,096 finite decoder outputs and 4,608 local source-reference
outputs, with eager, capture and same-selected replay for both programs. It
leases 486 actual source pages and keeps completion-owned programs and buffers
alive through retirement. This is not a new dispatcher, `EngineImage` admission,
image-quality oracle or comparative-speed result.

The complete timestep conditioner adds shared `projection.spatial` and explicit
bounded graph exports. Empty exports preserve the prior last-output default;
explicit exports preserve each owner's requested output order in graph identity.
`ImageTimestepSpec` binds the existing four BF16 projection roles and produces
both modulation and final scale. Resident source descriptors have checked format
and byte geometry independently of the activation-element limit. Scalar reference
callers must still prepay complete source buffers; GPU callers omit those unused
buffers without weakening source validation or activation limits.

The actual two-row program uses the existing BF16 sinusoid input boundary,
widened exactly to F32, and shared projection/SiLU operations without forced
legacy intermediate casts. Main native build and 443 host cases across 25 targets
pass. The one actual Spark B case checks all 40,960 output values at each of five
completed steps, including changed and restored inputs through the retained
capture; both branches change only for the changed row. Source weights remain
BF16. This qualifies bounded conditioner composition and execution, not full
flow, image quality, comparative speed or pipeline serving. See the
[timestep evidence](experiments/m36-shared-spatial-execution/README.md#complete-timestep-conditioner).

`ImageTransformerBlockSpec` consumes modulation in the same graph as the full
conditioner. Shared conditioning-row, concatenation, GLU and axis-rotation
fragments compose with existing adaptive normalization, products and gated
residuals. Typed extra inputs carry positions and an explicit mask; backward
links preserve each owner's original residual and requested output order.
Three existing NORMAL rotations cover the source axes. The shared GGML adapter
now selects the existing packed-F32 LayerNorm kernel and preserves learned
RMS scaling fusion, with exact operand validators and named stateless refusals.
No new kernel, family executor, token-shaped surrogate or forced intermediate
rounding is introduced.

The source-shaped block0 screen consumes13 BF16 parts and leases 308 actual pages.
Seven completed steps check both complete outputs, changed/restored timestep and
image inputs, causal text isolation and retained recording replay. All 63 affected
host controls and both actual block/conditioner cases pass. The full main Spark B
native build and 452 host cases across 25 targets pass, as do format, boundary,
header and REUSE checks. The model binary is byte-identical to both actual cases.
The reduced independent reference covers complete block math;
the actual-size screen establishes finite execution and same-selected replay,
not full-size reference quality, full flow, comparative speed or serving. See
[block evidence](experiments/m36-shared-spatial-execution/README.md#conditioned-transformer-block).

The whole denoiser mapping composes 563 shared components: zero-centered learned
RMS and GELU text projections, image projection, all 32 existing blocks, image-row
selection, first-timestep final modulation, output projection and `latent + dt *
noise`. Generic row-axis concatenation, slicing and scaled residual fragments use
ordinary typed ports and produced carries. The former incidental 256-component
limit is replaced by the spec/value-ID limit and prepaid metadata; per-tensor
activation limits are unchanged. Full decoded-reference requests still pay the
existing conservative aggregate bound before any payload copy. Reduced
independent host equations and the full main native/455-host check pass. The actual
297-part BF16 source executes all 32 blocks and both output ports: seven completed
steps check 3,584 finite values and 1,792 Euler contributions, including changed
and restored inputs through retained capture. The conditioner and single-block
regressions also pass. This does not admit `EngineImage` or establish same-source
image quality or comparative speed.

The complete shared image adapter now consumes the native 36-layer text graph,
two full 32-block flow/Euler steps and the complete first-frame decoder through
ordinary typed programs. `ProgramLifecycle` owns the common measured envelope,
binding/coverage, plan charge, launch and `StepRuns`; both `ModelRunner` and
`EngineImage` use it without changing token slot state or cache identities.
Image stage inputs and outputs occupy explicit stable device ports. Handoffs run
in the same current-closure leased job after the stage launch, and positive
completion precedes lease refresh or publication. Plan protection spans lookup
through handoff; unknown completion prevents continuation/reclamation and retains
the complete enclosing owner. Successful `Finish` permits a new generation on
the retained plans, restoring the initial latent only then.

The internal source factory preserves BF16 text/flow and F32 decoder weights,
with source-derived construction payment before building and measured complete
stage admission before loading weights. The 1024×1024 diagnostic passes two
complete generations within the unchanged 48GiB node cap, following a full native
build and 197 affected host controls. cuBLAS validation now follows element
alignment, actual 64-bit batch offsets and bounded conversion launches rather
than inheriting MMVF/MMF paired-load restrictions; those kernels keep their
original checks. This historical screen left reference quality and ordinary
source preparation open. The later internal Server route completes request
preparation and one retained-reference quality screen (37.059 dB/.99041), while
a coarse 5.991× slowdown blocks public migration. Broader image workloads and
the matched speed gate remain separate; see the
[ordinary service result](experiments/m36-shared-spatial-execution/README.md#ordinary-installed-source-image-service). See the
[complete generation evidence](experiments/m36-shared-spatial-execution/README.md#complete-shared-image-generation).

For single-owner causal prefill, `BuildStep` also uses the planner's
backward window calculation for a suffix of MQA layers sharing compressed
state. The source writes every compressed KV and index key before cutting
its query stream. Each consumer retains its requested rows and window
dependencies. All-row taps prevent cuts through the tapped layer. Scoring,
injected drafters and multi-owner steps retain full width. Chunk-end state
is already exact under default pruning. Callers can explicitly opt out of
pruning with `StepOptions::snapshot_boundary`. The optional
`StepOptions::yoco_keep_rows` cap respects
requested outputs and the window needed by the next decode. This
approximation defaults off.

Above the configured candidate budget, the source indexer publishes a
per-query mask from block maxima, always including the last visible block.
Later independent indexers apply it before cell selection. They and layers
that reuse their IDs also apply it to the final attention mask so a partial
block cannot promote excluded cells. The graph still computes
dense scores before masking. Sparse scoring and device qualification remain
open.

The head reads only the step's output rows, so `BuildStep` narrows (slice
G1b): with a head, the stage's last component that mixes rows (a
definition's `row_local` false; `attention.dense`, whose `narrows` says it
can) gathers its output rows after the last of its own ops that mixes
rows (the projection's and the residual's rows, after the output
product), and every later component, row-local, runs at the outputs'
width, the head gathering none (`Fragment::narrow` and `narrowed`): the
builders' `narrow_final`, which the runners' `frontier_head` builds and
serving keeps on. Gemma 4's `ffn.moe` and `scale.learned` are row-local
(the 26B-A4B and 31B narrow after the last layer's attention, as the
builder's `narrow_final` does); `attention.borrowed` narrows as
`attention.dense` does (its emit is the same), but a head of every row
(`head.linear` with `gather` false, `ComponentDef::gathers`) has nothing
to narrow to, so a drafter's stage never narrows. A target's tap write
(below) stores the narrowed stream's rows directly: after the narrowing
they are the output rows, in segment order. The M3 Gemma 4 runner turned
`narrow_final` off when it retained features, because it keeps every
row's; the components' tap keeps only the output rows' and narrows. A
state tensor's cell is the format layer's
(`model::CellBytes`), its leaf a block encoding's whole blocks where an
alias opts into a lossy cache (D-108; F16 by default, with an explicit bounded Q8_0 opt-in).

Each fragment records today's builders' nodes in their execution order
(GGML's `GraphOrder` over their outputs: V's product before K's, the gate
before the up product, each owner's K and V stores before its attention,
the owners' outputs joined after the last one's attention), with the same
types, extents, view strides and arithmetic parameters; a CPU test
compared the Gemma 2 and Gemma 3 steps with `BuildGemma2Graph` and
`BuildGemma3Graph` node for node (`components_order_test`, deleted with
them in slice G1d), with host and device masks: every
node's sources, the leaves among them by what they are (the weight
resource, the layer's, owner's and tensor's cache, the step input), and
each mask's window (and the device producer's rows, capacity and
context). `BuildStep` refuses a ring that wraps with fewer than rows +
window − 1 cells (its stores precede attention, so a smaller ring would
overwrite positions its first rows still see), except a plain window ring
(`attention.dense`, slice RingW): it holds its window and a bounded slack
(`model::RingSlackRows`: min(chunk, max(1,024, the stage's widest
bidirectional span, D-129's media rows)), not window + chunk, so a decode
reads a window-sized ring whatever the prefill chunk. A segment of more rows
than `cells − window` whose read wraps stores, then attends, one sub-segment
of that many rows at a time (`StepContext::SubStoreCells`, `SubMask`: a
host mask of the cells' positions once the sub-segment is stored, with its
rows' spans); the GGML lowering keeps IR node order, and lane ordering and
fusions keep a cache's store after an earlier read of it. A prompt chunk
starts at an image span that would cross a sub-segment's end
(`Llm::PromptSession::PlanRows`), so a span is never split. A ring a later
layer of its stage shares (Gemma 4 E2B/E4B) keeps window + chunk: its
reader attends after the owner stores the whole chunk. What a
fragment does not express, for the lowering and the patterns:

- **Masks.** `kMaskBuild` reads the cells' positions as an input; GGML's
  producer (`llmp.gemma4.mask`) derives them from the ring's capacity,
  the window and the context limit, which the lowering takes from the
  step's input table (`StepInput::cells`) and the layout. A host-mask
  build evaluates the producer and its positions view on the host. The
  32-row mask padding is GGML's flash-attention tile (`GGML_KQ_MASK_PAD`).
- **Attention reads its cache leaf**, not the store's output: the stores
  precede it in node order, as the builders' expanded list orders them.
- **Weight over-read** (`MarkRowPaddingReadable`) is the format layer's
  readable rule, not a graph property.
- **The builders' options** are patterns and selection, not fragments:
  shared Q8 preparation, grouped KV stores, the fused norm forms and owner
  attention (owner decode and owner and flexible owner prefill, bounded
  roots, Gemma 3's four-root carriers) are the planner's (above); the
  narrowed final layer is the framework's (above); device masks are the
  lowering's (above); the diagnostic scopes (`first_layer`,
  `layer_count`, `hidden_input`), the matched controls (`frontier_head`,
  `owner_prefill` or `flexible_owner_prefill` off, `bounded_whole12`) and
  the copying packed prefill are not ported. The owner-attention kernel's
  literal softcap 50 is an implementation's limit its capability checks
  against the node's `softcap`.
- **Batching.** The primitive graph joins any rows of up to 16 owners
  (attention per owner), so the components declare no limits of their
  own; the owner-root forms (one-row decode of up to twelve owners in
  groups of four, equal-row prefill of two) are the pattern's, which
  leaves any other step's attention per owner.

**Gemma 4** (slice G2a, 2026-10-09). `attention.dense` gains optional
forms, each off by default: `kv_tie` (V is K's product before K's norm
and rotation; the layer has no V weight: Gemma 4's global layers),
`v_norm` (an unweighted RMS norm of V's heads) and `rope_freqs` (role
`rope_freqs`: per-pair frequency factors dividing the angles, op.h's
`t / freq[i]`: the global layers' proportional rotation, one table the
layers share); a query scale of 1 emits no node. Head dims, KV heads,
windows, rotation dims and bases are per-instance parameters, so the
local (D 256) and global (D 512) layers differ only in data.
`attention.borrowed` is the same attention for queries only over another
stage's K and V: its contract names the target's tensors
(`borrowed_from_target`, `target_layer`), it stores nothing, and its
masks read the cells frozen (`CellKey::frozen`: the positions before the
segment's, so a draft row sees only its target's committed positions).
`scale.learned` is the layer output scale. `ffn.moe` is the routed block
with a dense GLU beside it (placement `parallel`: Gemma 4 26B-A4B's), its
route and reduce shapes parameters (`experts`, `used`, `expert_hidden`,
`normalize`, `expert_scales`, `stacked` gate-up arrays); its fragment is
built of three pieces with their own scalar references (`moe.h`: the
router, emitting `ir::kRoute` after Gemma's scaled-norm router input; the
routed experts' `kMatMulId` products, GLU, each slot's expert scale
gathered as the builders gather it (the scales' rows repeated a row each,
then each row's selected ones: slice G2b) and the ordered
`kExpertReduce`; the gated feed-forward product `ffn.glu` shares), and
it splits by whole experts or by hidden columns. Column shards take the
same range within both bands of a stacked gate/up projection. `embedding.projected` is the
assistant's input: its target's token table's rows (a weight of another
stage's artifact, `WeightBinding::stage`, with the target's `WeightRef`)
beside a feature (a step input, `InputKind::kFeatures`, which the engine
binds: the target's tap for a unit's first pass, the drafter's last
feature after), projected to its width; its state is the tap ring the
target writes (`target_writes`, kPositionRing of `tap_cells` cells by
position, at least a verify's rows: the runner refuses a narrower one).
A sliding-window cache truncates a verify's rejected rows (slice G2c;
before, no verify could write it): its ring holds a verify's rows beside
its window (RingW: a verify of more rows than `cells − window` is refused
when the model is built), so a later query's mask puts a rejected row's
cell, and the older position it overwrote, outside its window. `head.linear` gains `gather` (false: every row an output, a
drafter's) and `features` (its rows projected to its target's width:
`StepGraph::features`, the next pass's feature).

The spec's reads link to the contracts (`ValidateSpec`): a borrowed
tensor needs a state read of its name and the target's tensor of that
name in its target layer with the same kind, cells, window and cell
bytes; a tensor the target writes needs a tap read of its name, a final
norm's tap of the target's width in F32; every read must be used; only a
drafter reads, and only its target (the spec's first stage). A target's
step with outputs writes each tap a drafter reads: the final norm's
output rows (the narrowed stream itself where the step narrowed),
stored per owner with outputs at their positions' cells of the
drafter's tensor (`InputKind::kOutputCells`), which needs the drafter's
layout (`Bindings::stages`). `CheckStateWrites`, run on every built step,
refuses a store into a borrowed tensor or into another stage's tensor
that is not a tap its target writes. The GGML lowering takes the new
inputs and frozen masks (slice G2b, above).

The structural comparison (`components_gemma4_order_test`, deleted with
the builders in slice G2d) held the
26B-A4B and 31B steps to `BuildGemma4Graph` with its default options
but `narrow_final` (the components narrow) and
the assistant's draft steps to `BuildGemma4AssistantGraph`, node for
node, with host and device masks. What differed: the router's selection
and the experts' reduce are the composite ops their GGML runs decompose
to (soft_max through the weights' reshape; the two products by each
slot's gathered scale and weight, the slot views and the ordered adds),
compared by position, outside sources (the reduce's ids aside) and
parameters. Not compared: the builders' options (the Gemma route and
reduce fusions, owner-root attention and common-width reads,
rope-store, shared Q8 inputs), which are patterns and selection, held
to the builders by the lowering's comparison (slice G2b, above).

**Qwen3.8** (slice G3a, 2026-10-10). The framework gains what the
hyper-connected, partly recurrent stage needs. A stage of several
streams carries its residual F32 [width, streams, rows] beside the
stream a block reads: its mixing component (`ComponentDef::mixing`,
`residual.hc`) repeats the embedding's rows into every stream (an
embedding may return the streams itself: `embedding.mtp`), a fragment
reads and returns the residual and a carry (`Fragment::residual`,
`carry`: what a mix hands the combine after its block), and the final
norm may gather the output rows itself (`FragmentOut::narrowed`).
`hc.mix` (each stream RMS-normed, the streams as one row times the norm
weight, the low-rank sigmoid gate, the gated streams' mean) and
`hc.combine` (the block's output added to every stream, weighted by
2 · sigmoid(inject · xn / streams)) wrap each block; `hc.mix` with
`inject` false is the head's mix. Side inputs are components of their
own (`ComponentDef::side_source`, numbered after the embedding):
`side.ngram` gathers each row's `heads` rows of its table (a role read by
rows on demand, `WeightRole::rows_on_demand`) at rows the engine computes
from the token history (`InputKind::kSideRows`, `ComponentDef::side_rows`:
llama.cpp's n-gram hash, equal to `Qwen38PleRows`), and exactly one
component of each layer it lists reads it (`side_input`: `residual.ple`,
the n-gram block before the layer's first mix, which adds to every
stream). A side input that reads the stream as well as its table
(`side_reads_stream`: Gemma 4 E2B/E4B's `side.per_layer`) may also mark
`side_media_rows`: an injected encoder row (its history a media key)
then reads the `media_token`'s table row and its own injected stream, as
HF's `Gemma4Model` reads `pad_token_id`'s (the mapping reads it from the
checkpoint: GGUF `tokenizer.ggml.padding_token_id`, HF
`text_config.pad_token_id`; 0 where undeclared; a negative id or one past
the table's rows refuses). Only such side inputs may sit
beside injected rows (slice P4b). Three cell rules join the contracts' (`CellKey`): fixed state
(one cell a request rewritten whole, stored at `StateRow`), a cell per
block of positions (whose held position is its last once complete), and a
cell per chunk row (a drafter's streams, the rows before the chunk
first); positions may come in several sections (a multi-section
rotation's) and blocks' first positions are an input
(`kBlockPositions`). `attention.gdn` is Gated DeltaNet: the qkv, gate,
beta and alpha products, the causal depthwise convolution over its fixed
history and SiLU, q and k L2-normed (rms_norm at eps / d, scaled by
1 / sqrt(d)), `kGatedDeltaNet` over the fixed recurrent state, the gated
output norm and the output product. With the `gdn.value_heads_tiled` fold
its value head h reads key head h % k_heads; without it the value heads are
in the checkpoint's key-grouped order and h reads key head
h / (v_heads / k_heads), q and k repeated in place before the recurrence
(F17c: an import whose GDN parts no head permutation moves keeps that
order, below). The default requires `ssm.a_neg_exp`; explicit
`a_log=true` instead requires that fold to be absent and computes the negative
exponential in the graph. `attention.qsa` is QSA: the
indexer's raw keys stored F32 a cell per position, the gated query, K and
V products, per-head norms and the interleaved multi-section rotation,
F16 K and V; past the budget the primitive fragment pools every block of
the read cells each step (mean, normed, rotated at the block's first
position, BF16), scores them against the indexer's BF16 query
(`kIndexScore`, the token's own block kept by a 1e9 bias over the blocks'
held positions), spreads the scores over the cells under the causal mask
and keeps the best min(read, budget + ratio − 1) cells (`kTopK`) as a
-inf mask whose `n_kv_max` promises that width; its contract holds the
BF16 block keys (`indexer_blocks`, a cell per block) for implementations
that keep them (`llmp.qsa.pool` writes each once), which the primitive
fragment never reads or writes; `rollback` is `snapshot` for a target and
`truncate` for an MTP drafter, whose catch-up rewrites its caches.
The HC mixing norm, QSA/indexer norms, PLE norms and convolution, MTP input
norms, and GDN's dt bias, A, convolution and output norm admit F32 or BF16.
Their immutable weight leaves keep the source encoding. A fragment lazily
converts each BF16 role once into joined F32 graph storage and reuses that
transient value across owners; the planner charges its ordinary activation
placement: E BF16 source elements remain 2E resident bytes, while their
conversion produces 4E logical transient bytes before placement alignment.
Logarithmic A uses ordinary F32 exp/neg operations there too.
No converted value becomes a resident weight or a persistent decoded cache.
The optional `norm_zero_centered` parameter adds one in F32 to the sigmoid
HC mixing norm (including the final head), all four QSA/indexer norms,
PLE's key/query/convolution norms, and the two MTP input norms. It defaults
false; true refuses an already-recorded `norm.plus_one` fold and is not
supported by Sinkhorn or GDN. Each affected role lazily shares its widening
and one joined F32 scale-bias result; raw and transformed cache entries are
distinct. The offset adds 4E logical transient bytes before placement
alignment; BF16 additionally needs its 4E widening, with no resident growth
or BF16 roundtrip. This is a component operand contract, not ModelOpt
normalization, publication, runtime admission or matched GPU evidence.
Existing F32/default graphs retain their lazy weight lookup order. This
component contract does not authenticate any MLX converter convention or
admit an MLX artifact; source normalization, norm/head-order authentication
and its gate remain separate. Initial BF16/logarithmic-A native checks passed
24 component and six structural lowering controls, with no skips; ten
historical F32 graph digests match the unchanged parent. These are scalar-reference and structural
lowering results, not new GPU arithmetic or MLX execution evidence.
N3b2b's zero-centered norm checks passed independent review, 36 focused
native controls, and the unchanged ten historical F32 graph digests. Its
isolated final checks passed 2,567 native and 2,016 CPU cases with zero
failures or skips, plus format, boundary, header and REUSE gates. Final main
checks passed 2,582 native and 2,027 CPU cases, 36 integration controls and
135 model/timing cases (182 raw GoogleTest runs), with zero failures or skips.
Source, recipe and model-binary guards passed, as did the quality gates.
These regression checks do not extend source or GPU arithmetic qualification.

`ffn.moe` gains placement `none` with the router over the stream itself
(`router_input` `stream`), per-expert projection scales (gate, up and down
roles; down's applied in the reduce) and the shared expert behind its
sigmoid gate (`shared_gate`: SumRows of the stream times the gate's row).
It also supports `hidden = 0` (routed-only MoE without a shared expert, where
no dense GLU is instantiated) and `placement = "pre"` (pre-norm MoE with residual).
`embedding.mtp` is the MTP drafter's input: its target's token row,
normed and projected, added to every stream of the feature it reads (its
target's last layer's streams, or its own last pass's), the feature
normed over its streams together and each stream projected; its state is
that tap, a cell a chunk row its target writes every row of.
`head.linear` gains `selected` (role `ids`: its rows' token ids, the
greedy pick mapped through them) and `embedding.token` emits no scale of
1.

A verify cannot rewrite fixed state (`Rollback::kCommit`): in a verify
step (`StepContext::phase`) `attention.gdn` and `residual.ple` read their
state, write none, and save each row's convolution input, convolution
output, gate and beta (`StepContext::Save`, `StepGraph::saves`); the
commit of each owner's kept rows (`BuildCommit`, from `ComponentDef::
commit` fragments over `kCommitRows` inputs the caller binds to the
saves' first rows) leaves the state those rows alone would have, bit for
bit on the reference executor; `BuildStep` refuses a verify that writes
its stage's commit-rolled state. A step's state leaves say whether a node
reads them and a store writes them (`StepState::read`, `written`), and
`CheckStateWrites` refuses a store into a weight, a borrowed tensor or
another stage's tensor that is not a tap the step writes (a store into an
activation, a mask built by stores, is the step's own). Taps may be a
layer's output or its streams (`TapPoint::kStreams`, F32 streams times
width, written every row after their layer, which the MTP drafter reads),
and reads reach any earlier stage (its target, or the drafter before it
in a cascade), each name of one stage.

The structural comparison (`components_qwen38_order_test`, deleted with G3d
once the migration passed) held the target's steps, from a GGUF import's tensors and the ModelOpt import's
with GGML-layout experts, to `BuildQwen38Graph`'s unfused form node for
node over five one-owner prefill and decode shapes below the indexer's
budget (the unfused form builds one sequence; its selection rounds in
F32 where the components round as the fast form's kernels do, in BF16).
The selection, the MTP drafter, verifies with their commits and several
owners are held to the components' references here, and to today's
runner by G3b's lowering. What differs: GGML's graph order visits the
n-gram layer's history, value and key products before layer 0's shared
expert and combine (the comparison allows reorders only within that
window: the lowering's order, G3b); the builder's MXFP8 dequantization
nodes are the products' operands; the GDN's per-segment views and the
shared gate's row trick (a reshape and `get_rows`, where the components
multiply and sum) compare by alias; the builders' host masks and the
convolution's padding past 32 rows are the lowering's. The fast form
(`llmp.hc.*`, `llmp.gdn.*`, `llmp.qsa.pool`, `.topk`, `.attn`, the MXFP8
tensor-core products), the default planning policy and the lowering of
the supported new inputs and cell rules are
slice G3b's (as built: [the graph IR](#the-graph-ir)); the runtime's
on-demand n-gram binding, commit execution and chunk-feature staging landed
in G3c1. G3c2a adds an opt-in durable pending interval and prompt companions;
serving recipes and the migration gates remain G3c2's.

**DeepSeek V4 and DSpark** (slice G4a, 2026-10-10). Four new kinds and
extensions of three, each with a CPU reference independent of its
fragment (`components_dsv4_test`):

- the Sinkhorn hyper-connections are `residual.hc`, `hc.mix` and
  `hc.combine` with `mix` `sinkhorn` (G3a's sigmoid mix unchanged):
  the streams normed as one row, their product with `fn` split into pre
  weights (sigmoid plus `hc_eps`, summed by `kHcPre`, then the block's
  own input norm, `post_norm`), post weights and the streams² Sinkhorn
  combination (`kHcMix`, `iterations`); `hc.combine` is `kHcPost`. A mix
  now returns two carries (`Fragment::carry2`: post weights and
  combination), and a fragment learns whether a later component reads
  its carry (`Fragment::carry_needed`): a state-only step's last layer
  emits no combination;
- `attention.mla` is Multi-Latent Attention (DeepSeek-V2/V3, Mistral
  Small 4, GLM-4.7-Flash, Kimi Linear). With a latent cache (`cache`
  `latent`, or `split_kv_b`) each cell holds the normed latent and the
  rotated rotary key; decode, verify and row-invariant steps attend in the
  **absorbed** form (queries through W_kb into the latent, one KV head of
  K kv_lora + rope and V kv_lora: `ggml.flash_attn_ext.mma_mla` at 576/512
  and 320/256). A prompt segment may take the **expanded** form instead
  (slice MLA-MHA, [report](experiments/m35-mla-mha/README.md)): the read
  cells' latents through kv_b into per-head K_nope and V (split k_b read
  transposed, a quantized one decoded to F16 first), the rotary key
  appended to every head, then plain multi-head attention at K qk_nope +
  rope, V v_dim (vLLM's, SGLang's and ExLlamaV3's prefill split). The
  segment's form follows `StepContext::mla_prefill`: the pattern option
  `mla_expanded_prefill` (default on) lets `components/mla.cc`'s measured
  table `kExpandedPrefill` choose by device architecture, MLA geometry,
  the segment's rows and its read cells (never extrapolated); disabled,
  the absorbed form everywhere; the opt-in `mla_expanded_always` (a
  diagnostic, also `LLMP_DIAGNOSTIC_MLA_PREFILL`) takes the expanded form
  wherever eligible. The expanded form's bytes for a segment (`ExpandedBytes`:
  a head group's kv_b columns and K/V, the read latents in F32, the whole
  query, the per-head outputs, the step's decoded k_b/v_b copies) are held
  to 1.5x the absorbed form's query, latent attention and projected output
  (`ExpandedBudget` over `AbsorbedBytes`, slice GLM32K; up to about 1.75x of
  that form's peak transient at GLM-4.7-Flash, 1.65x at Mistral Small 4, a
  few hundred MB a 4,096-row step, measured at 1.00-1.01x of main's
  whole-process peak, D-085's memory check): the heads run in the largest group (a divisor of the heads)
  within it; no group fitting keeps the absorbed form, and a step mixing
  both forms must also fit both queries (else one head a group, else all
  absorbed). Segments of both forms in one step project the
  absorbed ones through W_vb before the join;
- `attention.mqa` is DeepSeek's attention in one kind, chosen by
  parameters: the low-rank query with per-head norms, one K=V head, YaRN
  NORM rotation of the tail (`defs::YarnRotation`, the angles as GGML's
  kernel forms them) and the inverse rotation of the output, learned
  sinks, grouped low-rank output; the window cache a ring, a cell per
  position (`cache` `full`, today's `Dsv4Window::kFull`) or a drafter's
  injected ring; with a `ratio`, the gated compressor (CSA, with
  `overlap`, and HCA) pooling into the compressed cache through
  `kPool`, and with the `indexer` the lightning indexer (its own
  compressor, the Hadamard rotation, `kIndexScore` and the top 512
  through `kTopK`, a −inf fill with zeros stored at the selected cells);
- `ffn.moe` gains the `sqrt_softplus` router (with `router_bias`, F32
  accumulation, `route_scale`), the `hash` router reading a per-layer
  side input, and SwiGLU clamped at `limit` (`silu_clamp`; the shared
  expert's `shared_limit`); `side.hash` is that side input, each row's
  token's row of its table (`ffn_gate_tid2eid`, a rows-on-demand role,
  resident since it is smaller than its row reads' landing);
- `embedding.inject` is DSpark's input: its target's token rows, scaled,
  in its own steps, and in its target's its injection
  (`ComponentDef::inject`, `inject_reads`, `inject_rows`): the taps it
  reads (`TapPoint::kStreamMean`, the mean of the target's streams
  entering each named layer) joined per row, each segment's last rows
  projected by `fc` and normed; each `attention.mqa` with an injected
  cache then writes its ring from that input. `BuildStep` runs every
  injection after the target's head, as llama.cpp's graph does, and a
  drafter's injected tensors are taps its target writes;
- `head.linear` gains the Markov head (`markov`: each row's logits
  biased by `markov_w2 · markov_w1[previous token]`, the chain run per
  segment) for a drafter's head of every row.

The compressors need inputs and cell rules of their own: rings of recent
positions (`CellKey::recent`, read whole and kept as their last rows),
compressed caches a cell per block of positions (`CellKey::positions`:
their read width follows the segment's end, not its read cells), and the
host-built inputs `kPositionPhases`, `kKeptRows`, `kKeptCells`,
`kPoolReads`, `kBlockCells`, `kBlockStarts` (`PlanCompressor`, a port of
llama.cpp's `dsv4_build_comp_plan`, equal to `Dsv4CompressorPlan`) and
the constant `kHadamard`. A component's weight formats need cover only
the roles it uses. The mapped layouts are today's `Dsv4State` (both
window modes) and `DsparkState` byte for byte.

The structural comparison (`components_dsv4_order_test`, deleted with G4d
once the migration passed) held the target's steps to `BuildDsv4Graph`'s reference form (`fused` false:
llama.cpp's graph) node for node over one-owner prefill (7 rows; 64 after
300 with two outputs; 130, an HCA block), decode, greedy decode,
state-only and an injecting chunk, and DSpark's draft block to
`BuildDsparkGraph`. The routing, the experts' reduce and the pooling are
composite ops compared as the run of nodes each decomposes to. Out of
order by design: each attention mix's carries (post weights and
combination), made right after the mixing product where the reference
form makes them just before their combine (its FFN mix already records
them there), eight entries a layer, the hash layers' lookups, made as
side inputs after the embedding, and views of leaves (weights', a
compressor's ring), which compute nothing: 388 entries of a target step (380
state-only), 24 of the draft block, each checked to be one of those. The
reference form builds one owner only (`BuildDsv4WaveGraph` and
`BuildDsparkWaveGraph` are the fast plan alone) and its verify is the
row-invariant plan's (D-092), so several owners' waves, joined draft
blocks and the verify are held to the components' references here and
compared numerically by G4b's lowering against today's runner.

G4b1 adds the position-derived dimensions to the shared plan key through
component callbacks: each owner's compressor block count and compressed
read width. Positions remain input data; advancing them with unchanged
dimensions reuses the plan, including lookahead and capture decisions.
Fragments, scalar references and keys derive compressed reads from the
state contract's cell padding (256 in production), independently of the
outer raw read alignment. Contract-backed ranges cover those views even
when joined raw reads align to 2,048 cells. A plan key holds a segment's
past only through these words, so `components_test`'s
`EmissionDependsOnPastOnlyThroughShapeParameters` emits every catalog
component at each past its case's read cells allow and fails where two
pasts with equal words emit different graphs or step inputs: a component
whose emission depends on the position must declare it here.

The GGML primitive lowering now stages the typed compressor inputs and
Hadamard constants, builds compressed masks on the host and ahead masks
on either the host or device, and lowers offset/inverse rotations. Its
registry declares the existing top-k, same-type half mask add, indexer
and F16/F32 conversion operations. The indexer's decomposition explicitly
widens a half mask before its F32 add; it also lowers with the native
indexer disabled. Structural checks cover target and draft steps and
validate the newly selected operations' launch constraints.

G4b2a adds four opt-in local patterns, disabled by default:
`dsv4_qhead` (F32 head norm and tail RoPE), `dsv4_compress` (source assembly
and pooling), `dsv4_hc_pre` (the full Sinkhorn carry), and `dsv4_hc_post`
(the post's streams and flat F32 norm). They authenticate the primitive
formula, complete parameters, ownership and intervening writes before
selecting existing helpers. HC pre exposes packed post and combination
carries through explicit copies of the helper's pitched tail; placement
funds its entire blob, mixing partials and both copies. HC post requires
packed boundaries, so strided inputs retain the primitive path. The mix
weight stays in F32, F16 or BF16 through the format layer.

Compressor dummy rows are literal zero/-infinity fills, independent of
masked state scores. Pooling's primitive decomposition clamps softmax
probabilities to [0,1]: GGML CUDA's fminf/fmaxf clamp converts its
all-masked NaNs to the IR's zero probabilities. The existing compressor
helper preserves zero-probability multiplication of nonfinite values,
including NaNs, while retaining its finite-value arithmetic. Its computed
read indices must come from the typed owner/ratio/ring contract; launch
checks bound both the channel and block grids.

These local forms have structural checks over target and draft fragments,
scalar definitions, and GPU operand comparisons against their existing
helpers, including capture replay and unequal owner carries.

G4b2b1 adds `state_bank_attention`, also disabled by default. It removes
only a whole raw F16 cache plus compressed-prefix concatenation and its
K/V permutations. The original query view, IndexScore, TopK, masks, sinks
and every Attention parameter remain unchanged. A retained copy or view,
an intervening write through either state root, a partial raw prefix or an
alignment gap keeps the primitive copy. Query views of joined projections
retain their exact offsets and strides; both banks belong to one owner,
stage and layer.

`model::ContiguousStateSpan` derives adjacency from the actual state layout
and rejects overlapping allocations, borrowed items, gaps and overflow.
`PlanOptions::state_spans` and the lowering receive the same immutable
facts. With this opt-in enabled, the component source adds its exact
layout identity to the plan key and checks supplied item addresses share
the declared region base. Lowering independently checks the bound virtual
addresses and reports the entire bank interval as state use. It changes
neither layout alignment nor backing: those reads must fit the existing
`UsedThrough` closure. A native recipe declares `needs_state_span` in its
capability and identity; queries without proof cannot select it. The typed
formula still has its ordinary Concat/Permute/Attention decomposition,
including requested F16/BF16 output conversion; the native recipe returns
F32 and retains the existing flash-attention recipe and parameters.
Structural checks lower the target's CSA/HCA banks with unequal owners and
2,048-cell raw alignment. GPU operand tests at D256/D512 compare the bound
span bit for bit with the primitive copy, including nonzero layout offsets
and persistent capture replay after query, mask and state changes.

The Lid indexer transfer remains G4b2b2. Hiding TopK IDs behind the final
mask does not establish equivalence of the selected cells. For example,
with one visible cell, top-1 and masked scores `[NaN, -Inf]`, the scalar
TopK definition selects the unseen `-Inf` cell and the causal mask leaves
none selected; a helper searching only visible cells selects cell zero.
The visible NaN can arise from two heads weighted +1 and -1 whose positive
dot products are both infinite. Finite rounding also needs an explicit
oracle: a scalar query `[1.0001f, 1.0f]` with keys `[0,1]` and `[1,0]`
selects cell one, while rounding the query to F16 ties both at one and a
lower-index tie rule selects cell zero. This latter witness compares
scalar policies, not measured CUDA recipes: the existing native IndexScore
also rounds queries to F16. No Lid capability or changed TopK semantics
is introduced by the bank form.

Default policy, broader same-quantized-reference quality and performance remain open.
The shared selected-product row-layout slice removes logical batch-stride
ordering from the decoder adapters, with one checked physical-span proof for
capability and binding. Interleaved activation groups keep their actual
strides. Its [bounded scope and results](experiments/selected-product-rows/README.md)
pass 21 native focused controls and six legacy regression triplets; multipart
flat-weight regrouping and the existing Q8-only fused output-A kernel remain
separate work.

G4b2c ports output-A and product policies after G4b2b2, executing all selected
contributions and preserving same-implementation state, rollback and replay.
Legacy bit parity is historical diagnostic evidence, not the prospective
acceptance rule; a blanket row-invariant verify recipe is not required.
Owner-safe verification protects each owner's inputs, selected contributions
and state. Unfused/fused/legacy score comparisons describe numerical relations;
they do not force one recipe solely to reproduce another's bits. Exact source
representations, declared precision conversions, masks for the actually selected
IDs and same-implementation restore controls remain required. The engine's
binding of the hash rows and injection's features, and its complete setup and state-lifecycle
integration, are G4c's. Expert
parallelism with as many experts as devices (`partition.cc`) is not
reachable for DeepSeek on two Sparks (256 experts) and is left as it is.

G4c1 now executes the complete fixed prepared DeepSeek target through the
shared component factory, Llm and ModelRunner, including checked token-hash
rows and the actual compressor inputs. Construction is prepaid before parsing;
the reader uses unused space in the existing compiler allowance rather than
adding another charge. State-only prefill retains all persistent state writes
and omits the dead final expert products (126 live expert arrays versus 129
with a head), without forcing work to match another implementation.

The Spark B screen passes 18 finite complete heads and nine snapshot-restored
rows at frontier 2568, with actual setup below the unchanged 110 GiB cap and
6 GiB physical margin. Full native build and 307 affected host controls pass.
It uses ordinary full expert residency, not selected-only admission. Broader
same-quantized-reference quality, durable restart, production serving and the family
speed/swap gates remain open ([target evidence](experiments/m36-dsv4-target/README.md)).

G4c2 composes the fixed DSpark companion through the same factory and existing
block-drafter policy. Actual target steps retain the three injection writes;
the existing synchronous proposal counts require every requested block to
complete, so falling back silently to plain decoding cannot pass the screen.
The exact two-stage domain, depth three and short-tail shapes remain bounded.
No observer, test-only orchestrator or alternate execution path is introduced.

The full main native build and 308 affected host controls pass. Both actual
snapshot continuations complete seven steps, 17 proposals and one accepted draft,
with 18 finite complete target head rows and nine restored rows at frontier 2568.
Measured setup pays 117,595,233,088 bytes, leaving 516,367,552 bytes below the
unchanged 110 GiB cap; the 6 GiB physical margin also passes. This measures
composed fit and continuation, not serving speed or reference quality.
Full draft-head finiteness, durable restart, selected-only paging, production
serving and matched family gates remain open ([DSpark evidence](experiments/m36-dsv4-target/dspark.md)).

### Owned execution configuration

A required component source retains the native backend's immutable device and
explicit tuning facts. Tuning names are owned, and entries include physical
rows, K, N and output encoding. They never replace operand, stride, alignment,
selected-expert or capture checks. Backend construction retains each compiled
source's existing exact device-qualified pins; it invents neither tuning records
nor family policy.

Component planning receives conservative alignment facts for single-part weights
from their actual nonzero virtual reservation addresses, keyed by the complete
weight binding and part role. The source checks power-of-two alignment and
address divisibility in both measurement and bound lowering, and preserves
semantic root identity through rewrites. Multipart logical roots remain unknown.
These facts do not select a numerical policy: the joined BF16 vector capability
still requires an explicit matching physical-shape and F32-output tuning record;
ordinary untuned products retain their existing selection.

The declaration uses the qualified installation's compiled source/module/SDK
and effective build recipes, actual device architecture, CUDA driver API and
runtime versions, cuBLAS/Lt versions, and queried math, pointer, atomics and
workspace settings. It assumes the qualified pinned installation and no hostile
mutation of running code. Runtime versions alone do not authenticate an arbitrary
installation. There is no runtime library hashing, loader-object attestation,
selected-SASS extraction or recursive compiler-invocation prerequisite.

Runner setup maps the paid workspace and prepares the real handle before
publishing the source's identity or measuring plans. All stages, effective
policies, domain, bound spec, layouts and capture requirements participate.
Failed preparation publishes no partial staged identity. Plan cache lookup,
opaque snapshots and kept restart compatibility retain that identity; changed
required configuration refuses instead of becoming an absent legacy identity.
Recorded and direct execution validate the same live backend, and a retired
launch cannot be revived by recreating an equal configuration. Physical
addresses remain live binding checks, outside durable identities.

Startup measurements are an initial token workspace, not a proof that equal
full-context reads maximize every selected plan. Before state preparation or
model work, each uncached selected shape is constructed over owned stable
virtual places and its exact program envelope is checked. Additional activation
extents are cataloged and admitted through a completed-boundary atomic request
lease replacement before the model's high-water prefix changes. Virtual capacity
never proves physical backing or permits submission. Clean capacity refusal keeps
the old closure usable; unknown replacement faults the cohort. Cached addresses
and the existing launch pool remain fixed. This path does not support pool or
host-staging growth; those requirements still refuse before model progress.

Configuration metadata uses an explicitly admitted, pinned node-catalog allowance
before construction, independent of the pre-start host counter. Its bounded local
usage is refunded after objects are destroyed; the full catalog payment stays
through node retirement and is reused on setup retries. Bind and recordings also
retain the launch generation, so recycled addresses cannot revive old work.
The existing paid runtime/workspace and completion rules still apply,
including retention after unknown retirement. The initial declaration covers
ordinary GGML/cuBLAS; selected EXL3 and image providers remain outside it.
Joined repeat-pending execution additionally requires an explicit semantic use
in the immutable numerical domain and a prepared whole target/drafter source
composition. The actual stage specs, holding artifact tables, layouts, replayable
draft progress and physical phase bounds must agree before the source grants
that capability. An internal factory diagnostic consumes this permission;
ordinary serving admission remains unchanged. Its two-owner unequal-pending
fixture passes full-head, checkpoint/spill recovery and changed-input capture
checks ([evidence](experiments/m36-numerical-audit/qwen-joined-mtp.md)). Family
quality, old/new persistence, swap and matched 1% gates remain necessary.

Internal diagnostics may validate the real lowerer's unchanged program through
an optional synchronous read-only callback. It runs after both measurement and
bound lowering, can refuse, and cannot replace the backend, selected program or
required owner declaration. The installing harness prepays and retains its
metadata through complete retirement. Test scoring also supports a synchronous
finite-row witness, including the last unscored row; sink refusal or cancellation
is terminal before further scoring or successful completion.

The internal Qwen target-only scoring envelope requires the actual sole target
stage, four slots, context 512, chunk two, read alignment 256, no drafter or
speculation, and its exact owned numerical domain. Setup additionally measures
full-head score shapes for the joined cohort and each fallback owner. This
does not enable ordinary serving, MTP, automatic tuning or a new numerical
default. Its bounded [secondary quality/state screen](experiments/m36-numerical-audit/qwen-joined-score.md)
remains separate from original-reference and migration qualification.

### The model spec

A model is a spec in its artifact's manifest, written by the importer and
validated by the runtime against the compiled catalog (D-109):

- the **pipeline kind** and its stages (a vision tower feeding a decoder, a
  text encoder feeding a diffusion transformer and a VAE, a target with its
  drafters);
- the **residual stream**: a single stream or hyper-connection streams with
  their count and mixing;
- **side inputs**: per-layer tables (Qwen3.8's n-gram embeddings,
  DeepSeek's token-hash routing), image or audio features;
- the **layer list**: each layer's components and parameters, so per-layer
  variation (local and global attention, linear and full attention, two
  compressed attention kinds alternating) is data;
- **feature taps** that drafters and assistants read;
- **heads**: final norm, output projection (tied or not), logit softcap,
  MTP heads.

Checkpoint approval is a list in data, not a profile in code
([admission](#admitting-a-checkpoint)).

**As built** (`src/spec`, 2026-10-09). `spec.h` holds `ModelSpec`: spec
version 1, the pipeline kind and the stages; a stage has its role
(target, drafter, encoder, text encoder, denoiser, VAE), its artifact
index in the bound list, the folds its artifact's tensors carry (a
stage's, not the model's: a composition's stages may come from different
containers, so a drafter never inherits its target's folds; stages of
one artifact list the same; a binding to another stage's tensor carries
its holding stage's, `HoldingStage`), its trained context, an embedding, the
residual stream (stream count, width, and a mixing component exactly when
there are several streams), side inputs with the layers that read them,
layers of components in execution order, feature taps (a layer's output,
its streams, or the final norm's output), heads (final norm, output,
softcap, MTP heads) and reads of another stage's tap or borrowed state.
An executable drafter also carries a typed `drafting` contract: `anchored`
and `mtp` are kind-only; `block` carries its source `max_proposals` and
`fill_token`. Components validate the protocol's actual borrowed state, taps
and injection. The unique output head's existing `selected` flag and own
`ids` binding identify a token map independently of protocol. Serving validates
its dense I32 descriptor, actual target vocabulary and ascending contents,
retains its paid owner, and narrows only MTP heads. Anchored depth 3 remains a
measured default, not a serialized source restriction. Unknown provenance
names use neutral performance preferences without changing structural admission.
A stored drafter's borrowed logical weight roles refer through its retained
original target graph to component sites and owner roles in the actual target.
Composition replaces complete roles, including split encoding parts, and
requires consensus across tied aliases. Missing, foreign or ambiguous roles
refuse; tensor names, container names and import mappings do not select a
replacement. Side-input sites retain their names rather than sorted positions.
A component reference is a kind and version, which only the catalog
interprets, with typed parameters (integers, reals, flags, names and
lists of integers or reals) and weight bindings (role, artifact tensor
name, part, whether an expert array). Its JSON is the canonical subset of
the v0 manifest's JSON, so parsing reuses the artifact reader and refuses
anything non-canonical, unknown or duplicate keys, out-of-range numbers,
unsorted lists, unknown folds and dangling taps and reads; reals are
strings in their shortest round-trip form, finite and never -0 (which
would be a second encoding of 0). Its digest is the SHA-256 of
those bytes. Kept-state layout IDs and plan keys are to derive from
`BoundDigest`: the spec digest with the length-prefixed IDs of the
artifacts its stages bind (of a spec `Validate` accepts), since another
checkpoint of the same spec shares the layout but not the state. The spec nests eight levels, the v0 JSON's limit, so the v1
format keeps it as a document of its own, `spec.json`, listed and hashed
in the manifest, whose SHA-256 is then the spec's digest; `stored.h`
reads it from a v1 artifact or composition (D-113).

`mapping.h` makes specs from architecture mappings: compiled tables of
slots (component kinds at the embedding, the layers of some types, the
final norm and the output), tensor-name patterns with `{layer}` (and
fallbacks: Gemma's tied output binds the embedding), parameter rules from
source keys with a fixed set of transforms (reciprocal, square root,
reciprocal square root) and constants, tried in order per layer type,
ratio rules deriving parameters from two keys (`ParamRule::FromRatio` and
`FromOrRatio` over `numerator_key` and `divisor_key`),
requirements on source values, and folds from a fixed catalog
(`norm.plus_one`, `ssm.a_neg_exp`, `gdn.value_heads_tiled`, `attn.softplus_scale`,
and the importer's `mla.kv_b_split`, below) asserted per source container; a stage's folds are its source container's with the
folds its importer recorded (`Source::folds`). Mappings are validated like untrusted input.
Synthesis binds every source tensor to exactly one rule and every
required role to a tensor, and resolves every parameter. The native
importer applies the mappings to checkpoints and stores the spec in the
v1 artifact; serving reads that stored spec (D-118). (Until slice 4b a v0
artifact's spec was synthesized from its resources and from compiled
profiles' values under the same keys; that path is retired.) Gemma 2 and
Gemma 3 have mappings: `attention.dense` and `ffn.glu` (sandwich norms,
GQA, softcap, sliding windows, NEOX rotation, GELU-tanh GLU),
`embedding.token` scaled by sqrt(width), `norm.rms` and `head.linear`;
their specs from the installed artifacts equal those from the tensor
tables in `tests/unit/data`. They also read the optional keys llama.cpp
reads (a sliding-window rotation base, Gemma 3's final softcap) and
refuse a layer pattern other than theirs. Native HF mappings read the explicit
`query_pre_attn_scalar` and apply its reciprocal square root. GGUF mappings
prefer an explicit `<architecture>.attention.scale`; the legacy key-length
default remains for older unambiguous exports. A 46-layer Gemma 2 or 62-layer
Gemma 3 GGUF that omits the scale refuses because its source has lost the
information needed to distinguish the math. An explicit scale removes that
refusal. The catalog gives these kinds their meaning.

#### The value language

Every value a mapping computes at import is an expression of one language
(`spec/expr.h`: one AST, one typed environment, one evaluator). The
environment is one namespace: a source's metadata keys, an image pipeline's
family parameters (`"<kind>.<param>"`, `image.vae_decoder.base`), the bound
indices (a recipe repeat's, `layer` and `layers` for a per-layer parameter),
the source's tensors (raw header dimensions, outermost first) and the folds
it carries. A name the environment does not hold (a JSON null among them)
is absent: `kFirst` falls through to its alternative, `kPresent` tests it,
an LLM rule resolves nothing and its parameter's next rule is tried, and a
recipe's strict evaluation refuses it. Arithmetic is checked (overflow,
division domains, reals that are not finite, list indices, nesting depth).
LLM `ParamRule` tables keep their table syntax; each rule lowers through one
lowering (`mapping.cc` `LoweredRule`) into a gate (`when_key`/`when_value`,
`unless_fold`) and a value (its key, a per-layer entry, a ratio or product,
a transform, a typed read, a string-matched flag), which the evaluator runs;
the importer's pre-synthesis requirement check is the same lowering
(`spec::CheckRequirement`). An image family parameter (`ImageParamRule`) is
an expression over its component's or kept file's values, and a stage
recipe's values are expressions over the family and the component's own
config and tensors, so one recipe serves a composition (family values) and
a standalone import (config values) alike.

Gemma 4 (slice G2a) extends the mapping language, all as data: slots
gated by a source key (`ffn.moe` layers when `gemma4.expert_count` is
above zero, `ffn.glu` otherwise; a pattern may repeat only across two
such exclusive slots); parameters read per layer from a key's list
(`per_layer`: the KV head counts, llama.cpp's get_key_or_arr); a
layer-flag key that must agree with the layer types (the sliding-window
pattern); tensor rules limited to layer types (`attn_v` on local layers
only) or naming a tensor every layer of their types shares (no
`{layer}`: `rope_freqs.weight`); architectures with '-'; default
planner policies per gated variant (`PolicyRule`, `DefaultPolicy`; text
the planner parses), each rule with how serving composes the recipe's
steps (`prompts_alone`, `owners_alone`, the prompt futures planned and
captured ahead: `DefaultRule`, slice G2c; Gemma 4's prefill alone with one
future planned and none captured, and outside its envelope step one owner
at a time, as its M3 serving did; the prompt chunk the recipe was
qualified at, `prefill_chunk`: 1,024 rows for 26B-A4B and 256 for 31B); and drafter mappings (role, stage name, reads,
rules binding the target's tensors) that `ComposeDrafter` applies with
a target's spec, adding the taps the drafter reads and the target's
facts its parameters read (`llmp.target.last_layer.<type>`). The spec's
weight bindings may name another stage's artifact (`stage`, written in
the JSON only when set). The `gemma4` mapping asserts no fold: llama.cpp's
converter keeps Gemma 4's norm weights as they are (its
`Gemma4Model.norm_shift` is 0, read at 8019dc56).

Qwen3.8 (slice G3a) extends it again, all as data: side-input and
mixing slots (`Site::kSide`, `kMixing`); slots whose layers a source
key lists (`SlotRule::layers_key`: `qwen4exp.ple.layers`); tensor rules
binding any part of a tensor (`any_part`: the ModelOpt import's MXFP8
codes and scales) or accounting for tensors the spec holds as parameters
(`unbound`: the hash's constants); folds asserted per container (a v1
artifact records its importer's folds; slice 4b retired the v0 converter
rules and the v0 resource pairing, `V0Assembly`); integer-list
values (`ValueType::kInts`: the rotation's sections, the hash's
constants); and drafter taps of a layer's output or streams (the target's
last layer). The caps rise to 2^20 source tensors (an artifact's are 301,730) and 2^16 values.
The `qwen4exp` mapping makes one spec structure from the ModelOpt
import (experts in the CUTLASS layout or GGML's blocks) and a GGUF's:
the streams' mixing, the n-gram side input read by `residual.ple` at
layer 1, three `attention.gdn` layers to a `attention.qsa` one (the
per-layer compression ratios must agree), every layer's MoE, each block
between `hc.mix` and `hc.combine`, the head's mix and the untied output.
The forms differ in data only (the indexer's projection fused or split,
the experts stacked or not, projection scales or none). `qwen4exp-mtp`
composes the MTP drafter stage: it reads its target's streams after the
last layer, its token rows from the target's table, one QSA layer
(rollback `truncate`) and MoE, the head's mix returning its streams as
the next feature, and its own selected head where the artifact has one.
Both mappings' values came from M3's profile, binding and hash
(`Qwen38V0Values`, `Qwen38MtpV0Values`, retired in slice 4b); their default policies (G3b)
are today's fast form, by the import's form. The drafter's head reads
its weight's first rows (`head.linear`'s `rows`: the draft vocabulary,
65,536 or a selected head's), and the verify's and the drafter's tokens
are GGML's argmax (`native_argmax`). On the installed artifacts
(`components_qwen38_models_test`), the ModelOpt specs equal the unit
fixture's, every import's layers are the same components, the layouts are
today's state, and every step kind builds; the reference executor does
not run them (it binds whole weights: 97 GB a ModelOpt artifact), so
their numerical gate is the lowering against today's runner (G3b).

DeepSeek V4 (slice G4a) extends the mappings again: slots whose count a
key gives (`SlotRule::count_key`, `count_above`: the hash layers, then
the bias-routed ones), one slot instance a layer (`per_layer`: each hash
layer's own `side.hash`, named `hash_<layer>`), string parameters naming
their layer (`{layer}`), a layer type per layer from an integer-list key
(`Mapping::layer_type_key`, `layer_type_codes`: compress ratios 0, 4,
128 to `w`, `c`, `h`), and drafter reads over the layers a key lists
(`ReadRule::layers_key`, `index`, `entering`: the stream means entering
`dflash.target_layers`' layers). The `deepseek4` mapping makes the
target (Sinkhorn mixing, `attention.mqa` per layer type, `ffn.moe` with
hash or biased routing, the head's mix, the untied output) and `dflash`
composes the DSpark stage `dspark` (three window layers over a 256-cell
injected ring, `embedding.inject`, the head's mix of every row, its
target's output and the Markov head; `conf_proj` unbound). Values come
from M3's profiles (`Dsv4V0Values`, `DsparkV0Values`, retired in slice
4b). On the
installed artifacts (`components_dsv4_models_test`: UD-Q2_K_XL
`8a355bfb`, the community IQ2_XXS `cd39d504`, DSpark `dd2d3f9c`), the
specs equal the unit fixture's, the layouts are today's, and every step
kind builds, the injection writing every drafter layer's ring.

Inkling 2 (slice INK-2, D-141) adds a layer schedule (`Mapping::schedule`,
`LayerSchedule`): a stage's layers are visits of its stored layers, either a
loop (`loop_start_key`, `loop_end_key`, `passes_key`: the stored layers
[start, end) run that many passes between the prelude and the coda) or a
source list of each visit's stored layer (`visits_key`); a source stating
none has the identity schedule. Tensor patterns, `layers_key`/`count_key`
sets, layer types and per-layer values stay in stored layers; each visit is
a stage layer whose components bind its stored layer's tensors, so the
visits of one layer share their resources (a `WeightRef` per visit resolves
to one resource; the catalog charges its extents once) and each has its own
state (`StateRef` by stage layer). The pass is data: a layer slot may start
at a later pass (`SlotRule::from_pass`: a loop's message gates, absent from
the first pass), and a parameter may be the visit's index
(`Transform::kIndex` over `layer`, `layers`, `visit`, `visits`, `pass`,
`passes`). Refused: a partial loop, a loop of no layer or past the stored
layers, no pass, more than `kMaxLayers` visits, a list beside a loop, a
stored layer no visit reads, a later pass's tensor at a layer with no such
pass, `kLastOfTypeBefore` in a scheduled mapping. Drafter taps
(`ReadRule::layers_key`) and the spec's layers count visits; a scheduled
target gives a drafter no `llmp.target.last_layer.*` facts. The importer's
writer keeps a tensor several visits bind in the first visit's layer group,
and a head-ordering fold permutes it once. The schedule only unrolls: a pass restarting from the pre-loop
stream, and the previous pass's messages, are the components' and the
graph's (open in [m35-ink2](experiments/m35-ink2/README.md)).

Slice INK-3a ([m35-ink3](experiments/m35-ink3/README.md)) adds Inkling's
first components and IR pieces: `UnaryFn::kLog` and the primitive
`relative_bias` (a learned per-head bias by query-to-cell distance, the
GGML custom op `llmp.relative_bias`); `conv.short` (a state-carrying causal
depthwise convolution of the stream, `kernel` taps over a one-cell history
of the last `kernel - 1` rows, an optional `residual` and an output
`scale`, the history committed after a verify from the kept rows as
`attention.gdn`'s); `embedding.token`'s `norm_weight` (its RMS norm times a
learned per-channel weight, role `norm`); and `ffn.moe`'s `silu_softcap`
activation (`gate_softcap` tanh(g / gate_softcap) · sigmoid(g) ·
`up_softcap` tanh(u / up_softcap), routed experts only, from primitives).
`inkling_golden_gpu_test` (labels `gpu;models`, model group `inkling`) runs
them on the real weights through the catalog's GPU harness
(`tests/unit/catalog_token_gpu.h`, whose `TokenFixture` gives weights,
inputs and state and takes the outputs) against the goldens' FP32 truth.
GGML's routed products take quantized experts only, so the MoE's F32 golden
gates its CPU reference alone. The checkpoint's own NVFP4 experts fit our split NVFP4 as stored
(E2M1 codes low nibble first, UE4M3 block scales, the per-expert
`amax / outer_scale_denominator` as the F32 tensor scale, w13's
interleaved gate/up rows de-interleaved: decoded bit-exact against the
PR's dequantization, INK-3b), and the block over them passes its gate on
the GPU through the build's resident decoder sources (whole expert arrays,
`llmp.decode.grouped.nvfp4.split`; the catalog harness binds each expert
part as serving's `Addresses::expert_part` does, and `BuildComponent` marks
a rank-3 routed-expert role an expert array). An
F32-summed product (`router_f32`) over a quantized router lowers on its
Q8_1-prepared input (the prepared MMVQ sums in F32, and GGML's own MMVQ/MMQ
quantize the input to Q8_1 whatever the accumulation); a product with a
hint stays out of the prepared group (planner/fusions.cc
`VecQInputsMatch`).
Slice INK-3c adds Inkling's attention to `attention.dense` as parameters,
each off by default (the default emission is unchanged): `q_scale` (a
learned per-head scale of Q, role `q_scale` F32 [key_dim, heads], no
rotation), `q_clip`/`k_clip` (each head's L2 clip x · min(1, c / (|x| +
1e-6)), `EmitL2Clip`), `log_scaling_floor`/`log_scaling_alpha` (Q and the
relative states times 1 + alpha · log(max((pos + 1) / floor, 1)) from the
step's positions on the device, `EmitLogScale`), `kv_input_norms` (K and V
read their own weighted RMS norms of the stream), `kv_conv` (a causal
depthwise convolution of the K and V products, conv.short's emission with
two more state tensors, `k_conv` and `v_conv`, each one fixed cell of the
last taps - 1 products committed after a verify; `kv_conv_dynamic` adds
each row's taps a KV head projected from the product's normed input,
`kv_conv_residual`, `kv_conv_scale`), `relative_bias` (`rel` states of
`rel_dim` a head, times `rel_scale`, clipped at `rel_clip`, log scaled,
times `rel_proj` [rel_dim, rel_extent] into a table [distance, head, row]
that `relative_bias` reads at the distances of the read cells' positions)
and `row_sinks` (`sink_proj` of the normed input: one more softmax column
of zero value per row and head). The bias and the row sinks run the
explicit-scores attention (`EmitBiasedSegmentAttention`: scale · K·Q + bias
+ the mask's first rows, the sink column joined, an F32 softmax, then V);
their cells' positions are a staged input any node may read
(`StepContext::CellPositionValues`, `StepInput::values`, the kernel input
`kCellPositions`: a mask's own positions stay derived or folded in), of
each RingW sub-segment's cells when a window ring attends in parts. The
scores' K·Q product reads the F16 cache under F32 accumulation; where the
float launcher takes cuBLAS (Inkling's key_dim 128 over 256-padded reads
takes MMVF or MMF at 16 rows or fewer; a key_dim of 16, as the catalog's
RingW case, at 9 to 16 rows takes cuBLAS), the product widens its K
operand as a prefill's does (a rounded-index score's decomposition too). D-108's decode-shape refusal of widening
(`execution::Expansion::kDenseF32Accumulation`) governs weights only: a
state operand (`OperandSource::kState`, planner `BindingOf`: a state leaf
or a view of one) is no weight. A
component commits only when its contract holds state rolled back by
commit, so `attention.dense` without `kv_conv` builds no commit fragment.
Inkling's output gate is `separate_output_gate` and its V norm `v_norm` as
they are. Open for INK-4: the checkpoint mapping (its dynamic
convolution's lag-major static taps reversed into conv order and
`rel_logits_proj.proj` transposed at import), a residual-free output and
the three input streams the block attention residuals give, and heads
splits of the convolutions (the new head roles declare theirs).

Slice INK-4a ([m35-ink4](experiments/m35-ink4/README.md)) adds block
attention residuals and a looped stage's message gates as components
(`components/block_residuals.cc`): `residual.blocks` (the stage's streams,
by slot: closed blocks, the partial block, message sources), `block.mix`
(at a layer's `attention`, `mlp` and `add` points and as the `output` final
norm: learned-query softmax mixes over unweighted-RMS-normed entries, one
query or Q's, K's and V's; blocks close every `block_layers` stored layers;
a loop's first stored layer, from its second `pass`, restarts from the
pre-loop stream and keeps the previous pass's message sources) and
`gate.message` (`(1 - tanh(F d)) x + tanh(G d) m` on the stream or a carry);
`attention.dense` placement `normed` and `kv_streams` (K's and V's inputs the
layer's carries), `ffn.moe` placement `normed`; `TensorRule::layer_offset`;
the ModelOpt parameter-group reader with the checkpoint's NVFP4/MXFP8
experts (w13 relaid out per expert, `AffinePackKind::kDeinterleavePlanes`;
the tensor scale amax / denominator, `ScalarFold::kDivide`). Defaults are
unchanged. The mapping, its relayouts and the model gate are INK-4b's (below).

Slice INK-4b adds the Inkling mapping (`spec/mappings/inkling.cc`,
architecture `inkling2_loop`, safetensors only: `model.llm.` tensors,
`text_config` keys, `model.visual.` ignored; `mtp.safetensors` is not in
the index, so the target never reads it). A stored layer's slots, in the
PR's order: `block.mix` attention (three queries on the full layers),
`gate.message` K (carry), V (carry2) and Q (stream) from the second pass,
`attention.dense` normed with `kv_streams`, `conv.short`, `block.mix` mlp,
`gate.message` mlp, `ffn.moe` normed, `conv.short`, `block.mix` add; 7
streams (`residual.blocks`), the final norm `block.mix` output; the D-141
loop gives 48 visits. `TensorRule::relayout` (`SourceRelayout::kTranspose`,
`kTransposeReversed`) declares a small dense parameter's stored convention,
widened to F32 and transposed at import (`rel_logits_proj.proj`, the full
layers' lag-major `static_w`); `ValidateMapping` refuses one on an expert,
unbound or target rule. One stage-level table two layer slots read (the
message queries, which the Q and MLP gates index by row) may be named by
both slots' rules. The stacked w13's NVFP4 tensor-scale vector scales its
gate and up rows (`gate_scale`, and `up_scale` by fallback).
`inkling_mapping_test` synthesizes the spec through the importer's planning
from a header-only fixture of the checkpoint's tensor table and config. A de-interleaved NVFP4 gate/up table
(`AffinePackKind::kDeinterleavePlanes`) now writes its block scales in the
scale atoms its layout declares (RE-094: they were row-ordered, and every
NVFP4 gate/up product ran with permuted scales). The real checkpoint
imports (spark-b `f447ea0a…`) and passes the full-model gate against vLLM
on quality (rule 11: closer to the PR's F32 truth than vLLM on every axis;
[m35-ink4](experiments/m35-ink4/README.md)). `inkling_visit_gpu_test`
(`gpu;models`, opt-in by `LLMP_INK_VISIT_*`) cuts a stored spec to its
first visits or components and compares the stream with the PR's hidden
states. Open: speed against vLLM, the DSpark drafter, a fused biased
attention, the vision tower, the GGUF and MLX formats (plan.md INK).

**Since slice 4b (D-118)** serving reads v1 artifacts only, and no family
has code outside its mapping data: the per-family profiles, binders and
`*V0Values`, `SynthesizeV0`, `SourceOfV0` and `ComposeDrafterV0` are
deleted, and a v0 target or drafter is refused at registration with the
re-import message. Since review R4, mapping recipes contain identities and
declared extraction data; prompt bounds come from actual component masks/state
contracts, and drafter imports validate against the stored target selected by
`--target ID`. Existing native MTP artifacts derive missing metadata from that
same target and their own tensors. The closed Qwen3.8 ModelOpt and MLX
normalizers described here were the M3.5 implementation and debt; M3.5 U3
replaced them with the generic mapping importer:
[M3.6 record](m36-record.md#deferred-items-from-the-reviews). The tests
that synthesize a real family's spec from a fixture's tensor table take
the profile values from `tests/support/families/`, and the frozen v1
digests (`tests/unit/data/v1_frozen/`) are the regression oracle of every
served family. Re-importing the staged sources reproduces the published
IDs (`verified`: Gemma 2, Gemma 4 26B-A4B, both assistants, DSpark and the
Qwen3.8 MTP drafter, spark-b, 2026-10-16).

## Weight and state formats

Decided with the owner on 2026-10-08 (D-108).

**Encoding and layout are separate.** The *encoding* is the numeric
content: codes, scales and their formats, block geometry (Q4_K, NVFP4,
MXFP8, EXL3 trellis K=4, BF16). It is preserved, because changing it
changes quality. The *layout* is the byte arrangement: block interleave,
where scales sit, tile swizzle for a matrix unit, alignment. A layout can
be repacked without loss. The artifact names encodings independently of
any kernel library (v0's `ggml`/`exl3`/`plain` families give way), so a
GGUF Q4_K tensor and a repacked Q4_K tensor are one encoding in two
layouts. A model may mix encodings tensor by tensor.

**Resident weights never grow.** Weights are paged in and stay in their
source encoding; nothing keeps a dequantized copy. When hardware lacks a
format, the ladder is:

1. a native kernel for the encoding on that device;
2. on-chip decode (registers and shared memory, tile by tile) to a
   lower-precision path the device supports (INT8, FP8, FP16 matrix units);
3. a lossless relayout at import, only if it is no larger than the source
   (page alignment and the backends' declared over-read excepted);
4. a lossy transcode, only as an opt-in per-alias quality flag;
5. at worst, on-chip decode to BF16, accepting slower execution.

**Decode never expands into device memory.** Decode is bound by memory
bandwidth, so a decode-shaped product reads each weight once at its
compressed size and expands it on-chip. For prefill the rule is whatever is
fastest measured on the Spark: on-chip tile decode is preferred where it is
competitive; a transient expansion into funded workspace (D-052's bounded
reconstruction, GGML's cuBLAS path today) is allowed where it measures
faster. Neither is ever needed for correctness or fit.

**Decoders compose.** Each backend has one small block decoder per encoding
under shared tiling templates (vector, matrix, grouped/indexed), so a new
encoding gets every product shape at a reasonable speed from its decoder
alone, and tuned kernels come where measurements justify them. Fused
kernels take a decoder per input, so mixed per-tensor encodings (Unsloth
dynamic GGUF and similar) fuse instead of falling back; a pattern keyed on
one encoding, such as shared Q8 activation preparation, applies wherever
its operands match.

**Transforms run at import, not at page-in.** Page-in stays a raw direct
read and copy (D-081), so swaps pay nothing for layout. A target-specific
layout is a prepared artifact of its own (same checkpoint, one artifact per
target layout), which D-026 and D-052 anticipated as "alternative layouts".
A relayout during the device copy is only adopted if measured free.

**The scale-atom layout and the importer's expert relayout** (2026-10-15).
Platform-specific work happens at import (AGENTS.md rule 11, the owner's
direction of 2026-10-15): a lossless relayout a fast kernel needs is done
once by the importer, chosen by what a tensor is (its canonical name, which
names its role) and its encoding, never by architecture, recorded as a layout (D-108) and an applied relayout (D-113),
decodable by the CPU references, and never made at load time or where the
loaded form would outgrow the source encoding. The first is
`format::Layout::kScaleAtoms` (`scale_atoms` in a v1 index; it was
`cutlass_scale_atoms` before the name followed the structure): codes as
`split`, block scales in atoms of 128 rows by 4 scales (512 bytes), atoms
along K first, rows padded to a whole atom, the tile order block-scaled
tensor-core products read (on the GB10 CUTLASS's SM1xx grouped GEMM). A
stacked tensor's matrices take whole atoms each when their rows are
multiples of 128. `import/expert_relayout.h` applies it to any routed-expert
table a normalization gathered from split matrices, by its canonical name
(`blk.L.ffn_{gate,up,down}_exps.weight`, which names its projection) and its
encoding: a MoE's gate and up stacked into one
table (gate's rows then up's, expert by expert), down alone, each block
scale matrix swizzled by `PartRoutePlan::ScaleAtoms` (a 128-row band
buffered and emitted at its own offset, so the bytes stay the source's),
codes copied, and each projection's per-matrix tensor scales gathered into
an F32 [experts] vector (the converted form's `ffn_*_exps.weight_scale_2`
roles, which the grouped GEMM and the moe component read). It applies only
where no byte is added (rows whole atoms, a whole number of 4-scale atom
columns, any number of them: the writer sizes its publication workspace to
the widest route's two bands, so NVFP4 tables at hidden 5120 or 7168 take
the atoms too); otherwise the table stays `split`. In
an expert group the writer places a stacked table first, each table's
codes before its scales, the slot the grouped GEMM reads at fixed offsets
(`moe_layout.h` `ExpertLayout`), which admission checks
(`runtime/component_admission.h` `CheckScaleAtomSlots`). The registry then
selects on data: `llmp.moe.experts.cutlass` (the W4A4 grouped GEMM: activations quantized
to FP4 with a per-step dynamic scale, row amax / (6 · 448), never the
checkpoint's `input_scale`) needs scale-atom NVFP4 operands and an FP4
device (`sm_121`). The Qwen3.8 native mapping enables its pattern for a
target where the importer found the experts' `input_scale` tensors
(ModelOpt's `NVFP4`, not `W4A16_NVFP4`), since FP4 activations would
otherwise trade a target's quality, and for a speculative stage always:
verification decides every token, so a drafter's numerics change only
acceptance and speed (rule 11), and W4A4 measured 1.2 to 2.0% faster
decode at equal acceptance for the MTP block, whose checkpoint is
`W4A16_NVFP4`. Elsewhere, or on a device without FP4, the format ladder's
resident grouped product decodes the same tables on chip
(`llmp.decode.grouped.nvfp4.scale_atoms`, W4A16). The
reference decoders read the layout (`kernels/reference`), and
`import_expert_relayout_test` checks that a relaid table decodes to its
split sources' values element for element. The relayout's encoding list
(`expert_relayout.cc`) names NVFP4, MXFP8 and MXFP4 and the importer relays
out any of them by tensor role. Native tensor-core grouped products read
NVFP4 atoms; format-ladder decoders also execute MXFP8 and MXFP4 atom
tables. Dense NVFP4 linears are not relaid out, declared W4A4 or not. A
checkpoint declares a linear W4A4, for every architecture, where a ModelOpt checkpoint
(`NVFP4`, or an NVFP4 layer of `MIXED_PRECISION`) writes a static
`<name>.input_scale` beside `<name>.weight` (a stacked expert projection
`<m>.<p>_input_scale` beside `<m>.<p>`), `W4A16_NVFP4` none
(`import/expert_relayout.h` DeclaredFp4Weights). The declaration is per
linear: the importer records it as the weight format's `fp4_inputs`
(dense matrices and expert tables alike; artifact-format.md), so a mixed
checkpoint keeps its undeclared linears and experts off FP4
activations. The runtime sets the stage's `product
declared_fp4_inputs` where the artifact holds such a weight on a device
with FP4 MMA (`runtime` HoldsDeclaredFp4Matrices); no mapping may name it
(spec::ValidateMapping); the W4A4 implementations take a weight only with
both. Affected archived checkpoints (F7c's inventory): Llama 4 Scout,
Llama 3.3 70B (every linear), Qwen3.8 27B and Mistral Medium 3.5 (MLPs),
Gemma 4 31B (MLPs), GLM-5.3 (3 dense MLPs) and Nemotron 3 Super (one);
Qwen3.8 Flash Next, Muse Glimmer, Ornith, Nemotron 3.5 Lightning and Gemma
4 26B have no dense NVFP4 linear with an `input_scale`. Such a matrix (K a
multiple of 64, N of 4, a tensor scale) runs `llmp.nvfp4.gemm.cutlass`
from `Nvfp4GemmMinRows` rows (`kernels/common/nvfp4_gemm_band.h`, measured: 1
for stored `scale_atoms` with K > 8,192 and N >= 5,120 so C1..C4 stay on W4A4,
5 for `scale_atoms` with K <= 8,192, and 4 from N 5120 / 5 below for `split`;
the vector kernels give way there outside D-092 verify plans, F7d), the dense
W4A4 block-scaled
GEMM (`kernels/ggml/nvfp4_cutlass.cu`; activations quantized to NVFP4
with a dynamic per-row scale, row amax / (6 · 448), never the checkpoint's
static `input_scale`); below it the decode family reads the matrix
as for any NVFP4 checkpoint. A declared W4A4 dense matrix (rank 2, one
matrix, K a multiple of 64, N of 128) stores its block scales in
`scale_atoms` at import (F7f, `RelayoutBlockScaledMatrix`: the same bytes
moved, the tensor scale kept), one layout serving both the GEMM, which
reads the atoms as stored, and the decode vectors, which read them through
`Nvfp4Atoms` or, for whole 128-row atoms on the GB10, the CTA-staged
`StagedAtomsKernel` (a block's warps take the 32 rows that share one
128-byte line of every atom and stage their scales once, since with the
scales streaming cold from DRAM the width of the line a block reads is the
layout's whole cost; each warp sums four output rows at every row count up
to 16, halving the line while the staged bytes exceed the default shared
memory, and the same forms serve a fused GLU over two such weights;
`templates.cuh`). A matrix
the relayout cannot take (an odd N, a view) keeps the split layout, and the
GEMM then moves its split scales into a transient per-call workspace
(`SplitScalesToAtoms`) before the GEMM. F7c had measured the vector kernels
over atoms 2-17% slower at 2-4 rows and kept the split layout for that;
F7f closed the gap generically (the E2M1 decode on the Blackwell targets in
one `cvt.rn.f16x2.e2m1x2` an element pair, branch-free UE4M3, the staged
loop without per-segment guards; `device/float_formats.cuh`,
[report](experiments/m35-f7f-llama4-nvfp4-atoms/README.md)), bit-identical
to the arithmetic decode. The per-call move had cost the GEMM 4-26% at 6 to
64 rows, -4 to +12% at 512 and 0-15% at 2,048 against stored atoms (F7c's
sweep, Llama 4 Scout's and Llama 3.3 70B's linears);
the row band below already includes it. On the GB10 an
NVFP4 weight's vector kernels (either layout) take at most
`Nvfp4VectorRows` rows outside D-092 verify plans (7 for a weight of N
5120 or more outputs, 15 below; measured), the tiles beyond (F7c's row-band sweep,
[prereg](experiments/m35-f7c-llama4-nvfp4-speed/prereg.json)). Other
NVFP4 checkpoints keep split dense matrices.

Dense MXFP8 matrices also take `scale_atoms` when K and N are multiples
of 128 (zero payload growth), except declared row-lookup tables and their
tied aliases, which retain row-addressable split scales.
`RelayoutMxfp8Matrix` preserves codes and
records `split` as the source layout. Existing head permutations compose
before the scale relayout: codes stream through the permutation; E8M0
scales use a funded scale-plane buffer plus one atom band, with complete
coverage checked before publication. Native vector products read either
layout directly; tensor products bind imported atoms without a per-step
swizzle or its transient workspace. Primitive decoding and mixed MXFP8/BF16
GLU support the same layout. Partial atoms stay split, including small
48-row matrices, and retain their paid prefill swizzle. This is the
[bounded U7d slice](experiments/m35-u7d-mxfp8-layout/README.md).

A row-gathered NVFP4
table (an embedding or side table, by role) is relaid out from split row
blocks into `row_interleaved` (`RelayoutRowTable`: each row's codes then
its scales, so a paged row is one read and `llmp.nvfp4.get_rows` and the
`nvfp4.row_interleaved` decoder read it), its blocks routed into their
lanes (`PartRoutePlan::Strided`); MXFP8 and MXFP4 tables stay split until
a kernel reads them interleaved.

**Block scales** (2026-10-20). NVFP4's block scale is UE4M3 (NVIDIA's
PTX `.ue4m3`, CUTLASS's `float_ue4m3_t`: E4M3 without a sign bit,
0x00–0x7E finite, 0x7F NaN); MXFP4's and MXFP8's is OCP Microscaling's
E8M0 (0x00–0xFE, 0xFF NaN). Only the finite bytes mean one value to every
reader: GGML's CPU reference ignores bit 7 and reads 0x7F as 0, its CUDA
dequantizers honour bit 7 and read 0x7F and 0xFF as 0, and tensor cores
take the raw byte. So llmp's own decoders, the CPU reference
(`Ue4m3ToF32`, `E8m0ToF32`) and the format ladder's device decoders and
`llmp.nvfp4.get_rows` (`precision::Ue4m3`, `E8m0`), read every other byte
as NaN in every layout (split, scale atoms, row-interleaved, GGML's
blocks), and the importer refuses a source part holding one as it
streams (`format::FirstUndefinedScale`, rule `quantization`): an artifact
never holds a scale its readers decode apart. ModelOpt, MLX and GGML's
quantizers write only finite scales.

**Quantized state.** KV caches and other state take encodings like weights,
per component. Lossy state encodings are configured per alias, through
presets or the owner's own settings, and are off by default.

**First proof.** Qwen3.8's native NVFP4 and MXFP8 tensors on the discrete
`sm_86` target, which has neither FP4 nor FP8 tensor cores, exercise the
decode path on the workstation long before an Apple or Intel port. They are
checked product by product against CPU references: the whole model (peak
memory about 100 GiB on the Spark) does not fit the 3080 Ti's 12 GiB, and the
discrete target has no on-demand expert paging (D-082).

**Where it stands (2026-10-08).** `src/format` names the encodings and
layouts; `kernels/reference` decodes every format on the CPU;
`kernels/decode` holds CUDA's block decoders (BF16, F16, Q8_0, Q1_0 and IQ1_M; NVFP4
split, in scale atoms, row-interleaved and in GGML's blocks;
MXFP8 split and in scale atoms) under the vector (1 to 16 rows), GLU
(a decoder per input, mixed pairs instantiated where used), matrix
(mma.sync BF16/F16, or F32 FMA), grouped (an expert worklist) and rows
templates, each declared to the registry at rung 2 (rung 1 for BF16 and
F16) with no expansion. The first proof passes on the 3080 Ti: every
product shape of Qwen3.8's layers 1 and 3, 30 of layer 1's routed experts
in both imports' layouts (bit-identical to each other), the n-gram rows
and the head, within bounds derived from an F64 product of the reference
values, with no run keeping device memory beyond the compressed weights
and its operands (`qwen38_decode_proof_test`); no product allocates or
takes a workspace, each capturing into a graph as one kernel node
(`decode_gpu_test`). The templates are not wired into a
model; their speed against the tuned kernels is in
[m36-decode-templates](experiments/m36-decode-templates/README.md).
The U7d Q1_0/IQ1_M implementation preserves GGML's packed blocks across products,
experts and row gathers. IQ1_M uses F32 throughout: valid decoded values may
exceed F16 range, so it declares no MMA path. Q1_0 also exposes the existing
F16 MMA arithmetic with its documented input range. The
[operator results](experiments/m35-u7d-onebit/README.md) record the passing
checks; these operator controls do not qualify a checkpoint.
Transient prefill expansion remains separate.
v0's CUTLASS import keeps gate's and up's per-expert tensor scales as two
resources, while a stacked format has one tensor-scale part ordered
[matrix][stacked]: a launch gathers them until the importer writes that
part, which the v1 index holds as one resource of the stacked format with
part `tensor_scale` (D-113).

The native split-row adapter connects only NVFP4 split `GetRows` to that
same ordered step program. `ModelRunner` validates every row-addressable
part against its artifact descriptor before table setup, and requires the
same lookup-order slot map across parts before I/O or state admission.
Codes and block scales remain compressed in bounded device row slots;
the optional matrix scale follows the original format and stays resident.
The adapter accepts only direct checked side-row inputs belonging to that
paged component. Selected sources explicitly opt into capture; this decoder
queues one existing kernel and retains the runner's stable allocations through
completed replay. The bounded synthetic source, changed-ID eager/capture/replay
and malformed-table controls pass on Spark. This is an operation foundation;
native ModelOpt model admission and product/expert support remain open
([evidence](experiments/m36-decode-templates/README.md#native-split-row-foundation--2026-10-12)).

The grouped-operation foundation validates a completed route into caller-owned
worklist storage, preserving original routed-slot order and repeated expert
contributions. Its descriptor helper checks every format part and per-expert
pitch, retains stacked scales, and initializes descriptors even for empty expert
intervals. Both helpers validate before writing their retained outputs; their
bounds describe storage the caller must fund before allocating it. They acquire
no leases and provide no source or residency authority. Main passes the full
native build and all eight affected host controls. A bounded test-only owned
operation now executes the existing grouped decoder under actual selected-expert
leases: both input bases, repeated contributions and changed-routing capture
replay pass on the isolated source and main. The full native main build and
eight helper controls also pass. The production
runner's mid-step routing/admission continuation remains separate work
([evidence](experiments/m36-native-grouped-foundation/README.md)).

Supplemental selected closures now use the ordinary scheduler while retaining
an existing request's base lease. Admission validates the whole closure before
file opens or page-in; materialization and device submission recheck current
catalog facts. A funded owner retains the closure, complete caller payload and
external request counter until its own task and all selected page-ins positively
retire. Failed work cancels the request; unknown completion retains its resources
and prevents continuation or teardown. Existing ordinary steps remain subset-only.
This is the lease prerequisite, not the routed ModelRunner continuation or a new
reclaim policy. Full native main build and 145 focused host controls pass.

One real shared routed step now connects these pieces. Complete source/read declarations bind the selected backend
identity, actual multipart addresses and every cached shape before dynamic pages
can leave the base closure; ordinary readers and shared physical pages remain in
it. A completed prefix yields the full route, then supplemental admission holds
only the selected part pages through continuation. Segmented recordings require
fresh route validation and admission each replay; ordinary whole-step entry
points reject routed programs. Whole-plan activation placement remains intact.
Ordered routed groups use G+1 segments in that same whole-plan placement; G is
bounded by actual selected products and steps, not a family-specific group cap.
Each group owns a stable paid route slice. Positive completion precedes fresh
route validation and selected-closure admission for the next segment; only the
final segment publishes outputs and carries. Captures bind group ordinal,
route epoch and backend Bind generation. Unknown work retains the complete
flight and prevents continuation; routed lookahead remains refused.

Full native main build, 104 routed host controls, 34 fusion/validation controls
and four GPU cases pass without skips. The new two-group attention/MoE fixture
checks 288 complete outputs and 36 actual routed IDs across eager, capture and
changed-route replay, with nine completed segments and state frontier 9.
RoPE/cache-store fusion remains enabled, while selected-only part residency is
admitted separately from ordinary/shared-page base coverage. Family admission,
full-model quality, speed and large-inventory page-lookup scaling remain open
([evidence](experiments/m36-native-grouped-foundation/README.md#ordered-routed-groups--2026-10-12)).

The common step program binds approved EXL3 selected operations with authenticated
packed and reconstruction tuning facts. Both 4.0- and 4.5-bpw fixtures execute
in G and O profiles; O uses actual occupancy facts checked again at launch.
All four profiles have original-model corpus observations and same-implementation
checkpoint, spill, kept-file adoption into a fresh owner, and weight backing
reload controls ([evidence](experiments/m36-exl3-selected/README.md)). The legacy
family phase planner and executor are removed; immutable source bindings,
generic kernels and the linear sweep remain. These unserved fixtures have no
speed qualification, OS-process restart or changed-virtual-address claim.

**The EXL3 trellis (2026-10-09).** `kernels/reference` decodes the
trellis as ExLlamaV3's pinned kernels define it: `exl3_dq.cuh`'s 16-bit
states over each tile's circular bit stream, `codebook.cuh`'s 3inst, mcg
and mul1 values, `reconstruct.cu`'s placement of a tile's positions, and
the 128-point Hadamard transforms with the `suh`/`svh` vectors, at every
integer rate from 1 to 8 (half-integer rates have no format yet). It gives
the rotated weights exactly as `reconstruct_kernel` writes them, and the
original-basis weights computed in F64 and rounded once to F32 (exact for
3inst and mcg); upstream's own transforms round to F16 along the way, so
those agree within that arithmetic. The EXL3 module declares its paths'
capabilities from their host checks: the GEMV (MCG/mul1 K2/3/4 and 3inst K4, up to 8 rows), the
packed GEMM and the multi-GEMM at rung 1, and the two reconstruction paths
as transient expansions, selectable only on the GB10 (where their cuBLASLt
algorithms were pinned) and never for a decode-shaped product. Those two
also `needs_tuning`: each slice's GEMM runs only with an algorithm pinned
for exactly its shape, and `exl3-recon-pin.json` pins only the fixtures'
shapes at 145, 1,023 and 1,024 rows, so `Candidates()` offers a
reconstruction only for a shape the query's tuning data
(`TunedShape`, the device's, which the planner passes) lists for it. A
capability query's operand formats now carry the encoding's parameters,
which the EXL3 predicates read (all 24 integer variants for MCG, 3inst and mul1 at K1..8 are compiled;
[U7d low-bit coverage](experiments/m35-exl3-lowbits/README.md),
[3inst coverage](experiments/m35-exl3-3inst/README.md),
[mul1 coverage](experiments/m35-exl3-mul1/README.md),
[complete integer coverage](experiments/m35-exl3-integer-complete/README.md)). Tuning qualifications
name an exact codebook: the existing packed and reconstruction pins remain
MCG-only. Refused GEMV configurations select real packed GEMM fallback. The original
2026-10-09 controls on spark-b (`exl3_trellis_test`), `reconstruct_kernel` equals
the reference bit for bit on every linear of both Qwen2.5 EXL3 fixtures
(169 each, the head's first and last 1,024 columns) and on random
trellises at K = 4, 5, 6 and 8; `reconstruct_had_kernel` is within 1.0e-3
relative L2 of the reference's F32 weights; and layer 0's q, gate and down
products at 1, 8, 145 and 1,024 rows through every candidate, and gate
with up through the multi-GEMM, are within 1.2e-3 relative RMS of an F64
product of the reference's weights (6.1e-4 on the paths that keep the
weights exact). The trellis has no
block decoder in `kernels/decode`: on CUDA its rung-1 kernels are
ExLlamaV3's, and another backend needs a trellis decoder of its own.
A 3inst trellis has no codebook-marker part: upstream names mcg and mul1
by a marker tensor beside the trellis and 3inst by its absence, so the
size rule gives the marker only to those two (2026-10-09, with the EXL3
reader below).

**The affine encoding (2026-10-09).** `format::Encoding::kAffine` is
integer quantization with an offset: unsigned codes q of 1 to 8 bits,
a scale s per group of values along a row, and per group either a bias b
(MLX's affine mode: s · q + b) or an integer zero point z (AWQ's and
GPTQ's arithmetic: s · (q − z)). Its parameters are the bits, the group
(a multiple of 8, so every group's codes are whole bytes; ne[0] a
multiple of it), the scales' element type (F16, BF16 or F32; biases
share it) and whether it has zero points. It is held in `kSplit`:
a row's codes as one little-endian bit stream, code i at bit i · bits
(MLX's U32 words and its 3-, 5- and 6-bit byte packs are this stream),
K · bits / 8 bytes; then K / group scales; then K / group biases, or the
zero points as a bit stream of `bits`-bit codes padded to a byte a row.
Act-order checkpoints (GPTQ `desc_act`, compressed-tensors `actorder:
group`) take `kPermutedSplit` (D-133, 2026-11-12): the same parts with
the K axis sorted stably by group at import, plus an `input_order` part
(K U32, the source column of each stored one), so a product reads input
order[i] against stored column i; the CPU reference decodes it, and no
device decoder takes it yet.
Quantized, it is `Lossless` only into itself, and it is no state
encoding. The CPU reference decodes it as the definition: s · q + b
rounded once to F32 (a fused multiply-add), or s · (q − z); MLX's own
kernels compute in the activations' type, rounding there, so they agree
within that type's rounding. `reference_decode_test` checks hand-computed
values, MLX's CPU unpacking expressions for 3, 5 and 6 bits, every width
from 1 to 8 through the packing, and MLX's documented quantization
(mx.quantize: s = (max − min) / (2^b − 1), b = min) at 2 to 8 bits and
groups of 32, 64 and 128, each value within s / 2. MLX itself was not run.
There is no CUDA decoder yet. What one needs, under the block-decoder
contract: an `AffineSplit` decoder whose Load reads `bits`-wide codes
from the row's bit stream (whole bytes at 2, 4 and 8 bits; a 64-bit
window for 3, 5 and 6) and the group's scale and bias or zero point once
a group, instantiated per bits and scale type where used (MLX's BF16 at
4 bits first) to bound compile time; and a `DotQ8` rung-2 path, since a
group's Σ (s · q + b) · x is s · Σ q · x + b · Σ x, the INT8 product plus
the activation block's sum, which Q8_1's 32-value blocks carry (as GGML's
Q4_1 dot product), for groups that are multiples of 32. AWQ's and GPTQ's
checkpoints pack codes across output columns (AWQ in its own nibble
order) and need a layout of their own or a relayout at import before
their reader can describe them.

**State encodings (the format half).** `format::StateEncodings()` lists
the encodings the format layer admits for a state tensor, each of which
the CPU reference encodes and decodes: F32, F16, BF16 and the blocks
GGML's attention reads at the pin, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
Membership is not a device claim: a state may use an encoding only where
its plan finds an attention that reads it and a cache store that writes
it, which today means F16 or F32 everywhere and, on CUDA, Q8_0 at head
sizes 64, 128, 256 and 512 and Q4_0 at 64, 128 and 256 (below). Whether one is
exact for a state is `format::Lossless(the contract's encoding, the stored
one)`: an F16 KV cache stores exactly as F16 or F32 and lossily as BF16 or
any block. The CPU reference encodes and decodes each (`EncodeRows`
through GGML's reference quantizers, `DecodeRows`), so the reference
executor's cache stores can write them.

**Lossy state encodings, the kernel half (2026-10-09).**
`src/kernels/ggml/kv_quant.h` reads and writes block-quantized KV caches,
declared with capabilities; the bounded dense Q8_0 opt-in below now consumes them:
- *Attention.* GGML's vector kernel at the pin, compiled for K and V both
  Q8_0 (D 64, 128, 256 and 512) or both Q4_0 (D 64, 128 and 256)
  (`fattn_vec_quant.cu`, seven `ggml_cuda_flash_attn_ext_vec_case` instances
  with GGML's device flags),
  as `ggml.flash_attn_ext.vec_q8_0` and `_q4_0`: Q F32, K and V in GGML's
  blocks, an F16 mask; GQA of any whole ratio, softcap at D 128/256,
  optional F32 sinks, no ALiBi. The kernel reads the blocks directly at every number of query
  rows (one, or two to a CUDA block), quantizing Q to Q8_1 in shared
  memory for the K product; so the capability takes any rows at rung 1
  with no expansion. The earlier note here had the conversion wrong: it
  belongs to GGML's tensor-core and tile kernels, which upstream's
  selector takes beyond one or two rows on Ada and later, and at this pin
  it converts K and V to F16 beside the output (the node's extra
  allocation, `ggml_cuda_flash_attn_ext_get_alloc_size`), not in pool
  scratch. That convert-then-tensor-core path is a transient expansion
  (D-108: prefill only, where measured faster) and is not built; how much
  slower the vector kernel prefills than the F16 tensor-core kernels is
  not measured. D 64 serves Qwen2 and D 256 Gemma 2 and 3, Gemma 4's
  local layers and Qwen3.8's head size, and Q8_0 at D 512 (Gemma 4's global
  layers, DeepSeek V4, DSpark) was added by K1 beyond upstream's 256 limit.
  U7d adds the pinned upstream D128 Q8_0/Q4_0 instances and D128 softcap.
  Dense Q8 components admit D128; the capability selects blocked vector
  attention for decode and prefill, including ragged owners whose F16-only
  owner fusion falls back to one quantized primitive per segment. Persistent
  K/V are never widened. Shape, stride, mask-padding and finite-parameter
  checks refuse unsupported queries before lowering.
  Historical compilation measurement: On spark-b the unit compiles in 19.0 s alone
  (`fattn.cu`'s two F16 cases: 7.5 s) into a 1.77 MB object, and with the
  stores below `llmp-runtime` grows from 226.3 to 228.3 MB (sm_121a SASS
  only; the workstation's profile adds sm_86's).
- *Rotated Q4_0 cache (KVQ4-2, 2026-11-17).* `attention.dense` with
  `kv_encoding = "q4_0"` stores Hadamard-rotated keys and values: each head
  of Q and K (after norm, RoPE and scales) is multiplied by the orthonormal
  Sylvester matrix of the largest power of two dividing `key_dim` (64 to
  512), each 64 values of V before its store, and the joined attention
  output is multiplied back (H = Hᵀ = H⁻¹), through `StepContext::Hadamard`'s
  constant and the `ggml.mul_mat.fwht` transform (`attention_core.h`
  `EmitHadamardRows`; the scalar reference `HadamardRowsRef`). This is
  llama.cpp's attention rotation (PR 21038, `llama_mul_mat_hadamard`): a
  block's scale is its largest magnitude, so spreading a head's outlier
  channels over the head before the blocks are cut halves Q4_0's error on
  outlier-heavy keys (gpt-oss: decoded-K rel RMS 0.130 to 0.072,
  [m35-kvq4](experiments/m35-kvq4/README.md)). Q8_0 stays unrotated (its
  gates track F16). The stores and attention kernels below read the rotated
  blocks unchanged; a rotated cache is its own state identity (the encoding's).
- *Quantizing stores.* `llmp.set_rows.quant` (ggml_set_rows's shapes, I32
  or I64 indices), `llmp.set_rows.grouped_quant` (2 to 16 stores in one
  launch) and `llmp.rope_set_rows.quant` (NEOX RoPE's rotated rows stored
  so, `ggml.rope_set_rows.fused`'s contract) quantize each block of 32
  with the reference quantizers' arithmetic written as IEEE intrinsics
  (`kv_quant.cuh`), so the plain and grouped stores equal `EncodeRows`
  byte for byte by construction and in the tests; the RoPE store's
  rotation copies `rope_neox` under GGML's device flags and equals GGML's
  RoPE followed by the plain store byte for byte. The exceptions are
  blocks below F32's normal range: the reference's reciprocal scale can
  overflow there (its integer conversion of the product is undefined in
  C), and under `-ftz` the RoPE store flushes subnormal values and
  scales; every block that differs so stores an F16 zero scale on both
  sides and decodes to zeros.
  Upstream's own quantizing store builds with `-use_fast_math`, so its
  agreement is not guaranteed; on the test's corpus it agreed on all
  132,864 blocks. The F16 and F32 stores are unchanged.
- *Contracts.* `model::CellBytes` gives a cell's bytes by the size rule
  (a Q8_0 cell of four heads of 256 is 1,088 bytes, Q4_0 576), and
  `Layout` refuses a cell of partial blocks, so every used, chunk and
  checkpoint range starts at a block; `KeptLayoutId` already hashes each
  tensor's encoding, so kept state of another encoding is never adopted.
- *Planning.* The GGML module's capabilities (`kv_quant.h`, registered in
  `capabilities.cc`) give a quantized destination the quantizing store
  (grouped, and fused with its RoPE, under the F16 forms' options) and
  quantized K the vector attention named by its type, and the planner
  selects them (until U2 the native `PlanGraph` pass chose them).
- *Evidence.* `kv_quant_gpu_test` on spark-b: the stores byte for byte
  against `EncodeRows` (decode, prefill and broadcast shapes, both index
  types, blocks at the quantizers' rounding boundaries), the RoPE store
  with frequency factors and YaRN, blocks below F32's normal range (on
  that corpus 14 of 56 Q8_0 and 13 of 56 Q4_0 RoPE-store blocks differ,
  each with zero scales; no plain-store block), and the attention at 1, 2,
  3, 17, 33, 1,024 and 1,025 rows (the mask pre-pass), without GQA and at
  GQA 2, 7 and 8, with and without softcap, against the reference
  executor over the same bytes: NMSE 2.3e-5 to 4.4e-5 for Q8_0 and
  8.7e-5 to 2.4e-4 for Q4_0, within upstream's 5e-4 for flash attention
  (the kernel's Q8_1 Q and F16 V accumulation). The builder's six tests
  (before the below-normal-range test and the GQA-1 and 1,025-row cases
  were added) pass on the workstation's RTX 3080 Ti (sm_86).
  Slice KVQ4 (2026-11-16): GGML patch 0024 makes the Q4_0 key product use
  signed codes (RE-075; Q4_0 NMSE with outliers and sinks 1.0e-5 to 2.3e-5),
  and attention of several query rows over Q4_0 reads the read cells decoded
  to a transient F16 tensor (`llmp.kv_decode.f16`, an IR Convert from a
  GGML-block tensor; components/attention.cc) with the F16 kernels, as
  llama.cpp does; one-row attention keeps `vec_q4_0`. An alias's `q4_0` still
  refuses at setup: its model-level gate fails (plan item KVQ4-2).

**Bounded dense Q8_0 opt-in (D-117).** The shared dense component computes
blocked K/V cell strides with the format size rule, uses existing quantizing
stores and vector attention at D64/D128/D256/D512, and retains the F16 primitive/fusion
behavior by default. The CPU component oracle reuses `EncodeRows`/`DecodeRows`
through a synchronous bounded row codec. An alias's `kv_cache_encoding` override
validates the complete authenticated target spec and pays parameter storage
before mutation (`src/components/state_encoding.h`: `KvCacheEncodingBytes`,
`ApplyKvCacheEncoding`); the same transformed spec drives settings, graph/state layout
and kept identity. Numerical grants stay bound to the admitted spec's identity:
`AdmittedNumerics` accepts the transformed spec as that spec under the alias
encoding (`WithoutKvCacheEncoding`), which no numerical site reads. There is no
resident weight transcode or second model copy.

The public values are `"f16"` (default) and `"q8_0"`. Calibration never selects
the lossy choice, and settings report its source and lossiness. Unsupported
geometry and state consumers refuse; admission does not broaden to another
family. The initial source domain is one independent owned dense target, with
no drafter, borrowed cache, D512, sinks, specialized QSA/MQA or image state.
Same-weights F16 cache is the paired NLL/PPL baseline; original unquantized
evidence is optional unless claiming agreement with that original. Logical
Q8_0 cache bytes are 34/64 of F16, while physical page padding can leave
reservations unchanged. Long-context quality, all-family state formats and
serving/migration speed remain open.

Main native build and 519 affected host controls pass. Four actual Spark A
cases pass paired teacher scoring and same-Q8 state restoration. The selected Q8 kernel also quantizes queries to Q8_1; the reported loss
includes that arithmetic, not just stored-cache precision. Short-sample
PPL rises 4.598% at D64 and 1.452% at D256 versus the same weights with F16
cache; these are reported tradeoffs, not a new quality threshold.
[Evidence and scope](experiments/m36-numerical-audit/q8-state.md).

## The importer

Native C++, part of the distribution; no Python (D-109).

- **Containers by capability**: GGUF, safetensors with `config.json`
  (Hugging Face: dense, ModelOpt NVFP4/MXFP8 and `compressed-tensors`
  `dense` today; AWQ, GPTQ and non-dense `compressed-tensors` are
  recognized and refused until their column-packed layout or scale fold
  lands, see below), diffusers pipelines (each component an artifact in a
  D-089 composition), MLX, EXL3. Each reader normalizes tensors to
  encodings, layouts and shapes and exposes the source metadata.
- **Architectures as data.** Tensor names and some semantics are
  architecture-specific: names differ between families, and some facts
  (Gemma's `(1 + w)` norm, which GGUF conversion folds into the weights and
  Hugging Face checkpoints leave implicit; Qwen3.8's `A = −exp(A_log)`)
  appear in no metadata. Each architecture is a declarative mapping: tensor-name
  patterns to component roles, configuration keys to component parameters,
  and folds chosen from a fixed, compiled catalog. Mappings are data
  compiled into the importer and validated as untrusted input like
  everything else it reads (D-009); a mapping cannot run code.
  *As built (2026-10-26):* the source names the mappings share are one
  dictionary (`spec/mappings/names.h`, after gguf-py's tensor mappings):
  a tensor's GGUF spelling, which tensor rules match, beside its
  transformers spelling, which a safetensors, MLX or EXL3 dialect aliases
  to it (an EXL3 matrix's trellis parts are made from it), and the shared
  transformers config keys. A mapping names those, its slots and roles,
  and spells only its own family's tensors. Each architecture has one
  canonical mapping; a container's form of its tables is the canonical
  one overlaid by rule identity (slot, role and part; slot, parameter and
  key), never by pattern text (`spec/mappings/rules.h` `Overlay`), and a
  drafter's extraction values invert the forward rules it shares with its
  target (`InvertedValues`, Qwen3.8's MTP). The generic dense decoders
  (Qwen2, Llama, Mistral) are `spec/mappings/dense.{h,cc}`, Qwen3.5
  `spec/mappings/qwen35.{h,cc}`.
- **Output** is a prepared artifact whose manifest carries the spec, every
  tensor's encoding and layout, the folds applied, and the importer's
  identity, under a new format version whose identifiers are `llmp-`
  (v0's `jitllm-` names retire with v0's reader, D-111). Import stays
  deterministic and published by one rename (D-056). *As built
  (2026-10-09, D-113):* [format version 1](artifact-format.md#version-1)
  and its reader: each index entry's tensor format and part in place of
  v0's descriptors, the spec as `spec.json`, `fold` and `relayout`
  records and the importer's identity in the manifest, compositions of
  version 1 that may carry a model's spec; the groups, chunks and page-in
  are v0's, and the reader takes both versions.
- **Merged MLA `kv_b` split at import** (slice KVB,
  [report](experiments/m35-kvb/README.md)). A checkpoint that stores one
  `kv_b` (HF `kv_b_proj`; Mistral Small 4's transformers and EXL3 forms:
  each head's `nope` K rows then its `v` V rows, a latent-wide row each) has
  it stored as the `k_b` and `v_b` roles GGUF checkpoints already use, by
  the role's declared transform (`ImportTransform::split_k`/`split_v` on
  `attention.mla`'s `kv_b`, never by architecture): `v_b` is each head's V
  rows, `k_b` each head's K block transposed (latent by nope), which the
  absorbed form reads as it is instead of rebuilding with a `Cont(Permute)`
  every decode step. Only a whole dense F16/BF16/F32 matrix of one copied
  source qualifies (`import/kv_b_split.h`; a block-quantized `kv_b` cannot
  be transposed on block boundaries and keeps the merged role, the whole
  stage with it). It is a lossless move of elements (`PartRoutePlan::
  KvbSplit`, one head's K block buffered at a time; the two outputs read one
  source, `PartAssemblyKind::kKvbSplit`), recorded as the stage's
  `mla.kv_b_split` fold over every `k_b` and `v_b` tensor (the roles'
  `ordering_fold`); GGUF checkpoints, which store the split roles, record
  nothing. The mapping re-reads the canonical tensors afterwards, so the
  spec binds `k_b`/`v_b` and `split_kv_b` is true.
- **Admission.** <a id="admitting-a-checkpoint"></a>The runtime admits any
  format-v1 artifact or composition of a supported architecture directly from
  its stored `spec.json`, its native tensor inventory, and its architecture's
  declarative mapping (`runtime/component_admission.h`, D-119), without
  requiring a compiled entry in `runtime/approvals.cc`. `runtime/approvals.cc`
  pins the qualified reference fleet (D-118, D-119): when an artifact's source
  receipts match a pinned row, admission additionally verifies its inventory
  digest, transform records and spec digest and applies the row's qualified
  envelope defaults and policy gates. Claiming a checkpoint as supported in
  [model-support.md](model-support.md) still requires passing the quality gate
  (logits and perplexity against a reference engine on a fixed corpus, and the
  state, spill and swap controls every model passes) and owner approval
  (AGENTS.md: agents never invent supported combinations).

**As built: the container readers** (`src/import`, 2026-10-09). A reader
turns a checkpoint into a `Checkpoint`: its files, opened as any file is
(links followed; only regular files, a device or FIFO refused before it
is opened and a link to nothing refused rather than taken for an absent
file; who could change them is the filesystem's business, D-073 as
amended on 2026-10-09), each open only while its reader reads it, with
its path, device and inode kept so that a later read opens it again and
refuses (`kIo`) one that is no longer the file read; every tensor
as a `format::TensorFormat`, the part it holds and its byte extent; and
the source metadata as typed key/values. `SourceOf` and `ValuesOf` give
exactly the `spec::Source` and values `spec::Synthesize` reads. The
output is deterministic (files in split or shard-name order, tensors by
offset, metadata by key), errors name a rule, a static reason and an
index, never the checkpoint's own text, and nothing is relaid out. A
reader refuses only what it cannot describe correctly (ambiguous or
inconsistent sizes and extents, overlaps, escapes from the checkpoint,
unknown encodings) and what its security bounds exclude (sizes, counts,
paths); what is merely unusual for its container is read as it is
(owner, 2026-10-09). D-009's protection is this content hardening. One
narrow path rule guards what is copied rather than parsed: a file kept
verbatim (the diffusers reader's kept files now, the writer's tokenizer
and configuration copies when it lands) must resolve inside the
checkpoint (`ResolvesInside`; for a Hugging Face cache snapshot, the
repository's `blobs/` counts), and one resolving elsewhere, such as a
link a cloned repository planted to one of the user's files, is left out
and named in `Checkpoint::skipped`, never refused.

- *GGUF* (`readers/gguf.h`) parses the header with `base/gguf.h`, which
  the artifact's kept-metadata reader and the tokenizer now share: every
  count and length checked against its cap and then the bytes left before
  it drives a loop or an allocation, keys and tensor names UTF-8 and
  unique, no array of arrays, at most four non-negative dimensions. It
  reads each header in growing prefixes (1 MiB, then four times as much;
  all of a checkpoint's headers 256 MiB, the metadata kept from them 512
  MiB and their tensors 2^20 in all). general.alignment is a power of two
  (of any integer type); every GGML type of the pin is named by the
  format layer (removed and unknown types refused), rows are whole
  blocks, a zero-element tensor is not imported but recorded as skipped
  (the format layer has no empty shape; a marker or scale tensor of that
  shape therefore cannot take part in quant pairing); every
  tensor's bytes lie inside the file and overlap no other's. Where
  gguf.cpp is stricter without the description needing it (offsets packed
  in info order at the alignment, names up to 63 bytes, u16 split keys)
  the reader accepts the file, and it ignores bytes after the last
  tensor as gguf.cpp does. The architecture and tensor names are UTF-8
  without control characters (C1's included). A
  split GGUF is read from its first file, `<prefix>-00001-of-<n>.gguf`,
  each sibling's `split.no` its place, the counts agreeing, every name
  once, the tensors `split.tensors.count` when the first file gives it
  (llama.cpp does not need it), and a key a later file repeats equal to
  the first's. A three-dimensional tensor named `*_exps` is an
  expert array.
- *safetensors with config.json* (`readers/safetensors.h`) reads
  config.json (strict RFC 8259, 16 MiB, nesting 32, `model_type` the
  architecture, or a diffusers component's `_class_name` without one;
  objects flattened into dotted keys, typed; a member named "" refused, a
  member whose own name holds a '.' left out with its contents, since its
  key could not be told from a nested member's) and either
  `model.safetensors` or the shards `model.safetensors.index.json` names
  (plain file names, every tensor in exactly the shard the index gives);
  a diffusers component's `diffusion_pytorch_model` files likewise
  (weights under both names: refused, ambiguous). With neither default
  name, the one variant present (`<base>.fp16.safetensors`,
  `<base>.safetensors.index.fp16.json`, as transformers and diffusers
  name them) is read; several variants and no default are refused as
  ambiguous. Shards whose `__metadata__.format` is "mlx" make the
  checkpoint MLX's (below), unquantized ones included; shards of MLX's
  format beside another writer's are refused.
  A shard is safetensors' own format, read as permissively as still
  describes it: the 8-byte length at most 100,000,000, the header an
  object of entries with dtype, shape and offsets (other members, the
  index's other members and `__metadata__` not read), the dtypes of the
  table (the 4- and 6-bit ones refused), and every tensor inside the data
  section and overlapping no other (gaps and trailing bytes, which the
  reference reader refuses, describe every tensor as well). Quantization
  (`readers/hf_quant.h`) is read from `quantization_config` and ModelOpt's
  hf_quant_config.json, which must agree: ModelOpt NVFP4 (`U8` codes,
  `F8_E4M3` scales per 16, an F32 `weight_scale_2`) and MXFP8 (`F8_E4M3`
  codes, E8M0 scales per 32) are paired into `kSplit` formats with their
  parts, alone or per module (`MIXED_PRECISION`'s `quantized_layers`, the
  longest covering module); a scaled weight no module names is described
  when its dtypes and shapes match one of the two (Qwen3.8's n-gram
  table), and an NVFP4 weight without its own `weight_scale_2` takes the
  nearest ancestor module's lone one (the n-gram table's 128 row shards
  share one, which is then the tensor-scale part of each); exclusion
  patterns are matched within a fixed budget of steps (literal comparisons
  and the walk up a module's ancestors charged by the bytes they read), so
  hostile ones cannot stall a read. Under a quantization, an empty
  (zero-element) `weight_scale` or `weight_scale_2`, or empty codes beside
  their scales, is refused: read as absent it would change the pairing
  (an empty tensor scale would take an ancestor's). A scaled weight of an excluded module is described
  by its dtypes; a weight without block scales, even in a configured
  module, and block scales without a weight are dense tensors. Refused,
  naming why: a pair whose dtypes match neither scheme, or not its
  configured scheme, or whose part sizes disagree; and the schemes no
  encoding describes: compressed-tensors
  other than `dense` (its NVFP4 global scale is the reciprocal of the
  tensor scale, which needs a fold), AWQ and GPTQ (the affine encoding
  with zero points, but packed across output columns: no layout yet),
  block FP8, other ModelOpt algorithms, MLX's `quantization` and EXL3's
  method (their readers') and unknown methods.
- *MLX* (`readers/mlx.h`, container `mlx`, 2026-10-09) reads mlx-lm's
  directories as the safetensors reader does, then pairs each module M
  with both M.weight and M.scales (mlx-lm's own test for a quantized
  module) under config.json's `quantization`: the default `group_size`,
  `bits` and `mode`, and per module path an override object (bits and
  group required: MLX's defaults for them differ between its versions),
  `false` or `true`. Affine weights become {affine, bits, group, the
  scales' type, `kSplit`} with M.weight the codes (any unsigned integer
  dtype; MLX writes U32), M.scales and M.biases; mxfp4, nvfp4 and mxfp8
  become the existing encodings in `kSplit` (their bits and group fixed,
  E8M0 or E4M3 scale bytes, no biases; NVFP4 without a tensor scale). K is
  the scales' columns times the group, which every part's bytes must
  match; three-dimensional weights (mlx-lm's `switch_mlp`) are expert
  arrays. Refused: a module with scales whose override says false, a
  missing or incomplete scheme, a mode MLX does not have, a group the
  encoding does not take, parts of other dtypes, ranks or sizes, and an
  empty (zero-element) part. `quantization_config` (mlx-lm writes a copy)
  must describe the same quantization, and is refused without
  `quantization`; an hf_quant_config.json beside it is refused. An
  unquantized MLX checkpoint has no `quantization` and is known by its
  shards' format ("mlx"). MLX keeps its own axis orders, described as
  stored: a convolution is channels-last (mlx.nn.Conv1d's [out, kernel,
  in], a depthwise conv1d [channels, kernel, 1] where PyTorch's is
  [channels, 1, kernel]), a mixture's experts stacked under `switch_mlp`;
  the container tells a mapping which fold applies.
- *EXL3* (`readers/exl3.h`, container `exl3`) reads ExLlamaV3's
  directories (config.json's `quantization_config.quant_method` "exl3")
  and pairs each linear M with M.trellis, as upstream's `LinearEXL3`
  does: I16 [K / 16, N / 16, 16 · k] at a whole 1 to 8 bits (half-integer
  rates refused: no format), F16 M.suh and M.svh of K and N values (the
  packed M.su and M.sv alone are refused: they need an unpacking fold),
  and the codebook by marker presence (M.mcg, M.mul1, neither for 3inst;
  both refused), each part with the trellis's format and its role; an
  empty (zero-element) trellis, sign vector or marker is refused (an empty
  marker would otherwise read as 3inst), and config.json's
  `quantization_config.codebook`, when given, must be every linear's.
  quantization_config.json is not read; biases, norms and embeddings are
  dense. A config.json with MLX's `quantization` too, or an
  hf_quant_config.json beside it, is refused (which describes the tensors
  is ambiguous).
- *diffusers* (`readers/diffusers.h`, container `diffusers`) reads a
  pipeline as a `Checkpoint` of components (D-089): model_index.json
  (1 MiB, strict; `_class_name` the architecture, every member the
  metadata) names a component by a [library, class] pair of strings,
  whose name, a path component, must be a composition role
  (`[a-z][a-z0-9_]{0,63}`, at most 64). A component directory with a
  config.json is read by the reader that claims it (never as a pipeline
  itself), one to 16 of them, each a checkpoint with its own files and
  metadata; another's regular files (a scheduler's, a processor's; at
  most 4,096 directory entries, subdirectories left out, an entry that
  cannot be inspected or links to nothing refused) are the
  pipeline's own files, `<role>/<name>`, at most 256 and within a
  composition's 64 MiB a file and 128 MiB in all, after model_index.json;
  a kept file that resolves outside the pipeline is skipped and named
  (above). A component's directory, its links resolved, lies beneath the
  pipeline's (a link out of it is refused as an escape, `kEscape`; a
  weight component's files may link anywhere, as a Hugging Face cache's
  link to its blobs), and an error from inside a component names it by
  its role's index.

`ReadCheckpoint` asks the readers in order: GGUF for a `*.gguf` file,
diffusers for a directory with model_index.json, EXL3 and MLX for a
directory whose config.json (opened as the reader opens it and parsed
within its caps) names their quantization, and safetensors for any other
directory. A reader holds one file open at a time beyond the few it is
choosing between, so a checkpoint of any number of files (16 components
of 4,096 shards at most, beside 256 kept files) reads within the usual
soft open-file limit.

On spark-b (`import_models_test`), the Gemma 2 and Gemma 3 source GGUFs
give, through their mappings and their own metadata, the spec the
installed v0 artifacts give with today's profiles, and every tensor of
the eight GGUF-sourced M3 artifacts (Gemma 4 26B, 31B and both
assistants, DeepSeek V4 UD-Q2_K_XL in three splits and antirez's, the
DSpark drafter, Qwen3.8 UD-IQ3_XXS in three splits) has the format the
reader gives its source tensor; Qwen3.8's ModelOpt checkpoint (301,730
tensors in 35 shards) reads with 75,419 NVFP4 and 467 MXFP8 weights
paired, 128 of the NVFP4 ones (the n-gram shards) by their dtypes, and
agrees with the v0 import the Python importer made of the same files:
layer 1's MXFP8 linears have the format v0's resources assemble to and
the same bytes, every routed expert's tensor scale is v0's, and the
n-gram shards' rows are v0's row-interleaved table under its one tensor
scale (`Qwen38ModelOptMatchesTheV0Import`).
Qwen-Image-2.1's pipeline reads as the composition the Python importer
made of it (`eca21baa…`): the same architecture, components and their
architectures, the same eleven kept files by name and size, and in each
component every tensor of its v0 artifact in v0's format, all 33.1 GB
byte for byte. Both Qwen2.5 EXL3 fixtures' source checkpoints read as
their v0 imports: 169 trellises each, every part in the format v0's
resources assemble to, every other tensor v0's, and every resource's
bytes (589 and 611 MB). Qwen3.8's MLX checkpoint (3,747 tensors in 22
shards) pairs all 1,020 quantized modules (4 bits, group 32, BF16), the
147 `switch_mlp` ones as expert arrays; decoded by the reference against
the native checkpoint, the head and token table (BF16 there) are within
one MLX step of the native values everywhere checked (at most 0.918 of
the bound) at 0.090 and 0.084 relative RMS, and the shared expert's and a
full-attention q_proj's MXFP8 and routed expert 7's NVFP4 agree at 0.095,
0.089 and 0.124 relative RMS (`DecodesLikeTheNativeCheckpoint`; test
bounds: one step, and 0.15).
**Owned source normalization** (`import/normalize.h`, N3b1). Compiled
`(container, architecture)` tables select the Gemma 2/3 native HF text and
GGUF mappings, Gemma 4 target GGUF mappings, and the supported Qwen3.8
Flash-Next target GGUF profile. A move-owned plan classifies every metadata
key, owns every canonical tensor and copy route, and validates the common
component contracts. Gemma 2/3's `norm.plus_one` is asserted already applied
by GGUF, never executed again; Gemma 4 declares no fold. An absent output
weight binds the embedding through the existing mapping without inventing
or copying a second payload.

Unknown tensors (except declared rotary-buffer patterns), duplicate
aliases, invalid scalar or per-layer list types, unsupported container/family
pairs, inconsistent formats or file extents, and overlaps through physical
file aliases refuse. Keys in the mapping's own architecture namespace
(`<architecture>.`, derived from the mapping rather than listed), or HF
rotary/quantization/attention-scale namespaces, must be consumed or refused.
A GGUF's unread metadata outside those namespaces is retained as provenance
with an import warning. A transformers-style config (safetensors, MLX, EXL3)
keys nothing by default (D-125 as amended 2026-10-26): a key its mapping
neither reads nor classifies (its auxiliary list) is refused unless it is one
of the shared provenance keys (`spec::HfProvenanceKeys`: framework options,
tokenizer and media token ids, generation defaults, training-only options),
a model sub-config's (`text_config.`, `vision_config.`, `audio_config.`)
included, while a leaf of any other `<name>_config.` must be read or
classified; a new math-bearing key cannot be dropped silently. A key the
mapping reads whose value is JSON null is absent only where no value can
stand in for it (`import::normalization_detail::NullMeansAbsent`: its
parameter rules required and alone, or a gate's key), so a null leaves a
gated slot out or refuses as missing: a dense Gemma 4 release states
`num_experts: null`. A null whose absence would select a default, another
key or a component's default stays refused unless the mapping's
`null_semantics` names it.
An image component's `config.json` is classified the same way
(`ImageComponentRule::auxiliary` and `null_keys`, a configured spatial
mapping's `auxiliary` and `null_semantics`, with the diffusers provenance
keys).
Transformers' `tie_word_embeddings` is read by every Hugging Face table:
untied, the head must be present (safetensors' `lm_head.weight`, EXL3's
`lm_head.trellis`) rather than fall back to the token table.
Zero-element tensors are recorded and skipped unless a mapping needs them;
the quantization readers refuse an empty part of a quantized weight.
Safetensors, MLX and EXL3 retain tokenizer, generation and chat-template
documents within the existing metadata bounds. Serving already prefers a
kept tokenizer.json when no external tokenizer is needed, and can obtain its
chat template from kept Jinja, JSON or tokenizer_config.json metadata. Gemma 4 uses the same mapping's
mutually exclusive dense/MoE slots, local/global layer rules, tied global
K/V and shared rotary table. Expert gate/up and down arrays retain their
whole source encodings and rank-three geometry; this path neither repacks
nor dequantizes them. Native Gemma 2 and Gemma 3 safetensors use source
zero-centered norms through the shared dense attention, GLU and final RMS
components; their source BF16/F32 vectors remain encoded and `1 + w` is a
transient graph value. A converter-applied `norm.plus_one` and a requested
zero-centered offset contradict each other and refuse.

`NormalizationBound` checks the structural input domain without new heap
allocations; the caller must cover its checked incremental storage and work
bounds before construction. The source checkpoint remains separately owned
and funded. Copy cursors describe source byte ranges; they neither read
payloads nor publish artifacts.

Source-table encoding whitelists and checkpoint-sized shape/value pins are
removed. Format validation, complete role bindings and shapes implied by
component parameters remain mandatory at import and publication. Execution
encoding coverage stays a runtime check (`ValidationPurpose::kImport`
defers only the catalog's executable encoding list). Image artifacts retain
the actual source tensor formats; the current image runtime reports its
unsupported dtypes at admission. EXL3's reader and format layer own trellis
codebook/bit-width validation and support multi-shard input. Mcg and Mul1
bind their required marker part; 3Inst has none. The historical canonical
`.mcg` marker name is only a binding identity: the tensor format states the
actual codebook, including for a source `.mul1` alias. Nominal HF
class/dtype/token IDs are provenance rather than checkpoint fingerprints.
Component catalog entries declare their maximum state tensor count, checked
against constructed contracts and used for normalization's storage bound.

Layer lists cover the declared layers. Rotary section lists have four
nonnegative entries covering the rotary dimension (the key the table's list
rule names, `sections_of`); compression codes must
be in the mapping/component domain. N-gram row ranges fit the encoded table
and signed I32 addressing; component parameter/shape checks relate the
embedding width, vocabulary and n-gram table. Drafter tap layers are checked
against the synthesized target. DeepSeek permits trailing layer-type labels
for unimported layers: the fbbb5b93 source has 43 active blocks and 46 labels
without a nextn/MTP depth field. This is an explicit source-table policy,
not a fixed extra-layer count: every label must be 0, 4 or 128, length is
bounded by 1024, and a stated extra depth must agree with the length (an
active-layer-only list is also accepted). Only the first block-count entries
select components; no trailing layer tensor is imported, and the CLI warns
that the suffix is provenance. Thus a suffix cannot affect execution.

Focused native checks passed on Spark on 2026-10-11: 70 host controls,
including 16 normalization cases and complete 288/444/658/833-tensor
inventories, plus the real GGUF Gemma 2 2B, Gemma 3 4B QAT, Gemma 4 26B-A4B
and Gemma 4 31B source/artifact comparisons. Each real case compares the
normalized spec with its existing v0 profile and checks complete tensor
formats and source routes. Raw results had no failures or skips; the
independent source review and adversarial challenge were clean. Final Spark
checks passed: 2,516 native, 1,971 CPU and all 114 model tests, with no skips.
Main build and integration checks passed. This covers normalization, not
artifact publication or serving. Assistants, other Qwen/DeepSeek domains,
other containers and remaining transforms keep N3b open; writer and admission work remain
N4/N5.

The additional Qwen GGUF target table preserves all 1,224 encoded tensors
of the supported 48-layer profile, including its side n-gram table, mixing,
GDN/QSA state contracts and 512-expert arrays. Structural scalar/list checks
and storage bounds precede synthesis. Source hash multipliers, offsets and
vocabulary sizes are owned values, not generated constants or exact-value
pins; row ranges must fit the encoded table and I32 lookup domain. The
existing GGUF assertions for norm, SSM and GDN conversion are retained, with
no new payload conversion or claim about a converter invocation. Registering
this table makes the existing CLI normalization and common writer reachable.
The common writer places `side.ngram` with row tables and still checks full
source/destination coverage and its own funding before publication effects.
[The bounded normalization and placement checks](experiments/m36-qwen-gguf-normalization/README.md)
pass with a full native build, 103 affected host controls and one real-header
normalization case. Actual full publication, admission and model qualification
are separate.

**Historical R4 mapping and admission state (2026-10-17; superseded by M3.5 U3).** Import, stored
admission, draft composition and policy selection resolve one mapping by
`(architecture, container, version)` from retained source provenance; an
unknown or ambiguous variant refuses instead of selecting an architecture-only
fallback. Native and GGUF fold declarations distinguish a converter's asserted
fold from an allowed importer fold. Policy gate keys and their component facts
are mapping data, including the architecture's declared expert-count key.
At that point, retained family normalizers were trusted native implementations
in a central recognition/dispatch registry; a mapping and its recipes ran no
callbacks. M3.5 U3 removed the ModelOpt and MLX normalizers and their
independent registry. Source normalization now lives in registered
`spec::Mapping` data consumed directly by import, with the selected container
as invocation context. Gemma 2 and Gemma 3 each now register one canonical
mapping: source-architecture/container dialects declare metadata spellings,
parameter input/default overrides, tensor prefixes/aliases/parts and fold
conventions. Normalization and source synthesis resolve those declarations
locally; serving keeps the canonical mapping and its shared recipe. The emitted
source architecture (including `gemma3_text`), mapping version, stored spec and
payload semantics are retained. Other architectures still need the same registry
consolidation; no independent per-container architecture definitions are added.
Drafter target dimensions come from the target artifact's stored spec and its
actual tensors (`llmp import ... --target ID`), not per-size synthetic profiles.

Structural admission validates complete formats/parts, tensor shapes and
bindings, state/read contracts, source folds and pinned inventories/specs where
present. Container provenance grants no encoding permission. Multipart expert
placements use `PartsOf` and exact slice extents for every declared part; actual
operation support is the execution registry's planning decision. A missing
implementation must refuse the executable plan rather than replacing weights
or widening their stored encoding. Vocabulary bounds are the actual target
head's rows. `StagePrefillRows` combines component mask-plane declarations with
the actual state contracts, context, window/compression rules and row padding,
and limits signed int32 plane strides (RE-037); preferred measured chunk sizes
remain separate serving-policy defaults. Shared component traversal handles
canonicalization, semantic validation and stored fold checks; the versioned JSON
reader/writer retain explicit field/container ordering.

Gemma 2/3's native HF route consumes the checkpoint's authoritative config and
safetensors directly, including their explicit `query_pre_attn_scalar`. The
`gemma2` and `gemma3_text` registrations cover standalone text checkpoints;
`gemma3` covers the conditional checkpoint's `text_config` and
`language_model.*` tensors as a **text-only import**. It explicitly excludes
`vision_tower.*` and `multi_modal_projector.*` with CLI warnings, retains their
source-file provenance, and does not claim vision inputs. Unsupported RoPE,
activation, attention-bias and bidirectional semantics refuse rather than falling
back to a checkpoint-size identity. The historical scalar RoPE schema is
supported; an unhandled `rope_parameters` object or explicit layer-type list
refuses until that schema is mapped.

GGUF mappings also consume `<architecture>.attention.scale`, using the existing
GGUF writer key. The locked
[converter](https://github.com/ggml-org/llama.cpp/blob/d81235049384534c167caea52b85a694f6103d14/conversion/gemma.py)
omits this metadata and its reference loaders recover 27B scale from layer count.
Such legacy 27B exports still require a semantically complete export; this is
missing source information, not an architecture limitation. Exporters should
write `query_pre_attn_scalar ** -0.5` as `attention.scale`. Native import needs
neither that conversion nor a sidecar override. The 27B source configs state
scalars 144 (Gemma 2) and 168 (Gemma 3), both with head dimension 128; these
produce different math from the head-dimension default. Structural import and
component-reference tests establish this route, not full-model numerical or
performance qualification of these additional checkpoints.

**Approval as data** (`runtime/approvals.h`, D-118, slice 4a, 2026-10-15;
amended by D-119, 2026-10-17).
The reference fleet's pinned checkpoints are one table (`runtime/approvals.cc`),
reviewed as a lock file: each entry's source receipts, complete native tensor
inventory digest, the SHA-256 of the spec it executes (a target's stored
`spec.json`; a stored drafter's composition with its named approved target),
its qualified envelope
defaults (`max_context`, `max_slots`, `wide_context`; an override past them is
served with a warning in the log and in `llmp-runtime settings`) and the gate
keys that select its mapping's policy rule. Under D-119, unpinned format-v1
artifacts and compositions of supported architectures are admitted directly by
structural and capability validation against their stored `spec.json` and native
tensor inventory (`runtime/component_admission.h`). Optional mappings provide
performance defaults and policy gates; they do not supply execution structure.
The inventory digest covers every tensor's name, encoding,
layout, part, stacking, parameters and shape. Expert counts and affine
quantization parameters are checkpoint properties, not constants in admission's
format checks; execution capabilities still decide which implementations support
them. Receipts are the importer's declared ones, not re-hashed. Nothing is
synthesized from a compiled profile to admit a v1 artifact (every pinned row
names its spec digest, and Qwen3.8's ModelOpt and MLX rows also record their
applied folds, relayouts and mapping, `Approval::fold_tensors`, `relayouts`,
`mapping`). A stored drafter's inventory and envelope are checked wherever it
composes. The stored drafting contract supplies block bounds and fill tokens;
kept GGUF metadata cannot substitute for missing or malformed execution structure.
`Server::Make` dispatches by the stored pipeline kind. Optional `ServingRecipe`
data supplies measured defaults and performance policy, while execution kind,
head ownership, state and feature dependencies come from the admitted graph.
A stored hash-routing table is checked by
the spec's `side.hash` inputs, and the chat route's slice is the recipe's. No architecture name is compared in
`src/runtime` (slice 4b deleted the v0 path that did).

**Stored-spec runtime admission** (`runtime/component_admission.h`).
Registration and component construction use the same closed check over
`StoredSpec` and `SourceOf`. N4b1 qualified the approved Gemma 2 2B Q8_0
source: copy-only native tensors, F32 norms, tied embedding/output, complete
component parameters and the existing `norm.plus_one` assertion agree with
its mapping. Execution consumes the stored spec unchanged; no legacy
representation is fabricated. Bound plan and kept-state identities include
the native artifact ID through the bound-spec digest. N4b1 passed 31 focused
host controls, the actual v0/v1 comparison, final 2,544 native, 1,999 CPU and
131 model/timing tests, quality gates and main build/integration checks.

N4b2 adds only the three approved Gemma 3/4 target GGUFs,
using exact source and tensor inventories, stored-spec equality and
authenticated profile facts for Gemma 4's gated policies. Native expert slabs
use `TensorFormat` geometry directly. Its 44 focused host controls, three
complete copy-only publications and all three actual v0/v1 comparisons passed
with zero failures or skips. Each comparison checks 24 full vocabulary rows,
tokens/history, complete initialized state and spill/restore continuation.
Gemma 4 retains prompts-alone and its default prefill sizes; all three targets
execute three actual joined two-owner decode waves per arm. Other native
identities and drafter compositions remain refused; v0 synthesis remains
until N5. Final combined regression passed, as did the main native build,
74 integration controls, all three actual comparisons and quality gates.
N4 and N5 remain open. See the
[admission record](experiments/m36-native-v1-admission/README.md).

The stored-target binding extraction (N4b7) uses one owned
`ReadStoredComponents` result: the stored spec, its native source, checked
role/part locations, row tables and head width. The component catalog's role
validation and owner resolver are shared with graph emission, including tied
aliases and another stage's artifact. The factory prepays bounded construction
from the opened metadata before parsing, retains the payment with the source,
and moves the result into its real `ComponentStepSource`. Standalone admitted
Gemma targets no longer build setup graphs solely to discover bindings; real
setup measurement and backend qualification remain unchanged. Existing v0
synthesis and the closed stored-target admission rules remain in force.

The initial owned runtime result is a single target artifact. Row-paged roles
must have their own resource group; native multipart expert slabs remain
refused by the existing placement boundary. The tiny host control exercises
actual planning, GGML lowering and `BoundGraph` checks over descriptor
addresses; it does not dispatch GPU work or declare a prepared backend. This
foundation does not qualify native ModelOpt/Qwen serving or multi-artifact
composition, and the expected reduction in construction work is not a measured
latency or memory result.

Main validation: full native build and 191 affected host controls pass,
including six new binder controls. The existing published Gemma 2, 3, 26 and 31
execution cases pass their full-head, state and spill-continuation checks;
the mapped DeepSeek source control also passes (320 head values and 376,832
initialized state bytes). These checks use the existing artifacts, without
republication or full payload hashing. No runtime numerical policy changed.
The construction-work reduction is structural, not a measured speed claim.

The Qwen GGUF target now consumes that binding path after ordinary native CLI
publication (N4b8). Admission validates the approved three source receipts,
complete tensor inventory, stored spec, untied head and PLE metadata. The writer
places embedding and PLE tables in separate groups, preserving the existing
exclusive row-owner guard; stored execution uses those bindings rather than v0
PLE assumptions. Actual v0/v1 full-head, initialized-state and spill-continuation
checks pass. This is the internal paid target route: architecture-only public
selection and stored-drafter admission remain unchanged. ModelOpt/MLX serving,
family migration and N5's all-artifact gates remain open. See the
[publication and execution evidence](experiments/m36-numerical-audit/qwen-joined-mtp.md#native-gguf-publication-and-target-serving--2026-10-13).

Historical M3.6 implementation (superseded by M3.5 U3): the ModelOpt
checkpoint's MTP drafter had a native v1 publication
(`llmp import SOURCE --store DIRECTORY --target TARGET_ID --component mtp [--draft-head IDS]`,
`import/modelopt_qwen38.h` `NormalizeModelOptDrafter`). Its 38 `mtp.*` roles
keep their pinned descriptors and source encodings (BF16 linears), but its
norms' 1 + w is folded into F32 by role, as the target's (below); its
routed experts are relaid out as the target's.
It carries no standalone spec; the importer composes it with the actual
stored target selected by `--target`, validating its spec and tensor inventory
before it places or publishes any drafter output. The
optional selected head gathers BF16 rows of `lm_head.weight` through the
indexed row assembly and writes its I32 map as a generated part, which the
writer emits only after streaming the list file against its whole-content
receipt; the list name enters the importer's options hash. Serving admits
the v1 drafter by its approval row (Mia's list: its source receipts,
complete inventory, the norms' fold and the relayout records, its
composition with the approved native target), composes it through the
row's mapping's drafting recipe (`spec::DraftRecipe`: the native
repeat-pending form; its values extracted declaratively from the actual
target's stored component parameters and context, with the layer count,
selected head rows and expert layout (stacked gate/up, tensor scales:
`ValueOrigin::kTensorPresent`) read from its own tensor inventory, so the
relaid drafter composes with an unstacked GGUF or MLX target of its
geometry, under the pinned composition digest; the head's
token map read through its placement and checked), with no
architecture-named branch.

**The native ModelOpt target and drafter on v0's kernels** (2026-10-15).
The importer relays both's NVFP4 routed experts out into the scale-atom
layout (above, "The scale-atom layout and the importer's expert
relayout") and interleaves the target's n-gram table's rows; its
parameter folds (below) store the norms' 1 + w and A's -exp(A_log) in F32
(2 MB). Both stages take the W4A4 grouped GEMM, as v0's. On `spark-b` the
v1 pair serves bit for bit as the v0 pair (heads, tokens, states,
acceptance), scores v0's NLL exactly and passes the M3.6 speed gate against
the frozen baseline in every cell
([report](experiments/m36-numerical-audit/qwen-modelopt-v1.md)). Without the
folds the norms and A were derived each step: 8% slower decode at C1 and
0.84% lower NLL, the A path's fast-math `expf` differing from the host's
double by up to 4 ulp in 705 of 1,728 values, which routing amplifies.

**Parameter folds by role** (2026-10-15, D-108 as amended). A small
per-channel value a component derives from its stored one at every step
because its instance's flag asks (a zero-centered norm's 1 + w, a
logarithmic decay's -exp(A)) is declared on the role
(`components::WeightRole::derived`: the flag and the fold that stores the
derived value). `import/parameter_folds.h` `FoldDerivedParameters` reads a
stage synthesized from the unfolded outputs and folds every tensor a set
flag derives into F32 on the host (in double, rounded once; under a head
reorder where it has one), a fold covering all its tensors or none; the
stage then records the fold and the mapping's flag rule does not apply to
a source that carries it (`spec::ParamRule::unless_fold`). Bulk weights
never widen: only whole dense BF16 vectors (rank 1, at most 1 MiB in F32)
of one copied source qualify.
The ModelOpt target folds its 148 zero-centered norms and 36 A vectors
(2 MB), its drafter its nine norms, and the MLX import the same (rule 11:
a win generalized across formats). A stage without the folds (a source
whose norms or A could not fold whole) reaches the fused patterns with
them as derived parameters (below).

The importer's other role-driven transforms are declared in the catalog the
same way (`components::ImportTransform` on the role, 2026-10-26): a head
ordering fold's permutation (`gdn.value_heads_tiled`: each GDN role's axis,
unit and the key-head blocks that stay in place, the geometry's parameters in
`ComponentDef::head_ordering`), a converter's extra unit axis dropped (GDN's
and the n-gram PLE's convolutions, a MoE's shared gate), a row-gathered
table's row-interleaved layout, and a MoE's expert projections with the role
a gate stacks into. `import/normalize.cc` and `import/expert_relayout.cc`
apply them by role; expert tables are classified by the selected mapping's
rules alone (never another registered mapping's), paired within one layer's
MoE.

**Split routed experts in ordinary programs** (2026-10-15). Split-part
expert arrays (MLX's affine experts; NVFP4 experts a normalization could
not relay out) execute outside the routed diagnostic: native expert slabs
take a split or scale-atom encoding's parts at 16-byte expert bases
(`engine/expert_slab.h`), stored bindings place them part by part, the
runner binds each part through its array's slab address and pitch
(`RunnerConfig::split_expert_parts`), and a resident grouped source
(`kernels/decode/selected_grouped.h` `ResidentGroupedSelectedSource`) runs
the format ladder's grouped products (split NVFP4, affine, and scale-atom
NVFP4 tables no block-scaled GEMM reads) after a one-block device
preparation (`grouped_route.h`) that counts each expert's pairs, compacts
the active experts' operands and scatters the pairs: no route, no host
round trip, capturable. A row table of several parts gets a group a part
from the writer. Source-encoded norms and A reach the fused patterns as
derived parameters (`planner/fusions.cc` `Parameter`; the selected-HC proof
keeps their weight leaf). The split NVFP4 experts' own fast products (a
grouped GEMV for decode rows, the block-scaled GEMM over split scales) are
not built: the importer's relayout serves the checkpoints that need them.

Ordinary internal component Server admission now shares one catalog-paid
maximum transient compiler allowance across participating LLM aliases, instead
of reserving a separate maximum for each. Image stages retain their separate
paid construction limits. Source/spec/chat owners and live programs remain
separately paid. Driver-thread acquisition precedes graph construction,
including commit-buffer graphs; returned programs retain the construction loan
until destruction or transfer to already paid plans/futures. Capacity stays
accounted when use ends. The [DeepSeek service screen](experiments/m36-dsv4-target/dspark.md#shared-server-admission-and-the-remaining-c2-capacity-wall)
passes serial speculative execution but finds a concurrent-state capacity wall;
shared construction alone does not qualify joined serving or family migration.

Token compilation and each image compiler phase own their fused-inference
memoization. TLS holds only the current scope's routing pointer; storage is
lazy, byte bounded and destroyed at scope exit. Only fixed-size successful
results are retained, with individual LRU eviction and live/peak byte, entry,
hit/miss and eviction counters. Component inventory determines a separately
paid memo subset of construction capacity; bucket replacement includes old/new
overlap. Nested compilers own independent scopes and restore their enclosing
scope, while recursive fused decompositions share the active compiler's cache.

Fixed diagnostic startup can optionally borrow canonical backend capacity for
graph construction and planning, then destroys and refunds the cache before
mandatory lowering/report payments. Releasing a cache keeps inference uncached
until that compiler scope ends. Sources without memo funding compute normally
without caching. Program, graph and artifact identities do not depend on reuse.

The approved DeepSeek V4 GGUF target also consumes ordinary native publication
and stored bindings (N4b9). Bounded integer/real metadata lists preserve all
43 layers and source constants; exact source receipts, complete inventory and
stored spec remain admission requirements. Embedding and three I32 hash tables
have separate exclusive groups, and hash values are checked through a bounded
4KiB read window. No source encoding or numerical policy changes. An admitted empty DS
policy means the same mapping fallback as v0; explicit empty overrides remain
invalid. Actual full-head, initialized-state and spill-continuation equivalence
passes. The internal diagnostic cap is an upper bound at initial physical and
final dynamic admission; existing footprint/handle checks still apply. Stored
DSpark, other formats, public defaults and family/N5 gates remain open. See the
[native target evidence](experiments/m36-dsv4-target/README.md#native-gguf-publication-and-stored-target--2026-10-13).

**Import transform primitives** (`import/transforms.h`). The historical
ModelOpt import's `norm.plus_one` and `ssm.a_neg_exp` convert explicitly
selected BF16 scalars to F32 using binary64 arithmetic and nearest-even
rounding; integer F32 encoding preserves subnormals when hardware float
conversion would flush them to zero. This is their import-time semantic
conversion, not a runtime weight promotion. A refused call changes no output
bytes; finite binary64 exponential overflow is refused, while F32 overflow is stored
as infinity, as the historical converter does. The source-normalization
tables that select these operations remain to be built.

`gdn.value_heads_tiled` means a permutation from grouped value heads to
tiled order, so output head `j*K+g` holds source head `g*(V/K)+j` and
reads key head `g`. The fold is all or nothing for a stage: where any
part of a role it orders is in a format no head permutation moves
(`HeadPermutationPlan::Permutable`: an EXL3 trellis, GGML blocks, and
today an HF block-FP8 matrix of several blocks, which could move by whole
blocks where a head is 128 rows or columns but whose block-granular move
is not built) and the component runs the source
order too (`HeadOrdering::source_order_runs`, `attention.gdn`), OrderHeads
permutes nothing and records no fold, so the stage keeps the checkpoint's
key-grouped order (F17c: Qwen3.8-27B's EXL3 and FP8 releases). The fold's
presence is therefore load-bearing: a stage whose GDN weights are tiled
(a GGUF, a permuted import) must record it, or the grouped order is read. The transform's validated plan enumerates source
bytes monotonically for each part with constant-size metadata: dense
F32, or split MXFP8 codes and their block scales, whose corresponding
head blocks move together without changing the encoding or any byte.
Each part has its own cursor so either can arrive first. Cursor
exhaustion describes complete copy ranges, not successful writes;
the writer must track that separately. No new fold identity is added.
N3b2c extends only this plan to dense BF16 rank-one/two
parameters, preserving their two-byte source encoding. The same per-part
cursor describes complete byte movement; it neither computes values nor
allocates a promoted weight copy. Convolution singleton removal is a separate
caller-owned descriptor reshape. Synthetic complete payload and refusal
controls and independent review passed. Final main checks passed 2,576 native,
2,021 CPU and 135 model/timing cases (182 raw GoogleTest runs), with zero
failures or skips. Format, boundary, header and REUSE gates passed, as did
source, recipe and selected model-binary guards (2026-10-11). This foundation
does not establish a checkpoint's source head order, apply a source transform,
normalize a model, publish an artifact or admit a runtime profile.

The bounded part-route executor (`import/route.h`) applies checked copies,
head-permutation cursors and historical scalar folds with constant metadata,
caller-funded workspace and sink-acknowledged coverage. Cancellation, failure,
reentry and moved-from cursors refuse further writes. The existing writer
uses this executor only for its copy routes. Independent review, 44 focused
controls and isolated checks (2,581 native and 2,026 CPU tests) passed with
zero failures or skips and quality gates. Combined checks passed 2,587 native
and 2,032 CPU cases; main build, 44 integration controls and all 135 model/timing
cases (182 raw GoogleTest runs) passed with zero failures or skips. Source,
recipe and model-binary guards and quality gates passed (2026-10-12).
ModelOpt/MLX mappings, multipart/gather normalization,
source head-order authority and new publication/admission remain open. This
helper does not authorize resident BF16 expansion.

The owned indexed part plan (`import/indexed_parts.h`) checks complete source
dispositions and multipart coverage before assembly. Numeric expert and row
gathers retain physical source order separately from destination order;
shared tensor scales, descriptor reshapes and encoding-preserving head
permutations use the same checked routes. Allocation-free preflight charges
new planner storage before taking checkpoint ownership. Eight full-payload
and refusal controls, 2,595 native and 2,040 CPU cases and quality checks
passed with zero failures or skips. Main build, eight integration controls
and all 135 model/timing cases (182 raw GoogleTest runs) passed with zero
failures or skips. Source, recipe and model-binary guards and quality gates
passed (2026-10-12). Geometry validation does not authorize a source mapping,
authenticate checkpoint bytes, publish an artifact or admit a model.

Historical M3.6 implementation (superseded by M3.5 U3): a separate closed
ModelOpt target normalizer (`import/modelopt_qwen38.h`)
uses an owned indexed part plan. It validates the complete source set with
finite role/index grammars, including explicitly classified MTP, vision and
activation-scale entries, and reads exactly 280 bytes of pinned PLE semantic
parameters. Canonical parts bind through a native declarative Qwen3.8 mapping
and the shared component validator. Numeric gathers preserve split NVFP4
expert matrices and the ngram table; one inherited table scale remains one
part, and expert tensor scales bind to the weight role exactly once. Dense
BF16 parameters remain BF16 with explicit transient norm/log-A computation;
the plan describes byte-preserving BF16 and MXFP8 head permutations. Only the planned
head-order transform contributes a fold; historical converter assertions and
execution policies are absent. Unknown roles, indices, part coverage, source
formats or configurations refuse normalization. This API produces an owned
plan, not a published artifact or runtime admission. Independent challenge, 26 main focused controls, 2,599 native and
2,044 CPU checks, all 136 model/timing cases (183 raw GoogleTest runs) and
quality gates passed with zero failures or skips (2026-10-12). The confined
actual-source metadata control produced 1,886 canonical parts over 1,212
logical outputs; it read only the 280 semantic bytes. The writer qualification
below separately establishes complete source authentication and execution of
the planned transforms. The bounded
[source inventory](experiments/m36-modelopt-normalization/source-inventory.json)
records all 139 observed descriptor patterns and the separate semantic receipts;
its diagnostic categories alone do not qualify the mapping.

The native writer (`import/writer.h`) uses one placement and publication
path for owned copy-only plans and closed ModelOpt indexed-part plans. It
checks complete canonical bindings and destination coverage, streams each
whole source member through its checked route, and scatters expert slices
without decoding resident weights. Physical source order is independent of
numeric destination order. Metadata funding covers member/cursor/placement
storage before allocation or filesystem mutation. Semantic parameters are
reauthenticated from the same source stream, alongside parsed-prefix and
supplied whole-file digest checks. Planned fold indices become canonical
applied-fold receipts only after all routes and source checks finish.
Stored-spec validation, complete file/chunk readback, durable publication
and verified reuse remain common to both inputs. All 21 focused host controls
passed with zero failures or skips, including independent full-payload
multipart/permutation/expert-scatter comparisons and malformed-owner,
semantic-mutation and unpaid-work refusals. Final Spark checks passed
2,601 native, 2,046 CPU and all 137 model/timing cases (184 raw GoogleTest
runs), with zero failures or skips; main built and passed the 21 integration
controls and quality gates (2026-10-12). Actual publication authenticated
all 38 source files (105,872,821,791 bytes), preserving 103,797,070,596 weight
bytes in 25 verified files and 66,261 chunks. An independent destination-order
oracle compared every byte of all 468 permuted parts (2,153,140,992 bytes);
complete source hashes and writer readback cover the remaining payload.
The 8 GiB, zero-swap run completed in 31 minutes, reached its memory cap
and incurred no OOM kills. This API extension
does not admit a runtime model or import MTP/vision components.

The `llmp import` CLI uses registered `spec::Mapping` data for container,
architecture and quantization recognition and source normalization. It consumes
the authoritative mappings directly, with the selected container passed to
normalization and declaration validation; there is no independent normalizer
registry, copied projection table or per-model normalizer. The CLI has no family
dispatch or vocabulary constant. Recognition is not admission authority: the
generic normalizer validates the complete source contract and refuses
unsupported inputs without falling back to another mapping. Existing flags,
ordinary/archive source verification,
parsed-prefix receipts, publication/reuse results and post-publication archive
events use the same writer flow. The requested metadata ceiling covers both
the owned plan and the writer, with reader storage bounded separately.

Independent challenge and main checks passed 22 import integration controls,
2,602 native, 2,047 CPU and all 137 model/timing cases (184 raw GoogleTest
runs), with zero failures or skips; quality and source/recipe/binary guards
passed (2026-10-12). Confined actual CLI checks refused normalization at
1 MiB and writer funding at 512 MiB without creating a store. Funded ordinary
CLI publication then used its default 4 GiB metadata ceiling: every one of the
38 complete source hashes in the published receipts matched the fixed pins,
all canonical bindings and expert geometry passed, and the independent oracle
matched all 468 full permuted parts. Common writer readback verified every
artifact file and chunk before publication. The same 8 GiB, zero-swap hard
domain paid the process and file cache. This ordinary CLI proof checks the
fixed source hashes after publication; archived input additionally enforces
its supplied hashes during the source stream. No new ModelOpt archive event,
runtime, MTP, vision or migration admission is established by this control.
See [the writer contract](artifact-format.md#native-writer).

Still to come: AWQ's and GPTQ's layouts, the complete fold catalog (MLX's and
EXL3's sources need theirs: MLX's stacked experts and moved convolution
axes, EXL3's packed sign vectors), the remaining writer normalization
domains and the admission gate.

## Execution

One runner, holding the skeleton as today (weights, live state, planned
shapes, graph runs, prefill lookahead, resources, cohort) plus what every
family re-implemented:

- **Slot and state lifecycle**: spill, restore (prepare and complete),
  clear, idle clear, adopt, place checks, closure refresh, reclaim
  candidates, written-back checks, recovery in place, all derived from the
  components' state contracts. Where today's copies disagree (the Gemma2
  restore guards above), the reconciled behaviour is chosen once and tested.
- **Wave composition**: joins compatible requests by the components'
  batching capabilities, with independent outputs and per-owner state; one
  composer for every model.
- **Prefill orchestration**: chunking, lookahead, capture-ahead, fresh state
  preparation and dependency cuts, once.
- **Decoding modes** (D-068): plain, sampled, scored, and speculative with
  any number of drafters (in-checkpoint MTP, companion assistant, block
  drafters such as DSpark), verify, accept and rollback through the state
  contracts; block diffusion when it arrives. This closes plan.md's "one
  target, at most one drafter" gap.
- **One interface to serving**, per pipeline kind, with a virtual call per
  unit of work at most; nothing virtual per kernel.

**As built: repeatable drafter progress** (G3c2a). Components may declare
cache/token/feature coordinate relations and a repeat-pending policy.
Its fixed 64-byte I64 control is ordinary cataloged state, with layout-bound
validation and completion-owned publication and hydration. Accept, whole
discard, prompt companions, checkpoint restore and fresh-runner adoption
preserve the declared pending schedule. Private draft writes require exact
owner/unit permits and checkpoints cover their bounded backward replay
tail. Version 1 contracts coexist with the opt-in version 2 MTP embedding
and replayable QSA contract; default mappings and serving remain unchanged.
The shared runner derives side-row IDs from authenticated token history
before admission, with explicit rows authoritative. Ordinary native component sources
refuse multi-owner repeat-pending execution before state mutation. An internal
owned target/MTP domain now accepts it only with complete source composition,
replayable state and explicit mode/backend permission. The actual two-owner
unequal-pending screen passes complete finite heads, checkpoint/spill restoration
and changed-input capture replay. Draft sampling uses the installed head width
and immutable selected-token mapping; v0 multipart row tables reconstruct their
logical format through the shared artifact assembler. Joined arithmetic and routing
qualification is a required follow-on before serving recipes or migration gates:
quality uses a reference implementation of the same quantized checkpoint,
while original-model evidence is needed for claims of closer agreement with
the original. State restoration must reproduce the same selected implementation. The bounded
selected-HC recipe screen (G3c2b1b1) is evidence for a default-off native
recipe correction only: its 09c report found equal K1/K3 head inputs and logits
across all 47,172 vocabulary logits per owner, while its four K3 products had equal
weights, consumed inputs and outputs across the compared columns. The earlier
08 report found unequal K3 product outputs despite equal weights and consumed
inputs. These are bounded operation observations; branch names are
source-resolved from bound fields and immutable compiled source, not new
dispatch instrumentation. The cleaned correction also passed a model-free
`hc.mix` regression through the canonical output-row producer and normal
`StepProgram`: complete mixed outputs, ragged owners and changed-input replays
of the same recorded program. This component-only test is separate from the
full-vocabulary diagnostic and does not cover target/drafter state. The bounded owned-domain
[joined state/replay screen](experiments/m36-numerical-audit/qwen-joined-mtp.md)
passes. The actual Llm/StateKeeper C2 control additionally preserves both
stages of two conversations across sequential owners: cold hydration executes
no prefix, and eight fresh continuation heads plus complete initialized-state
coordinates and payloads match the same selected implementation. It uses the
ordinary target policy without `owner_row_invariant` and the existing drafter
replay policy. The internal Server selector now derives a paid domain from the
actual resolved composition and passes a separate C2 control using existing
mapping defaults: real prompt futures, retained turn checkpoints, cold
fresh-owner hydration and eight finite new continuation heads. Public model
selection remains unchanged. Broader quality against the same quantized
reference, OS-process/GPU restart, production admission and full-family gates
remain open under G3c2b1b2. See
[the selected-HC evidence](experiments/m36-selected-owner-hc/README.md) and
[the model runner](engine.md#the-model-runner) for the state, completion and
checked numerical scope.

Kept state written by today's runners (D-105) is keyed by layout IDs such
as `gemma3-4b-f16-kv-device-v1`. Those IDs are bumped and old kept state
discarded rather than migrated; per-model settings and calibration
(D-103) are re-keyed from family to spec.

**As built: the serving adapters** (2026-10-09). `runtime/serving.h`
and `runtime/engine_image.h` are the one adapter of the LLM and image
pipeline kinds over the shared runner ([engine.md](engine.md#the-serving-adapter),
[runtime-serving.md](runtime-serving.md#engine-backed-models)), every
`Llm` unit of work mapped to the runner, the wave composer, prefill steps
and the decoding orchestrators, every state verb to the slot lifecycle,
settings from D-103's layers. `Server::Make` dispatches a family to them by
its mapping's pipeline kind once a diagnostic set of architectures names
it (Gemma 2's, Gemma 3's and Gemma 4's by default since their wiring); an LLM's parts
are its synthesized spec, its components' layout and batching and a
`ComponentStepSource` under the mapping's policy over a `GgmlBackend` on
its own stream, with cuBLAS over a workspace the runner maps
(`RunnerConfig::kernel_memory`) and device greedy tokens, built for
Gemma 2, Gemma 3 and Gemma 4 (with its assistant) so far. The kept
layout starts with `model::KeptLayoutId` of `spec::BoundDigest` and every
stage's layout. When the source supplies a prepared execution identity,
`ModelRunner::Setup` folds it into that same opaque layout once, before
registration. Both kept-record validation and slot adoption/checkpoint restore
therefore reject a different declared backend, tuning or numerical domain.
The startup kernel micro-tuner records each workload's result (winners or
none) under `<state>/tuning/kernels/` and later starts reuse it unraced, so
timing noise never changes a restart's tuning and with it the identity
(RE-110).
The fold reuses the existing digest storage; legacy/null sources retain their
original layout. Ordinary serving currently supplies no required execution
domain, so this is protection for sources that actually declare one, not a
claim that every shared recipe has acquired numerical admission. The kept
record retains format version 2, a spill file per
stage (D-112); a model refuses the other version, so the M3 runners' kept
state is discarded at a family's switch. The image adapter is a shell
until Qwen-Image moves: it registers and pages its runner, and its work
refuses. `engine_llm_test` runs `Llm` sessions over it on the fake
backend: prompts, joined prompt and generation waves, greedy device
choice, speculation with two cascaded drafters, spill and restore, a turn
checkpoint's restore, recovery, and a restart adopting a version 2 record
while refusing a version 1 one. The prepared-identity correction passes the
main Spark A native build and all 229 host controls across nine targets,
including changed-identity refusal and same-identity stage-file continuation.
No GPU run or wider numerical-domain qualification is claimed.

**Cold kept-state hydration (G3c2b2b).** An adopted prefix may be eligible
for reuse before its repeat-pending drafter progress has been read from disk.
That eligibility requires the current owner's replacement ticket and no
active restore, borrow, verification or owed work. The adapter hydrates the
saved state before execution; execution readiness remains separate from
reuse eligibility. A partial restore capacity refusal preserves the prefix
and ticket for retry. Native build and 77 focused host/fake controls pass on Spark B,
including complete state/hash preservation without extra model steps and
independent restoration of cold peers. These controls do not qualify GPU
arithmetic, served performance or the joined-family gates.

**Qwen3.8 sole-owner serving (G3c2b2a).** An internal, default-off diagnostic
route composes native Cutlass and GGML experts, GGUF and the native MTP replay
stage through this adapter. It requires one actual slot and keeps joined
repeat-pending execution disabled. Four focused Spark comparisons pass:
depth-two MTP full logits, the default depth-three token schedule, native
GGML experts and GGUF plain decoding, each including a continuation turn.
Two startup ownership/refusal controls, 2,500 native non-model tests and
1,955 CPU-only tests pass. All 124 model/timing registrations pass, including
two authenticated selected-head fixture reruns after the full run skipped them.
The full-pass drafter's configured depth is deducted from usable context;
ordinary and disabled drafters keep their existing context. Broader state,
quality, swap, cohort and matched
1% gates remain open; the legacy runner stays in place.

The vendor-free `engine/execution_contract` value types separately seal an
ordered numerical-domain declaration and execution inputs (effective policy,
pattern and registry identities, device/tuning facts, declared backend recipe,
build and selector identities, and allocation guarantees). They own their
inputs and reject incomplete declarations. These values do not discover
companion work or admit an operation: authoritative production backend
declarations, source/plan/kept integration and complete operation admission
remain required before a component can require this contract. No production
adapter declares that identity yet, and the model spec identity is unchanged.

Diagnostic snapshots now use `runtime/SnapshotStore`, one bounded,
catalog-charged pinned allocation for initialized state plus aligned captured
ranges, token history, cursor, layout, optional execution identity and decoding
metadata. A move-only capability names the completed capture's store,
generation and live branch issuer; it exposes no writable state pointer.
Foreign, stale, incomplete and incompatible restores refuse before history
funding, settlement or state copies. The server reuses this allocation and its
existing reclaim retry; its diagnostic hash authenticates the capability and
covers only initialized payload bytes. A failed copy retains the entire
allocation and charge through the node's completion-aware pinned retention and
prevents reuse. Any failed release also permanently disables the store: the
node retains the allocation only if it still owns it, since a bookkeeping
error can follow the physical free. Explicit node-lifetime invalidation also
protects stores that outlive teardown. Legacy direct raw-buffer APIs keep their existing behavior
when no execution identity is declared; a declared or unavailable identity
refuses those APIs. This snapshot protocol is not numerical-domain admission
or production backend qualification.

### The speed policy

A speed-only feature (speculation, a fast path, a joined form) runs only
where it wins (AGENTS.md rule 11): its measured gain over the better
baseline is at least 1.05x (`execution::SpeedPolicy::kWin`), or a smaller
gain proven with at least three runs per arm and non-overlapping ranges.
Elsewhere the engine picks the baseline, and a cell where the feature
runs slower is a failed gate. The choice is generic engine logic. It
works from measured costs (shape, batch width, acceptance, calibration),
never from a per-model or per-family switch. A mapping declares only
capability and correctness envelopes. A choice that follows a moving
estimate keeps a preference while the gain stays at or above `kWin` and
takes one up only past `kEnter` (1.05 x 1.03), so a noisy estimate near
the line does not flap. The feature never stays preferred below `kWin`.

**Speculation** (SpeedPolicy-1) uses `execution::AdaptiveWaveMode` for
every speculative model: learned drafters (MTP, DSpark, DFlash2) and
history-copy drafts alike, at every width from a lone request (1) to 8.
A draft-verify wave runs while the moving average of the tokens it
commits per request, divided by the measured cost at that width (the
wave's time over a plain wave's), is at least `kWin`. A verify counts only
when it is full: it takes the whole depth its drafters were given after
the wave's shared cap, and neither the reply's end nor the context cuts
it (`en::DecodeOutcome::full`). Each width keeps its own average. Greedy
waves and waves with a sampling member keep separate averages and costs.
The scalar step (the serial chat and completion paths) follows the
width-1 choice too. The form at each width is the policy's choice, so the
history default is no longer tied to a family: `history_rows` is on
wherever a model's multi-row verify is qualified (GGUF, no drafter). The
wave costs are calibrated in service for every model
(`runtime/calibration.h`); there are no family cost tables. At a width with
no cost in force, speculation runs until it has three timed waves, then
both forms run in turns of four waves (`WaveCostExploration`, plain first)
until the width's cost is settled (`CalibrationSamples::SettleWave`), or 64
waves have run; waves at 32,768 positions or more, which are never timed,
do not explore. A cost settles at eight timed waves of each form (the
medians' ratio), or after three of each where even the samples' extremes
agree on the choice at the width's measured acceptance. A wider width whose
speculative waves win against a narrower width's plain waves settles with
no plain wave of its own, when those plain waves read no more context than
any of its verifies (the members' positions summed): the same weights and
fewer rows and cells, so that ratio is an upper bound on the cost. The
width's own plain waves, if any, count among them, a loss is never
inferred from the bound, and a bound holds only in its service: it is
never recorded, and once its width's acceptance falls so that the bound
chooses plain, eight of that width's own plain waves measure the cost,
which replaces the bound (a bound in force all service made Qwen3.8 run
plain at four requests against a cost of 2.54 whose measurement was 1.86,
SpeedPolicy-1's gate). This bounds exploration's loss where speculation wins
big (Gemma 4 31B at four requests, about seven tokens a verify) and
where plain waves cost much more than speculative ones per token (Qwen3.8
at one). A turn's first speculative wave pays the drafter's catch-up, so
it is not timed, and only steady waves are timed, so the graph-capturing
waves a shape's first uses run do not end speculation's lead.
A verify counts whether or not its wave's owners were joined (a
mapping may verify them alone). A settled cost takes effect at once.
Greedy costs are also recorded for later starts; sampled costs are
measured in each service. Eight timed waves of each form in the service
(of the latest 64) then set the cost in force by their medians' ratio,
replacing a record's or an early settle's (not a configured one), and keep
following them; a record more than 1% off is rewritten (a width seen only
in reply tails is recorded from three of each). Before a width is
measured it takes the form of the nearest width with a measured cost and a
decided average (the wider first: a tail of a plain wave runs plain;
DeepSeek V4's width-2 tails took 0.13 s verifies for one token a request),
or speculates where none has, and its exploration leads with that form;
while plain is chosen at a width (the probe
clock counts only those waves: not exploration's, or any while
speculation is preferred), two probe waves follow every 64 there; a probe
whose verifies were cut short still counts toward its pair (as one kept
token), so a pair always ends.
A width's average weighs its first waves equally (weight 1/seen until
that is below 1/32), so one atypical wave at a reply's start does not
decide it; a probe's acceptance then weighs half (the only evidence
while plain runs). Each probe pair that leaves plain preferred doubles
the interval (to 1,024), unless the pair's own tokens would have won, and the next interval is at least long enough
that probes lose at most 1% of plain's time (a drafter's catch-up over a
long plain run cost DeepSeek's probes about six plain waves each at four
requests, where both forms tie, and 4% of its C4 decode at a fixed 64).
A probe's charge beyond its width's cost is measured from a service's
first three pairs whose two waves are at short context and all-OK (their
time over a steady short-context plain wave's; the largest of the three;
a wave that planned or captured a graph counts only at a shape known to
have draft-verify graphs, where it is the probe's own recurring cost, such
as a catch-up shape;
a pair whose first wave takes speculation up again ends there and is
charged from that wave, which paid the whole catch-up; a pair with any
wave not timed sets nothing) and then held, so probe spacing reads no
clock afterwards. The largest, not the median: the catch-up grows with
the plain run before it, and the measured pairs follow the shorter
intervals. The bound
assumes a drafter's catch-up does not keep growing with the plain run
past those pairs' intervals (64 to 256 waves). The causal (prompt plus
generation) path's probes are not timed. Speculation preferred again
starts the interval over, and leaving it starts the next interval at the
length that bounds that probe's measured loss the same way: each return
to speculation pays a catch-up, so an average that wanders across the
line (DeepSeek V4 at four requests, kept 3.2-3.4 against a cost of 3.0)
pays one charge a long plain run instead of one every 64 waves, which
had left auto slower than either pure form there. A due probe runs only
at a run's plain shape (the plan-cache entries its plain waves use;
consecutive waves of the same requests form a run) beside which
draft-verify waves already ran twice (planned, then captured, D-090);
elsewhere it waits, keeping no count, however long (acceptance following
resumes when such a shape occurs; a width that knows no such shape, as a
calibrated service that started plain from its record, probes at its
first due wave, or it would never measure an average of its own): DeepSeek V4's first probe at a new
turn's shape took 0.63 s + 0.28 s for 26 tokens, graph building for a
probe that then ran plain again, and r8's "run anyway after one more
interval" probe 0.65 s (about eight plain waves).
A width near the line (its pair's or latest eight waves' tokens a request
over cost within 1/1.05 to 1.05) probes so its pairs' whole time, not
only their loss, is at most 1% of plain's, and doubles the interval (to
16,384) with each near-tie pair or run in a row: a near tie neither wins
nor loses by probing, it spends time on it. A probe that takes speculation
up starts a trial on its counted waves' tokens a request: once two or more
samples' mean plus one standard error is below 1.05 x cost, plain is taken
again at once (the average set to that mean), rather than when the slow
average follows (DeepSeek V4 C4 ran eight draft-verify waves on one high
probe wave at a true ratio near 1.02, SpeedPolicy-1 r8); a mean minus one
standard error at or past it ends the trial. A calibrated service starts
from each costed width's recorded greedy average (`wave_kept`), decided
at once, and its recorded plain wave time (`plain_wave_ms`, what probes
are charged against), so it starts in the recorded better form rather
than speculating first (r8: six draft-verify waves at each start). A greedy width's
charge is recorded with the calibration (`probe_charges`) from its first
charged pair and as later pairs raise it, and a calibrated
service starts with it, until its own first charged pair replaces it. A
probe waits for a wave whose every member has a full verify's tokens left
(one on a reply's last steps keeps no more than plain and builds a new
shape). These probes are the policy's measurement cost.

Still owed (SpeedPolicy-2, audit rows J1c, J2, J3, U7c, F4a, SampSpec):
the choice between joined and lone owners by read class and width (J1c's
`joined_prompt_rows`, Gemma 4's `owners_alone` rules), U7c's per-mapping
`compact_expert_min_rows`/`vector_floats`, and SampSpec's choice of the
sampled form (plain, host-q or device point mass) per width from the same
calibrated unit costs. HDraft-b's fill rule (verify rows up to 8,192 past
positions, `engine/decoding.cc`) stays an interim constant until verify
plans are keyed by total rows (S1b-2a).

## Other pipelines

The same IR, components and runner serve encoders and generators. A
pipeline is a composition of models (D-089) with typed hand-offs: a vision
or audio tower's features into a decoder's side input, a text encoder into a
diffusion transformer, latents into a VAE, codebooks into a speech codec.
Shared blocks (attention variants, norms, GLUs, convolutions, rotations)
are the same components the LLMs use. Qwen-Image moves onto them after the
LLM families; decision models, embeddings and speech arrive as specs.

**The token-to-typed port contract** (I2/I4, 2026-11-04). A token stage
publishes final-norm rows to a typed stage through a hidden prompt
(`Llm::Branch::BeginHiddenPrompt`; [engine.md](engine.md#hidden-steps-and-device-ports)):
rows F32 `[width, rows]`, packed in prompt order, copied inside the token
step's job into a `HiddenPort` the consumer reserves exactly (published rows
× width × 4 bytes, its own resident runtime or live-state memory), valid
once that job completed. The typed stage reads them on its primary input;
the composite runner validates typed stages itself. Reading the token
stage's output-head rows (Clef's option tokens) as a borrowed read-only
weight, through `GetRows` in the tensor's source encoding (D-108), is the
intended design and is refused at admission until it is built.

### Image pipelines

An image pipeline's graphs depend on each request's geometry. Flow and VAE
component artifacts store their complete topology and `Stage::scalar_bindings`
for integer geometry parameters (D-122), named from one closed vocabulary
(`spec::kStageScalarNames`, checked at import and admission). Serving copies
and binds those specs using checked request dimensions (it supplies every
name; each stage binds what it needs) and the stored family profile, then verifies
actual inferred stage outputs against that geometry. It preserves stored
components, weight bindings, links and exports. The text encoder still builds
its request graph through `spec/image_spatial.h`. Mapping-owned `StageRecipe`
data expands flow and VAE topology at import, its values expressions of the
mappings' value language over the family's parameters and the component's
config and tensors, with finite repeats, branches and conditional parameters.
One visitor walks a recipe (`import/stage_recipe.cc`) in four policies: a
static check of every step and expression, a collection of the names it
reads (its config keys, for their classification), a counting run of the
expansion over the actual source, and the expansion itself, which charges
each node what counting counted; normalization's bound uses those counts,
not a separate model of the expansion. Only the expanded ordinary spec is
serialized. One VAE mapping (`spec/mappings/qwen_image_vae.cc`, source
classes `AutoencoderKLQwenImage` and `AutoencoderKLQwenImage21`) imports both
Qwen-Image-2.1's VAE (in its composition, where its values are the family's)
and Ming-Image's (standalone): its dialects are what the checkpoint says,
its kernels' rank (2-D, or causal 3-D kernels whose first frame reads their
last temporal tap: `conv.spatial`'s `temporal_kernel`, a strided view of the
source bytes) and its config's `is_residual` (duplicating up blocks, or
upsamplers that halve their channels, BF16-rounded norms and a clamped
output). Family hyperparameters are data
(`spec/image_family.h`). An image mapping (`spec/mappings/qwen_image.cc`
for `QwenImage21Pipeline`) names the pipeline's components (each a
composition role, a stored stage, its accepted architectures and the
family kinds its stage holds), where each family parameter comes from (a
key of a component's config.json or of a kept pipeline file such as
`scheduler/scheduler_config.json`, or a constant the source library fixes
in code: the timestep embedding's 256 channels, period 10,000 and scale
1,000, the pipeline's timestep divisor and the rotation's θ), what the
source must say besides (its activation, residual VAE, exponential time
shift, ...), the checkpoints' tensor names, its serving recipe (whose
serving rule is the planning policy every stage plans with), the tokenizer
it keeps and its prompt renderer's name (`chat::FindImagePromptRenderer`).
`ValidateImageMapping` also refuses names that would bind one tensor to
two roles. At import, `SynthesizeImageFamily` makes the family spec: one
stage a component, each one layer of family components
(`image.text_transformer`, `image.flow_transformer` with
`image.flow_schedule`, `image.vae_decoder`) whose parameters the schema
reads as its types and range-checks; the composition keeps it as its
`spec.json` (D-113). Each component artifact keeps the tensors its mapping
names; the ones it names as left out (`ImageComponentRule::ignored_tensors`,
whole names with an optional `{layer}`, and `ignored_tensor_prefixes`, matched
by the one rule both import routes apply, `import::IgnoredTensor`: the text
encoder's vision tower, output head and final norm, the VAE's encoder and its
up blocks' temporal convolutions, which text to image never runs) are not
imported, and any other tensor is refused, as on the LLM route. Each also keeps a spec of itself at a minimal
geometry; since that spec binds every tensor in one spatial layer, the
importer groups the tensors as the component's structure divides them
(`import::ComponentPlan::groups`: the text encoder's token table and one
group a layer, the denoiser's globals and one a block, the VAE decoder's
up blocks one each and the rest of it one). The reference pipeline's entry in
`runtime/approvals.cc` (`ImageApprovals`) pins the composition's kept files and
family digest and each component's sources, encoded inventory and spec digest;
`ReadImageAdmission` (`runtime/component_admission.h`, D-119) always validates
the composition roles, stored family, each component's spec, source receipts,
folds and encoded tensor inventory. Historical recognition is an optional
performance-policy overlay when the complete composition and component source
closure matches. Numerical evidence is independently bound to the authenticated
composition identity and each operation's encoding, site, device and shape;
a changed valid encoding does not inherit the historical checkpoint's grants. Admission reads the family through the schema as
the profile for request geometry. Flow/VAE templates
retain their stored topology and bind only declared scalar inputs; their
retained metadata and request copies are prepaid from the actual stored spec
inventory. Each stage's DAG wiring is carried in `spec::Stage::links` and
`exports` (D-122) and executed through `engine::StagedExecution` in
`engine/staged_execution.h`. The current mapping requires patch size one;
other patch layouts need their own stored profile and typed boundary contract.
Serving finds the mapping by the composition's architecture and takes the
components' roles, the tokenizer, the prompt renderer, the policy and the
default tuned attention rows from it.

A configured standalone spatial component resolves its mapping from the actual
container and source class, then expands the same recipe through `NormalizedPlan`
and the shared artifact writer. Derived tensor roles determine its inventory and
storage groups. Optional raw source-axis constraints compare every declared
container axis before publication, including the original channel factorization
of folded causal kernels. Quantized GGUF formats retain their encoded extents;
source tensors outside the derived inventory require explicit mapping omissions.
This import capability does not qualify a new full generation pipeline.

For an affected-stage re-import, `llmp import --reuse-component ROLE=ARTIFACT_ID`
can explicitly retain an unchanged prepared component. Before any publication,
its complete archive source receipts, canonical spec and tensor inventory must
match the current plan, and its manifest's importer record the plan's mapping,
mapping version and options, with no fold or relayout (a component plan makes
none). This authenticates existing metadata and retains prior prepared weights
without another payload pass; it does not newly deep-verify payload bytes
(D-109).

### Composite pipelines

Decision, embedding, speech and video pipelines share one generic runner,
`runtime::EnginePipeline` (`runtime/engine_pipeline.h`), and register in
`Server::Make` from their composition's stored spec kind through thin
adapters (`EngineDecision`, `EngineEmbedding`, `EngineSpeech`,
`EngineVideo`) that name only their kind. No family code is in it.

- **The stage graph is stored spec data** (`spec::PipelineStagesOf`,
  `spec/stored.h`): a `target` stage is a *token stage* (run by an ordinary
  `Llm` on the pipeline's stream, its slots, prompt chunks, joined waves,
  paging and fences the LLM's own), every `encoder`, `text_encoder`,
  `denoiser` and `vae` stage a *typed stage* (a stateless spatial graph on
  one `StagedExecution`, a second model root of the same stream, so a fence
  of the stream is acknowledged by both). The one edge into each typed stage
  is: a typed stage's `reads` of a token stage's tap (`kTap`: a device port,
  below), a speech talker's generated tokens (`kTokens`: the first typed
  stage of a speech pipeline with no read), the previous typed stage's export
  (`kCarry`) or the request's input (`kRequest`: a video pipeline with no
  token stage). Refused: drafters, typed-stage taps or state reads, a second
  read, reads of anything but the token stage, the hyper-connection streams,
  a width mismatch, and a decision or embedding head that reads nothing.
- **Admission** (`ReadPipelineAdmission`, `runtime/component_admission.h`)
  requires the token stage to be the target its component artifact stores
  (but for the composition's name, artifact index and added taps: the LLM
  that artifact serves is what runs), no artifact under two roles, each
  typed stage on a component other than the token stage's (one artifact's
  weights register once; typed stages of one component share one
  registration), with stateless spatial fragments only, binding only its own
  tensors, and validated alone against them.
- **A batch is one geometry.** Requests are owners of the typed graphs (at
  most `components::kMaxSpatialOwners`, and the token stage's slots); their
  prompts join in prompt waves and their generations in decode waves, then
  each typed stage runs once over every owner (`StagedProgram::observe_all`
  returns each owner's output). An equal row layout keeps the installed
  graphs and plans and compiles nothing (only the request is replaced);
  another layout is a geometry replacement, measured as an image's is,
  whose plans start cold. The layout is every owner's exact rows and typed
  ports. A kind whose typed stage masks padding may run a geometry larger
  than its requests (`PipelineInput::typed_rows` and its ports): the
  decision adapter keeps the installed head geometry while it holds a
  batch and grows it to round counts otherwise, so similar batches replace
  only the request (P1). Speech and video still replace their geometry per
  exact layout (owed before their routes serve). Every request's branch is
  cleared after its token work: a pipeline keeps no conversation.
- **Device ports** (`engine::HiddenPort`, the I2/I4 port contract). A tap
  edge's rows land in the first typed stage's *external* ports
  (`StagedPort::external`): pinned runtime memory the typed executor owns
  (its owner's, so the runner's coverage check accepts it), F32
  `[width, rows]` with a row's channels contiguous, written by the token
  stage's own jobs and read by the typed graph through its token-rows input
  root (`SpatialBuildOptions::token_rows`, which transposes into the channel
  layout before the first component). The producer is the engine's hidden
  export (`EngineHiddenExport`: each request's `Branch::BeginHiddenPrompt`
  into its port, the hidden sessions joined in prompt waves, the branches
  cleared after). A tap edge's token stage measures hidden prompt shapes at
  setup (`ComponentBuildOptions::hidden_prompts`), and Setup refuses one
  whose hidden rows are not the edge's width. Only post-final-norm taps are
  admitted: they are the rows the engine exports. **Borrowed weight-row
  reads** (P1): a typed stage may bind a tensor of the token stage only for
  a `WeightRole::borrowable` role (a row-read table: `lookup.rows`, a
  decision head's output-head rows); admission refuses any other borrowed
  binding. The spatial compiler validates it against the lender's tensor
  (`components::WithBorrowed`), its leaf (`WeightRef::stage` =
  `kLentStage`) reads the token runner's resident resource in its source
  encoding, and the staged executor leases the lender's extents its
  programs touch (`StagedExecutionParts::borrowed`). A tap edge's typed
  stage may take ports beside the rows (`SpatialBuildOptions::inputs`; a
  decision head's layout, `spec/decision.h`); padded port rows are zeroed
  on the token stage's stream before its export.
- Every kind's route stays refused (`400`) until a P slice qualifies a
  composition of the kind; the generic runner's tests (a fake-backend
  end-to-end test, a Qwen2.5 0.5B GPU fixture with a trivial typed table
  lookup and one whose typed stage reads its hidden rows) are fixtures of the
  runner, not model claims.

### Vision encoders

A vision tower is an encoder stage of shared components (slice P3a; D-107),
imported from a GGUF mmproj by one mapping (`spec/mappings/vision_siglip.cc`,
llama.cpp's `clip` architecture) whose stage recipe selects the topology by
the checkpoint's `clip.projector_type`; any type it does not map is refused
at import. The component artifact stores the stage (role `encoder`, a
configured spatial component, `import/image_pipeline.cc`
`PlanSpatialComponent`), its weights in their source encodings.

- **The input contract is the first component, `image.input`**
  (`components/vision_blocks.cc`): its parameters are the reference
  processor's geometry and resize (filter, aspect-preserving pad and pad
  color) and the channel mean and std. The host decodes and fits the image
  (`chat/image_decode.h`: a PNG by stb_image, a JPEG by libjpeg-turbo with
  Pillow's settings (P3a-3c), every bound checked on the header first; `chat/image_preprocess.h`: llama.cpp mtmd's Pillow-compatible
  resampling), hands the stage F32 rows `[1, width * height, 3]` of byte /
  255, and the component reshapes them to planes and normalizes on the
  device. `runtime::VisionInputOf` reads the contract from the stored spec.
- **Gemma 3 (SigLIP so400m):** `image.input`, `conv.spatial` (the 14x14
  patches), `embedding.position` (the learned positions), each block's
  `norm.layer` (the LayerNorm with bias the decision head shares, over planes), three biased `projection.spatial`,
  two `concat.spatial` and `attention.spatial` (full bidirectional
  multi-head attention), the output projection, `residual.spatial`, the
  MLP's two projections (GELU-tanh), the post-LayerNorm (`norm.layer`), `pool.average`
  (4x4), `norm.rms` and the projection into the language model's width
  (`transposed`: the mmproj stores it `[out, in]`). Its output is the
  image's 256 rows, which a prompt takes as injected rows
  (engine.md, "Injected rows").
- **Served with its LLM (D-129, slice P3a-2).** A model entry naming
  `encoder` is one served model, `VisionLlm` (`runtime/engine_vision.h`):
  the Llm (its one subclass) set up for injected rows, and the encoder
  stage as the composite runner's typed half (`BindPipelineTyped`, a
  request edge; `runtime/component_build_vision.cc` admits the artifact
  with `ReadEncoderAdmission` and compiles its stage alone) on the same
  stream. Its encoder is built first: its first geometry's output gives
  the rows an image (Gemma 3: 256 of 2,560), and the LLM's layout chunk is
  raised to them (`ComponentBuildOptions::media_rows`), so a media
  prompt's chunk holding an image is raised to the whole span
  (`Llm::media_rows`, `PromptSession::PlanRows`) while every other chunk
  keeps the configured `prefill_chunk`. `everything()`, `weights()`, the
  reclaim candidates and the fences are both halves'; a request lease is
  the LLM's, an encoding takes its own over the encoder's closure. The
  text that wraps an image's rows in a prompt is stored data too:
  `image.input`'s `media_begin` and `media_end` (UTF-8 bytes; mtmd's
  `<start_of_image>` and `<end_of_image>` for the `gemma3` projector).
  A chat image renders as mtmd's marker in its message's text, which the
  template rendering (`chat::ChatTemplate::Render`) replaces with the
  begin token, the image's rows (placeholders) and the end token, all
  marked control tokens; `Llm::RenderChat` returns each image's first row
  (`ChatRenderOptions::media`). A request's images are fitted on the host
  (`service_detail::FitChatImages`, `VisionLlm::Fit`), encoded one
  invocation an image before their first prompt unit
  (`NodeBackend::EncodePendingMedia`; the serial path before its lease):
  under a cohort's open lease the encoder runs beneath it, each stage
  leased with the LLM's request closure kept (`StagedExecution::Run`'s
  `keep`), a refusal for room clean. They are injected
  (`Branch::BeginMediaPrompt`), keyed by a digest of the image's bytes,
  the decoder and fit's version (`chat::kImagePixelsIdentity`), the
  encoder's identity (artifact, input contract, output, wrap) and the
  bidirectional flag (`MediaDigest`); branch choice compares those keys
  (`KeyedPromptTokens`), so a follow-up turn reuses the image's prefix.
  The rows reach the prompt through the host (the typed executor's
  observed output, then the prompt's input staging), not a device port: a
  port of the installed geometry would be replaced by the next encoding
  before every chunk reading it has run. A target stage that reads its
  history by token ID (`ModelRunner::ReadsHistory`) is refused at setup
  (an image's rows have media keys there), and so is a vision LLM with a
  drafter (a media prompt runs without one).
- **Gemma 4 26B-A4B and 31B (gemma4v, slice P3a-3):** the same mapping's
  second topology (llama.cpp `tools/mtmd/models/gemma4v.cpp` over clip.cpp's
  `build_vit`; HF `Gemma4VisionModel` and `Gemma4MultimodalEmbedder`):
  `image.input` of a **dynamic geometry** (`align` 48, `min_pixels` and
  `max_pixels` of 70 and 1,120 cells: mtmd's `set_limit_image_tokens`;
  bicubic, aspect kept on black), `affine.scalar` (2x - 1),
  `conv.spatial` without a bias (16x16 patches), `embedding.position`
  with two axes (a table `[1152, 10240, 2]`: the patch at (x, y) adds the
  x plane's row x and the y plane's row y), 27 sandwich-normed blocks of
  `norm.rms` (planes), Q/K/V `projection.spatial`, per-head `norm.rms`
  (`heads`: Q and K with weights, V unscaled), `rope.spatial` (each head's
  first half NEOX by its patch's x, its second by its y, base 100; the
  grid's positions built in the graph), `attention.spatial` at scale 1,
  the output projection, its post norm and `residual.spatial`, then the
  gated MLP (`projection.spatial` gate and up, `glu.spatial` GELU-tanh,
  down, its post norm, the residual), `pool.average` (3x3),
  `affine.scalar` (sqrt 1152), `standardize.channel` (std_bias,
  std_scale), an unscaled `norm.rms` and the projection into the LLM's
  width. A dynamic geometry's image is its own owner shape (the planes
  `[w, h, 3]`, `PipelineOwner::shape`); its rows are its fitted size's
  stage output (`EncoderRowsOf`: `chat::FitSizeOf`, mtmd's
  `calc_size_preserved_ratio`, then `components::InferSpatialStage`), the
  contract's `rows` the most any image takes (1,120), which the LLM's
  media chunk holds. Each new size installs its own graphs (outside a
  lease; a cohort ends its lease at a completed unit for it,
  `VisionLlm::geometry_refused`). `image.input`'s `span_layers` says how
  the LLM's layers see an image's rows: `windowed` for these towers (the
  sliding-window layers bidirectional, the full layers causal:
  llama.cpp's `LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`, HF's
  `use_bidirectional_attention` "vision"), carried to the target's steps
  as `components::StepOptions::windowed_spans`; `none` (E2B, E4B: mtmd
  decodes their rows causally) and `all` (Gemma 3, absent) otherwise.
  The mmproj states neither: the mapping takes mtmd's rule
  (`mtmd_decode_use_non_causal`: causal for an LLM 1536 or 2560 wide, by
  `clip.vision.projection_dim`), which every archived Gemma 4 release's
  `use_bidirectional_attention` agrees with.
- **Gemma 4 E2B and E4B (gemma4v with clipped linears, slice AUDIO-3):**
  the same topology, 16 blocks of 768 for E4B, with two differences the
  release's `vision_config` states (`use_clipped_linears: true`,
  `standardize: false`): each block's seven linears (Q, K, V, O, gate, up,
  down) are clipped, `projection.spatial` with `input_min`..`output_max`
  read from the mmproj's one-element tensors as the audio tower's are
  (`RecipeParam::tensor_value`; a tower without them, 26B-A4B's and 31B's,
  leaves the parameters out and its stored spec unchanged), and the
  standardization is a conditional step (`RecipeIf` on `v.std_bias`
  present: llama.cpp gemma4v's). Its rows are causal in the LLM (above).
  The mmproj's audio tower (`a.`, `mm.a.`) is another component's, left out
  (`ignored_tensor_prefixes`), as the audio mapping leaves this one out.
  Admission `gemma-4-e4b-it-vision-bf16` (211 tensors; the same source
  receipt as the audio tower's: an encoder's admission is the approval of
  its sources whose stored spec it carries, `ReadEncoderAdmission`). Gate
  (pre-registered, not yet passed): the tower alone against transformers'
  `Gemma4VisionModel` in F32 within its own BF16 spread on seven images
  (`bounds-gemma4-e4b-v2.json`, docs/experiments/m35-audio3); its first
  native encode currently fails at its stage's lease (a page-in), so E4B
  images are not served yet.
- **Several encoders (AUDIO-3).** A model entry's `encoder` may list
  several (`ModelEntry::encoders`), each its own media kind: `VisionLlm`
  holds one typed half per encoder (`VisionLlm::Half`: its contract,
  `StagedExecution`, batch geometry and closure) on the same stream, the
  model's closure, weights, reclaim candidates (a typed candidate names its
  half in bits 59..61) and fences every half's. Setup builds every encoder
  first, raises the LLM's media chunk to the most rows any takes and
  refuses two encoders of one kind or bidirectional encoders that disagree
  on their spans' layers. `image()` and `audio()` name each kind's
  contract; a fitted image, frame or window records its encoder
  (`VisionImage::encoder`), which `Encode` runs it on and whose spans rule
  its `PromptMedia::bidirectional`. A request's media plan
  (`PlanChatImages`, `FitPlannedImages`, `KeyedPromptTokens`) walks its
  images, videos and clips in prompt order, each by its own contract.
- **Qwen3-VL (qwen3vl_merger, slice P3b-1b):** the mapping's third
  topology (llama.cpp `tools/mtmd/models/qwen3vl.cpp`): `image.input` of a
  dynamic geometry on the 32-pixel cell (16-pixel patches merged 2x2;
  8 to 4,096 cells, mtmd's `set_limit_image_tokens`; bicubic, aspect kept
  on black; `span_layers` `none`: mtmd decodes the rows causally),
  `conv.spatial` `paired` (the GGUF's two temporal kernel slices,
  `v.patch_embd.weight` and `.weight.1`, summed, then the bias),
  `embedding.position` `side` 48 (the square table resized to the patch
  grid bilinearly with aligned corners, in the graph: two products with
  corner weights built from an iota; `corners` `half_pixel` samples
  PyTorch's `align_corners=False` grid instead, for towers that use it), 27 pre-normed blocks of `norm.layer`,
  a fused QKV `projection.spatial`, `rope.spatial` `layout` `vision`, `qkv`
  (GGML's VISION rotation: pairs (i, i + d/2), the first d/4 by the
  patch's row and the next d/4 by its column, base 10,000; Q's and K's
  channels rotated, V's passed), `attention.spatial`, the output
  projection, the residual, `norm.layer` and the GELU-tanh MLP, then the
  post-LayerNorm, `merge.spatial` (each 2x2 block's patches concatenated,
  channel (dy·2 + dx)·width + c: mtmd's block order, the merged grid in
  raster order) and the merger's two products (GELU-tanh between: mtmd's;
  HF's merger uses erf). Where mtmd and HF differ the mapping follows
  mtmd deliberately, as the reference it is gated against: 8 to 4,096
  cells (HF's processor has its own pixel limits), the image letterboxed
  on black to the cell (HF resizes to the cell without padding) and the
  merger's GELU-tanh (HF's erf). `merge.spatial` also takes `order`
  `column` and `embedding.position` `corners` for towers that use them. No DeepStack layers are mapped (the pinned mmproj
  has none; a tower with one is refused, its `v.deepstack.*` tensors
  unread). The output grid is the image's merged grid: `EncoderGridOf`
  gives it from the stage's shapes, `VisionLlm::Fit` records it
  (`VisionImage::grid_w`, `grid_h`) and `FitChatImages` hands it to each
  span (`PromptMedia::grid_w`, `grid_h`), which a multi-section rotary
  target places by (engine.md, "Rotary positions").

### Audio encoders

An audio tower is an encoder stage of shared components too (slice P4;
D-107), imported from a GGUF mmproj with `llmp import MMPROJ --component
audio` by the `clip_audio` mapping (`spec/mappings/audio_conformer.cc`,
llama.cpp's `clip` architecture read for its audio tower; the vision tower
beside it is another component and is left out). Its projector type selects
the topology; only `gemma4a` is mapped and any other is refused. The same
tower imports from Gemma 4's own safetensors release (`llmp import DIR
--component audio`, the `AudioGemma4Mapping`, AUDIO-2): the two source
dialects share one recipe body (`audio_conformer_recipe.inc`) and differ in
tensor and key names. Two conventions differ from the mmproj and are the
importer's: `attention.relative`'s `query_scale` role derives
`softplus(per_dim_scale)` (flag `softplus_scale`, fold `attn.softplus_scale`:
binary64, one rounding to F32, recorded as a `fold` over the twelve scales; the
stage carries the fold and the flag is cleared), and `conv.depthwise`'s
`kernel` role squeezes the checkpoint's `[channels, 1, taps]` unit axis (the
role's import transform) and widens BF16 exactly to F32 (a small parameter); the subsampling `conv.spatial` kernels stay BF16 and the bias-free convolution reads them through an exact convert to F32.
A flag set with no fold leaves softplus to the graph; the fold and the flag
together are refused. The safetensors recipe applies only to the attention the
component computes (chunks of 12, no right context, SiLU); any other refuses.

- **The input contract is `audio.input`** (`components/audio_blocks.cc`):
  the reference feature extractor's front end as parameters (rate, frame,
  hop, FFT, mel bins and range, floor), the encoder's window in samples and
  the most frames one window holds, and the text around a clip's rows
  (`media_begin`, `media_end`). The host decodes, resamples and windows the
  audio and computes the features (`chat/audio.h`: WAV, a Kaiser-windowed
  sinc resampler gated against soxr, 30 s windows, transformers'
  Gemma4AudioFeatureExtractor's log-mel); the stage takes one window's
  features as planes `[bins, frames, 1]`, each window its own geometry.
  `runtime::AudioInputOf` reads the contract from the stored spec, and the
  typed pipeline's first geometry is a whole window's (`InitialRows`).
- **Gemma 4 E2B/E4B (gemma4a, HF `Gemma4AudioModel` and the audio
  `Gemma4MultimodalEmbedder`, llama.cpp `tools/mtmd/models/gemma4a.cpp`):**
  two subsampling layers of `conv.spatial` (3x3, stride 2, padded 1, without
  a bias: one product a kernel row), `norm.layer` without a bias (over the
  channels) and `activation.elementwise` relu; `fold.channels` (frequency
  and channels into one row a frame) and the input projection; 12 conformer
  blocks of shared pieces: two half-step FFNs (`norm.rms`, clipped
  `projection.spatial` up with SiLU and down, `norm.rms`, `affine.scalar`
  0.5, `residual.spatial`), the attention (`norm.rms`, clipped Q/K/V
  projections, two `concat.spatial`, `attention.relative`, the clipped
  output projection, `norm.rms`, the residual), the light convolution
  (`norm.rms`, a clipped projection to twice the width, `glu.halves`
  sigmoid, `conv.depthwise` of 5 causal taps, `norm.rms`, SiLU, a clipped
  projection, the residual) and the block's `norm.rms`; then the output
  projection with its bias, an unscaled `norm.rms` and the projection into
  the LLM's width. A clipped linear (HF `Gemma4ClippableLinear`) is
  `projection.spatial` with `input_min`..`output_max`: the mmproj's own
  one-element tensors, read at import as parameters
  (`RecipeParam::tensor_value`, consumed and not stored).
- **`attention.relative`** is HF's chunked local attention computed over
  the whole window: q·k plus q·r(p - c) (the sinusoidal distance table
  through the learned relative projection, Transformer-XL's shift as a
  strided view), soft-capped, each query seeing the `window` keys ending at
  its own (a mask built from one row and a strided view), softmax, the
  values. HF's blocks of 12 queries with 24 keys give each query the same
  keys and distances, so the result is the same.

### Audio codec decoders

A codec's decoder (codes to waveform) is a typed stage of shared components
too (slice P6a-1; D-107): the Qwen3-TTS 12 Hz tokenizer's decoder
(code2wav), imported from `Qwen/Qwen3-TTS-Tokenizer-12Hz` with `llmp import
DIR --component codec` by the `qwen3_tts_codec` mapping
(`spec/mappings/qwen3_tts_codec.cc`, written from qwen-tts 0.1.1's
`Qwen3TTSTokenizerV2Decoder.forward`; the tokenizer's encoder half is
another component and is left out). Weights stay F32, their source
encoding. Every value is a sequence `[T, 1, channels, 1]`.

- **The input is I32 codes `[codebooks, T]`** (a frame's codes contiguous:
  what a multi-codebook token edge will hand the stage). A request edge's
  typed input takes the encoding its first component declares
  (`components::SpatialStageInputEncoding`). Codes are not range-checked in
  the graph; the route or token edge that feeds the stage must refuse a code
  at or past `codebook_size` (open with the rest of P6a).
- **`lookup.codebook`** (`components/codec_blocks.cc`): one codebook's rows
  of the frame's codes; with `normalized` the table is an EMA codebook's
  `embedding_sum`, each gathered row divided by `max(cluster_usage, eps)`
  (the quotient upstream takes over the whole table, taken in the graph
  for the gathered rows only: the same F32 division, no import fold).
- **`sample.rows`** and **`lookup.chosen`** (`components/codec_blocks.cc`,
  P6a-2h): a choice made inside a typed graph. `sample.rows` takes logits in
  the rows layout `[1, rows, vocabulary]` and, as its auxiliary, block
  `block` of a typed port of row parameters (I32 `[12, blocks · rows]`,
  `execution::PackSampleRow`), runs IR `kSample`'s `kRows` kind (the
  device's keyed draw, greedy at temperature 0, a forced token taken) and
  returns the logits with each row's token and status appended (`[1, rows,
  vocabulary + 2]`, exact in F32). `lookup.chosen` gathers the table row of
  each such row's token; a vocabulary no larger than the table keeps every
  read inside it. Typed stages' stateless GGML lowering accepts `kSample`'s
  `kRows` kind. The CPU reference draws with `execution::SampleRow`: the
  device's distribution, not its token for a key, so greedy and forced rows
  agree exactly and sampled ones in distribution.
- **`conv.causal`** (left padding (k - 1) · dilation, groups, bias) and
  **`conv.transpose`** (the full output's last k - stride frames trimmed)
  lower to IR `kConv1d` / `kConvTranspose1d`; **`snake.beta`** (x + sin²(e^α
  x) / (e^β + 1e-9)), **`scale.channel`** (LayerScale, a ConvNeXt gamma) and
  **`mask.causal`** (transformers' sliding-window causal mask, built once a
  stage and read by every attention as its auxiliary).
- Shared pieces extended for it: `rope.spatial`'s `sequence` layout (whole
  heads rotated NEOX by the frame index: HF rotate-half RoPE),
  `activation.elementwise`'s `gelu_erf`, and recipe templates'
  `{index+N}` (a source numbering a repeat's items after other entries:
  `decoder.decoder.{block+1}`).
- **The Qwen3-TTS decoder:** codebook 0 through `rvq_first`'s 1x1
  projection plus codebooks 1..15 summed through `rvq_rest`'s, a causal
  3-tap `pre_conv`, the 8-layer pre-transformer (`norm.rms`, Q/K/V
  projections, `rope.spatial` on Q and K, `concat.spatial`,
  `attention.spatial` with the window-72 mask, the output projection,
  `scale.channel`, the residual; the SiLU gated MLP as two projections and
  `glu.spatial`), two upsampling stages (`conv.transpose` x2 and a ConvNeXt
  block: depthwise `conv.causal`, `norm.layer`, projections with
  `gelu_erf`, gamma, residual), then the waveform decoder (a 7-tap conv,
  four blocks of `snake.beta`, `conv.transpose` at rates 8, 5, 4, 3 and
  three residual units of dilations 1, 3, 9) and a final SnakeBeta, 7-tap
  conv to one channel and `hardtanh`: 1920 samples a frame at 24 kHz.
  Gated on the GPU against qwen-tts in
  [m35-p6a-qwen3-tts](experiments/m35-p6a-qwen3-tts/README.md); not served
  (`/v1/audio/speech` still refuses).

### Speech talkers

A multi-codebook talker (Qwen3-TTS's; Qwen3-Omni's has the same shape) is
a token stage whose rows are not one token's embedding, followed per frame
by an inner autoregressive loop, with frames of 16 codes into the codec
(slice P6a-2; written from qwen-tts 0.1.1's
`Qwen3TTSTalkerForConditionalGeneration.forward` and
`Qwen3TTSForConditionalGeneration.generate`).

- **Summed input rows: `embedding.sum`** (`components/summed_embedding.cc`,
  landed in P6a-2a). A row is the sum of its `table` row (the talker's
  codec table: codebook 0, the control codes, the CustomVoice speakers),
  one row of each of `stack` equal tables stacked `[width, vocab, stack]`
  (the code predictor's tables of codebooks 1..15, the importer's
  `{expert}` stacking) and, with `text_width`, its `text` table row through
  a two-layer MLP with biases (the talker's `text_projection`). The ids are
  the step's side rows (`InputKind::kSideRows`, I32 `[1 + stack + 1,
  rows]`), always the caller's (`StepRequest::side_rows`); the component's
  history source refuses, since the history holds only codebook 0. A
  negative id adds nothing, so one component serves every row upstream
  builds: role rows (text only), the prompt's control rows (a code and
  `tts_pad`/`tts_bos`/the first text token) and frame rows (all sixteen
  codes plus the next trailing text token, or `tts_pad` once the text is
  spent). Each table declares its rows (`table_rows`, `stack_rows`,
  `text_rows`, pinned by the roles' shapes), and the engine checks every
  step's ids against them before anything is staged (`ComponentDef::
  side_check` through `StepSource::CheckSideRows`; other side sources keep
  the default, no negative id): an id past a stacked table would read the
  next table's row, so it is refused, never clamped. Ids pass through F32
  in the graph, so tables of 2^24 rows or more are refused. The stack is
  addressed as one table of `vocab · stack` rows: an encoding whose rows
  are independently addressable (F32, F16, BF16, GGML blocks); a
  block-scaled multi-part one (NVFP4's interleaved scales) is not
  supported for the stack yet. The caller's IDs reach a step per segment
  (`engine::SegmentWork::side`, sliced from `PromptWork::side` with each
  chunk, so joined waves of several requests carry each one's own); the
  component is `side_caller`, so a step of its stage without them is
  refused (`ModelRunner::SideRowsAreCallers`) and the history is never
  read for them. Its stage reuses no prefix: an `Llm` over it takes only
  `Branch::BeginSidePrompt` (fresh, from an empty history; scoring with
  `on_row`, the teacher-forced gate's path) and refuses every other prompt,
  so two requests sharing a codebook-0 history but not their other codes
  or text never share KV (P6a-2c).
- **The talker stage: `qwen3_tts`** (`spec/mappings/qwen3_tts.cc`, landed
  in P6a-2b). The checkpoint's `talker.` tensors under its `talker_config`
  keys are one Qwen3 decoder of the shared components: attention.dense
  with per-head RMS QK norms and NEOX rotation, ffn.glu, norm.rms, and
  head.linear over the codec head; its rows are `embedding.sum`'s (the
  codec table, the code predictor's 15 tables gathered by `{expert}` into
  one `[width, 2048, 15]` weight in index order, the text table through
  the text projection), every size read from its tensor. The rotation is
  transformers' interleaved M-RoPE (sections 24/20/20, which the stage
  records); upstream gives the text-only talker one position on every
  axis, so each frequency reads that position and the attention component
  rotates the step as NEOX. The stack is a whole resident weight, not a
  row table (an artifact's row table is one matrix; the writer publishes
  a table group's rank-3 member without row access). The rest of the
  predictor (layers, norm, heads, the 1.7B talkers' input projection) and
  the Base checkpoints' speaker encoder are outside the stage (ignored
  prefixes, the inner loop's and the cloning stage's). All five archived
  12 Hz talkers (0.6B and 1.7B, CustomVoice, Base, VoiceDesign) normalize
  to it (`import_models_test`, `ImportQwen3TtsTalkerTest`); the 0.6B
  CustomVoice imports whole. No step of it has run against upstream yet:
  the side ids' path from a serving branch, the inner loop and the gates
  are owed.
- **The code predictor: `qwen3_tts_predictor`** (`spec/mappings/
  qwen3_tts_predictor.cc`, P6a-2d part 1; one graph a frame since P6a-2h):
  a typed stage imported from the same checkpoint with `--component
  predictor`, reading the talker's post-final-norm row of each frame (a tap
  edge; the talker's hidden prompt takes its side IDs, `Branch::
  BeginHiddenPrompt`'s `side`), each frame's code 0 (host port 0, I32
  `[1, F]`) and every code's sampling row (host port 1, I32 `[12, 15 F]`,
  block g every frame's code g + 1), and returning F32 `[1, 15 F, 2048 +
  2]`: block g every frame's logits of code g + 1, then the code chosen and
  its status. The graph unrolls upstream's 15 steps: step g runs the 5
  layers over the frame's first g + 2 rows, block-major `[1, (g + 2) F,
  width]` (row f + F j is frame f's step j; `attention.spatial`'s `blocks`
  attends inside each frame alone under one frame's causal mask,
  `mask.causal`'s `blocks`; `rope.spatial`'s sequence `blocks` rotates
  each row by its step), head g reads block g + 1 (`slice.spatial`'s
  `blocks`), `sample.rows` chooses code g + 1 on the device and
  `lookup.chosen` appends its table row as the next step's last block
  (`RecipeRepeat`'s second carry threads the output). A frame is one
  launch with no host round trip a code; recomputing a step's earlier rows
  instead of keeping their keys reads no more weights (every step reads
  each layer once either way). No KV state exists: the stage is
  stateless. A forced token in a row (`PackSampleRow`'s `forced`) is taken
  instead of a draw, so the teacher-forced gates score upstream's codes
  through the same graph (gated against qwen-tts F32,
  [README](experiments/m35-p6a-qwen3-tts/README.md)); a forced code outside
  the 2048 logits is refused by its row's status. The 1.7B talkers' input
  projection is a `RecipeIf` on unequal widths (each appended row
  projected; not yet imported); a talker whose `num_code_groups` differs
  from its predictor's is refused at import. Code 0 on port 0 is checked
  before the graph against the talker's codec table (3072 rows;
  `components::SpatialStagePortCodes`' `index_entries`), on the installed
  layout's path too, as a codec's request input is (P6a-2e); codes 1..15
  are the stage's own choices, inside their tables by construction.
- **The prompt from text** (`chat/speech_prompt.h`, P6a-2e): upstream's
  streaming CustomVoice prompt (an instruction's rows, the role's, the
  control codes with `tts_pad`/`tts_bos`, `codec_bos` with the first text
  token) as side IDs, each row's codebook-0 history token, and the trailing
  text a frame's row adds (`tts_eos`, then `tts_pad`). Its control IDs come
  from the checkpoint's `config.json`, which the importer keeps in the
  talker artifact (every `.json`; the runtime's read of it lands with the
  route, P6a-2f) (`ReadQwen3TtsControls`: every ID checked against the table
  it indexes, speakers' dialects resolved to their languages' codes; a
  dialect is refused as a request language and an instruction on a 0.6B
  checkpoint, as upstream drops it). The prompt's codebook-0 history tokens
  are placeholders (`codec_pad` for text rows), not upstream inputs: a
  repetition penalty sees generated codes only. Every prompt row
  of the four P6a clips equals upstream's (`speech_prompt_models_test`).
- **The frame loop** (`EnginePipeline::RunFrames`, P6a-2f). A batch of
  requests generates frames together: each frame, every active request's
  talker step (`Llm::Branch::BeginSideStep`: its rows appended to the
  branch's live history, its side IDs only its own) joined in one prompt
  wave, then the code predictor's typed stage run once a code over the
  batch (codes 1..15), the frame's codes and the next trailing text ID
  (`chat::Qwen3TtsFrameRow`) the next step's row. A side step's last chunk
  is a `hidden_logits` segment (`planner::Segment`): its head runs and its
  final norm's row is published too (host outputs the logits, then the
  row; the port takes the row), so one talker step gives both the code-0
  logits and the predictor's tap row; such steps are measured at setup for
  a speech pipeline's tap edge (`ComponentSetupShapes`' `side_steps`) and
  join only one another. Code 0 is chosen on the host from the step's
  logits (`FrameRules`: codes 2048..3071 suppressed but EOS, EOS refused
  before frame 2 as upstream's `min_new_tokens`, the repetition penalty
  over generated code 0s only, never the prompt's placeholders); codes
  1..15 by the predictor's one run a frame, which chooses them itself
  (P6a-2h; before it, one run a code, each choice on the host). A side step keeps its live history whole
  or refuses: a spilled state is restored (a preempted step resumes), a
  cleared or failed one is an error, never a prefill rebuilt from codebook
  0 alone (the frame loop's preemption point, `EnginePipeline::
  set_frame_hook`, is where a test spills one: it resumes exactly).
  Sampling (P6a-2g, `FrameChoice`) follows upstream's generate: code 0's
  logits suppressed as above, the repetition penalty (HF's processor), then
  temperature, top-k and top-p (`execution::Sample`, HF's warper order);
  codes 1..15 each from its own block with the subtalker's parameters,
  drawn on the device (`FrameCodeRow`, IR `kSample`'s keyed rows: its own
  fixed-point draw from the host's distribution). A draw's key is the
  request's seed, the codebook as its stream and the frame as its position,
  so a request draws the same codes whatever its batch. Greedy is the first
  largest. The per-code run of the stage (P6a-2f, chosen then by measured
  cost) gave way to the unrolled graph in P6a-2h, when the predictor's 15
  runs a frame were 75 to 84% of its wall on the GB10.
- **The token edge** (P6a-2g). In a speech pipeline whose first typed stage
  reads the talker's tap, the next typed stage that reads nothing (the
  codec) takes a `kTokens` edge (`spec::PipelineStagesOf`): the frames'
  codes, I32 `[16, frames]` a request (a frame's codes contiguous, the
  codec's layout). The typed stages split into segments at every edge that
  is no carry (`PipelineTypedSource::edges`, `PipelineOwner::segment`): the
  predictor's geometry and the codec's are two geometries of one executor
  (`EnginePipeline::DecodeFrames`), and each code is range-checked against
  its codebook before the graph, as a request edge's codes are. The EOS
  frame ends the request and is not decoded. The codec decodes upstream's
  chunks (`CodecChunks`: 300 frames after up to 25 frames of context, the
  context's samples dropped, `chunked_decode`'s defaults), every request's
  chunks joined as owners of one batch.
- **Serving** (P6a-2g, `runtime/engine_speech.cc`). `llmp import CHECKPOINT
  --speech-codec CHECKPOINT/speech_tokenizer` imports the talker, the
  predictor and the codec and publishes the composition (talker, predictor,
  codec). `EngineSpeech` serves `/v1/audio/speech` when its talker's
  artifact keeps `config.json` (the controls) and the composition decodes
  frames: a request's text as upstream's assistant text (its control
  tokens marked, a control token's text inside the input stays text),
  `voice` a CustomVoice speaker, `language` an extension, upstream's
  `generation_config.json` defaults (sampling, top-k 50, temperature 0.9,
  repetition penalty 1.05, `max_new_tokens` 8192 within the talker's
  context) with per-request overrides; requests to one model batch (their
  frames together, then their chunks).

## Partitioning

`planner::ResolvePlacement` accepts a `PlacementSpec` with an optional
pipeline and component option pins for half-open layer ranges. It filters
the feasible choices before the joint capacity search. A conflicting pin
or an unavailable option fails resolution. The resolver uses the supplied topology's static
capacities. Paired serving supplies unlimited capacities for planning and
checks memory separately at admission. The placement hash includes the
placement schema tag, index digest, mode, ordered pins and partition
digest for device 0. Capacities enter only through the resulting assignment. The partition cache additionally distinguishes device IDs.

A model alias accepts `placement` values `auto` (default), `single`, `tp2`,
`ep2`, `pp2` and `hybrid`. For cell artifacts the planner derives the
required mask from stage membership, topology rank and expert
ownership. Activation checks coverage before opening the rank view. A
whole expert uses both bands with page-relative 2D copies. A column split
selects its own band. The pair's assignment key carries the placement hash.
The graph schema and paired spill namespace include both that hash and the
index digest. Rank-local `--tp` artifacts still check the recorded choices.

Tensor, pipeline and expert parallelism with any number of splits, mixed
(TP=2 × PP=2 and so on), over a configured or discovered topology (D-019,
D-107). Each component declares its split options and their per-step
traffic; the planner chooses the assignment that minimizes cross-device
bytes for the topology, which usually means pipeline cuts between layers,
experts placed whole on a device (expert parallelism) rather than split,
and attention split by heads. Collectives are IR ops with their own
implementations behind `providers::CollectiveProvider`. Only two Sparks exist
for testing; the planner and its tests assume any count. M4's two-Spark
swap is the first consumer.

**Rank execution** (M4). `DeviceBackend::LowerShard` binds a partition's
local kernel ranges and contiguous operands to the backend's main stream.
`ShardedProgram` orders them with reductions, row-wise gathers and paired
two-rank sends and receives (broadcast with a read-only sender). Lowering
requires each group to list provider ranks in ascending order and each
operand range to be covered by a bound tensor use. Compare schedule
digests before starting a phase. Each runner stages the conductor's
`PhaseControl` in its input copies and checks link health after retirement.
Advance the sequence by `wire_ops` after success. The node registers its
pinned communication pool once per connection and disconnects after fencing
its streams. A local failure after queueing a collective aborts the session.
Reconnect with a fresh session before reusing the pool.
`collective_bench <rank> sharded` checks a tensor-parallel FFN with small
CUDA test kernels over RoCE, eagerly and on replay. This exercises the
binding separately from full-model partition selection and serving.

The GGML backend also accepts a provider and ordered groups on `LowerInput`.
Its ordinary step plan interleaves native compute and communication on the
main stream. A multi-row gather uses one rank-major exchange followed by
device copies that interleave the rank bands. The activation extent includes
the largest such temporary and the staged phase slot. The provider must
outlive all replays and the final stream fence. For a greedy-only vocabulary
split, set `StepOptions::greedy_only`. Mixed output segments retain logits.
Bind each partition constant (including the global ID table) by local tensor
in `StepRequest::partition_constants` with the exact bytes from
`DeviceGraph::constants`. A missing, duplicate or short binding fails staging.
Compare `StepProgram::schedule_digest()` across ranks before submission.
`collective_bench <rank> ggml-sharded` compares a two-layer attention and
MoE graph against a single-rank GGML run, then checks advancing replays.

**Partition rewrite** (`planner/partition.h`). A component's split options are data
(`components::SplitOption`): the weight roles and state tensors a split
divides and along which dim, the collective that joins the parts, the
units the ways must divide (attention's KV heads, so a query head's KV
head is on its device under GQA; null where only the split roles' shapes
and encodings bound it, which keeps every part whole blocks of its
encoding), and the bytes of the tensor that collective joins per step.
The catalog declares attention by heads (Q, K, V by their rows, the output
product by its columns, both caches by their heads, an all-reduce),
`ffn.glu` by its hidden columns (an all-reduce) and `head.linear` by the
vocabulary. When logits are outputs they are gathered once. A greedy-only
F32 graph gathers one F32 value reinterpreted as I32 and one global ID per
rank and output row. Only rank zero applies the first-column NaN rule
locally. The final comparison visits candidates in rank order.
`SliceFormat` checks each band's alignment against its encoding and layout.
Single-KV attention can replicate KV while splitting query heads. DSA with
`fp8_ds` KV stays replicated. KDA joins separate projection and convolution
weights' results on each rank in Q, K, V order. Both checkpoint layouts use
the same three contiguous bands of convolution history, each channel's taps
adjacent. Rebuild any earlier split-projection continuation from tokens
because its history interleaved the three bands. Verify saves gather each band
separately before concatenating them. Column-sharded experts add the down
bias on rank zero before reducing experts and summing across ranks.
An Engram reader can consume the local hash heads directly. Its table rows
must fit their rank's shard and the side ID binding subtracts the shard base.
Without per-head offsets and sizes the lookup stays replicated.
Partitioned plan keys include a SHA-256 digest of the placements and local
device ID. Unpartitioned keys use the zero digest. For comparison, the test
suite's routed-expert block (`moe.test`, from the op set's
routing ops) declares experts placed whole, then columns inside each
expert, and nothing else. The embedding has no split (a vocabulary split
would need masked lookups and a reduction; nothing needs it while the
table fits each stage's devices whole).

- **Topology and workload.** A `Topology` is devices with the bytes they
  give weights and state, and links with bandwidth and latency, any count
  up to 16; a `Workload` is the prefill and decode rows, the share of
  decode steps, and the context and slots the state is sized for. The
  measured two-Spark link (environment.md: 22.35 GB/s NCCL SendRecv, about
  1.4 µs one way) is the test suite's description of the Sparks; the
  application has none built in (D-019).
- **The traffic model.** A collective over a group runs as a ring in the
  group's order: an all-reduce is 2(g − 1) steps and a gather g − 1, each
  moving 1/g of the tensor over every ring link and as slow as the slowest
  (bytes over bandwidth plus latency). With a head, what follows the
  narrowing (`components::NarrowPoint`, the point `BuildStep` narrows at:
  the last layer's feed-forward block after a narrowing attention, the final
  norm and the head) joins its output rows, not the step's rows; the
  narrowing component's own all-reduce stays at the step's rows, since the
  gather follows the output product and a partial sum is completed before a
  row gather. A tensor leaving its group goes to
  each device that needs it from the holder with the cheapest link,
  receivers holding it too, so a stream crosses a slow link once and then
  spreads over the fast one. Side outputs use their component graph's output
  size and travel only to groups containing readers; subsequent readers can
  receive from any earlier holder. The objective is the decode-share-weighted
  modelled time of a prefill and a decode step; bytes are reported too.
- **Memory.** Each device holds its components' weights (a tensor bound by
  several components once, a split part at its own format's bytes) and
  their state for the workload's slots at its context. Activations,
  workspace and graphs are not counted: a device's described bytes must
  leave room for them.
- **The choice** (`Assign`). A pipeline cuts the layers into contiguous
  ranges, each on a group of devices; the embedding, side sources and stream
  mixing run with the first range, the final norm and head with the last.
  Traffic mode compares all fitting layer splits jointly under the stage's
  capacity constraints. Components without fitting splits run whole on each
  device. Execution mode also prices whole replicas alongside the splits. The search is a dynamic
  program over (next layer, previous group, devices used) with the stage's
  group and end as choices, exact over every pipeline and grouping under
  those per-component rules; devices that are twins in the topology (equal
  memory, equal links to every other device) are taken lowest first, which
  keeps two nodes of identical devices small, and a group's ring runs in
  twin-class order so that pruning loses nothing (in plain device order a
  twin swap changes the ring, and the pruning would miss cheaper groups).
  Bounds on its candidate groups (4,096: thirteen devices without twins
  are past it), states and work refuse a topology too irregular to search
  quickly; `AssignPipeline` still evaluates a configured placement on it.
  Ties go to fewer devices, then fewer stages. When the topology describes
  device rates, the search minimizes modelled request latency: each local
  node costs the larger of its bytes over bandwidth and its operations over
  the described rate, summed in component order, then ordered communication
  (`prefill_execution_seconds`, `decode_execution_seconds`). With unknown
  device performance it is in traffic-only mode, where compute is not
  modelled: under a traffic objective one device wins whenever the model fits it,
  pipeline cuts beat tensor splits (one stream transfer a boundary against
  two collectives a layer), and tensor parallelism appears where a layer
  does not fit a device, inside the fast-linked groups, with the pipeline
  cut across the slow link (the survey's TP-inside, PP-across). The search
  deduplicates each device's weights across layers and extras and adds state;
  `AssignPipeline` evaluates the chosen pipeline exactly, and evaluates a
  configured one the same way. An `Assignment` names each component's
  devices (rank order) and split option, each layer's stage, the weight
  aliases (a tied head reads the embedding's leaf), each device's bytes and
  the modelled traffic.
- **The rewrite** (`Partition`). From the primitive graph (before
  patterns) to one verified graph per device: each node runs on its
  component's devices, and a split propagates from the leaves its option
  divides through the ops that keep it (views and reshapes by their byte
  layout, permutes, elementwise ops with broadcasting operands sliced
  alike, norms over unsplit rows, rotations over heads, products by their
  operands' splits, stores into split caches, attention by heads, the
  softmax and row reductions, routed products). A row-parallel product's
  partial sums stay partial through sums, scalings and the expert
  reduction, and an all-reduce completes them where something else reads
  them (before the post norm or the residual add); a split tensor read
  whole is gathered; a tensor read on devices outside its group is sent
  and received (a pipeline cut). Expert parallelism keeps routing whole on
  every device. A constant table maps global IDs to local indices. For
  EXL3 tile MatMulId, a foreign slot maps to -1. Both per-pair and grouped
  products skip that matrix multiply and produce a zero row. Other readers,
  including indexed bias, use a valid fallback index of zero. A separate
  ownership mask selects literal zeros for foreign products and routing
  weights before reduction, keeping even nonfinite foreign values out of
  the partial sum. The all-reduce completes it. Dispatch needs no all-to-all
  while the routed tokens are whole on every device; an all-to-all
  dispatch pays only once attention splits by rows (data-parallel
  attention), which no component declares yet, and the op set's
  fixed-size all-to-all would need worst-case capacity. An op a split
  cannot pass gathers its sources and runs whole on each device of the
  group (attention or a softmax under ALiBi, whose slopes follow the
  global head, and a mask broadcast over heads that a part's heads would
  read differently, among them); a store into a split cache or an
  expert-local value that cannot pass is refused, as are collectives and
  fused nodes without partition rules in the input. Inputs, constants and what is made from
  them alone (masks, positions' views) are made on every device that reads
  them. Each device's leaves name the primitive graph's leaf and the slice
  they bind (part r of n along a dim); a part of a weight the device holds
  whole is a view of it.

The tests (`planner_partition_test`, CPU) run a six-layer Gemma 2-like spec
(GQA, sliding and global layers, sandwich and Q/K norms, softcaps, tied
and untied heads) over a two-owner prefill and a greedy decode with its
state carried, and the routed block, partitioned over the reference
executor's simulated devices against the unpartitioned graph: four ways by
heads and columns (with the head split by vocabulary), a four-stage
pipeline (bit-identical), TP2×PP2, and on six devices TP6, TP3×PP2,
TP2×PP3 and a six-stage pipeline; experts placed whole and columns inside
experts over four and six. Logits, greedy tokens and every cache agree
within the F16 caches' rounding where partial sums reorder, and each
partition's collectives carry exactly the bytes and modelled time the
model counts. Assign's choices match hand-derived optima: one device when
the model fits; the fewest pipeline stages on uniform links; TP2 inside
each of two fast-linked pairs with the pipeline cut across the slow link;
experts placed whole; a split refused where its parts would break a Q8_0
block; Gemma 2 2B on the measured two-Spark link on one Spark, or a
two-stage pipeline when each holds 70% of it; refusals for memory no
placement fits. A brute-force enumeration of every pipeline and grouping
on random topologies with twins (a routed block on six devices, the tiny
Gemma on four) agrees with the search's optimum; sixteen devices without
twins are refused at once; attention under ALiBi or with a mask whose
broadcast over heads a part cannot follow runs whole and still equals the
unpartitioned graph; TP3 and TP8 (where twelve KV heads keep attention
whole beside split feed-forward blocks) equal it too.

## Platforms

The order after M3.6 and the families: Apple silicon (`mac`), then Intel
Arc (`plex`), AMD when hardware exists; Windows through the NVIDIA host for
the OS port (D-110). A backend supplies the providers, the device runtime,
decoders for every encoding and implementations of the op set; the
primitive fallback plus the decoders run every model before any tuning.
GGML's Metal, SYCL and HIP backends are kernel sources there; llmpalooza's own
CUDA kernels (CUTLASS NVFP4/MXFP8, its attention, its fusions) are not, so
the format ladder is what keeps every model running on a new platform.

## Testing

- **CPU references** per component, run on the workstation or a Spark's CPU
  (the workstation is often busy with measurements), compared with the
  reference implementations' outputs; every backend port checks against
  them.
- **Per-component tests** on the fake backend: state contracts (spill,
  restore, snapshot, rollback), batching joins, partition equivalence.
- **Per-model controls** keep running on the Sparks: quality against the
  same quantized checkpoint's reference implementation, NLL/perplexity,
  state and swap controls, matched speed. Original source-precision evidence
  is optional unless claiming closer agreement with the original.

The common target-only corpus scoring foundation is
`tests/support/corpus_score.{h,cc}`. It reuses the shared scored orchestrator,
validates full F32 vocabulary heads and packed owner output ranges before
execution, and counts each next-token target across chunk boundaries. Its
finite host charge pays its IDs, copied histories, outputs and scratch;
model/compiler/state/device funding remains the harness's responsibility.
Ten host controls cover analytical NLL, ragged joined owners, invalid heads,
admission refusal, sink refusal/cancellation and unknown retirement. A synchronous
per-target sink supplies bounded document reports; the caller funds retained
records. Qwen2 FP16 and EXL3 controls use the real scored backends and a common
selected-plan recorder. FP16 uses eight-row chunks; the approved EXL3 tuning uses
seven-row chunks with explicit refusal for absent tuning. They are test support,
not production linking or a completed model quality gate. The
[original Qwen2 BF16 smoke](experiments/m36-original-qwen2/README.md) records
an authenticated 43-token smoke and four independent 256-token passages with
1,020 aligned original/baseline/fused-attention targets and bounded per-target
reports. The FP16 fixture adopts the observed small attention tradeoff with
exact same-plan 76/577-row state controls. Final main integration passes six host
controls and twelve actual historical/selected-state cases without failures or
skips. General quality and serving qualification remain open; random-token
trajectory fixtures are numerical stress controls,
not language-model perplexity evidence.

## Migration and its gate

Each family moves to the new engine with its current implementation as the
baseline:

- **Speed**: prefill and decode, solo and at its qualified cohorts, no more
  than 1% slower than the current implementation at worst, preferably at
  least as fast. This is stricter than D-085's coarse 10% check and needs
  matched bookends that resolve 1%: alternating old and new binaries on the
  same host, repeated until the spread is well under the gap judged, with
  the protocol fixed before the first run.
- **Quality**: compare the candidate and migrated baseline with a reference
  implementation of the same quantized checkpoint (owner clarification,
  2026-10-12); candidate quality must be equal or better by NLL/perplexity
  and the family's existing behavioral controls. Use the original unquantized
  model when available; it is required for a closer-to-original claim, not
  for this same-quantized-model gate. Freeze reference provenance, coverage
  and acceptance bounds before new qualification. Bit-identity with the
  old code is not required. Investigate unexpected differences without
  imposing its reduction order, rounding or kernel choice. Within one
  selected implementation, continuation/restore remains exact. See the
  [retrospective audit](experiments/m36-numerical-audit/README.md); historical
  results and the speed protocol remain unchanged.
- **Reuse and resource cost**: equal quality and speed can justify a switch
  when it increases code reuse or simplifies implementation. Measured CPU
  time or memory-traffic savings can also justify a switch before they
  improve end-to-end speed. Record these benefits separately; distinguish
  measurements from derived byte counts and expected future gains. The
  speed, quality, memory, swap and state gates still apply.
- **Memory**: report peak use and capacity costs. Prefer small footprints,
  but permit a worthwhile speed or quality benefit to use more memory than
  the reference when the complete workload safely fits the target (owner,
  2026-10-13). Workspace sizes are implementation choices, not product
  ceilings. Exact catalog accounting and resource admission remain mandatory.
- **Swap and state**: the existing controls pass unchanged.

Image dimensions and generation counts derive from the request and hardware
capacity, respecting model geometry and checked arithmetic. Reference-engine
limits and the current two-generation/1024² diagnostics do not define product
limits; general shared image serving remains an open migration task.

Owner answers that shape the migration's work (2026-10-08, 2026-10-09):

- First migrations reproduce each family's current pattern and fusion
  selection (bit-identity is expected where op order is unchanged);
  default-off diagnostic options and benchmark-only probes tied to deleted
  runners are retired, not ported, unless the production recipe, a gate or the
  swap table uses them. This establishes an initial comparison arm, not a
  permanent arithmetic constraint: the owner's 2026-10-12 clarification
  permits better qualified fusion/kernel choices without reproducing old bits.
- "N drafters" means both a cascade (drafter *i* extends drafter *i*−1's
  proposal, one verify) and a per-unit choice among alternatives, picked by
  the alias's policy or adaptive logic (D-068); fake-backend tests cover both
  with two drafters.
- The per-family `ServingOptions` flags are diagnostics: they may be removed
  or replaced freely, with a CHANGELOG line and no decision entry.
- `ggml_cgraph` exists only as a private lowering target inside
  `src/kernels/ggml`; the IR is the source of truth. The engine core builds
  CPU-only with a fake device runtime (amends D-096).
- Work lands as reviewed sub-task commits, main always building and passing
  ([workflow](workflow-reference.md#ground-rules)). The importer's admission gate uses
  the MLX checkpoint `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`.

The fixed protocol, the frozen baseline binary and every family's
baseline speed, quality, memory and swap rows are in
[m36-baselines](experiments/m36-baselines/README.md); its harness is
`tools/speed_gate.py`.

The old runner stays beside the new one until the family passes, then is
deleted in the same task, with its serving class and graph builder.

### Order

1. **Format layer** (encodings and layouts in the artifact, decoders,
   the product templates, the ladder) and **shared slot lifecycle, one
   runner interface and one serving adapter**, in parallel: they touch
   disjoint files.
2. **IR and planner**, with the patterns today's fused paths need.
3. **Families, one at a time**: Gemma2 and Gemma3 (simplest; collapses the
   twins and proves the spec), Gemma4 with its assistant, Qwen3.8 (native,
   GGUF, MTP), DeepSeek V4 with DSpark.
4. **The native importer** and the architecture mappings for every migrated
   family, replacing the Python importers.
5. **Qwen-Image** onto the shared blocks.
6. **Structural optimizations** retired from the transfer item, each once
   ([mapping](#retired-transfer-items)).

M3.5's resumed families, formats and pipelines are the first test of the design;
each one's needs are checked against it as M3.6 proceeds.

## Retired transfer items

D-107 retires M3.5's "complete open optimization transfers" item and the
per-family transfer rule. At retirement (2026-10-08, after `cc70d69`) the
item had 128 open recipient cells, matching the
[inventory's matrix](optimization-inventory.md#complete-cross-family-dispositions--2026-10-07)
cell for cell, across 47 techniques. Each technique now lands once, in the
piece of the new engine it belongs to, and reaches every model that uses
that piece:

| Lands in | Techniques |
| --- | --- |
| Format layer: shared input preparation per tensor and encoding, quantized heads | T04, T11, T58, T95 |
| Wave composer: per-owner lanes, joinable drafters, column-invariant groups, joins by view, whole-wave products, image batching, shared HC products | T15, T16, T20, T29, T59, T64, T88 |
| Fusion patterns: HC post, quantized GLU, checked norm/add, grouped KV stores, multi-bank attention roots, routed GLU epilogue, residual add with next norm, rotation into cache stores | T10, T31, T56, T86, T92, and the adoption half of T09, T41, T57 |
| Prefill orchestration and capture: capture ahead, image capture beside eager, joined prefill admission, wide tile admission | T23, T26, T55, and the admission half of T93 |
| State contracts: fresh backing prepared ahead | T67 |
| Decoding-mode orchestration: device verify verdicts, learned heads and adaptive depth, incremental stopping | T39, T45, T81 |
| Components: mask descriptors on the shared producer, liveness pruning of unneeded outputs, drafters through the same planner, shared MoE route worklists, wider owner-root attention variants | T22, T69, T54, T71, T72, and the adoption half of T61 |
| Planner Setup: one placement policy (transferred, `experiments/m35-setup-graph-reuse`) | T96 |
| Node pager (already shared): partial-weight adoption, one cold-switch gate instead of eight cells | T68 |

**Kernel-level work may continue** independently of the refactor, because it
is an implementation behind the existing per-operation contract and survives
the move unchanged: T03, T07, T12, T14, T19, T21, T37, T78, T80, T87, T89,
and the kernel halves of T09, T22, T41, T57, T61 and T93 (their adoption
waits for the pattern or composer above). T53 was a measurement of a
mechanism already shared, and is dropped.

Several *completed* transfers are also per-family copies that collapse in
the refactor: the mask-producer adapters in each `*_plan.cc` (T22/T69), the
lookahead wiring in each runner (T23/T70), per-runner greedy publication
hooks (T27), state-only cuts written into each graph builder (T54),
per-runner opt-ins for grouped KV stores (T86), actual-root K/V in the
Gemma2 and Gemma3 builders (T92), and per-runner placement thresholds
(T96).

## Survey of other engines

Read from current sources on 2026-10-08; facts first, then what llmpalooza
takes.

- **GGML/llama.cpp** (`master` `71ad059`). `ggml_tensor` carries type,
  `ne`/`nb` with block padding, an op, 64 bytes of op parameters, up to ten
  sources and views through `view_src`
  ([ggml.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h));
  the op set has about 100 ops plus unary and GLU sub-ops, and has started
  adding model-specific ones (gated delta net, the lightning indexer,
  DeepSeek V4's hyper-connections). Fusion is a pattern match over
  consecutive nodes, and CUDA's gate/up fusion requires both weights to
  share one type, so differently quantized tensors do not fuse
  ([ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)).
  Matrix products pick cuBLAS, MMVF, MMF, MMVQ or MMQ by type, compute
  capability and batch. MXFP4 and NVFP4 decode in software on the int8
  path unless activations may be quantized to 4 bits on Blackwell. Every
  architecture is still a C++ class with its own graph builder
  (`src/models/`, about 160 files) plus a Python tensor-name mapping and
  converter; no declarative effort exists. Quantized KV covers q8_0, q4_0,
  q4_1, iq4_nl, q5_0 and q5_1 and needs flash attention. Tensor split mode
  is experimental (NCCL, allow-listed architectures); there is no expert
  parallel mode. *Take:* the tensor and view model, the op-set discipline,
  MMVQ/MMQ as decoder-plus-template kernels. *Avoid:* model-specific ops in
  the core op set, fusion keyed on identical operand types, per-architecture
  graph code.
- **MLX and mlx-lm** (v0.32.3). Primitives implement CPU and GPU
  evaluation; `mx.compile` fuses only elementwise chains, never products or
  attention ([compile.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/compile.cpp)).
  Quantization modes: affine (2–8 bits), MXFP4, MXFP8 and NVFP4; on Metal
  FP4 and FP8 decode in the shader to half or BF16 in threadgroup memory
  ([fp_quantized.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/fp_quantized.h)),
  which is D-108's ladder step 2 on Apple. Quantized KV caches are read
  directly by quantized products. About 125 architectures are Python
  files; sharding is per model (`shard_linear`, a pipeline mixin) over
  ring, MPI, NCCL or Thunderbolt RDMA. Apple documents M5's neural
  accelerators as FP16/FP32 and INT8/INT4 today, FP8/FP4 in macOS 27,
  without saying which the hardware accelerates
  ([WWDC26](https://developer.apple.com/videos/play/wwdc2026/330/)).
  *Take:* software FP4/FP8 decode on Metal as the Apple baseline.
- **vLLM and SGLang.** vLLM splits a traced graph at attention, compiles the
  pieces per token count, and fuses norm, activation and quantization in
  compiler passes ([fusions](https://docs.vllm.ai/en/latest/design/fusions.html));
  CUDA graphs come in full and piecewise modes chosen per attention backend.
  Each format has an ordered list of kernels (Marlin, Machete, CUTLASS,
  FlashInfer…) with an override per scheme
  ([linear kernels](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/__init__.py));
  Marlin runs FP4 weight-only with 16-bit activations on GPUs without FP4
  hardware. compressed-tensors matches quantization schemes per module by
  path, class or regex. About 280 model files plus a Transformers fallback;
  GGUF moved to an out-of-tree plugin. Expert parallelism is EP = TP × DP
  with load balancing; for several nodes vLLM advises TP inside a node and
  PP across nodes without NVLink. SGLang's breakable CUDA graphs run marked
  functions eagerly between captured segments, the prefill default.
  *Take:* the per-encoding ordered implementation list (D-053 already has
  it), per-module scheme matching for mixed formats, segmented capture,
  PP-across-nodes as the partitioner's starting assumption.
- **ExLlamaV3** (v1.6.0). Procedural trellis codebooks decode in registers;
  architectures are modular `Module` subclasses with load, forward and
  tensor-parallel export; cache layers cover FP16, quantized, MLA, DSA and
  recurrent state. *Take:* module-level TP export, cache types as state
  contracts.
- **TensorRT-LLM** (1.3.0rc29) removed its TensorRT engine backend and,
  on 2026-09-24, its AutoDeploy pattern-matcher path; PyTorch model files
  remain. Its mapping covers TP, PP, context parallelism, MoE TP/EP and
  attention data parallelism. *Take:* the mapping's vocabulary; a
  graph-rewrite deployment path is not established practice to copy.
- **Hardware for low-precision encodings.** The GB10 (sm_121) has
  block-scaled MMA for MXFP8/6/4 and NVFP4; Ampere (sm_86) multiplies
  F16, BF16, INT8 and INT4 only, and FP8 needs sm_89
  ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)).
  Metal 4.1's `matmul2d` adds FP4 E2M1 and FP8 operands and MXFP4 tensors
  with E8M0 scales only, so NVFP4's E4M3 scales are not native there; the
  spec does not say whether M5 runs these natively
  ([MSL 4.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)).
  Intel's Xe2 (the B50) is native for BF16, F16 and INT8, and converts FP8
  and FP4 to higher precision
  ([oneDNN](https://uxlfoundation.github.io/oneDNN/dev_guide_data_types.html)).
  AMD RDNA4 has FP8 but no FP4 matrix support; CDNA4 has scaled F8F6F4.
  Engines decode without hardware support: vLLM's Marlin turns FP4 and FP8
  into FP16/BF16 for weight-only products; llama.cpp maps MXFP4 and NVFP4
  through a 16-entry int8 table against Q8 activations (W4A8) before
  Blackwell. So every port beyond the GB10 depends on ladder step 2, and
  NVFP4 is the encoding most often decoded in software.
- **Others.** MLC-LLM/TVM keep a two-level IR (Relax, TensorIR) driven from
  Python; candle and mistral.rs are Rust engines with per-model code.

None of the surveyed engines builds models from declarative specs; each
writes per-architecture code, and llama.cpp and vLLM have each grown to 150–280
architecture files. Llmpalooza's spec-plus-components design is the point of
difference, and its risk: the catalog must stay expressive enough that a
new shape is a component, not an escape hatch.

## Needs measurement

Open questions this design does not settle by argument:

- The 1% protocol's repeat count and spread on each family's controls:
  measured ([m36-baselines](experiments/m36-baselines/README.md#same-binary-spread)).
- Where on-chip tile decode matches transient expansion for prefill, per
  encoding and row count, on the GB10.
- Whether a relayout during the device copy is free enough to avoid
  per-target artifacts.
- Communication cost of each split option over the Sparks' link, for the
  partitioner's model.
