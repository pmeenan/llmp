<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-4a: block attention residuals, message gates, the checkpoint's quantized experts (2026-11-21)

First slice of INK-4 (docs/plan.md, INK). Semantics from transformers PR #51050
`6173a2f6` `modeling_inkling2_loop.py` (`Inkling2LoopBlockAttentionResidual`,
`Inkling2LoopMessageAttentionResidual`, `Inkling2LoopMessageGate`, the four decoder layers and
`Inkling2LoopTextModel.forward`; INK-2's reading confirmed line by line).

## What landed (worktree `m35/ink4`, uncommitted)

- **Components** (`src/components/block_residuals.cc`, generic, behind parameters):
  `residual.blocks` (a stage's streams: closed blocks, the partial block, a loop's message
  sources), `block.mix` (points `attention`, `mlp`, `add`, `output`: the learned-query softmax mix
  over the unweighted-RMS-normed blocks and partial, 1 or 3 queries; a block closes every
  `block_layers` stored layers; a loop's restart at its first stored layer from pass 2 keeps the
  previous pass's message sources and takes the pre-loop stream) and `gate.message`
  (`(1 - tanh(F d)) x + tanh(G d) m`, `d = down [rms x; rms m]`, `m` the mix of the message
  sources by a loop layer's query row). `attention.dense` placement `normed` (pre-normed, no
  residual add) and `kv_streams` (K's and V's inputs the layer's carries, normed by their own
  input norms or the layer's); `ffn.moe` placement `normed`. Defaults unchanged.
- **Mapping vocabulary**: `TensorRule::layer_offset` (a layered pattern numbered from another
  origin: `attn_res.attn_queries.<i>` is stored layer i + 1's, offset -1).
- **Reader** (`import/readers/hf_quant.cc`): ModelOpt's `parameter_groups` description
  (`hf_quant_config.json` sections `model`/`mtp`), refining config.json's single NVFP4; the
  experts `<m>.w13_weight`/`w2_weight` with `_weight_scale` as NVFP4 (U8 codes, E4M3 1 x 16
  scales, tensor scale `amax[e] / outer_scale_denominator`) or MXFP8 (layers 20-23: E4M3 codes,
  UE8M0 1 x 32 scales); w13's interleaved gate/up rows relaid out per expert into the stacked
  convention (`AffinePackKind::kDeinterleavePlanes`); the per-expert division is
  `ScalarFold::kDivide`, its divisor's one F32 value read at planning (provenance-hashed, as CSF
  exceptions are).

## Checks (workstation, `cpu` preset, under hostlock)

`components_test` 119/119 (the catalog's new cases against their CPU references: every
`block.mix` point incl. a restart, `gate.message` on the stream and carry2, `residual.blocks`,
`attention.dense` normed + kv_streams sliding/full, `ffn.moe` normed; every catalog kind covered),
`spec_test`, `import_route_test`, `import_indexed_parts_test`, `import_normalize_test`,
`import_expert_relayout_test`, `import_test`, `import_adversarial_test`,
`import_modelopt_drafter_test` all pass; `tools/llmp_boundaries.py` 0 problems. Not run: GPU
catalog, Spark builds, the shared set, models tests, the adversarial review.

## Reader tests and review

Unit tests: `ImportQuantizationTest.ParameterGroups*` (each group's scheme, the w13 plane
de-interleave fields, the amax's division, refusals: other NVFP4 blocks or scale formats, an
undescribed compute dtype, a tensor in two groups, config.json disagreeing, missing or mistyped
parts, an odd w13), `ImportSafetensorsFilesTest.PlanningReadsAndHashesAScalarDivisor` (the
divisor read at planning becomes a semantic receipt; a changed denominator changes it; zero,
infinite, NaN or unconsumed divisors refused), `ImportRouteTest.DeinterleavePlanes...`,
`ImportTransformsTest.DivideScalarFold...`, `ImportIndexedPartsTest.DividedScalarVector...`
(a division without its planned divisor is refused, never taken as 1). The real checkpoint's
headers read: 40 divided tensor scales, 48 plane relayouts, 40 NVFP4 and 8 MXFP8 expert tables.
Writing the tests found Inkling's `quant_method` `inkling2` refused; a parameter-group
description is now read without a method or under one no reader knows. The adversarial review
fixed a drafter import's compaction leaving `scalar_divisor_tensor` (and a g_idx index)
pointing at the old tensor order, and a tensor in a cast group and a quantized one.

## Spark checks

The GPU catalog found `block.mix`'s one-query scores lowered as a one-row matrix over many
columns, which the GGML lowering refuses (upstream's transposed vector product); a single
query is now the entries' product with it (the same elements in the same order, the query
converted to F32). Default path: with every new parameter off, the logits of Gemma 2 and 3
(`unit.ComponentsModelsGpu`, 16 steps) and Gemma 4 26B and 31B
(`unit.ComponentsGemma4ModelsGpu`, 5) are bit-identical to main's (FNV-1a of each step's
logits, both trees on spark-b, 2026-11-21). `ApprovalsModels` passes on spark-b.

## Open (INK-4b on)

The Inkling mapping itself (slots in layer order `block.mix attention`, `gate.message` k/v/q
from pass 1, `attention.dense normed kv_streams`, `conv.short`, `block.mix mlp`,
`gate.message mlp`, `ffn.moe normed`, `conv.short`, `block.mix add`; final norm `block.mix
output`; 7 streams = 4 blocks + partial + 2 messages; D-141 schedule; norm roles by fallback);
the two small relayouts (`static_w` lag-major into conv order, `rel_logits_proj.proj`
transposed: no import route transposes a small dense parameter while widening it yet; the
k_conv/v_conv roles also need conv.short's [C, 1, K] squeeze); import on spark-b, greedy, the logits gate against vLLM's dumps; per-layer
block-slot rewrites are a concatenation per layer (a slot-write op is the speed slice's). A
divisor kept without its dividend (the MTP file read alone) is refused at publication.

## INK-4b: the full-model logits gate against vLLM (2026-11-21): failed on an NVFP4 scale-atom import bug, passes after its fix

The Inkling mapping (docs/engine-components.md) imported `thinkingmachines/Inkling-2-Mini@ed40e7da`
into a scratch store on spark-b (artifact `f447ea0a...6257`). Native teacher-forced dumps
([gate.sh](gate.sh) `native`: `llmp-runtime` through `m35-qwen38-27b/native.py serve`, one slot,
F16 K/V, the mapping's own prefill chunk 1,024, context 10,240, `logits.py openai` top-20 over
`prompt_logprobs`) of INK-1's prompts files, byte for byte (BOS first). Compared with vLLM's
`--max-num-batched-tokens 8192` dump ([gate.sh](gate.sh) `compare`).

**Pre-registration** ([ink4b-gate-prereg.json](ink4b-gate-prereg.json), written before any native
dump; bounds files [short](ink4b-bounds-short.json), [depth](ink4b-bounds-depth.json)): each bound
is the worst value of the metric over vLLM's three cross-geometry pairs (1024 vs 8192, 256 vs
8192, 1024 vs 256), read from INK-1's compare reports (paths and sha256 in the prereg); near tie
0.5 as in those reports; PASS needs every bound on both sets.

Jobs (spark-b, `--gpu-functional --mem 48G`): `ink4b-gate-short`, `ink4b-gate-depth`, both rc 0;
the runtime reports a 23.1 GiB resident footprint, 4.83 GiB of activations.

| Set | Metric | Native | Bound | Verdict |
| --- | --- | --- | --- | --- |
| short (1,023) | abs dPPL % | 3.72 (6.3029 vs 6.0766) | 1.80 | FAIL |
| short | mean abs dNLL | 0.2435 | 0.1199 | FAIL |
| short | max abs dNLL | 4.159 | 2.362 | FAIL |
| short | hard mismatches | 60 | 9 | FAIL |
| short | top-1 agreement | 0.8895 | >= 0.9365 | FAIL |
| short | top-20 overlap | 0.8385 | >= 0.9125 | FAIL |
| depth (9,215) | abs dPPL % | 3.88 (7.7857 vs 7.4947) | 0.52 | FAIL |
| depth | mean abs dNLL | 0.2417 | 0.1241 | FAIL |
| depth | max abs dNLL | 4.745 | 2.651 | FAIL |
| depth | hard mismatches | 567 | 113 | FAIL |
| depth | top-1 agreement | 0.8773 | >= 0.9342 | FAIL |
| depth | top-20 overlap | 0.8459 | >= 0.9121 | FAIL |

**Against an independent truth** (rule 11's re-gate question: is vLLM the noisy one?). The PR's
full model ([truth.py](truth.py), `Inkling2LoopForConditionalGeneration.from_pretrained` from the
PR tree with its own loader, eager attention and experts, TF32 off; job `ink4b-truth-short`, peak
51.7 GiB) in BF16, and an F32 run ([diag.py](diag.py) `--f32`: every parameter but the experts in
F32, the experts' products in F32 over the PR's BF16 dequantization; job `ink4b-diag2`). Short set,
mean abs dNLL / PPL delta / top-1 agreement against the F32 run:

| Candidate | mean abs dNLL | PPL | top-1 |
| --- | --- | --- | --- |
| PR BF16 | 0.0553 | -0.35% | 0.9775 |
| vLLM 8192 | 0.0957 | +2.07% | 0.9501 |
| vLLM 256 | 0.1011 | +0.26% | 0.9550 |
| native | 0.2442 | +5.87% | 0.8935 |

The native is 2.5 times further from the truth than vLLM and worse in PPL: a real gap, not the
reference's noise (vLLM runs the checkpoint's declared W4A4/MXFP8 activations; the BF16 and F32 PR
agree within 0.055). It is present from the first scored position: position 1 (BOS alone, no
cross-token attention, empty convolution histories) is off by 0.29 nats (native top-1 log
probability -2.692, PR -2.569, vLLM -2.586), and the error is flat over the sequence (mean abs
dNLL by position range 1-16: 0.11-0.29, 64-127: 0.49, 256-1023: 0.21-0.23), so it lies in the
per-token path (mixes, gates, projections, MoE, convolutions, norms), not in the attention's reach,
windows, relative bias at distance or log scaling.

**Hypotheses excluded** ([diag.py](diag.py): the PR's model perturbed as a suspected native
mistake would; a match would bring its distance to the native far below the baseline's 0.245; jobs
`ink4b-diag1`, `ink4b-diag3`). None does (mean abs dNLL to the native): w13 gate/up swapped in the
MXFP8 layers 20-23 0.509, not de-interleaved there 1.467 (everywhere 4.65), their down x0.5 0.301 /
x2 0.357, NVFP4 layers' down x0.5 0.634, no message gates 1.297, forget and gain swapped 5.88, K
and V messages swapped 0.240 (full layers only 0.243, sliding only 0.239), Q and MLP messages
swapped 0.240, router without its selection bias 0.265, two passes 0.902, a plain final norm
without the output mix 0.271, the full layers' three attention-input queries in any other order
0.287-1.94. Gross wiring of the loop, messages, blocks and expert layouts is therefore as the PR;
the gap is a moderate deviation in one or more components (the size of halving four layers' MoE).

**Found (2026-11-21, the per-visit diagnosis): the importer wrote the NVFP4 gate/up block scales
in row order under a `scale_atoms` layout.** Tools: the harness
`tests/unit/inkling_visit_gpu_test.cc` (labels `gpu;models`, skipped without `LLMP_INK_VISIT_*`)
cuts the stored spec to its first k visits (and optionally the last visit's first c components),
swaps the final norm for a bare `norm.rms`, and publishes x / rms(x) of the stream through the
hidden export, compared row by row with the PR's hidden states (`truth.py --hidden`) or with
[hooks.py](hooks.py)'s per-submodule outputs ([hooks.sh](hooks.sh), job `ink4b-hooks1`: layers 0,
1 and 5's attention input norm, q/k/v/o projections, relative bias, sinks, self_attn, convolutions,
mlp_input, router, mlp and layer output over the short prompt's first 64 tokens). Each
truncated run takes about 2 s on spark-b (jobs `ink4b-visit4`, `ink4b-visit6`).

Visit outputs against the PR (64 rows, RMS of the difference over RMS of the PR's normed rows;
BF16 noise is about 0.3%): after visit 1 13.3%, 2 13.6%, 3 13.5%, 6 12.8%, 7 12.3%, 12 26.0%. The
first visit cut at each component (against hooks.py's outputs of layer 0): after the attention
0.83%, its convolution 0.54%, the MLP mix 0.50%, **the MoE 23.8% (worst row 52.7%)**, the MLP
convolution 18.2%, the layer 13.5%. So `block.mix`, `attention.dense normed kv_streams` and
`conv.short` are right on real weights and the `ffn.moe` of every layer is off.

Table check (the imported artifact's bytes against the checkpoint, numpy on the workstation):
every dense table matches bit for bit (both sliding and full K/V conv taps, `static_w` reversed and
transposed, `rel_proj` transposed, the q/rel clip scales, the sink projection, the message-query
tables and the gate controllers, the norms, the routers, the embedding and output norms), as do
the NVFP4 tensor scales (`amax / 2688`), the MXFP8 layer-20 w13 (de-interleaved rows, split) and
w2 (codes and scale atoms), and the NVFP4 layer-0 w13 codes (de-interleaved) and w2 (codes and
scale atoms). The one mismatch: the NVFP4 w13 **block scales** (layers 0-19) are the
de-interleaved rows in plain row order, while the index declares the table `scale_atoms` and the
grouped GEMM reads them as 128-row x 4-scale atoms, so every gate/up product ran with permuted
block scales (scales of similar magnitude: a moderate, flat per-token error, as measured). Root
cause: `src/import/indexed_parts.cc` set `scale_atoms` on an affine pack only for
`kTransposePlanes`; a `kDeinterleavePlanes` pack (ModelOpt's interleaved w13, INK-4a) de-interleaved
the scales without the atom swizzle. Fix: the de-interleave route (`src/import/route.cc`,
`PartRoutePlan::AffineUnpack` / `PartRouteExecution::Consume`) gathers each group of 256 source
rows into its two planes' 128-row bands and emits each band's atoms (whole-atom planes and
4-scale columns required; refused otherwise), `indexed_parts.cc` flags it, pinned by
`ImportRouteTest.DeinterleavePlanesWritesBlockScalesInScaleAtoms`. Workstation (`cpu`, hostlock):
`import_route_test` 22/22, `import_indexed_parts_test` 20/20, `import_expert_relayout_test` 20/20.

**Re-import and re-gate (2026-11-21).** `llmp import` with the fix replaced the artifact under its
stable id `f447ea0a...` (D-138; content now `5d3f85d1...`; job `ink4b-fix-build`); the NVFP4 w13
block scales now equal the checkpoint's de-interleaved scales in atoms. The harness on the
re-imported artifact (job `ink4b-fix-verify2`, 64 rows): layer 0's MoE 7.0% (worst row 9 42.7%, a
routing near-tie), after visit 1 2.3%, 2 2.1%, 6 1.7%, 7 2.7%, 12 5.1%, 18 3.4%, 19 4.6%, 24 9.3%,
30 5.2%, 36 9.4%, 42 12.6%, 47 6.8% (the PR's BF16 rounding of every visit output compounds along
the chain). The gates ([gate.sh](gate.sh), the pre-registration unchanged; jobs
`ink4b-fix-gate-depth`, `ink4b-fix-gate-short2`; dumps `~/scratch/ink4b-gate2/native-ink-{short,depth}.jsonl`,
sha256 `764dbd87...` / `50ae5ac7...`):

| Set | Metric | Native (fixed) | Bound | Verdict |
| --- | --- | --- | --- | --- |
| short (1,023) | abs dPPL % | 2.49 (5.9254 vs 6.0766) | 1.80 | FAIL (native below vLLM; see truth) |
| short | mean abs dNLL | 0.0982 | 0.1199 | PASS |
| short | max abs dNLL | 2.241 | 2.362 | PASS |
| short | hard mismatches | 8 | 9 | PASS |
| short | top-1 agreement | 0.9550 | >= 0.9365 | PASS |
| short | top-20 overlap | 0.9169 | >= 0.9125 | PASS |
| depth (9,215) | abs dPPL % | 0.37 (7.4667 vs 7.4947) | 0.52 | PASS |
| depth | mean abs dNLL | 0.1077 | 0.1241 | PASS |
| depth | max abs dNLL | 2.479 | 2.651 | PASS |
| depth | hard mismatches | 81 | 113 | PASS |
| depth | top-1 agreement | 0.9398 | >= 0.9342 | PASS |
| depth | top-20 overlap | 0.9206 | >= 0.9121 | PASS |

Against the independent truth (the same F32 PR run as the table above; reports
`~/scratch/ink4b-gate2/compare-native-fixed-vs-truth-pr-{f32-,}short.json`): the fixed native is at
mean abs dNLL **0.0467**, PPL **-0.47%**, top-1 **0.9814**, 0 hard mismatches against the F32 run
(the PR's own BF16 run: 0.0553 / -0.35% / 0.9775; vLLM 8192: 0.0957 / +2.07% / 0.9501), and
0.0537 / -0.12% / 0.9677 against the BF16 run. The one failing bound is the short set's PPL
agreement with vLLM, whose own PPL is 2.07% above the truth where the native's is 0.47% below it:
the native is closer to the truth than the reference on every axis (rule 11's quality re-gate;
owner, 2026-11-13), so the remaining decision is the orchestrator's, with the pre-registration
left as written. Also run on the workstation (`cpu`, hostlock): `import_test` 87/87,
`import_adversarial_test` 36/36, `import_modelopt_drafter_test` 14/14.


**Verdict (orchestrating builder, 2026-11-21): quality-gated under rule 11.** The
pre-registered agreement gate passes on the depth set and on 5 of 6 short-set metrics; the
short set's PPL bound fails in the direction of the truth (native 0.47% below the F32 truth,
vLLM 2.07% above it), and against that independent truth the native is closer than the reference
on every axis measured (owner, 2026-11-13: closer to the truth than the reference passes). The
pre-registration stays as written. Not measured: speed against vLLM, the drafter, images.

**Published** (job `ink4b-pub`, `--shared`, spark-b): the fixed import into spark-b's shared store
`~/.local/share/llmp/artifacts`, a new artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257`,
content `5d3f85d1095aebd57789a4c89ceedfebc4645ebd4b88656f9c25ba6c9094609e` (equal to the gated
scratch import); not approved (no `approvals.cc` entry until speed is measured).

**Checks** (2026-11-21): spark-b `ink4b-b1` (`--shared`) spark-native build and `-LE
'models|timing'` 5197/5197 (one skip: a media core-profile case not applicable with the media
module built); spark-b `ink4b-b2` (`--gpu-functional`) `-L models -R 'Inkling|ApprovalsModels'`
3/3 (`inkling_golden_gpu_test`'s two timing probes skip without `LLMP_INK3_TIMING`; the visit
harness skips without `LLMP_INK_VISIT_*`); spark `ink4b-a1` `-L models -R Import` 59/59 (six
skips: opt-in confined proofs, the MLX publication half, staged sources absent on spark);
workstation `cpu` targeted Import/Component/Mapping/Spec/Inkling/Chat sets 837/837 after the
adversarial review; `tools/llmp_boundaries.py` 0 problems.

Raw files (spark-b, outside Git): `~/scratch/ink4b-gate2/` (the fixed native dumps and compare
reports, incl. against the PR truth), removed with the slice copies at merge. The superseded dumps,
the PR truth dumps and per-visit hidden states and hooks.py's outputs (regenerable with
[truth.sh](truth.sh) and [hooks.sh](hooks.sh)), the runtime data dir and the scratch store were
removed.
