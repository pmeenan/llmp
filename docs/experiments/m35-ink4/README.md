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
