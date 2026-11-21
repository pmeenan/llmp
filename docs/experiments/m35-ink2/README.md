<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-2: layer schedule for looped transformers; Inkling 2 loop semantics (2026-11-20)

Slice INK-2 of the INK plan item (docs/plan.md), step 4's mapping vocabulary. Decision
[D-141](../../decisions.md); the vocabulary is described in
[engine-components.md](../../engine-components.md) ("Inkling 2 (slice INK-2, D-141)").

## What landed

- `spec::LayerSchedule` (`Mapping::schedule`): a loop (`loop_start_key`, `loop_end_key`,
  `passes_key`) or a visit list (`visits_key`). Synthesis unrolls it into one stage layer per
  visit; patterns, slot layer sets, types and per-layer values read the stored layer.
- `SlotRule::from_pass` (a slot from a later pass on: the message gates) and
  `Transform::kIndex` (a parameter that is the visit's `layer`, `layers`, `visit`, `visits`,
  `pass` or `passes`; `ParamRule` stays within its 256-byte ledger bound).
- Importer key typing and auxiliary checks for the schedule keys, `from_pass` and `kIndex`
  limited to extended tables (`import/source_mapping.cc`); the writer keeps a tensor several
  visits bind in its first visit's layer group (`import/writer.cc`: a looped MoE layer's expert
  array was refused as "no unique layer"); head ordering permutes a shared output once
  (`import/normalize.cc` `OrderHeads`); `kLastOfTypeBefore` is refused under a schedule.
  The writer and `OrderHeads` paths have no test yet: no registered mapping is scheduled; the
  Inkling mapping's import test covers them (open).
- Tests (cpu preset): `unit.MappingTest.LayerScheduleUnrollsLoopedLayersOverSharedWeights`
  (a 26-layer Gemma 2 fixture, loop [6, 12) x 3 = 38 visits: every visit equals its stored
  layer's components and tensors, `components::ValidateSpec` passes, the state layout has one
  K and one V per visit at distinct bytes, the list form gives the same spec),
  `LayerSchedulePassesGateSlotsAndParameters` (a pass-1+ slot and the index parameters; a
  later-pass tensor outside the loop is refused), `InconsistentLayerSchedulesAreRefused`, and
  `unit.ComponentBindingsTest.LayerVisitsOfOneStoredTensorShareItsResource` (a stored v1
  artifact whose three layers bind one tensor: all three weight refs resolve to one resource).

No Inkling mapping is in the tree: synthesis requires every checkpoint tensor to match a rule
of an existing component kind, and the attention (relative logits, L2 clip, sink projection,
output gate), block attention residuals, short convolutions, message gates and softcapped
MoE components do not exist yet. With the loop keys `text_config.loop_config.core_start` 6,
`core_end` 18, `num_passes` 3 and 24 stored layers, the schedule gives 6 + 3 x 12 + 6 = 48
visits (`Visits`, the same code path the tests run).

## Inkling 2 loop semantics from the reference code

Passes are counted from 1 in this section; the schedule's `pass` index counts from 0.

Sources read: transformers PR #51050 head `6173a2f679ff4ed393afc499aefc569da7e68bc1`
(2026-11-20) `models/inkling2_loop/modular_inkling2_loop.py`, `models/inkling2/modular_inkling2.py`,
`conversion_mapping.py`, `core_model_loading.py`; vLLM main `2f170a0fed20fd84dfcf6da2a3a8188a32f67e4e`
(2026-11-21) `vllm/models/inkling2/` (the non-looped Inkling 2; `Inkling2LoopForConditionalGeneration`
is not on vLLM main or any public ref: it ships only in the `vllm/vllm-openai:inkling-2-mini`
image, commit `7cb5dae`, which was not yet pulled on a Spark). Confirm the vLLM answers below
against that image when INK-1's `ink-img` build lands.

**The message is a same-token graph value, not cross-token state.** In
`Inkling2LoopTextModel.forward`, pass 1 runs stored layers 6-17 with no messages. Each later
pass restarts from the pre-loop state (`hidden_states, block_states = pre_loop_hidden_states,
pre_loop_block_states`) and, for loop layer `j` (stored layer `6 + j`), computes
`messages = message_input(previous_block_states, previous_hidden_states, j)`: a softmax
attention over the block axis of the same token (learned queries, keys and values the
unweighted-RMS-normed sources, scale 1/sqrt(2304)), where the sources are the previous pass's
loop blocks after the first (the stream entering stored layer 12) plus the previous pass's
output after stored layer 17. No position mixes in a message; cross-token flow is only each
visit's own attention KV and short-convolution state (per-pass cache copies, `cache_offset`).
The gate is `(1 - tanh(F d)) * h + tanh(G d) * m`, `d = down([rms(h), rms(m)])` (rank 64; F,
G in F32: `controllers.{attn,k,v,mlp}.{forget,gain}_weight`, `down_weight`), applied to the
q, k and v inputs (separately normed) and the MLP input. So within one step the dependence is
visit (p-1, stored 12 and 17) to visit (p, every stored 6-17): a graph link, no new state.

**`attn_res.*_queries` are indexed by stored layer and shared by all passes.**
`attn_queries.{i-1}` is stored layer i's attention-input mix (layer 0 has none: 23 entries);
on the full-attention layers 5, 11, 17, 23 (entries 4, 10, 16, 22) it is `[3, 2304]`, one
query each for q, k and v. `mlp_queries.{i}` is every stored layer's MLP-input mix (24);
`output_query` mixes before the final norm. Blocks close every 6 stored layers (boundaries at
layers 0, 6, 12, 18; the block appended is the stream entering the boundary layer). In the
unrolled spec they bind by the visit's stored layer (`{layer}`; the attention one needs an
offset of -1 in its pattern or an alias at import).

**`middle_cycle_cross_pass_queries` and `_kv_queries`** (`[24, 2304]` each) are the message
queries, by loop layer `j = stored - 6`, shared by passes 2 and 3: rows `2j`, `2j+1` of the
first are the q and MLP message queries, rows `2j`, `2j+1` of the second the k and v ones
(`Inkling2LoopMergeMessageQueries` builds `(12, 4, 2304)` in q, k, v, mlp order).

**Drafter tap 48.** `mtp_config.target_layer_ids` is `[5, 23, 41, 48]`, counted in visits
(transformers' `total_num_hidden_layers` 48; the recipe: "four layer visits, two inside the
loop"). In vLLM's Inkling 2 (`configs.py` checks the last id equals the layer count, "the
final-norm output"; `model.py` appends `stack[num_blocks]` at the start of layer i, then the
final output), ids below the count are the running partial block entering that visit (5:
stored 5; 23: pass 2, stored 11; 41: pass 3, stored 17), and 48 is the output after the
`output_query` mix and the final norm. Today's `ReadRule` `entering` convention reads the count
as the streams leaving the last layer, not the post-norm output: the Inkling drafter rule must
name the post-final-norm point for its last entry (open).

## Open (next INK slices)

- Components: attention additions, `residual.attn_res` (block stack in the graph, partial block
  as the stream), short convolutions with state, `gate.message` over a cross-pass graph link,
  softcapped MoE with the ModelOpt NVFP4 expert scales; then the Inkling mapping on the real
  checkpoint (24 stored layers, 48 visits).
- Pass restart: visit 18 and 30 read the pre-loop stream and blocks (entering visit 6), not the
  previous visit's output; a graph link in the spec or the attn_res component's state.
- The partitioner's loop-aware cut (M4), per-visit expert acquisition when experts page, and
  confirmation against the vLLM loop image.
