<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-1: Inkling 2 Mini archive, vLLM reference, pager check (2026-11-20)

Slice INK-1 of the INK plan item (docs/plan.md): steps 1-3. Steps 2 (except the llama.cpp fork) and 3 are complete.

## Archive (step 1, rule 14)

| Repository | Pinned revision | Files | Size |
| --- | --- | --- | --- |
| `thinkingmachines/Inkling-2-Mini` | `ed40e7da625f594fc9c4990f5f66be24873c22d7` | all 14 (NVFP4/MXFP8 ModelOpt `model-00001-of-00001.safetensors`, `mtp.safetensors` with the DSpark drafter, `tokenizer.json`, `tiktoken/tokenizer.model`, `processor_config.json`, chat template, `hf_quant_config.json`) | 20.19 GB |
| `unsloth/Inkling-2-Mini-GGUF` | `ea0c79b2ecd73669e774c8519b79bfabfddbc027` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17.6 GB), `Inkling-2-Mini-UD-Q8_K_XL.gguf` (22.9 GB), `dspark-Inkling-2-Mini-Q8_0.gguf`, `dspark/dspark-Inkling-2-Mini-BF16.gguf`, `mmproj-BF16.gguf`, `mmproj-F16.gguf`, READMEs | 42.8 GB |

Both under `/mnt/llm/checkpoints/hf/<org>/<repo>@<rev>`, verified by the downloader. The GGUF
repository's `Mainline_Support/*.gguf_file` duplicates (40 GB) and the other quantizations and
`mmproj-F32` were left out with `--include` globs naming exact file names. The ggml-org
IQ4_NL / Q8_0 GGUFs named in the plan item were not downloaded (outside this slice's list).

## Reference tooling (step 2)

- Image: `tools/reference/images/vllm-ink/Dockerfile`, base
  `vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648`
  (tag `inkling-2-mini-arm64-7cb5dae`, pushed 2026-11-20; the multi-arch `inkling-2-mini` tag's
  index is `sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`),
  registered in `images.json` as `vllm-ink` (receipt in `tools/reference/images/vllm-ink/receipt.json`;
  `ref.sh` falls back to `docker image inspect` meanwhile). Build: `spark-job` `ink-img`.
- [ref.sh](ref.sh): `ids` (corpus tokenized with the checkpoint's tokenizer, BOS
  `<|begin_of_text|>` first; short 1,024 and depth 9,216 prompts), `dump` (vLLM teacher-forced
  `prompt_logprobs`, top-20, one server per geometry: `--max-num-batched-tokens` 8192, 1024,
  256, plus an 8192 repeat for run-to-run variance), `speed` (one server per arm, bench.py speed at
  8,192 and batch C1/C2/C4, 3 repeats, with and without the recipe's
  `{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}`).
  vLLM arguments as the F17 gate (no prefix cache, BF16 K/V, `--generation-config vllm`,
  `--limit-mm-per-prompt` image/video 0).
- Recipe facts (recipes.vllm.ai): vLLM >= 0.35.0, `--reasoning-parser inkling`, TP1, DGX Spark
  verified, context capped at 262,144 on Spark. No env vars, no patches.

## Results of step 2 (2026-11-21, spark-b)

Jobs: `ink-img` done (image `sha256:8e456ed4...`, receipt `tools/reference/images/vllm-ink/receipt.json`),
`ink-stage` done (staged checkpoint kept on `spark-b`). The first `ink-ids`/`ink-q`/`ink-speed`
failed (ids ran before the image existed; `ref.sh ids` also lacked `docker run -i` for its
heredoc); re-run as `ink-ids3`, `ink-q2`, `ink-speed2`, all rc 0.

Quality reference (vLLM, top-20 logprobs, teacher-forced; short 1,023 targets, depth 9,215):

| Pair | Short: PPL, mean abs dNLL, hard | Depth: PPL, mean abs dNLL, hard |
| --- | --- | --- |
| 8192 vs its repeat | bit-identical (same sha256) | bit-identical |
| 1024 vs 8192 | bit-identical | +0.52%, 0.119, 109 |
| 256 vs 8192 | -1.77%, 0.120, 9 | +0.34%, 0.124, 111 |
| 1024 vs 256 | +1.80%, 0.120, 9 | +0.18%, 0.123, 113 |

Run-to-run variance is zero; the cross-geometry spread is large (mean abs dNLL about 0.12,
top-1 agreement 0.935, about 1.2% hard mismatches at depth, max dNLL 2.65 at the first
positions), so INK-3/4 bounds follow the geometry spread, not the repeat. Compares used loose
survey bounds (`logits.py compare`), not a gate. Dumps, prompts, compare reports and server
logs: `spark-b:~/.local/share/llmp/references/m35-ink/` (kept).

Speed (vLLM, 8K prefill: 3 runs; C1/C2/C4 decode tok/s: one batch run, greedy check only plain):

| Arm | Prefill 8K tok/s (median, min-max) | C1 | C2 | C4 |
| --- | --- | --- | --- | --- |
| plain | 2832.4 (2832.2-2836.4) | 35.9 | 54.4 | 45.9 |
| DSpark (7 probabilistic) | 2774.2 (2771.1-2823.8) | 117.6 | 57.9 | 73.4 |

Plain C4 below C2 and the server log's "Running: 3, Waiting: 1" suggest the server admitted
fewer than four sequences at once; not investigated. Plain C2 shows near-tie greedy differences
against solo (expected batching noise).

Unsloth llama.cpp fork (b12588-mix-c0c3de8) on the GGUF: not attempted; open (no refbuild
attempt within the slice).

## Pager and artifact check: one weight set, several layer visits (INK step 3)

Code reading only, on `main` 373d36f8; nothing was implemented.

Model facts used (config.json at `ed40e7da`, tensor index): 24 physical layers; layers 6-17
(`core_start` 6, `core_end` 18, 12 layers) run 3 passes, so 48 visits (6 + 36 + 6). The
physical layers carry all weights: 128-expert MoE (`mlp.experts.w13/w2`, `mlp.gate`), attention
with `wq_du/wk_dv/wv_dv/wo_ud/wr_du`, per-layer short convolutions (`attn_sconv`, `mlp_sconv`,
`k_sconv`/`v_sconv` on 4 global layers), `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`
on exactly the 12 core layers (the rank-64 message gates), and model-level `attn_res.*`
(`attn_queries` 23, `mlp_queries` 24, `output_query`) and `middle_cycle_cross_pass_*queries`.
No checkpoint tensor is per visit: a visit is a schedule, not weights.

### What already works (no change)

- **Extent identity is the artifact's group/chunk, never the layer.** `PagedWeights`
  (`src/engine/paged_weights.cc`) catalogs extents as `{artifact, group, chunk}`, in file
  order; `catalog::Catalog` charges an extent once however many resources or leases name it
  (invariant 5, `src/catalog/catalog.h`). A weight read by three visits is the same extents.
- **Leases are per request over the model's closure, not per layer** (`paged_node.h`: "BeginRequest
  ... materializes the model's closure and leases it once"). Three visits read within one lease;
  nothing is acquired or released per visit, so "release is not eviction" (D-007) holds as is.
- **Spec bindings may name one tensor from many layers.** `ModelSpec` layers are an explicit
  list (`spec::Stage::layers`, up to `kMaxLayers` 4096); `WeightBinding` names a tensor; the
  only duplicate checks are within one component (`spec.cc` "weights ... bound twice") and the
  artifact's own: `ReadStoredComponents` (`src/runtime/component_bindings.cc`) maps
  `(ir::WeightRef{stage, component, role, layer}, part)` to a resource index and refuses only
  conflicting aliases of the same ref. Tied embeddings are the existing precedent
  (`SourceTensor::storage`). So an unrolled 48-layer spec whose visits bind the same tensor
  names is accepted by the validator and resolves to the same resource and device address.
- **State is per layer index** (`ir::StateRef{stage, tensor, layer, segment}`, state contract
  `src/model/state_contract.h`, kept-state layout derived layer by layer), so the unrolled spec
  gives each visit its own KV and short-convolution state with no new mechanism. Gemma-style
  sharing (`shared_in_stage`) shows state can also be borrowed across layers if a visit needs it.
- **Feature taps are by layer index** (`spec::FeatureTap{layer, point}`, `TapPoint::kLayerOut`),
  so the drafter's visits 5, 23, 41 and 48 are plain tap layers of the unrolled stage.
- **Drafter protocol** exists: `BlockDraft{max_proposals, anchor_row=false}` is DSpark's (config
  `block_size` 8, recipe `num_speculative_tokens` 7), a drafter stage with `Read{kTap}`.
- Attention already has sinks, a sliding window, logit softcap and explicit scores
  (`src/components/attention.cc`); MoE, F32 small parameters and `conv.dynamic`
  (`components/dynamic_conv.h`, DFlash2) exist.

### What must change (file and function)

1. **Mapping layer schedule (D-109).** `spec/mapping.cc` uses one `layers_` for both the source
   layer count (`Match(pattern, name, layers_)`, lines ~819-929) and the stage's layers
   (`Component(slot, layer)`, line ~950, which expands `rule.pattern` with the stage layer and
   keys `bound_` by it, so visit layers 18-41 would be "absent from the source"). Add a
   declarative `layer_schedule` to the mapping (`spec/mapping.h`, config keys `core_start`,
   `core_end`, `num_passes`): stage layer count = schedule length, `source_layer(visit)` used by
   `Expand`, the `bound_` key and `Type()`, and `pass`/`visit` available to parameter expressions
   (`LayerAt`, `spec/expr.h`) so per-pass components (gates exist from pass 2 only; pass-2/3 gates
   read the previous pass) are data. `source_mapping.cc`'s "read by nothing" coverage already
   works because every physical layer is visited.
2. **Weight identity under visits.** Nothing needs a new binding; but three places assume a
   `WeightRef.layer` names an artifact layer: the `ExpertArray::layer` slabs
   (`engine/expert_slab.h`, `paged_weights.cc` slab layout "by layer with experts") and the
   routed inventory (`engine/model_runner_routed.cc`, `RoutedState::weights`, `PartPages`). Both
   look weights up by name through `places`, not by the ref's layer, so they should be unaffected;
   verify with a test that three visits' `RoutedWeight` entries collapse to one set of pages
   (`PartPages` visits the same extent ids repeatedly; the `pages`/`excluded` vectors must
   deduplicate). The first runnable model fits resident (NVFP4 about 15 GB), so dynamic
   expert paging is a later gate.
3. **Dynamic expert acquisition per visit** (partially resident MoE): routing is per visit, so
   the closure of a step for a layer is the union over its three visits; the routed selection
   and acquisition (`model_runner_routed.cc`) must run once per visit and union. D-008's "never
   substitute a selected expert" is unchanged. Only matters when the experts do not all fit.
4. **Reclaim value of looped weights.** The cost per byte policy (`memory/reclaim.cc`,
   `victims.cc`) values an extent by restore cost; looped layers' bytes are read 3 times per
   step, so a measured-use term (not a new tier) should keep them ahead of single-visit bytes.
   Judgment: leave to measured costs first (AGENTS.md rule 11).
5. **Partitioner** (`planner/partition.cc`): a pipeline cut inside the loop would hop devices
   three times per token or replicate weights. M4 concern; the cut must be loop-aware (cut at
   physical-layer granularity, whole core on one device, or TP/EP). Not needed on one Spark.
6. **New components and IR ops** (the shared skeleton, D-107; each lands once in a component):
   - *Looped block* is not a component: it is the schedule above (unrolled spec, shared
     tensors). Compiled-plan size grows 48/24 times; `plan_share.cc` sharing across layers of
     one shape applies per visit already (verify the plan cache key ignores layer index for
     identical layers; if it does not, the three passes triple lowering time).
   - *Message gates*: new component `gate.message` (rank-64 F32 down/forget/gain per target q, k,
     v, mlp-input), reading the previous pass's per-layer value. Within a step this is an
     intra-graph backward value, expressible with `GraphLink::carry`/`auxiliary` (D-122, spec
     `links`), extended from image stages to token stages; it is *not* state (it is recomputed
     from the same tokens), unless the reference carries it across tokens (open, below).
   - *Block attention residuals*: `ResidualStream` today is one stream or `streams>1`
     hyper-connection streams with a `mixing` component (`components/hc.cc`). Block AttnRes mixes
     the outputs of earlier 6-layer blocks with learned queries (`attn_res.*_queries`,
     softmax over blocks of normalized values): a new `residual.attn_res` component reading a
     list of block values kept in the graph (the `links` mechanism, up to 8 blocks + embedding),
     with `output_query` before the final norm. The queries are model-level tensors indexed by
     visit or by physical layer (23 and 24 entries, not 47/48): confirm from the reference.
   - *Attention additions* to `attention.dense` (or a sibling in `attention_core`): learned
     relative-position logits (`wr_du`, `rel_logits_proj`, `rel_extent` 1024, `d_rel` 16), QK
     L2-clip (`q_l2_clip`, `rel_l2_clip`, thresholds in config), log scaling
     (`log_scaling_n_floor` 8192, alpha 0.1), per-head sink projection (`attn_sink_proj`, a
     projection not a constant), output gate (`gate_attn`), value norm without gamma, and
     dynamic K/V convolution on the 4 global layers (`k_sconv/v_sconv.weight_proj/static_w`,
     close to `conv.dynamic` but causal over the sequence, not a draft block).
   - *Short convolutions* (`attn_sconv`, `mlp_sconv`, kernel 4): a state-carrying depthwise causal
     convolution, with the GDN conv-state precedent in `components/gdn.cc` (state contract:
     fixed 3-row cell, rollback for verify).
   - *Softcapped SwiGLU* (`mlp_gate_softcap` 4, `mlp_up_softcap` 25), `route_scale` 8, gate
     bias: MoE parameters (`components/moe.cc`), expert arrays `w13`/`w2` ModelOpt NVFP4 with
     `*_outer_scale_denominator` and `*_amax` tensors (a new scale layout: check
     `format/` NVFP4 parts against the F7f scale-atom path).
   - *Heads*: logit softcap 30 exists (`Heads::softcap`); tiktoken vocabulary 201,024
     (`unpadded_vocab_size` 200,058; padded rows).
   - *Drafter taps and DSpark*: taps at visits (layer indexes 5, 23, 41 and 47 post-layer, 48
     meaning after the last layer or post-norm: confirm), markov head (`markov_rank` 256,
     `rnn_hidden`), `mtp.safetensors` as a composition's second stage (`artifact/composition.h`).
     One caution: tap rows are stored per slot (`engine/tap_rows.h`, `CellRule::kPerRow`) at 4
     taps x 2304 per token; fine.
7. **Artifact format**: no change needed for shared weights (resource identity is by name). The
   spec needs `kMaxLayers` only (48 of 4096). `docs/artifact-format.md` gets a "visits"
   paragraph and the mapping a schedule field (D-109 vocabulary entry; a decision entry is
   warranted since the mapping vocabulary is public: D-107/D-109 amendment).

### Sketch through the shared skeleton (D-107)

```
embed -> embed_norm -> stream s0
for visit v in 0..47:               # spec layers[v]; source = physical(v), pass = pass(v)
  layer[v] = [ residual.attn_res(blocks so far) -> attn_norm ->
               gate.message(prev pass msg @ same physical layer, q/k/v)   # pass >= 1 only
               attention.dense+ (own KV[v], sconv state[v]) ->
               residual.attn_res -> mlp_norm -> gate.message(mlp) ->
               ffn.moe (shared experts, per-visit routing) ]
  every 6 visits: close an attn_res block
taps: visits 5, 23, 41, 47/48 -> drafter stage (BlockDraft, anchor_row=false)
head: output_query mix -> final norm -> softcap 30 -> unembed
```

Per-visit KV: 48 visits, of which 20 of 24 physical layers are local (window 1024): KV
bytes per token follow visits, so the cost is about 2x a 24-layer model at the core (36 visits
for 12 layers). The message values (rank-64 F32 per core layer per token) live in the step
graph unless the reference proves cross-token dependence.

### Open questions for step 4 (read the vLLM model code in the image, not the card)

- Whether a pass's message is a function of the same token's previous pass only (graph value)
  or of earlier tokens too (state), and what `middle_cycle_cross_pass_queries`
  / `_kv_queries` do (a cross-pass attention over earlier passes' KV or states).
- Index convention of `attn_res.*_queries` (23/24 entries) and of the `48` tap.
- Per-pass param differences (gates from pass 2; whether `controllers` apply on pass 1 at
  all: the weights exist for layers 6-17 only).
