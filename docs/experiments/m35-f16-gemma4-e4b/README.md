<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gemma 4 E4B and E2B text decoders: per-layer inputs and KV-shared layers (M3.5 slice F16e, 2026-11-07)

Gemma 4's small checkpoints (E4B: 42 layers, width 2,560; E2B: 35 layers, width
1,536) add two things to the 26B-A4B and 31B architecture:

- **Per-layer inputs (PLE).** Every token has a row of `layers × 256` values in a
  second table (E4B Q8_0: 2.9 GB). Each layer reads its 256-value slice, plus a
  projection of the embedding, through a gated block after its FFN.
- **KV-shared layers.** The last `num_kv_shared_layers` layers (E4B 18, E2B 20)
  have no K or V of their own. They attend over the cache of the last
  earlier layer of their own type (sliding or global).

`src/spec/mappings/gemma4.cc` refused both before this slice. Both are now
generic components, state contracts and mapping data (D-107). The audio tower
and its mmproj mapping are P4's, and are not touched here.

Every run here was a `spark-job` job on `spark` (`spark-c4e2`) or `spark-b`
(`spark-56f5`). The worktree is `m35/f16`, first on main `b0c2111f`, then
rebased onto `c207070d` and then `16663580`, with this slice uncommitted.

## Verdicts

The gates are per format, each against its pre-registered rule. The E4B
gates passed before X3 found a launch-ordering race at the KV-shared layers
(section 5). X3 fixed it (GGML patch 0017) and re-ran every gate below on
its rebased build (runtime `afc46088…`, job `x3f-regate3`), reproducing each
number to the printed digits
([X3](../m35-x3-pdl-verify/README.md#4-re-gates-and-approvals)). **The five
E4B GGUFs are approved; E2B is not** (it fails as below, open as F16f). The
gated inventories and spec digest are pinned in
`tests/unit/gemma4_small_models_test.cc`.

| Format (archived) | Gate | Result |
| --- | --- | --- |
| E4B Q8_0 GGUF (unsloth) | vs llama.cpp, five geometries, short and depth ([prereg](prereg.json), [bounds-short](bounds-short.json), [bounds-depth](bounds-depth.json)) | **pass, 10 of 10**: short mean \|ΔNLL\| 0.147–0.214 (bound 0.22), depth 0.099–0.109 (bound 0.138) |
| E4B BF16 GGUF (unsloth) | vs llama.cpp (512), and vs transformers BF16/F32 | **pass**: 0.040 vs llama.cpp; 0.090 vs HF BF16, 0.027 vs HF F32 ([bounds-short-hf](bounds-short-hf.json)) |
| E4B BF16 safetensors (google) | vs transformers BF16 and F32 ([bounds-short-hf](bounds-short-hf.json), from HF's own BF16-vs-F32 pair) | **pass after the RoPE fix** (section 4): 0.094 / 0.029. Before the fix: **FAIL**, 1.81 |
| E4B Q4_K_M GGUF (unsloth) | agreement vs llama.cpp: **FAIL** (0.280 > 0.22). Re-gated on quality vs HF BF16 ([prereg-q4km-quality](prereg-q4km-quality.json), [bounds](bounds-short-q4km-quality.json)) | **quality pass**: native 0.7998 / 160 hard / +9.34% PPL against the bounds 0.801 / 185 / 16.0%. llama.cpp's own five geometries span 0.768–0.785 |
| E4B qat UD-Q4_K_XL GGUF (unsloth) | vs llama.cpp, 512, bounds-short | **pass**: 0.125, 7 hard |
| E4B qat q4_0 GGUF (google) | vs llama.cpp, 512, bounds-short | **pass**: 0.079, 1 hard |
| E2B Q8_0 GGUF (unsloth) | vs llama.cpp, five geometries, against E2B's own spread ([prereg-e2b](prereg-e2b.json), [bounds-short-e2b](bounds-short-e2b.json): mean 0.281, 102 hard, PPL 3.911%; job `f16-rev1`) | **FAIL on PPL**: +4.0 / +4.8 / +4.8 / +5.8% against the 512, b8, b64 and b2048 geometries (pass at FA off, +3.8%). Mean 0.207–0.231 and hard 21–35 pass (job `f16-rev2`). No approval. An earlier comparison against E4B's bounds passed (0.207, +4.0% ≤ 4.455), but that bound was not E2B's |
| E4B qat UD-Q2_K_XL GGUF (unsloth) | vs llama.cpp, five geometries, against its own spread ([prereg-q2kxl](prereg-q2kxl.json), [bounds-short-q2kxl](bounds-short-q2kxl.json)) | **pass** (F16e-rest, section 8): 0.022 / 0 hard / −0.16% at 512; all five pass |
| E4B qat w4a16 compressed-tensors | — | **imports** since F11-1's `weight_shape` publication (artifact `8ee7d07c…`, F16e-rest); **not gated** (owed against vLLM; its affine decode products carry F11-2b's speed exception) |
| E4B qat q4_0 unquantized (BF16 safetensors); E2B BF16 GGUF, Q4_K_M, QAT GGUFs, safetensors | normalization only (`Gemma4SmallModelsTest`, 18 archived formats) | imported or normalized; **not gated** |

## 1. Design

### Per-layer inputs: `side.per_layer` and `residual.per_layer` (`src/components/per_layer.cc`)

- **`side.per_layer`** is a side input (spec.h `SideInput`, every layer
  reads it). It is computed as llama.cpp's `build_inp_per_layer` and
  `project_per_layer_inputs` compute it:
  - the token's table row, scaled by `table_scale` (√256);
  - plus the embedding stream projected by `projection` and scaled by
    `projection_scale` (1/√width), each 256-value slice RMS-normed by one
    shared `projection_norm`;
  - the sum scaled by `input_scale` (1/√2).
  - Output: `[layers · 256, rows]`.

  New `ComponentDef::side_reads_stream`: the step builder now hands a side
  source the embedding's stream (`src/components/step.cc`, both the stage
  builder and `BuildComponent`).
- **The table reuses the n-gram row paging.** The table role is
  `rows_on_demand`, and `side_rows` is the row's own token. Whether it pages
  is still the existing `engine::RowPagingPays` rule. The machinery assumed
  rows of at most a block (Qwen3.8's 90 bytes), so two changes:
  - `PleLandingBound(lookups, row_bytes)` and `PleRowBlocks` size the
    landing by the blocks a row can touch (four for E4B's 11,424-byte Q8_0
    rows, seven for BF16's 21,504). BF16 tables were refused before
    ("the n-gram rows' reads need 5,763,072 bytes, more than the landing's
    4,194,304").
  - The writer gives the paged table its own group and puts the side
    source's other weights in the global group (`src/import/writer.cc`). The
    runtime refused the table sharing a group with its projection.
- **`residual.per_layer`** is the layer's block after the FFN's residual add:
  1. `gelu_tanh(gate · x)` times its slice (gathered to the output rows after
     a narrowing);
  2. the `projection`, RMS-normed by `post_norm`;
  3. added to the stream.

  Its slice index is the layer's number.

### KV-shared layers: a state-contract form and an `attention.dense` parameter

- **`StateTensorContract::shared_in_stage` and `shared_layer`**
  (`src/model/state_contract.{h,cc}`). The tensor names the owned tensor of
  the same name in an earlier layer of the same stage.
  - `Layout`/`ExtentLayout` refuse an owner that is later, missing, or of
    another kind, encoding, cell rule, window or rollback.
  - The tensor holds no bytes. It is listed in `StateLayoutDerived::shared`
    with the owner's item.
  - Spill, restore, paging, prefix reuse, rollback and the used and written
    ranges see only the owner's item, so the sharing respects all of them by
    construction.
  - `KeptLayoutId` hashes the shared entries, but only when there are any,
    so other models' IDs do not change. `ContiguousStateSpan` refuses them.
- **The step builder** (`src/components/step.cc`):
  - `BindLayerState` binds a shared tensor to the owner's item.
  - `StepBuilder::State` returns the owner's own state leaf. The owner
    stores the step's rows before the reader's nodes in node order, so the
    read is not frozen.
  - A layer whose state is all shared counts as writing nothing. A step
    without outputs therefore skips the layers past the last owner
    (llama.cpp's "strip unused tokens" TODO, here structural).
  - The partitioner and the prompt-mask bound lay a shared tensor out as its
    owner's geometry.
- **`attention.dense` takes `kv_layer`** (`src/components/attention.cc`): the
  layer has queries only, no K, V or K-norm weights and no stores, and its
  masks see its own positions. The reference skips K/V for it in the same way.
- **The mapping** (`src/spec/mappings/gemma4.cc`):
  - `attention` sits at the layers before the last `shared_kv_layers`
    (new `SlotRule::count_from_end`), and `shared_attention` sits at those
    last layers.
  - `kv_layer` is computed by a new `Transform::kLastOfTypeBefore`, lowered
    to a new expression `ExprKind::kLastOfType` (the last layer below
    `layers − K` of the layer's own type; `Env::LayerType`). This is
    transformers' `store_full_length_kv` and llama.cpp's
    `n_layer_kv_from_start` reuse.
  - The shared layers' unused K, V and K-norm tensors, which a converter
    keeps, are not imported. The new `Mapping::trailing_ignored_tensors` and
    `trailing_ignored_key` name the patterns and the count of last layers;
    the importer gives those tensors the auxiliary disposition
    (`import/normalize.cc`). The import mapping's validation refuses such
    a pattern where a rule a slot binds at those layers would name it.
    `spec::Synthesize` on a whole source (the mapping test) still meets
    them, through `unbound` rules.
  - One rotation-factor table now binds both slots: `Synthesizer::Bind`
    binds a shared layer-slot table to each slot's rule.
- **Global V.** E4B's global layers have their own V. `kv_tie` now comes from
  the V tensor's absence in GGUF (new `FromTensorAbsent`) and from
  `attention_k_eq_v` in a transformers config. One slot's rules may now bind
  one pattern at disjoint layer types (`ValidateMapping` and the importer's
  overlap check).
- **E2B's `use_double_wide_mlp`** is read either way. Each layer's FFN width
  comes from its own tensors.
- **Policies.** The E checkpoints get their own policy rules, gated by their
  per-layer inputs (`gemma4.embedding_length_per_layer_input`, a stored-spec
  gate on `side.per_layer`): 512-row prompt chunks at every context. The
  importer's policy limit rose from 8 to 16 rules.

## 2. Inputs and pins

| Item | Identity |
| --- | --- |
| Q8_0 | `unsloth/gemma-4-E4B-it-GGUF@bfc15c38…` `gemma-4-E4B-it-Q8_0.gguf`, 8,192,953,472 bytes, SHA-256 `f8854aa4…7012`; artifact `b1d9b230…` (666 tensors, the shared layers' K/V not imported); the gates of section 3 ran first on `724d98e3…1211` (720 tensors) |
| Q4_K_M / BF16 GGUF | same revision; artifacts `36c97e34…` / `f8ea4fc9…` |
| qat UD-Q4_K_XL / UD-Q2_K_XL | `unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4f…`; artifacts `248bf443…` / `493ff8dd…` (666 tensors, F16e-rest; the earlier `f291d86f…` was never served) |
| google qat q4_0 GGUF | `google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d…`; artifact `683d6200…` |
| BF16 safetensors | `google/gemma-4-E4B-it@ee0ef602…`; artifact `79665e8b…` |
| qat q4_0 unquantized | `google/gemma-4-E4B-it-qat-q4_0-unquantized@476025a0…`; artifact `53fe9dac…` |
| E2B Q8_0 | `unsloth/gemma-4-E2B-it-GGUF@0314792d…`; artifact `69a38355…` (the shared layers' K/V not imported; its gate, jobs `f16-rev1` and `f16-rev2`); the earlier `ed51951d…` held them |
| References | llama.cpp v0.6.0 in `llmp-llamacpp-reference:20261103` for the dumps; `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…` (b11429) for llama-server; transformers 5.22.1 in `llmp-hf-reference:20261103` |
| IDs | the GGUF tokenizer's (F1's `collect_reference prepare`, job `f16-ids`): 213,814 corpus tokens; `ids1` the first 40,000, `ids2` the first 120,000 (SHA-256 `922f12fb…`) |

All artifacts are in the slice store `~/.local/share/llmp/m35-f16/store`
(not the standing store).

## 3. Correctness

Each step ran in this order:

1. llama.cpp's five Q8_0 geometries (job `f16-ref1`).
2. The bounds, written by `gate.sh bounds` from F5's rule:
   - short: 60 hard, PPL 4.455%, mean 0.22;
   - depth: 126 hard, 2.568%, 0.138.
3. The native run (job `f16-nat3`, runtime `244c20dd…`, before the rebase).

| Phase | vs 512 | vs b8 | vs b64 | vs b2048 | vs FA off |
| --- | --- | --- | --- | --- | --- |
| short (mean \|ΔNLL\| / hard / PPL) | 0.214 / 18 / +2.12% | 0.210 / 20 / +2.00% | 0.147 / 11 / −0.11% | 0.206 / 19 / +1.31% | 0.207 / 20 / +1.01% |
| depth | 0.105 / 35 / −0.64% | 0.105 / 34 / −0.47% | 0.099 / 28 / +0.20% | 0.109 / 44 / −1.07% | 0.107 / 39 / −0.89% |

**Against the independent truth** (transformers BF16, short), native Q8_0 is
0.221 / 26 hard / +2.09%, and llama.cpp's Q8_0 is 0.163 / 13 / −0.03%. Native's
BF16 GGUF is 0.027 from HF F32, so the structure (PLE, sharing, rotation) is
right. The Q8_0 gap from llama.cpp's own distance is quantized-product
arithmetic, and is within the pre-registered agreement bound.

**Final tree** (job `f16-final`, `spark`, runtime `b7942a60…`, main `c207070d` plus this slice at its final sources before clang-format): the Q8_0 dumps reproduce every number above (10 of 10), and the BF16 safetensors pass (0.094 vs BF16, 0.029 vs F32).

**Shared layers' K/V no longer imported** (review S7). The re-imported E4B
Q8_0 is artifact `b1d9b230…`, with 666 tensors against the earlier 720. Its
short dumps reproduce the five comparisons above exactly (job `f16-rev2`,
runtime `994360de…`). The other formats' gates ran on their earlier
artifacts (720 tensors), whose extra tensors nothing reads; their
666-tensor imports were not re-gated.

**Q4_K_M re-gate timing (review N6).** `prereg-q4km-quality.json` (SHA-256
`a9bf2765…`) was written before job `f16-q4q`, which printed its hash first. But
an earlier native Q4_K_M dump (`f16-gate2`) and the transformers BF16 truth
(`f16-gate3`) both existed before it was written, so the governed statistic
could have been computed in advance. Native passes by 0.0012 (0.7998 against
0.801), and it is further from the truth than all five llama.cpp geometries
(0.768–0.785). Its hard mismatches (160) and PPL (+9.3%) are inside
llama.cpp's own range.

Other formats: jobs `f16-gate2` and `f16-gate3`, plus `f16-q4q` for
Q4_K_M's quality gate (bounds SHA-256 `cd6b7df6…` printed first).

## 4. Found: proportional RoPE taken for a whole rotation

The BF16 safetensors failed at 1.81 mean \|ΔNLL\|, while the same weights from
the BF16 GGUF passed. The two stored specs differ only in the global layers'
rotation:

- GGUF: a `rope_freqs` table that holds 1e30 past 64 of 256 pairs.
- transformers: `rope_partial_factor` 0.25 (`RopeParams::rotated_dims`).

`planner/pattern.cc`'s `NormRopeSectionsMatch` folded the Q/K norm and rotation
into `kRmsNormMulRopeSections`, whose parameters cannot carry
`rotated_dims`. A proportional rotation was therefore run as a whole one.
It now refuses a rotation with `rotated_dims`, Llama 3 scaling or
unrounded YaRN.

| Check | Before | After |
| --- | --- | --- |
| Catalog GPU case 2d (partial factor 0.25, positions 40–42, `tests/unit/component_catalog_cases.h`) | gap 0.30 (job `f16-b-cat2`) | pass (job `f16-b-cat3`, 83 of 83) |
| Case 2f (the same from position 0) | passed: the angles are too small to show it | pass |
| E4B BF16 safetensors vs HF | fail, 1.81 | pass: 0.094 / 0.029 (job `f16-b1`) |

**Who else takes this path.** A rotation with `rotated_dims` reaches the
fusion only when `rope_dims` equals the head size and no frequency table is
bound. That is Gemma 4's global layers from a transformers, MLX or EXL3
config: 26B-A4B, 31B, E2B and E4B. None of them is served or approved from
those containers; their GGUFs bind `rope_freqs` and never matched. Muse
Glimmer's `rope_partial_factor` 0.334 rotates 64 of 128 dimensions, so its
sections never covered the head and it never matched. No served model's
plan changes.

## 5. Speed and concurrency (E4B Q8_0 against llama-server, same Spark)

F1's `bench.py` and `job.sh`, with the governing inputs below.

- **Native:** job `f16-b3` on `spark-b`, runtime `ef9ac83d…` (the final
  runtime sources, before the verify-group qualification), artifact
  `724d98e3…`. The model takes its own policy's chunk (512 rows): the job
  ran `gate.sh speed` with `F1_CHUNK=0`, which `env.sh` now exports by
  default. Without it F1's `job.sh` writes `prefill_chunk = 4096`, an
  override the policy never replaces.
- **Rerun on main** `e20f7968` (runtime `28698910…`, artifact `b1d9b230…`,
  job `e4bs-chunk-ab2` on `spark`, `history_rows` 0): 8K 3,924 / 3,887 and
  3,882 / 3,872, 32K 2,588 / 2,595 and 2,593 / 2,599 at the policy's 512
  rows; 2,348 / 2,343 and 1,936 / 1,912 at an explicit 4,096 between them.
- **llama-server:** job `f16-sp` on `spark`. b11429 with its defaults:
  FA on, F16 K/V. **Not the same Spark** as native: spark-b holds no staged
  GGUF. Both are GB10s on the same driver.
- **Repeats:** two at each depth after a warmup.

| | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 3,904 / 3,959 | 4,119 / 4,111 | **−4.4%** (pass) |
| 8K decode tok/s (128 tokens), **with history speculation (now off by default)** | 38.6 / 39.9 | 33.2 / 33.7 | not a default-configuration figure |
| 32K prefill tok/s | 2,604 / 2,606 | 3,663 / 3,662 | **−28.9%: fail** |
| 32K decode tok/s | 12.5 / 16.9 | 31.0 / 30.8 | **−50%: fail** |

**Chunk sweep at 8K** (native, job `f16-b2`): 3,947 tok/s at 512 rows, 3,690
at 1,024, 3,235 at 2,048 and 2,383 at 4,096. This sweep set the E policy's
512-row chunk.

**Why 32K is slow, and why it failed before.** E4B's D256 and D512 layers
group four query heads a KV head, a ratio no grouped flash-attention recipe
takes. Its attention decomposes into products and `soft_max`, whose cost
grows with the context. Before this slice's masked `soft_max` fix, a 32K
prompt failed with "a soft_max row larger than the device's shared memory"
(job `f16-b2`). **Open gap K2:** upstream's `ncols2 4` tiles.

**Concurrency** (1,024-ID prompts, 128 greedy tokens, aggregate decode tok/s):

| Cell | native, history rows 7 | native, history rows 0 | llama-server |
| --- | ---: | ---: | ---: |
| C1 | 82.6 | 37.3 (+11%) | 33.6 |
| C2 | 139.3 | 62.9 (+2%) | 61.7 |
| C4 | 137.3 | 102.8 (**−10.0%**) | 114.2 |

**Greedy rule** (prereg: a request parts from its solo run only below a
0.5-nat margin):

- Without history rows, C1 and C2 are exact. C4 request 3 parts at step 2 at
  a 0.135-nat margin, inside the rule. llama-server's own C4 parts twice, at
  0.117 and 0.286.
- With history rows 7 the rule fails. That was the recipe's default; it is now
  off for every target with per-layer inputs or KV-shared layers. See the open
  bug below.

**Speed claims, restated** (review S2):
- Speed evidence exists for **E4B Q8_0 only**, none for the other gated
  formats or for E2B.
- Without speculation (the default now): 8K prefill −4.4%; C1/C2/C4 decode
  +11 / +2 / **−9.98%**. C4 is near the D-085 line.
- 32K prefill −29%; 32K decode −50% (measured with speculation; the
  no-speculation 32K decode was not measured).

**Invariants** (F5's `contamination.py`, 4 slots, job `f16-b3`):

- Same-prompt rows are identical.
- Teacher-forced solo rows equal batched rows for all four prompts (mean and
  max |ΔNLL| 0).
- One permuted-order prompt differs in its generation (prompt 3: near ties
  under joined steps, as in F5).

### Open bug for X3: history-copy verify parts from decode

| Item | Value |
| --- | --- |
| Model | E4B Q8_0, artifact `724d98e3…`, runtime `ef9ac83d…`, `history_rows = 7` (multi-row verify of 8 rows), `prefill_chunk` 512, context 4,096, 4 slots |
| Prompts | `ids2/ids.i32` (the GGUF tokenizer's IDs of `m3-reference-corpus.txt`), prompt i = IDs [1,531·i, 1,531·i + 1,024), i = 0..3 (bench.py `batch`, STRIDE 1,531); 128 greedy tokens |
| Partings | C1 request 0 at step 26, solo top-1 − top-2 margin **5.154** nats; C2 request 1 at step 4, **4.264**; C4 request 2 at step 87, 0.819 (and request 0 at step 40, 0.078) |
| Control | the same runs with `history_rows = 0`: C1 and C2 exact; C4 one 0.135-nat parting |

Both the solo run and the batched run speculate, so the data do not say which
of the two is wrong. Prefill scoring with multi-row steps past cached rows
agrees with llama.cpp (section 3). Teacher-forced solo and batched rows are
identical. The defect is therefore in a verify unit's arithmetic or state, not
in prefill.

**Cause (X3):** at layer 24 (the first KV-shared layer) the fused Q
norm-rope launches straight into flash-attn-vec with no K/V work between them,
and under programmatic dependent launch the vector kernel loaded its first
query column before its wait. Fixed by GGML patch 0017
([X3](../m35-x3-pdl-verify/README.md), RE-069).

**Risk to the gates:** a KV-shared layer stores nothing in any step, so the
same kernel chain runs at layers 24–41 in single-row decode and in every
prefill chunk too. The E4B gates here passed, but they ran on that path, so
X3's fix must re-run them before any approval (Verdicts).

- The query-head group is not the cause: Llama 3.2 1B is group 4 and is
  qualified.
- E4B's verify adds per-layer side rows for drafted tokens and KV-shared
  reads of rows its owner stored in the same verify. History rows are
  therefore off by default for any target with per-layer inputs or KV-shared
  layers (`ArtifactFacts::unqualified_verify_components`), which covers E2B
  too.

## 6. Not done

- **Paged TQ2_0 row tables (qat UD-Q2_K_XL).** Measuring a step refuses with
  "selected rows require a complete split table and its checked side-row
  input" (`src/kernels/decode/selected_rows.cc`).
  - The paged per-layer table is GGML-block TQ2_0. `ggml.get_rows.ext` has no
    TQ2_0 decoder, and the decode library's paged path takes split layouts
    only.
  - Fix: either paged GGML-block rows in `selected_rows`, or a paging decision
    in `component_build.cc` asked of the registry. That is a resident table
    of 0.7 GB for this file.
  - Follow-up: **F16a**.
- **w4a16 compressed-tensors.** The import stops at publication: "part
  publication source disposition coverage (tensor 0)", that is,
  `model.language_model.layers.0.mlp.down_proj.weight_shape`.
  - `normalize.cc` marks every `.weight_shape` semantic (line 612). Receipts
    exist only for mapping `SemanticTensorRule`s and GPTQ `g_idx`, so the
    writer finds an unconsumed source.
  - The 12B qat ct has no normalization table at all.
  - Fix: a receipt for each consumed `weight_shape`, or semantic rules for
    them in the Gemma 4 native dialect.
  - Follow-up: **F16b**.
- **Grouped flash attention at four query heads a KV head.** E4B's D256 and
  D512 layers group 4. `ggml.flash_attn_ext.mma` takes groups above 4 and
  `mma_gqa2` takes 2, so E4B's attention decomposes.
  - The cost is a 4,096-row chunk 42% slower than llama.cpp at 8K. The policy's
    512-row chunk avoids it.
  - Before the masked `soft_max` fix (`ops.cu`), the decomposition failed
    past 24K: "a soft_max row larger than the device's shared memory".
  - Follow-up: **K2**, upstream's `ncols2` 4 instances at D256/D512.
- **E2B's other formats** were not gated.
- **Follow-ups from the review, not fixed here:**
  - **S5.** The partitioner does not keep a KV-shared reader and its owner in
    one pipeline stage, and does not check that their TP splits agree. This is
    latent until M4's pipeline execution.
  - **N2.** `CheckReads` accepts a drafter borrowing a target tensor that is
    itself `shared_in_stage`; only `BorrowedItem` refuses it later. Relevant
    to the E4B assistant, whose last layers of each type are shared.
  - **N3.** `PleLandingBound`'s default `row_bytes = 1` gives the two-block
    bound; `MeasurePleRowReuse` still uses it.
  - **N4.** `FromTensorAbsent` reuses `ParamRule::value.flag` as "invert".
    It wants its own field.
- **The assistant (`gemma-4-E4B-it-assistant`)** and the audio and image
  towers are not covered. An injected-rows prompt (media) with per-layer
  inputs is still refused ("injected rows need a row-local embedding…").

## 7. Checks (final sources, main `c207070d` plus this slice)

| Set | Job, host | Result |
| --- | --- | --- |
| Targeted CPU tests (state contract, mapping, spec, import, components, partition, admission, approvals, model settings, planner, PLE rows) | `f16-cpu6`, `spark` | 1,121 of 1,122. The failure was `ModelSettings.GemmaHistoryRows…`, which the verify-group qualification changed; the updated test passes in `f16-cpu7` (38 of 38) |
| New models test `Gemma4SmallModelsTest` (18 archived formats; the five gated E4B inventories and spec) | `f16-b-models`, `f16-b-gemma`, `spark-b` | pass |
| Gemma 3 and 4 gpu/models tests, the catalog GPU test, import models | `f16-b-gemma`, `spark-b` | 156 of 157. `GemmaNativeV1ServingGpu.PublishedMatchesFrozenRowsStateAndSpillContinuation/{Gemma26,Gemma31}` expects a prompt wave capacity of 1, and J2 (`57e71003`) made Gemma 4 prompts join. This is most likely a failure from before this slice; not checked against main |
| Shared `-L gpu -LE 'models\|timing'` set | `f16-b-gpuset`, `spark-b` | 564 of 564 (one disabled timing test not run) |
| Boundary and header checks | workstation | clean (824 files) |

clang-format was applied after these runs (formatting only).

**Round 2** (rebased onto main `16663580`, all on `spark-b`):

| Set | Job | Result |
| --- | --- | --- |
| Touched tests (model settings, components, state contract, PLE rows, import normalization, mapping, spec, soft_max GPU, small models, catalog, approvals) | `f16-r2-gpu` | 433 of 434: `MappingTest.Gemma4MappingRefusesWhatItDoesNotCover` needed the shared layers' `unbound` K/V rules, which this round had dropped; they are restored |
| `-V -R 'GemmaNativeV1\|Gemma4SmallModels\|ModelSettings\|Approval\|Mapping\|ImportNormalize\|SoftMax' -L 'gpu\|models'` | `f16-r2-gpu` | 28 of 28, none skipped; `GemmaNativeV1ServingGpu` passes on main's re-frozen digests |
| CPU set `-LE 'gpu\|models\|timing'` (`--shared`, with the rules restored) | `f16-r2-cpu` | 4,102 of 4,102 |
| `-V -R 'MappingTest\|ImportNormalize\|Gemma4SmallModels\|ModelSettings'` (with the rules restored) | `f16-r2-recheck` | 166 of 166, none skipped |
| Portability boundaries; clang-format on the changed files | workstation | clean (831 files); the only format findings are in lines main already had (`spec/mapping.cc`, `component_catalog_cases.h`) |

## 8. F16e-rest: qat UD-Q2_K_XL (2026-11-14)

**Fix.** The file's per-layer table is GGML-block TQ2_0, paged by rows.
GGML's `get_rows` has no TQ2_0 case, so the decode library's rows source
took it, and its paged path accepted split layouts only. It now also takes
a GGML-block table carried as one native slot tensor (the row-paged leaf of
`kernels/ggml/lower.cc`, `ne[1]` = slots), checked against the table's data
extent at lowering and again at binding (`kernels/decode/selected_rows.cc`).
Its ID check also accepts a one-row step's IDs, whose canonical rank is 0.
Only a side input of one row a token (the per-layer table) produces those:
Qwen3.8's n-gram table reads several heads a token. Paged Q8_0 and K-quant
tables still take `ggml.get_rows.ext`, which outranks the decode rows source
for every encoding it decodes. Test: `DecodeSelectedRows.GgmlBlockPagedRowsLowerOverTheirNativeSlots`.

**Gate** ([prereg-q2kxl](prereg-q2kxl.json), written before every run below).
Inputs: artifact `493ff8dd…` (666 tensors); llama.cpp v0.6.0's five geometries
(job `f16e-ref`, `spark`); the truth, transformers BF16 on
`google/gemma-4-E4B-it-qat-q4_0-unquantized@476025a0`, the checkpoint this
GGUF was quantized from. The bounds (SHA-256 `9b05d180…` agreement,
`39633174…` quality) were printed by `f16e-ref` before any native dump. A
later sync deleted them on the Spark. They were regenerated from the same
dumps by the same script, with the same hashes, before the native run (job
`f16e-nat4`, which prints them first).

| Comparison | Native (mean \|ΔNLL\| / hard / PPL) | Bound |
| --- | --- | --- |
| vs llama.cpp 512 / b8 / b64 / b2048 / FA off | 0.022 / 0 / −0.16%; 0.130 / 8 / +2.33%; 0.027 / 1 / −0.79%; 0.045 / 3 / +1.45%; 0.024 / 0 / +0.15% | 0.174 / 30 / 6.27% (this file's own spread: worst pair 0.139, 10 hard, 3.14%) |
| vs the qat BF16 truth (not governing, see below) | 1.912 / 435 / −66.8% | 1.963 / 438 / 68.6% (llama.cpp's five: 1.909–1.936) |

The agreement arm governs. The 2-bit file is about 1.9 nats a token from its
own BF16 checkpoint in both engines, which also score PPL 59 against the
truth's 178 on this corpus. That bound is 11 times the agreement bound, so the
quality arm shows only that native is no worse than llama.cpp's Q2. The qat
Q4_K_XL dump is 0.107 from the same truth, so the truth itself is sound.

**Speed** (job `f16e-spd`, `spark`, native runtime `208c3416…` against llama-server b11429, same Spark):

| | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 7,967 / 7,943 | 4,513 / 4,470 | +77% |
| 8K decode tok/s | 68.6 / 70.7 | 42.5 / 42.8 | +63% |
| 32K prefill tok/s | 7,214 / 7,194 | 3,929 / 3,937 | +83% |
| 32K decode tok/s | 57.0 / 57.7 | 38.7 / 38.5 | +49% |
| C1 / C2 / C4 aggregate decode | 67.9 / 96.6 / 139.0 | 46.7 / 76.7 / 122.5 | +45% / +26% / +13% |

C8 and C12 are 141.9 and 140.0 against 125.1 and 120.8. The greedy rule holds
in every cell, and C1–C4 are exact. Approved as `gemma-4-e4b-it-qat-ud-q2_k_xl`
(envelope C4 at 8K, as the other E4B formats).

**Final binary** (job `f16e-fin`, runtime `d9b84908…`, the reviewed sources
after clang-format): the 512-chunk dump reproduces every number above to the
printed digits. The review asked for a check on the one-row decode path (IDs of
canonical rank 0), which the 512-row dump never runs. A dump at one-row chunks
(1,024 one-row steps, `native short 1 -r1`), against the same bounds, passes
all five geometries: 0.030 / 1 / +0.38% at 512, worst 0.136 / 9 / +2.88% at b8.
The batch rerun gives C1/C2/C4 67.2 / 88.6 / 139.8, greedy rule held.

**Checks** (`spark`): `DecodeSelectedRows` 26 of 26 (`f16e-fin`); the shared
`-LE 'models|timing'` set, 4,861 of 4,861 with one disabled timing test
(`f16e-shared`, before the last test-only edit); Gemma `models` tests 33 of
33 (`f16e-fin`, whose 60-minute step ended during the long vision suite),
then the other three, `ComponentRunnerGemma4Gpu`, `ComponentsGemma4ModelsGpu`
and `KvSharedVerifyEquivalenceGpu` (`f16e-mod2`): 3 of 3, none skipped.

## 9. F16f-q: E2B Q8_0 re-gated on quality (2026-11-15)

The raw-text agreement gate (section 3's E2B row) compared with llama.cpp,
whose flash attention accumulates P.V in F16, and scored an instruct model
outside its turn (RE-056). F16f-q gates E2B Q8_0 on quality instead, in the
model's own turn, against transformers BF16
(`google/gemma-4-E2B-it@3e22461f`, the pinned `llmp-hf-reference` image).

- **Prompts:** `tools/k1_quality.py`'s `GEMMA4_TURN` (22 tokens with BOS, from
  `turn_prompts.py`) then the first 1,024 corpus IDs of E2B's earlier short
  prompts (the combined file's SHA-256 `ac44b5aa...`; the raw short file is `5ffc3899...`); `logits.py compare --score-from 22` counts
  only the 1,024 corpus rows (`F16_SCORE_FROM`, `F16_TARGETS` in `gate.sh`).
- **Pre-registration:** [prereg-e2b-quality.json](prereg-e2b-quality.json)
  (SHA-256 `409bf7d5...`), written before any turn-format dump existed. Its rule is
  Q4_K_M's: bound = max + spread of llama.cpp's five geometries against the truth.
- **Reference spread (llama.cpp v0.6.0, five geometries vs the BF16 truth):**
  mean |dNLL| 0.0924-0.0958, hard 1-3, PPL change -0.68 to -2.06%. Bounds
  ([bounds-short-e2b-quality.json](bounds-short-e2b-quality.json), SHA-256
  `94a6c710...`, printed before the native run): 0.100 / 5 hard / 3.4475%.
- **Native** (artifact `69a38355...`, 512-row chunks, F16 K/V, runtime `06e2382b...` =
  main's `4d432b0f` refbuild; later commits change no Gemma mapping or kernel; shared prefill and serving paths did change):
  mean |dNLL| 0.0913, 1 hard mismatch, PPL -1.87% against the BF16 truth.
  **Pass on every bound**, at or below llama.cpp's own range on mean (0.092-0.096) and inside it on hard (1-3).
  Against transformers FP32 (information only): 0.0806, 0 hard, -1.13%.
- The log's native-vs-llama.cpp compares used the old 1,023-target bounds (they print FAIL on `expected_targets` only; informational). Jobs `f5-setup`, `f5-dumps`, `f5-native` (spark). Not decided here: the
  approval (`runtime/approvals.cc`) needs an E2B source receipt, a measured
  envelope (no E2B concurrency or context run exists) and the shared set.

## 10. F16f-a: E2B Q8_0 approved (2026-11-15)

**Source receipt** (`unsloth/gemma-4-E2B-it-GGUF@0314792d`,
`gemma-4-E2B-it-Q8_0.gguf`): SHA-256 `605d3c26...d32d053`, 5,048,352,864
bytes, equal to the archive's `llmp-archive.json`. A fresh import with main
`4a8eb4eb` gives **541 tensors**, artifact `300bca1b...` (the earlier
`69a38355...` import predates later importer changes; F16f-q's gate ran on
it). Native inventory `f105ffcd...`, spec `10828728...` (E2B's own: 35 layers,
20 KV-shared, width 1,536), pinned by `Gemma4SmallModelsTest` and
`gemma-4-e2b-it-q8_0` in `runtime/approvals.cc`.

**Quality re-confirmed on `300bca1b...`** (job `f16fa-q`, `spark`, same
prompts, truth and bounds as section 9): 1,024 targets, mean |dNLL| 0.09125,
1 hard mismatch, PPL -1.87% against transformers BF16; bounds 0.100 / 5 /
3.4475%: pass, the same numbers as on the earlier artifact.
Contamination (F5, 4 slots, same job): order-independent, same-prompt rows
identical, teacher-forced solo rows equal batched rows (mean and max |dNLL| 0).

**Speed** (job `f16fa-speed`, `spark`, exclusive; this tree's spark-native
runtime, main `4a8eb4eb` plus the approval; llama-server b11429 with its defaults; F1's `bench.py`,
1,024-ID prompts, greedy; page cache dropped before every arm; arms alternated
native, llama, llama, native, for `speed` and again for `batch`; native takes
its policy's 512-row chunk; mean of the repeats):

| | native | llama-server | native vs llama |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 19,002 | 7,713 | +146% |
| 8K decode tok/s | 76.7 | 57.4 | +34% |
| 32K prefill tok/s | 16,345 | 6,206 | +163% |
| 32K decode tok/s | 68.8 | 54.1 | +27% |
| C1 / C2 / C4 aggregate decode tok/s | 79.2 / 103.2 / 150.3 | 59.7 / 85.9 / 126.7 | +33% / +20% / +19% |

Per-arm values (2 arms x 2 repeats; C1/C2/C4): native C1 79.8 / 78.7, C2
103.7 / 102.8, C4 145.1 / 155.5; llama C1 56.8 / 62.6, C2 80.7 / 91.1, C4
122.8 / 130.6. Native's lowest C4 arm is still +14% over llama's highest. C8 and C12 (information): native 183 / 166 and 182 / 203;
llama 150 / 134 and 151 / 161. D-085 (within 10% of llama-server): met in every cell.

**Greedy rule at C1-C4** (`bench.py batch`, near-tie 0.5 nats):
C1 and C2 equal their solo runs in both arms; at C4 request 2 parts from its
solo run at its first token, in both native arms, at a solo top-1/top-2 margin of **0.509
nats, 0.009 above the 0.5 rule**, so `greedy_ok` prints False there (llama.cpp's own C4 request 2
parts at the first token at margins 0.100, in both its arms, and its C12 at 0.077-1.21). Native C8
request 3 parts at a 0.200 margin (inside). Not a contamination: F5's
teacher-forced check above is exact (0), so the solo and batched prefill rows are
identical. The cause of the first-token part is not established (the solo
request asks for top-2 `logprobs`; the batched one does not).
Batching works: C1-C12 run, greedy, order-independent. The deviation is
recorded and not loosened (the gate here is the exact invariants of
rule 11, which hold, not agreement with a single solo run).

**Envelope** (approved, measured only): context 8,192 and four owners (C1-C4),
as E4B's. Speed at 32K above is measured with one slot at a 40,960 context
(past the envelope; served unqualified with a warning, D-102). C8-C12
and contexts above 8K are not claimed.

**Checks:** `Gemma4SmallModelsTest` pins E2B Q8_0 (tensors, inventory, spec).
Shared `-LE 'models|timing'` set on the final tree (`f16fa-shared3`, `spark`,
spark-native): 4,904 of 4,904 passed, two timing tests disabled, one profile skip
(`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`). Gemma 4 `models`
tests (`f16fa-models2`): 29 of 34 passed (the 18 Gemma4SmallModels cases, the specs,
mapping, import and five serving suites, `VisionEncoderGpuGemma4`) before its
60-minute step ended inside `VisionServingGpuGemma4` (as in F16e; vision, not
touched here); `ComponentsGemma4ModelsGpu`, `ComponentRunnerGemma4Gpu` and
`KvSharedVerifyEquivalenceGpu` then passed 3 of 3 (`f16fa-models3`). Not run:
`VisionServingGpuGemma4` and its Drafter.

## Files

In the repository (uncommitted, worktree `/home/pmeenan/src/llmp-wt/f16`):

- this directory: `README.md`, `env.sh`, `gate.sh`, `gguf_fixture.py`, and the
  `prereg.json`, `prereg-q4km-quality.json` and `bounds-*.json` files with
  their `.license` files;
- `tests/unit/data/gemma4/gemma4_e{2,4}b.json` (+ `.license`), the
  descriptors `gguf_fixture.py` read from the Q8_0 GGUFs' headers.

On `spark` and `spark-b` (none in the repository), kept for X3's re-gate:

- `spark-b:~/src/llmp-wt/f16` (the final source copy and its build);
- `~/.local/share/llmp/m35-f16`: the store's artifacts (on `spark`: E4B
  Q8_0 `b1d9b230…` and E2B Q8_0 `69a38355…` without the shared K/V, and the
  other formats' earlier imports), the IDs, the prompts, the gate tooling
  (`bin`) and the reference and native dumps in `qg-*` (E2B's
  `reference-short-{b8,b64,b2048,faoff}` among them). The speed, batch,
  prefill and contamination dumps were deleted once their numbers were
  recorded here;
- `~/.local/share/llmp/models/unsloth/gemma-4-E4B-it-GGUF@bfc15c38`,
  `…/gemma-4-E4B-it-qat-GGUF@8c5a9e4f`,
  `google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d` and
  `unsloth/gemma-4-E2B-it-GGUF@0314792d`, staged on `spark` only;
- the `f16-*` job records.
