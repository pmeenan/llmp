<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3.8-27B DFlash2 drafter: the D-gate (M3.5 slice P2b, 2026-11-05)

The DFlash2 block drafter of the dense hybrid Qwen3.8-27B (z-lab's
`Qwen3.8-27B-DFlash2`, as ggml-org converted it to
`dflash-Qwen3.8-27B-{Q4_0,Q8_0,BF16}.gguf`), composed onto the F1 target
([Qwen3.8-27B Q4_K_M](../m35-qwen38-27b/README.md), v1 `9bdf990c…`) on the
shared components, against llama.cpp's own DFlash2 speculation
(`--spec-type draft-dflash`) on the same GGUFs and Spark.

**Verdict:** the D-gate passes. DFlash2 is the pair's default drafter
across the trained context, **262,144, and twelve slots** (section 5,
[prereg-long.json](prereg-long.json) and its 262K re-registrations).

- **Draft quality against llama.cpp** passes at 32K, 128K and 192K. At
  262K it passes against llama.cpp's higher-precision (F32 K/V,
  non-flash-attention) truth, where native's draft perplexity is lower; the
  agreement gate (v1) and the symmetric quality re-gate (v2) had failed
  there.
- **Speed.** DFlash2 decodes 1.06–1.15× MTP at C1 at every measured depth,
  and 1.25× / 1.45× at C8 / C12.
- **Greedy equality** passes at C8 and C12.
- **Not measured:** long context with more than one slot (the C8/C12 runs
  use a 16,384 context).

| D-gate step | Result |
| --- | --- |
| (1) Speculative output equals plain greedy | **PASS**: 36/36 speculative requests (C1, C2, C4; eight corpus and four agentic prompts, 128 tokens) equal the plain C1 run or part first at a near tie (17 equal, 19 near ties, every plain margin ≤ 0.134 nats against the 0.5-nat rule); plain C2/C4 parts from plain C1 as often (16 near ties), and llama.cpp's DFlash2 speculation from its own plain run (22) |
| (2) Draft logits and selector walks, teacher-forced on real target features | **PASS** for every quant run, against bounds set from llama.cpp's own variance before the first native run: Q4_0 short PPL −0.46%, mean \|ΔNLL\| 0.0921 (≤ 0.126), 9 hard (≤ 30), walks 46 hard partings (≤ 77); Q4_0 depth (8K prefix) PPL −0.13%, 0.0978 (≤ 0.133), 6 hard (≤ 20), 41 hard partings (≤ 77); Q8_0 1K −0.35%, 0.0570 (≤ 0.0805), 4 hard (≤ 12), 32 hard partings (≤ 68); BF16 1K −0.32%, 0.0528 (≤ 0.0753), 3 hard (≤ 12), 36 (≤ 69); the transformers BF16 checkpoint, against the BF16 GGUF's reference and bounds, gives the BF16 GGUF's numbers exactly (its native dump byte-identical: the same weights) |
| (3) Acceptance per depth and decode against llama.cpp and against MTP | Decode 25.92 / 38.84 / 57.44 tok/s at C1 / C2 / C4 (2.32× / 1.93× / 1.57× plain on one binary) against llama.cpp's DFlash2 26.75 / 32.51 / 53.84 (−3.1% / +19.5% / +6.7%: inside D-085's 10%); depth-1 acceptance 0.709 against 0.712, deeper rows 3–5 points below llama.cpp's on these prompts |
| (4) Adoption against MTP (prereg.json's rule) | **Adopted** (then within its first envelope, 16K / 4 slots; widened in step 5): on the merged tree, medians of three runs, 1.162× / 1.006× / 1.107× the MTP drafter's decode (26.04 against 22.42, 39.02 against 38.77, 57.34 against 51.79 tok/s) at C1 / C2 / C4; C2 is parity (0.6% inside the 1.2% noise band), C1 and C4 hold (rule: ≥ 1.05× at C1, not slower at C2 and C4) |
| (5) Long context and concurrency ([prereg-long.json](prereg-long.json), owner's extension) | Quality at depth **PASS** at 32K–192K; at 262K FAIL on agreement (v1) and the symmetric re-gate (v2), **PASS** against llama.cpp's F32-K/V non-FA truth (v4); C1 1.10× / 1.06× / 1.11× / 1.15× MTP at 32K / 128K / 192K / 262K, C8 1.25× and C12 1.45× at 16K; greedy equality at C8/C12 in every run (28 requests a run, six runs, no failure): approval widened to 262,144 and 12 slots |

## Inputs and pins

| Item | Identity |
| --- | --- |
| Drafters | `ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747`: `dflash-Qwen3.8-27B-Q4_0.gguf` 1,094,346,080 bytes, SHA-256 `0a994382adf17c720c9e5d4292f57344f3b445f058d3e9d5b0f601ae7d6ca3c4`; `-Q8_0` 2,056,414,560, `ef6a1340…b297`; `-BF16` 3,860,292,960, `5ff7c21e…0b786` (archive manifest; staged to `spark` by `p2b-stage1`, hashed while copying, rehashed by `dflash.sh`) |
| Transformers checkpoint | `z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4` (`DFlash2DraftModel`, BF16 `model.safetensors`, staged by `p2b-stage2`) |
| Target | F1's: `Qwen3.8-27B-Q4_K_M.gguf`, v1 `9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6` |
| Reference | llama.cpp v0.6.0, source `d81235049384534c167caea52b85a694f6103d14` (b11429), image `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…f0044b`). It supports this drafter: `src/models/dflash.cpp` (`build_dflash2_conv`, `build_dflash2_selector`) and `common/speculative.cpp`'s `common_speculative_impl_draft_dflash` (the lattice walk) |
| Upstream math | vLLM `vllm/model_executor/models/qwen3_dflash2.py` (`DFlashGroupedConv`, `DFlash2Qwen3DecoderLayer`, `CandidateSelector`) and `v1/worker/gpu/spec_decode/dflash2/speculator.py` (the walk), read for the conv's sides and taps and the selector; the registered vLLM image (v0.33.0) lists `DFlash2DraftModel` but was not run (no transformers BF16 target is archived; see "Not done") |
| Reference dumper | [`tools/reference/dflash_logits.cc`](../../../tools/reference/dflash_logits.cc) (SHA-256 `6095c7cb…f9f8f9a`), built by `dflash.sh compile` with the pinned SDK against the image's captured headers and libraries (binary `59dc9fd4…1024`), run inside the image |
| Native dumper | [`benchmarks/dflash_teacher_forced.cc`](../../../benchmarks/dflash_teacher_forced.cc) (`llmp_dflash_teacher_forced`) over [`tests/support/dflash_teacher_forced.h`](../../../tests/support/dflash_teacher_forced.h), on serving's component build |
| IDs | F1's (the GGUF tokenizer's, no BOS; `ids.i32` SHA-256 `f9b22d93…e603b`): short = the first 1,024, anchors 1..1,022; depth = the first 9,216, anchors 8,192..9,214 |
| Host | `spark`, GB10, every model run a `spark-job --gpu` job |

## The drafter

DFlash2 drafts a block of 8 rows in one pass: the anchor (the token the
last verify produced) and seven mask tokens (`tokenizer.ggml.mask_token_id`
248070), at the anchor's position onward. Mask row i predicts the token at
its own position. Its context is its target's, injected:

1. **Injection** (every target step): the target's residual stream
   entering layers 6, 20, 34, 48 and 62 (`dflash.target_layers`, llama.cpp's
   `llama_get_embeddings_layer_inp`; the transformers config's
   `target_layer_ids` 5, 19, 33, 47, 61 name the layers after which they
   are taken), joined per row, projected by `fc` (25,600 → 5,120) and
   RMS-normed by `enc.output_norm`; each layer's K (its K product, per-head
   K norm, rotation at the row's position) and V (its V product) of that
   input written to its cache.
2. **A block** (its own steps): its target's token rows; five layers, each
   a pre-normed Qwen3 attention and SiLU FFN, both wrapped in the dynamic
   convolution below; the attention non-causal over the block and
   windowed (2,048) over the injected context; NEOX rotation of the whole
   128-wide head at the row's position (the drafter's degenerate M-RoPE
   sections `[64, 0, 0, 0]`, which llama.cpp's `ggml_rope_multi` reads as
   one temporal section); the final norm and its target's head.
3. **conv.dynamic** (`attention_conv`, `mlp_conv`): from the sublayer's normed
   input x, coefficients d = proj · x ([2 sides, 2 taps, 320 groups of 16
   channels] a row); side 0 replaces x by Σ_t (base[0][t] + d[0][t]) ⊙ x
   shifted t rows within the block (zero before the block's first row),
   which the sublayer reads; side 1 does the same to the sublayer's output
   (after its output product) before the residual add.
4. **The candidate selector** (`selector_*`, 16 candidates, rank 256): for
   each mask row, its head's top 16 tokens c with their logits l[c], scored
   l[c] + (prev[t] ⊙ (hidden · h)) · next[c], t the token the walk chose at
   the row before (the anchor for the first mask row); the walk keeps the
   best-scored candidate at each row. The proposals are the walk's tokens.

## What landed

**Components** (shared, D-107; generic options, not a DFlash kind):

- `conv.dynamic` as one shared emitter and reference
  (`src/components/dynamic_conv.{h,cc}`), used by `attention.dense` and
  `ffn.glu` through their new `conv_taps` / `conv_group` parameters
  (roles `conv_base`, F32 [width, taps, 2], and `conv_proj`). A wrapped
  `ffn.glu` reads other rows (`ComponentDef::mixes_rows`, which the step's
  narrowing reads through `RowLocal`).
- `attention.dense`'s **injected cache** (`cache = "injected"`, `cells`):
  K and V as a position ring its target's injection writes
  (`StateKind::kDrafterRing`, the target writes, snapshot rollback), an
  `Inject` fragment (K norm and rotation at the injected rows' positions),
  its own rows stored at their cells and a block (`ahead`) mask, bounded at
  the block's end, read whole (`StepContext::ReadCells` of a position ring
  whose contract sets `ring_reads_whole`: this cache only, so DSpark's
  injected window and the compressor rings keep min(cells, read cells)).
- `head.linear`'s **candidate selector** (`selector_top_k`, roles
  `selector_hidden`, `selector_prev`, `selector_next`): its logits stay the
  head's own; a greedy step's tokens are the walk's (each row's realized
  scores scattered into a row of −inf, its argmax the next row's
  predecessor), with its scalar reference.

**Protocol:** `BlockDraft::anchor_row` (stored as `"anchor_row": true` only
when set, so DSpark's stored specs are unchanged) and
`DraftRecipe::anchor_row`: a block of `block_size` rows proposes
`block_size − 1` tokens from its rows after the anchor
(`engine/decoding.cc`, `runtime/component_domain.cc`). A selector head's
proposals are point masses at any temperature (`DrafterSpec::point_mass`:
never a sample of its logits, as llama.cpp's DFlash2 drafts), and need the
device tokens.

**Mappings** (`src/spec/mappings/drafters.cc`): `dflash2` for the GGUF
(source architecture `dflash`, keys under `dflash.`, selected by
`llmp import --component dflash2 --target …`; the architecture alone still
selects DSpark's mapping) and the same canonical drafter for the
transformers checkpoint (model_type `qwen3`, its names aliased,
`target_layer_ids` read as the layers after which it taps). The ring is the
source's window and a 256-cell step of block rows (`cells` from
`attention.sliding_window` by the mapping's `Transform::kPlus`: 2,304 here;
any window, `attention.dense` refusing an inconsistent one: none, or a ring
no wider than it). Both refuse a causal block, a layer without the window,
and (GGUF) rotation sections other than the whole head's.

## 1. Import

`llmp import …/dflash-Qwen3.8-27B-Q4_0.gguf --store … --component dflash2
--target 9bdf990c…` (job `p2b-import3`) published
**`da314b5c67261131730f638e92d5845c255062c49fead7e0a260077192c72730`**: 81
tensors in their source encodings (Q4_0 matrices and selector tables, F32
norms and base kernels), no folds; the composed stage `dflash2`
(`drafting {anchor_row, fill 248070, max_proposals 7}`, five layers of
`attention.dense` (injected, 2,304 cells, window 2,048) and `ffn.glu`, both
`conv_taps` 2, `conv_group` 16; `embedding.inject` of five taps; the head's
`selector_top_k` 16) and the target's taps `features_0..4` after layers 5,
19, 33, 47 and 61. `p2b-import1` and `-2` were refused: the injected cache's
name parameter defaulted to its first choice, "injected", in every dense
attention (fixed: "own" is the first choice). The Q8_0 (`p2b-import-Q8_0`) and BF16 (`p2b-import-BF16`) files publish `42afd34c81c6020269d6b732dec714bffa80adf59952fc62aa4b5db96b76dfb5` and `64cef49ee5571437da6e9fe565c0082e426ef715e83931eef891c45fc9e7b316` with the same composed stage; the transformers checkpoint (`p2b-import-hf2`) publishes `bcf803f385023618c6416d943fd82df0068b06261b0d2a23710f347fe50ae0da` (its BF16 base kernels widened to F32 at import, `WidenUndeclaredParameters`). Its first attempt (`p2b-import-hf`) was refused as an invalid table: a second alias of `head_dim` (fixed: V's width falls back to K's).

## 2. Draft logits and walks on real target features, teacher-forced

Both engines run their own target and drafter, driven alike: the target
prefills the IDs before the first anchor; for each anchor p the drafter's
cache holds the injected features of positions 0..p − 1 exactly, and one
block runs at p; mask row i's float64 log-softmax over the whole 248,320-row
vocabulary scores ID p + i (a dump row of document i − 1, position p + i),
and the block's walk is recorded. The reference injects each position after
its anchor's block and removes the block's cells
(`llama_memory_seq_rm`); llmpalooza runs the target one row a step from the
first anchor, whose injection writes over the block's cells
(`tests/support/dflash_teacher_forced.h`). Comparison: R0's `logits.py
compare` (two-way 0.5-nat near-tie rule) and `dflash.py walk` (a walk's
first parting from the reference's is a near tie when the reference's
realized score of its own token less its score of ours is within 0.5).

**The reference's own variance, measured first** (`p2b-ref-short2`,
`p2b-ref-depth2`; the governing dump, 512-row target batches and flash
attention on, against each other geometry; [measure-short.json](measure-short.json),
[measure-depth.json](measure-depth.json), [measure-walk.json](measure-walk.json)
only count):

| Phase | Against the governing dump | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| | Near ties | Hard | Top-20 overlap | Walks: equal / near-tie / hard partings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 64-row target batches | −0.144% | 0.1004 | 3.185 | 254 | 20 | 0.964 | 782 / 189 / 51 |
| Short | 2,048-row | +0.095% | 0.0969 | 1.431 | 284 | 13 | 0.965 | 791 / 182 / 49 |
| Short | flash attention off | −0.193% | 0.0977 | 1.607 | 282 | 16 | 0.964 | 794 / 183 / 45 |
| Short | single-row (the native harness's geometry) | −0.459% | 0.0919 | 1.352 | 254 | 13 | 0.966 | 794 / 177 / 51 |
| Depth | 64-row | −0.304% | 0.1059 | 2.415 | 350 | 12 | 0.960 | 718 / 262 / 43 |
| Depth | 2,048-row | −0.157% | 0.1050 | 2.072 | 335 | 8 | 0.960 | 715 / 260 / 48 |
| Depth | flash attention off | −0.200% | 0.1054 | 2.531 | 338 | 13 | 0.960 | 721 / 251 / 51 |

The drafter's distributions flatten with depth (reference PPL 13.6 at
depth 1, 64 at 2, 581 at 7 on the short phase), so the deeper rows hold most
near ties.

**Bounds** (written after those runs and before any native run, by
[prereg.json](prereg.json)'s derivation: counts max(1, ceil(1.5 × worst)),
mean |ΔNLL| worst × 1.25, |PPL| max(2%, worst × 1.25)):
[bounds-short.json](bounds-short.json) (hard ≤ 30, mean ≤ 0.126),
[bounds-depth.json](bounds-depth.json) (hard ≤ 20, mean ≤ 0.133),
[bounds-walk-short.json](bounds-walk-short.json) and
[bounds-walk-depth.json](bounds-walk-depth.json) (hard partings ≤ 77).

**Native against the reference** (Q4_0; jobs `p2b-nat-short2`,
`p2b-nat-depth1`, whose first step printed the bounds' SHA-256:
`bounds-short.json` `b4a0f6cb…dcf`, `bounds-walk-short.json` `539f512b…12b`,
`bounds-depth.json` `b7e85e0b…e92`, `bounds-walk-depth.json` `c9a28c52…b07`,
`prereg.json` `788fa921…cc31`; `llmp_dflash_teacher_forced` `c8d36906…bcc`):

| Phase | Targets | Native PPL | Reference PPL | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| | Top-1 agreement | Near ties | Hard | Top-20 overlap | Walks: equal / near-tie / hard | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Short | 7,133 | 165.95 | 166.72 | −0.460% | 0.0921 (≤ 0.126) | 1.536 | 96.37% | 250 | 9 (≤ 30) | 0.966 | 781 / 195 / 46 (≤ 77) | **PASS** |
| Depth | 7,140 | 175.28 | 175.51 | −0.135% | 0.0978 (≤ 0.133) | 1.509 | 95.49% | 316 | 6 (≤ 20) | 0.962 | 739 / 243 / 41 (≤ 77) | **PASS** |

Per depth (Q4_0, depth phase): PPL change −0.25 / −1.04 / −0.29 / +0.42 /
+0.32 / −0.14 / +0.04% and mean |ΔNLL| 0.068 / 0.097 / 0.109 / 0.106 /
0.111 / 0.098 / 0.096 at depths 1..7 (`compare-depth-depths.json`). Every
native figure sits inside the reference's own spread; the short phase
matches the reference's single-row-target geometry (the harness's own)
almost exactly (PPL change −0.460% against −0.459%, mean 0.0921 against
0.0919).

**The other quantizations** (short phase, job `p2b-nat-quants1`, bounds
written from each file's own reference variance first, `p2b-ref-quants`:
[bounds-short-q8_0.json](bounds-short-q8_0.json) `4a2a89cb…282a`, [bounds-short-bf16.json](bounds-short-bf16.json) `0e8d0d2b…1d20`, printed first by the governed job;
the transformers BF16 checkpoint holds the same weights as the BF16 GGUF,
converted by ggml-org, so it is gated against that reference and those
bounds, job `p2b-nat-hf2`):

| Drafter | Reference variance (worst mean \|ΔNLL\|, hard, hard partings) | PPL change | Mean \|ΔNLL\| (bound) | Hard (bound) | Walks: equal / near / hard (bound) | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Q4_0 | 0.1004, 20, 51 | −0.460% | 0.0921 (0.126) | 9 (30) | 781 / 195 / 46 (77) | **PASS** |
| Q8_0 | 0.06433, 8, 45 | −0.346% | 0.0570 (0.0805) | 4 (12) | 883 / 107 / 32 (68) | **PASS** |
| BF16 GGUF | 0.0602, 8, 46 | −0.325% | 0.0528 (0.0753) | 3 (12) | 878 / 108 / 36 (69) | **PASS** |
| BF16 transformers | (the BF16 GGUF's) | −0.325% | 0.0528 (0.0753) | 3 (12) | 878 / 108 / 36 (69) | **PASS** (native dump byte-identical to the BF16 GGUF's) |

## 3. Speculation: greedy equality, acceptance and decode

**Prompts and method**: P2a's ([spec.py](../m35-qwen38-27b-mtp/spec.py),
`spec-prompts.json` SHA-256 `14f1db64…3b0d2`, copied to `spark`): eight
1,024-ID corpus windows and four agentic transcripts; per cell C (1, 2, 4)
every prompt once, C released together, 128 greedy tokens with top-2 log
probabilities; aggregate decode as P2a. llmpalooza: `llmp-runtime`
`21c1bb2e…91c` (this tree before the review fixes below), production defaults
but context 16,384, four slots and F16 K/V, DFlash2 with `draft_rows = 7`
(seven drafts a block, prereg.json's depth), MTP with its defaults;
llama-server of the pinned image with `-md dflash-Qwen3.8-27B-Q4_0.gguf
--spec-type draft-dflash --spec-draft-n-max 7` (`dflash.sh llama`).

| Cell | llmpalooza plain (`p2b-nat-plain1`) | DFlash2 (`p2b-nat-spec1`) | Gain | MTP (`p2b-nat-mtp1`) | DFlash2 / MTP | llama.cpp plain (`p2b-llama-plain1`) | llama.cpp DFlash2 (`p2b-llama-spec1`) | DFlash2 against llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 11.17 | 25.92 | 2.32× | 22.31 | 1.16× | 10.93 | 26.75 | −3.1% |
| C2 | 20.08 | 38.84 | 1.93× | 38.27 | 1.01× | 14.90 | 32.51 | +19.5% |
| C4 | 36.52 | 57.44 | 1.57× | 51.53 | 1.11× | 29.34 | 53.84 | +6.7% |

**Acceptance per depth** (the share of verifies whose first d drafts were
kept; llmpalooza's from the draft-calibration log over its seven-draft
verifies, llama.cpp's from `/metrics`):

| Cell | Engine | Verifies | Depth 1 / 2 / 3 / 4 / 5 / 6 / 7 | Accepted a verify |
| --- | --- | ---: | --- | ---: |
| C1 | llmpalooza | 498 | 0.709 / 0.460 / 0.302 / 0.204 / 0.150 / 0.112 / 0.079 | 1.99 |
| C1 | llama.cpp | 472 | 0.712 / 0.500 / 0.356 / 0.239 / 0.161 / 0.110 / 0.087 | 2.17 |
| C2 | llmpalooza | 499 | 0.717 / 0.442 / 0.306 / 0.213 / 0.140 / 0.112 / 0.084 | 1.99 |
| C2 | llama.cpp | 484 | 0.723 / 0.475 / 0.320 / 0.223 / 0.151 / 0.114 / 0.076 | 2.08 |
| C4 | llmpalooza | 501 | 0.715 / 0.439 / 0.307 / 0.211 / 0.138 / 0.112 / 0.084 | 1.98 |
| C4 | llama.cpp | 462 | 0.712 / 0.513 / 0.353 / 0.245 / 0.165 / 0.130 / 0.110 | 2.23 |

Depth 1 agrees; depths 2–4 run 3–5 points below llama.cpp's. The engines
generate different texts from these prompts (llmpalooza's and llama.cpp's
speculative outputs are equal on 3 of 12 requests per cell, parting at near
ties from token 0 to 116), so the two columns measure different
continuations; teacher-forced on the same IDs the two drafters' walks accept
the corpus tokens equally (mean accepted prefix 1.214 against 1.213 short,
1.041 against 1.024 depth). The gap is the content, not the serving engine
(the review's split of the C1 logs by request): the three requests whose
texts are equal across the engines have identical per-request acceptance
counts on both (80/328, 94/222 and 100/184 accepted of judged, across 22–47
verifies each), which a serving fault in the drafter's context (its ring
after a verify, the snapshot rollback, the injected window) would not
leave; the gap lives in the requests whose texts differ (the worst native
request 59/455, llama.cpp's worst 70/386).

**Greedy equality** (`spec.py compare`, prereg.json's 0.5-nat rule; every
request against the same prompt's plain C1 tokens of the same binary):

| Comparison | Equal | Near ties (largest plain margin) | Failures |
| --- | ---: | --- | ---: |
| llmpalooza DFlash2 (36) | 17 | 19 (0.134 nats) | 0 |
| llmpalooza MTP (36) | 17 | 19 | 0 |
| llmpalooza plain C1/C2/C4 against plain C1 (control) | 20 | 16 | 0 |
| llama.cpp DFlash2 against its plain C1 | 14 | 22 | 0 |
| llama.cpp plain against its plain C1 (control) | 28 | 8 | 0 |

**Adoption, re-run on the merged tree** (review S3; main at `82f00eb5`
with F3's prefill-chunk resolution, F2q and F5): the first runs above were
one sample per cell on a pre-merge binary, and C2's 1.01× was within any
plausible noise. [prereg-rerun.json](prereg-rerun.json) (SHA-256
`087e435e…f37e0`, printed first by every governed job with
`prereg.json`'s `788fa921…cc31` and the runtime's) fixed the statistic
(median of three runs), the noise band (per cell the larger drafter's
(max − min) / median) and the verdict before the runs. Six `spark-job
--gpu` jobs on `spark`, one `llmp-runtime` (`ebe23111…2049d`, the final
tree's code), the same prompts and settings as `p2b-nat-spec1` / `-mtp1`;
the queue ran them D, M, M, D, M, D (`p2b-rr-dflash2`, `-mtp1`, `-mtp3`,
`-dflash3`, `-mtp2`, `-dflash1`), not strictly alternated as pre-registered:

| Cell | DFlash2 runs (tok/s) | MTP runs (tok/s) | DFlash2 / MTP (medians) | Noise band | Verdict |
| --- | --- | --- | ---: | ---: | --- |
| C1 | 25.93 / 26.10 / 26.04 → **26.04** | 22.50 / 22.42 / 22.14 → **22.42** | 1.162 | 1.6% | ≥ 1.05: holds |
| C2 | 38.67 / 39.02 / 39.06 → **39.02** | 39.18 / 38.77 / 38.73 → **38.77** | 1.006 | 1.2% | parity (not slower) |
| C4 | 57.34 / 57.28 / 57.97 → **57.34** | 51.25 / 51.79 / 52.31 → **51.79** | 1.107 | 2.0% | faster |

(runs listed in execution order.) The rule holds, and the greedy and
draft-logit gates pass: DFlash2 is the pair's default drafter within the
approved envelope, then 16K context and four slots, widened by section 5
to 262,144 and twelve. Nothing in the code selects a default drafter:
"default" is the recommended `drafter` for a configuration inside that
envelope. An anchor-row block drafter now defaults to its trained block
(`model_settings.cc`: seven drafts here, the depth these runs set
explicitly), and the pair is published as `qwen38-27b+dflash2`.

## 4. Regression tests

- `ComponentsTest.Dflash2OptionsMatchTheirReferencesOnTheCpuExecutor` (CPU,
  `tests/unit/components_test.cc`) and the GPU catalog test
  (`ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu`)
  run the new catalog cases (`tests/unit/component_catalog_cases.h`: an
  injected, conv-wrapped `attention.dense` over a 32-cell ring with random
  context; a conv-wrapped `ffn.glu`; a greedy selector head over an anchor
  and three mask rows; since the review, each also over two joined blocks,
  whose conv taps and selector walk must start at each block's own first
  row, and the selector's walk tokens compared with the reference's at F32
  weights, where before only its logits were) against the components'
  scalar references. `ComponentsQwen38Test.ATargetsStepInjectsItsDflash2DraftersRing`
  (CPU) runs a target step of a tiny synthesized qwen35 + dflash2 pair over
  two owners (one of more rows than the ring keeps) and checks every
  injected ring cell (the `Inject` fragment's K norm, NEOX rotation, cells
  and kept-rows join) against the same arithmetic over the features the step
  fed `fc`. These are same-author references (unit tests of the IR, not
  qualification).
- `Qwen38DenseGgufModelsTest.TheDflash2DrafterImportsOntoItsTarget`
  (models, `tests/unit/import_mlx_normalize_test.cc`): the import above,
  its composed stage and taps, `ValidateSpec`, refusals (a causal block,
  two rotation sections, a layer without the window, no window), and
  another window (1,024) importing with its own ring (1,280 cells).
  `DrafterPipelineTest.ArchivedDFlash2AndLiLiCorrCheckpointsAreRefused`
  (models): every archived DFlash2 transformers checkpoint bounds under
  `--component dflash2`, is refused without a target, and on the Qwen3.8-27B
  target only z-lab's composes into a valid spec (GLM-5.3-Flash's and
  Ripple-65B's are refused).
- `Qwen38Dflash2GoldenGpu.DraftLogitsAndWalksMatchLlamaCppsWithinItsOwnVariance`
  (gpu, models, `tests/unit/qwen38_dflash2_golden_gpu_test.cc`): the
  published pair (`v1-ids.json` `qwen38-27b+dflash2`) teacher-forced on the
  device against [golden/dflash2_logits.json](golden/dflash2_logits.json):
  llama.cpp's draft-dflash scores of anchors 1..64 over F1's first 72 IDs
  (448 mask rows, top 10, and the 64 walks with their candidates and
  realized scores), generated by `tools/reference/qwen38_dflash2_golden.sh`
  in the registered image (`p2b-golden1`, [provenance](golden/provenance.json)).
  [golden/bounds.json](golden/bounds.json) was written from the reference's
  own variance over the same rows before the golden or the test ran (mean
  |ΔNLL| ≤ 0.190, hard ≤ 14, hard walk partings ≤ 15). On spark (`p2b-gpu2` before the review; rerun on the merged final tree by `p2b-mgpu3`): mean |ΔNLL| 0.140, 6 hard, 19 near ties; walks 40 equal, 17 near-tie and 7 hard partings: passing. **Shown to fail** (review S4, job `p2b-s4-gpu` on spark, a scratch edit on the Spark copy only, then reverted and rebuilt by `p2b-mbuild3`): with conv.dynamic's two sides swapped in the device emitter (`dynamic_conv.cc`, side s reading side 1 − s's coefficients and base kernel) the test fails on all three bounds: mean |ΔNLL| 8.767 (≤ 0.190), 445 hard (≤ 14), 64 hard walk partings (≤ 15).

## 5. Long context and concurrency (owner's extension, 2026-11-05)

Pre-registered before any run in [prereg-long.json](prereg-long.json)
(`e845cefe…`), with the 262K phase added by
[prereg-long262k.json](prereg-long262k.json) (`47bc5d29…`) once the owner
allowed jobs over 600 s (main `07677f1d`), and its quality re-gate
[prereg-long262k-v2.json](prereg-long262k-v2.json) (`06b6142e…`). Every job
printed its governing files' SHA-256 first. Q4_0 drafter, F1's corpus IDs
(`ids-all.i32`, `f54abd13…`, 207,836 real IDs; the 262K phase repeats them
past their end, as F1's long run did), `spark`, one job per depth. Raw dumps
stay on `spark` under `~/.local/share/llmp/m35-p2b/long/`.

**Draft quality at depth, teacher-forced against llama.cpp** (256 anchors
ending 9 before each phase's end, 1,792 targets; reference 512-row target
batches governing, its variance against 1,024 and 2,048 rows, jobs
`p2b-lref-*`; FA off and 64-row batches not run at depth, each beyond a
practical job at 128K+; bounds by prereg.json's derivation, written to
`bounds-long*.json` and `bounds-walk-long*.json` after the variance runs and
before each phase's native run, `p2b-lnat2-*`):

| Phase (IDs) | Reference spread: hard / mean \|ΔNLL\| / \|PPL\| / walk hard | Native PPL change | Mean \|ΔNLL\| (bound) | Hard (bound) | Walks equal / near / hard (bound) | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| long32k (32,768) | 5, 4 / 0.122, 0.117 / 0.18%, 0.30% / 18, 18 | −0.10% | 0.120 (≤ 0.153) | 2 (≤ 8) | 168 / 77 / 11 (≤ 27) | **PASS** |
| long128k (131,072) | 6, 4 / 0.112, 0.113 / 0.47%, 0.55% / 23, 24 | −1.38% | 0.123 (≤ 0.142) | 4 (≤ 9) | 181 / 51 / 24 (≤ 36) | **PASS** |
| long192k (196,608) | 12, 15 / 0.151, 0.139 / 1.27%, 0.71% / 20, 18 | +0.02% | 0.150 (≤ 0.189) | 15 (≤ 23) | 167 / 59 / 30 (≤ 30) | **PASS** (walks at the bound) |
| long262k (261,888), v1 | 32, 43 / 0.154, 0.159 / 0.06%, 0.50% / 20, 32 | +0.04% | 0.2014 (≤ 0.200) | **88 (≤ 65)** | 170 / 48 / 38 (≤ 48) | **FAIL** |

These runs also exercise the injected ring's rotary positions, its cells
(position mod 2,304) and its masks at positions to 261,879 against
llama.cpp, which no golden test covers at large positions.

**The 262K quality re-gate (v2).** v1 failed on agreement counts with
llama.cpp (hard mismatches, mean \|ΔNLL\|), which grow when the
distributions are this sharp: the repeated text makes depth-1 PPL about
1.05. Under AGENTS.md rule 11, v2 re-gated on quality against the true
tokens: PPL overall and at each depth, and the walks' mean accepted prefix
against the true IDs, each within max(floor, 1.25 × llama.cpp's worst
geometry change), with floors 2% and 0.05 tokens. It ran on a fresh window
(anchors 261,368..261,623 of the same IDs; references `p2b-v2ref*`,
bounds [quality-long262kb.json](quality-long262kb.json) `495f3572…`,
native `p2b-v2nat`). It is a post-hoc re-registration, so it is recorded as an
accepted exception in the M3.5 record.

| Check (v2, long262kb) | Reference worst | Bound | Native | Verdict |
| --- | ---: | ---: | ---: | --- |
| PPL, all depths | 0.73% | 2.0% | **−4.41%** | fail |
| PPL depth 1 / 2 / 3 / 4 | 0.64 / 7.80 / 2.52 / 2.88% | 2.0 / 9.75 / 3.15 / 3.60% | +0.06 / −8.13 / **−8.63** / −1.98% | 3 fails |
| PPL depth 5 / 6 / 7 | 1.72 / 3.97 / 1.28% | 2.15 / 4.96 / 2.0% | **−3.67** / −2.36 / **−5.82%** | 5, 7 fail |
| Walk accepted prefix (against the true IDs) | 0.051 | 0.063 | +0.047 (3.109 against 3.063) | pass |

The re-gate **fails**. The rule is symmetric, but the native drafter's
perplexity of the true tokens is *lower* than llama.cpp's (−4.4%), at
depths 3, 5 and 7, beyond llama.cpp's own spread. Its walks accept the
true tokens slightly more often, inside the bound. Which engine is nearer
the exact model at 262K cannot be told without a higher-precision truth:
an F32-KV or F32-accumulation dump at 262K needs a dumper with KV-type
options rebuilt in the image and about 32 GB more KV, and was not run.
Read post hoc under v2's metrics, v1's window fails only at depth 5
(+2.34% against 2.0%), with its accepted prefix 3.270 against 3.281. The
approval therefore stopped at 196,608 after v2, until v4 below.

**Native is better at every depth.** Per depth, the NLL of the true tokens
(nats; long262kb) puts native below every llama.cpp arm at depths 2–7 and
overall, and inside their spread at depth 1. No depth is worse:

| Depth | Native | ref512 | ref1024 | ref2048 | Arms' spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 3.1458 | 3.1909 | 3.1835 | 3.1874 | 0.0073 |
| 1 | 0.0944 | 0.0937 | 0.1001 | 0.0927 | 0.0075 |
| 2 | 0.8904 | 0.9752 | 0.9357 | 0.8940 | 0.0812 |
| 3 | 2.4490 | 2.5392 | 2.5200 | 2.5137 | 0.0255 |
| 4 | 3.8095 | 3.8294 | 3.8408 | 3.8579 | 0.0284 |
| 5 | 4.5370 | 4.5744 | 4.5805 | 4.5914 | 0.0171 |
| 6 | 5.0053 | 5.0292 | 5.0257 | 5.0681 | 0.0423 |
| 7 | 5.2350 | 5.2950 | 5.2820 | 5.2941 | 0.0129 |

**A higher-precision truth.** One-sided quality against a truth: native no
worse than the truth by more than the arms' spread at each depth.

- **v3 ([prereg-long262k-v3.json](prereg-long262k-v3.json)): not run.**
  The truth was llama.cpp with an F32 K/V cache (`dflash_logits
  --cache-type f32`, bin3 `adfbe18e…`). It turned out byte-identical to the
  F16 arm at 262K (`p2b-v3-truth`) and at 32K (`p2b-v3-probe`). llama.cpp
  kept flash attention on, and its CUDA path casts F32 K/V to F16, so the F32
  cache changed no arithmetic. Its rule "passed" only by restating v2's
  data, so its premise failed and it counts as not run, not as a pass.
- **32K probe with flash attention off** (`p2b-v3-probe-faoff`,
  ungoverned): F32 K/V attention without FA differs from the F16 arms.
  Higher precision moves llama.cpp *below* its own F16 arms: overall NLL
  5.28141 against 5.29065 / 5.29243 / 5.28765 (512 / 1,024 / 2,048 rows).
  Native sits inside the F16 arms at 32K (5.28964). The probe took 78 s
  against the F16 run's 73 s; its target compute buffer is 1,693 MiB at
  33,024 cells.
- **v4 ([prereg-long262k-v4.json](prereg-long262k-v4.json), `b834e2e5…`):
  PASS.** The truth is F32 K/V with flash attention off at 262K
  (`p2b-v4-truth`, 53 min; the log shows `flash_attn = disabled`, 32 GiB of
  F32 K/V and a 12.9 GiB compute buffer). It differs from the F16 arm. Rule:
  native's NLL is no worse than the truth's by more than the arms' spread,
  at every depth and overall.

| Depth | Truth (F32, no FA) | Native | Native − truth (bound) | ref512 − truth |
| --- | ---: | ---: | ---: | ---: |
| all | 3.1754 | 3.1458 | −0.0296 (≤ 0.0074) | +0.0155 |
| 1 | 0.0884 | 0.0944 | +0.0060 (≤ 0.0075) | +0.0053 |
| 2 | 0.9329 | 0.8904 | −0.0426 (≤ 0.0813) | +0.0423 |
| 3 | 2.4809 | 2.4490 | −0.0319 (≤ 0.0255) | +0.0583 |
| 4 | 3.8361 | 3.8095 | −0.0266 (≤ 0.0285) | −0.0066 |
| 5 | 4.5774 | 4.5370 | −0.0404 (≤ 0.0171) | −0.0030 |
| 6 | 5.0262 | 5.0053 | −0.0209 (≤ 0.0424) | +0.0030 |
| 7 | 5.2860 | 5.2350 | −0.0510 (≤ 0.0130) | +0.0089 |

  **The degradation question.** Under the higher-precision truth,
  llama.cpp's default F16 arm moves toward native at depths 1–3 (ref512 is
  0.005 / 0.042 / 0.058 nats above the truth there, 0.016 overall). At
  depths 4–7 it is within ±0.009 of the truth. Part of v2's gap is
  therefore llama.cpp's F16 attention at 262K, concentrated in the shallow
  rows. Native stays below even the truth (−0.030 overall), within the rule
  at depth 1 and better at every other depth. That is not a quality
  failure; its cause, for example native's own attention accumulation, is
  not investigated. **The approval widens to 262,144** (v4's rule).

**Decode and acceptance against MTP at depth** (C1, one slot, context D,
the first D − 1,024 corpus IDs as the prompt, 512 generated tokens; three
runs a drafter, submitted one at a time D, M, D, M, D, M; runtime
`ebe23111…` for every run, the tree before J1b/J1c/K1 merged; jobs
`p2b-ls-*`):

| Context | DFlash2 runs → median (tok/s) | MTP runs → median (tok/s) | DFlash2 / MTP | Noise band | Default by the rule | DFlash2 acceptance d1..d7 | MTP acceptance d1..d3 |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| 32,768 | 22.82 / 22.83 / 22.45 → **22.82** | 20.66 / 20.74 / 20.98 → **20.74** | 1.100 | 1.7% | DFlash2 | .718 .425 .267 .194 .112 .067 .039 | .751 .527 .443 |
| 131,072 | 17.36 / 17.21 / 17.71 → **17.36** | 16.35 / 15.26 / 16.35 → **16.35** | 1.062 | 6.7% | DFlash2 | .701 .402 .254 .130 .062 .047 .036 | .681 .500 .374 |
| 196,608 | 17.83 / 18.02 / 18.13 → **18.02** | 16.21 / 16.13 / 17.03 → **16.21** | 1.112 | 5.5% | DFlash2 | .768 .548 .333 .173 .120 .060 .042 | .859 .659 .517 |
| 262,144 | 22.87 / 22.72 / 21.64 → **22.72** | 19.47 / 19.86 / 19.73 → **19.73** | 1.152 | 5.4% | (faster, but not approved: quality fails) | .967 .836 .607 .410 .198 .107 .058 | 1.000 .993 .932 |

Acceptance does not fall steadily as the 2,048-position window covers less
of the context. DFlash2's depth-2 rate is 0.46 at about 1K (section 3),
0.425 at 32K, 0.402 at 128K and 0.548 at 192K. Each depth is one prompt,
whose content dominates: the 262K prompt repeats the corpus, and both
drafters accept nearly everything there. MTP accepts more per verify at
every depth, but DFlash2's block of seven makes more tokens a verify.

**Concurrency** (C8 and C12 at a 16,384 context, twelve slots, twelve
8,192-ID corpus windows, 128 tokens; jobs `p2b-lc-*`; one plain run
`p2b-lc-plain` for greedy equality):

| Cell | DFlash2 runs → median | MTP runs → median | DFlash2 / MTP | Noise band | Default | Greedy equality (prereg.json's rule) |
| --- | --- | --- | ---: | ---: | --- | --- |
| C8 | 63.47 / 63.54 / 63.10 → **63.47** | 50.33 / 51.40 / 50.88 → **50.88** | 1.247 | 2.1% | DFlash2 | every run of both drafters passes |
| C12 | 73.04 / 70.62 / 72.05 → **72.05** | 50.19 / 49.84 / 49.64 → **49.84** | 1.446 | 3.4% | DFlash2 | (C8 and C12 together: 28 requests a run; DFlash2 2 equal, 26 near ties; MTP 5 / 23; no failures) |

Acceptance at C8 / C12: DFlash2 0.658 / 0.657 at depth 1 (772 / 583
verifies), MTP 0.725 / 0.727 (857 / 640).

**Decision** (prereg-long.json's rules, with v4 for 262K):

- **Approval.** `max_context` is 262,144. 32K, 128K and 192K pass the
  agreement gate; 262K passes v4's one-sided quality rule against the
  higher-precision truth after v1 and v2 failed. `max_slots` is 12: greedy
  equality holds at C8 and C12 in every run (`approvals.cc`).
- **Default drafter.** DFlash2 is the default at every measured point
  inside the approval: C1 at 32K, 128K, 192K and 262K, where it is
  ≥ 1.05× MTP; and C8 and C12 at 16K, where it is not slower beyond noise.
  There is no crossover inside the trained context: MTP is the default at no
  measured point.
- **Unmeasured combinations.** Long context with more than one slot (for
  example 192K at C8) was not run, and no claim covers it.

## Binaries and runs

| Run | Binary (SHA-256) | Final tree? |
| --- | --- | --- |
| `p2b-nat-short2`, `p2b-nat-depth1`, `p2b-nat-quants1` (draft logits) | `llmp_dflash_teacher_forced` `c8d36906…bcc` | no: later edits are the review fixes below (a BF16 norm conversion in `embedding.inject`, the injected-cells check by value, the default depth, the approval); none changes a GGUF drafter's arithmetic, and the golden test reran on the final tree |
| `p2b-nat-hf2` (draft logits, transformers) | the final tree's harness | yes |
| `p2b-nat-plain1`, `p2b-nat-spec1`, `p2b-nat-mtp1`, `p2b-nat-smoke1` | `llmp-runtime` `21c1bb2e…91c` | no (as above; the runs set `draft_rows` explicitly, so the new default changes nothing they ran) |
| `p2b-rr-dflash1..3`, `p2b-rr-mtp1..3` (S3 re-run, adoption) | `llmp-runtime` `ebe23111…2049d` (merged tree, main `82f00eb5`) | yes for code (later edits: one test's expectation and docs) |
| `p2b-lref-*`, `p2b-v2ref*` (long references) | `dflash_logits` `59dc9fd4…1024` in the pinned image | — |
| `p2b-v3-*`, `p2b-v4-truth` (higher-precision truth) | `dflash_logits` bin3 `adfbe18e…` (source with `--cache-type`; defaults unchanged) in the pinned image | — |
| `p2b-lnat2-*`, `p2b-v2nat` (long native) | `llmp_dflash_teacher_forced` `ec1a02de…` rebuilt after the setup-shape fix (with J1b's inert code synced) | no: the tree before J1c/K1 merged |
| `p2b-ls-*`, `p2b-lc-*` (long and concurrency speed) | `llmp-runtime` `ebe23111…2049d` (all 31 runs, printed first) | no: the tree before J1b/J1c/K1 merged (the final tree's golden and model tests pass; speed not re-measured) |
| `p2b-s4-gpu` (broken variant) | the golden test built from a scratch edit of the Spark copy | no, by design; reverted, rebuilt (`p2b-mbuild3`) |
| `p2b-ref-*`, `p2b-llama-*`, `p2b-golden1` | `dflash_logits` `59dc9fd4…1024` (source `6095c7cb…f9f8f9a`); the pinned image | — |

## Files

- [`tools/reference/dflash_logits.cc`](../../../tools/reference/dflash_logits.cc): llama.cpp's
  teacher-forced DFlash2 scores and walks (the reference dumper);
  [`tools/reference/qwen38_dflash2_golden.{py,sh}`](../../../tools/reference/qwen38_dflash2_golden.py):
  the golden generator.
- [`tests/support/dflash_teacher_forced.h`](../../../tests/support/dflash_teacher_forced.h),
  [`benchmarks/dflash_teacher_forced.cc`](../../../benchmarks/dflash_teacher_forced.cc): the native
  teacher-forced run (the harness and the golden test).
- [dflash.sh](dflash.sh) (compile, IDs, reference, native, llama-server,
  compare) and [dflash.py](dflash.py) (dump wrapping, walk comparison, per
  depth); P2a's [spec.py](../m35-qwen38-27b-mtp/spec.py) for the
  speculative runs and the greedy comparison.
- [prereg.json](prereg.json), [prereg-rerun.json](prereg-rerun.json),
  [prereg-long.json](prereg-long.json), [prereg-long262k.json](prereg-long262k.json),
  [prereg-long262k-v2.json](prereg-long262k-v2.json), the bounds, quality and
  measure files, [golden/](golden/). `dflash.sh ids-long` / `ids-long262k`
  and `dflash.py long-prompts` / `quality` make the long phases' IDs,
  prompts and quality reports.
- Raw dumps, run JSON and logs stay on `spark` under
  `~/.local/share/llmp/m35-p2b/` (not in the repository).

## Not done

- **vLLM** was not run. The registered vLLM image lists `DFlash2DraftModel`,
  but no transformers BF16 Qwen3.8-27B target is archived (only
  `Qwen/Qwen3.8-27B-FP8`), and teacher-forced draft logits need the same
  target features on both sides. The transformers checkpoint is gated
  against llama.cpp's BF16 GGUF, which holds its weights (its native dump
  is byte-identical to the BF16 GGUF's); upstream's `qwen3_dflash2.py` was
  read, not executed.
- **Not measured:** Q8_0 and BF16 at 8K and in serving; long context
  with more than one slot; a higher-precision truth at 262K (section 5);
  sampled speculation.
- **Sampled speculation diverges from vLLM's** (a known divergence, not
  measured): llmpalooza drafts the greedy walk as point masses at any
  temperature (llama.cpp's DFlash2 behaviour; `Llm::Keep` verifies with
  empty draft logits, the q = δ rule, so the output distribution is exact).
  vLLM at T > 0 samples the walk (Gumbel over the realized scores,
  `_selector_walk_kernel` with `SAMPLE_PROBABILISTIC`) and verifies against
  those realized-score distributions (`_cache_draft_logits_kernel`), so at
  T > 0 llmpalooza's acceptance, and with it its speedup, is expected to be
  below vLLM's.
- The Q8_0, BF16 and transformers artifacts are imported but not approved
  or published as pairs.
