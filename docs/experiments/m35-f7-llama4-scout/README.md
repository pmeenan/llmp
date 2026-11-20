<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llama 4 Scout 17B-16E text decoder (M3.5 slice F7a, 2026-11-15)

Text decoder only (the vision tower is a follow-up, P3b-2). The slice found the spike-45 mapping
(`Llama4Mapping`, `src/spec/mappings/frontier.cc`) already imports and runs the GGUF with no new
component: chunked attention (window 8,192, `chunked_attention`), NoPE full-attention layers with
temperature tuning (`attn_temp_tuning`, floor 8,192, scale 0.1), unweighted QK L2 norm on the RoPE
layers, llama3 RoPE factors from `rope_freqs`, top-1 sigmoid routing with `scale_expert_input` and the
shared expert. Changes: the mapping classifies the HF text config's remaining keys (`hidden_act`
required `silu`; training, router-loss and provenance keys) and ignores ModelOpt's activation scales
and FP8 KV scales (`kLlama4HfIgnored`; this takes effect only once the NVFP4 import of section 4 lands;
`spec_test`'s Llama 4 case covers these lines). Section 3b's chunk-aware reads and decode-kernel rule
close the depth gap.

## Verdicts

| Format | Import | Quality vs llama.cpp (same file) | Speed vs llama.cpp | Status |
| --- | --- | --- | --- | --- |
| `UD-Q4_K_XL` GGUF (two shards, 62.0 GB) | yes (`19142c8e...`) | **passes** all ten comparisons within bounds from llama.cpp's own spread (sections 2 and 3b) | 8K/32K prefill +40%/+27%, decode +14%/+11%, C1-C12 within 3% or faster (section 3b) | **served** (text) |
| NVFP4 (`nvidia/...-NVFP4`) | refused (see section 4) | not run | not run | follow-up F7b |

## 1. Inputs and pre-registration

[prereg.json](prereg.json) (written before any reference run). Checkpoint
`unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f/UD-Q4_K_XL` (shard 1 sha256 `bc2e19af...`, shard 2
`8cecd4c4...`), llama.cpp v0.6.0 (`llmp-llamacpp-reference:20261103`), corpus IDs from the GGUF tokenizer
(`ids1` 40,000 IDs, SHA-256 `e6399f2d...`); phases short (1,023 targets) and depth (9,215 targets, past the
8,192 chunk). [bounds-short.json](bounds-short.json) and [bounds-depth.json](bounds-depth.json) come from
llama.cpp's five geometries (8/64/512/2048-row batches with flash attention, 512 without) by the F16 rule,
before the native run: short hard <= 36, mean |dNLL| <= 0.136, |PPL| <= 2.10%; depth hard <= 93, mean
<= 0.097, |PPL| <= 2.0%. llama.cpp's own worst pair: short 12 hard, 0.109, 1.05%; depth 31 hard, 0.078, 0.75%.
Scripts: [env.sh](env.sh), [gate.sh](gate.sh), [dropcache.py](dropcache.py) (F1's Q-gate scripts underneath).

## 2. Quality (jobs `f7-ref`, `f7-nat` on spark-b)

Native (512-row chunks, F16 K/V, one slot, runtime built from this tree) against each reference geometry
(PPL change % / mean |dNLL| / hard / near-tie):

| phase | vs 512 | vs b8 | vs b64 | vs b2048 | vs FA off |
| --- | --- | --- | --- | --- | --- |
| short | -0.74 / 0.082 / 7 / 35 | -0.61 / 0.068 / 4 / 30 | +0.30 / 0.081 / 2 / 27 | -0.31 / 0.081 / 6 / 31 | -0.25 / 0.088 / 6 / 36 |
| depth | -0.68 / 0.068 / 21 / 365 | -0.35 / 0.048 / 10 / 261 | -0.01 / 0.066 / 13 / 327 | +0.07 / 0.065 / 19 / 322 | -0.07 / 0.068 / 17 / 343 |

All ten pass; native sits inside llama.cpp's own geometry spread.

## 3. Speed and batching (jobs `f7-speed`, exclusive on spark-b, engines alternated, page cache dropped per arm)

Native `speed` (8,192-token prompts, F16 K/V, 3 repeats per arm, two arms each):

| | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 971-1,012 | 692-713 | **+40%** |
| 8K decode tok/s (slope, 512 tokens) | 12.2-12.7 | 17.6-17.7 | **-28%: fail** |

Batch (1,024-ID prompts, 128 tokens, aggregate decode tok/s, two runs each):

| cell | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| C1 | 20.5 / 20.7 | 20.1 / 20.1 | +2% |
| C2 | 27.4 / 27.6 | 27.6 / 27.5 | -0.5% |
| C4 | 37.9 / 38.6 | 39.8 / 40.3 | -5% |
| C8 | 39.0 / 39.1 | 40.6 / 40.8 | -4% |
| C12 | 39.1 / 39.1 | 40.1 / 40.0 | -2% |

Decode at 1K matches, so the 8K gap is depth-dependent attention cost (+30 ms a token for native against
+7 ms for llama.cpp), not the MoE or dense products. Chunked layers read all 8,192 ring cells at depth
though only the live chunk's prefix matters; their mask is a host input (`lower.cc`, `p.chunked`). Not yet
profiled (open, section 5).

Greedy rule at C4+: request 2 parts from its solo at step 105 with solo margin 1.62 nats (requests 0 and 1
part at near-ties). llama.cpp's C4 all pass its rule, but it also parts from solo at C2 (near-tie) and once
at C12. Top-1 routing amplifies arithmetic noise (an expert flip); the check below shows it is not a leak.

Contamination check (F5's `contamination.py`, 4 slots, job `f7-contam`): four prompts in two slot orders have
identical 128 greedy tokens each, one prompt four times gives four identical rows, and each prompt's
teacher-forced NLL alone against batched is bit-identical (mean |dNLL| 0). There is no cross-request leak;
the C4 parting is decode arithmetic that differs with batch size, amplified by top-1 routing.

**Accepted exception (orchestrator, 2026-11-20):** the C4 greedy parting is a tie-break, not a quality failure: rows identical, contamination dNLL 0, all quality cells in bounds.

## 3b. Decode at depth: chunk-aware reads and the vector decode rule

**Counters first** (job `f7-diag1`, spark-b, exclusive, one repeat per depth, decode slope over 512
tokens, the build of section 3):

| depth | native tok/s (ms a token) | llama.cpp tok/s (ms a token) |
| ---: | ---: | ---: |
| 1,024 | 20.49 (48.8) | 19.91 (50.2) |
| 6,144 | 18.51 (54.0) | 18.11 (55.2) |
| 8,192 | 12.74 (78.5) | 17.65 (56.7) |
| 14,336 | 9.75 (102.6) | 17.21 (58.1) |

Native matches llama.cpp through 6,144 positions and then falls off a cliff: from 6,144 to 8,192 it
adds 24.5 ms a token for about a quarter more cells read, where 1,024 to 6,144 added 5.2 ms for six
times more. Byte counts alone do not explain that, so two causes were found:

1. **The chunked layers read the whole ring.** 36 of the 48 layers see only their own 8,192-position
   chunk. Their ring had 8,704 cells (window + max rows), and a step read all of them once positions
   passed it, although at depth 8,192 + j the live chunk is j + 1 cells. The ring cannot keep the live
   chunk contiguous, because chunk c starts at cell c * 8192 mod 8704. llama.cpp prunes cells that
   leave the window and refills the lowest free ones, so its flash attention stops at the live prefix.
2. **The kernel choice past 8,192 cells** (`PrefersVectorDecode128`, `src/kernels/ggml/capabilities.cc`).
   This follows upstream: above a GQA ratio of 4, at 8,192 cells or more, the tensor-core kernel replaces
   the vector kernel. Upstream then groups 8 query heads to a tile. Our grouped tile forms only at ratios
   that are multiples of 8, so Scout's ratio of 5 (40 over 8) got the group-one tile, which reads each cell
   once per query head inside a 16-wide tile. This fits the jump between 6,144 and 8,192, which hits every
   layer, the global ones included. The two fixes were measured together, not one at a time.

**The fix, in shared components (D-107):**

- A chunked ring (`StateTensorContract::chunked`, set by `attention.dense` for `chunked_attention`) holds
  two chunks: pad(min(context, max(2W, W + max_rows))) cells. Position p is in cell p mod cells, so chunk c
  is contiguous from cell (c mod 2) * W.
- A segment whose rows stay within one chunk past the first reads only that chunk, from its first cell
  through its end at the step's read alignment (`model::ChunkReadOf`; `StepContext::ReadCells` and
  `ReadFirst`; the KV view's offset; the held positions and the host mask from that cell).
- These cases read the step's read cells, as before: chunk 0, rows that cross a chunk boundary, and a
  ring of more than two chunks.
- Plans are keyed by the chunk read (an `attention.dense` shape parameter with exact change points).
- D-092's exact verify treats the chunk read as a read class (`model::ChunkReadClass`), so a verify row
  reads what its one-row decode reads.
- Memory: the chunked rings grow from 8,704 to 16,384 cells at contexts of 16,384 or more. That is about
  1.05 GiB more conversation state per slot at full depth for Scout (36 layers, 8 KV heads of 128, F16).
- The vector kernel stays preferred past 8,192 cells wherever the grouped tile cannot form (a ratio above 4
  that is no multiple of 8). Of the served families only Scout has such a ratio.

Families without chunked attention get the same plans as before. For them the chunk is 0, the view offset
0, the input names unchanged and no shape-parameter word is added. Tests: `state_contract_test`'s
`AChunkedRingHoldsTwoChunksAndReadsOnlyItsSegmentsChunk`, `components_test`'s
`ChunkedAttentionReadsOnlyItsChunk` (two owners at different depths over a wrapped ring of random state
against the component's scalar reference, plus every read's first cell and count, and the plan-key fact's
change points), and `ggml_lower_test`'s D128 choice cases.

**Quality on the final tree** (job `f7n-q2`, spark-b, functional; the bounds of section 2). The short phase
is byte-for-byte section 2's: its prompts stay in chunk 0. The depth phase reads chunk 1 from cell 8,192:

| phase | vs 512 | vs b8 | vs b64 | vs b2048 | vs FA off |
| --- | --- | --- | --- | --- | --- |
| short | -0.74 / 0.082 / 7 / 35 | -0.61 / 0.068 / 4 / 30 | +0.30 / 0.081 / 2 / 27 | -0.31 / 0.081 / 6 / 31 | -0.25 / 0.088 / 6 / 36 |
| depth | -0.65 / 0.068 / 20 / 361 | -0.32 / 0.048 / 9 / 261 | +0.01 / 0.066 / 13 / 325 | +0.09 / 0.065 / 19 / 320 | -0.05 / 0.068 / 16 / 345 |

All ten pass, as before.

**Speed on the final tree** (job `f7n-gate`, spark-b, exclusive, engines alternated, page cache dropped per
arm; pre-registered in [prereg.json](prereg.json) `speed_chunk_reads` before the run):

Speed (`speed`, 3 repeats an arm, arms native a, llama a, llama b, native b; decode slope over 512 tokens):

| cell | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 960-997 | 695-715 | **+40%** |
| 8K decode tok/s | 19.69-20.18 | 17.49-17.74 | **+14%** (was -28%) |
| 32K prefill tok/s | 832-847 | 657-666 | **+27%** |
| 32K decode tok/s | 17.90-18.32 | 16.13-16.27 | **+11%** |

Batch (1,024-ID prompts, 128 tokens, aggregate decode tok/s, two runs each). These steps stay in chunk 0,
so the read rule does not apply to them:

| cell | native | llama.cpp | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| C1 | 20.8 / 20.7 | 20.0 / 19.9 | +4% |
| C2 | 27.6 / 27.6 | 27.3 / 27.0 | +2% |
| C4 | 38.4 / 38.6 | 39.5 / 39.7 | -3% |
| C8 | 39.3 / 39.1 | 40.2 / 39.9 | -2% |
| C12 | 39.1 / 38.9 | 39.8 / 40.0 | -2% |

Every cell is within D-085. Native decode no longer loses speed at depth: from 8K to 32K it drops 10%,
where llama.cpp drops 8%. Each run peaked at 114 GiB of host memory: the runtime's budget fills the
memory it finds, as in section 3. The greedy parting at C4 and above is unchanged (section 3), and this
gate does not test it.

## 4. NVFP4 does not import (refused honestly)

`nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4` (ModelOpt, group 16, FP8 KV scales) stores the routed experts
as one stacked tensor per layer in **input-major** order: `experts.gate_up_proj` U8 `[16, 2560, 16384]`
(K/2 packed along dim 1, gate then up along dim 2), `..._weight_scale` F8_E4M3 `[16, 320, 16384]`,
`..._weight_scale_2` one F32 scalar for all experts, `..._input_scale`; `down_proj` `[16, 4096, 5120]`. The
importer's scale parts are named `*.weight_scale`; its stacked-expert routes read output-major rows
(`kDeinterleaveRows` for MXFP4's gate_up). Importing needs a transposing route (per-expert plane in the
workspace, column-range split into gate and up, byte transpose of codes and one-byte scales) and a
scalar-to-per-expert tensor-scale broadcast in `src/import/readers/hf_quant.cc` and `route.cc`. Until then
the import stops at "tensor has no mapping role" (`_weight_scale` names). Not done in F7a.

## 5. Open

- Decode at depth: closed in section 3b. A tensor-core tile padded to 8 heads for ratios such as 5
  (upstream's) is a possible further gain at long context; not measured.
- C4 greedy parting at margin 1.6: accepted exception (above).
- NVFP4 import and its vLLM/transformers gate (F7b); vision tower (P3b-2). The approval entry is done (APPR, 2026-11-20; section 6).

## 6. Re-gate on the approved artifact (APPR, 2026-11-20)

Sections 2 to 3b were measured on artifact `19142c8e...` (since deleted) and before FA2 and the XM kernels. The
approval entry pins artifact `9f2cbb61...` (re-imported 2026-11-20, spec `41086b25...`), so the short quality
gate and one speed cell were re-run on it with main `d9d91f90` plus the APPR diff (runtime sha256 `a356f8c1...`,
built on spark-b), bounds unchanged ([bounds-short.json](bounds-short.json), sha256 `ad1c0d52...`).

**Quality** (job `appr-quality`, spark-b, functional; llama.cpp v0.6.0 re-run in all five geometries on the
same GGUF, native 512-row chunks, one slot; the short phase stays in chunk 0). PPL change % / mean |dNLL| /
hard / near-tie, bounds 2.10% / 0.136 / 36:

| vs 512 | vs b8 | vs b64 | vs b2048 | vs FA off |
| --- | --- | --- | --- | --- |
| -0.10 / 0.089 / 3 / 39 | +0.03 / 0.059 / 4 / 28 | +0.95 / 0.087 / 6 / 38 | +0.33 / 0.077 / 3 / 34 | +0.39 / 0.102 / 11 / 35 |

All five pass. The depth phase (past the 8,192 chunk) was not re-run: quality is established to about 10K tokens
(the depth set of section 3b, on the old artifact and tree), the 32,768 envelope on speed only.

**Speed** (job `appr-speed`, spark-b, exclusive; page cache dropped per arm; arms native a, llama a, llama b,
native b; 3 repeats each, 8,192-token prompt, decode slope over 512 tokens; the C1 cell is this one-slot decode):

| cell | native (6 runs) | llama.cpp (6 runs) | native vs llama.cpp |
| --- | ---: | ---: | ---: |
| 8K prefill tok/s | 1185-1195 | 702-721 | **+66-70%** |
| 8K decode tok/s (C1) | 20.32-20.46 | 17.47-17.69 | **+15-17%** |

Both ranges are disjoint. Prefill is 25% above section 3b's 960-997, from the FA2 and XM changes. Not re-run
here: 32K, C2-C12, depth quality, contamination (sections 3b and the C4 exception stand as measured).
