<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ornith 1.5 35B-A3B Q4_K_M: the Q-gate (M3.5 slice F2, 2026-11-04)

Ornith 1.5 35B-A3B (a Qwen3.5 routed-expert hybrid: 40 layers in the `lllf`
schedule, 30 Gated DeltaNet and 10 gated full-attention, each over 256 routed
experts, 8 used, plus a gated shared expert; 248,320-token vocabulary; trained
context 262,144) served from ornith-ai's GGUF on the shared components,
against llama.cpp on the same Spark, following slice F1's
[Qwen3.8-27B report](../m35-qwen38-27b/README.md). The BF16 and ModelOpt
NVFP4 checkpoints are in section 9 (rule 11).

Everything here ran on `spark` (`spark-c4e2`, GB10, driver 580.178.04), every
model run a `spark-job --gpu` job, from the worktree `m35/f2` on `6c68560f`
plus this slice's uncommitted changes (section 1).

**Verdicts (each against its pre-registered rule):**

| Done-when item | Result |
| --- | --- |
| Teacher-forced full-vocabulary scores within the pre-registered bounds, short and depth | **Met**: 10 of 10 comparisons pass (section 3) |
| Prefill and decode within 10% of llama.cpp at 8K / 32K | **Met**: prefill +96% / +89%, decode +5.6% / +7.6% (section 4) |
| C1–C12 aggregate decode within 10% of llama-server | **Met** on the medians of six native runs: +2.8% to +11.8% (section 5) |
| Greedy rule at C1–C12 | **Not met; accepted exception (orchestrator, 2026-11-04)**: request 6 of 12 at C12 parts from its solo run at step 33, solo margin 0.871 nats against the pre-registered 0.783, in every native run; C1–C8 hold and the same-prompt-×4 and slot-permutation contamination checks are clean. Accepted as batch-shape numerics; `max_slots` stays 12 (section 5) |
| Swap rows exact | **Met**: 12 of 12 rows (section 6) |
| Long context to the model's limit | **Met**: 262,080 + 16 tokens in 147.5 s; llama.cpp 222.5 s, the same 16 tokens (section 7) |
| Chat template hash equal to transformers' | **Not met as worded; accepted with the divergence recorded (orchestrator, 2026-11-04)**: the served template is the GGUF publisher's (`f55f5293…`), equal to transformers' on 17 of 17 cases; it differs from the checkpoint's (`182e77dd…`) only in merging two leading system messages (section 8) |
| Memory within about 1.1× in shared mode | **Met**: 23.49 GiB against llama.cpp's 22.21 GiB (1.06×) (section 5b) |
| Rule 11: BF16 and NVFP4 | BF16: short gate passes (PPL −0.07%), decode +6.9% against vLLM, prefill −36%. NVFP4: imports after three importer changes; **correctness qualified on quality (F2q, section 10)**: native +2.78% PPL, mean 0.311, 90 hard against the BF16 truth, within the pre-registered bounds (151 / 0.529 / 4.77%); the agreement gate against vLLM (section 9) fails by 5–20 hard mismatches because vLLM applies W8A8; decode at parity, prefill about −37% (owed to the CP slice) |

**Merged tree.** After main moved (`3f8abf8f`), main was merged into the
worktree (uncommitted) and `f2-final-merged` re-ran on runtime
`87e5df5fd3c711bb077dfa318c673e67a39e1b4b44b41a2122694a5a437e5d21`: the
governing scores are digit for digit those of section 3 (short and depth, all
ten comparisons pass), batch run 7 gives C1 80.8, C2 110.1, C4 143.7, C8 162.6,
C12 156.8 tok/s with the same single greedy-rule break (request 6, 0.871) and
clean contamination checks, and speed 8K/32K is prefill 4,162/3,714 and decode
80.9/69.4 tok/s. The numbers in the sections below are from the earlier builds
named there.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb`, `Ornith-1.5-35B-Q4_K_M.gguf`, 21,713,463,040 bytes, SHA-256 `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f` (archive manifest; staged to `spark` with `tools/stage-model`, hashed while copying) |
| Reference | llama.cpp v0.6.0 `d81235049384534c167caea52b85a694f6103d14` (b11429), `qwen35moe` registered in its `libllama` (confirmed by symbols); the scores come from `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…f0044b`), speed and the servers from `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…` (F1's) |
| Corpus and IDs | `m3-reference-corpus.txt` (`55381941…`), the GGUF tokenizer's IDs: 207,836 corpus tokens, first ID 6164, the first 40,000 `ids.i32` SHA-256 `f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b`, the same as F1's (the vocabularies are the same 248,320 entries) |
| Prompts | `prompts-short.json` `6c6df85f…` (1,024 IDs), `prompts-depth.json` `e1fe8803…` (9,216 IDs) |
| Native | `llmp-runtime` is named for every measurement below. `c337d6bc…` is the build before the approval row (the first scores, speed 1, batch 1–4); `01b7c149…` has the approval row (the governing scores, swap, long context, memory, batch 5–6, speed 2); the BF16 gate and everything after it ran on `dc5ea289…`, which adds `qwen35.cc`'s ignored `input_scale` patterns (no GGUF tensor is named like one) |

## 1. What changed

**Import: one mapping, three small mechanisms.**
1. The GGUF's architecture is `qwen35moe` and its keys are under
   `qwen35moe.`; the `qwen35` mapping's key prefix is `qwen35.`, so no key was
   recognized. `Qwen35MoeGgufMapping` (`src/spec/mappings/qwen35.cc`,
   registered in `src/spec/mapping.cc`) is the same tables under the GGUF's
   own architecture and key namespace, as `ClefBackboneMapping` already is;
   `qwen35moe` left the `qwen35` mapping's source-architecture list.
2. The file stores the checkpoint's MTP head as its last block: `block_count`
   is 41 and `nextn_predict_layers` 1, `blk.40` holds a full-attention block
   and the four `nextn.*` tensors (20 tensors of the 753). The trunk is the 40
   layers before it. `Mapping::trailing_layers_key` (`src/spec/mapping.h`)
   names the key counting trailing layers the stage does not hold; the stage's
   layers are the total less that count (`src/spec/mapping.cc` `MakeStage`,
   `src/import/normalize.cc` `Bound`), and the tensors under `blk.<n>` at or
   past them, up to the declared trailing count, are the source's own and left
   out (`IgnoredTensor`); a tensor of a layer beyond that count stays unmapped and
   the import is refused (review fix). The MTP head
   itself is not imported: reading it as a drafter from this file is slice
   P2d's.
3. For the NVFP4 checkpoint (section 9): the mapping ignores the FP8
   attention projections' `input_scale` tensors, and the safetensors reader
   describes ModelOpt FP8 modules (`QuantScheme::kFp8Tensor`,
   `src/import/readers/hf_quant.cc`).

Tests: `OrnithGgufModelsTest.TheTrunkIsTheLayersBeforeTheMtpBlock`
(`tests/unit/import_mlx_normalize_test.cc`: 40 layers of `attention.gdn` or
`attention.dense` over `ffn.moe` with 256 experts, 8 used; the approval's
inventory and spec digests; a trailing count of 41 or 1000 is refused; with
the count 0 the 41-layer reading is refused), `ChatTemplates.OrnithGguf…`
(section 8), `ImportQuantizationTest.PairsModelOptFp8WithOneScalarScale` (also a top-level
`quant_algo: FP8`; its refusal case was removed from `RecognizesAndRefusesMethods`,
a deliberate behavior change), `OrnithNvfp4ModelsTest.Fp8ProjectionsAreSingleBlockAndTheFoldIsPlanned`
(the archived NVFP4 header: 130 single-block `fp8_scaled` tensors, the fold planned,
the spec valid) and the injected `blk.41` case of the Ornith test.

**Import and approval.** `llmp import …/Ornith-1.5-35B-Q4_K_M.gguf` (job
`f2-import3`) published
**`4eb3be32b031e9f338aa94c8484ce8b0f30a7ae1216d05174699f16d804d1efb`**: 733
tensors in their source encodings (Q4_K, Q5_K, Q6_K, F32 — experts are
`[256, 512, 2048]` 3-D arrays), 21.7 GB. The first attempt was refused
(`f2-import1`: layer total outside the bounds, the prefix), the second
(`f2-import2`: `blk.40.attn_norm.weight` absent for the 41st layer, the
trailing count). Pinned in `src/runtime/approvals.cc`
(`ornith-1.5-35b-a3b-q4_k_m`: context 262,144, 12 slots, the Q-gate's
envelope), `tests/unit/data/v1_frozen/v1-ids.json`.
The runtime log for the model: 10,131 weight extents (21.18 GB read a load),
20.5 GiB resident while active, 4 slots by default (the GB10 knee), prefill
chunks of 4,096.

## 2. The reference's own variance, measured first

Before any native run, llama.cpp scored the same IDs at five geometries with
R0's `llamacpp_logits` ([refvar.sh](refvar.sh), [qgate.sh](qgate.sh)):
512-row batches with flash attention on (R0's default), 8-, 64- and 2,048-row
batches, and 512 with flash attention off. One geometry run twice (`rep`) is
bit-identical (`f2-refrep`), so the spread is geometry. All 20 ordered pairs
([variance.py](variance.py) `--all-pairs`, job `f2-refvar-pairs`):

| Phase | Targets | Mean \|ΔNLL\| over the 20 pairs | Hard mismatches (R0's two-way 0.5-nat rule) | Near ties | \|PPL change\| |
| --- | ---: | --- | --- | --- | ---: |
| Short | 1,023 | 0.1647–0.1827 | 29–48 | 47–66 | ≤ 2.480% |
| Depth | 9,215 | 0.2037–0.2163 | 356–415 | 521–571 | ≤ 1.581% |

This model is far more sensitive to numerics than F1's dense 27B (mean
\|ΔNLL\| 0.04, 0–1 hard mismatches): the median per-target \|ΔNLL\| between
the 512 and 8-row dumps is 0.098 and the 99th percentile 1.38. The spread is
not concentrated in a depth bin (0.165–0.235 in every 1,024-position bin for
the 512 against 8-row pair). A hypothesis, not tested here: near-ties among
the 8-of-256 routed experts drive it (no per-layer hidden-state comparison
was made).
Perplexity of the corpus under the model is 14.97 (llama.cpp, 512).

**Bounds, written from that before the first native run.**
[bounds-short.json](bounds-short.json) (SHA-256 `ffbfc46c…adeb`) and
[bounds-depth.json](bounds-depth.json) (`cc066b75…6d64`): each limit is the
reference's worst pair × 1.25, rounded up (short: 60 hard, mean 0.23, PPL
3.1%; depth: 519 hard, mean 0.27, PPL 2.0%). They govern the native run
against **every one** of the five reference dumps, so no outlier geometry
decides: all five comparisons must pass. [prereg.json](prereg.json) records
the rule and the speed, concurrency and memory rules; every governing job
printed the bounds' SHA-256 as its first step.

## 3. Correctness: teacher-forced full-vocabulary scores

Governing run: [qgate.sh](qgate.sh) `final` (job `f2-final-q`, runtime
`01b7c149…`; the earlier identical-input run `f2-q-final2` on `c337d6bc…`
gave the same numbers digit for digit, as the scores are deterministic at a
fixed geometry). Native: one slot, 512-row chunks, F16 K/V, the runtime's
literal-completion `prompt_logprobs` through R0's `openai` driver.

| Phase | Reference geometry | PPL change | Mean \|ΔNLL\| | Hard mismatches | Near ties | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Short | 512, FA on | −1.470% | 0.1861 | 39 | 42 | pass |
| Short | 8 | −1.788% | 0.1757 | 41 | 51 | pass |
| Short | 64 | +0.648% | 0.1835 | 31 | 60 | pass |
| Short | 2,048 | −0.487% | 0.1732 | 36 | 53 | pass |
| Short | FA off | +0.507% | 0.1891 | 45 | 57 | pass |
| Depth | 512, FA on | +1.037% | 0.2128 | 423 | 554 | pass |
| Depth | 8 | +0.413% | 0.2088 | 401 | 568 | pass |
| Depth | 64 | −0.535% | 0.2147 | 436 | 565 | pass |
| Depth | 2,048 | +0.235% | 0.2097 | 418 | 577 | pass |
| Depth | FA off | +0.217% | 0.2136 | 440 | 556 | pass |

Native sits among the reference's own geometries (mean \|ΔNLL\| 0.209–0.215
against its 0.204–0.216; 401–440 hard mismatches against its 356–415 and a
bound of 519): it is one more geometry of the same model, not an outlier.

**Native's own variance** (information only; the bounds above govern only
the 512-row run; [natvar.sh](natvar.sh), job `f2-natvar`): the depth prompt at
64-, 256-, 1,024- and 4,096-row chunks against the same five dumps passes 19
of 20 comparisons; **one fails the PPL bound** (256-row against the 64-row
reference, −2.134% against 2.0). Native against itself across its five chunk
sizes spans mean \|ΔNLL\| 0.210–0.222, 411–448 hard mismatches and
\|PPL change\| up to 2.148%: the native chunk geometry moves perplexity by as
much as the reference's geometries do, and slightly more than the reference's
1.58% from which the 2.0% bound was set. The governing run's pass is
therefore a pass with a PPL margin that native's own geometry spread exceeds;
it is reported as such. No bound was revised.

An independent non-GGML check of the same model on real BF16 weights is
section 9 (transformers).

## 4. Speed at 8K and 32K

[job.sh](job.sh) `native|llama … -- speed --depths 8192,32768 --repeats 3`
(jobs `f2-ref-speed1`, `f2-nat-speed1` on `c337d6bc…`, `f2-final-tree` on
`01b7c149…`): each engine with its production defaults (llmpalooza: prefill
chunk 4,096, one slot; llama-server: `-ngl 999 -fa on -ctk f16 -ctv f16 -c
40960 -np 1`), the same exact-ID prompts (a different window each repeat),
non-streamed, no prompt cache. Medians over every repeat ([summarize.py](summarize.py);
native 6, llama.cpp 3):

| Measure | llmpalooza | llama.cpp | Native vs reference |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 4,155 | 2,121 | +96.0% |
| Decode at 8K (tok/s) | 81.5 | 77.2 | +5.6% |
| Prefill 32K (tok/s) | 3,711 | 1,969 | +88.5% |
| Decode at 32K (tok/s) | 70.2 | 65.2 | +7.6% |

The first native repeat at 8K of each run paid its plans (prefill about
1,800–1,900 tok/s, and a negative decode figure from the subtracted walls);
the medians include those rows. llama-server ran at its default 512-row prefill batch against native's
4,096-row chunk, so the prefill figures compare production defaults, not
equal batches: they say as much about the batch as about the kernels.
TensorFold has no GGUF recipe for this
model.

## 5. Concurrency: C1–C12

[job.sh](job.sh) `native OUT ARTIFACT 12 4096 -- batch` and `llama OUT 12 18432
-- batch` ([bench.py](bench.py)): twelve distinct 1,024-ID prompts, each first
alone with its top-2 log probabilities, then in cells of 1, 2, 4, 8 and 12
released together, 128 tokens each, greedy. Four llama-server runs
(`f2-ref-batch1..4`) and six native runs (`f2-nat-batch1..4` on `c337d6bc…`,
`f2-final-tree` batch 5–6 on `01b7c149…`; batch 2 holds cells 12, 8 and 4
only). The first native run's C12 (149.4 tok/s) was a cold-run outlier; the
five later runs are 169–182.

Aggregate decode, median of the runs (tok/s):

| Cell | llmpalooza | llama.cpp batched | Native vs reference | Native values | Reference values |
| ---: | ---: | ---: | ---: | --- | --- |
| C1 | 79.3 | 71.0 | +11.8% | 75.2, 79.3, 80.4, 79.7, 78.8 | 71.0, 69.7, 72.8 |
| C2 | 112.0 | 100.5 | +11.4% | 110.1, 112.1, 112.0, 99.3, 112.3 | 100.5, 98.9, 101.4 |
| C4 | 145.0 | 135.0 | +7.4% | 142.2, 134.2, 144.7, 145.7, 145.6, 145.4 | 134.8, 143.2, 133.2, 135.1 |
| C8 | 162.2 | 152.3 | +6.5% | 156.8, 159.6, 165.3, 165.4, 160.5, 163.9 | 152.5, 160.8, 152.1, 149.7 |
| C12 | 169.3 | 164.7 | +2.8% | 149.4, 181.8, 169.1, 171.5, 169.2, 169.5 | 167.6, 168.4, 160.5, 161.8 |

**The greedy rule: not met.** The rule ([prereg.json](prereg.json),
[greedy_rule.py](greedy_rule.py)): every request's 128 tokens equal its solo
run's, or part first at a step whose solo top-1 − top-2 margin is below
`greedy_margin_nats`. That margin was written after llama-server's own batched
run and before any native batch run: 0.783 = 1.25 × 0.627, the reference's
largest parting margin. In every native run (all six, bit-identical in this
respect) 11 of the 12 C12 requests part inside it (largest 0.429) and **request
6 parts at step 33 with a margin of 0.871 > 0.783**. Every smaller cell holds
(largest 0.429, C2/C4). llama-server's own largest margins over its four runs
are 0.627, 0.627, 0.627 and 0.733 (its batched output changes from run to run,
native's does not). That 0.871 is inside the model's measured geometry noise
(99th percentile of per-target \|ΔNLL\| 1.38, section 2) and no defect was
found, but the rule as written fails and is reported as failing.

**Contamination checks** (bench.py `contamination`, every native run): the
same prompt in four slots at once gives four **identical** outputs (llama.cpp's
four are not identical in any of its four runs), and four distinct prompts
released in four slot orders (as given, reversed, two rotations) each give the
**same output in every order** (llama.cpp's differed between orders for three of
four prompts in its first run and not in the other three). Every request meets the greedy rule. No slot
or neighbour changes a native request's output.

### 5b. Memory

[memory.sh](memory.sh) (job `f2-mem1`, runtime `01b7c149…`): one 32K repeat
with the speed run's settings; the peak is the node-wide MemAvailable drop
sampled every 100 ms from before the engine starts.

| Run | Peak drop | Drop when ready | Prefill / decode tok/s (one repeat, cold) |
| --- | ---: | ---: | ---: |
| llama.cpp | 22.21 GiB | 21.75 GiB | 1,978 / 59.6 |
| llmpalooza, shared-machine mode (`[memory] mode = "shared"`) | **23.49 GiB** (1.06×) | 1.05 GiB | 2,880 / – |
| llmpalooza, dedicated mode (the GB10's default) | 44.41 GiB | 23.13 GiB | 2,876 / – |

Shared mode pays its working set on demand and is within 6% of llama.cpp's;
dedicated mode adds the D-124 pool's pre-created empty backing handles (F1's
section 3), the engine's RSS at most 1.1 GiB.

## 6. Swap

[swap.sh](swap.sh) (job `f2-swap1`, runtime `01b7c149…`): `llmp-runtime
swap-table --pairs ornith:gemma3,gemma3:ornith --context-tokens 8192
--continue 16` with M3's Gemma 3 4B QAT, imported here from its staged GGUF to
exactly its pinned v1 ID `e6174d3a…`. All **12 rows** (both directions, first
use and prepared, 8K and 0 context) are exact: every restored 8K state hashes
as it left (Ornith's `38345e40…`, 251,658,240 bytes; Gemma's `9106fae3…`) and
its 16-token continuation's full-vocabulary logits (248,320 and 262,208
entries) hash equal to the unswapped one's. `problems` is empty. The slowest
row is 2.455 s (Gemma→Ornith, first use, 8K): 21.2 GB of weights paged in.

## 7. Long context

`job.sh native … 1 262144 -- long --length 262080 --gen 16` (job
`f2-long1`) completed one literal completion of 262,080 prompt IDs (the
207,836 corpus IDs repeated) plus 16 generated tokens at the trained context
262,144 in **147.5 s** (1,776 prompt tok/s over the whole prompt),
`finish_reason` length; the node's MemAvailable fell by at most 56.4 GiB
(dedicated mode's pool included), 2.95 GiB of activation workspace. The
architecture's floor at this context is the 10 full-attention layers' F16 K/V
(2 KV heads × 256 dims × K and V × 2 bytes = 2 KiB a layer a token, 20 KiB a
token, 5 GiB at 262,144); the 30 GDN layers hold fixed state.

llama-server at the same settings (`-c 262144 -np 1`, job `f2-ref-long1`)
took 222.5 s, and **its 16 generated tokens equal native's** token for token
(first IDs 20771, 321, 279, 15135, …).

## 8. Chat template

The GGUF's `tokenizer.chat_template` (7,828 bytes, extracted by
[extract_template.py](extract_template.py)) has SHA-256
`f55f52930aa8bf44ab5cb85f99370fcc3c56e9a85640b812086d5330bce5d86b`. It is not
the checkpoint's own: the BF16 and NVFP4 repositories' `chat_template.jinja`
(7,536 bytes) is `182e77dd83bd8e9ca818b240b82e28f243762cd5dda32e6eef327df7b1cd107e`.
The GGUF's variant merges a leading pair of system or developer messages (the
checkpoint's raises "System message must be at the beginning" on two system
messages); transformers renders the two templates equal on 15 of 17 cases
(the two with two leading system messages differ; job `f2-tmplgen2`).
Neither is the Qwen3.8 template (no reasoning-effort preamble). No native
renderer is pinned to `f55f5293…`, so the chat route renders it through the
sandboxed Jinja interpreter (D-067; the swap job's log says so).

[render_fixture.py](render_fixture.py) (committed generator, run in
`llmp-hf-reference:20261103`, transformers 5.22.1) renders the Qwen3.8 chat
fixture's conversations (tools, tool results, thinking on and off, plus two
cases with two system messages) through `apply_chat_template` with the GGUF's
template text and the checkpoint's tokenizer: 17 cases in
`tests/unit/data/chat/ornith-1.5-gguf.json`.
`ChatTemplates.OrnithGgufTemplateIsInterpretedAndReproducesTransformers`
(`tests/unit/chat_template_test.cc`) checks that `ChatTemplate::ForText`
chooses the interpreter and that its text equals transformers' on all 17
(passed in job `f2-build5`). The "hash equal to transformers'" criterion is
therefore met for the served template's rendering, not for the file: the
GGUF's template and the checkpoint's differ in bytes. Llama.cpp's
`/apply-template` was not compared (F1's four differences were llama.cpp's own
and this model shares its server).

## 9. Rule 11: the other quantizations

Both archived forms of this model were imported after the Q4_K_M gate.

### BF16 (`ornith-ai/Ornith-1.5-35B-A3B@10fbf86f`)

16 safetensors shards, 67.1 GiB. Artifact
`8f60f8fc0529820dd13656da0efd0f9f70ce7122559349fa60c7e85a47d56780`
(`f2-import-bf16`, imported with no mapping change beyond section 1: the
`qwen3_5_moe` safetensors dialect was already there; the per-expert tensors
stack into the 3-D arrays).

Teacher-forced gate ([gate2.sh](gate2.sh); bounds
[bounds-short-bf16.json](bounds-short-bf16.json) `f32cbfee…3d38`, printed as the
job's first step; written before any BF16 run): transformers 5.22.1 in
`llmp-hf-reference:20261103`, BF16, the checkpoint as the independent
non-GGML reference (the Q4_K_M model's own short bounds, since the model's
sensitivity is the same), against native on the same 1,023 targets:

| | PPL (native / transformers) | PPL change | Mean \|ΔNLL\| | Hard mismatches | Near ties | Top-1 | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| BF16 | 10.7053 / 10.7130 | −0.071% | 0.1418 | 15 (≤ 60) | 54 | 93.3% | **pass** |

(jobs `f2-bf16-gate` for the transformers dump, `f2-bf16-native` for native
and the comparison.)

C1 speed cell (job `f2-bf16-speed`, runtime `dc5ea289…`, 8K prompt, 128
tokens, three repeats, medians; the reference is vLLM v0.33.0 serving the same
BF16 checkpoint, `max-num-seqs 1`, [vllm_bench.sh](vllm_bench.sh), because
transformers' decode is not a serving engine and the BF16 GGUF is not archived):

| | llmpalooza | vLLM | Native vs reference |
| --- | ---: | ---: | ---: |
| Decode at 8K (tok/s) | 32.5 | 30.4 | +6.9% |
| Prefill 8K (tok/s) | 2,395 | 3,767 | **−36.4%** |

Decode passes D-085; **prefill is 36% slower than vLLM's BF16 and fails it**.
Native's first repeat paid its plans (prefill 783 tok/s; vLLM's three decode
values are 34.4, 30.2, 30.4). One `--debug-plans` run
([plans.sh](plans.sh), job `f2-plans`) shows the BF16 plans use
`llmp.decode.grouped.bf16.dense` for the experts and `llmp.gemm.bf16` for the
projections (no CUTLASS expert path); that is a pointer, not a measurement, so
the cause of the gap is a **hypothesis** (the generic grouped BF16 expert
decode product). No time profile was taken. The fix is owed to the CP
carried-perf slice; nothing was changed here.

### NVFP4 (`ornith-ai/Ornith-1.5-35B-A3B-NVFP4@94e431d9`, ModelOpt MIXED_PRECISION)

Three safetensors shards, 22.6 GiB. Its `hf_quant_config.json` is MIXED_PRECISION: 130
modules in FP8 (every attention and linear-attention projection: E4M3 codes
with one scalar F32 `weight_scale` and a static `input_scale`), 161 in
W4A16 NVFP4 (all 256 experts' projections per layer, the shared expert, and
`lm_head`), BF16 router, shared-expert gate and embeddings, FP8 KV-cache scale
declared.

**Import needed three importer changes** (all in this tree, none in a
component or kernel; the first attempt `f2-import-nvfp4` was refused at the FP8
`input_scale`, then at the FP8 `weight_scale`, then at the value-head fold):
- `qwen35.cc` ignores the FP8 projections' `input_scale` tensors as source
  provenance: the engine keeps activations in its own precision, so the
  checkpoint's FP8 activation quantization is **not** reproduced;
- the reader describes ModelOpt FP8 modules (`QuantScheme::kFp8Tensor`,
  `src/import/readers/hf_quant.cc`): `weight` F8_E4M3 [N, K] with one F32
  `weight_scale` is `fp8_scaled` with a single block of N×K (grid 1×1), which
  the existing block-FP8 decode products already execute; before, the reader
  left such a pair as two dense tensors;
- the value-head fold (`gdn.value_heads_tiled`, imported for safetensors)
  accepts that single-block `fp8_scaled` format: the codes' rows or columns
  permute and the one scale is copied (`src/import/transforms.{h,cc}`).

Tests: `ImportQuantizationTest.PairsModelOptFp8WithOneScalarScale`,
`ImportRouteTest.SingleBlockFp8PermutesCodesAndCopiesTheScale`. Artifact
`24c01b826d7c0608f243fe74ca0afb5fd77844b8e24c52f2d2b5425571b9c998`
(`f2-build10`).

**Teacher-forced gate: FAIL, three runs.** All three use the same 1,023 targets and
native runtime `dbe00b09…` (v3) or `dc5ea289…` (v1):

| Run | Reference | Bounds (SHA-256 first in the job) | Native vs reference | Verdict |
| --- | --- | --- | --- | --- |
| v1, `f2-nvfp4-gate` | vLLM, **FP8 KV cache** (the checkpoint's declaration), one geometry | [bounds-short-nvfp4.json](bounds-short-nvfp4.json) `71df7369…`: the Q4_K_M short bounds borrowed | PPL +0.044%, mean 0.2489, hard 75, near 61 | FAIL (hard > 60, mean > 0.23) |
| v2, `f2-nvfp4-gate2` | vLLM `--kv-cache-dtype auto` at 256, 512, 1,024 | [bounds-short-nvfp4-v2.json](bounds-short-nvfp4-v2.json) `83bd271d…` (mean 0.27, hard 64, PPL 1.0) | mean 0.255–0.264, hard 77–83, PPL −0.04% to +0.68% | FAIL (hard); **invalid comparator**: `auto` follows the checkpoint, vLLM's log shows `kv_cache_dtype=fp8_e4m3` |
| v3, `f2-nvfp4-gate3` | vLLM `--kv-cache-dtype bfloat16` (logs: `bfloat16`) at 256, 512, 1,024 (8,192 crashed at engine start, `f2-vllm-v8192`) | [bounds-short-nvfp4-v3.json](bounds-short-nvfp4-v3.json) `ac819b23…0374`: vLLM's own spread over its 6 ordered pairs (worst mean 0.20965, hard 52, PPL 1.317%) × 1.25: hard 65, mean 0.27, PPL 1.7 | mean 0.243–0.259, PPL −0.64% to +0.67%, **hard 85, 73, 70 (limit 65)** | **FAIL** on hard mismatches only; mean and PPL pass against all three |

The v1 comparator ran an FP8 KV cache (no scale tensors; vLLM warned of an
accuracy drop) while native keeps F16 K/V, and v1's bounds were another
engine's; v2 meant to remove that and did not (`auto` resolves to the
checkpoint's FP8). Only v3 is a matched comparison, and it fails the
pre-registered hard-mismatch bound by 5–20 mismatches (of 1,023 targets; 70–85
against vLLM's own worst pair of 52). No bound was revised. The review's
cross-check against the BF16 model (a job outside this report's scripts, in the
reviewer's log) put native NVFP4 at PPL +2.78%, mean 0.311, 90 hard against
transformers BF16, and vLLM's NVFP4 at +2.74%, 0.309, 84: native is as close to
the true model as vLLM's NVFP4 is. Two candidate causes for the extra hard
mismatches, both untested: native runs the FP8 projections W8A16 (the importer
ignores `input_scale`) where vLLM applies the checkpoint's static FP8
activation scaling, and the two engines' expert products accumulate differently.
A W8A8 mode that consumes `input_scale` is a possible per-alias speed lever,
owed, not built.

C1 speed cell, matched KV (job `f2-nvfp4-speed2n` for native, runtime `dbe00b09…`;
`f2-nvfp4-speed3v` for vLLM `--kv-cache-dtype bfloat16`, log
`kv_cache_dtype=bfloat16`; 8K prompt, 128 tokens, three repeats, medians):

| | llmpalooza | vLLM | Native vs reference |
| --- | ---: | ---: | ---: |
| Decode at 8K (tok/s) | 74.9 | 74.7 | +0.2% |
| Prefill 8K (tok/s) | 4,624 | 7,424 | **−37.7%** |

(`f2-nvfp4-speed` with vLLM's FP8 KV gave decode 76.9 against 76.9 and prefill
4,640 against 7,268; that comparison was unmatched and is superseded.)
Decode is at parity; **prefill fails D-085**. `--debug-plans` ([plans.sh](plans.sh),
job `f2-plans`) shows what the NVFP4 plans select: the 130 FP8 projections go
through the generic `llmp.decode.matrix.fp8_scaled.split` (512 selections in
the dump) and the shared expert and head through `llmp.decode.matrix.nvfp4.split`,
while the routed experts use `llmp.moe.experts.cutlass` / `llmp.moe.gemm.cutlass`.
vLLM selects FP8 tensor-core GEMM for the same projections. That makes the
generic FP8 projection decoder a candidate for the NVFP4 gap; it is a
**hypothesis**, no per-kernel time was taken. The BF16 gap (above) has a
different expert path, so the two gaps need not share a cause. The fix is owed
to the CP carried-perf slice; this slice changes no kernel.

**Jobs over 600 s.** `f2-bf16-speed` (901 s), `f2-bf16-gate` (643 s) and
`f2-stage-bf16b` (614 s, a 70 GB staging) exceeded rule 9's limit; the other
long ones here (several vLLM starts of 8–10 min) were set to 590 s and ended
inside it. The results stand.

## 10. NVFP4 re-gated on quality (slice F2q, 2026-11-05)

Section 9's NVFP4 gate compared native with vLLM's NVFP4 and so measured
**agreement** with one engine's arithmetic, not quality (AGENTS.md rule 11,
"Gates measure quality, not agreement", owner 2026-11-05). The two engines differ
on purpose: native runs the 130 FP8 projections W8A16 (the importer ignores the
checkpoint's static `input_scale`, section 9), vLLM applies them W8A8. Section 9's
v3 result stays as recorded: 70–85 hard mismatches against 65 versus vLLM,
mean and PPL passing.

**Gate.** Native NVFP4 against the BF16 truth (transformers 5.22.1, BF16, the
dump `reference-short-bf16.jsonl` from `gate2.sh hf`, job `f2-bf16-gate`; no new
truth run), on the same 1,023 short-set targets. Pre-registered in
[prereg-nvfp4-quality.json](prereg-nvfp4-quality.json) and
[bounds-short-nvfp4-quality.json](bounds-short-nvfp4-quality.json), generated by
[derive_nvfp4_quality.py](derive_nvfp4_quality.py) from dumps that already
existed (section 9's vLLM `--kv-cache-dtype bfloat16` dumps at prefill chunks 256,
512, 1,024) before any new native run. Each bound is the worst vLLM-NVFP4
distance to the truth plus vLLM's worst self-pair (its measured variance), no
multiplier:

| | vLLM NVFP4 vs truth, worst of 3 | vLLM self-variance, worst of 6 pairs | Bound (sum) |
| --- | ---: | ---: | ---: |
| Hard mismatches | 99 | 52 | 151 |
| Mean \|ΔNLL\| | 0.31919 | 0.20965 | 0.529 |
| \|PPL change\| | 3.4453% | 1.3174% | 4.77% |

**Result** (job `f2q-gate`, spark, 2026-11-05). Its first step printed
`sha256sum` of the bounds `53a2d280cd88a74ceb44c003edccf3af98c04a39c70965e81ead584f6e687f00`, the prereg `2718af1b301deeb3bd54035918cc9274c8fdd5cfffeb8f1d5006f280f1bd14dc`, the generator, and the runtime `48048d827551cf51b681b74dc45abe21694f5ff7cb259d4880481c4506768733` (built from main `3ad4ffb7` in
worktree `m35/f2q`, job `f2q-build`; this slice changes no runtime code, so it is
the final tree's runtime). Artifact `24c01b82…`, F16 K/V, prefill chunk 512,
compare step `gate2.sh qcompare`, report `compare-short-nvfp4q-vs-bf16.json`:

| Native NVFP4 vs BF16 truth | PPL | Mean \|ΔNLL\| | Hard | Near ties | Top-1 | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Native | 11.0109 / 10.713 (+2.781%) | 0.3112 | 90 (≤ 151) | 49 | 86.4% | **pass** |
| vLLM NVFP4 (b256 / b512 / b1024) | | 0.313–0.319 | 99 / 88 / 86 | | | reference |

Informational, not gating: native sits at or inside the reference quantization's
own distance to the truth on all three metrics (hard 90 against vLLM's worst
99, mean 0.311 against 0.319, |PPL| 2.78% against 3.45%). The scores equal
F2's earlier native NVFP4 run (+2.78%, 0.311, 90), as expected for an unchanged
path.

**Not done.** The depth set: neither a BF16 transformers depth dump nor vLLM
NVFP4 depth dumps exist, and regenerating both is a multi-job GPU effort on a
shared Spark. The W8A8 mode that consumes `input_scale` (a per-alias speed lever)
and the prefill gap (−37.7% against vLLM at 8K, CP slice) are unchanged. No
approval row was added: F2 added none for BF16 or NVFP4 either (their `approvals.cc`
rows need source receipts for 16 and 3 shards).

## Files

- [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json): the governing bounds (R0 format), written from the reference's variance before any native run; [bounds-short-bf16.json](bounds-short-bf16.json), [bounds-short-nvfp4.json](bounds-short-nvfp4.json): the rule-11 gates' bounds.
- [prereg-nvfp4-quality.json](prereg-nvfp4-quality.json), [bounds-short-nvfp4-quality.json](bounds-short-nvfp4-quality.json), [derive_nvfp4_quality.py](derive_nvfp4_quality.py) and `gate2.sh qcompare`: the F2q NVFP4 quality gate (section 10).
- [prereg.json](prereg.json): the correctness rule, the greedy margin and the speed and memory rules.
- [qgate.sh](qgate.sh) (prompts, reference, native, compare against all five geometries, final), [refvar.sh](refvar.sh) (the reference's geometry sweep), [natvar.sh](natvar.sh), [variance.py](variance.py): the scores.
- [run.sh](run.sh), [job.sh](job.sh), [native.py](native.py), [bench.py](bench.py), [collect_reference.cc](collect_reference.cc), [greedy_rule.py](greedy_rule.py), [summarize.py](summarize.py), [memory.sh](memory.sh): speed, concurrency (with the two contamination checks), long context and memory, as F1's.
- [swap.sh](swap.sh): the swap table.
- [extract_template.py](extract_template.py), [render_fixture.py](render_fixture.py), [template.sh](template.sh), [apply_template.py](apply_template.py), [tokenize_native.py](tokenize_native.py): the chat template (the last three are F1's, unrun here).
- [gate2.sh](gate2.sh), [vllm_bench.sh](vllm_bench.sh): the rule-11 gates and the vLLM speed reference.

Raw outputs stay on `spark` under `~/.local/share/llmp/m35-f2/` (`r0q/` and
`finalq/` for the dumps and reports, `ref-*`, `nat-*`, `final/`, `q/`,
`swap1/`, `mem1/`), outside Git.
