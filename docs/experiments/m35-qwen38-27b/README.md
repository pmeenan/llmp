<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3.8-27B Q4_K_M: the Q-gate (M3.5 slice F1, 2026-11-03)

The dense hybrid Qwen3.8-27B (48 Gated DeltaNet layers, 16 gated
full-attention layers, `lllf`; 248,320-token vocabulary; trained context
262,144) served from ggml-org's GGUF on the shared components, against
llama.cpp on the same Spark. This is the first family run through the
"adding a family" path ([engine.md](../../engine.md#how-to-add-a-model-of-a-known-shape)):
the existing `qwen35` mapping (`src/spec/mappings/qwen35.cc`) needed one
change, below; no component, kernel or runtime code changed.

**Verdict.** Import, perplexity, speed, concurrency, the swap and the
maximum context pass; native's peak memory at 32K is within
6% of llama.cpp's in shared-machine mode (23.4 against 22.1 GiB); in the
default dedicated mode the node-wide drop is 44.1 GiB, the pool's reserved
headroom by design (section 3).

**Correctness verdicts:**
- **v1 depth bound: FAIL**, and that verdict stands. In the governing run
  with R0's tooling, 8K depth (9,215 targets) has two hard greedy mismatches
  under the two-way 0.5-nat near-tie rule, against a bound of 0.
- **Why:** both lie inside each engine's own variance across batch and chunk
  geometries (section 2). No defect was found.
- **v2 depth bounds: PASS.** The orchestrator set them from the reference's
  self-variance, and the closing run passes them (≤ 3 hard; mean |ΔNLL|
  0.042 ≤ 0.052), as short passes its unchanged bounds.
- **First pass (superseded):** this slice's own helper failed a different
  depth bound (mean |ΔNLL| 0.0506 over the last 1,024 targets).

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747`, `Qwen3.8-27B-Q4_K_M.gguf`, 18,973,870,528 bytes, SHA-256 `c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747` (archive manifest; staged to `spark-b` with `tools/stage-model`, hashed while copying, and rehashed by `run.sh`) |
| Reference | llama.cpp v0.6.0, source `d81235049384534c167caea52b85a694f6103d14`, image `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db` (b11429; [the current reference](../llama-reference-refresh/README.md)) |
| Reference helper | [collect_reference.cc](collect_reference.cc) (SHA-256 `3d8bcaf4bc08e4f636ddae81514967c7a7d3b630ec9e691cb7353c523dd5745b`), built by `run.sh compile` with the pinned SDK's Clang 22.1.8 against that image's captured headers and libraries; binary SHA-256 `cf81a624ce19325c3c47fc65070ca59396b6973809a5b25277565fda427c04ce` |
| Corpus | `m3-reference-corpus.txt`, SHA-256 `55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb` |
| IDs | The GGUF tokenizer's (llama.cpp's `llama_tokenize`, no BOS, no special tokens): 207,836 corpus tokens, first ID 6164. The first 40,000 (`ids.i32` SHA-256 `f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b`) feed every run but the long-context one, which uses all 207,836 (`f54abd13709370171be2067879d10fbbf6b28530f4acad4bb5c2aba32ff88398`), repeated |
| Native | This slice's tree (`m35/f1` on `096601da`), `spark-native` build on `spark-b`: `llmp` `a0b40799…0bfa`, `llmp-runtime` `a0a6ecb16bc274d5b0d7ac0c82b0b8309edb42318760fd10e37e835e63c6afda` (the binary of the speed, concurrency, swap, long-context, memory and first-pass score runs); the governing score runs and the later variance (`f1-v-nat`) and memory (`f1-mem-*`) runs used `8d1e7af791dfd6c2f866cb0525846ff6009196e0b03da4c2cbb1f100f76933a7`, the same tree merged with main `469ca3a7` (R0, no `src/` change) plus the approval entry, which changes no numerical path |
| Host | `spark-b` (`spark-56f5`), GB10, driver 580.178.04, every model run a `spark-job --gpu` job |

## 1. Import

`llmp import …/Qwen3.8-27B-Q4_K_M.gguf --store …/m35-f1/store` (job
`f1-import2`) published **`9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6`**:
851 tensors (Q4_K, Q6_K, Q8_0, F32 in their source encodings), 18 GB,
stored spec SHA-256 `d4c9ee62d1030ffc423499da1481fffb549572a2cc1cb7f450267c893caa2a4a`.
The writer's publication path deep-validates (readback of every file and
chunk, stored-spec equality, `ValidateSpec`). The three converter folds the
GGUF states (`gdn.value_heads_tiled` 384 tensors, `norm.plus_one` 161,
`ssm.a_neg_exp` 48) are recorded; the importer applies none.

The first attempt (`f1-import1`) was refused: llama.cpp's conversion
writes `qwen35.attention.recurrent_layers` (a flag a layer, true for
linear attention), which the mapping did not consume. The fix declares it
as the mapping's `layer_flags_key` (`layer_flag_type = 'l'`), the
mechanism Gemma's `sliding_window_pattern` uses: the flags give the
schedule and must agree with `full_attention_interval`. A disagreeing list
is refused (`Qwen38DenseGgufModelsTest.RecurrentLayersAgreeWithTheSchedule`).

## 2. Correctness: teacher-forced full-vocabulary scores

**Governing run: R0's tooling** (`tools/reference/logits.py`,
`llamacpp_logits` in the pinned `llmp-llamacpp-reference:20261103` image,
`sha256:026eefe0…f0044b`), driven by [qgate.sh](qgate.sh). The bounds files
[bounds-short.json](bounds-short.json) and [bounds-depth.json](bounds-depth.json)
were written before these runs, with [prereg.json](prereg.json)'s thresholds
unchanged: |PPL change| ≤ 2%, mean |ΔNLL| ≤ 0.05, no hard greedy mismatch,
`near_tie` 0.5 nats (R0's two-way rule: a mismatch is a near tie when each
engine ranks the other's argmax within 0.5 nats of its own top 1). Both
engines score the same exact IDs (the GGUF tokenizer's, the reference's,
`prompts-*.json`), every position, one sequence, 512-row chunks, F16 K/V,
flash attention on in the reference; both normalize over the full
248,320-entry row in float64 (the runtime's literal-completion
`prompt_logprobs`, `src/runtime/api_output.cc`, through the `openai`
driver). Short: 1,024 IDs (1,023 targets). Depth: 9,216 IDs (all 9,215
targets, positions 1–9,215).

Jobs `f1-q-prompts-`, `f1-q-reference-{short,depth}`,
`f1-q-native-{short,depth}` (runtime `8d1e7af791dfd6c2f866cb0525846ff6009196e0b03da4c2cbb1f100f76933a7`,
the merged tree with the approval), then `qgate.sh compare`.

| Phase | Targets | Native PPL | Reference PPL | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| (position) | Top-1 agreement | Near ties | Hard mismatches | Top-20 overlap | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 1,023 | 6.89550 | 6.92210 | −0.384% | 0.03217 | 0.521 (865) | 98.04% | 20 | 0 | 0.972 | **PASS** |
| Depth | 9,215 | 8.71121 | 8.70672 | +0.052% | 0.04199 | 5.662 (9,012) | 97.80% | 201 | **2** | 0.968 | **FAIL** (`max_hard_mismatches` 0) |

The two hard mismatches at depth (reports `compare-depth.json`):

| Position | Native top 1 | Reference top 1 | Reference's gap to native's pick | Native's gap to reference's pick |
| ---: | ---: | ---: | ---: | ---: |
| 6,216 | 636 | 13,715 | 0.121 | **0.785** |
| 6,568 | 16,162 | 3,165 | **0.560** | 0.025 |

Each is a near tie on one side and not on the other, so the two-way rule
counts it hard. The failure stands as recorded; no bound was revised.

The short dump's numbers are identical to the first pass's below (same
reference rows from two independent dumpers), which cross-checks R0's
`llamacpp_logits` against this slice's `collect_reference.cc`.

**What the two hard mismatches are: each engine's own variance.** After the
governing run (orchestrator's request; no bound or verdict changed), the
same depth prompt was scored again by each engine with other batch
geometries ([variance.py](variance.py); jobs `f1-v-ref`, `f1-v-nat`):
llama.cpp at 8-, 64- and 2,048-row batches and with flash attention off;
llmpalooza at 64-, 256-, 1,024- and 4,096-row prefill chunks. Threads do
not enter: llama.cpp runs every layer on the GPU (`n_gpu_layers` −1).

| Dump against the governing reference (512, FA on) | Mean \|ΔNLL\| | Near ties | Hard mismatches (R0 rule) | Argmax at 6,216 | Argmax at 6,568 |
| --- | ---: | ---: | --- | ---: | ---: |
| Reference, 8-row batches | 0.03707 | 183 | 0 | 636 | 3165 (gap 0.064) |
| Reference, 64 | 0.04184 | 210 | 1 (8,031) | 636 | 3165 |
| Reference, 2,048 | 0.04104 | 220 | 0 | 56821 | 3165 |
| Reference, flash attention off | 0.04051 | 201 | 0 | 636 | 3165 |
| **Native, 512 (governing)** | **0.04199** | 201 | **2 (6,216, 6,568)** | 636 | 16162 |
| Native, 64 | 0.04113 | 206 | 3 (16, 6,568, 8,031) | 56821 | 16162 |
| Native, 256 | 0.04114 | 212 | 1 (6,216) | 56821 | 3165 |
| Native, 1,024 | 0.04093 | 196 | 0 | 636 | 3165 |
| Native, 4,096 | 0.04122 | 207 | 1 (6,216) | 636 | 3165 |

The governing reference row itself picks 13715 at 6,216.

- **Position 6,216 is a three-way tie.** The candidates are 636, 13715 and
  56821, all with log probabilities between −1.4 and −2.2. The reference
  alone picks three different argmaxes across its five geometries, and four
  of them agree with native's 636. Against the 8-row and flash-off
  references, native has no hard mismatch at all.
- **Position 6,568 is a two-way tie** (3165 vs 16162). The reference's
  margin for 3165 runs from 0.560 (512) down to 0.064 (8-row), and native's
  own chunk sizes split between the two tokens.
- **Native's self-variance equals the cross-engine difference.** Across its
  own chunk sizes, native against its 512-row run has mean |ΔNLL|
  0.0418–0.0423 and up to 2 hard mismatches (64-row: 3,587 and 8,031).
  Native against the reference is 0.0409–0.0420, and the reference against
  itself is 0.0371–0.0418, with its own hard mismatch (64 vs 512 at 8,031).
- **No depth-growing signature.** Mean |ΔNLL| per 1,024-position bin rises
  from about 0.033 to 0.045 over the 9,215 positions in every pair alike,
  reference against reference included, so the GDN layers' recurrent state
  shows no accumulation of its own. That state is F32 in both engines
  (`src/components/gdn.cc` `State`).

Conclusion: the two hard mismatches are inside both engines' own variance
at those positions; no defect was found. A per-layer localization was not
done:
- llmpalooza has no per-layer hidden-state dump facility;
- the CPU reference executor cannot run 27B over 6K tokens in a job;
- the measurements above give no divergence to localize.

An independent non-GGML reference was not feasible: transformers 5.22.1 in
R0's hf image has no `qwen35` GGUF loader (`GGUF_CONFIG_MAPPING` lists no
`qwen35`/`qwen3_5`), and the archive holds no BF16 original of this model
(only `Qwen/Qwen3.8-27B-FP8`, another quantization). The recorded verdict
and bound are unchanged.

**Depth bounds v2 (orchestrator decision, 2026-11-03).** The v1 depth bound
of 0 hard mismatches was below the reference's own variance, so the
orchestrator asked for v2 bounds derived from the measurements above. The v1
result stays recorded as FAIL against v1.

**Accepted exception, not a pre-registered pass (orchestrator, 2026-11-04).**
v2 was written after native's two hard mismatches were known, and the closing
run is a deterministic replay at the same geometry, so it fixes the bound file
but does not test a prediction. Across native's five chunk sizes the hard
counts against the reference are 3, 1, 2, 0 and 1 (mean 1.4), against 0–1 for
the reference against itself (mean 0.4), so the cross-engine excess on hard
mismatches is real but small; PPL (+0.05%) and mean |ΔNLL| match the
reference's self-variance. On that evidence the orchestrator accepts F1's
depth correctness as an exception under rule 3. Later families set their
depth bounds from a reference self-variance measured before their first
native run.

[bounds-depth-v2.json](bounds-depth-v2.json) (SHA-256
`12a58a600296af2542a62155915479966600e77093031f08e0ed1b6b6b34f251`) was
written before the run it governs and is not edited afterwards. Its source is
the reference's self-variance over the same 9,215 targets: all 20 ordered
pairs of llama.cpp's five geometries (8, 64, 512 and 2,048-row batches, and
flash attention off; `variance.py --base` run with each of the five as the base
in turn; `variance-ref-self.json` on `spark-b` keeps only the 512-row base).

| Bound | v2 value | Derivation |
| --- | --- | --- |
| `max_hard_mismatches` | 3 | The reference's worst pair has 1 hard mismatch (8,031 in every 64-row pair; 6,152 between 8-row and flash-off); 3× that |
| `max_mean_abs_nll_diff` | 0.052 | The reference's worst pair is 0.04184 (64 vs 512); plus a 25% margin, rounded |
| `near_tie` | 0.5 | Unchanged from v1 |
| `max_abs_ppl_delta_pct` | 2.0 | Unchanged from v1 |
| `expected_targets` | 9,215 | Unchanged from v1 |

Short keeps [bounds-short.json](bounds-short.json) (`6d8b4182…`).

**Closing run (job `f1-final`).** Its first step printed the bounds' hashes:
- `bounds-short.json` `6d8b4182…bfc3`;
- `bounds-depth-v2.json` `12a58a60…f251`.

It then rebuilt the final tree (runtime
`8d1e7af791dfd6c2f866cb0525846ff6009196e0b03da4c2cbb1f100f76933a7`, the same
binary as the governing run's), ran
`Qwen38DenseGgufModelsTest` (passed), and ran `qgate.sh final`: fresh
native short and depth dumps against the governing llama.cpp dumps, with
R0's `compare`.

| Phase | Bounds | Targets | PPL change | Mean \|ΔNLL\| | Hard mismatches | Near ties | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short | `bounds-short.json` | 1,023 | −0.384% | 0.03217 | 0 | 20 | **PASS** |
| Depth | `bounds-depth-v2.json` | 9,215 | +0.052% | 0.04199 | 2 (≤ 3) | 201 | **PASS** |

The fresh dumps are byte-identical to the governing run's (SHA-256 `98c8204d…` and
`18684d68…`): the runtime's scores are deterministic at a fixed geometry.
The reports are `compare-{short,depth}-final.json` (`36f9d268…`, `c8ec752b…`).

**First pass, superseded (own helper).** Before R0 landed, this slice's own
[collect_reference.cc](collect_reference.cc) / [native.py](native.py)
`score` / [compare.py](compare.py) scored short (positions 1–1,023) and depth
(only positions 8,192–9,215 of the same 9,216 IDs) against
[prereg.json](prereg.json), with a one-way near-tie rule (the reference's
top-1 − top-2 margin under 0.5). Short passed with the numbers above. Depth:
PPL +0.607%, 995/1,024 top-1 equal, 29 near ties (largest margin 0.212), no
mismatch past the margin, and **mean |ΔNLL| 0.05061 > 0.05: failed**
(jobs `f1-ref-{short,depth}1`, `f1-nat-{short,depth}1`). The reference's own
self-noise, measured afterwards with the same helper at 64-row chunks
(`f1-ref-{short,depth}64`) and not used to revise any bound:

| Pair | Phase | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| (position) | Top-1 equal |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference 64 vs reference 512 | Short | −0.392% | 0.03382 | 0.697 | 1,001 |
| Native vs reference 64 | Short | +0.008% | 0.03270 | 0.330 | 1,003 |
| Reference 64 vs reference 512 | Depth 8,192–9,215 | +0.623% | 0.04863 | 5.329 (9,012) | 1,004 |
| Native vs reference 64 | Depth 8,192–9,215 | −0.015% | 0.04590 | 0.745 | 1,003 |

Position 9,012 is a tail target (log probability −9 to −15 under a top 1
of 0.99 that every run agrees on) that the reference itself moves by 5.3
nats between batch sizes. Over the governing run's whole depth document
the mean |ΔNLL| is 0.042, inside its bound.

## 3. Speed at 8K and 32K

`job.sh native|llama OUT … -- speed --depths 8192,32768 --repeats 3`
(jobs `f1-nat-speed1`, `f1-ref-speed2`): each engine with its production
defaults (llmpalooza: prefill chunk 4,096, one slot; llama-server:
`-ngl 999 -fa on -ctk f16 -ctv f16 -c 40960 -np 1`), the same exact-ID
prompts (a different 8K/32K window each repeat), non-streamed (literal
completions refuse `stream`), no prompt cache. Prefill = the 1-token
request's wall; decode = (tokens − 1) / (wall of the 128-token request −
the 1-token wall). Medians of three; llama-server's own `predicted_per_second`
agrees with the client's decode rate (10.86 vs 10.99 at 8K).

| Measure | llmpalooza | llama.cpp | Native vs reference |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 925.1 | 807.1 | +14.6% |
| Decode at 8K (tok/s) | 11.28 | 10.99 | +2.6% |
| Prefill 32K (tok/s) | 848.7 | 750.1 | +13.1% |
| Decode at 32K (tok/s) | 10.50 | 10.46 | +0.4% |

Native's first repeat at 8K paid its plans (prefill 760.8 tok/s); the
medians are of all three. Both pass D-085 (not more than 10% slower).
Decode is weight-bandwidth bound: about 17.9 GB of weights a token.
TensorFold has no GGUF recipe for this model (its 27B recipe is MLX,
NVFP4 and EXL3, [reference-comparisons.md](../../reference-comparisons.md));
the MLX checkpoint's TensorFold comparison is slice F12's.

Peak memory is the node-wide MemAvailable drop, sampled every 100 ms
from before the engine starts. Each run is one 32K repeat, the same
settings as above.

| Run (job) | Peak drop | Drop when ready (before the first request) | Prefill / decode tok/s |
| --- | ---: | ---: | ---: |
| llama.cpp (`f1-mem-ref`) | 22.07 GiB | 21.23 GiB | 765 / 9.69 |
| llmpalooza, shared-machine mode (`f1-mem-shr`, `[memory] mode = "shared"`) | **23.42 GiB** (1.06×) | 1.11 GiB | 802 / 12.74 |
| llmpalooza, dedicated mode, the GB10's default (`f1-mem-ded`; also `f1-nat-mem1`) | 44.09 GiB (43.84) | 23.50 GiB | 798 / 12.75 |

Page cache (`Cached`, about 53 GiB in all three) did not change during any
run.

**Shared mode** pays its working set on demand. That working set is:

| Part | Size |
| --- | ---: |
| Weights (9,080 extents, 18.96 GB) | 17.66 GiB |
| Workspace (activations 1.49 GiB, pool 0.09 GiB) | 1.58 GiB |
| The 32K conversation state (F16 K/V for 16 attention layers plus F32 GDN recurrent and conv state; 2,272 MiB spilled at stop) | 2.22 GiB |
| 9 plans and 8 graphs (`plan_host_bytes` 83 MB, `graph_bytes` 213 MB) | 0.28 GiB |
| Fixed catalog and request memory | the rest, about 1.7 GiB |

That is within 6% of llama.cpp, at the same speed as dedicated mode.

**Dedicated mode** holds the same working set by the time it is ready
(23.5 GiB). During the first turn it then grows by about 20.6 GiB, all of
it `MemFree` (none in page cache). This is D-124's design, not waste:
- at the end of each turn `BackingService::Rebalance` fills the
  budget's headroom with empty physical backing handles, up to the pool's
  ceiling, so later page-ins need no driver allocation;
- the pool's handles are not catalog occupancy, and it sheds them under
  pressure or a lower budget ([decisions.md](../../decisions.md), D-124 as
  amended 2026-10-25).

So nothing here is sized for 12 slots × 262K, and no workspace is left
unfreed. Two more dedicated runs at 512- and 4,096-row chunks (`f1-mem-c512`,
`f1-mem-c4096`) peaked at 42.93 and 43.74 GiB, with the engine's RSS at most
1.91 GiB: the excess is device backing, not host memory. Dedicated mode's 2.0×
against llama.cpp is the pool's pre-created handles.

## 4. Concurrency: C1–C12

`job.sh native OUT ARTIFACT 12 4096 -- batch` and `job.sh llama OUT 12
18432 -- batch` (jobs `f1-nat-batch1`, `f1-ref-batch1`): twelve distinct
1,024-ID prompts, each first alone with its top-2 log probabilities, then
in cells of 1, 2, 4, 8 and 12 released together, 128 tokens each, greedy;
aggregate decode = Σ(tokens − 1) / (wall − the same cell's 1-token wall).

| Cell | llmpalooza (tok/s) | llama.cpp batched (tok/s) | Native vs reference | Native requests equal to solo / parted at a near-tie | Largest parting margin |
| ---: | ---: | ---: | ---: | --- | ---: |
| C1 | 11.40 | 10.93 | +4.2% | 1 / 0 | — |
| C2 | 21.27 | 18.97 | +12.1% | 1 / 1 | 0.040 |
| C4 | 39.62 | 32.06 | +23.6% | 1 / 3 | 0.040 |
| C8 | 64.71 | 46.02 | +40.6% | 1 / 7 | 0.144 |
| C12 | 74.12 | 52.08 | +42.3% | 1 / 11 | 0.144 |

Slice J1 reran C1/C2/C4 with joined prompts, as medians of five on `spark`
(`../m35-j1-qwen35-joined-prefill/`):
- C1 +2.2%, C2 +7.9% and C4 +19.3% against llama.cpp's same-session
  11.11, 19.15 and 31.78 tok/s;
- the greedy rule held in every run.

J1 and J1b did not adopt joining (`../m35-j1b-qwen35-joined-quality/`).
Slice J1c adopted it (`../m35-j1c-qwen35-joined-adopt/`): qwen35's prompt
chunks now join, at most 2,048 rows a joined step. J1c measured the same
cells against a prompts-alone arm in one binary, the median of ten runs
over two alternated jobs (one so far):
- decode joined / alone, jobs `j1c-chat-1` and `j1c-chat-2` pooled (ten
  runs an arm): C1 1.005, C2 0.997, C4 1.006;
- the greedy rule held in every run;
- this section's Q-gate passes unchanged on the adopted tree (one
  sequence, so joining cannot enter it).

The table above stands.

Every request's 128 tokens equal its solo run's or part first at a step
whose solo top-1 − top-2 margin is below the pre-registered 0.5 nats
(largest 0.144): the greedy rule holds in every cell. Batched rows change
the arithmetic's reduction order, so most multi-request outputs part at
some near-tie; llama.cpp's batched server does the same (its C4 has no
request equal to solo, largest parting margin 0.154).

## 5. Swap

[swap.sh](swap.sh) runs `llmp-runtime swap-table --pairs
qwen27:gemma3,gemma3:qwen27 --context-tokens 8192 --continue 16` (job
`f1-swap1`) with M3's Gemma 3 4B QAT, imported here from its staged GGUF to
exactly its pinned v1 ID `e6174d3acddbc922af86df7be0b3171b98dbf4d65cd317caf721c75f857ff70b`.
All 12 rows (both directions, first use and prepared, 8K and 0 context)
are exact: each B→A restored state hashes as it left (for Qwen27's 8K
state `9a00d8a8…e86a`, 704,643,072 bytes) and its 16-token continuation's
full-vocabulary logits hash equal to the unswapped continuation's. The
report's `problems` is empty. The slowest row is 2.119 s (B→A to Qwen27,
prepared, 0 context: 1.82 s of it paging in 18.96 GB at 10.4 GB/s).
Qwen27 captures and replays graphs: its 8K first-use return ran 1 step eagerly,
captured 1 graph and replayed 13; its prepared 8K return kept its graph through
the swap and replayed 15 (report rows). The end-of-run summary's "qwen27: 1
plans held, 0 graphs" (`table.log`) is the harness's own order, not a defect:
in the second pair Qwen27 is only ever B, whose first-use row drops its plans
and graphs by design (`swap-table`: "the incoming model's plans and graphs
dropped"), and B's single first output is one use of its shape, while the
runner captures on a shape's second use (`src/engine/model_runner.h:173`).
The serving runs capture normally: the 32K speed run ended with 8 graphs
held, 138 replayed steps against 4 eager and 1 capturing (`f1-nat-mem1`'s
`serving final` line); the first speed run held 10.

## 6. Long context

`job.sh native OUT ARTIFACT 1 262144 -- long --length 262080 --gen 16`
(job `f1-nat-long1`): one literal completion of 262,080 prompt IDs (the
207,836 corpus IDs, repeated) plus 16 generated tokens, at the trained
context of 262,144 configured, completed with `finish_reason` length in
**551.0 s** (475.6 tok/s over the whole prompt; 3.66 GiB workspace at this
context). The node's MemAvailable fell by at most 75.68 GiB from before the
runtime started; that includes the dedicated pool's empty handles (section 3). The architecture's floor at this context is the 16
full-attention layers' F16 K/V, 64 KiB a token (16 GiB at 262,144); the 48
GDN layers hold fixed state.

llama-server at the same settings (`-c 262144 -np 1`, job `f1-ref-long1`)
did not finish the same prompt inside the 600 s job: its log shows 249,856
of 262,080 prompt tokens after 574.15 s (435.2 tok/s cumulative) when the
supervisor stopped it. No reference output exists for this length, so the
generated tokens are not compared.

## 7. Chat template

The GGUF's `tokenizer.chat_template` (8,952 bytes) has SHA-256
`c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`, byte
for byte the Qwen3.8 Flash Next template. The chat route therefore
renders it with the native `qwen3.8-flash-next` renderer, chosen by hash
(`src/chat/chat.cc`). `Qwen38DenseGgufModelsTest` checks the hash and the
choice on the archived GGUF. That renderer is held to transformers'
rendering of this template on the 21-case fixture
`tests/unit/data/chat/qwen3.8.json` (tools, tool results, thinking on and
off, reasoning effort, error cases) by `chat_test`'s
`Qwen38.MatchesItsTemplateOnEveryFixture`, which passed in job
`f1-template` (the job itself ends with rc 1: `template.sh` exits non-zero
because llama.cpp differs on the 4 cases below).

**llama.cpp against the same fixture** ([template.sh](template.sh),
[apply_template.py](apply_template.py), job `f1-template`).
llama-server (`--jinja`, the pinned v0.6.0 image) renders each non-error
case through `/apply-template` and tokenizes the result through
`/tokenize`. 14 of the 18 cases equal transformers' text and IDs. The 4
that differ are llama.cpp's own behavior, not the template's:

| Case | Cause |
| --- | --- |
| `multi-turn-ending-assistant`, `preserve-thinking-off` | llama-server leaves a trailing assistant message open for continuation; the fixture's `<\|im_end\|>\n` is missing |
| `whitespace-trim` | llama.cpp's `trim` keeps `U+3000` and `U+001C`, which Python's `str.strip` (the template's semantics) removes |
| `unicode-content` | Text equal; IDs differ (its tokenizer, see below) |

**The runtime's tokenizer** ([tokenize_native.py](tokenize_native.py),
job `f1-tokenize`). Each fixture text is echoed through a literal
completion with `return_tokens_as_token_ids`. The runtime's IDs equal
transformers' on 17 of 18 cases. The exception is `unicode-content`, whose
input is not NFC: transformers' `tokenizer.json` NFC-normalizes it, but the
GGUF's tokenizer carries no normalizer, so llmpalooza (from position 57)
and llama.cpp both tokenize the raw code points, and both differ from
transformers there. Whether llmpalooza's IDs equal llama.cpp's on that case
was not recorded.

## Files

- [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json): the governing bounds (R0 format), written before the runs.
- [qgate.sh](qgate.sh): the governing correctness run with R0's `logits.py` (prompts, reference, native, compare), and its geometry variants.
- [variance.py](variance.py): each engine's own variance against the governing depth dumps.
- [prereg.json](prereg.json): the first pass's bounds and the speed/concurrency rules, written before any run.
- [collect_reference.cc](collect_reference.cc), [run.sh](run.sh): the corpus tokenization (`prepare`), the first pass's scoring, and the llama.cpp bench/server modes.
- [native.py](native.py): the native side (the first pass's `score`; `serve` while a command runs).
- [compare.py](compare.py): the first pass's pairing against prereg.json.
- [bench.py](bench.py), [job.sh](job.sh): speed, concurrency and long-context client and job wrapper.
- [swap.sh](swap.sh): the swap table.
- [template.sh](template.sh), [apply_template.py](apply_template.py), [tokenize_native.py](tokenize_native.py): the chat-template and tokenizer checks.
- [bounds-depth-v2.json](bounds-depth-v2.json): the v2 depth bounds (section 2's derivation).

Raw outputs stay on `spark-b` under `~/.local/share/llmp/m35-f1/`
(`r0q/` for the governing dumps and reports, `ref-*`, `nat-*`, `cmp-*.json`,
`swap1/`), outside Git.
