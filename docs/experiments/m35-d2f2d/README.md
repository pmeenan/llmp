<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-2d: Gemma 4 prefill chunk outside its qualified envelope (M3.5, 2026-11-19)

D2f-2b left Gemma 4 26B-A4B EXL3 prefill at 0.12-0.46x of ExLlamaV3 beyond 8,192 tokens of
context, because that configuration took a 128-row prompt chunk. This slice found why, took the
engine's measured chunk, and re-measured everything after F8b (the fused EXL3 MoE prefill) and
RingW (window-sized rings), which both landed in between. Harness: [run.sh](run.sh) (modes and
data layout), [summarize.py](summarize.py), [exl3_prefill_ops.py](exl3_prefill_ops.py),
[long_bounds.py](long_bounds.py); pre-registration: [prereg.json](prereg.json),
[addendum](prereg-addendum.json), [addendum 2](prereg-addendum2.json) (this round's cells),
[addendum 3](prereg-addendum3.json) (the long quality cell). Aggregates:
[speed-summary.json](speed-summary.json), [census/](census).

## 1. Why 128 rows

A model's prompt chunk is its serving recipe's `prefill_rows` unless a qualified envelope's policy
rule names one (`runtime/model_settings.cc`). The Gemma 2, 3 and 4 recipes carried `prefill_rows =
128` from the retired scalar bounded runners; no one had measured it on the component engine. Gemma
4's qualified rules (GGUF approvals, context at most 8,192 and four owners) name 1,024 / 256 / 512
rows, so only configurations outside them took the 128: every Gemma 4 artifact at a context above
8,192 or more than four owners, the EXL3 artifacts included. It was a leftover recipe constant, not
a planner fallback and not a bound on what is correct: the state layout's real bounds
(`StagePrefillRows`, RE-037) cap any chunk at Setup.

The change: a recipe that names no `prefill_rows` takes the engine's measured default
(`spec::kDefaultServingRecipe`, 4,096 rows); Gemma 4's recipe drops its 128. Gemma 2 and 3 keep
theirs: their post-RingW speed and a quality gate against llama.cpp are not measured here
(`qgate-gemma.sh` is ready; open). Qualified envelopes, and every other family, resolve the same
chunk as before (`run.sh settings main|new`: only Gemma 4's chunk outside its envelope differs).

## 2. Correction to the premise

D2f-2b measured 290 tokens/s at 128 rows. Main now does 1,366-1,553: F8b's fused MoE prefill (its
row windows) removed most of the per-step cost that made small chunks lose. So the question
became how much a wider chunk still gains, and whether the 2,048-token gap to ExLlamaV3 was real.

## 3. Speed (spark, `d2f2d2-speed`, `--gpu`, page cache dropped before every start)

Arms: main 22bc161d's refbuild against this tree, both spark-native; context 40,960; C1 cold
prompts; per cell prefill tokens/s median [min-max] over 6 runs for 512, 2,048 and 8,192 (two
starts of 3 repeats an arm, alternated main-new-new-main on g41, new-main-main-new on g254) and 2
runs for 16,384 and 32,768 (one start an arm in g254, two starts of new on g41). ExLlamaV3
v1.6.6, same IDs, 3 repeats at each depth.

| model, prompt | main (128 rows) | new (4,096) | new/main | ExLlamaV3 | new/ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| g41 512 | 1,460 [1,439-1,488] | 1,974 [1,958-2,002] | 1.35 | 690 [677-1,084] | 2.9 |
| g41 2,048 | 1,483 [1,453-1,499] | 2,456 [2,442-2,460] | 1.66 | 2,423 [805-2,500] | 1.01 |
| g41 8,192 | 1,461 [1,443-1,473] | 2,371 [2,360-2,379] | 1.62 | 1,451 [1,449-1,454] | 1.63 |
| g41 16,384 | 1,422 [1,422-1,423] | 2,282 [2,280-2,286] | 1.60 | 2,001 [1,859-2,028] | 1.14 |
| g41 32,768 | 1,366 [1,365-1,366] | 2,052 [2,049-2,057] | 1.50 | 2,096 [2,049-2,171] | 0.98 |
| g254 512 | 1,554 [1,533-1,572] | 1,989 [1,954-2,005] | 1.28 | 715 [618-1,106] | 2.8 |
| g254 2,048 | 1,582 [1,570-1,591] | 2,392 [2,387-2,402] | 1.51 | 2,480 [878-2,529] | 0.96 |
| g254 8,192 | 1,561 [1,558-1,565] | 2,314 [2,305-2,317] | 1.48 | 1,552 [1,419-1,576] | 1.49 |
| g254 16,384 | 1,529 [1,526-1,531] | 2,235 [2,233-2,236] | 1.46 | 1,908 [1,852-1,939] | 1.17 |
| g254 32,768 | 1,457 [1,456-1,457] | 2,019 [2,018-2,019] | 1.39 | 2,131 [2,108-2,156] | 0.95 |

- **prefill_pass** (>= 1.05x with ranges apart) in all ten cells; **decode_pass**: C1 decode of the
  64 tokens after each prefill, new/main 0.983-1.017 (medians; ranges overlap where below 1);
  **memory_pass**: peak MemAvailable drop +1.0 GiB (g41, 34.2 to 35.2) and +1.1 GiB (g254).
- Against ExLlamaV3: every cell at least 0.95x (D-085's 0.90x); the 2,048-token gap of D2f-2b
  (0.79-0.84x) is closed (1.01x g41, 0.96x g254). ExLlamaV3's own 512- and 2,048-token runs
  scatter widely (first repeats at a shape are slow); its medians are used, ranges shown.
- **In-envelope cells are unchanged by design.** At the default context (8,192) Gemma 4 takes its
  rule's 1,024 rows. Main's 1,024-row prefill is already as fast as 4,096 (new/main 0.987-1.020 at
  512, 2,048 and 6,144 on both models, `d-*` runs), so a wider chunk there fails the speed-feature
  rule (>= 1.05x) and the rule's rows stand. The EXL3 artifacts keep them.
- **Chunk sweep** (g41, prompt 16,384, 2 runs each): 2,048 rows 2,321, 4,096 2,285, 8,192 2,242,
  16,384 2,093 tokens/s (peak 34.4, 34.9, 36.1, 38.9 GiB). Nothing beats the default 4,096 by 5%
  (2,048 by 1.6%), so the engine default stays; no per-model constant.

## 3b. Gemma 4 GGUF outside its envelope (the same recipe change)

`d2f2d2-gguf`, context 40,960 (so the 26B/31B approvals' rules do not apply), two starts an arm,
alternated, prefill tokens/s median [min-max]:

| model, prompt | main (128 rows) | new (4,096) | new/main |
| --- | --- | --- | --- |
| 26B-A4B Q4_K_M 512 | 1,346 [1,300-1,359] | 2,778 [2,767-2,813] | 2.06 |
| 26B-A4B 2,048 | 1,370 [1,354-1,376] | 3,922 [3,772-3,965] | 2.86 |
| 26B-A4B 8,192 | 1,355 [1,341-1,356] | 3,864 [3,837-3,882] | 2.85 |
| 31B UD-Q4_K_XL 512 | 729 [703-734] | 774 [770-777] | 1.06 |
| 31B 2,048 | 718 [714-727] | 830 [824-834] | 1.16 |
| 31B 8,192 | 687 [686-690] | 764 [763-766] | 1.11 |

Prefill passes in all six cells; peak memory +2.1 GiB (26B) and +3.0 GiB (31B), inside
max(2 GiB, 10%). Decode after prefill is not a clean comparison on GGUF: history-copy speculation
is on there (`history_rows` 7), so a prompt window's decode rate is its acceptance, which moves
with the greedy continuation (31B: 15 tokens/s without hits, 50 with). Per window the two arms
agree where the text agrees (31B at 2,048 and 8,192: 15.2-29.5 against 15.5-29.2) and differ where
a near-tie flipped (31B at 512: 50.3 against 14.4); the EXL3 cells, which have no history
speculation, are the clean decode check (section 3). The quality gate for the changed chunk is
J3's `Gemma4WideServingGpu` (section 6).

## 4. Census at 2,048 tokens against ExLlamaV3 ([census/](census))

Native: nsys, one 2,048-row chunk, the last kernel burst (run.sh `nsys-prefill`). ExLlamaV3:
`exl3_prefill_ops.py` (CUDA events around its modules, and a torch.profiler kernel table; its
torch.profiler run is not a wall time, DtoH syncs dominate it).

| g41, 2,048 tokens | native | ExLlamaV3 |
| --- | --- | --- |
| prefill wall | 818 ms (kernels busy 817) | 819-845 ms (`exl3-speed`); kernels busy about 647 ms |
| routed experts, `exl3_moe_kernel` | 485 ms, 29 calls, 59% | 154 ms, 58 calls |
| reconstruct + grouped GEMM tier | 53 ms (CUTLASS, 117 calls) | 70 ms batched reconstruct + 69 ms CUTLASS |
| attention | flash 17 + FA2 15 ms | `_paged_attn_prefill` 31 ms |

g254 shows the same split (ours 504 ms in `exl3_moe_kernel`, ExLlamaV3's 151 ms plus 33 ms batched
reconstruct and 67 ms CUTLASS). So wall parity hides a kernel gap: ExLlamaV3 sends heavy experts
(128 rows each at 2,048 tokens) through batched reconstruction and a GEMM, and only the light ones
through the fused kernel; ours sends every routed pair through the fused kernel, 0.82 s of busy
time against about 0.65 s, with ExLlamaV3's launch gaps making up the difference. **Open lead
(D2f-2e):** a heavy-expert tier in F8b's dispatch, by measured rows an expert; at most about 1.25x
at 2,048 tokens. Not built here: the end-to-end gap is closed, and the dispatch is F8b's.

## 5. Quality

Pre-registered (prereg.json "quality", addendum 3): the turn-format truth-spread cells against
transformers BF16 sdpa, bounds unchanged from D2f-2 (g41 0.194 / 90 / 0.912%, g254 0.485 / 515 /
2.169%), at the default chunk, 2,048 and 4,096 rows; and the long cell (a 4,608-ID document, so a
4,096-row chunk is really thousands of rows), whose bounds follow D3b's rule over ExLlamaV3's own
chunk geometries against the same truth, written before any native dump.

All on spark (`d2f2d2-q3`, `--gpu-functional`), the final tree's native build; reports in
[quality/](quality), bounds [bounds-g41-long.json](bounds-g41-long.json),
[bounds-g254-long.json](bounds-g254-long.json).

Turn-format truth-spread cells (5,115 targets), mean |dNLL| / hard mismatches / PPL change against
transformers BF16 sdpa; the default chunk, 2,048 and 4,096 rows give bit-identical dumps here,
because the prompts are at most 1,035 IDs and each is one chunk in all three:

| model | native new | bound (D2f-2, unchanged) |
| --- | --- | --- |
| g41 4.10 bpw | 0.1853 / 83 / -0.643% | 0.194 / 90 / 0.912% |
| g254 2.54 bpw | 0.4811 / 505 / +1.442% | 0.485 / 515 / 2.169% |

Both pass; g254's mean is 0.0008 above D2f-2b's 0.4803 high (F8b's arithmetic landed since) and
inside the bound.

Long cell (4,607 targets, one 4,608-ID corpus document in plain scoring, g41 and g254; a 4,096-row
chunk is then 4,096 real rows). Bounds by D3b's rule over ExLlamaV3's arms (512- and 2,048-token
cached forwards, one uncached forward) against the truth, written before any native dump: g41
0.8865 / 928 / -3.21%, 0.8959 / 907 / -1.06%, 0.8886 / 909 / +0.30% give 1.12 / 2,784 / 6.42%;
g254 1.529 / 1,634 / +5.95%, 1.532 / 1,629 / +8.43%, 1.521 / 1,620 / +7.26% give 1.915 / 4,902 /
16.85%. Raw text on an instruction-tuned, quantized model is far from the BF16 truth in every
engine (RE-056), so these bounds are wide: the cell can only catch a defect larger than the
quantization error itself. Native, mean |dNLL| / hard / PPL change:

| model | 128 rows (main's chunk) | default 4,096 | one 8,192-row chunk | bound |
| --- | --- | --- | --- | --- |
| g41 | 0.8758 / 911 / -1.53% | 0.8712 / 890 / +0.16% | 0.8712 / 893 / -0.59% | 1.12 / 2,784 / 6.42% |
| g254 | 1.5353 / 1,627 / +3.96% | 1.5289 / 1,616 / +6.29% | 1.5213 / 1,616 / +6.24% | 1.915 / 4,902 / 16.85% |

All within every bound, and the wider chunks are as close to the truth as 128 rows or closer on
the mean and mismatch axes. Not run: the GGUF Gemma 4 gate below is a separate job
(section 6).

## 6. Checks

Done, on spark, the final tree (main 22bc161d plus this slice), spark-native:

- Targeted unit tests `d2f2d2-b3`: `MappingTest|ModelSettings|Gemma2ChatAssets`, 83 of 83 (the
  updated Gemma 4 chunk expectations in `model_settings_test.cc`: 4,096 outside the envelope, the
  rules' 1,024 / 256 inside).
- `python3 tools/llmp_boundaries.py`: 0 problems; clang-format clean on the changed C++.
- Settings check (`run.sh settings main|new`, then `settings_diff.py`, which compares every value
  and every basis string over the published LLM artifacts at their defaults and at context 32,768,
  plus g41): four differences, all Gemma 4 GGUF (26B and 31B) at context 32,768: prefill_chunk 128
  to 4,096, its basis "bounded Gemma runner envelope; uncalibrated" to "the engine's default,
  measured on a GB10 (outside a qualified Gemma envelope)". Gemma 2 and 3 (their own 128 rows)
  are unchanged in value and basis (review fix; unit test
  `Gemma2And3KeepTheirOwnRowsWithAnUncalibratedBasis`). An earlier draft of this section said the
  only change was the value; the basis moved too, and Gemma 2/3 had briefly claimed a GB10
  measurement they never had.
- Review fixes: `LlmServingPolicy::Resolve` also clamps `max_segment_rows` by the backend's
  `max_joined_rows`, so one owner's oversized chunk (a user override of 32,768 on Gemma 4 26B GGUF)
  splits instead of failing Start; a media span wider than the bound cannot split and the composer
  refuses it with its row reason, never a kernel error (reachable only past 25,344 media rows).
  `MmqMapRows()` on spark (GB10, printed by `GgmlConstructionGpu.DeclaresTheExpertMapJoinedRowBound`):
  25,344 (99 KiB over 4 bytes a token); the earlier 24,576 was wrong.

Found by the wide gate, fixed in this slice. J3's `Gemma4WideServingGpu` (GGUF quality at context
32,768, eight owners, llama.cpp as truth) failed at server Start for 26B-A4B (31B passed): the
4,096-row chunk joined eight owners into a 32,768-row prompt step, and MMQ's `mul_mat_id` expert maps
hold 4 bytes a token in shared memory (the GB10's 99 KiB opt-in over 4 bytes a token: 25,344 tokens, `MmqMapRows()` on spark), so the setup step
was refused ("measuring a step: more tokens or selected experts than MMQ's expert maps hold"). The
128-row chunk had never joined that many rows. A refusal of a configuration that worked before is
the wrong outcome (rule 11, limits come from real resources), so the backend now declares the bound:
`BackendCapabilities::max_joined_rows` (`GgmlBackend::Capabilities`, from `MmqMapRows()`, the
current device's shared memory over 4 bytes) and `LlmServingPolicy::Resolve` folds it into
`max_prompt_step_rows`, so a joined prompt step holds at most that many rows (six owners' 4,096-row
chunks) and the rest join the next step. One owner's chunk is unchanged, so the EXL3 cells (single
owner) are untouched and were not re-timed. Unit test: `LlmServingPolicyTest.TheBackendsJoinedRowBoundCapsJoinedPromptSteps`.
The README's earlier claim that the state layout's bounds cap the chunk covered one owner's rows only.

Results (spark, final tree, `--gpu-functional --mem 90G`, job `d2f2d3-g26d`; log saved while the job
dir lasted; "v2" is the gate's own check, joined minus alone within the v1 bound plus two spreads):

| Test (context 32,768, 8 owners) | model | alone mean / p99 \|nll\| | beside 1 / 3 / 7 peers, mean | verdict |
| --- | --- | --- | --- | --- |
| JoinedPrompts | 26B-A4B | 0.791 / 4.74 | 0.599 / 0.654 / 0.784 (bound 0.834 + 2 sd) | pass, p99 4.88 at 7 peers vs 6.04 |
| JoinedPrompts | 31B | 0.432 / 3.02 | 0.415 / 0.395 / 0.402 (bound 0.837 + 2 sd) | pass, p99 2.45 vs 13.2 |
| JoinedShortPrompts | 26B-A4B | 0.634 / 3.54 | 0.606 / 0.616 / 0.677 (bound 0.759 + 2 sd) | pass, p99 3.33 vs 5.49 |
| JoinedShortPrompts | 31B | 0.259 / 2.07 | 0.221 / 0.226 / 0.241 (bound 0.482 + 2 sd) | pass, p99 1.21 vs 4.17 |

All four pass (`unit.Gemma4WideServingGpu`, 4 of 4, 932 s). `unit.Gemma4WideDecodeServingGpu` passes after
the fix too (26B-A4B and 31B, 550 s).
Also: `unit.Approvals` and `unit.LlmServingPolicyTest` pass (16 of 16 with the new test; the Approvals
recipe test now asserts the *resolved* chunk, the recipe's rows or the engine default, is nonzero).
`unit.ApprovalsModels.PublishedArtifactsAndPairsMatchTheirPinnedSpecs` fails on this tree because
pinned artifact 017caadc... (`tests/unit/data/v1_frozen/v1-ids.json`) is not in spark's store
(`file-type: the artifact root must be a directory`); it reads no code this slice changes.
Shared set on the final tree (`d2f2d3-shared`, `--shared --mem 48G`, `-LE 'models|timing'`): 100%
passed, 5,107 of 5,110 tests (rebased tree, after the review fixes); the other three are one skip (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`,
which needs the core build profile) and two disabled timing tests that carry no work. The EXL3
`models` tests (`Exl3|ComponentRunnerExl3|Exl3Trellis`) passed 17 of 17 on the tree before the
joined-row bound, which one owner's prompt never reaches.

## 7. Not done

- Gemma 2 and Gemma 3 keep 128 rows (no post-RingW speed or llama.cpp quality evidence this round).
- The heavy-expert prefill tier above.
- Gemma 4 E2B/E4B's KV-shared rings (RingW's open item) and the 31B/E2B/E4B artifacts (not EXL3
  here) are untouched.
