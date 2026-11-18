<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# RingW: sliding-window rings sized by their window

Slice RingW (M3.5, blocks D2f-2d). Pre-registration: [prereg.json](prereg.json)
(amendments A1 to A6, each written before the runs it governs).

## Cause and change

A non-chunked sliding-window ring held `pad(min(context, window + max_rows))`
cells. Once a slot's depth passed the ring, every decode step read the whole
ring while the mask hid all but the window, so decode cost grew with the
prefill chunk: Gemma 4 26B-A4B decode at 8K was 0.846x main when D2f-2d raised
the chunk from 128 to 4,096 (RE-078).

A plain window ring (`attention.dense`) now holds its window and a slack of
`min(max_rows, max(kRingSlackRows = 1,024, span_rows))` (`model::RingSlackRows`;
`span_rows` is the stage's widest bidirectional span, D-129's media rows, 1,120
for Gemma 4 vision). A segment of more rows than `cells - window` whose reads
wrap stores, then attends, one sub-segment at a time (`attention.cc` Emit and
Reference, `StepContext::SubStoreCells`/`SubMask`). A sub-segment's mask without
spans is built by the device causal-ring producer from its rows' positions view
(A5). A segment whose reads do not wrap attends as one part, its mask bounded by
the ring's capacity. Spans keep host masks, and a prompt chunk ends before a
span that would cross a sub-segment's end (`PromptSession::PlanRows`). A verify
of more rows than a ring's sub-segment is refused when the model is built.
KV-shared rings (Gemma 4 E2B/E4B) keep window + chunk.

## Slack: 512 failed, 1,024 passed (A4, A5)

The first slack, 512, cost prefill at chunk 4,096. Host-built sub-segment
masks explained part of it (A4: about 2% even in a ring that does not wrap).
A5 moved those masks to the device producer and measured both slacks again on
spark: main `011a5bd1` against slack 512 and slack 1,024, ABCCBA, 6 runs of 3
per arm and cell, page cache dropped before every server start.

| Model | Chunk | Depth | 512 prefill | 1,024 prefill | 1,024 decode | Peak GiB main / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| g41 (Gemma 4 26B-A4B EXL3 4.10) | 1,024 | 2,048 | 0.994x | 1.002x | 0.997x | 33.65 / 33.79 |
| | 1,024 | 8,192 | 0.997x | 0.999x | 1.004x | |
| | 4,096 | 2,048 | 0.972x | 0.994x | 1.018x | 36.15 / 34.99 |
| | 4,096 | 8,192 | 0.981x | 0.998x | **1.144x** | |
| gemma26 (Gemma 4 26B-A4B GGUF) | 1,024 | 2,048 | 0.996x | 1.003x | 0.998x | 35.80 / 35.78 |
| | 1,024 | 8,192 | 0.992x | 0.998x | 1.008x | |
| | 4,096 | 2,048 | **0.968x FAIL** | 1.003x | 1.177x | 38.03 / 36.77 |
| | 4,096 | 8,192 | 0.978x | 1.003x | 0.960x (ranges overlap) | |
| gemma3 (Gemma 3 4B QAT) | 1,024 | 2,048 | 0.991x | 0.998x | 0.992x | 7.37 / 7.44 |
| | 1,024 | 8,192 | 0.995x | 1.003x | 0.995x | |
| | 4,096 | 2,048 | **0.956x FAIL** | 0.992x | 0.969x (ranges overlap) | 8.71 / 8.03 |
| | 4,096 | 8,192 | 0.973x | 0.996x | **1.108x** | |

Ratios are medians of new over main (pass: >= 0.97, or overlapping
[min, max] ranges). Full numbers: [speed-a5b-s1024.json](speed-a5b-s1024.json),
[speed-a5b-s512.json](speed-a5b-s512.json). At chunk 1,024 a 1,024 slack gives
the same ring as main, so the peak differences there are run-to-run spread
(main 33.63-33.65 GiB, slack 1,024 33.58-33.79 on g41). The gemma26 alias
decodes with its assistant drafter, so its decode ranges are wide (main 48-62
tok/s at 8K, chunk 4,096). Slack 1,024 is the smallest slack whose every cell
passed, so `kRingSlackRows = 1024`.

## Gemma 2 and gpt-oss at slack 1,024 (A6)

spark-b, main new new main, 3 repeats each. gpt-oss ran against refbuild
`987ef692` (this tree rebased on it). StableID then resealed the stores, and
builds older than `b4643c10` cannot open them, so Gemma 2 ran after a rebase
onto `d806e2c7` against that commit's refbuild.

| Model | Chunk | Depth | Prefill | Decode | Peak GiB main / new |
| --- | ---: | ---: | ---: | ---: | --- |
| gpt-oss-120b MXFP4 | 1,024 | 2,048 | 1.004x | 0.998x | 114.20 / 113.96 |
| | 1,024 | 8,192 | 1.001x | 1.010x | |
| | 4,096 | 2,048 | 0.995x | 1.016x | 114.20 / 114.15 |
| | 4,096 | 8,192 | 0.998x | 1.032x | |
| Gemma 2 2B Q8_0 (context 8,192) | 1,024 | 2,048 | 0.997x | 1.001x | 8.11 / 8.12 |
| | 1,024 | 6,144 | 0.999x | 1.000x | |
| | 4,096 | 2,048 | 1.010x | 1.010x | 9.05 / 8.56 |
| | 4,096 | 6,144 | 1.002x | 1.002x | |

Summary: [speed-a6.json](speed-a6.json).

## Quality

Correctness evidence rests on Gemma 2, Gemma 3 and gpt-oss: their bounds are
tight enough to see an attention error over a wrapped ring. Gemma 4 26B and 31B
bounds are loose (llama.cpp's own spread on those GGUFs is wide), so those two
cells show only the absence of a gross failure.

Teacher-forced against llama.cpp on the same GGUF (`qgate-gemma.sh`, A2's
bounds written from llama.cpp's spread before any native run) and gpt-oss
against the exact FP32 forward on its GGUF's weights
(`m35-gpt-oss-120b/bounds-forward-ggufw-depth.json`, reference
`7f2595ab…`). Chunk 4,096 (Gemma 3 3,584), prompts past every window ring.
Values are mean |dNLL| / PPL delta / hard mismatches against their limits.

| Model | Main 4,096 | Landed tree (slack 1,024) | Limits |
| --- | --- | --- | --- |
| gemma2 2B Q8_0 | 0.0297 / 0.040% / 0 | 0.0296 / 0.020% / 0 | 0.039 / 2.0% / 1 |
| gemma3 4B QAT Q4_0 | 0.0317 / 0.145% / 0 | 0.0318 / 0.170% / 0 | 0.093 / 2.0% / 18 |
| gemma26 GGUF | 0.693 / 12.9% / 884 | 0.695 / 14.6% / 852 | 0.796 / 27.7% / 2,595 |
| gemma31 GGUF | 0.517 / 11.5% / 443 | 0.510 / 11.6% / 442 | 0.677 / 33.3% / 1,545 |
| gpt-oss-120b | n/a | 0.241 / 11.7% / 498 | 0.250 / 14.1% / 1,068 |

All pass. For gpt-oss, the slack-512 A5 binaries scored 0.221 / 7.1% / 414.
That run and this one are both draws of a score that moves by 0.37 to 0.40
between any two native configurations (m35-gpt-oss-120b README, section 4b),
and both are inside the bound. Every run: [quality-summary.json](quality-summary.json).

## Checks

- Unit, spark-b (`ringw-b9build`): GgmlLowerGemma4, ComponentsTest,
  InjectedRows and StateContract at slack 1,024, 183 of 183 passed.
  `ExpectWellFormed` now also asserts `CausalMaskFits` on every device mask.
  That is the regression test for the limit=capacity fix: the one-part case
  failed at run time (HTTP 500) while the CPU lowering accepted it.
- Shared `-LE 'models|timing'` set, spark-b (`ringw-b7unit`, slack 512 tree;
  the slack change touches only the constant): 4,985 passed. One test was
  skipped, `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, because
  the media module is built. Three timing tests are disabled.
- Models tests, spark-b, slack 1,024 (`ringw-b10func`, `ringw-b11func`):
  masked_attention, vision_serving_gemma4 (default chunk and
  `LLMP_TEST_PREFILL_CHUNK=4096`), gpt_oss, gemma_engine_serving,
  gemma_native_v1_serving, gemma4_serving, components_gemma4_models,
  component_runner_gemma4, components_models, component_runner,
  history_rows_gemma, injected_rows_gpu, verify_equivalence,
  gemma_assistant_v1 (the frozen Gemma 4 assistant digests hold at slack
  1,024: at the test's 1,024-row chunk the ring equals main's) and
  vision_serving. On the rebased tree (`ringw-b13func`), every binary passed
  except two:
  - `HistoryRowsGemmaGpu.AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible`
    fails for gemma3, gemma26 and gemma31. It fails the same way on main
    `d806e2c7`'s refbuild (`ringw-b15ab`), so the failure is in main, not in
    this change. It passed on the 987ef692-based tree.
  - `GemmaEngineGemma3Gpu.UnprovenPreparationStopsServerBeforeOwnerDestruction`
    is a death test that must be launched alone. It fails only when the whole
    binary runs first (CUDA is already up when the test forks) and passes alone
    (`ringw-b16death`).

  The skips: the video cases need `LLMP_VIDEO_G4=1`; the PDF case runs only
  with the pdf module, which is off in this profile; the E4B KV-shared verify
  case needs the unstaged E4B GGUF (RingW does not change KV-shared rings).
- The quality gates were rerun on the rebased tree (tag `final1024r`): the
  Gemma 2, 3, 26 and 31 scores are identical to the pre-rebase ones above.
  The gpt-oss gate could not be rerun there. Its artifact lives only in
  m35-f4's private store, which StableID did not reseal, and a post-StableID
  build cannot open it. Its result above comes from the slack-1,024 build on
  `987ef692`, where the RingW code is the same as on the rebased tree.
