<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 F66: Mistral Small 4's multi-row verify on its other formats

**Question (M6 fix batch 10, F56's follow-up):** F56 held Mistral Small 4
MXFP4_MOE's history-copy verify (decode and 8- and 16-row verify steps) on
quality against llama.cpp's one-row truth. Do the other archived formats
(UD-Q4_K_XL GGUF, EXL3 2.03/3.03/4.03 bpw, NVFP4) hold the same way?

**Method:** F56's (its [report](../m6-f56-mistral4-verify/README.md) section
4): over the same 1,024 teacher-forced IDs (BOS and the reference corpus's
first 1,023), llmpalooza's one-row decodes and its 8- and 16-row verify steps
are scored against each format's reference truth: mean |dNLL| of the next ID
and hard argmax changes (the truth's top-1 margin above 0.5 nat). Bounds are
the largest of the reference's own multi-row geometries against its truth,
read from the golden. Test `Mistral4VerifyQualityGpu` (label `models`),
parameterized by format, each case skipping while its artifact is absent.

- **GGUF UD-Q4_K_XL:** llama.cpp v0.6.0 (`llmp-llamacpp-reference:20261103`)
  on F8's Mistral-arithmetic metadata arm, one row a decode (truth) and 8, 16
  and 512 rows a decode (`tools/reference/mistral4_verify_golden.sh`,
  `VARIANT=UD-Q4_K_XL`).
- **EXL3:** ExLlamaV3 stock (`llmp-exl3-reference`, the reference F8 held the
  EXL3 artifacts against), one token a cached forward (truth), 8 and 16 tokens
  a cached forward and one uncached forward of all 1,024
  (`tools/reference/mistral4_verify_exl3_golden.sh`).
- **NVFP4:** vLLM (`llmp-vllm-reference:20261207`, the comparator M3.10
  measured the NVFP4 artifact against) on the same checkpoint
  (`mistralai/Mistral-Small-4-119B-2603-NVFP4@084d6258`, Mistral format, so
  its plain softmax scale), `prompt_logprobs` with the scheduler capped at N
  tokens a forward (`tools/reference/logits_vllm.py --chunk N`): one token a
  forward over its paged cache (truth), 8 and 16, and the whole sequence in
  one forward (`tools/reference/mistral4_verify_vllm_golden.sh`). No BF16 or
  FP8 source weights are archived; this is the one-row truth on the same
  weights from an independent engine.

Host `spark-b` (GB10), main `48fcc2628` (measured on `e2b89918b`; patch rebased onto `0dd43ff8e`) plus this batch, `spark-native`
narrowed to sm_121. All runs `--gpu-functional`; checkpoints staged on
`spark-b` (`m6-fb10-stage`), artifacts imported into its default store. The
five goldens score the same 1,024 IDs (llama.cpp's tokenization of the
passage through the UD-Q4_K_XL GGUF equals F56's, and the EXL3 runs read F56's
IDs directly: the exports share Mistral's tokenizer).

## 1. The references' own spread against their truth (bounds)

Over the 1,023 targets; hard = argmax differs where the truth's margin exceeds
0.5 nat. The test's bounds are each format's largest row (in bold).

| Format | Reference geometry | mean \|dNLL\| | argmax differs | hard |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | llama.cpp 8 rows | 0.1006 | 43 | 1 |
| | 16 rows | 0.1131 | 52 | **4** |
| | 512 rows | **0.1163** | 44 | 4 |
| EXL3 2.03 | ExLlamaV3 8 tokens | 0.0572 | 36 | 1 |
| | 16 tokens | 0.0598 | 35 | 1 |
| | uncached, all 1,024 | **0.1067** | 53 | **2** |
| EXL3 3.03 | 8 tokens | 0.0674 | 36 | 2 |
| | 16 tokens | 0.0687 | 38 | 1 |
| | uncached | **0.1110** | 50 | **3** |
| EXL3 4.03 | 8 tokens | 0.0647 | 34 | **3** |
| | 16 tokens | **0.0658** | 31 | **3** |
| | uncached | 0.0643 | 40 | **3** |
| NVFP4 | vLLM 8 tokens a forward | **0.2549** | 121 | 21 |
| | 16 tokens | 0.2493 | 123 | 19 |
| | whole sequence | 0.2533 | 130 | **27** |

Jobs: `m6-fb10-ggufref` (llama.cpp, 13 min), `m6-fb10-exl3ref` (ExLlamaV3,
1.5-2.3 min a rate), `m6-f66-analysis2` step 1 (vLLM, 10 min for the four
geometries). vLLM's geometries sit far apart (0.25-0.28 between any two) yet
score the text alike (mean NLL 2.597-2.607): the checkpoint declares FP4
input activations (W4A4), which vLLM quantizes per forward.

The UD-Q4_K_XL and EXL3 4.03 goldens were regenerated for section 5's
`mean_nll` (`m6-f66-regen`). llama.cpp reproduced every row exactly.
ExLlamaV3 reproduced its one-token truth and uncached dumps bit for bit
(same SHA-256), but not its 8- and 16-token cached forwards: the first run
measured 0.0580 / 35 / 0 and 0.0611 / 30 / 2, the second (above, now the
golden) 0.0647 / 34 / 3 and 0.0658 / 31 / 3. Its chunked geometries vary run
to run by about as much as the gap the gate is asked to resolve.


## 2. llmpalooza against the truth

`Mistral4VerifyQualityGpu` on `spark-b` under `--gpu` (jobs `m6-f66-gputest1`,
`-gputest2`, and `-gputest4` after the RE-147 fix, every aggregate identical; artifacts UD-Q4_K_XL `95ca772e…`, EXL3 `c6936380…`, `40f14dee…`,
`b322f515…`, NVFP4 `ec926e8d…`, the NVFP4 re-import by this tree reproducing
its M3.10 ID); mean |dNLL| / hard:

| Format | decode | verify 8 | verify 16 | bound (mean / hard) | result |
| --- | --- | --- | --- | --- | --- |
| MXFP4_MOE (F56's golden) | 0.0969 / 3 | 0.0981 / 3 | 0.1023 / 5 | 0.1947 / 21 | pass |
| UD-Q4_K_XL | 0.1065 / 0 | 0.1081 / 2 | **0.1170** / 2 | 0.1163 / 4 | verify 16 misses agreement (0.6% over); passes the quality re-gate (section 5) |
| EXL3 2.03 | 0.0615 / 0 | 0.0554 / 1 | 0.0643 / 1 | 0.1067 / 2 | pass |
| EXL3 3.03 | 0.0662 / 1 | 0.0653 / 0 | 0.0731 / 3 | 0.1110 / 3 | pass |
| EXL3 4.03 | **0.0664** / 0 | 0.0609 / 0 | 0.0586 / 0 | 0.0658 / 3 | decode misses agreement (0.9% over the regenerated bound; 3.3% over the first run's 0.0643); passes the quality re-gate (section 5) |
| NVFP4 | 0.2153 / 11 | 0.2126 / 12 | 0.2083 / 9 | 0.2549 / 27 | pass |

**The EXL3 cases did not start** before this batch (`binding a step: the gate
trellis overlaps the gate suh`). The cause was the test, not serving: its
scripted runner left `RunnerConfig::split_expert_parts` off, which serving
always sets (`runtime/component_build.cc`), so EXL3's trellis parts (and
NVFP4's codes and scales) were not bound through their arrays' slab
addresses and pitches; it also keyed weight places by weight alone, so every
part of a multi-part weight resolved to its first part. Serving's
`llmp_verify_equiv_check` bound and ran 2.03 at 8 and 16 rows
(`m6-f66-exl3-test2`). The test now sets the flag and keys places by
(weight, part role), as `ComponentHold::place` does; Gemma 4's runner test
had the same two gaps and takes the same fix (RE-146).

## 3. The two near misses are the geometry noise, not a defect

Per target, llama.cpp's four geometries (re-scored, `m6-f66-analysis2`,
bit-identical to the golden's truth) and llmp's decode and 8- and 16-row
verify (`llmp_verify_equiv_check --dump`, serving's build path; its
aggregates equal the test's), on UD-Q4_K_XL; pairwise mean |dNLL|:

| | llama 1 | llama 8 | llama 16 | llama 512 | llmp decode | llmp 8 | llmp 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llama 1 (truth) | — | 0.1006 | 0.1131 | 0.1163 | 0.1065 | 0.1081 | 0.1170 |
| llama 8 | | — | 0.1146 | 0.1117 | 0.1090 | 0.1092 | 0.1112 |
| llama 16 | | | — | 0.1006 | 0.1064 | 0.1050 | 0.1021 |
| llama 512 | | | | — | 0.1141 | 0.1118 | 0.1110 |
| llmp decode | | | | | — | 0.0941 | 0.0927 |
| llmp 8 | | | | | | — | 0.1007 |

Any two geometries of either engine sit 0.093-0.117 apart; llama.cpp's own
8 and 16 rows are 0.1146 apart. llmp at 16 rows is closer to llama.cpp at 16
rows (0.1021) than llama.cpp's 16 rows are to its truth. The per-target
|dNLL| is heavy-tailed (median 0.047, p99 0.79, the top 50 of 1,023 targets
carry 30% of the sum in both engines), and a paired bootstrap of llmp 16's
excess over llama.cpp 512 against the truth gives +0.0007, 95% CI [−0.0097,
+0.0110]. On quality, the text's mean NLL is 2.5798 (llmp 16) and 2.5802
(decode) against llama.cpp's 2.5772-2.5930 (its truth 2.5930). EXL3 4.03 is
the same picture: ExLlamaV3's own geometries sit 0.058-0.071 apart (8 tokens
against uncached 0.0706), llmp's decode 0.0664 from the truth, standard error
of a mean |dNLL| about 0.003. With three reference geometries the largest
distance to the truth bounds a fourth draw of the same spread only about
three times in four.

No per-op diff was run: there is no direction to chase, since llmp's 16-row
rows are not farther from llama.cpp's 16-row rows than llama.cpp's
geometries are from each other. The orchestrator ruled (rule 11: the bound
measures agreement, so re-gate on quality before refusing) and the quality
re-gate of section 5 was pre-registered, then run.

## 4. Drafter acceptance by format

`llmp-runtime chat`, the EAGLE drafter (`mistralai/…-eagle@9a8ea22d`,
artifact `7e52b5cb…`), `history_rows = 0` (EAGLE drafts only), greedy, one
slot, four fixed prompts (code, prose, a list, a translation), 256 tokens
each, fresh turns (`m6-f66-next2`; scratch script). Totals over the four:

| Format | drafted | accepted | acceptance | tokens/step | tok/s |
| --- | --- | --- | --- | --- | --- |
| MXFP4_MOE | 596 | 444 | 0.745 | 2.49 | 53.3 |
| UD-Q4_K_XL | 642 | 468 | 0.729 | 2.61 | 51.6 |
| NVFP4 | 659 | 522 | 0.792 | 2.98 | 47.7 |
| EXL3 2.03 | 726 | 514 | 0.708 | 2.95 | 80.0 |
| EXL3 3.03 | 582 | 437 | 0.751 | 2.70 | 68.6 |
| EXL3 4.03 | 658 | 491 | 0.746 | 2.73 | 60.1 |

NVFP4 (Mistral's own release, which EAGLE ships beside) accepts most; the
other five sit at 0.71-0.75, within the few points repeats move. No format
is clearly worse.

EXL3 3.03 is from `m6-f66-fix303` (after the fix below); the others from
`m6-f66-next2`. Repeats differ by a few points: 2.03 measured 703 / 511
(0.727, 2.93 tokens a step, 78.6 tok/s) in `m6-f66-dbg303c`, since which
products serve a step is measured at startup and greedy text follows the
arithmetic.

**EXL3 3.03 with the drafter refused at startup** in 3 of 11 starts
(`measuring a step: selected product activation dimensions or strides
differ`). A one-row per-head MLA product's input view carries the parent's
row pitch on its one-element row axis in the IR descriptor and the packed
pitch in the backend tensor; the selected products' stride check compared
that unused stride, and the product's implementation is a measured choice,
so it refused only when the selected template won. The check now compares
live axes only (selected products, I16 and FP8 rows prepare, and the
grouped router's token IDs, now addressed by their own `ids_stride`; RE-147), with a
unit test that fails on the old check; 12 of 12 starts then ran.

## 5. Quality re-gate (pre-registered 2026-12-18, before any re-run)

The bound above measures agreement with one engine's one-row arithmetic.
Under AGENTS.md rule 11 ("before refusing on a failed gate, re-gate on
quality if it measured agreement"; closer to truth than the reference
passes), an arm (decode, verify 8, verify 16) of a format that misses the
agreement bound (mean |dNLL| or hard changes) is re-gated on quality against
the corpus's actual next IDs. The agreement bound is unchanged and still
reported; the re-gate can only rescue a miss. The arm passes only if both
hold:

- **(a) Mean NLL within the reference's own spread.** Its mean NLL of the
  next ID over the 1,023 targets is at most the largest mean NLL among the
  reference's recorded geometries (llama.cpp 1, 8, 16 and 512 rows for the
  GGUFs; ExLlamaV3 1, 8 and 16 tokens a cached forward and the whole
  sequence uncached for EXL3; vLLM likewise for NVFP4). Below the smallest
  also passes: it predicts the text better than every reference geometry.
- **(b) No significant excess over the truth.** Per target t, excess
  e(t) = NLL_llmp(t) − NLL_truth(t) (the truth is the one-row reference
  row). Paired bootstrap of mean e: 10,000 resamples of the 1,023 targets
  with replacement, indices from `std::mt19937_64` seeded 20261218 taken
  modulo 1,023; the 95% interval is the 250th and 9,750th of the sorted
  resampled means (0-based). It passes if the interval's lower end is ≤ 0
  (it includes 0, or lies below it).

Either failing fails the arm. Hard argmax changes are reported beside it.
The per-geometry mean NLLs are recorded in the goldens (`mean_nll` on
`truth` and on each `reference` arm). Regenerated for the two formats that
miss (UD-Q4_K_XL, EXL3 4.03) from fresh reference runs whose truth must
reproduce the committed golden's `lp`, `argmax` and `margin` exactly;
otherwise the goldens stay as they are, and a miss on a golden without
`mean_nll` fails as before.

**Result** (`m6-f66-gputest6`, `--gpu`, rebased tree; every agreement
aggregate as in section 2, all six cases pass):

| Arm | mean \|dNLL\| / bound | mean NLL | reference geometries | excess over truth (95% CI) | hard | result |
| --- | --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL verify 16 | 0.1170 / 0.1163 | 2.5798 | 2.5772-2.5930 | −0.0133 (−0.0266, −0.0002) | 2 | pass |
| EXL3 4.03 decode | 0.0664 / 0.0658 | 2.6022 | 2.5942-2.6079 | −0.0057 (−0.0140, +0.0024) | 0 | pass |

Both arms predict the text no worse than the reference's own geometries, and
neither has a significant NLL excess over the one-row truth (UD-Q4_K_XL's
16-row verify scores it significantly better).

