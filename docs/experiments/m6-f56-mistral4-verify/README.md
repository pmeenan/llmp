<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 F56: Mistral Small 4's history-copy verify, run to run and against truth

**Question (M6 fix batch 7, F52's follow-up):** with history drafts on, Mistral
Small 4 MXFP4_MOE's greedy output for S3's 8,000-character raw-text prompt
changes between identical requests in one server (one token's log-probability
0.42 nats apart, an end-of-sequence log-probability at least 0.69 nats below
plain decoding). Is the verify path wrong, and what makes it vary?

**Answer:** no defect. From five rows a verify computes this model's Q8_0
products with Q8_1-quantized activations where decode (one to four rows)
keeps F32 activations; on prose both arithmetics sit within llama.cpp's own
batch spread against its one-row truth. S3's prompt holds the model at an
end-of-sequence-against-continuing near tie at most positions, where any
arithmetic change moves greedy tokens; llama.cpp's own 16- and 512-row
geometries move them too (161-170 hard changes over the prompt, against
llmp's 65-320 by width; verify at 16 rows, the most, still scores the actual
text better than the truth). Run to run, the composition changes: a repeat
of a request drafts from the previous one's continuation (the cross-request
history pool), and the verify width comes from measured costs, so identical
requests verify at different widths. At one composition the output repeats.

Host `spark-b` (GB10), main `3525d19ec`, `spark-native` narrowed to sm_121;
artifact `mistral4-mxfp4_moe` (`017caadc…`); reference llama.cpp v0.6.0
(`llmp-llamacpp-reference:20261103`) on the staged MXFP4_MOE GGUF with F8's
Mistral-arithmetic metadata arm ([F8](../m35-f8-mistral-small-4/README.md)
section 1, `gate.sh metaarm mistral`). All runs `--gpu-functional`.

## 1. Reproduction (server, C1 literal completions)

S3's prompt (`tools/switching_bench.py` `prompt_text`, indices 2000 and 2001,
1,594 tokens), 128 tokens, greedy, `ignore_eos`, `logprobs` 5, four identical
requests per prompt in one server per arm:

| Arm | Prompt 2000 | Prompt 2001 |
| --- | --- | --- |
| `history_rows = 0` | 4/4 identical (128 end-of-sequence tokens after the first two rows' text) | 4/4 identical |
| default (`history_rows` 15) | request 1 = plain; requests 2-4 leave plain at generated row 2: plain EOS −0.229, verify EOS below −2.6 (top-1 token 2757 at −0.50 to −0.92) | first divergence at rows 1, 103, 51, 51 (plain top-2 gaps 0.04, 0.37, 1.80 nats) |

Plain's four requests per prompt are bit-identical, tokens and
log-probabilities. With history drafts no two are (requests 3 and 4 of prompt
2000 share their tokens, not their log-probabilities): each repeat drafts from
the pool its predecessors filled, so its waves differ. At a fixed composition the arithmetic is reproducible:
two `llmp_verify_equiv_check` runs over prompt 2001's 1,722 IDs at widths 5, 8
and 16 wrote byte-identical per-row dumps (decode and every width; spark-b,
job `m6-f56-dettest`). The variation is the composition, not the kernels.

## 2. Where verify rows and decode rows part

`llmp_verify_equiv_check` (teacher-forced: one-row decodes against verifies of
W rows a step over the same IDs): on its built-in 256-token passage, widths 2
and 4 equal decode bit for bit; from width 5 they differ (width 8: mean |dNLL|
0.047, KL max 0.32, argmax agreement 98.0%, no hard changes). A dump of the
lowered plans (scratch, not kept) at 4 and 5 rows shows one change: the dense
Q8_0 products (attention projections, the shared expert, the output head) go
from `llmp.decode.vector.q8_0.ggml_blocks` (F32 activations) to
`llmp.mmvq.prepared` and `ggml.mul_mat.mmvq` over Q8_1 activations
(`llmp.rms_norm_mul_q8`); the routed experts, the router, MLA attention and
the norms keep their kernels. The rule is `Q8VectorPriority`
(`src/kernels/decode/implementations.cc`): F32 vector activations for 1-4 rows,
Q8_1 tensor or dp4a kernels past that (2.98x faster at 5+ rows). Mistral
Small 4 claims no exact verify (D-092 is proved on Gemma 3/4 GGUF only), so
its verify rows owe no bit-identity. Past about 768 positions width 4 also
leaves decode (attention's split over a longer read): 0.012 mean |dNLL| over
the corpus passage.

## 3. Against truth

Per target: |log p_arm(next) − log p_truth(next)| (mean |dNLL|), and hard
changes (arm's argmax differs where the truth's top-1 margin exceeds 0.5 nats).
Truth is llama.cpp's one row a decode; its own 8-, 16- and 512-row decodes are
the reference's batch spread (`tools/reference/ubatch_scores.cc`).

| Sequence (targets) | llmp decode | verify 4 | verify 5 | verify 8 | verify 16 | llama.cpp 8 | 16 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Corpus, 6,000 bytes, targets 511-1,022 | 0.094 / 0 | 0.093 / 0 | 0.092 / 1 | 0.099 / 0 | 0.096 / 1 | 0.091 / 1 | 0.151 / 4 | 0.150 / 3 |
| S3 prompt 2001 + plain's 128 tokens (1,711) | 0.649 / 65 | 0.654 / 65 | 0.890 / 164 | 0.761 / 168 | 0.725 / 320 | — | 0.868 / 170 | 0.826 / 161 |
| Prompt 2000's 128 generated rows | 0.058 | 0.063 | 0.075 | 0.058 | 0.057 | 0.059 | 0.048 | 0.052 |
| Prompt 2001's 128 generated rows | 0.074 | 0.051 | 0.066 | 0.077 | 0.111 | 0.059 | 0.100 | 0.111 |

On S3's prompt the model is not copying the repeated passage: truth's top-1
is end-of-sequence at 1,149 of 1,591 prompt positions (perplexity 33.5 on
repeated text), a near tie every arithmetic tips its own way. Verify at 16
rows changes more argmaxes there (320 against the reference's 161-170, all
end-of-sequence against `the`-class tokens at margins of 0.5-1 nat) while
scoring the text better than the truth (mean NLL 3.10 against 3.51). At
prompt 2000's third generated row (end-of-sequence after two) llama.cpp
itself gives −6.41 (one row), −0.74 (8 rows) and −1.13 (512 rows); llmp's
decode −0.40, verify 8 −0.18. F52's 0.42- and 0.69-nat differences are inside
that spread.

## 4. Gate (`Mistral4VerifyQualityGpu`)

`tests/unit/verify_equivalence_gpu_test.cc`, label `models`: verify at 8 and
16 rows a step and one-row decode over the golden's 1,024 IDs (BOS and the
corpus's first 1,023), each against the truth: mean |dNLL| and hard changes
within the largest of the reference's own 8-, 16- and 512-row values
(`golden/verify_quality.json`, written by
`tools/reference/mistral4_verify_golden.sh` before the test's first run).

The reference's own spread against its one-row truth over the 1,023 targets
(hard: argmax differs where the truth's margin exceeds 0.5 nat):

| llama.cpp v0.6.0 rows a decode | mean \|dNLL\| | argmax differs | hard |
| --- | --- | --- | --- |
| 8 | 0.0968 | 55 | 4 |
| 16 | 0.1902 | 100 | 17 |
| 512 | 0.1947 | 108 | 21 |

Bounds are their largest: mean 0.1947, hard 21. First run (spark-b,
`mistral4-mxfp4_moe` `017caadc…`, job `m6-f56-test2`, 97 s, peak 70.5 GiB):

| llmp arm | rows | mean \|dNLL\| | hard |
| --- | --- | --- | --- |
| decode | 1,023 | 0.0969 | 3 |
| verify 8 rows | 1,023 | 0.0981 | 3 |
| verify 16 rows | 1,023 | 0.1023 | 5 |

Every arm sits at the reference's best geometry (8 rows) and well inside its
512-row prefill's distance from the truth. The test must run under CTest: run
directly, the binary has no `LLMP_TEST_DATA`, and the published-model skip
cannot read the v1 ID map, so it neither skips nor finds the store.

## 5. Tool

`llmp_verify_equiv_check` takes `--ids FILE` (a teacher-forced ID sequence in
place of its built-in passage) and `--dump FILE --dump-from N` (per row:
the next ID's log-probability, argmax and runner-up for decode and each width),
the llmp side of sections 2-3.
