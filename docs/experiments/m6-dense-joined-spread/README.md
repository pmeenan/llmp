<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dense joined-wave spread on the tested axis (M6, 2026-12-15)

`Canaries/DenseDecoderServingGpu.ServesPromptsScoringWavesSpillAndRestoreOnSharedEngine`
holds the two Llama 3.2 1B formats' joined arm (two owners' prompts in one prompt
step, then three two-owner decode waves) within twice llama.cpp v0.9.0's own spread
of KL(solo ‖ joined) (prereg-d3a-regate.json's rule). Both failed on main and on the
pre-M6 base `02315a7c5` (spark-b job `m6-p1-base`): Q8_0 owner 0 mean KL 1.23e-3 >
5.35e-4; Q4_K_M owners 6.67e-4 and 7.51e-4 > 6.26e-4.

## Cause

The reference was the two-row against four-row probe spread
([m35-d3a-ggml-v090/golden](../m35-d3a-ggml-v090/golden/)), taken when every Llama
prompt ran alone. Track 2T (`1dd85e37d`, 2026-11-27; `kLlamaPolicies` in
`src/spec/mappings/dense.cc`) joins concurrent Llama prompts into one step of up to
4,096 rows, so the test's prompts (7 and 8 IDs) became one 15-row step whose
full-width prompt projections run Q8_1 MMQ, where each prompt alone is Q8_1 MMVQ
(llama.cpp's own crossing at 8 rows; like llama.cpp, the last layer's FFN and the
head see only the output rows). The
different sums move a few Q8_1 activation roundings, and the joined prompt rows
(row 0, KL 8.6e-4 for Q8_0 owner 0) and the KV state behind every later row differ.
The two-row and four-row probes never cross that boundary, so the reference no longer
measured the tested axis. Attribution (diagnostic builds on spark-b, not committed):

| Run | Change | Q8_0 owner 0 / 1 KL | Q4_K_M owner 0 / 1 KL |
| --- | --- | --- | --- |
| `m6-kl-diag1` | none (kernel launches recorded) | 1.228e-3 / 2.42e-4 | 6.67e-4 / 7.51e-4 |
| `m6-kl-diag2` | joined decode attention back to the solo vector kernel | 1.228e-3 / 2.43e-4 | 6.67e-4 / 7.36e-4 |
| `m6-kl-diag7` | prompts alone (`diagnostic_prompts_alone`) | 1.6e-8 / 2.9e-8 | 1.6e-13 / 2.4e-4 |

No kernel loses quality here: both arms are the arithmetic class llama.cpp itself
runs at those row counts, and the joining is the shared skeleton's batching (AGENTS.md
rule 11), so the reference was stale, not the engine.

## Re-measured reference

[prereg.json](prereg.json) (written before any run on this axis) keeps the rule, the
spread factor 2 and the near tie 0.5, and re-takes the reference on the test's own
axis: llama.cpp v0.9.0 (`llmp-llamacpp-reference:20261107-v090`) runs the test's two
prompts each alone and both in one ubatch (unified KV cache), then three greedy steps
(`batch_sensitivity joined`, `batch_sensitivity_golden.sh joined` / `pack-joined`,
[dense_joined_golden.py](../../../tools/reference/dense_joined_golden.py)). Jobs
`m6-kl-ref1` and `m6-kl-ref2` (spark-b) produced byte-identical goldens;
[golden/](golden/) is `m6-kl-ref2`'s.

| GGUF | llama.cpp tokens (both arms agree) | mean row KL (8 rows) | largest \|dlogit\| |
| --- | --- | --- | --- |
| Q4_K_M | `27 1889 29 928`, `323 3451 8998 529` | 9.31e-4 | 0.279 |
| Q8_0 | `529 82 198 9`, `627 9 256 3146` | 1.01e-3 | 0.306 |

llama.cpp's own joined arm moves as far from its solo arm as llmpalooza's does.

## Result

Jobs `m6-kl-test1` and, after review fixes (the golden's prompts checked against the
prompts both arms ran; both prompts asserted to run as one executed step), `m6-kl-test2` (spark-b, `spark-native` narrowed to `-DLLMP_CUDA_ARCHITECTURES=121`,
`-L models -R "DenseDecoderServingGpu|DensePromptPublicationGpu"`): 2 of 2 test binaries,
every case passed, none skipped.

| Profile | Owner | Mean KL(solo ‖ joined) | Bound | Largest \|dlogit\| | Bound |
| --- | --- | --- | --- | --- | --- |
| Q8_0 | 0 | 1.228e-3 | 2.021e-3 | 0.299 | 0.611 |
| Q8_0 | 1 | 2.42e-4 | 2.021e-3 | 0.204 | 0.611 |
| Q4_K_M | 0 | 6.67e-4 (1 row: token 27 against 62, gaps 0.017 / 0.014) | 1.862e-3 | 0.193 | 0.558 |
| Q4_K_M | 1 | 7.51e-4 | 1.862e-3 | 0.293 | 0.558 |
