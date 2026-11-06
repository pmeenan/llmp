<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# X2: Gemma 4 likelihood rows, re-gated on quality (2026-11-06)

`Gemma4ServingGpu.CompleteLikelihoodRows…/Gemma26` failed on main after
G1 (`f7e3f5d4`). It had held each row of a six-row `ScorePrompt` chunk to
within 0.65 nats of native's own one-token prefill of the same prompt. That
is agreement between two native paths (AGENTS.md rule 11), and this slice
re-gates it on quality against llama.cpp.

**Bisect** (spark-b, one test per commit): the test passes at `a97baea8`,
`739c0530`, `84c6375e` and `14047a67`, and fails at `f7e3f5d4`. Reverting
only G1's five `src/kernels/ggml` files on main makes it pass again. The
TF32 cuBLAS math alone, with F32 weights still kept off MMF, still fails
(0.94 and 0.86 nats). So the cause is the route: G1 sends the F32 router
(`ffn_gate_inp`, 2,816 x 128) at 4 to 16 rows to cuBLAS in F32 instead of
MMF's TF32.

**Not a defect.** The native rows (target log-probabilities, row 0 to 4):

| arm | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| native one-token (any commit) | -18.190 | -28.308 | -0.498 | -3.064 | -2.097 |
| native 6-row chunk before G1 (TF32 MMF) | -17.600 | -28.733 | -0.537 | -3.491 | -1.981 |
| native 6-row chunk after G1 (F32 cuBLAS) | -17.806 | -28.731 | -0.362 | -8.116 | -1.227 |
| llama.cpp, n_ubatch 1 to 6, FA on: min | -18.300 | -28.733 | -1.132 | -9.833 | -2.097 |
| llama.cpp, n_ubatch 1 to 6, FA on: max | -16.980 | -27.165 | -0.498 | -3.064 | -1.200 |

Native's one-token rows equal llama.cpp's n_ubatch 1 rows to six
decimals. Native's chunk before G1 equals llama.cpp's n_ubatch 6, because
both ran TF32 on the router. On this prompt, llama.cpp's own row 3 spans
6.8 nats across its batch geometries (-3.06 at 1 row, -9.83 at 2 or 3).
The MoE routing flips with the arithmetic. G1's F32 row (-8.12) lies
inside that spread. The old 0.65 bound passed only because native's
chunk had matched llama.cpp's TF32 arithmetic. Gemma 4 31B, which is dense,
stays within 0.16 nats of llama.cpp at every geometry.

**The new gate** ([prereg.json](prereg.json), written before the governing
run). For each row of both models, the chunked row and the one-token row
must each score the target within the truth's range over n_ubatch 1 to 6,
widened by the old 0.65 margin. Each row's top 16 must also hold the argmax
of at least one geometry. The truth is
`tests/unit/data/gemma4/likelihood_rows.json`, produced by
`tools/reference/gemma4_likelihood_golden.sh` (job `x2-golden`, spark-b).
Flash attention stays on in every geometry. The FA on/off spread is another
axis, so the gate does not borrow it (rule 11).
