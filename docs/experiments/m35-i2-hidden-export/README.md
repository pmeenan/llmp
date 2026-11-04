<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 I2: engine hidden-state export (Clef-Flash backbone)

Slice I2 of the M3.5 completion run: a token stage's prefill-only program
publishes its final norm's rows for requested positions, to the host and to a
consumer's device port, without running the vocabulary head
([engine.md, "Hidden steps"](../../engine.md#hidden-steps-and-device-ports)).
This report records the references, the pre-registered bounds and the native
runs on the Clef-Flash backbone (Qwen3.5-9B).

## Inputs and pins

| Item | Identity |
| --- | --- |
| BF16 checkpoint | `Cloudflare/clef-flash@17f0b0ad64efb65d273590632833508766b2aae6` (archive; the text model only, `model.visual.*` excluded by the mapping) |
| GGUF checkpoint | `ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d`, `Clef-Flash-Q4_K_M.gguf` (arch `clef`: the backbone plus llama.cpp's decision head, `decision.*`, which the backbone mapping excludes) |
| BF16 artifact | v1 `0dbb73c7615e9866de4867f24864f16d3dafdb4516c1d55802fc8f2a10dbbf55` (`llmp import`, job `i2-import-bf16`, store `~/.local/share/llmp/artifacts` on `spark-b`) |
| GGUF artifact | v1 `2caec9568e12109437bb9a8820e393697ced66ef52e279ee00c4f683449a79e0` (`llmp import`, job `i2-import-gguf6`; tensors in their source encodings, the output head Q6_K) |
| Prompts | Four ragged prompts (29, 211, 640 and 1,100 tokens) from `m3-reference-corpus.txt` (SHA-256 `55381941…`) at fixed offsets, tokenized by the checkpoint's `tokenizer.json` without special tokens; the IDs are in the HF golden and feed every run |
| HF reference | `llmp-hf-reference:20261103` (`sha256:0b06d0ae…`), transformers 5.22.1, torch 2.13 (NGC 26.07), `Qwen3_5ForConditionalGeneration.model.language_model(...).last_hidden_state`: the text model's final-norm output, what Clef's head reads; GDN and its convolution on transformers' reference PyTorch paths (no `flash-linear-attention` in the image) |
| llama.cpp reference | `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…`), v0.6.0 `d8123504`; [`llamacpp_hidden.cc`](../../../tools/reference/llamacpp_hidden.cc) (SHA-256 `04756c50…`, built with the pinned SDK against the release's headers and libraries, binary `f2d19b2e…`) captures the graph's `result_norm` at every position through the eval callback. The GGUF's arch `clef` routes llama.cpp's embeddings API (what `llama-embedding --pooling none` calls) to its decision head (`n_embd_out` 1), so that API cannot return the backbone's rows; `result_norm` is the tensor it returns for an ordinary decoder |
| Generator | [`qwen35_hidden_golden.py`](../../../tools/reference/qwen35_hidden_golden.py) through [`qwen35_hidden_golden.sh`](../../../tools/reference/qwen35_hidden_golden.sh) (`hf`, `compile`, `gguf`), goldens in [`golden/`](golden/) (HF) and [`../m35-i2-hidden-export-gguf/golden/`](../m35-i2-hidden-export-gguf/golden/) (llama.cpp) with their `provenance.json` |

## References and their own variance (before any native run)

Every stored row (all 29 of the first prompt, every 16th and the last of the
others: 137 rows a reference) is compared by its relative L2 error
‖a − b‖ / ‖b‖ over the 4,096 values.

| Run | Doc 0 max / mean | Doc 1 | Doc 2 | Doc 3 |
| --- | --- | --- | --- | --- |
| HF BF16 alone vs HF float32 (`i2-ref-hf1`) | 0.0176 / 0.0106 | 0.0173 / 0.0123 | 0.0165 / 0.0107 | 0.0492 / 0.0116 |
| HF BF16 batched (right padding) vs float32 | 0.0180 / 0.0101 | 0.0178 / 0.0123 | 0.0182 / 0.0106 | 0.3120 / 0.0153 |
| HF BF16 batched vs BF16 alone | 0.0208 / 0.0137 | 0.0189 / 0.0140 | 0.0207 / 0.0130 | 0.2659 / 0.0164 |
| llama.cpp flash attention off vs on (`i2-ref-gguf2`) | 0.0656 / 0.0349 | 0.0720 / 0.0472 | 0.0625 / 0.0382 | 0.1160 / 0.0392 |

The bounds ([bounds.json](bounds.json), SHA-256
`4c2c71f18f9ef3cc623ff38b695080029b78adfa149eb620342598ca5252cf3f`) were
written from these numbers before the first native run, and every native
test run prints that hash first:

- **BF16 against HF float32:** worst row ≤ 0.10, mean ≤ 0.025 (twice the BF16
  reference's own worst row and worst document mean); batched and selected
  rows within 0.05 of the same rows alone.
- **Q4_K_M against llama.cpp (flash attention on):** worst row ≤ 0.23, mean ≤
  0.095 (twice llama.cpp's own geometry spread); batched and selected rows
  within 0.116 of the same rows alone.

## Native runs

Job `i2-gpu9` on `spark-b` (GB10), `hidden_export_gpu_test`
(`tests/unit/hidden_export_gpu_test.cc`) on this slice's worktree
(uncommitted, base `fde94c69`); the job printed the bounds' SHA-256 above
before each case. One runner, four slots, 512-row chunks; every published
row also went to a device port (runner-mapped runtime memory) read back by a
job of its own.

| Check | BF16 vs HF float32 | Q4_K_M vs llama.cpp |
| --- | --- | --- |
| Solo rows, worst / mean rel (155 stored rows) | **0.0189 / 0.0036** (bounds 0.10 / 0.025): pass | **0.1109 / 0.0404** (bounds 0.23 / 0.095): pass |
| Port rows equal host rows (every scenario) | bit for bit | bit for bit |
| Selected spans (across a chunk boundary; and a last-chunk span after two state-only chunks) vs the same rows alone | bit for bit (worst 0) | bit for bit (worst 0) |
| Host output bytes = rows × 4,096 × 4, every hidden chunk | yes | yes |
| Live-state occupancy after each request (slot cleared) back to its value before | yes | yes |
| Four ragged prompts batched vs solo, 1,980 rows: mean rel | 0.0040 | 0.0398 |
| … rows over the batched bound | **1 (worst 0.1273, doc 3 row 160): FAIL** (bound 0.05) | **4 (worst 0.2032; doc 2 rows 602–603, doc 3 rows 181 and 993): FAIL** (bound 0.116) |
| … batched rows vs the reference truth, worst stored row (for information) | 0.1441 (over the solo bound 0.10) | 0.0742 |
| … rows bit-equal to solo | 0 | 0 |

**v1 verdict (failed).** Solo hidden states agree with both references
within the v1 bounds, and publication, selection and the no-retained-state
checks pass, but **the v1 batched-equals-solo check failed** on 1 of 1,980
rows (BF16) and 4 of 1,980 rows (Q4_K_M). The review
(`scratchpad/review/I2.md`) found the bound mis-derived, not the code:
the BF16 bound was set to transformers' *solo* BF16 worst row although its
own batched spread (0.266) was already measured; the GGUF bound had no
batched or geometry measurement behind it; and a maximum over 1,980 rows
was held to a maximum over 137 stored rows. The outliers follow the joined
GEMMs' row count (the engine's own solo 256- vs 512-row chunks already
exceed both v1 bounds), they are the most sensitive rows in every reference
(row 160 of doc 3 is transformers' and llama.cpp's worst too), and a
request's rows are bit-equal under other companions. The v1 file is left as
it was; the orchestrator records the v1 failure as an accepted exception.

## v2: bounds from every row of the references' own variance

Measured before the v2 bounds were written (job `i2-var-hf`; `i2-var-ll2`
over the golden's two llama.cpp runs), with
[`qwen35_hidden_variance.py`](../../../tools/reference/qwen35_hidden_variance.py),
every row of the four prompts (1,980; [hf.json](variance/hf.json),
[llamacpp.json](variance/llamacpp.json)):

| Reference spread, every row | mean | p99 | max (where) |
| --- | --- | --- | --- |
| transformers BF16 batched vs BF16 solo | 0.01294 | 0.02521 | 0.2659 (doc 3 row 160: confirms the v1 note) |
| transformers BF16 batched vs float32 | 0.01096 | 0.02348 | 0.3120 (doc 3 row 160) |
| transformers BF16 solo vs float32 | 0.01059 | 0.02156 | 0.0502 (doc 3 row 556; row 160 0.0492) |
| transformers BF16 solo rerun vs solo | 0 | 0 | 0 |
| llama.cpp flash attention off vs on | 0.03794 | 0.07752 | 0.1657 (doc 3 row 770; row 160 0.1160) |

llama.cpp's chunk geometry could not be varied: the `clef` arch runs its
prefill as one encoder pass, and llama.cpp aborts a split ubatch
(`GGML_ASSERT ... "encoder requires n_ubatch >= n_tokens"`, job
`i2-var-ll`), and it holds one sequence, so it cannot batch either. Its
flash-attention switch is the only geometry change it allows.

[bounds-v2.json](bounds-v2.json) (SHA-256 `3eecec70…9f27`): the solo bounds
unchanged from v1; batched rows against solo as a distribution, every row:
mean ≤ 2× and p99 ≤ 2× the reference's own spread (BF16: 0.026 / 0.050;
Q4_K_M: 0.076 / 0.155). Exact gates: port rows = host rows, selected rows =
the same rows solo, and the contamination gate (a request's rows bit-equal
beside other-content companions of the same lengths, and when the same
batch is handed over in another order).

| Run `i2-gpu-v2b` (bounds hash printed first) | BF16 | Q4_K_M |
| --- | --- | --- |
| Solo vs reference, worst / mean | 0.0189 / 0.0036: pass | 0.1109 / 0.0404: pass |
| Batched vs solo, every row: mean / p99 (max) | 0.0040 / 0.0082 (0.127): pass | 0.0398 / 0.0829 (0.203): pass |
| Contamination gate (companions; hand-over order) | bit-equal | bit-equal |
| Same prompts on other slots (doc 3's segment first), mean / p99 vs solo | 0.0040 / 0.0087: pass (3 of 4 prompts bit-equal to the first batch) | 0.0392 / 0.0801: pass (0 of 4 bit-equal) |
| Port = host; selected = solo; host bytes; live state released | exact; exact; exact; yes | exact; exact; exact; yes |

The first v2 run (`i2-gpu-v2`, same bounds file) failed only its first
form of the contamination gate, which then moved the prompts to other slots:
that changes every joined step's segment order and the rows' GEMM offsets,
another batched geometry rather than contamination (3 of 4 BF16 prompts
and none of the Q4_K_M ones stayed bit-equal). The gate now holds the slots
fixed, as the review's diagnostic did, and the other-slot case is held to
the batched bounds. Batched rows are never bit-equal to solo: the engine's
GEMMs are not batch-invariant (cuBLAS BF16 algorithm and split-K, MMQ tiling
and stream-k follow the total row count), which holds for plain batched
prefill as much as for hidden steps.

## What this does not cover

- The cross-stage weight read (the decision head's `GetRows` of the backbone's
  output-head rows in their source encoding) is specified in the port
  contract and its reference rows are in the HF golden (`lexical.bf16`:
  `lm_head.weight[ids]` widened exactly; `lexical.gguf`: the GGUF's
  `output.weight` rows by `gguf` 0.19's own dequantizer), but no typed
  stage runs it yet: it executes in I4's composite runner.
- No serving route: `Server::Make` registers no decision runner (I4); the
  runtime entry `Llm::Branch::BeginHiddenPrompt` is not exercised by a
  runtime-level test yet (the engine path it drives is the one above).
- D256 attention at 4 query heads a KV head (this model's 16 over 4) runs
  GGML's vector kernel, the only compiled kernel that takes that group; an
  MMA instance of that group (llama.cpp's `ncols2 = 4`) is owed for prefill
  speed. No speed was measured here.
