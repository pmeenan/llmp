<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Phi-3.5-mini-instruct and Command-R 7B Q8_0 (M3.5 slice F9a, 2026-11-17)

Both models import through the shared dense mappings (`Phi3Mapping`, `Cohere2Mapping`, `src/spec/mappings/dense.cc`);
no per-family code. The slice audited the mappings against llama.cpp and Hugging Face transformers, found and fixed
two generic defects (LongRoPE's table choice, normal tokens outside the byte alphabet) and one missing pin (Command-R's
stop token), and ran the Q-gate against llama.cpp v0.6.0 on the same GGUFs. Pre-registration: [prereg.json](prereg.json),
written before any reference or native run; bounds in `bounds-{short,depth}-{phi,cmdr}.json` from llama.cpp's own
five-geometry spread (never edited after the native run). Scripts: [env.sh](env.sh), [gate.sh](gate.sh) over F1's
`../m35-qwen38-27b/` scripts (which gained `LLMP_QG_BUILD` and `LLMP_QG_CONTEXT` overrides).

## Verdicts

| Model | Quality vs llama.cpp (same GGUF) | Speed (D-085: native >= 0.909 of llama.cpp per cell) | Status |
| --- | --- | --- | --- |
| Phi-3.5-mini Q8_0 (`7e707eef...`) | 10 of 10 pass, on the spark-native build (section 4) | prefill 1.06x, decode 1.07x, C1/C2/C4 1.02/1.07/1.08x (section 5) | served, approved |
| Command-R 7B Q8_0 (`901e8734...`) | 10 of 10 pass, on the spark-native build (section 4) | prefill 1.39x, decode 0.96x, C1/C2/C4 1.06/1.10/1.13x (section 5) | served, approved |

## 1. Mapping audit against upstream

llama.cpp v0.6.0 `d81235049384534c167caea52b85a694f6103d14` (`src/`), transformers `v5.22.1`
(`src/transformers/models/{phi3,cohere2}/modeling_*.py`, `modeling_rope_utils.py`). Constants come from the GGUFs
(`phi3.rope.scaling.attn_factor 1.190238`, `original_context_length 4096`, `rope.dimension_count 96`, factor tables
`rope_factors_{short,long}.weight` of 48; `cohere2.logit_scale 0.25`, `sliding_window 4096`, `rope.freq_base 50000`),
none invented.

| Item | Mapping (`dense.cc`) | llama.cpp | transformers |
| --- | --- | --- | --- |
| Phi RMS norm, pre-norm, residuals | `norm` rms, placement pre (kPhi3Params, 411-426) | `models/phi3.cpp:99-103,137-139,166` | `modeling_phi3.py:256-273,276-283` |
| Phi fused QKV (q, k, v slices) | `qkv_fused`, role `qkv` (388-390) | `models/phi3.cpp:46,105` (`create_tensor_qkv`, `build_qkv`) | `modeling_phi3.py:205,218-222` |
| Phi fused gate-up, gate first | `ffn gated=false`, up of 2x (`ffn_up` 3072x16384) | `models/phi3.cpp:52,144-149` (`LLM_FFN_SWIGLU`, `ggml_swiglu` halves: first activated, second multiplied, `ggml/src/ggml.c:3058`) | `modeling_phi3.py:53,58-60` (`gate, up = chunk(2)`; `up * act(gate)`) |
| Phi RoPE: NEOX pairing, 96 dims, base 10000 | `rotation neox`, `rope_dims` 96 | `llama-model.cpp:3143,3193` (NEOX), `phi3.cpp:107-117` | `modeling_phi3.py:105-110,142-180` |
| Phi LongRoPE attention factor | `attn_factor` 1.190238 from `rope.scaling.attn_factor` (the GGUF stores the HF formula's value) | `llama-model.cpp:1433`, `llama-context.cpp:117,216` (cos and sin scaled) | `modeling_rope_utils.py:567` (`sqrt(1 + ln(factor)/ln(original))`), applied to cos and sin at `modeling_phi3.py:109-110` |
| Phi short or long factor table | short iff context (n_ctx_seq) <= `original_context_length`; see section 3 | `llama-model.cpp:1412-1413,2343-2356` (`get_rope_factors`: `n_ctx_seq > n_ctx_orig_yarn` -> long, every position) | `modeling_rope_utils.py:47-80` (`seq_len = max(position)+1 > original` -> long for the whole forward; `modeling_phi3.py:497-515` recomputes the cache at the crossing) |
| Phi query scale `1/sqrt(96)` | `scale_scores`, `scale` = 1/sqrt(key_dim) | `phi3.cpp:123` | `modeling_phi3.py:199` |
| Phi sliding window ignored | key `attention.sliding_window 262144` > context | `phi3.cpp:13-24` (SWA disabled) | never binds below 131,072 |
| Phi tied head | `output.weight` present | `phi3.cpp:34-39` | `Phi3ForCausalLM` |
| Cohere centred LayerNorm, no bias | `norm = "layer"` (`kCohere2Params`) | `cohere2.cpp:76,143` (`LLM_NORM`) | `modeling_cohere2.py:88-104` (mean-subtracted, weight only) |
| Cohere parallel attention + FFN | `attention parallel`, `ffn parallel`, one norm | `cohere2.cpp:76-78,118-132` (`ffn_inp` = the normed input; `cur + inpL + attn_out`) | `modeling_cohere2.py:264-310` (`residual + attention + mlp` from one `input_layernorm`) |
| Cohere interleaved RoPE, sliding layers only; global layers NoPE | `rotation normal`, `rope_dims` 128 on `s`, 0 on `g`; `layer_types = "sssg"` | `llama-model.cpp:3078,3111` (NORM), `cohere2.cpp:4-5,89-101`, `llama-hparams.cpp:8-22` (`il % 4 < 3`) | `modeling_cohere2.py:142-150,190,221-222` (`rotate_half` on pairs; rope applied only if `sliding_window`) |
| Cohere sliding window 4096 | `window` 4096 on `s` layers | `cohere2.cpp:11` | `modeling_cohere2.py:190,221-239` |
| Cohere logit scale 0.25, tied head | `output scale` from `logit_scale`; tied output | `cohere2.cpp:12,29-30,151-152` | `modeling_cohere2.py:413,423,473` |

Result: the mappings agree with both sources on every row except the LongRoPE table choice (section 3), where the two
references differ from each other and the native step differed from both.

## 2. Defects found

1. LongRoPE table by step (fixed, section 3). 2. `normal token outside the byte alphabet` refused Command-R's vocabulary
(1,403 tokens, ids 264 to 1666; fixed in `src/tokenizer/tokenizer.cc`). 3. Command-R's chat template stop (two controls in
a row) was unfindable: pinned by template hash (`src/chat/template.cc`). 4. Command-R's GGUF `context_length` 8,192 is the
runtime's ceiling: depth uses 8,191 ids (prereg amended before any native depth run).

## 3. LongRoPE table rule

Before the fix, native depth (9,216 ids, 512-row chunks) failed all five comparisons (PPL +1,605..+1,606%, mean |dNLL|
3.13, hard 5,227-5,243; dumps kept as `prefix-*` on spark-b). One 9,216-row chunk (long table for every position, as
llama.cpp) passed all five (mean 0.0296-0.0299, hard 0): the table choice was the whole gap. Fix in
`src/components/attention.cc`: a stateful instance picks the table by its KV cell capacity (the slot context) against
`original_context_length`; a stateless one by the segment's own length. Opus review verified the capacity padding matches
llama.cpp's 256-padded `n_ctx_seq` (4,096 stays short, 4,097 long) and found no blocking defect.

## 4. Quality (native = llmp-runtime, 512-row chunks, F16 K/V, one slot)

First on a cross build of this tree (jobs `f9a-nat5`, `f9a-nat6`, `f9a-nat7`, spark-b), then repeated on the final tree's spark-native build (job `f9a-q4`, spark; the numbers below are the spark-native ones where they differ: Phi short -0.36..-0.07 / 0.0241-0.0253 / 0, Phi depth +0.00..+0.09 / 0.0291-0.0301 / 0, Command-R short -0.08..+0.12 / 0.0159-0.0174 / 0, Command-R depth -0.04..-0.01 / 0.0161-0.0165 / 0; all within the bounds), the build the speed gate used. Rows: PPL change % / mean |dNLL| / hard
(vs 512, b8, b64, b2048, FA off). Phi short (context 4,096): -0.16/0.0231/0, -0.43/0.0250/0, -0.30/0.0236/0, -0.13/0.0241/0,
-0.17/0.0236/0 (bound mean 0.033, hard 1, PPL 2.0). Phi depth (context 10,240): -0.01/0.0308/0, -0.05/0.0301/0, -0.05/0.0299/1,
+0.01/0.0302/0, -0.08/0.0306/1 (bound 0.038, hard 1). Command-R short: -0.08/0.0174/0, -0.01/0.0167/0, -0.04/0.0170/0,
-0.02/0.0172/0, +0.12/0.0159/0 (bound 0.021). Command-R depth (8,190 targets): -0.03/0.0165/0, -0.03/0.0164/0, -0.03/0.0161/0,
-0.01/0.0161/0, -0.04/0.0162/0 (bound 0.021). All 20 pass.

## 5. Speed and batching (final tree, spark, job `f9a-speed3`, exclusive, page cache dropped per arm)

Arms native a, llama a, llama b, native b (llama.cpp v0.6.0 image, `-fa on`, same GGUF, one slot); 3 repeats; decode is the F5
slope (512 vs 128 tokens, prefill cancelled), not the 128-token difference. Prefill tok/s at the depth, decode slope tok/s,
aggregate decode tok/s at C1/C2/C4 (4 prompts of 1,024 tokens, 127 generated each).

| Cell | native (a, b) | llama.cpp (a, b) | native / llama |
| --- | --- | --- | --- |
| Phi prefill 8,192 | 2,919, 2,909 | 2,810, 2,821 (low repeats 2,620, 2,632) | 1.03-1.06 |
| Phi decode slope at 8,192 | 29.7, 29.8 | 27.9, 27.7 | 1.07 |
| Phi C1 / C2 / C4 | 49.9/87.3/137.4, 50.0/87.4/137.3 | 48.9/81.9/127.6, 49.0/82.0/126.6 | 1.02 / 1.07 / 1.08 |
| Command-R prefill 7,168 | 3,369, 3,369 | 2,423, 2,421 | 1.39 |
| Command-R decode slope at 7,168 | 22.56, 22.58 | 23.3, 23.55 | 0.96-0.97 |
| Command-R C1 / C2 / C4 | 26.3/49.6/91.8, 26.5/49.9/92.6 | 24.5/45.2/83.3, 25.0/45.4/80.2 | 1.06 / 1.10 / 1.13 |

Every cell is above 0.909. The greedy rule (each batched request equals its solo tokens or parts at a solo near tie) held at C1, C2
and C4 on every arm (`greedy_ok` true in all 24 rows). C4 contamination (`gate.sh contamination`, 4 slots, 4,096 context): see section 7.
Command-R decode is the one cell below 1.0 (0.96x, inside D-085's band; no speed-only feature is involved), left as is.

## 6. Phi-3.5 prefill gap and the fix

The first speed run (before the fix, spark-b, `f9a-speed`) measured Phi prefill at 8,192 at 2,135 tok/s against llama.cpp's 2,690-2,860
(0.77x, a fail); decode and batch already passed. nsys of the native 8K prefill (`nsys.sh native`, `kernels.py`) put 61.7% of kernel time in
`flash_attn_ext_f16<96,96,32,1>` (4,603 ms over 126 calls) against 1,675 ms in the Q8_0 MMQ. The same tool on llama.cpp's image
(`nsys.sh llama`, `llama-bench -p 8192 -ub 512 -fa 1`: 3,249 tok/s) put 49.5% in `<96,96,64,1>` (2,490 ms over 1,024 calls) and 1,899 ms in
MMQ (ours: faster). Both run ggml's MMA attention; upstream's `switch_ncols1` picks 8, 16, 32 or 64 query rows by the step's rows, while
our non-grouped heads 64, 80, 96 and 112 had only the 8 and 32 instances (a build-cost choice). Fix (generic, in the shared kernel table):
instances for 16 and 64 at those four head sizes, the planner's ladder (`fattn_mma.cu`) shared with D72 and D128, D192 unchanged; the
capability check's mask-padding rule now follows the 64-row tile (opus review defect: a prompt of 1,100 rows over 256-aligned cells would
have planned a tile the 32-padded mask could not fill; unit test `CommonAttentionMaskPaddingFollowsTheSixtyFourRowTileAtEveryCommonHead`),
and `MasklessTowerAttentionMatchesTheReference` expects D64's tiles. After the fix: Phi prefill 2,910 tok/s (1.06x). Not measured: other
common-head models at D64/80/112 (any served model on the non-grouped path now gets 16- and 64-row tiles, upstream's own choice).

## 7. Checks that ran, approvals and publication

- spark, final tree, spark-native build: shared `-LE 'models|timing'` set (`f9a-sh4`, 5,030 tests, 0 failed, run after the first set `f9a-sh3`
  found `MasklessTowerAttentionMatchesTheReference` pinning D64's old 32-row tile; updated); `models` tests
  `DenseDecoderServingGpu` Phi35_Q8_0 and CommandR7B_Q8_0 (2 run, 2 OK, none skipped; `f9a-m5`), `ApprovalsModels` (`f9a-sh`, passed with both pins, before the
  tile change, which moves no inventory or spec); quality dumps and comparisons 20 of 20 (`f9a-q4`); speed and batch (`f9a-speed3`, section 5);
  C4 contamination, four slots (`f9a-m6`): same-prompt rows identical, order-swapped prompts identical, teacher-forced solo-vs-batched mean |dNLL| 0.0 for both models.
- Not run: the shared set on spark-b (its queue was full of other slices' exclusive jobs); the all-models sweep (closeout).
- Approvals in `src/runtime/approvals.cc`: `phi35-mini-instruct-q8_0` (197 tensors, inventory `98badb23...96e3`, spec `b20a0e3a...a7c`, envelope 10,240 context,
  4 owners, untied head) and `command-r7b-12-2024-q8_0` (258 tensors, inventory `5a50cf4a...0d8b`, spec `7faaff35...b6db240`, 8,192, 4, tied head); the
  source receipts are `llmp-archive.json`'s (Phi 4,061,222,688 bytes `76fbf02f...fb823`; Command-R 8,541,100,160 bytes `cd7281ec...9b4d`).
- Published: both artifacts in `~/.local/share/llmp/artifacts` on spark and spark-b, names `phi35-q8_0` and `commandr7b-q8_0` in each `v1-ids.json`
  (atomic replace) and in `tests/unit/data/v1_frozen/v1-ids.json`.
