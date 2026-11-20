<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM2b: the FA2 port's gap to vLLM's FA2, and wider bands (M3.5; 2026-11-19)

Follow-up to [XM2](../m35-xm2/README.md) (plan item XM2). Pre-registration for the end-to-end
run: [prereg.json](prereg.json). Kernel timings use XM2's harness
(`benchmarks/prefill_attention_bench.cc`, [bench.sh](bench.sh), vLLM's FA2 and FlashInfer from
[../m35-xm2/ref_attention.sh](../m35-xm2/ref_attention.sh)); a WINDOW of -1 now means no mask
(non-causal), and the bench adds a `fa2-fwd` arm: the attention alone, its mask classified once
beforehand. GB10 on spark-b (`spark-job --gpu`), sm_86 on the workstation RTX 3080 Ti under
hostlock. TFLOP/s count visible pairs only. Raw CSVs stay outside the tree.

## 1. Per-kernel diff against what vLLM's FA2 runs (rule 13)

vLLM's FA2 (vllm-project/flash-attention 9cd61de3) does not pack GQA heads for prompts
(`seqlenq_ngroups_swapped` only at one query row): grid (m blocks, batch, heads), K/V shared
through L2, the same 128 x 64 (D128) / 128 x 128 (D64) / 64 x 64 (D256) tiles as the port. So
the D128-grouped gap was not packing. To separate toolchain from code, upstream's own
`flash_fwd_hdim{64,128,256}` units were compiled with our SDK's NVCC and FA2's flags (a scratch
harness, not in the tree): on GB10 they run 92 (D128 by 8, causal and open), 100.6 (D64) and
88-89 (D256) TFLOP/s, as vLLM's binary does (91-92). The port's differences, found and fixed:

| difference | fix |
| --- | --- |
| built without `--use_fast_math` (FA2's `VLLM_FA_GPU_FLAGS` has it): IEEE `exp2f` in the softmax | the FA2 unit takes FA2's flags |
| the mask paths' code and live values in every loop step | FA2's split: open tiles after the first run an unmasked step (no mask code, `Check_inf` off); a no-mask node gets an instance without any |
| causal and window edges read the F16 mask (scalar loads after the product) | the pre-pass also recognizes *band* tiles (0/-inf exactly by diagonal) and the step applies FA2's `apply_mask_local` (`fa2_mask.h`, verbatim) by arithmetic; any other pattern stays mixed |
| mixed tiles: scalar loads | half2 loads; staged in shared memory with the K tile where occupancy is unchanged (D128's 128-row tile), prefetched to registers on 64-row tiles |
| Q: scalar F32 loads before the first K copy | 16-byte stores of 8 rounded values, after the first K copy is issued |

GB10, 4,096 query rows over 8,192 cells (TFLOP/s; `fwd`: without the per-layer classification):

| shape | main port | this port | this port, fwd | open (no mask): main / now | vLLM FA2 |
| --- | --- | --- | --- | --- | --- |
| llama70b (D128 by 8) | 71.7 | 80.5 | 84.3 | 77.8 / 88.3 | 91.2 (open 92.1) |
| moe128 (D128 by 4) | 71.5 | 79.7 | 85.1 | 77.2 / 89.4 | 89.7 |
| gpt-oss, no sinks (D64 by 8) | 84.3 | 90.5 | 97.4 | 92.6 / 101.3 | 91.7 (open 99.5) |
| gpt-oss SWA 128 | 7.2 | 8.6 | 12.3 | | 15.7 |
| qwen27b (D256 by 6) | 71.6 | 76.1 | 81.6 | | 88.7 |
| gemma local (D256 by 2, window 1,024) | 43.4 | 45.1 | 49.6 | | 69.4 |

sm_86 (5 samples, workstation): gpt-oss D64 by 8 55.6 -> 65.7 (open 60.5 -> 69.5; upstream FA2
built by our SDK 68.0 / 68.4), SWA 8.8 -> 18.0, D128 shapes +1-4%.

## 2. Quality

`GgmlExtOpsTest.Fa2PrefillMatchesTheReference` now has 18 cases (three chunked-causal masks
whose 0/-inf tiles are not one band and must stay mixed): NMSE 3e-8 to 7e-8 against FP64 on sm_86,
the same as before. A band tile masks exactly the cells whose mask value is -inf (the others add
0), so the arithmetic equals adding the mask. GB10: job xm2b-tests1 (spark-native,
`GgmlExtOpsTest|GgmlLowerTest`, 165 of 165 passed, none skipped).

## 3. Band screen and policy

[shapes-bands.txt](shapes-bands.txt): D64 by 1/8/16, D96 by 1/4, D128 by 1-8, D256 by 1/2/3/4/6
at 128, 256, 1,024 and 4,096 rows (causal over 2,048 cells of history), two runs a device;
[shapes-confirm.txt](shapes-confirm.txt) confirms served shapes (gpt-oss with sinks). A cell
enters `Fa2BandMinRows` (fa2_prefill.cu) from the fewest rows at which every measured chunk was
at least 1.05x GGML's selected kernel in both runs; `kFlashAttnFa2MinRows` drops to 128.

| cell | GB10 port/GGML (rows: ratio) | GB10 from | sm_86 port/GGML | sm_86 from |
| --- | --- | --- | --- | --- |
| D64 by 1 | 1.16-3.15 | 128 | 0.32 (128), 0.49 (256), 1.6 | 1,024 |
| D64 by 8 | 1.13-1.94; gpt-oss sinks 1.14 (256), 1.18 (1k), 1.30 (8k) | 128 | 1.03-1.05; 1.06-1.10 at 4,096 | 4,096 |
| D64 by 16 | 1.06-1.91 | 128 | 1.03-1.09 | never |
| D96 by 1 / 4 | 0.98 (128), 1.26-3.3 / 1.74-4.3 | 256 / 128 | 0.56-0.82 then 1.7-1.9 / 1.44-2.0 | 1,024 / 128 |
| D128 by 1, 2, 5-7 | 1.16-4.0 | 128 | by 1: 1,024; by 2: 256; 5-7: 1.2-1.86 | 1,024 / 256 / 128 |
| D128 by 3 | 1.31-1.83 | 128 | 1.00 (256), 1.33-1.37 | 1,024 |
| D128 by 4 | 1.02-1.06 (256-1k), 1.10-1.17 (4k); moe128-8k 1.05 | 4,096 | 0.95-1.06 | never |
| D128 by 8 | 1.03-1.13 (256-1k), 1.10 (4k); llama70b 8k/32k 1.08-1.10 | 4,096 | 0.98-1.04 | never |
| D256 by 1 | 1.24-5.8 | 128 | 1.03 (256), 2.2-2.3 | 1,024 |
| D256 by 2 / 3 / 6 | 1.33-3.35 | 256 | 1.06-1.48 | 256 |
| D256 by 4 | 1.33-1.48 | 256 | 1.03-1.12 | never |

New in band against XM2: D128 by 3 (GB10; sm_86 from 1,024), by 4 and 8 at 4,096-row chunks on
GB10 (Llama 3.3 70B, Qwen3 MoE shapes), D64 by 8 from 128 rows on GB10 and at 4,096 on sm_86,
D64 by 16, D256 by 3/4, chunks of 128-255 rows where measured.

## 4. Open

- **End to end**: run, see section 5.
- **The per-layer classification** is 4-8% of the attention at 8K (fwd column) and 30% on SWA
  128: a classification shared by a step's layers (one per mask and tile geometry) would close
  most of the remaining gap to FA2 at D128 (84 vs 91). Needs a buffer that lives from the first
  to the last attention node on a mask (an executor or graph change).
- D128 at 1 CTA a multiprocessor still trails upstream open by 4% (88 vs 92: the F32 Q/O
  traffic FA2 has as F16); D256 76-82 vs 88.
- An FA2 GQA-packed tile is not what FA2 runs; FlashInfer's packing (95-96 at D128 on GB10) is
  the next comparator if the shared classification does not close D128 grouped on sm_86.

## 5. End to end (prereg.json; 2026-11-19)

[../m35-xm2/speed.sh](../m35-xm2/speed.sh) with `ARMS='main xm2 xm2 main main xm2'` (3 alternated
runs an arm, 3 repeats a run, so n=9): main's refbuild `3f19b3e4` against this tree rebased onto it,
both spark-native, a fresh one-slot server and dropped page cache each run, `--gpu` jobs
`xm2b-gate` (spark: gpt-oss, Gemma 4, Qwen3.8; spark-b: Llama 3.3 70B NVFP4 `75ad562e`, Mistral Small 4).
Llama IDs: the model's own tokenizer over the first 200,000 characters of the M3 corpus (51,435
tokens, no special tokens). Prefill tok/s, min-max (median):

| Family | Prompt | main | this tree | Ratio | Verdict |
| --- | --- | --- | --- | --- | --- |
| Llama 3.3 70B NVFP4 (D128 by 8, 4,096-row chunks) | 8,192 | 672-678 (673) | 695-700 (696) | 1.034 | band switch (GGML to FA2 at 4,096-row chunks), kernel 1.06-1.08x over GGML with disjoint ranges; no regression |
| gpt-oss-120b (D64 by 8, SWA 128) | 8,192 | 2,701-2,729 (2,721) | 2,710-2,768 (2,745) | 1.009 | paper cut (kernel 1.07x causal, 1.20x SWA, one 7-sample run each), no regression |
| Qwen3.8-27B (D256 by 6) | 8,192 | 1,001-1,006 (1,004) | 1,003-1,010 (1,007) | 1.003 | neutral |
| Gemma 4 26B-A4B (D256 local by 2) | 8,192 | 3,852-3,877 (3,861) | 3,838-3,885 (3,872) | 1.003 | neutral |
| Mistral Small 4 (expanded MLA) | 7,680 | 1,930-2,230 (2,225) | 2,245-2,250 (2,248) | 1.010 | neutral (main had one slow run) |

No family's median is below main's minimum (the prereg's failure rule), so no band cell is
withdrawn. Only Llama gains measurably end to end; the others spend little of a step in the
changed kernels. Checks: section 6.

## 6. Check log (final tree on main 3f19b3e4)

- spark, job `xm2b-build` and spark-b `xm2b-build`: spark-native builds, rc 0.
- spark, job `xm2b-shared` (`--shared --mem 48G`): `-LE 'models|timing'`, 5,123 of 5,126 passed;
  3 disabled timing tests, 1 skipped (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, a
  build-profile skip).
- spark-b, job `xm2b-models` (`--gpu-functional --mem 90G`): `-L models -LE models-large` for GptOss, Glm,
  Gemma, Mistral, Phi, Muse, 62 of 63 passed, 1 skipped (`Qwen2/ImportGemmaTest...qwen2`, needs a file
  not staged). spark-b, job `xm2b-large` (`--gpu`): the `models-large` ones of those names (Gemma 4
  serving, vision, components), 11 of 11 passed.
- Workstation sm_86 (hostlock shared): `-L gpu-discrete -R 'Fa2|GgmlExtOps|GgmlLower'` with only
  `ggml_ext_ops_test` and `ggml_lower_test` built: 67 passed incl. `Fa2PrefillMatchesTheReference`,
  25 skipped (sm_121-only), 24 not run (their binaries not built there), 0 failed.
- GB10 `xm2b-tests1` (before the rebase): 165 of 165.
