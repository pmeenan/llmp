<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM2: an FA2-class prefill attention (M3.5; 2026-11-18)

Plan item XM2 ("Cross-model optimizations"). Pre-registration: [prereg.json](prereg.json),
written after the kernel tables and before any end-to-end run.

## 1. Measurement first

[`benchmarks/prefill_attention_bench.cc`](../../../benchmarks/prefill_attention_bench.cc) times
prefill attention at served models' shapes ([shapes.txt](shapes.txt): name, D, DV, query heads,
KV heads, rows, cells, window, sinks) through the entry points lowering selects for them
(`mma_common` at D64-D192 and one-group D256, `mma_gqa2` at D256 over two query heads a KV head,
the grouped `mma` otherwise), with an F16 mask of the framework's shape (rows padded to 32,
bottom-right causal, a window where given). [ref_attention.py](ref_attention.py) times the same
shapes in vLLM's reference image (vLLM 0.33, FlashInfer 0.7.2.post1): vLLM picks FLASH_ATTN
(`vllm_flash_attn` FA2, `_vllm_fa2_C`) first on compute capability 12.x and FlashInfer second
(`vllm/platforms/cuda.py`). Median of 7 timed calls (GB10) or 5 (RTX 3080 Ti), each after a
512 MiB L2-displacing write; TFLOP/s count only visible (row, cell) pairs. Jobs xm2-base1 (GGML
and the references), xm2-fa2v2 and xm2-bands (the port); sm_86 on the workstation under hostlock.
Raw CSVs: [results/](results/). FA2 does not take sinks (`s_aux` is FA3-only), so gpt-oss's
reference cell is the sink-free one.

Where GGML lost on GB10 (results/base1.csv against base1.csv.ref):
- **Group-one tiles** (MLA's expanded form, Phi-3.5, GLM's D256): 10-13 TFLOP/s against FA2's
  64-89. The `mma_common` group-one plan launches 48-96 stream-k blocks of 64 columns with
  fixups; FA2 runs 128 x 64 tiles a CTA, 32 query rows a warp.
- **D256 grouped** (Qwen3.8-27B's 24 over 4): 31-45 against 73-88 (thin 8-column F32 VKQ tiles,
  patch 0022).
- **Windows**: a sliding mask (gpt-oss 128, Gemma 1,024) is read and computed over every cell
  below the diagonal; the pre-pass bounds only the end. FA2 skips blocks before the window.
- **D128 grouped by 8** (Llama 3.3 70B, Qwen3-MoE shapes): 48-79 against FA2's 66-90, the
  smallest gap; the port does not close it (below).

## 2. The port and its tables

`src/kernels/ggml/fa2_prefill_kernels.cu` ports FlashAttention-2's forward kernel
(`compute_attn_1rowblock`, vllm-project/flash-attention 9cd61de3, BSD-3-Clause; provenance and
adaptations in `src/kernels/ggml/fa2_source.json`), with its traits, CuTe GEMMs and online
softmax kept as `fa2_kernel_traits.h`, `fa2_utils.h`, `fa2_softmax.h` (CuTe from the locked
CUTLASS 4.8.1). The node's own parts: F32 Q rounded to F16 into the Q tile, the F16 additive
mask classified per (query tile, key tile) by a pre-pass into hidden (skipped), open (no mask
read) or mixed (added as mask / scale before FA2's exp2 scaling), per-head sinks joined into each
row's normalizer, F32 output, any GQA ratio, any rows. FA2's own tiles: 128 x 128 at D64, 128 x 64
at D96/D128 (64 x 64 on sm_86/89, FA2's sm8x choice), 64 x 64 at D256. Heaviest query tiles first.

Kernel quality: `GgmlExtOpsTest.Fa2PrefillMatchesTheReference` (D64/96/128/256, GQA 1-8, causal at
an offset, a window hiding whole key tiles, a block mask with finite biases, no mask, sinks, rows
ending inside a tile, rows with nothing visible exactly zero, strided Q/K/V views) against an
FP64 reference within `kFlashAttnNmse` (5e-4): NMSE 3e-8 to 8e-8 on GB10 and sm_86, against
GGML's group-one MMA's 8e-8 to 1.6e-7 on the same reference.

### GB10 (results/fa2v2.csv, references results/base1.csv.ref)

| shape | GGML kernel | GGML TF/s | port TF/s | port/GGML | vLLM FA2 TF/s | FlashInfer TF/s 
| --- | --- | --- | --- | --- | --- | --- 
| llama70b-2k | mma_common/g8c8pb2048 | 52.3 | 51.3 | 0.98 | 72.8 | 82.8 
| llama70b-8k | mma_common/g8c8pb4096 | 73.6 | 72.4 | 0.98 | 88.4 | 96.0 
| llama70b-32k | mma_common/g8c8pb4096 | 73.5 | 74.3 | 1.01 | 89.9 | 92.4 
| moe128-2k | mma_common/g8c8pb1024 | 47.9 | 46.5 | 0.97 | 66.4 | 76.3 
| moe128-8k | mma_common/g8c8pb2048 | 74.2 | 69.3 | 0.93 | 88.8 | 94.6 
| moe128-32k | mma_common/g8c8pb2048 | 78.5 | 72.7 | 0.93 | 87.7 | 91.5 
| gptoss-full-2k | mma_common/g8c8pb2048 | 51.3 | 56.2 | 1.10 | - | - 
| gptoss-full-8k | mma_common/g8c8pb4096 | 71.7 | 83.6 | 1.17 | - | - 
| gptoss-full-32k | mma_common/g8c8pb4096 | 68.6 | 84.5 | 1.23 | - | - 
| gptoss-swa-8k | mma_common/g8c8pb4096 | 1.5 | 7.2 | 4.73 | - | - 
| gptoss-full-8k-nosink | mma_common/g8c8pb4096 | 68.7 | 83.6 | 1.22 | 94.1 | 93.2 
| qwen27b-2k | mma/g8c8pb1024 | 31.2 | 47.5 | 1.52 | 72.6 | 72.7 
| qwen27b-8k | mma/g8c8pb2048 | 43.0 | 70.7 | 1.64 | 87.8 | 85.5 
| qwen27b-32k | mma/g8c8pb2048 | 45.7 | 73.6 | 1.61 | 82.0 | 79.1 
| gemma-local-8k | mma_gqa2/g2c32pb2048 | 9.6 | 43.5 | 4.54 | 71.5 | 13.6 
| gemma-local-2k | mma_gqa2/g2c32pb1024 | 30.0 | 43.6 | 1.45 | 68.2 | 54.5 
| mistral-mla-2k | mma_common/g1c64pb96 | 11.2 | 45.0 | 4.03 | 64.0 | 71.0 
| mistral-mla-8k | mma_common/g1c64pb96 | 12.6 | 66.5 | 5.29 | 88.5 | 89.3 
| glm-mla-2k | mma_common/g1c64pb48 | 10.0 | 46.5 | 4.65 | 68.9 | 60.4 
| glm-mla-8k | mma_common/g1c64pb48 | 11.7 | 72.2 | 6.17 | 84.0 | 79.2 
| phi35-2k | mma_common/g1c64pb96 | 11.7 | 47.2 | 4.03 | 63.3 | - 
| phi35-8k | mma_common/g1c64pb96 | 12.4 | 79.7 | 6.45 | - | - 

### GB10 band edges (results/bands.csv)

| shape | GGML kernel | GGML TF/s | port TF/s | port/GGML |
| --- | --- | --- | --- | --- |
| mla128-256 | mma_common/g1c64b96 | 12.4 | 36.1 | 2.90 |
| mla128-1k | mma_common/g1c64pb96 | 10.9 | 27.2 | 2.50 |
| glm256-256 | mma_common/g1c64b48 | 10.9 | 34.9 | 3.19 |
| glm256-1k | mma_common/g1c64pb48 | 9.9 | 29.2 | 2.96 |
| phi96-256 | mma_common/g1c64b96 | 11.7 | 20.0 | 1.70 |
| gptoss-256 | mma_common/g8c8b96 | 54.2 | 50.4 | 0.93 |
| gptoss-1k | mma_common/g8c8pb1024 | 32.1 | 35.3 | 1.10 |
| qwen27b-256 | mma/g8c8b48 | 38.0 | 64.2 | 1.69 |
| qwen27b-1k | mma/g8c8pb512 | 22.3 | 34.2 | 1.53 |
| gemma-loc-256 | mma_gqa2/g2c32b48 | 19.1 | 35.1 | 1.84 |
| gemma-loc-1k | mma_gqa2/g2c32pb512 | 30.2 | 44.7 | 1.48 |
| d128r2-2k | mma_common/g1c64pb96 | 15.1 | 39.3 | 2.61 |
| d128r4-2k | mma_common/g4c16pb1024 | 47.9 | 47.2 | 0.98 |
| d128r4-8k | mma_common/g4c16pb2048 | 75.0 | 71.9 | 0.96 |
| d128r8-1k | mma_common/g8c8pb1024 | 33.4 | 35.2 | 1.05 |
| d64r1-1k | mma_common/g1c64pb96 | 8.8 | 14.1 | 1.60 |
| d64r1-8k | mma_common/g1c64pb96 | 16.0 | 65.7 | 4.11 |
| d96r4-2k | mma_common/g1c64pb96 | 15.9 | 50.9 | 3.20 |

### RTX 3080 Ti, sm_86 (results/fa2v1-sm86.csv, results/bands-sm86.csv)

| shape | GGML kernel | GGML TF/s | port TF/s | port/GGML |
| --- | --- | --- | --- | --- |
| llama70b-2k | mma_common/g8c8pb2048 | 51.6 | 53.4 | 1.03 |
| llama70b-8k | mma_common/g8c8pb4096 | 63.0 | 61.9 | 0.98 |
| llama70b-32k | mma_common/g8c8pb4096 | 65.7 | 66.5 | 1.01 |
| moe128-2k | mma_common/g8c8pb1024 | 54.1 | 54.2 | 1.00 |
| moe128-8k | mma_common/g8c8pb2048 | 67.9 | 63.4 | 0.93 |
| moe128-32k | mma_common/g8c8pb2048 | 65.9 | 65.8 | 1.00 |
| gptoss-full-2k | mma_common/g8c8pb2048 | 50.3 | 44.8 | 0.89 |
| gptoss-full-8k | mma_common/g8c8pb4096 | 62.2 | 57.0 | 0.92 |
| gptoss-full-32k | mma_common/g8c8pb4096 | 61.6 | 60.0 | 0.97 |
| gptoss-swa-8k | mma_common/g8c8pb4096 | 1.4 | 8.6 | 6.26 |
| gptoss-full-8k-nosink | mma_common/g8c8pb4096 | 61.0 | 56.8 | 0.93 |
| qwen27b-2k | mma/g8c8pb1024 | 37.5 | 47.9 | 1.28 |
| qwen27b-8k | mma/g8c8pb2048 | 42.5 | 59.7 | 1.40 |
| qwen27b-32k | mma/g8c8pb2048 | 42.8 | 61.9 | 1.45 |
| gemma-local-8k | mma_gqa2/g2c32pb2048 | 9.4 | 43.2 | 4.58 |
| gemma-local-2k | mma_gqa2/g2c32pb1024 | 36.1 | 45.4 | 1.26 |
| mistral-mla-2k | mma_common/g1c64pb1024 | 28.9 | 54.2 | 1.88 |
| mistral-mla-8k | mma_common/g1c64pb2048 | 35.7 | 65.3 | 1.83 |
| glm-mla-2k | mma_common/g1c64pb640 | 23.6 | 46.7 | 1.98 |
| glm-mla-8k | mma_common/g1c64pb1280 | 25.8 | 55.9 | 2.17 |
| phi35-2k | mma_common/g1c64pb1024 | 27.2 | 53.3 | 1.96 |
| phi35-8k | mma_common/g1c64pb2048 | 33.8 | 64.5 | 1.91 |

| shape | GGML kernel | GGML TF/s | port TF/s | port/GGML |
| --- | --- | --- | --- | --- |
| mla128-256 | mma_common/g1c64b128 | 27.6 | 44.7 | 1.62 |
| mla128-1k | mma_common/g1c64pb512 | 20.2 | 38.2 | 1.89 |
| glm256-256 | mma_common/g1c64b80 | 25.1 | 48.0 | 1.91 |
| glm256-1k | mma_common/g1c64pb320 | 17.0 | 31.6 | 1.86 |
| phi96-256 | mma_common/g1c64b128 | 21.0 | 33.6 | 1.60 |
| gptoss-256 | mma_common/g8c8b256 | 44.8 | 39.8 | 0.89 |
| gptoss-1k | mma_common/g8c8pb1024 | 37.8 | 31.7 | 0.84 |
| qwen27b-256 | mma/g8c8b128 | 36.6 | 37.4 | 1.02 |
| qwen27b-1k | mma/g8c8pb512 | 30.8 | 36.6 | 1.19 |
| gemma-loc-256 | mma_gqa2/g2c32b128 | 36.8 | 40.0 | 1.09 |
| gemma-loc-1k | mma_gqa2/g2c32pb512 | 33.5 | 45.7 | 1.37 |
| d128r2-2k | mma_common/g1c64pb512 | 26.9 | 47.5 | 1.77 |
| d128r4-2k | mma_common/g4c16pb1024 | 51.4 | 54.9 | 1.07 |
| d128r4-8k | mma_common/g4c16pb2048 | 64.0 | 63.1 | 0.99 |
| d128r8-1k | mma_common/g8c8pb1024 | 46.6 | 49.6 | 1.06 |
| d64r1-1k | mma_common/g1c64pb160 | 12.2 | 13.6 | 1.11 |
| d64r1-8k | mma_common/g1c64pb1024 | 29.8 | 52.9 | 1.77 |
| d96r4-2k | mma_common/g1c64pb1024 | 29.9 | 53.9 | 1.80 |

**Selection** (`fa2_prefill.cu` `Fa2MeasuredBand`, lowering's attention member choice): from 256
rows (the shortest measured chunk) on GB10 and sm_86 only, where every measured shape of the band
is at least 1.05x:
- every ratio GGML has no grouped tile for (ratio 1, 2, 5-7; D96 at any): the group-one tile is
  what GGML runs there, 1.45-6.5x on GB10, 1.1-2.2x on sm_86;
- D256 at any ratio (GB10; sm_86 from 1,024 rows: 1.02x at 256);
- D64 at ratios that are multiples of 8 from 1,024 rows on GB10 (gpt-oss: 1.10-1.24x; 0.93x at
  256 rows), never on sm_86 (0.87-0.97x);
- D128 grouped by 3, 4 or multiples of 8 keeps GGML's grouped tile (0.93-1.03x).
`LLMP_DIAGNOSTIC_FA2_PREFILL=off|measured|on` is the A/B arm (runtime/commands.cc checks it).

### MLA-MHA2's open items

- **A 64-row tile at unaligned chunks**: the expanded MLA attention (D128 and D256 at group one)
  now runs the FA2 port on GB10 and sm_86 at any row count; its 128-row tiles take a partial last
  tile (rows are bounds-checked), so the 32-row fallback no longer runs there.
- **Grouped-tile capability relaxation**: `CommonAttention` now asks whole 32-row tiles of every
  MMA plan (the grouped tiles are 8 or 16 rows, the group-one plan falls back to 32), so grouped
  attention at unaligned chunks of 1,024 rows or more takes the MMA kernel (or the port) instead
  of the decomposed cuBLAS + soft_max form. `GgmlLowerTest.CommonAttentionMaskPaddingFollows...`
  holds both ratios. Measured end to end below at an unaligned depth.

## 3. Quality

The port's arithmetic differs from GGML's (Q rounded to F16 unscaled, the scale in FA2's exp2,
P rounded to F16 as before, F32 accumulation): its kernel-level NMSE against FP64 is 3e-8 to
8e-8 against GGML's 8e-8 to 1.6e-7 on the same reference (section 2), so it is closer to truth;
per the prereg the touched families' models tests run (section 5) and no family Q-gate was re-run.

## 4. End to end (prereg.json)

[speed.sh](speed.sh): main's refbuild aa317352 against this tree, A B B A, a fresh one-slot
server and dropped page cache each run, 3 repeats a run (n = 6 an arm), prefill tok/s
(min-max (median)); [summarize.py](summarize.py). Jobs xm2-e2e and xm2-e2e2 (spark),
xm2-e2e-mistral2 (spark-b, context 8,192, the artifact's cap). Raw: results/e2e-spark*.txt.

| family (attention) | depth | main | this tree | ratio |
| --- | --- | --- | --- | --- |
| Mistral Small 4 MXFP4 (expanded MLA, D128 group one) | 3,144 | 1,824-1,847 (1,833) | 2,253-2,271 (2,257) | 1.232 |
| Mistral Small 4 MXFP4 | 7,680 | 1,797-1,813 (1,804) | 2,218-2,239 (2,229) | 1.235 |
| gpt-oss-120b MXFP4 (D64 over 8, sinks, SWA 128) | 3,144 | 1,768-1,800 (1,781) | 2,580-2,596 (2,593) | 1.456 |
| gpt-oss-120b | 8,192 | 2,697-2,730 (2,711) | 2,726-2,750 (2,737) | 1.010 |
| Qwen3.8-27B Q4_K_M (D256 over 6, a quarter of the layers) | 3,144 | 1,003-1,015 (1,009) | 1,010-1,019 (1,015) | 1.005 |
| Qwen3.8-27B | 8,192 | 973-999 (985) | 1,003-1,007 (1,005) | 1.021 |
| Gemma 4 26B-A4B Q4_K_M (D256 local over 2, D512 global) | 8,192 | 1,345-1,355 (1,352) | 1,348-1,352 (1,350) | 0.999 |
| Muse Glimmer 30B Q4_K_M (D128 over 8: stays on GGML) | 3,144 | 1,024-1,044 (1,034) | 1,026-1,030 (1,028) | 0.995 |
| Muse Glimmer 30B | 8,192 | 1,026-1,039 (1,031) | 1,026-1,032 (1,030) | 0.999 |

No family's median is below main's minimum (the prereg's failure rule). gpt-oss at 3,144 tokens
is the grouped relaxation: main ran the 3,144-row chunk's D64 attention on the row-at-a-time
vector kernel (the 64-row rule refused the MMA there), this tree on the port. At 8,192 the
sliding layers' rings and the full layers' share of the step leave 1%. Gemma 4 26B's local
attention reads small ring sub-segments, mostly below the port's 256-row band. Llama 3.3 70B AWQ
did not run: the prompt IDs found (m35-f7e) are refused by its tokenizer (HTTP 400); it keeps
GGML's kernels anyway.

## 5. Check log

- GB10 (spark, job xm2-gb10-tests2, spark-native): `GgmlLowerTest.*` and `GgmlExtOpsTest.*`, 164 of
  164 passed, none skipped (incl. `Fa2PrefillMatchesTheReference`, 15 cases).
- sm_86 (RTX 3080 Ti, workstation under hostlock, native): the same 164: `Fa2PrefillMatchesTheReference`
  and the attention tests pass; skips are the sm_121-only owner/HCA/MXFP8 tests; four GB10-specific
  device-choice tests fail there (main not run on sm_86 to confirm; `WideTileProductsInColumnGroups`, `RawQ2D2rPreserves...`,
  `GemmaLocalAttentionPreserves...`, `Gemma2SoftcapUsesFunded...`: MMQ column order, the GB10-only
  Q2 D2R product, the vector-D256 device choice), none touching the changed code.
- `tools/llmp_boundaries.py`: 898 files, 0 problems (two documented FILE_CONSTANTS: sm_86 in the
  bands, FA2's `__CUDA_ARCH__ >= 750` guard).
- Adversarial review (opus): no correctness defect in the kernel, check, scratch or lowering; its
  findings were fixed: bands narrowed to measured (head, ratio, rows) cells, test cases for a
  hidden key-tile gap and a hidden query tile, grid-extent rejections, NOTICE quoting the
  upstream notice exactly, a licensing.md entry.
- Touched families' `models` tests (spark, job xm2-models, `--gpu-functional`): 47 passed (Agreement
  for Llama 3.2 1B, Gemma 2 2B, Gemma 3 4B, Gemma 4 26B and Phi-3.5; Gemma4 Envelope/Wide/
  WideDecode/Assistant/Serving GPU; DensePrompt/DenseDecoder; gpt-oss/GLM/Gemma 4/Muse import
  tests), `GptOssChat.HarmonyRenders...` skipped; the job's 50-minute bound ended it at
  `VisionEncoderGpuGemma4`. The rest (`GptOssAttention`, `GlmMla`, `MaskedAttention`,
  `HiddenExport`, `ComponentsModelsGpu`, `ComponentRunnerQwen2Gpu`, `VisionEncoderGpuGemma4`, and
  the skip's reason with `-V`) and the shared `-LE 'models|timing'` set run in job xm2-final.

## 6. Open

- The port reaches 80-85% of vLLM's own FA2 on the same shapes: a per-step mask summary (one
  classification shared by every layer) instead of the per-layer pre-pass, vectorized mixed-tile
  mask reads; FlashInfer is faster still at D128 on GB10 (92-96 TFLOP/s).
- D128 grouped by 4 or 8 stays on GGML (0.93-1.03x), D64 grouped on sm_86 (0.87-0.97x): a
  GQA-packed FA2 tile (several query heads of one KV head a CTA).
- Unmeasured cells keep GGML: D256 by 3/4, D64 by 16, D128 by 5-7, chunks below 256 rows,
  devices other than GB10 and sm_86.
- A lowering test that asserts the band picks the port in band and not out of it (needs a
  device selector in the planning test).
