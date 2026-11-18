<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MLA-MHA2: group-one MMA at unaligned prompt chunks; GLM expanded bands after an FP32 truth re-gate (M3.5; 2026-11-18)

Follows [MLA-MHA](../m35-mla-mha/README.md) (its section 4 finding and section 7 open items).
Pre-registration: [prereg.json](prereg.json), written before any timed run or the truth forward.
Hardware: spark (GB10), default 4,096-row chunk, `speed.sh`/`summarize.py` of MLA-MHA, one fresh
server an arm, page cache dropped, median over 6 runs an arm (two runs A E E A, 3 repeats a run).

## 1. What changed

1. **Group-one flash-attention MMA at 32-row tiles.** MLA-MHA's finding: the expanded K 128 /
   V 128 attention selected `ggml.flash_attn_ext.mma_common` at 3,128 rows but the decomposed
   `ggml.soft_max` at 3,144 and 3,168 (plans.sh, jobs mlamha2-p1/p2): `CommonAttention` required
   the mask's rows to cover whole 64-row tiles from 1,024 rows (the upstream mask pre-pass reads
   whole query tiles) while the framework pads masks to 32 rows, so every chunk of rows 1..32 mod
   64 fell to cuBLAS + soft_max. `PlanFlashAttnMmaCommon` (src/kernels/ggml/fattn_mma.cu) now takes
   the 32-row tile where the 64-row tiles' tail would read past the mask, and `CommonAttention`
   (capabilities.cc) accepts whole 32-row tiles, narrowed to one query head per KV head (group
   one). Device test `ggml_ext_ops_test` `CommonMmaTakesThirtyTwoRowTilesWhereTheMaskEndsInsideASixtyFourRowTile`
   (D128 and D256 at 1,032 rows, 32-row tiles, and 1,088, 64-row tiles) within `kFlashAttnNmse` of
   an FP64 reference; `ggml_lower_test` `CommonAttention*`.
2. **`kExpandedPrefill` bands** (components/mla.cc): Mistral 768 rows over 768-1,023 read cells
   (new); GLM-4.7-Flash (latent 512, rope 64, nope 192, V 256, 20 heads) 512/512-1,023,
   1,024/1,024-2,048 and 4,096/4,096. Unit test `MlaMeasuredPrefillFollowsTheTable`.
3. **GLM quality re-gate against an FP32 truth** (section 3).

## 2. Speed

### Unaligned chunks, against main (job mlamha2-c1; main's refbuild 1e8611e9; default arm; n = 6 each)

| format | depth | main | this tree | ratio |
| --- | --- | --- | --- | --- |
| EXL3 2.03 | 768 | 1,458-1,489 (1,469) | 1,582-1,598 (1,590) | 1.082 |
| EXL3 2.03 | 3,144 | 915-928 (921) | 1,829-1,843 (1,834) | 1.992 |
| EXL3 2.03 | 4,096 | 1,912-1,927 (1,917) | 1,912-1,921 (1,919) | 1.001 |
| Mistral MXFP4 GGUF | 768 | 1,090-1,115 (1,112) | 1,181-1,191 (1,185) | 1.066 |
| Mistral MXFP4 GGUF | 3,144 | 871-888 (875) | 1,759-1,833 (1,828) | 2.091 |
| Mistral MXFP4 GGUF | 4,096 | 1,980-1,985 (1,982) | 1,970-1,981 (1,977) | 0.998 |
| GLM-4.7-Flash Q8_0 | 512 | 1,591-1,643 (1,632) | 1,731-1,777 (1,763) | 1.080 |
| GLM-4.7-Flash Q8_0 | 1,024 | 1,979-2,003 (1,992) | 2,270-2,310 (2,289) | 1.149 |
| GLM-4.7-Flash Q8_0 | 2,048 | 2,070-2,093 (2,081) | 2,412-2,442 (2,428) | 1.167 |
| GLM-4.7-Flash Q8_0 | 3,144 | 1,948-1,962 (1,953) | 1,956-1,958 (1,957) | 1.002 (absorbed) |
| GLM-4.7-Flash Q8_0 | 4,096 | 1,870-1,882 (1,876) | 2,037-2,048 (2,040) | 1.087 |

The 3,144-row prompts of the Mistral formats doubled: main ran them decomposed (a last chunk at
rows 1..32 mod 64); the 4,096 (aligned) cells did not move. No cell regressed. Main (74c99acf's
successor 1e8611e9) already had the Mistral bands from MLA-MHA.

### Crossover, expanded against absorbed (job mlamha2-x1; median tok/s, expanded / absorbed)

| depth | EXL3 2.03 | Mistral MXFP4 | GLM-4.7-Flash Q8_0 |
| --- | --- | --- | --- |
| 512 | 1.042 | 1.037 | 1.080 |
| 768 | 1.078 | 1.063 | 1.116 |
| 1,024 | 1.087 | 1.079 | 1.141 |
| 2,048 | 1.110 | 1.134 | 1.158 |
| 3,144 | 1.073 | 1.056 | 1.041 |
| 4,096 | 1.136 | 1.137 | 1.086 |
| 7,680 | 1.100 | 1.111 | |
| 8,192 | | | 1.001 |
| 16,384 | 1.021 | | |

Ranges are disjoint everywhere above (n = 6, run ranges within about 2%; GLM absorbed at 512-768
spans 1,504-1,652). Table rule (prereg): a band enters only where every format measured for that
geometry is at least 1.05x. Mistral: 768 now qualifies (1.063 / 1.078), 512 does not (1.04). GLM:
512-2,048 and 4,096 qualify; 3,144 (1.041) and 8,192 (1.001) stay absorbed.

### Unaligned rows inside the bands (job mlamha2-x2; expanded / absorbed, n = 6)

| rows | EXL3 2.03 | Mistral MXFP4 | GLM-4.7-Flash |
| --- | --- | --- | --- |
| 1,100 | 1.059 | 1.065 | 1.091 |
| 2,000 | 1.075 | 1.098 | 1.110 |

All at least 1.05x with disjoint ranges, so the bands hold at unaligned rows with the 32-row tile.
The 32-row tile costs about 7% against a 64-row tile on the same attention (open item below).

## 3. GLM-4.7-Flash quality re-gate against an FP32 truth

MLA-MHA's short Q-gate cell faoff measured agreement with llama.cpp (expanded: 4 hard
mismatches against a bound of 3; absorbed passes). AGENTS.md rule 11: gates measure quality
against an independent truth; closer to truth passes. `tools/reference/glm_mla_forward.py` (`.sh`)
runs a teacher-forced forward over the Q8_0 GGUF's own weights (unsloth/GLM-4.7-Flash-GGUF@0d32489e,
dequantized by gguf-py: d x q is exact in float32) through transformers 5.22.1's `glm4_moe_lite`
modules in `llmp-hf-reference:20261103`, one layer resident, float32 throughout (K and V never
rounded to F16), TF32 off, float64 log-softmax over the vocabulary; same IDs as the F5 gate
(1,024 short, 9,216 depth). A second truth arm keeps attention in float64: its distance to the
float32 truth is the truth's own variance.

**Recorded: layernorm eps.** The truth uses HF's `q_a_layernorm`/`kv_a_layernorm` eps 1e-6; the
GGUF metadata says 1e-5. The effect is inside the truth's variance (sanity below), but the two
differ and the truth follows the HF reference.

Sanity (truth against llama.cpp 512 rows FA on; prereg bound |PPL| <= 2%, mean |dNLL| <= 0.15):
short 0.41%, 0.0711, 1 hard; depth 0.17%, 0.0622, 3 hard. Passes (native's own distance is
0.063-0.071).

Distances to the truth (PPL change, mean |dNLL|, hard mismatches, near ties):

| phase | candidate | PPL | mean dNLL | hard | near |
| --- | --- | --- | --- | --- | --- |
| short | **native expanded** | -0.062% | 0.0615 | 0 | 27 |
| short | native absorbed | +0.191% | 0.0713 | 2 | 29 |
| short | llama.cpp default / b8 / b64 / b2048 / faoff | +0.412 / +0.362 / +0.016 / +0.225 / +0.453% | 0.0711 / 0.0673 / 0.0647 / 0.0681 / 0.0682 | 1 / 1 / 1 / 1 / 1 | 26-33 |
| short | float64-attention truth arm | +0.0001% | 0.00001 | 0 | 0 |
| depth | **native expanded** | +0.154% | 0.0603 | 0 | 329 |
| depth | llama.cpp default / b8 / b64 / b2048 / faoff | +0.173 / +0.183 / -0.028 / -0.067 / +0.131% | 0.0622 / 0.0614 / 0.0598 / 0.0610 / 0.0612 | 3 / 4 / 2 / 3 / 2 | 305-330 |
| depth | float64-attention truth arm | -0.005% | 0.00053 | 0 | 1 |

Pass rule (each distance at most the largest of llama.cpp's five geometries' plus the truth's
variance): the expanded form passes both phases (short hard 0 against 1; depth 0 against 4;
PPL and mean dNLL below the reference's). It is closer to the truth than llama.cpp on hard
mismatches and PPL at both depths. The 4-mismatch cell measured agreement, not quality. (Truth
dumps at spark `~/.local/share/llmp/m35-mla-mha2/truth` were deleted at cleanup; the numbers above
are the record.)

## 4. Check log

- `ggml_lower_test`, `ggml_ext_ops_test` (whole binaries, incl. the new D128/D256 32-row-tile device test), components `*Mla*` and `ComponentsCatalogGpu*Mla*`: 180 of 180 passed on spark (GB10), job mlamha2-fin1.
- Shared `-LE 'models|timing'` set on the final tree: 5,072 of 5,072 run passed on spark (job mlamha2-shared); not run: `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg` (core media profile only) and 3 disabled timing tests. After the run only comments in `mla.cc` changed.
- MLA `models` tests (`-L models -R 'glm|mistral|mla'`, 5 tests incl. `GlmMlaAttentionGpuTest`): passed on spark (job mlamha2-models2, `--gpu-functional`).
- `tools/llmp_boundaries.py`: 889 files, 0 problems (workstation).
- Adversarial review (opus): no defects; its notes (ratio-1 MHA families unmeasured, per-chunk bands) are in section 5.

## 5. Open

- **Grouped-tile capability relaxation** (MMA at more than one query head per KV head in
  `CommonAttention`): needs a per-family measurement before it widens.
- **A 64-row tile at unaligned rows**: the 32-row tile costs about 7% of the attention; a bounded
  pre-pass patch or 64-row mask padding would recover it.
- **An FA2-class D128 prefill kernel** (GGML's MMA at K 128 / V 128 reaches about 15 TFLOP/s on
  GB10): the rest of ExLlamaV3's prefill lead.
- Not measured: ratio-1 masked MHA families (D64-D128) at unaligned chunks of 1,024+ rows now take the 32-row MMA (previously the vec or decomposed route); measure per family. Bands are per chunk: a first chunk of 769-1,023 rows reads 1,024 cells and stays absorbed; an 8,192-token prompt's first 4,096-row chunk is expanded.
- GLM at 3,144 rows (1.04) and 8,192 (1.00), Mistral at 512, and rows past 7,680 stay absorbed.
