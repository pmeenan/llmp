<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-Q27: Qwen3.8-27B NVFP4 and FP8 re-imported with import-time norm widening

Plan follow-up of NV4P-GLIM ([report](../m35-nv4p-glim/README.md), RE-086): `WeightRole::f32_read`
parameters stored as BF16/F16 widen exactly to F32 at import, which removes their per-step
`cpy_scalar_contiguous<bf16,float>` launches. Pre-registration, written before any new import was
scored or timed: [prereg.json](prereg.json). Raw numbers: [results.json](results.json).

Both arms ran one build, refbuild `c765f7f9` (main `eb270379`, which holds the widening; `llmp import`
and `llmp-runtime` from it), on `spark`; only the artifact differs. Stable IDs are unchanged (D-138).

## What the re-import changes ([index_diff.py](index_diff.py))

| Model | stable ID | old content | new content | resources changed |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`) | `16271518...` | `5a40e750...` | `3d3b8a86...` | 48 `ssm_norm.weight` bf16 -> f32 |
| Qwen3.8-27B FP8 (`Qwen/Qwen3.8-27B-FP8@017b9c7a`) | `d79f7cff...` | `53b234f0...` | `440d1d7b...` | 48 `ssm_norm.weight` + 48 `ssm_dt.bias` bf16 -> f32 |

Every other resource's format and size is equal. The family's attention, FFN and final norms already
stored F32 (the zero-centered `plus_one` fold derives F32), so the gain is small by construction: 48
(NVFP4) or 96 (FP8) of a decode step's launches. The NVFP4 import keeps `ssm_dt.bias` and the conv taps
BF16 (tiled by the import, not widened); the FP8 import keeps the conv taps.

## Quality: bit-identical

`gate.sh native` (F17, `prompts-short.json`, 1,024 targets, chunk 512, F16 K/V, 1 slot, top-20) on the old
and the new artifact, job `q27-qual` (spark, `--gpu-functional`, 48G): the two dump files are byte-identical
for both models (sha256 `355912b7...` NVFP4, `bf42ef38...` FP8), so no quality gate beyond identity was owed.

## Speed (job `q27-speed`, spark, `--gpu`; 3 rounds alternated, cache dropped per arm; min-median-max)

| Model / cell | old | new | new/old | bound (old min less old range) |
| --- | --- | --- | --- | --- |
| NVFP4 8K prefill tok/s | 1866.7-1872.0-1873.7 | 1850.3-1867.4-1868.5 | 0.998 | 1859.7 ok |
| NVFP4 C1 | 12.06-12.07-12.08 | 12.11-12.12-12.12 | 1.004 | 12.04 ok |
| NVFP4 C2 | 23.05-23.06-23.08 | 22.99-23.05-23.09 | 1.000 | 23.02 ok |
| NVFP4 C4 | 39.94-39.98-39.98 | 39.93-39.98-40.04 | 1.000 | 39.90 ok |
| FP8 8K prefill tok/s | 1908.6-1912.5-1912.7 | 1900.8-1903.7-1913.0 | 0.995 | 1904.5 **miss by 0.8** |
| FP8 C1 | 7.95-7.95-7.96 | 7.95-7.97-8.00 | 1.003 | 7.94 ok |
| FP8 C2 | 15.66-15.66-15.71 | 15.68-15.71-15.75 | 1.003 | 15.61 ok |
| FP8 C4 | 27.74-27.74-27.76 | 27.73-27.76-27.91 | 1.001 | 27.72 ok |

FP8 prefill missed its pre-registered bound by 0.04% (the ranges overlap). By the decision tree it was
re-run (job `q27-speed2`, prefill only, 3 more rounds, arm order flipped): old 1906.3-1911.9-1922.2, new
1907.8-1910.6-1911.3, 0.999x, bound 1890.4, ok. The change removes launches and was expected to be neutral;
no cell gained beyond range, none regressed.

## Outcome

Quality identical, every speed cell within bound: the new imports replaced the old in `spark`'s shared
store under the same stable IDs (`spark-b` holds neither artifact). The staged checkpoints were released.
Other artifacts still carrying BF16 norms are listed by [scan_norms.py](scan_norms.py) (a name screen of
each sealed `index.json`; the re-import's own diff is the authority):

| Artifact (ID prefix) | Model | Per-step norm converts |
| --- | --- | --- |
| `d1d8b9d5`, `0cf9d0bd`, `02f3dbc7`, `ccb6dc65` | Gemma 4 (several) | 361 / 278 / 271 / 271 |
| `04198a39` | Muse Glimmer 30B HF variant (not the NVFP4 `8d9bd2ca`, already fixed) | 209 |
| `7a8d3e67` | Qwen3.8-27B MLX 4-bit | 209 (+96 tiled) |
| `3b4e4a8a`, `951cb3a2`, `b1e4f095`, `75ad562e` (spark-b) | Llama 3.3 70B (NVFP4, AWQ, GPTQ, others) | 161 |
| `c6936380`, `40f14dee`, `b322f515` | Mistral Medium 3.5 | 145 |
| `1e75f4c7` | Qwen3-VL | 144 |
| `27d99644` | Qwen3.6-35B MLX | 131 (+60) |
| `c646a9c3` | Llama 4 Scout | 97 |
| `176167b2` | gpt-oss BF16 | 73 |
| `4c08e5f9`, `a9bce5c4` | Qwen-Image-2.1 | 65 |
| `37ecc9d8`, `cc8cd682` | Qwen2 | 49 |
| `3d39c092`, `ca723508`, `fcd26f3d` | Qwen3.8 Flash Next / Qwen4 exp | 36 (+73) |
| `44c84ca7`, `f005b603` | Clef joint head | 44 |
| `538d5b31` | small Qwen3.5 (24 layers) | 24 (+48) |
| `890f2e57` | DFlash2 drafter | 22 |
| `132ed6a0`, `1eb70d53` (EXL3, out of scope), `39375ccf` | Qwen3.8-27B EXL3 (two, out of scope) and a 12-shard HF import | 48 |

The counts are the screen's, not measured launches. None of these was
re-imported here.
