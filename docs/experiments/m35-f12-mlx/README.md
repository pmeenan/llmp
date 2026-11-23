<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice F12-MLX-38: Qwen3.8-27B-MLX-4bit Qualification (`m35-f12-mlx`)

**Date:** 2026-11-23  
**Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121a`, 128 GiB unified memory)  
**Tree:** `main` at `83718397` (`NormFold`, including `Q35-MLX-PF2/PF3/PF4` and `Q27-NV4-BF16`)  
**Checkpoint:** `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f` (15 GiB, 3 safetensors shards, MLX affine 4-bit group size 64, BF16 scales + biases)  
**Published Artifact (`spark-b`):** `7a8d3e672130a1ed2dfeffc0074887c5c4d851b1671a5733e1afea373c5fb4d3` (in `~/.local/share/llmp/m35-f12-mlx/store`, 15.13 GB across 4 shards; text-only `qwen35` mapping; `vision_tower.` excluded)  
**Spec SHA-256:** `213c3bb89f0f21e349de3504315db1f6090d06eb0053b5746f5df31e16aa0fa1`  
**Index SHA-256:** `738e37de644b4b1530ea441f5b24bf9ffa74ca5d497e3937ad0bab4e549e3544`  
**Runtime Binary SHA-256 (`spark-native`):** `d7e536c73108f6a866a6af1c27f8e2ea21399fb749c791df1c3d9aa1b6f0710b`  
**Reference Comparator (pinned, not re-pinned):** `llmp-tensorfold:cb2ebf0-m35-reference` (`TensorFold cb2ebf0540f42604e2759b2ddef497861e928248`, `tensorfold==0.6.6`, `torch==2.13.0a0+9186a08b2c.nv26.07`)  
**BF16 Truth:** `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` (`llmp-hf-reference:20261103`, `sdpa` governing, `eager` variance)  
**Status:** **Quality gate + 4-slot contamination PASS; D-085 speed gate FAIL** (8K prefill `0.744x`, C1/C2/C4 decode `0.856x`/`0.847x`/`0.824x` of TensorFold). Not yet approved in `approvals.cc` pending dense MLX affine prefill (`K*N > 2^26`) and vector decode optimization. `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` (106 GiB) was deferred due to `spark-b` disk headroom (215 GiB free alongside other active slices).

---

## 1. Investigation of Prior F10a Failure Mode

In slice [F10a](../m35-f10a/README.md) (`f5849342`), `Qwen3.8-27B-MLX-4bit` was reported as missing both quality and speed. Inspecting the F17/F10a dumps showed there was **no MLX norm, dequantization, or lowering correctness defect**:
- Directly against TensorFold `cb2ebf05` on the exact same checkpoint, `llmp-runtime` already had **0 hard mismatches** across all 1,023 `short` and 9,215 `depth` targets, PPL delta `+0.058%` / `+0.030%`, and `mean |dNLL|` `0.0209` / `0.0250` — virtually identical to PyTorch BF16 `eager` vs `sdpa` attention variance (`0.0204` / `0.0248`).
- Against the BF16 truth (`sdpa`), `llmp-runtime` was actually **closer** than TensorFold on `mean |dNLL|` (`0.1942` vs `0.1952` short; `0.2331` vs `0.2341` depth).
- F10a's `truth_spread_bounds.py` failed it only because TensorFold is batch-invariant (zero cross-chunk spread across chunks 512/128/32), producing zero margin above TensorFold's single draw (not even adding BF16 truth's own eager-vs-sdpa variance).

---

## 2. Build & Import (`spark-b`)

- `f12-mlx-tfimg` (`--shared --mem 4G --owner f12-mlx`, rc 0): built pinned `llmp-tensorfold:cb2ebf0-m35-reference` (`0.6.6`, `cb2ebf05`) on `spark-b` atop the existing `nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699...` base image.
- `f12-mlx-build3` (`--shared --mem 36G --owner f12-mlx`, rc 0): built `llmp` and `llmp-runtime` (`spark-native`) and imported `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f` into `~/.local/share/llmp/m35-f12-mlx/store` → published stable artifact `7a8d3e672130a1ed2dfeffc0074887c5c4d851b1671a5733e1afea373c5fb4d3` (folds recorded: `norm.plus_one`, `gdn.value_heads_tiled`, `ssm.a_neg_exp`; `vision_tower.` excluded).
- Runtime setup (`r1-native`): `1.25 s`, 7,228 weight extents (15.13 GB read a load), `15.85 GiB` resident while active, `0` primitive fallbacks, `0` fast-path fallbacks, `12` CUDA graphs captured (`1,260` replayed, `0` refused).

---

## 3. Quality Gate & 4-Slot Contamination (`f12-mlx-qgate`, `--gpu-functional --mem 40G`, rc 0)

Bounds were pre-registered before any native dump in [prereg.json](prereg.json), [bounds-q38-27b-mlx-short-vs-tf.json](bounds-q38-27b-mlx-short-vs-tf.json), [bounds-q38-27b-mlx-depth-vs-tf.json](bounds-q38-27b-mlx-depth-vs-tf.json), [bounds-q38-27b-mlx-short-vs-truth.json](bounds-q38-27b-mlx-short-vs-truth.json), and [bounds-q38-27b-mlx-depth-vs-truth.json](bounds-q38-27b-mlx-depth-vs-truth.json), and executed via [qgate.sh](qgate.sh).

Native dump SHA-256s:
- `native-q38-27b-mlx-short.jsonl` (chunk 512): `3a9a94d5537f8b7b97213bfc85e9ee22d2c50ddc4f3d1af15bf8f9f7ce744eee`
- `native-q38-27b-mlx-short-c64.jsonl` (chunk 64): `32c4dd176bebe7763155f9e0c892e7b27927a9786f0a917f6dc3367008a52ad3`
- `native-q38-27b-mlx-depth.jsonl` (chunk 512): `c7e768bf1a7dd5f9c228c90a0ea1e112a0fbe8bc8f75c82ad86858ad8f22bddb`
- `native-q38-27b-mlx-depth-c64.jsonl` (chunk 64): `148265f3a88b8efac2611a48b063e1232c0f332ddd25c12c46ba04fff19fca67`

### 3.1 Same-Format Comparison vs TensorFold `cb2ebf05` (`near_tie = 0.5`)

| Phase & Chunk | Targets | Mean \|ΔNLL\| | Max \|ΔNLL\| | Hard Mismatches | PPL Δ (%) | Top-1 | Top-20 | Pre-Reg Bound (`mean/hard/PPL/top1/top20`) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `short` n512 | 1,023 | **0.02103** | 0.3073 | **0** | **+0.0595%** | **0.9824** | **0.9849** | `<=0.035 / <=3 / <=0.5% / >=0.96 / >=0.96` | **PASS** |
| `short` n64 | 1,023 | **0.02113** | 0.4086 | **0** | **+0.0721%** | **0.9834** | **0.9852** | `<=0.035 / <=3 / <=0.5% / >=0.96 / >=0.96` | **PASS** |
| `depth` n512 | 9,215 | **0.02488** | 0.5091 | **0** | **+0.0289%** | **0.9776** | **0.9830** | `<=0.035 / <=10 / <=0.5% / >=0.96 / >=0.96` | **PASS** |
| `depth` n64 | 9,215 | **0.02497** | 0.4311 | **0** | **+0.0440%** | **0.9789** | **0.9828** | `<=0.035 / <=10 / <=0.5% / >=0.96 / >=0.96` | **PASS** |

### 3.2 BF16 Truth Comparison (`Qwen/Qwen3.8-27B@37561816` `sdpa`)

| Phase & Chunk | Targets | Mean \|ΔNLL\| | Hard Mismatches | PPL Δ (%) | TensorFold vs Truth | Pre-Reg Truth+Var Bound | Verdict |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `short` n512 | 1,023 | **0.19422** | 32 | +3.4948% | `0.1952 / 26 / +3.433%` | `<=0.216 / <=35 / <=3.516%` | **PASS** |
| `short` n64 | 1,023 | **0.19406** | 31 | +3.5078% | `0.1952 / 26 / +3.433%` | `<=0.216 / <=35 / <=3.516%` | **PASS** |
| `depth` n512 | 9,215 | **0.23318** | 515 | +4.1900% | `0.2341 / 494 / +4.160%` | `<=0.259 / <=540 / <=4.260%` | **PASS** |
| `depth` n64 | 9,215 | **0.23310** | 509 | +4.2057% | `0.2341 / 494 / +4.160%` | `<=0.259 / <=540 / <=4.260%` | **PASS** |

*(Note: under F10a's original unmargined truth-spread bounds `0.196/26/3.4332` and `0.235/494/4.1599`, `mean |dNLL|` passes while hard/PPL sit slightly above TensorFold's zero-spread draw, unchanged from F10a.)*

### 3.3 Native Self-Variance & 4-Slot Contamination

- **Native chunk-64 vs chunk-512:**
  - `short`: `mean |dNLL| = 0.00474`, `0` hard mismatches, `PPL = +0.0126%`, `top1 = 0.9971`
  - `depth`: `mean |dNLL| = 0.00582`, `0` hard mismatches, `PPL = +0.0151%`, `top1 = 0.9967`
- **4-slot contamination (`slots=4, context=2048`, 4 distinct 256-token prompts solo vs concurrent 4-slot wave):**
  - `max_abs_nll_diff_per_slot = [0.0, 0.0, 0.0, 0.0]` → **`max_abs_nll_diff = 0.0` (PASS)**.

---

## 4. Matched D-085 Speed Gate (`f12-mlx-speed2`, `--gpu --owner f12-mlx`)

Ran 3 alternated rounds (`native` vs `TensorFold cb2ebf05`, page cache dropped per arm, `context=40960`, `slots=4`, `kv_cache_encoding="f16"` vs TensorFold `--context 40960 --no-drafts --prompt-cache-gib 0 --parallel 4`) in one folded `--gpu` job on `spark-b` via [speed_gate.sh](speed_gate.sh). All 9 native C1/C2/C4 cells passed `greedy_ok: true`.

| Cell (median [min–max]) | `llmp-runtime` (`7a8d3e67…`) | TensorFold `cb2ebf05` | Ratio (`nat / ref`) | D-085 (`>= 0.909`) |
| --- | ---: | ---: | ---: | :---: |
| 8K prefill (tok/s, n=9) | **1,086.33** [1,082.70–1,089.72] | 1,459.19 [1,449.48–1,471.87] | **0.744x** | **FAIL** |
| 8K decode (tok/s, n=9) | **12.97** [12.83–13.02] | 36.10* [32.63–36.46] | n/a* | invalid* |
| 8K gen wall (128 tok, s, n=9) | 17.32 s [17.30–17.45] | 9.14 s* [9.13–9.47] | — | — |
| 1K C1 decode (tok/s, n=3) | **13.37** [13.27–13.37] | 15.62 [15.59–15.63] | **0.856x** | **FAIL** |
| 1K C2 decode (tok/s, n=3) | **24.67** [24.67–24.71] | 29.12 [29.08–29.19] | **0.847x** | **FAIL** |
| 1K C4 decode (tok/s, n=3) | **45.65** [45.25–45.67] | 55.40 [50.83–55.71] | **0.824x** | **FAIL** |
| 1K C1 wall (s, n=3) | 10.54 s [10.54–10.63] | 8.89 s [8.88–8.91] | 0.843x (ref/nat) | — |
| 1K C2 wall (s, n=3) | 12.40 s [12.40–12.41] | 9.61 s [9.59–9.63] | 0.775x (ref/nat) | — |
| 1K C4 wall (s, n=3) | 15.25 s [15.24–15.38] | 10.88 s [10.81–11.71] | 0.714x (ref/nat) | — |

*\*As noted in F10a, TensorFold's 8K decode cell (`36.10 tok/s`) is invalid: its second request reuses the first request's 8K prefill despite `--prompt-cache-gib 0` (its own 1K C1 decode rate is `15.62 tok/s`).*

### Diagnosis of Remaining Speed Gaps (Open Follow-Up)

1. **8K prefill (`1,086` vs `1,459` tok/s, `0.744x`):** `Q35-MLX-PF4` lifted 8K prefill from `1,029` to `1,086 tok/s` (+5.6%), but in `src/kernels/decode/products.cc` (`kAffineDensePipeMaxWeightsAtLargeM = 1ULL << 26`), `Qwen3.8-27B`'s 64 dense MLP projections (`K=5120, N=17408` and `K=17408, N=5120`, `89.1M > 67.1M` weights) fall back to `DequantRowsKernel + cuBLAS` at `rows >= 2048` (writing and re-reading 178 MB BF16 weights per projection), and `bf16_dense_glu` currently matches only `kBF16` weights rather than `kAffine` weights.
2. **C1/C2/C4 decode (`0.856x / 0.847x / 0.824x`):** `AffineVectorKernel` trails TensorFold's dense 4-bit GEMV by 14–18% on `Qwen3.8-27B`'s shapes (`K=5120, N=17408` / `K=17408, N=5120`), whereas EXL3 4.0 on the same 27B architecture reaches `15.33 / 28.88 / 54.14 tok/s`. Next step: per-kernel decode census against TensorFold on `Qwen3.8-27B-MLX-4bit` and closing the `AffineVectorKernel` bandwidth / occupancy gap and dense `AffineDensePipeKernel` MLP crossover.

---

## 5. `spark-b` Jobs Executed (`--owner f12-mlx`)

- `f12-mlx-tfimg` (`--shared --mem 4G`, rc 0): built pinned `llmp-tensorfold:cb2ebf0-m35-reference` (`0.6.6`).
- `f12-mlx-build3` (`--shared --mem 36G`, rc 0): built `llmp` + `llmp-runtime` (`spark-native`) and imported `7a8d3e672130a1ed2dfeffc0074887c5c4d851b1671a5733e1afea373c5fb4d3`.
- `f12-mlx-qgate` (`--gpu-functional --mem 40G`, rc 0): short + depth (chunk 512 & 64) Q-gate vs TensorFold `cb2ebf05` and BF16 truth + 4-slot contamination (`0.0` drift).
- `f12-mlx-speed2` (`--gpu`, all 3 alternated rounds completed; trailing `summarize.py` invocation lacked `key` arg, fixed in `speed_gate.sh` and summarized from the saved JSONs).
