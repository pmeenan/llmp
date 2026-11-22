<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 GO-EXL3: Padded-Width EXL3 Products (`gpt-oss-120b-exl3`)

## Summary

- **Checkpoint:** `turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515` (4.02 bpw EXL3, `mul1` codebook; 62.5 GB; logical width/intermediate `2,880` padded to `2,944 = ceil(2880/128)*128` in EXL3 trellises and companion F16 biases).
- **Published artifact (`spark-b`):** `9395a08403fe34837c6775c9920989fdfa676ed28d5171cf24887c2621607f9f` (job `goexl3-import`, `rc 0`).
- **Quality gate vs ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`):** **PASS** on all 3 native prefill geometries (`c512`, `c8`, `c1`) against the governing `exl3-c512` reference and all cross-geometries (`exl3-c0`, `exl3-c8`), under pre-registered bounds (`bounds.json`, sha256 `766c0c78b3088d07b8c3a2e786fa1984b910cce9d5498ad4310f439d0b57d27c`).
- **Speed gate vs ExLlamaV3 v1.6.6 (D-085, `>= 0.909x`):** **OPEN** (`0.619x–0.751x` across 8K prefill and C1/C2/C4 decode). The gap is expected from the plan census: `exl3.device.moe.coop` / `exl3.device.moe.fused` do not yet support `swiglu_oai` + expert biases + padded widths, so `gpt-oss-120b-exl3` runs unfused `exl3.device.moe.matmul_id.f32_input` + `ggml.pad` + `ggml.cont` + `ggml.add_id` + `ggml.swiglu_oai` and captures 0 CUDA graphs at decode.

## Design (Generic, D-107)

1. **Import (`src/import/route.{h,cc}`, `src/import/indexed_parts.{h,cc}`, `src/import/parameter_folds.{h,cc}`, `src/import/normalize.cc`):**
   - Added `PartRoutePlan::TrimZeroTail(input_bytes, output_bytes)` which streams `[0, output_bytes)` unchanged and verifies every byte in `[output_bytes, input_bytes)` is zero (refusing non-zero tails with `Rule::kQuantization`).
   - Added `TrimPaddedExl3Parameters` for `exl3` containers: trims 128-aligned zero padding on `small_parameter` dense companion tensors (1D biases via `kCopy` and 2D expert biases via `kMatrices`) back to their component role's exact logical width before `ValidateSpec`. No artifact schema changes (`src/artifact/` untouched).
2. **Components (`src/components/step.cc`, `src/components/defs.h`, `src/components/attention.cc`, `src/components/moe.{h,cc}`, `src/components/ffn.cc`, `src/components/blocks.cc`):**
   - `CheckRole` accepts tiled trellis weights (`format::IsTrellisTiles`) whose stored `ne[0]` or `ne[1]` equals `Pad(logical, 128)` (while rejecting over-padding, under-sizing, and any padding on expert axis `d >= 2`).
   - Added generic `defs::PadTrellisInput`, `defs::SliceTrellisOutput`, `defs::Linear`, and `defs::LinearId` helpers: zero-pads inputs via `Op::kPad` when `K < K_pad` (sharing one pad across Q/K/V and across gate/up) and slices outputs via `View` + `Cont` when `N < N_pad` so padding never leaks downstream. Unpadded weights emit zero extra nodes.
3. **CUDA graph capturability (`src/kernels/ggml/capabilities.cc`):**
   - Marked `ggml.pad` (`ggml_cuda_op_pad`) as `capturable = true`.

## Quality Gate (4,092 Targets, `spark-b`)

Prompts: 4 documents x 1,024 tokens from `m3-reference-corpus.txt` tokenized by `gpt-oss-120b-exl3` (`ids.i32` sha256 `9c9cadab676a46bcced0ae82114080f9d747a744f41d36e251373872c3219d48`, `prompts.json` sha256 `469dac0cd0b0eaee118ff19d33f68df99345b578f4b0fd239b5a17a23446d6f6`).

### Pre-registered ExLlamaV3 Self-Variance (`goexl3-ref2` + `goexl3-ref3`)

- `exl3-c0.jsonl` (`1da9ab47...`), `exl3-c512.jsonl` (`fc558cea...`), `exl3-c8.jsonl` (`e4700cef...`).
- Worst ordered pair: `mean|dNLL| = 0.096721`, `hard = 41` (0.5-nat near-tie), `|PPL delta| = 2.3200%`.
- Pre-registered bounds (`bounds.json`, `766c0c78...`): `max_mean_abs_nll_diff = 0.121`, `max_hard_mismatches = 123`, `max_abs_ppl_delta_pct = 4.6401%`.

### Native vs ExLlamaV3 (`goexl3-native`)

| Candidate | Reference | PPL (cand vs ref) | PPL delta | mean \|dNLL\| | Hard (0.5 nat) | Top-1 agree | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `native-c512` (`e502a71d...`) | `exl3-c512` (governing) | 59.3359 vs 59.4933 | -0.2646% | 0.0983 | 41 | 0.9509 | **PASS** |
| `native-c8` (`17057f01...`) | `exl3-c512` (governing) | 58.8427 vs 59.4933 | -1.0935% | 0.0880 | 27 | 0.9533 | **PASS** |
| `native-c1` (`2c5e6d5c...`) | `exl3-c512` (governing) | 59.9559 vs 59.4933 | +0.7776% | 0.0906 | 43 | 0.9470 | **PASS** |
| `native-c512` | `exl3-c0` | 59.3359 vs 59.7724 | -0.7303% | 0.0885 | 40 | 0.9501 | **PASS** |
| `native-c8` | `exl3-c0` | 58.8427 vs 59.7724 | -1.5553% | 0.1003 | 43 | 0.9448 | **PASS** |
| `native-c1` | `exl3-c0` | 59.9559 vs 59.7724 | +0.3071% | 0.1011 | 40 | 0.9433 | **PASS** |
| `native-c512` | `exl3-c8` | 59.3359 vs 58.4171 | +1.5728% | 0.1002 | 45 | 0.9511 | **PASS** |
| `native-c8` | `exl3-c8` | 58.8427 vs 58.4171 | +0.7286% | 0.0974 | 38 | 0.9509 | **PASS** |
| `native-c1` | `exl3-c8` | 59.9559 vs 58.4171 | +2.6342% | 0.0989 | 47 | 0.9509 | **PASS** |

## Speed Comparison (Exclusive, `spark-b`)

Jobs: `goexl3-speed` (native `llmp-runtime`, page cache dropped before each server start, medians of 3 repeats after warmup) and `goexl3-exl3speed` (ExLlamaV3 v1.6.6 `exl3_speed_multi.py`, F16 K/V, medians of 3 repeats after warmup).

| Cell | Native `llmp-runtime` (median) | ExLlamaV3 v1.6.6 (median) | Ratio (native / EXL3) | D-085 (`>= 0.909`) |
| --- | ---: | ---: | ---: | --- |
| 8K prefill (C1) | 987.9 tok/s (8.29 s) | 1,498.2 tok/s (5.47 s) | 0.659x | OPEN |
| 8K decode (C1, 64 tok) | 39.43 tok/s | 54.28 tok/s | 0.726x | OPEN |
| 1K decode C1 (128 tok, `greedy_ok: true`) | 43.42 tok/s | 57.79 tok/s | 0.751x | OPEN |
| 1K decode C2 (128 tok, `greedy_ok: true`) | 53.58 tok/s | 77.42 tok/s | 0.692x | OPEN |
| 1K decode C4 (128 tok, `greedy_ok: true`) | 62.65 tok/s | 101.13 tok/s | 0.619x | OPEN |

Cold load time: native `llmp-runtime` ready in 3.6–4.0 s; cold model swap page-in 4.27–4.29 s for 62.52 GB (`14.57–14.65 GB/s`).
