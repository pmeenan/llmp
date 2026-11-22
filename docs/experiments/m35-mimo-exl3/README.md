<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 MiMo-EXL3: `MiMo-V2.6-Flash-RL-exl3` Import, Quality Gate & Speed Gate

## Summary

- **Checkpoint:** `benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5` (309B total / 15B active MoE, 48 layers: 9 GA + 39 SWA-128 with sinks, layer 0 dense + 47 MoE layers of 256 experts top-8 sigmoid/noaux_tc; 2.27 bpw EXL3 `mul1` codebook with mixed 2.0/2.5/3.0/4.0/6.0 bpw; 85.28 GiB).
- **Published artifact (`spark`):** `24ee7041f575e0625118c39a40e9bd58a35746974209add1ade316474dda79a5` (job `mimo-reimport`, `rc 0`).
- **Runtime binary (`spark`):** `llmp-runtime` sha256 `a42abaed3efadf98bf27559affed4f1191679bd84786eb89bdd117789688c1ae`.
- **Quality gate vs ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`, jobs `mimo-exl3-ref`, `mimo-exl3-ref3`, `mimo-qgate3`):** **PASS** on all 15 comparisons — `short` (1,023 targets, 9/9 PASS across `native-c512`/`c8`/`c1` vs `exl3-c512`/`c0`/`c8`) and `depth` (9,215 targets, 6/6 PASS across `native-c512`/`c8` vs `exl3-c512`/`c0`/`c8`) — under pre-registered `bounds-short.json` (`58249655…`) and `bounds-depth.json` (`3debf8c0…`). (`mimo-exl3-ref` produced `short c0`/`c512` before its 1800 s timeout and `mimo-exl3-ref3` completed the remaining 4 reference dumps in a single model load; `mimo-qgate3` exited `rc 1` on a final shell print one-liner after all 15 comparisons and the 4-slot contamination run completed and passed.)
- **4-slot contamination check (`mimo-qgate3`, `bench.py batch --cells 1,2,4 --prompt 1024 --gen 128`):** **PASS** — `greedy_ok: true` at C1, C2, and C4 against solo top-2 logprobs (`6` CUDA graphs captured, `877` replays, `0` refused; `0` primitive/fast fallbacks).
- **Speed gate vs ExLlamaV3 v1.6.6 (D-085 `>= 0.909x`, exclusive `--gpu` job `mimo-speed` on `spark`):** **PARTIAL / OPEN on decode** — 8K prefill (`0.976x`), 1K prefill (`1.229x`), and 1K C1/C2 whole-run wall (`0.945x–0.949x` / `0.921x`) **PASS**, while 8K C1 decode (`22.92` vs `30.19 tok/s`, `0.759x`) and 1K C4 (`45.21` vs `58.82 tok/s`, `0.769x` decode / `0.906x` wall) remain **OPEN** for a follow-up decode optimization slice.

## Generic Fixes Landed (D-107 / D-109)

1. **Canonical JSON ordering for format parameters (`src/artifact/format_json.cc`):**
   - `AppendFormatJson` emitted `"bits"` after `"block_cols"`/`"block_rows"` and `"half_bit"` after `"k_bits"`, violating canonical alphabetical key order in `index.json` whenever half-bit EXL3 rates (e.g. 2.5 bpw) were imported. Fixed both positions so `Artifact::Open` structural verification passes on half-bit EXL3 artifacts.
2. **Importer structural-verification error detail (`src/import/writer.cc`):**
   - Surfaced `opened.error().ToString()` via `ErrorDetail` when `Artifact::Open` fails after writing an artifact.
3. **Layer-index parameter gate (`src/spec/mapping.h`, `src/spec/mapping.cc`):**
   - Added optional `ParamRule::when_layer` (lowered into `ExprKind::kEqual(kIndex("layer"), literal)` and validated to `Site::kLayer` slots only in `ValidateMapping`).
4. **MiMo-V2 mapping & EXL3 trellis dialect (`src/spec/mappings/frontier.cc`):**
   - Removed duplicate `rope_partial_factor = 0.334` alongside `rope_dims = 64`: MiMo-V2 uses standard partial RoPE (`int(192 * 0.334) = 64` rotated dims with denominator `64`), whereas `attention.dense`'s `rope_partial_factor` is Gemma-4 proportional RoPE and previously double-scaled `rotated_dims` to `20`.
   - Added `Mimo2Dialect` for `exl3` matching `exllamav3/architecture/mimo_v2.py`: `attention.value_scale = 1.0` (`attention_value_scale = 0.707` is folded into `o_proj`'s trellis weights during quantization) and `moe.route_scale = 128.0` at `when_layer = 47` (`interm_div = 128.0` pre-scales layer 47's expert `up_proj` weights by `1/128` to avoid FP16 overflow).

## Verification

### Unit Tests (`spark`, job `mimo-utest`, `rc 0`)

- Command: `mise run test -- spark-native -- -R "(SpecTest|MappingTest|ArtifactV1Test|ImportWriter|ImportNormalize)" --no-tests=error --output-on-failure`
- Result: **208/208 passed** (206 `unit` + 2 `unit;models`, 0 skipped), including:
  - `unit.ArtifactV1Test.FormatsRoundTripThroughTheirJson` (new half-bit EXL3 `k_bits=2, half_bit=true, codebook=mul1` canonical round-trip).
  - `unit.SpecTest.Mimo2Exl3DialectOverridesAndWhenLayerValidation` (new test covering `ValidateMapping(Mimo2Mapping())`, EXL3 vs safetensors `value_scale`/`route_scale`, and `when_layer` off-layer refusal).
  - `unit.SpecTest.Mimo2RealCheckpointArchiveWhenPresent` (real archived MiMo-V2.6-Flash-RL-exl3 checkpoint verifying `value_scale=1.0`, `rope_dims=64`, no `rope_partial_factor`, `route_scale=1.0` on layer 1, `route_scale=128.0` on layer 47).
- Local lint: `python3 tools/llmp_headers.py` (clean), `python3 tools/llmp_boundaries.py` (`924 files, 0 problem(s)`), `git diff --check` (clean).

### Plan Census (`spark`, `mimo-qgate3`, `run-short-c512` & `run-contam`)

- `max_primitive_fallbacks: 0`, `max_available_fast_fallbacks: 0`, `max_missing_numerical_qualifications: 0`.
- Prefill (`short c512`): `exl3.device.moe.fused` (188), `llmp.moe.sigmoid_route` (188), `ggml.flash_attn_ext.mma_common` (192), `exl3.device.linear.gemm.row_tiles` (696), `exl3.device.linear.reconstruct_fused` (72), `exl3.device.linear.reconstruct` (16).
- Decode (`speed-native-8k` & `speed-native-batch`): CUDA graphs captured with `0` refused (`1` graph / `187` replays on 8K C1; `6` graphs / `877` replays on 1K C1/C2/C4). Cold swap page-in: `6.07–6.41 s` for `89.64 GB` (`~14.0–14.8 GB/s`).

### Quality Gate (`spark`, jobs `mimo-exl3-ref`, `mimo-exl3-ref3`, `mimo-qgate3`)

Prompts tokenized once from `m3-reference-corpus.txt` by `MiMo-V2.6-Flash-RL-exl3`'s tokenizer (`ids.i32` `aadfed8b…`, `prompts-short.json` `6f382715…`, `prompts-depth.json` `0cb4b59a…`). Pre-registration: `prereg.json` (`88246a49…`).

#### Short Phase (1,023 Targets)

Pre-registered ExLlamaV3 self-variance (`exl3-short-c0` `681781b6…`, `c512` `6ee898be…`, `c8` `c9ebb62e…`): worst pair `mean|dNLL| = 0.117199`, `hard = 17`, `|PPL delta| = 1.9927%`. Bounds (`bounds-short.json`, `58249655…`): `max_hard_mismatches = 51`, `max_mean_abs_nll_diff = 0.147`, `max_abs_ppl_delta_pct = 3.9854%`.

| Candidate (sha256) | Reference | PPL (cand vs ref) | PPL delta | mean \|dNLL\| | Hard (0.5 nat) | Near-tie | Top-1 agree | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `native-c512` (`dc59a6c8…`) | `exl3-c512` (governing) | 7.4438 vs 7.3815 | +0.8433% | 0.10657 | 9 | 59 | 0.9335 | **PASS** |
| `native-c512` | `exl3-c0` | 7.4438 vs 7.5286 | -1.1270% | 0.11061 | 9 | 48 | 0.9443 | **PASS** |
| `native-c512` | `exl3-c8` | 7.4438 vs 7.4410 | +0.0370% | 0.11875 | 13 | 44 | 0.9443 | **PASS** |
| `native-c8` (`4a44f0d8…`) | `exl3-c512` (governing) | 7.4233 vs 7.3815 | +0.5658% | 0.10696 | 7 | 42 | 0.9521 | **PASS** |
| `native-c8` | `exl3-c0` | 7.4233 vs 7.5286 | -1.3991% | 0.11138 | 12 | 49 | 0.9404 | **PASS** |
| `native-c8` | `exl3-c8` | 7.4233 vs 7.4410 | -0.2383% | 0.10589 | 9 | 43 | 0.9492 | **PASS** |
| `native-c1` (`be5c5a51…`) | `exl3-c512` (governing) | 7.4389 vs 7.3815 | +0.7775% | 0.11446 | 14 | 51 | 0.9365 | **PASS** |
| `native-c1` | `exl3-c0` | 7.4389 vs 7.5286 | -1.1915% | 0.12119 | 18 | 39 | 0.9443 | **PASS** |
| `native-c1` | `exl3-c8` | 7.4389 vs 7.4410 | -0.0283% | 0.10053 | 11 | 50 | 0.9404 | **PASS** |

#### Depth Phase (9,215 Targets)

Pre-registered ExLlamaV3 self-variance (`exl3-depth-c0` `8e29908a…`, `c512` `fbc26b75…`, `c8` `e7cc7003…`): worst pair `mean|dNLL| = 0.128929`, `hard = 132`, `|PPL delta| = 0.3370%`. Bounds (`bounds-depth.json`, `3debf8c0…`): `max_hard_mismatches = 396`, `max_mean_abs_nll_diff = 0.162`, `max_abs_ppl_delta_pct = 2.0000%`.

| Candidate (sha256) | Reference | PPL (cand vs ref) | PPL delta | mean \|dNLL\| | Hard (0.5 nat) | Near-tie | Top-1 agree | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `native-c512` (`eb43151b…`) | `exl3-c512` (governing) | 9.6982 vs 9.6847 | +0.1397% | 0.11889 | 98 | 529 | 0.9320 | **PASS** |
| `native-c512` | `exl3-c0` | 9.6982 vs 9.7154 | -0.1775% | 0.11710 | 99 | 532 | 0.9315 | **PASS** |
| `native-c512` | `exl3-c8` | 9.6982 vs 9.6828 | +0.1589% | 0.12884 | 123 | 533 | 0.9288 | **PASS** |
| `native-c8` (`dabf26c9…`) | `exl3-c512` (governing) | 9.6739 vs 9.6847 | -0.1113% | 0.12583 | 125 | 521 | 0.9299 | **PASS** |
| `native-c8` | `exl3-c0` | 9.6739 vs 9.7154 | -0.4276% | 0.12519 | 101 | 524 | 0.9322 | **PASS** |
| `native-c8` | `exl3-c8` | 9.6739 vs 9.6828 | -0.0921% | 0.11830 | 96 | 497 | 0.9356 | **PASS** |

### Exclusive Speed Gate vs ExLlamaV3 v1.6.6 (`spark`, `--gpu` job `mimo-speed`)

Page cache dropped before each server start; medians of 3 repeats after warmup (`batch` C1/C2/C4 checks `greedy_ok: true` with `logprobs=True`).

| Cell | Native `llmp-runtime` | ExLlamaV3 v1.6.6 | Ratio (native / EXL3) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | --- |
| 8K prefill (C1) | **869.3 tok/s** (9.42 s) | 890.8 tok/s (9.20 s) | **0.976x** | **PASS** |
| 8K decode (C1, 64 tok) | 22.92 tok/s | 30.19 tok/s | 0.759x | **OPEN** |
| 1K prefill (C1) | **743.5 tok/s** | 604.9 tok/s | **1.229x** | **PASS** |
| 1K decode C1 (`speed`, matched) | 26.81 tok/s (wall **6.106 s**) | 30.99 tok/s (wall 5.793 s) | 0.865x decode / **0.949x** wall | **PASS** (wall) |
| 1K decode C1 (`batch`, `greedy_ok: true`) | 26.91 tok/s (wall **6.131 s**) | 30.99 tok/s (wall 5.793 s) | 0.868x decode / **0.945x** wall | **PASS** (wall) |
| 1K decode C2 (128 tok, `greedy_ok: true`) | 34.38 tok/s (wall **10.151 s**) | 42.73 tok/s (wall 9.345 s) | 0.805x decode / **0.921x** wall | **PASS** (wall) |
| 1K decode C4 (128 tok, `greedy_ok: true`) | 45.21 tok/s (wall 16.771 s) | 58.82 tok/s (wall 15.202 s) | 0.769x decode / 0.906x wall | **OPEN** |

**Diagnosis of the remaining decode gap:** ExLlamaV3's decode latency barely changes from 1K (`30.99 tok/s`, 32.3 ms/tok) to 8K (`30.19 tok/s`, 33.1 ms/tok, +0.8 ms/tok), while native slows from `26.81 tok/s` (37.3 ms/tok) to `22.92 tok/s` (43.6 ms/tok, +6.3 ms/tok). The +6.3 ms/tok depth slope on the 9 global-attention layers (`D_K=192, D_V=128`, GQA 64/4=16) and the ~5 ms/tok base decode gap (47 MoE layers of 256 experts top-8 at 2.0/2.5 bpw + `padded_v` `ggml.cont` across 48 layers) are the clear targets for a follow-up `MIMO-EXL3-SPEED` slice.
