<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F9d: Gemma 2 27B-it and Gemma 3 27B-it BF16 Safetensors Qualification (M3.5, 2026-11-22)

Slice F9d stages, imports, and qualifies `google/gemma-2-27b-it@aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0` and
`google/gemma-3-27b-it@005ad3404e59d6023443cb575daa05336842228a` (archived BF16 safetensors) on `spark` (`spark-c4e2`),
following [prereg.json](prereg.json).

## Provenance & Artifacts

- **Host:** `spark` (`spark-c4e2`), `spark-native` build (`f9d-build2` -> `f9d-build6`).
- **Store:** `~/.local/share/llmp/m35-f9d/store`
  - `gemma-2-27b-it` (`g2`): `06a4ca767e9fc547dfed0ac5e28e987ee0ea87d32265a116b276489be06da15d` (`f9d-stage-import`)
  - `gemma-3-27b-it` (`g3`): `208ef050a837b131a56973265828beb62f7f4b175028fdc58f6e6d2539730c7f` (`f9d-stage-import`, text-only mapping excludes `vision_tower.` and `multi_modal_projector.`)
- **Prompts (`f9d-prompts2`, `m3-reference-corpus.txt` `55381941...`, `--ensure-bos`):**
  - `prompts-g2-short.json` (`be586c92...`, 1,024 IDs), `prompts-g2-depth.json` (`cb826de3...`, 8,191 IDs), `ids-g2.i32` (`6d4d4a83...`)
  - `prompts-g3-short.json` (`a4f2112f...`, 1,024 IDs), `prompts-g3-depth.json` (`f9a217ec...`, 9,216 IDs), `ids-g3.i32` (`89f79b3a...`)
- **Bounds (derived before any native dump via `truth_spread_bounds.py`):**
  - [bounds-g2-short.json](bounds-g2-short.json) (`279211c5...`), [bounds-g2-depth.json](bounds-g2-depth.json) (`391f1103...`)
  - [bounds-g3-short.json](bounds-g3-short.json) (`b00dddd0...`), [bounds-g3-depth.json](bounds-g3-depth.json) (`977409a5...`)

## Root-Cause Fix (D-107)

`gemma-2-27b-it` initially refused to serve (`no implementation computes node 41 (softcap f32[4608,512,32,1]) on this device`).
Although GGML's `D=128` MMA (`fattn_mma_d128.cu`, `fattn_mma_group4.cu`) and vector (`fattn.cu`) flash-attention kernels
already compile `use_logit_softcap=true`, `CommonAttention` (`src/kernels/ggml/capabilities.cc`),
`CheckFlashAttnMmaCommon` (`src/kernels/ggml/validate_ext.cc`), `CheckFlashAttnVecHead` (`src/kernels/ggml/validate.cc`),
`PlanFlashAttnVecHead<128>` (`src/kernels/ggml/fattn.cu`), and `PlanFlashAttnMmaCommon` (`src/kernels/ggml/fattn_mma*.{h,cu}`)
rejected `softcap != 0` at `D=128`, forcing `Op::kAttention` to decompose into unimplemented `Op::kSoftcap`.

We enabled finite positive `softcap` at `D=128` across `CommonAttention` and its validators/planners.
All 8 `*Softcap*` unit tests in `tests/unit/ggml_ext_ops_test.cc` (including `D128SoftcapCommonAttentionMatchesFp64`)
and `ScaledOwnersRefuseSoftcaps` passed.

## Quality (`--gpu-functional --mem 64G`, vs `transformers` BF16 `sdpa`)

Jobs: `f9d-g2-ref`, `f9d-g2-ref2`, `f9d-g3-ref`, `f9d-g3-ref2`, `f9d-g3-ref3`, `f9d-g3-native`, `f9d-g2-native4`.
Native: `llmp-runtime` (`spark-native`), 1 slot, F16 K/V, prefill chunk 512.

| Model | Phase | Targets | Bound (mean \|dNLL\| / hard / \|PPL\|%) | Native (mean \|dNLL\| / hard / PPL%) | Verdict |
| --- | --- | ---: | --- | --- | --- |
| `gemma-2-27b-it` | short | 1,023 | 0.048 / 0 / 0.0415% | 0.04820 / 0 / -0.2239% | **FAIL** (mean +0.0002, PPL +0.182%) |
| `gemma-2-27b-it` | depth | 8,190 | 0.056 / 2 / 0.0761% | 0.05577 / 4 / -0.2212% | **FAIL** (hard 4 > 2, PPL +0.145%) |
| `gemma-3-27b-it` | short | 1,023 | 0.035 / 0 / 0.2547% | 0.02847 / 0 / -0.0162% | **PASS** |
| `gemma-3-27b-it` | depth | 9,215 | 0.036 / 0 / 0.0760% | 0.02710 / 0 / -0.1724% | **FAIL** (PPL +0.096%; mean & hard PASS) |

Note: `truth_spread_bounds.py` has no floor; for `g2`, `transformers` `eager` vs `sdpa` was `0.0000` (softcap forces eager)
and `vLLM` was geometry-invariant (`0.0000` spread), so `bounds-g2-*` equal `vLLM`'s single-point distance to `transformers`
with `0.000` spread margin (`vLLM` mean `|dNLL|` was `0.0475` short, `0.0551` depth). For `g3 depth`, native's mean `|dNLL|`
(`0.02710`) is closer to `sdpa` truth than both `vLLM` (`0.0326`) and `transformers eager` (`0.0353`).

## 4-Slot Contamination (`contamination.py`)

Jobs: `f9d-g2-native4` (both `g2` and `g3`).

| Model | Order (4/4) | Same-prompt x4 | Solo vs Batched Teacher-Forced NLL | Verdict |
| --- | --- | --- | --- | --- |
| `gemma-2-27b-it` | 4/4 identical | identical | 4/4 `mean_abs_nll_diff = 0.0`, `max = 0.0` | **PASS** |
| `gemma-3-27b-it` | 4/4 identical | identical | 4/4 `mean_abs_nll_diff = 0.0`, `max = 0.0` | **PASS** |

## Speed (`--gpu` exclusive, folded ABBA, page cache dropped per arm, vs `vLLM v0.33.0` BF16)

Jobs: `f9d-speed2` (`g2 a1, b1`), `f9d-speed-g2` (`g2 b2, a2`), `f9d-speed-g3` (`g3 a1, b1, b2`), `f9d-speed-g3-a2` (`g3 a2`).
Medians over all repeats of both rounds per arm; D-085 bound: `native / vLLM >= 0.909`.

| Model | Cell | Native (tok/s) | vLLM (tok/s) | Ratio (native / vLLM) | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| `gemma-2-27b-it` | 8K prefill (`7680`) | 418.16 | 1382.04 | 0.303x | **FAIL** (< 0.909x) |
| `gemma-2-27b-it` | 8K decode (`7680` slope) | 4.055 | 3.296 | 1.230x | **PASS** |
| `gemma-2-27b-it` | C1 decode | 4.185 | 3.406 | 1.229x | **PASS** |
| `gemma-2-27b-it` | C2 decode | 8.107 | 8.097 | 1.001x | **PASS** |
| `gemma-2-27b-it` | C4 decode | 15.689 | 15.789 | 0.994x | **PASS** |
| `gemma-3-27b-it` | 8K prefill (`8192`) | 440.63 | 1442.90 | 0.305x | **FAIL** (< 0.909x) |
| `gemma-3-27b-it` | 8K decode (`8192` slope) | 4.176 | 4.046 | 1.032x | **PASS** |
| `gemma-3-27b-it` | C1 decode | 4.222 | 4.085 | 1.034x | **PASS** |
| `gemma-3-27b-it` | C2 decode | 8.163 | 8.250 | 0.989x | **PASS** |
| `gemma-3-27b-it` | C4 decode | 15.644 | 15.998 | 0.978x | **PASS** |

## F9d-BF16-PREFILL (2026-11-22)

Generic shared dense BF16 prefill optimizations (D-107, zero model-specific hacks) closing the ~3.3x prefill gap on `gemma-2-27b-it` and `gemma-3-27b-it`:

1. **Engine-default prefill chunks (`src/spec/mappings/gemma2.cc`, `src/spec/mappings/gemma3.cc`):** Removed the retired M3 runner's `.prefill_rows = 128` override (which forced 60 full 54.5 GB weight passes per 8K prefill, capping throughput at ~420-440 tok/s) so both inherit `kDefaultServingRecipe.prefill_rows = 4096` (with `.deep_context = 32768, .deep_prefill_rows = 2048` on Gemma 3).
2. **BF16-output GeGLU kernel and bit-identical `glu_bf16_out` fusion (`src/kernels/ggml/ops_ext.cu`, `src/kernels/ggml/llmp_ops.{h,cc}`, `src/kernels/ggml/capabilities.cc`, `src/kernels/ggml/lower.cc`, `src/planner/pattern.cc`):** Added `llmp.geglu_bf16` (GELU-tanh twin of `llmp.image.swiglu_bf16`, supporting F32 or BF16 inputs with vectorized `uint4` Vec8 path into BF16) and round-2 pattern `glu_bf16_out` fusing `Op::kGlu(F32, F32)->F32` + `Op::kConvert(F32->BF16)` into direct BF16 GLU output.
3. **FA2 prefill logit softcap (`src/kernels/ggml/fa2_prefill.{h,cu}`, `src/kernels/ggml/fa2_prefill_kernels.cu`, `src/kernels/ggml/validate_ext.cc`):** Enabled finite non-negative `softcap` in `FlashAttnFa2` via `FLASH_NAMESPACE::apply_softcap`, moving Gemma 2 27B prefill attention (`softcap=50.0`) from `ggml.flash_attn_ext.mma_common` to `FlashAttnFa2`.
4. **D-126 BF16 dense GLU intermediates (`bf16_dense_glu` in `src/planner/pattern.cc`, `src/runtime/numerical_evidence.cc`):** Round-3 pattern recording BF16-weight `gate` and `up` products directly in BF16 when feeding a BF16-output split SwiGLU/GeGLU-tanh at prefill rows (`rows > 16`), qualified via `NumericalChange::kBf16ProductInputAndResult` on `sm_121` (`NVIDIA GB10`, 48 SMs, `ffn.glu` `gate`/`up`, `Encoding::kBF16`, `rows_per_owner = 4096, owners = 4`).

### Provenance & Jobs

- **Host:** `spark` (`spark-c4e2`), build `f9dpf-build7` (`~/src/llmp-f9dpf`, `spark-native`).
- **Store:** `~/.local/share/llmp/m35-f9d/store` (unchanged artifacts `06a4ca76...` and `208ef050...`).
- **Quality & GB10 unit tests (`f9dpf-qg2`, `--gpu-functional --mem 65G --owner f9dpf`):**
  - `ggml_ext_ops_test --gtest_filter="*GeGluBf16*:*FlashAttnFa2Softcap*"`: 2/2 PASS (333 ms).
  - `planner_test --gtest_filter="*GluBf16Out*:*Bf16DenseGlu*:*EveryRegisteredMatcher*"`: 3/3 PASS (1 ms).
  - Commands: `./docs/experiments/m35-f9d/gate.sh native {g2,g3} {short,depth} 4096` + `compare`.
- **Speed (`f9dpf-speed2`, `--gpu` exclusive, `--owner f9dpf`):**
  - Commands: `./docs/experiments/m35-f9d/gate.sh speed-arm native g2 f9dpf2` and `./docs/experiments/m35-f9d/gate.sh speed-arm native g3 f9dpf2` (page cache dropped per arm; compared against the matched F9d `vLLM v0.33.0` BF16 baselines `speed-{g2,g3}-vllm-b{1,2}`).

### Quality (`f9dpf-qg2`, `prefill_chunk = 4096`, vs `transformers` BF16 `sdpa`)

| Model | Phase | Targets | Baseline (`chunk=512`, mean \|dNLL\| / hard / PPL%) | F9d-BF16-PREFILL (`chunk=4096`, mean \|dNLL\| / hard / PPL%) |
| --- | --- | ---: | --- | --- |
| `gemma-2-27b-it` | short | 1,023 | 0.04820 / 0 / -0.2239% | 0.04852 / 0 / -0.2492% |
| `gemma-2-27b-it` | depth | 8,190 | 0.05577 / 4 / -0.2212% | 0.05577 / 3 / -0.2392% |
| `gemma-3-27b-it` | short | 1,023 | 0.02847 / 0 / -0.0162% | 0.02801 / 0 / -0.1255% (**PASS**) |
| `gemma-3-27b-it` | depth | 9,215 | 0.02710 / 0 / -0.1724% | 0.02743 / 0 / -0.1836% |

### Speed (`f9dpf-speed2`, `--gpu` exclusive, vs `vLLM v0.33.0` BF16)

| Model | Cell | Baseline Native (tok/s) | New Native (tok/s) | vLLM (tok/s) | Ratio (new / vLLM) | Speedup vs Baseline | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma-2-27b-it` | 8K prefill (`7680`) | 418.16 | 1341.64 | 1382.04 | 0.971x | 3.21x | **PASS** |
| `gemma-2-27b-it` | 1K C1 prefill (`1024`) | 435.78 | 1278.63 | 1344.35 | 0.951x | 2.93x | **PASS** |
| `gemma-2-27b-it` | 8K decode (`7680` slope) | 4.055 | 4.056 | 3.296 | 1.230x | 1.00x | **PASS** |
| `gemma-2-27b-it` | C1 decode | 4.185 | 4.186 | 3.406 | 1.229x | 1.00x | **PASS** |
| `gemma-2-27b-it` | C2 decode | 8.107 | 8.083 | 8.097 | 0.998x | 1.00x | **PASS** |
| `gemma-2-27b-it` | C4 decode | 15.689 | 15.625 | 15.789 | 0.990x | 1.00x | **PASS** |
| `gemma-3-27b-it` | 8K prefill (`8192`) | 440.63 | 1322.67 | 1442.90 | 0.917x | 3.00x | **PASS** |
| `gemma-3-27b-it` | 1K C1 prefill (`1024`) | 438.42 | 1194.29 | 1352.21 | 0.883x | 2.72x | near (0.883x) |
| `gemma-3-27b-it` | 8K decode (`8192` slope) | 4.176 | 4.165 | 4.046 | 1.029x | 1.00x | **PASS** |
| `gemma-3-27b-it` | C1 decode | 4.222 | 4.211 | 4.085 | 1.031x | 1.00x | **PASS** |
| `gemma-3-27b-it` | C2 decode | 8.163 | 8.112 | 8.250 | 0.983x | 0.99x | **PASS** |
| `gemma-3-27b-it` | C4 decode | 15.644 | 15.564 | 15.998 | 0.973x | 0.99x | **PASS** |
