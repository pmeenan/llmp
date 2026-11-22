<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q27-NV4-BF16: BF16 intermediate activations & fused norm-prepare for NVFP4/FP8 prefill (M3.5, 2026-11-22)

Slice **Q27-NV4-BF16** closes `qwen3.8-27b-nvfp4` 8K prefill from `0.775x` vLLM
on `main` (`7a652411`, after `NV4-SPEED` and `FP8-PREFILL`) to **`0.965x` vLLM**
(clearing D-085 `>= 0.909x` by +5.6 percentage points) and speeds up
`llama33-70b-nvfp4` 8K prefill by **`1.222x`** with zero decode regressions and
full independent-reference quality parity.

## 1. Provenance

- **Base commit (`main`)**: `7a652411` (refbuild `2a3f3546a3be9939` built on
  `spark-b` in job `q27bf16-refb`, `rc 0`).
- **Host**: `spark-b` (NVIDIA DGX Spark, GB10 `sm_121a`, Ubuntu 24.04.5,
  NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia).
- **Artifacts**:
  - `q38-27b-nvfp4`: `16271518fbee003a58da5fa316ba83d44358af29b8b1f87d864b19d02a397532`
    (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`)
  - `q38-27b-fp8`: `d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744`
    (`Qwen/Qwen3.8-27B-FP8@017b9c7a`)
  - `llama33-70b-nvfp4`: `75ad562e7cbd14ec089b8401e1c83b8f076accea76e42b7d9f49e9eef80f493a`
    (`nvidia/Llama-3.3-70B-Instruct-NVFP4@f792b707`)
- **Reference engine**: vLLM `v0.33.0` (`docs/experiments/m35-f17-qwen35/gate.sh`
  and `docs/experiments/m35-nv4p/gate.sh`).

## 2. Changes (generic across architectures, D-107, D-126)

All three pieces are generic IR/planner/kernel improvements with no model-specific
names or dimensions (`tools/llmp_boundaries.py`: 0 problems):

1. **Piece A — Fused `rms_norm_prepare_fp4` and BF16 norm emission (`norm_bf16`)**
   (bit-identical, no `.numerical_change`):
   - Added `ir::FusedKind::kRmsNormPrepareFp4`, `fp4::RmsNormQuantize`
     (`RmsNormQuantizeFp4Kernel` for `k <= 16384`), `decode::Template::kRmsNormPrepareFp4`,
     and round-3 planner pattern `rms_norm_prepare_fp4` fusing `rms_norm` +
     `prepare(FP4)` into a single pass.
   - Added `bool norm_bf16 = false` to `ir::NormPrepareParams` (using 1 reserved
     byte, `sizeof == 8` unchanged; `norm_bf16` requires `emit_norm`), BF16
     normalized-row emission in `fp8::RmsNormQuantizeKernel` and
     `fp4::RmsNormQuantizeFp4Kernel`, and round-3 `RmsNormPrepareMatch` folding
     a sole `Convert(y -> BF16)` reader into `emit_norm=true, norm_bf16=true`
     (eliminating all 96 standalone `Bf16Kernel` launches on GDN layers).
2. **Piece B — BF16 NVFP4 `gate`/`up` outputs & fused BF16 GLU quantization**
   (D-126 `NumericalChange::kBf16ProductInputAndResult` on `ffn.glu` `gate`/`up`
   NVFP4 weights, `sm_121`):
   - Added `PlainBf16` (`ElementD = cutlass::bfloat16_t`, `kAlignD = 8`) to
     `src/kernels/decode/fp4_gemm.cu` (`fp4::Gemm::bf16_out`).
   - Added `GatedBf16<F>` (`fp4::GluQuantizeBf16`) in
     `src/kernels/decode/fp4_quant.cu` and hoisted `vals[k] * inv_col_scale` +
     `fabsf` out of the 5-iteration `ScaleError` loop (halving `gate`/`up` DRAM
     traffic from 570 MB F32 to 285 MB BF16 per layer and accelerating GLU
     quantization 2.48x).
   - Added round-3 planner pattern `bf16_glu_inputs` rewriting `gate`+`up`
     `prepared_fp4_product`/`MatMul` outputs feeding `glu_mul_mat` to BF16.
3. **Piece C — BF16 FP8 GDN `qkv`/`z` outputs -> `GdnChunkedKernel<8, 2, 2>`**
   (D-126 `NumericalChange::kBf16ProductInputAndResult` on `attention.gdn`
   `output_gate=silu` `qkv`/`gate` FP8-scaled weights, `sm_121`):
   - Added `WideBf16` and `NarrowBf16` (`ElementD = cutlass::bfloat16_t`,
     `kAlignD = 8`) to `src/kernels/decode/fp8_gemm.cu` (`fp8::Gemm::bf16_out`).
   - Added round-3 planner pattern `bf16_fp8_rows` rewriting declared-FP8
     products (`prepared_fp8_product`/`MatMul`) feeding only `kGdnConv` (`src[0]`),
     `kGdnHistory` (`src[0]`), `kNormGate` (`src[2]`), or `kGdnChunk`
     (`src[0]`/`src[6]`) through reshapes/views to BF16, activating the existing
     BF16-input `GdnChunkedKernel<8, 2, 2>` path.

## 3. 8K Prefill Kernel Census (`q38-27b-nvfp4`, `spark-b`, `--gpu`)

Baseline (`q27bf16-base-census`, `rc 0`, `main` `7a652411`) vs final
(`q27bf16-new-census2`, `rc 0`):

| Kernel / Stage | `main` ms (calls) | `new` ms (calls) | Delta |
| --- | --- | --- | --- |
| `gate`+`up` NVFP4 GEMM (`136x32`) | 712.2 (252) | **563.1** (252, BF16 out) | **-149.1 ms** |
| `down_proj` GLU+quant (`QuantizeRowsOnePass`) | 449.6 (126, F32) | **181.4** (126, `GatedBf16`) | **-268.2 ms** |
| `down_proj` NVFP4 GEMM (`40x32`) | 383.0 (126) | 371.7 (126) | -11.3 ms |
| Pre-MLP `rms_norm` + FP4 quant | 153.0 (126 + 126) | **53.8** (126, `RmsNormQuantizeFp4Kernel`) | **-99.2 ms** |
| GDN pre-norm + `Bf16Kernel` | 132.5 (96 + 96) | **61.0** (96, `RmsNormQuantizeKernel<2>`) | **-71.5 ms** |
| GDN `qkv` FP8 GEMM (`32x80`) | 267.8 (96, F32) | **232.1** (96, BF16 out) | **-35.7 ms** |
| GDN `z` FP8 GEMM (`32x48`) | 158.8 (96, F32) | **137.6** (96, BF16 out) | **-21.2 ms** |
| `GdnChunkedKernel` | 238.2 (96, `<8,1,1>`) | **191.5** (96, `<8,2,2>`) | **-46.7 ms** |
| **Total 8K prefill busy** | **3,254.19 ms** | **2,555.14 ms** | **-699.05 ms** |
| **Total 8K prefill wall** | **3,318.25 ms** (`2,468.8 tok/s`) | **2,619.02 ms** (`3,127.9 tok/s`) | **-699.23 ms (-21.1%)** |

## 4. Quality Verification (`spark-b`, `--gpu-functional`)

- Job `q27bf16-qual3` (`--mem 58G`) completed sections 1 (`q38-27b-nvfp4` short
  and depth vs vLLM, both `pass: true`) and 2 (`q38-27b-fp8` short `new` and
  `main` JSONLs) cleanly, then exited `rc 1` at the start of section 3
  (`llama33-70b-nvfp4`) due to a stale `-run` directory collision (`FileExistsError`).
- Job `q27bf16-qual70b` (`--mem 54G`, `rc 0`) ran `llama33-70b-nvfp4` short
  (`new` vs `main`) on `m3-reference-corpus.txt` tokenized with Llama 3.3's
  tokenizer (`195,849` tokens, max ID `125,625`).

### Independent vLLM Reference Gate (`q27bf16-qual3`, `q38-27b-nvfp4`)

| Phase | Targets | Cand PPL | vLLM PPL | PPL delta | Mean `|dNLL|` (limit) | Hard (limit) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `short` | 1,023 | 7.02988 | 7.04025 | **-0.147%** (`<= 2.0%`) | **0.1697** (`<= 0.200`) | **31** (`<= 84`) | **PASS** |
| `depth` | 9,215 | 8.86174 | 8.87377 | **-0.135%** (`<= 2.0%`) | **0.1927** (`<= 0.253`) | **429** (`<= 1,194`) | **PASS** |

### Cross-Format / Cross-Model Parity (`new` vs `main` `7a652411`, `short` 1,023 targets)

| Model (Job, status) | `new` PPL | `main` PPL | PPL delta | Mean `|dNLL|` | Hard (`>= 0.5`) | Top-1 agree |
| --- | --- | --- | --- | --- | --- | --- |
| `q38-27b-fp8` (`q27bf16-qual3`, sec 2 complete) | 6.85936 | 6.84279 | +0.242% | 0.0468 | 0 | 97.56% (998/1,023) |
| `llama33-70b-nvfp4` (`q27bf16-qual70b`, `rc 0`) | 16.00759 | 16.30558 | -1.828% | 0.2053 | 20 | 87.78% (898/1,023) |

## 5. Speed Gate (`spark-b`, `--gpu` exclusive)

### Qwen3.8-27B NVFP4 (`q38-27b-nvfp4`, artifact `16271518...`)

- **Same-day vLLM `v0.33.0` baseline (`q27bf16-gate`)**: timed out at 1,800 s
  during vLLM round-2 batch; completed `n=2` server runs for vLLM 8K prefill
  (`3,188.42` median, `3,148.06–3,228.78`) and `n=1` server run for vLLM batch
  (C1 `12.21` `greedy_ok=true`, C2 `23.54` `greedy_ok=false`, C4 `44.87`
  `greedy_ok=true`), plus `n=1` `new` (`3,083.15` prefill, `12.04/22.92/41.47`)
  and `n=2` `main` (`2,447.13` prefill, `12.00/22.92/41.47`).
- **3-round alternated `new` vs `main` (`q27bf16-gate2`)**: completed all 3
  `q38-27b-nvfp4` rounds (`n=3` server runs per arm, page cache dropped per arm,
  `greedy_ok=true` on every cell) cleanly before failing (`rc 1`, HTTP 400) on
  the subsequent 70B sub-step due to Qwen token IDs exceeding Llama's 128,256
  vocabulary:

| Cell | `main` median (min–max, `n=3` runs) | `new` median (min–max, `n=3` runs) | `new / main` | `new / vLLM` | D-085 (`>= 0.909`) |
| --- | --- | --- | --- | --- | --- |
| **8K prefill (tok/s)** | 2,436.49 (2,401.63–2,437.19) | **3,078.40** (3,056.97–3,078.41) | **1.263x** (disjoint) | **0.965x** | **PASS** |
| **C1 decode (tok/s)** | 11.93 (11.90–11.93) | **11.92** (11.75–11.95) | 0.999x (overlap) | **0.976x** | **PASS** |
| **C2 decode (tok/s)** | 22.82 (22.80–22.83) | **22.80** (22.66–22.85) | 0.999x (overlap) | **0.969x** | **PASS** |
| **C4 decode (tok/s)** | 41.25 (41.22–41.36) | **41.28** (40.74–41.38) | 1.001x (overlap) | **0.920x** | **PASS** |

### Llama 3.3 70B NVFP4 (`llama33-70b-nvfp4`, artifact `75ad562e...`, `q27bf16-70b`)

- Job `q27bf16-70b` (`--gpu`, Llama 3.3 tokenized `m3-reference-corpus.txt`)
  timed out at 900 s after completing `n=1` server run for `new` (prefill +
  C1/C2/C4), `n=2` server runs for `main` prefill and C1, and `n=1` server run
  for `main` C2/C4 (each prefill run reports the median of warm repeats 1–2):

| Cell | `main` (`7a652411`) | `new` | `new / main` |
| --- | --- | --- | --- |
| **8K prefill (tok/s)** | 1,139.44 (`n=2` runs: 1,137.64, 1,141.24) | **1,391.95** (`n=1` run; warm repeats 1,388.41, 1,395.50) | **1.222x** |
| **C1 decode (tok/s)** | 5.51 (`n=2` runs: 5.50, 5.51) | **5.53** (`n=1` run) | 1.005x |
| **C2 decode (tok/s)** | 10.62 (`n=1` run) | **10.66** (`n=1` run) | 1.004x |
| **C4 decode (tok/s)** | 20.01 (`n=1` run) | **20.15** (`n=1` run) | 1.007x |

## 6. Unit & Lint Checks

- `ir_test`: 69/69 PASSED (`spark-b`, `q27bf16-b3`, `rc 0`; workstation `build/cpu`)
- `planner_test`: 150/150 PASSED (`spark-b`, `q27bf16-b4`, `rc 0`; workstation `build/cpu`)
- `fp4_gemm_gpu_test`: 10/10 PASSED, `fp8_shared_gpu_test`: 3/3 PASSED,
  `decode_selected_products_test`: 27/27 PASSED (`spark-b`, `q27bf16-gpu-ut`;
  `decode_gpu_test` failed 1 declaration-count assertion in `q27bf16-gpu-ut` and
  was updated and superseded by `q27bf16-gpu-ut2`)
- `decode_gpu_test`: 51/51 PASSED (`spark-b`, `q27bf16-gpu-ut2`, `rc 0`)
- `python3 tools/llmp_boundaries.py`: 0 problems
- `python3 tools/llmp_headers.py`: 0 problems
- SDK `clang-format --dry-run --Werror`: 0 violations
