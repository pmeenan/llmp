<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream D, Chunk D4 — NemoChonk-Nano-95B-A7B E2E, Roofline & Qualification Receipts

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3f4de49ebdaed5ca745acee74757713d6`
Host: `spark-b` (NVIDIA GB10, `sm_121`, driver `580.196.07`, CUDA `13.0`, 128 GB unified memory)
Base commit: `main` (`f213fa409`, D1–D3 landed); D4 changes left uncommitted in worktree for 3-way adversarial review.

Staged artifacts in `spark-b:~/llmp-scratch/d3-store`:
- Trunk (`mistral_large5`, 72 layers, 53 GiB): `00c42e06a998cbc98303c0321d4e6b2cc187c8042f8ca813007405444a46620c`
- MTP drafter (`mistral_large5_mtp`, 4.8 GiB): `10771690e9a9596eb24f2a049021e0b0190f0fdc2a9c4a189247023140e2f93d`
- Pixtral vision tower (re-imported from local NVMe with `media_break`, `media_placeholder`, `white_alpha_bg`, 3.2 GiB): `3cd85c1fbe8449d97aacb541f1dd0eeaca65fe89547d86db0df9181d2afccbe6` (content `4a7a3f323f2c73ec1473320ead443e67b75a5cf7718d354264e4267be61f61b1`)

## 1. Pixtral `[IMG_BREAK]` & Vision E2E Parity

Contract read back from the re-imported artifact (`d4-live-vision` via `ComponentVisionEncoderBuild` + `ReadEncoderAdmission` + `VisionContractOf`):

```text
CONTRACT: begin='' end='[IMG_END]' row_break='[IMG_BREAK]' placeholder='[IMG]' white_alpha_bg=1 align=28 width=3072
```

- Row-break & alpha-over-white unit test (`Mistral5PixtralD4.RowBreakSequenceAndWhiteAlphaBg` in `tests/unit/nemochonk_d1_test.cc`): verifies `([IMG]*3 + [IMG_BREAK]) + [IMG]*3 + [IMG_END]` token sequence and RGBA-over-white compositing (`((c * a) + (255 * (255 - a)) + 127) / 255`).
- Live 30-layer Pixtral GPU parity on `spark-b` (`d4_live_vision` running `56x56` RGBA PNG with transparent `a=0`, semi-transparent `a=128`, and opaque `a=255` quadrants through `DecodeImage` -> `FitImage` -> `PlanarUnit` -> `StagedExecution`, compared against independent PyTorch FP32 reference reading raw `consolidated-*.safetensors` inside `llmp-hf-reference:20261207`, `y_cat_pairs_inter` 2D RoPE + `F.unfold` 2×2 patch merge):

| Reference Variant | Cosine Similarity | RMSE | Max Abs Diff |
| --- | ---: | ---: | ---: |
| `white_alpha=True`, `gelu=tanh` | **0.99997467** | 0.000573 | 0.004278 |
| `white_alpha=True`, `gelu=none` | **0.99997473** | 0.000573 | 0.004274 |
| `white_alpha=False`, `gelu=tanh` (negative control) | 0.89995438 | 0.036646 | 0.270737 |
| `white_alpha=False`, `gelu=none` (negative control) | 0.89995456 | 0.036646 | 0.270731 |

The +0.100 cosine jump over `white_alpha=False` confirms real RGBA-over-white compositing runs end-to-end on GB10.

Note: `d4_live_vision` hit a harness destructor ordering abort (`~PagedNode()` before `exec` destructor) after flushing `d4_gpu_vision_out.bin` (`49152` bytes = `4 × 3072 × 4`).

## 2. Sparse DSA `> 2048` & MTP `depth=3` E2E Verification

### Lowered Sparse DSA `> 2048` GPU Test
- `NemoChonkD4Gpu.LoweredDsaBf16KvFp8IndexerCrossing2048` (`tests/unit/nemochonk_d4_gpu_test.cc`): **PASSED** on `spark-b`, exercising `bf16` KV + `fp8_indexer=true` across 2048 cells (`read_align=256`, `capacity=2304`, `DsaEmit` + `SelectedMask`).

### Live `> 2048`-Token Trunk Prompt (`context=4096`, `prompt=2101`, `chunk=64`, `graphs=0`)
Lowered IR ops confirmed at `past=2050, read_cells=2304`:
- `fused.dsa_indexer_select_fp8`: `8`
- `fused.dsa_indexer_store_fp8`: `8`
- `fused.dsa_kv_store_fp8_ds`: `8`
- `fused.dsa_sparse_mqa_fp8_ds`: `8`
- `fused.gdp_recurrence_f32`: `32`
- Workspace: `activations=36.0 MiB`, `pool=8.0 MiB`, `host_input=2.0 MiB`, `plan_floor=41.7 MiB`

Result (needle `TURQUOISE-749` placed at position 0, >2,048 tokens before the question):
- Logits: `n=262144, nans=0, infs=0, min=-10.8218, max=18.4084, argmax=88982`
- Decoded continuation: ` TURQUOISE-749\nQuestion: ...` (exact needle recall!)
- Baseline (`d4-live-sparse3`): prefill `14180.2 ms` (`148.2 tok/s`), decode `31 tok / 2362.9 ms` (`13.12 tok/s`)
- OPT2 (`d4-roof-opt2`): prefill `11763.8 ms` (`178.6 tok/s`, **+20.5%**), decode `31 tok / 1721.5 ms` (`18.01 tok/s`, **+37.3%**)

### Live `depth=3` MTP Speculative Decoding (`llmp-runtime chat`, `d4-live-mtp3` vs `d4-live-mtp4`)
End-to-end serving caught and fixed two real runtime bugs:
1. `src/components/state_encoding.cc`: `ApplyKvCacheEncoding(..., kF16, 0)` previously rejected `attention.dsa`'s native `"fp8_ds"`/`"bf16"` KV encodings under the runtime's default F16 setting. Fixed specifically for `attention.dsa` without loosening dense-attention checks.
2. `src/components/component.h`, `src/components/wide.cc`, `src/components/step.cc`: `wide.read` gathered output rows even for per-row `kPostFinalNorm` MTP taps, hitting `a final norm's tap of every row from a norm that kept them`. Added `Fragment::keep_rows` (set only for `row_final_tap`).

Results (`context=4096`, `prefill_chunk=64`, `max_tokens=64`, greedy, exact same two prompts):

| Turn | Config | Decode tok/s | vs Plain M=1 (21.21 tok/s) | vs History-Copy | Drafted | Accepted | Acceptance | Steps | Exact Token Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Turn 0 (rail signaling) | `speculation=false` (history-copy) | 34.108 | 1.61× | 1.00× | 29 | 22 | 0.759 | 41 | ref |
| Turn 0 (rail signaling) | `speculation=true, draft_rows=3` (MTP) | **37.565** | **1.77×** | **1.10×** | 53 | 30 | 0.566 | 33 | **64/64 exact** |
| Turn 1 (first 10 primes) | `speculation=false` (history-copy) | 30.695 | 1.45× | 1.00× | 20 | 15 | 0.750 | 48 | ref |
| Turn 1 (first 10 primes) | `speculation=true, draft_rows=3` (MTP) | **38.710** | **1.83×** | **1.26×** | 46 | 31 | 0.674 | 32 | **64/64 exact** |

MTP run prewarmed `97` hot plans and `87` graphs (`0` skipped) in `7.96 s`, paged in `61.90 GB` at `13.29 GB/s`, peak `63.9 GiB`.

## 3. GB10 Roofline Optimizations (Capability/Shape-Gated Only — Zero Arch/SKU Checks)

All timing runs are single-run measurements executed under `spark-job --gpu` exclusive on `spark-b` (page cache dropped before each job; not multi-run ABBA statistics). Note that "Baseline" here is an intermediate D4 baseline that already includes the fused `kGdpRecurrenceF32` op with transposed shared memory:
- **Baseline (`d4-roof-base4`, intermediate fused GDP baseline)**: fused `GdpRecurrenceF32Kernel` (transposed SMEM, 6 barriers/token, 24 blocks) + scalar `DsaIndexerScoreKernel` + block-barrier `DsaSparseMqaFp8DsKernel`.
- **OPT1 (`d4-roof-opt1`)**:
  - `GdpRecurrenceF32RegKernel<kDk, 16, 8>` (`src/kernels/ggml/gdp_householder.cu`): register-resident warp-parallel (16 lanes/col, 8 cols/block, `float4` coalesced loads/stores, zero SMEM, zero `__syncthreads()`, active `shfl_mask`, bit-exact ReplaySSM).
  - `DsaIndexerScoreKernel` (`src/kernels/ggml/dsa_ops.cu`): vectorized `fp8x2` conversions (`__nv_cvt_fp8x2_to_halfraw2`) + single-K-pass reuse across `ih` heads.
  - `DsaSparseMqaFp8DsWarp256Kernel` (1-warp/head v1): register-resident `q`/`acc`, `uint2` FP8 loads, zero `__syncthreads()`.
- **OPT2 (`d4-roof-opt2`)**:
  - `DsaSparseMqaFp8DsWarp256Kernel` upgraded to 8-warp cell-parallel sweep (`idx = warp; idx < count; idx += 8`) with ONE final online-softmax merge barrier.

### End-to-End Throughput (`context=4096`, `decode_steps=32`, trunk `00c42e06...`)

| Workload | Baseline | OPT1 | OPT2 | Total Speedup |
| --- | ---: | ---: | ---: | ---: |
| Prefill 484 (`chunk=64`, `graphs=0`) | 284.78 tok/s (1700 ms) | 366.56 tok/s (1320 ms) | — | +28.7% (1.29×) |
| Prefill 2038 (`chunk=64`, `graphs=0`) | 262.75 tok/s (7756 ms) | 377.00 tok/s (5406 ms) | — | +43.5% (1.43×) |
| Prefill 484 (`chunk=256`, `graphs=0`) | 413.39 tok/s (1171 ms) | 663.31 tok/s (730 ms) | **667.11 tok/s (726 ms)** | **+61.4% (1.61×)** |
| Prefill 2038 (`chunk=256`, `graphs=0`) | 376.80 tok/s (5409 ms) | 700.60 tok/s (2909 ms) | **707.92 tok/s (2879 ms)** | **+87.9% (1.88×)** |
| Decode `c=1` (`graphs=0`) | 18.17 tok/s | 19.78 tok/s | **20.13 tok/s** | **+10.8%** |
| Decode `c=1` (`graphs=1`) | 18.97 tok/s | 20.85 tok/s | **21.21 tok/s** | **+11.8%** |
| Decode `c=2` (`graphs=1`, total / per-req) | 32.72 / 16.36 tok/s | 38.48 / 19.24 tok/s | **39.81 / 19.91 tok/s** | **+21.7%** |
| Decode `c=4` (`graphs=0`, total / per-req) | 48.07 / 12.02 tok/s | 60.48 / 15.12 tok/s | **64.13 / 16.03 tok/s** | **+33.4%** |
| Decode `c=4` (`graphs=1`, total / per-req) | 47.96 / 11.99 tok/s | 60.36 / 15.09 tok/s | **64.28 / 16.07 tok/s** | **+34.0%** |

### Key `nsys` Kernel Timings

| Kernel | Baseline | OPT1 | OPT2 | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `GdpRecurrenceF32*` decode median (M=1) | 100.5 µs (9.8% total) | **6.94 µs (0.8% total)** | **6.94 µs** | **14.47× (83% of 273 GB/s LPDDR5X roofline)** |
| `GdpRecurrenceF32*` prefill max (`chunk=64`) | 2,531 µs | **174 µs** | — | **14.54×** |
| `DsaSparseMqaFp8Ds*` decode median (`past<=116`) | 112.5 µs (1.5%) | 57.4 µs (0.8%) | — | **1.96×** |
| `DsaSparseMqaFp8Ds*` prefill avg (`chunk=256`) | — | 1.80 ms (115.0 ms, 4.1%) | **1.37 ms (87.8 ms, 3.1%)** | **1.31×** |

### Remaining Profiled Headroom (for future follow-up)
- `clamped_relu2` in prefill (`chunk=256`, `OPT2`): `scale_f32` (6.4%, 180 ms) + `Relu2Vec4Kernel` (3.0%, 85.6 ms) + `tanh` (2.9%, 82.8 ms) = **~12.3% of prefill** across 4 separate FP32 passes (`scale(1/16) -> tanh -> scale(16) -> relu2`). Fusing into one kernel is the top remaining prefill win.
- BF16 sibling GEMV (`Float16Vec256PdlSiblingsKernel`, 16.8% decode, ~309 µs/call) and 262k BF16 LM head (`Float16Vec256WarpPdlKernel`, 11.6% decode, 6.49 ms/call) are already running at ~85–90% of GB10 peak LPDDR5X bandwidth (5.90 ms LM-head roofline).

## 4. D-151 Quality Gate & D-142 Interleaved ABBA Status (D-128)

Probed all installed reference images on `spark-b` and `spark` (`20261207` tag):
- `llmp-vllm-reference:20261207` (`vllm 0.35.0rc1.dev376+g899943466`, `transformers 5.25.1`, `torch 2.14.0+cu130`): no `nemochonk` / `mistral5` / `mistral_large5` support.
- `llmp-hf-reference:20261207` (`transformers 5.27.0`, `torch 2.15.0a0`): no `nemochonk` / `mistral5` support.
- `llmp-sglang-reference:20261207` (`sglang 0.0.0.dev1+g11249fb58`, `transformers 5.19.0`): no `nemochonk` / `mistral5` support.
- `llmp-llamacpp-reference:20261207`: pre-NemoChonk build.
- `llmp-tensorfold-reference:20261207`: no `python3` in PATH / no NemoChonk support.

| Gate | Status | Reason |
| --- | --- | --- |
| D-151 (`short` + `depth`) vs external reference | **Blocked (external ref unavailable)** | No installed reference engine supports `mistral_large5` / `NemoChonk-Nano-95B-A7B`. Self-contained raw-safetensors PyTorch FP32 reference verified 30L Pixtral vision (`cos=0.999975`); trunk >2048 needle recall (`TURQUOISE-749`) and MTP exactness (`64/64` token match) verified live. |
| D-142 `n=3` interleaved ABBA (`--equiv-bound 0.01`) | **Blocked (external ref unavailable)** | No applicable external comparator exists on `spark-b` / `spark`. |
| `src/runtime/approvals.cc` `PerformanceStatus::kQualified` | **NOT registered (D-128)** | Per D-128, `kQualified` is only registered after all D-142 cells pass against an independent reference with `greedy_ok=true` and `cache_n_violations=0`. |

## 5. Verification Summary

| Suite / Check | Host | Result |
| --- | --- | --- |
| `nemochonk_d1_test` | `spark-b` / workstation | **15/15 PASSED** |
| `nemochonk_d2_test` | `spark-b` / workstation | **11/11 PASSED** |
| `ir_test --gtest_filter="*EveryFusedKind*"` | `spark-b` / workstation | **1/1 PASSED** |
| `engine_pipeline_test --gtest_filter="*PixtralMultiRow*"` | `spark-b` / workstation | **1/1 PASSED** |
| `nemochonk_d2_gpu_test` | `spark-b` (`--gpu-functional`) | **5/5 PASSED** |
| `nemochonk_d4_gpu_test` (+ 20× fresh-process `Crossing2048`) | `spark-b` (`--gpu-functional`) | **4/4 PASSED (20/20 flake-free)** |
| `components_catalog_gpu_test --gtest_filter="*EveryCatalogComponent*"` | `spark-b` (`--gpu-functional`) | **1/1 PASSED** |
| `tools/llmp_boundaries.py` | workstation | **0 problems** |
| `tools/llmp_headers.py` | workstation | **clean (rc 0)** |
| `clang-format-21 --dry-run --Werror` | workstation | **clean (rc 0)** |
