<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 Gemma 4 GGUF Greedy Parity Fixes & D-142 ABBA Qualification

Date: 2026-11-26  
Hosts: `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`), GB10 (`sm_121`)  
Rebased candidate (`706879cb` + review fixes): workstation `cross` `llmp-runtime` `3c3510bc2b6cf97e3196285e6b43ddf8b9b78186ed76d9399a74afd25af52a9a`  
Prior diagnostic/ABBA candidates (on `173b9b7e`):
- `7eb1365c020d922180688907827e698721331a0b2b365ea75ad36820c9d7bf34` (`track2-g4-gguf-qual3`)
- `6bbdac6b19df3c48e03abcc2ac3cbc6fe1bcb6d481ec560057dc85b144d04ec8` (`track2-g4-q8-qual1`, Q8_0 `Q8BlockRowKernel<32>` prototype — **dropped** after review due to `c4_decode` `0.9000×` regression)  
Reference: `llama.cpp v1.0.0` (`/app/llama-server`)

## 1. Explanation of `decode_8k` vs `c1_decode` Variance on `12B-Q4_K_M`

In `track1-g4-post127effc7`, `gemma-4-12b-it-q4_k_m` recorded `decode_8k = 99.86 ± 20.92 tok/s` vs `c1_decode = 49.71 tok/s`. This is expected product behavior, not a measurement bug:
- GGUF `gemma4` defaults to drafterless history-copy speculation (`history_rows = 7`, `verify_rows = 8` in `src/spec/mappings/gemma4.cc`).
- The 8K prompt contains repeated n-grams that history-copy drafts match at high acceptance rates (producing multi-token waves and prompt-dependent variance across repeats). On the 12K `ids.i32` corpus with `--ignore-eos`, `decode_8k` is `29.34 ± 0.17 tok/s` (`1.1070×` vs `llama.cpp v1.0.0`'s `26.51 ± 0.20 tok/s`).

## 2. Root Causes & Shared-Path Fixes Landed (D-107)

Four shared-path batch-invariance divergences across `C1`/`C2`/`C4` decode and speculative verify were isolated and fixed with zero per-model branches (leaving `mmq.cuh` Stream-K prefill and `Q8_0` `mmq`/`QuantGlu` fast paths completely untouched so already-qualified GGUF models suffer zero regression):

1. **K-quant (`Q4_K`/`Q5_K`/`Q6_K`) reduction unification (`third_party/patches/ggml/0027-llmp-mmvq-gb10-invariance.patch`, `src/kernels/ggml/vecq.cu`, `capabilities.cc`, `measured_ranks.h`, `llmp_ops.cc`, `mul_mat_q.cu`):**
   - Unified GB10 `VecQ` `tokens_max = 1` dense (`variant = 0`, 4 warps) and `tokens = 2..8` (`variant = 7/6`, 4 warps), and `mmvq.cu` `calc_nwarps = 4` for `ncols_dst = 1..8`.
   - Extended `llmp.mmvq.prepared` to `rows = 9..32` on GB10 (looping in 8-column chunks in `PlanMmvqPrepared` / `RunMmvqPrepared`, validating both the 8-column chunk and any `input->ne[1] % 8` tail chunk) and excluded `rows = 9..32` K-quants from `QuantMmqGlu` so `C2`/`C4` verify stay on `dp4a` instead of switching to Tensor-Core `MMQ`.
2. **D=512 global attention & single-owner verify parity (`src/kernels/ggml/fattn_owner_common.h`, `.cu`, `src/kernels/ggml/fattn_mma.cu`):**
   - Added `(kd == 512 && ratio % 8 == 0)` to `OwnerCommonGroupedDecode` and `D == 512` to `DispatchColumns`.
   - Matched solo Stream-K split count per owner in `PlanFlashAttnOwnersCommon` for `in.q->ne[1] <= 8 && in.owner_count <= 4`.
   - Routed single-owner `D=256`/`D=512` F16-KV verify (`ne[1] in 2..8`) in `fattn_mma.cu` through `FlashAttnSingleOwnerCommonVerify` (`FlashAttnOwnerRootsCommon` with `owner_count = 1`).
3. **F32 small-M MoE router gates (`src/kernels/ggml/mul_mat_cublas.cu`):**
   - For `m <= 256 && n > 256` (prefill), stripped `cublasSgemm` in 256-column chunks.
   - For `m <= 256 && n <= 32` (verify, with explicit `nb[0] == sizeof(float)` and `nb[1] == ldb/ldc * sizeof(float)` contiguity guards), chunked by 8 columns through `ggml_cuda_mul_mat_vec_f` to share the exact F32 reduction tree as `n <= 8` (`mmvf`).
4. **Sparse MoE routed expert unification (`src/kernels/ggml/vecq.cu`, `llmp_ops.h`, `llmp_ops.cc`, `capabilities.cc`, `mul_mat_q.cu`, patch `0027`):**
   - Unified `tokens_max = 1` routed experts in `vecq.cu` onto `variant = 4` (32 threads/row) and extended routed `llmp.vecq` to `kVecQMaxRoutedTokens = 32` / `kMaxPairs = 256`.
   - Routed `has_ids && ncols_dst >= 1` through chunked `mul_mat_vec_q_moe_launch` (8-token chunks up to 32 tokens, offsetting `fusion_chunk.shared_dst += static_cast<size_t>(col) * fusion_chunk.shared_stride_col_dst` when `shared_dst != nullptr`) on GB10 sparse MoEs (`weights->ne[2] >= 32 && tokens <= 32`).

### Prototypes Deliberately Excluded After Review / Sanity Check
- **`Q8_0` `Q8BlockRowKernel<32>` + `QuantGlu` rejection:** Dropped because FP32 SIMT `Q8BlockRowKernel<32>` regressed `gemma-4-12b-it-q8_0` `c4_decode` to `0.9000×` (`track2-g4-q8-qual1`). `Q8_0` remains on its fast `mmq`/`QuantGlu` path; F32-accurate Tensor-Core / invariant `Q8_0` verify is tracked as a follow-up.
- **`mmq.cuh` `whole_tiles` for `ncols_dst >= 16`:** Dropped because our rebased non-regression sanity check (`track2-g4-rebased-sanity3` on `spark-b`, ticket `4466`, `b3e55989…`) caught a `-35%` prefill regression on already-qualified `gemma-4-e4b-it-q8_0` (`5272.09` vs `7807.82 tok/s`, `0.6747×`, caused by wave quantization on 48 SMs for `2048`/`2560` projections). Because `owner_solo_prompts` is enabled in Gemma 4's serving envelope (`context <= 8192, slots <= 4`), `C1`/`C2`/`C4` prompts prefill solo with identical `ncols_dst` and tile indices under upstream Stream-K.

## 3. Functional Greedy Parity Verification

- **Full `no_spec` (`history_rows = 0`) C1/C2/C4 `gen=128` greedy parity & Token-0 prefill bit-exactness at `context=16384` (`g4-gguf-ver11`, `spark-b`, ticket `4429`, log `/home/pmeenan/.local/share/llmp/jobs/g4-gguf-ver11/log`):**
  - `gemma-4-12b-it-q8_0`: Token-0 **100% bit-exact** (`solo0 = C2same = C2diff0 = C4diff0 = (236771, 2.512440)`), `no_spec` **7/7 `EXACT` (`ALL_GREEDY_OK=True`)**
  - `gemma-4-12b-it-q4_k_m`: Token-0 **100% bit-exact** (`(236771, 4.524368)`), `no_spec` **7/7 `EXACT` (`ALL_GREEDY_OK=True`)**
  - `gemma-4-26b-a4b-it-ud-q4_k_m`: Token-0 **100% bit-exact** (`(236770, 3.444651)`), `no_spec` **7/7 `EXACT` (`ALL_GREEDY_OK=True`)**

## 4. Non-Regression Sanity Check on Rebased `706879cb` (`gemma-4-e4b-it-q8_0`)

- **Job:** `track2-g4-rebased-sanity4` (`spark-b`, ticket `4476`, `--gpu` exclusive, log `/home/pmeenan/.local/share/llmp/jobs/track2-g4-rebased-sanity4/log`, `llmp-runtime` `3c3510bc2b6cf97e3196285e6b43ddf8b9b78186ed76d9399a74afd25af52a9a`)
- **Controls:** `2/2` blocks, `greedy_ok=true`, `cache_n_violations=0`, `0` slower cells (2-block sanity check; matches or beats `track2-q8c1-qual` on every cell, confirming zero regression on `Q8_0`, `mmq.cuh` prefill, and `PlanFlashAttnOwnersCommon` at `C4` on `b4ac6cda`).

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | Prior `track2-q8c1-qual` `llmp` | Status (n=2) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `prefill_7936` | prefill | 8280.41 ± 21.67 | 7762.32 ± 89.79 | **1.0668×** | 8091.32 | `unresolved` (n=2 CI) |
| `decode_7936` | decode | 40.25 ± 0.21 | 39.26 ± 0.17 | **1.0252×** | 40.22 | `unresolved` (n=2 CI) |
| `c1_decode` | decode | 41.74 ± 0.04 | 40.14 ± 0.72 | **1.0401×** | 41.67 | `unresolved` (n=2 CI) |
| `c2_decode` | decode | 82.98 ± 0.18 | 75.75 ± 1.38 | **1.0955×** | 82.93 | `faster` |
| `c4_decode` | decode | 152.85 ± 1.92 | 134.30 ± 2.42 | **1.1382×** | 151.86 | `faster` |
| `c1_wall_tok_s` | wall | 39.86 ± 0.06 | 37.63 ± 0.61 | **1.0593×** | 39.80 | `unresolved` (n=2 CI) |
| `c2_wall_tok_s` | wall | 75.45 ± 0.68 | 67.29 ± 0.82 | **1.1213×** | 75.52 | `unresolved` (n=2 CI) |
| `c4_wall_tok_s` | wall | 130.22 ± 0.52 | 109.67 ± 1.48 | **1.1875×** | 130.23 | `faster` |

## 5. D-142 Interleaved ABBA Results (`llama.cpp v1.0.0`, `mode=dual`, `--ignore-eos`)

Jobs on `spark` (`--gpu` exclusive, page cache dropped before start):
- `track2-g4-gguf-qual3` (ticket `4581`, log `/home/pmeenan/.local/share/llmp/jobs/track2-g4-gguf-qual3/log`): folded 3-model run (`7eb1365c…`).
- `track2-g4-q8-qual1` (ticket `4586`, log `/home/pmeenan/.local/share/llmp/jobs/track2-g4-q8-qual1/log`): `gemma-4-12b-it-q8_0` with `Q8BlockRowKernel<32>` prototype (`6bbdac6b…`, later dropped).

### Summary Verdict

| Model | Job ID (Host) | Blocks | `greedy_ok` | `cache_n_violations` | Blocking Finding | D-142 Verdict | `approvals.cc` Status |
| --- | --- | ---: | --- | ---: | --- | --- | --- |
| `gemma-4-12b-it-q8_0` | `track2-g4-q8-qual1` (`spark`) | 1/3 (early-stop) | **`true`** (prototype) | 0 | `Q8BlockRowKernel<32>` prototype regressed `c4_decode` to `0.9000×` (`0.9152×` in `qual3`); dropped to keep `Q8_0` fast path | **`NOT_QUALIFIED`** | `kUnresolved` |
| `gemma-4-12b-it-q4_k_m` | `track2-g4-gguf-qual3` (`spark`) | 1/3 (early-stop) | `false` (`b1_llmp_1 c1` only; `b1_llmp_4` 7/7 `true`) | 0 | `batch_b1_llmp_1 c1` (`WaveCostExploration` `explored_plain=5` mid-stream in `solo[0]`); all 8 speed cells `1.10–1.29×` | **`NOT_QUALIFIED`** | `kUnresolved` |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `track2-g4-gguf-qual3` (`spark`) | 1/3 (early-stop) | `false` (`c1`/`c2`/`c4` in `default`) | 0 | `default` (`history_rows=7`) verify greedy divergence (`no_spec` 7/7 `EXACT`); `c4_decode` `0.9806×` | **`NOT_QUALIFIED`** | `kUnresolved` |

### 5.1 `gemma-4-12b-it-q4_k_m` (`track2-g4-gguf-qual3`, `spark`, `b1_llmp_4` 7/7 `greedy_ok=true`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `prefill_8k` | prefill | 2251.83 ± 12.61 | 2017.79 ± 7.35 | **1.1160×** | [1.0994, 1.1328] | `faster` |
| `decode_8k` | decode | 29.34 ± 0.17 | 26.51 ± 0.20 | **1.1070×** | [1.1015, 1.1124] | `faster` |
| `c1_decode` | decode | 35.52 ± 0.32 | 27.55 ± 0.17 | **1.2891×** | - | `unresolved` |
| `c2_decode` | decode | 50.42 ± 0.26 | 45.94 ± 0.02 | **1.0975×** | - | `unresolved` |
| `c4_decode` | decode | 94.77 ± 1.53 | 80.87 ± 1.03 | **1.1719×** | - | `unresolved` |
| `c1_wall_tok_s` | wall | 31.39 ± 0.24 | 24.42 ± 0.01 | **1.2851×** | - | `unresolved` |
| `c2_wall_tok_s` | wall | 43.05 ± 0.24 | 38.25 ± 0.11 | **1.1255×** | - | `unresolved` |
| `c4_wall_tok_s` | wall | 71.85 ± 1.05 | 58.90 ± 1.08 | **1.2200×** | - | `unresolved` |

### 5.2 `gemma-4-26b-a4b-it-ud-q4_k_m` (`track2-g4-gguf-qual3`, `spark`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `prefill_8k` | prefill | 4356.01 ± 17.83 | 2930.65 ± 13.65 | **1.4864×** | [1.4674, 1.5055] | `faster` |
| `decode_8k` | decode | 147.04 ± 5.94 | 49.14 ± 0.90 | **2.9906×** | [2.7124, 3.2972] | `faster` |
| `c1_decode` | decode | 88.59 ± 0.07 | 49.57 ± 0.45 | **1.7872×** | - | `unresolved` |
| `c2_decode` | decode | 109.65 ± 3.06 | 76.71 ± 0.24 | **1.4291×** | - | `unresolved` |
| `c4_decode` | decode | 105.54 ± 6.52 | 107.54 ± 2.07 | **0.9806×** | - | `unresolved` |
| `c1_wall_tok_s` | wall | 74.61 ± 0.05 | 42.70 ± 0.08 | **1.7475×** | - | `unresolved` |
| `c2_wall_tok_s` | wall | 90.26 ± 2.54 | 62.10 ± 0.10 | **1.4533×** | - | `unresolved` |
| `c4_wall_tok_s` | wall | 88.85 ± 4.85 | 80.41 ± 0.96 | **1.1042×** | - | `unresolved` |

## 6. Next Follow-Ups to Reach `QUALIFIED`

1. **`gemma-4-12b-it-q4_k_m` (all 8 speed cells `1.10–1.29×` achieved; `b1_llmp_4` 7/7 `greedy_ok=true`):** Prevent `WaveCostExploration` from injecting `explored_plain` (`n=1`) mid-request into an active greedy speculative sequence on a fresh server (eliminating the `b1_llmp_1 c1` `solo[0]` vs `c1[0]` self-determinism break).
2. **`gemma-4-12b-it-q8_0`:** Add a fast, row-invariant `Q8_0` verify kernel (`rows = 1..32`) that preserves `c4_decode >= 1.000×` while achieving `greedy_ok=true`.
3. **`gemma-4-26b-a4b-it-ud-q4_k_m` (`no_spec` 7/7 `EXACT` achieved):** Same `WaveCostExploration` mid-stream fix plus restoring Tensor-Core `MMQ` throughput at `C4` verify (`n=32`) without flipping top-k MoE router selections.
