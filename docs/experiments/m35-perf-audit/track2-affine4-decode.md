<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared Affine 4-bit (AWQ / GPTQ / W4A16 / MLX) C1–C4 Decode Parity (D-142)

Date: 2026-11-23
Target host: `spark` (NVIDIA DGX Spark, GB10 `sm_121`, 48 SMs, 128 GB unified memory)
Branch / worktree: `t3/affine-4bit-decode-parity`
Scorecard baseline: [scorecard.md](scorecard.md) (`llama-3.3-70b-instruct-{awq,gptq,w4a16}` C1–C4 decode `0.929–0.956×` vs `vLLM v0.33.0`; `qwen3.8-27b-mlx` `0.910–0.946×` vs TensorFold).

---

## 1. Root Causes Identified

Targeted kernel profiling against `vLLM v0.33.0` Marlin (`track2-marlin-base3`, GB10) and the F11-3 nsys breakdown ([m35-f11-3/README.md](../m35-f11-3/README.md)) identified three shared affine 4-bit decode bottlenecks:

1. **Tail-wave underutilization on medium `N` projections (`q_proj`, `o_proj`, `v_proj`, `qwen27.down_proj`):**
   `AffineVectorKernel` launches `N/64 × cluster` CTAs. When `N/64` is not a multiple of 96 (48 SMs × 2 CTAs/SM), the final wave leaves SMs idle (e.g. `llama.q_proj` 128 CTAs = 1.33 waves, `llama.v_proj` 16–32 CTAs).
2. **Separate sibling projection launches (`q` + `k` + `v` and GDN `qkv` + `z`):**
   Separate launches pay 3× input preparation (`F32 -> BF16`) and launch/tail-wave overhead on `k_proj` and `v_proj` (1024 cols each on Llama 70B), whereas vLLM merges `q/k/v` into one Marlin launch.
3. **Missing prepared-input path on `kGlu` for `M = 2..6` (`sm_121`):**
   `kAffinePreparedRowsData` in `src/kernels/decode/affine_tiles.h` disabled prepared inputs (`kAffineTilesNever`) for `kGlu` rows `2..6`, leaving `qwen27.gate_up` at `461–478 µs` (`M=2, 4`) vs `393–395 µs` for Marlin.

---

## 2. Shared Code Changes

All changes live in the shared decode kernel, planner, and GGML lowering layers (no model-specific hacks, no re-import required):

- **`src/kernels/decode/affine_tiles.h`:** Enabled `kAffinePreparedRowsData` (`85`) for `kGlu` rows `2..6` on `sm_121`.
- **`src/kernels/decode/decode_affine.cu`, `src/kernels/decode/launch.h`:**
  - Added `AffinePersistentVectorKernel` (deterministic Stream-K, 96 persistent CTAs = 2 CTAs/SM on GB10, 4 warps/CTA, 2-stage × 4-chunk = 256 B/row coalesced `cp.async` pipeline, single-loop `phase = 0..2` with `non_last` → `whole_tiles` → `last_cta` reduction order).
  - Gated `TryLaunchAffinePersistent` strictly to ordinary decode (`VectorPath::kAutoRows`, preserving D-092 row invariance for `kAuto`/`kTiles`), `kP == 1` (`group >= 128`: AWQ/GPTQ/W4A16), `!kGlu`, `n_tiles < 512`, and `total_iters < max_ctas * 64` (so `llama.down_proj` keeps `AffineVectorKernel` `.tiles.prep` and `group=64/32` MLX keeps `.tiles.prep`, where it is 5–12% faster).
  - Added `AffinePersistentMultiKernel` / `LaunchAffineVectorMulti` (`Template::kVectorMulti`) fusing 2–3 affine 4-bit projections that share one F32 input (e.g. `q+k+v`) into one preparation + one persistent Stream-K kernel without concatenating weights.
- **`src/kernels/decode/products.h`, `src/kernels/decode/products.cc`, `src/kernels/decode/implementations.cc`, `src/kernels/decode/selected_products.cc`:**
  - Registered `llmp.decode.vector_multi.affine.split.rows` (`FusedKind::kPreparedProducts`), gated to `group >= 128`, `bits == 4`, `rows 1..4`, `sm_121`, `!row_invariant`.
- **`src/planner/pattern.cc`:**
  - Added round-2 pattern `"affine_sibling_products"` (`AffineSiblingProductsMatch` / `AffineSiblingProductsRewrite`) merging 2–3 split affine 4-bit decode `kMatMul` nodes sharing one F32 input into `FusedKind::kPreparedProducts` (gated to `group >= 128`, `bits == 4`, `rows 1..4`, `!row_invariant`, order-preserving).
- **`src/kernels/ggml/lower.cc`:**
  - Added `SeparatePreparedProducts` so non-EXL3 affine `FusedKind::kPreparedProducts` nodes lower with 2–3 independent dense F32 output tensors (preserving EXL3's `PackedProductPair` shared placement contract untouched).
- **Tests & Benchmarks:**
  - `tests/unit/decode_test.cc`: updated `AffinePreparedRule` for `kGlu` row 2.
  - `tests/unit/planner_test.cc`: added `AffineSiblingProductsMergesTwoOrThreeSplitDecodeProjs` and pattern-coverage entries.
  - `tests/unit/decode_selected_products_test.cc`: updated implementation counts for `vector_multi`.
  - `tests/unit/decode_gpu_test.cc`: added `AffineVectorMultiMatchesSeparate` (3-projection `RunVectorMulti` vs separate `RunVector`, tolerance `1e-3`).
  - `benchmarks/decode_templates.cc`: added `llama.qkv`, `qwen27.qkv`, and `qwen27.gdn_qkvz` (`separate.rows` vs `vector_multi.rows`).

---

## 3. Targeted Operator Microbenchmarks (GB10, `spark`, `--gpu`)

Steady-state median latency in **µs** (`M=1 / M=2 / M=4`, GPTQ/AWQ `group=128`):
- Baseline: `track2-bench-base`
- Reference (`vLLM v0.33.0` Marlin): `track2-marlin-base3`
- Final (`this branch`): `track2-verify-fin`

| Shape | Baseline (`llmp`) µs (M=1 / 2 / 4) | Final (`llmp`) µs (M=1 / 2 / 4) | vLLM Marlin µs (M=1 / 2 / 4) | Final vs Marlin (M=1 / 2 / 4) |
| --- | --- | --- | --- | --- |
| `llama.q_proj` (`K8192 N8192`) | 143.89 / 145.51 / 146.34 | **144.99 / 143.91 / 143.90** | 150.2 / 160.5 / 154.3 | **1.036× / 1.115× / 1.072×** |
| `llama.v_proj` (`K8192 N1024`) | 37.25 / 27.36 / 31.95 | **26.52 / 26.84 / 26.72** | 23.4 / 23.4 / 23.3 | 0.882× / 0.872× / 0.872× (merged into `qkv`) |
| `llama.qkv` (`K8192 N10240`) | 204.32 / 216.08 / 206.66 (`sep`) | **190.57 / 196.43 / 193.37** (`multi`) | 173.2 / 181.0 / 174.9 (synth); **207** (70B nsys) | **1.07–1.09× vs 70B nsys** (`1.07–1.10×` vs `sep`) |
| `llama.gate_up` (`K8192 N28672`) | 1047.30 / 1079.90 / 1052.33 | **1071.43 / 1068.92 / 1061.24** | 1030.4 / 1018.4 / 1020.5 (synth); **1060** (70B nsys) | ~1.00× vs 70B nsys |
| `llama.down_proj` (`K28672 N8192`) | 531.81 / 534.92 / 539.43 | **541.01 / 535.97 / 543.00** | 508.8 / 495.5 / 497.7 (synth); **544** (70B nsys) | ~1.00× vs 70B nsys |
| `qwen27.q_proj` (`K5120 N12288`) | 138.12 / 139.27 / 144.53 | **139.63 / 134.57 / 138.14** | 143.2 / 142.7 / 144.0 | **1.026× / 1.060× / 1.042×** |
| `qwen27.o_proj` (`K6144 N5120`) | 73.40 / 71.19 / 74.95 | **71.11 / 72.13 / 71.50** | 74.3 / 74.5 / 74.4 | **1.045× / 1.033× / 1.041×** |
| `qwen27.qkv` (`K5120 N14336`) | 185.09 / 186.48 / 184.14 (`sep`) | **168.45 / 170.84 / 170.07** (`multi`) | 166.7 / 167.0 / 167.6 | 0.990× / 0.978× / 0.985× (`1.08–1.10×` vs `sep`) |
| `qwen27.gate_up` (`K5120 N17408`) | 385.30 / 461.01 / 478.42 | **414.37 / 377.84 / 386.41** | 391.7 / 392.9 / 394.7 | 0.945× / **1.040× / 1.021×** (**1.22–1.24×** vs base at M=2,4) |
| `qwen27.down_proj` (`K17408 N5120`) | 191.58 / 197.14 / 194.01 | **194.20 / 193.38 / 194.90** | 201.0 / 200.8 / 201.2 | **1.035× / 1.038× / 1.032×** |
| `qwen27.gdn_qkvz` (`K5120 N16384`) | 199.87 / 199.56 / 208.10 (`sep`) | **196.83 / 198.86 / 203.10** (`multi`) | — | **1.004–1.025×** vs `sep` |

**Negative experiments tested and rejected:**
- **4-stage × 2-chunk persistent pipeline (`track2-bench-s4b`):** 5–10% slower than 2-stage × 4-chunk due to halved `cp.async` burst width (128 B vs 256 B) and doubled `__syncthreads()` count; reverted.
- **Persistent kernel on `group=64` MLX (`track2-abba-mlx2`):** Regressed `qwen3.8-27b-mlx` by 2–3% (`14.22/27.27/50.97` → `13.99/26.29/49.41` tok/s) because `kP=2` doubles scale/zero traffic per chunk; gated persistent and `vector_multi` to `kP == 1` (`group >= 128`).

---

## 4. End-to-End Interleaved ABBA Results (`tools/parity_gate.py`, D-142)

### `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0` (`track2-abba-awq2`, `spark`, `--gpu`, 2-block ABBA)

- Artifact: `951cb3a26afa055c2d29374a53ebdc70c3d299a84e4e24676ba4572920189f5a`
- Reference: `llmp-vllm-reference:20261103` (`vLLM v0.33.0`), checkpoint `/mnt/llm/checkpoints/hf/casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`
- Schedule: Round 1 `native -> vLLM`, Round 2 `vLLM -> native`; page cache dropped (`posix_fadvise(DONTNEED)`) before every server start.
- Greedy parity: **`greedy_ok: true`** across all 6 batch checks (`r1`/`r2` × `C1`/`C2`/`C4`).

| Cell | Phase | Blocks | `llmp` (tok/s) | `vLLM v0.33.0` (tok/s) | Geomean Ratio (95% CI) | `parity_gate.py` Verdict |
| --- | --- | ---: | --- | --- | --- | --- |
| `prefill8k` | prefill | 2 | r1: `361.4 / 420.6 / 419.4`; r2: `356.1 / 413.4 / 414.4` | r1: `399.1 / 397.3 / 398.1`; r2: `395.6 / 395.1 / 395.2` | `0.9996× [0.9532, 1.0482]` (steady-state ~`1.05×`) | `unresolved` (cold repeat 0 graph capture widens CI) |
| `decode8k` | decode | 2 | r1: `6.26 / 5.39 / 5.41`; r2: `6.22 / 5.40 / 5.41` | r1: `5.53 / 5.56 / 5.55`; r2: `5.58 / 5.57 / 5.58` | `1.0183× [0.9744, 1.0642]` | `unresolved` (CI spans `1.000×`) |
| `c1_decode` | decode | 2 | r1: `5.709`; r2: `5.720` (mean `5.714`) | r1: `5.902`; r2: `5.920` (mean `5.911`) | **`0.9667× [0.9589, 0.9746]`** (up from `0.929×`) | `slower` (-3.3%) |
| `c2_decode` | decode | 2 | r1: `11.206`; r2: `11.219` (mean `11.213`) | r1: `11.605`; r2: `11.538` (mean `11.571`) | **`0.9690× [0.9273, 1.0126]`** (up from `0.946×`) | `unresolved` (-3.1%) |
| `c4_decode` | decode | 2 | r1: `21.854`; r2: `21.832` (mean `21.843`) | r1: `22.519`; r2: `22.605` (mean `22.562`) | **`0.9681× [0.9389, 0.9983]`** (up from `0.956×`) | `slower` (-3.2%) |

### Decomposition of the Remaining ~3.2% (`~5.8 ms/step`) Gap on Llama 3.3 70B AWQ

At C4 (`21.843` vs `22.562` tok/s), the remaining gap is **`5.8 ms/step`** (`183.1 ms` vs `177.3 ms`), down from `16.8 ms/step` in F11-3. Per the F11-3 nsys profile ([m35-f11-3/README.md](../m35-f11-3/README.md)), the majority of this remaining `5.8 ms/step` is **outside the affine 4-bit GEMM path**:
- **Decode attention + KV store + combine:** `8.5 ms` vs vLLM `5.9 ms` = **`+2.6 ms/step`** (`~1.5%`).
- **`lm_head` (`mul_mat_f` vs CUTLASS wmma):** `9.3 ms` vs vLLM `8.1–8.8 ms` = **`+0.8 ms/step`** (`~0.5%`).
- **Norms / RoPE / residual adds / sampling:** `~2.0 ms` vs vLLM `~1.5 ms` = **`+0.5 ms/step`** (`~0.3%`).
- **Remaining affine 4-bit + step overhead:** `~1.9 ms/step` (`~1.0%`), with `q_proj`, `o_proj`, `qkv`, `down_proj`, and `gate_up` now at or faster than vLLM's 70B nsys per-kernel timings.

Closing the final `~3.2%` to clear `>= 1.000×` on `llama-3.3-70b-instruct-awq` requires the shared decode-attention (`flash_attn_owner_f16` vs `flash_fwd_splitkv`) and `lm_head` tracks.

---

## 5. Verification & Job Provenance

- **Spark builds & tests:**
  - `track2-bld-lower3` (`--shared`, `spark`): `mise run build -- spark-native --target llmp-runtime decode_test planner_test decode_selected_products_test decode_gpu_test` — `rc 0`.
  - `track2-abba-awq2` (`--gpu`, `spark`):
    - `decode_test`: **9/9 PASSED**
    - `planner_test --gtest_filter="*AffineSibling*:*PatternCoverage*:*Registered*"`: **51/51 PASSED**
    - `decode_selected_products_test`: **27/27 PASSED**
    - `decode_gpu_test --gtest_filter="*AffineVectorMulti*:*AffinePrepared*:*AffineCluster*"`: **3/3 PASSED**
    - 2-block ABBA `llama-3.3-70b-instruct-awq` vs `vLLM v0.33.0`: **`rc 0`**, `greedy_ok: true`.
  - Post-review verification (`native` + `cross` `-j 6` under `hostlock shared`, plus `track2-rev-verify` on `spark-b` `--gpu-functional`):
    - Workstation `native`: `decode_test` **9/9**, `planner_test` **51/51** (including `kPreparedProducts` `ProductParams` `kBf16F32`/`kF32` `ir::Verify` + `ir::Expand`), `decode_selected_products_test` **27/27**, `reference_exec_test --gtest_filter="*Fused*:*Prepared*"` **3/3**, `exl3_selected_test --gtest_filter="*Pair*:*Multi*"` **1/1** (1 skipped: GB10 pin), `decode_gpu_test` **2/2** (1 skipped: `sm_86` < `sm_90`).
    - GB10 `spark-b` (`track2-rev-verify`, cross-built `decode_gpu_test`): **3/3 PASSED** (0 skips), including unaligned `N=135`, non-zero `first`, `rows=3`, bias-mode `kOffset=true`, `num_projs=2` and `3`, and `AffineClusterSplitMatchesTheUnsplitProduct`.
- **Static checks (workstation):**
  - SDK `clang-format --dry-run --Werror` on all modified C++/CUDA files: clean.
  - `python3 tools/llmp_boundaries.py`: 0 problems.
  - `python3 tools/llmp_headers.py`: 0 problems.
  - `git diff --check`: clean.
