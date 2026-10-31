<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Multi-Latent Attention, KDA, and Mamba2 Components Report

- **Prospective Protocol:** `/tmp/protocol-m35-mla-kda-and-mamba2-components.md`
- **Protocol SHA-256:** `c6b831c5a4e0451eec38a5f91c3fd2a826e678b8c5a4a5033797bd3dc5bba63e`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`
- **Remote Host:** `spark-b` (NVIDIA DGX Spark, GB10, aarch64)

## 1. Summary of Changes

This spike implements three key frontier attention and sequence-modeling architectures across `src/components/mla.cc`, `src/components/kda.cc`, and `src/components/mamba2.cc`:

1. **Multi-Latent Attention (`attention.mla` v1) (`src/components/mla.cc`):**
   - Implemented `Shapes`, `State`, `Masks`, `Emit`, and `Reference` for DeepSeek V2/V3 and GLM-5 MLA architectures.
   - Supports both low-rank query projection (`q_lora_rank > 0`: `q_a -> q_a_norm -> q_b`) and direct query projection (`q_lora_rank == 0`: `q`).
   - Query heads are split into non-positional (`q_nope`) and positional (`q_rope`) segments when `qk_rope_dim > 0`, where `q_rope` is rotated using `ir::RopeMode::kNormal` with `RopeParams` (`scale`, `theta`) and concatenated back to form the query tensor.
   - When `qk_rope_dim == 0`, fully supports NoPE MLA (e.g. GLM-5.3-Flash) without rope rotation or rope key projection.
   - Joint latent KV compression: `kv_a` projects the input to latent vector `c_kv` (normalized by `kv_a_norm`) and positional key `k_r` (shared across all heads). `kv_b` decompresses `c_kv` into `k_nope` and value `v`.
   - Emits standard causal attention over uncompressed K and V representations for single-segment prefill, multi-segment prefill, and autoregressive decode steps.
   - Implemented exact scalar `Reference` validating numerically against the graph IR.

2. **Kimi Delta Attention (`attention.kda` v1) (`src/components/kda.cc`):**
   - Implemented `Shapes`, `State`, `Emit`, `Commit`, and `Reference` for Kimi Linear / Moonshot KDA architecture.
   - Input projections: separate `q`, `k`, `v` projections followed by 1D depthwise causal convolutions (`q_conv`, `k_conv`, `v_conv` with kernel size `conv_kernel`, default 4).
   - Low-rank decay gating: `f_a -> f_b` + `dt_bias`, multiplied by per-head decay parameter `a`, with optional lower-bound clamping to `[gate_lower_bound, 0.0]`.
   - Low-rank output gating: `g_a -> g_b` with Swish activation multiplying the recurrent delta net output before `out_proj`.
   - Lowers sequence modeling to `b.GatedDeltaNet` with `q`, `k`, `v`, `gate`, `beta`, and linear recurrent state.
   - Supports multi-segment prefill with `seg_verify` state snapshotting and `Commit` for durable state transition, verified against an exact scalar reference.

3. **Mamba2 SSD (`attention.mamba2` v1) (`src/components/mamba2.cc`):**
   - Implemented `Shapes`, `State`, `Emit`, `Commit`, and `Reference` for Mamba2 structured state-space sequence modeling.
   - Input projection: single fused `in_proj` projecting input to `[z, xbc, dt]`.
   - 1D depthwise causal convolution on `xbc` with optional `conv_bias`.
   - Lowers to `b.GatedDeltaNet` where `q = c_ssm`, `k = b_ssm`, `v = x_ssm`, `g = gate`, `beta = Sigmoid(dt)`, with state shape `[state_size, head_dim, heads, 1]`.
   - Emits gated RMSNorm with `d` skip residual connection before `out_proj`.
   - Supports multi-segment prefill with `seg_verify` state snapshotting and `Commit` for durable state transition, verified against an exact scalar reference.

4. **Catalog Registration & Declarations (`src/components/defs.h`, `src/components/catalog.cc`, `src/components/CMakeLists.txt`):**
   - Declared `AttentionKda()`, `AttentionMamba2()`, and `AttentionMla()` in `src/components/defs.h`.
   - Registered `&defs::AttentionKda()`, `&defs::AttentionMamba2()`, and `&defs::AttentionMla()` in `Catalog()` (`src/components/catalog.cc`) in strict alphabetical order:
     `"attention.gdn"`, `"attention.kda"`, `"attention.mamba2"`, `"attention.mla"`, `"attention.mqa"`.
   - Added `kda.cc`, `mamba2.cc`, `mla.cc` to `llmp_components` in `src/components/CMakeLists.txt`.

5. **Unit Tests (`tests/unit/component_catalog_cases.h`, `tests/unit/components_test.cc`):**
   - Added valid token recipes for `attention.kda`, `attention.mamba2`, `attention.mla` in `tests/unit/component_catalog_cases.h` ensuring `ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested` validates and tests all three new components.
   - Implemented 5 focused unit tests in `tests/unit/components_test.cc`:
     - `MlaLoraAndRoPeMatchesReference`: verifies LoRA query, latent KV, and RoPE key matching reference.
     - `MlaNoPeMatchesReference`: verifies NoPE MLA (`qk_rope_dim == 0`) matching reference.
     - `MlaDirectQueryMatchesReference`: verifies direct query (`q_lora_rank == 0`) matching reference.
     - `KdaPrefillDecodeMultiSegmentAndVerifyCommitMatchReference`: verifies KDA prefill, decode, multi-segment, verify+commit matching reference.
     - `Mamba2PrefillDecodeMultiSegmentAndVerifyCommitMatchReference`: verifies Mamba2 prefill, decode, multi-segment, verify+commit matching reference.

## 2. Verification

### Native (x86_64 Linux Workstation)
- Built `components_test` with `hostlock shared --label "llmp: build components_test"`.
- Executed unit tests:
  - `tests/unit/components_test --gtest_filter="*Mla*:*Kda*:*Mamba2*:*EveryCatalog*"`:
    **6/6 tests passed (128 ms total)**
  - `ctest --test-dir build/native -R unit.ComponentsTest -LE models --output-on-failure`:
    **100% tests passed (77/77 tests passed, 2.36s total)**
- Static and boundary audits:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (770 files, 0 problems)
  - `git diff --check`: PASSED (clean, 0 whitespace errors)

### Remote (`spark-b`, GB10 aarch64)
- Synced worktree to `spark-b:~/llmp/` via `rsync -avz --delete --exclude 'build' --exclude '.git'`.
- Built target with `spark-job start --shared --name build-components-test`: completed cleanly (`rc 0`).
- Executed tests on NVIDIA GB10:
  - `tests/unit/components_test --gtest_filter="*Mla*:*Kda*:*Mamba2*:*EveryCatalog*"`:
    **6/6 tests passed (79 ms total)**
  - `ctest --test-dir build/spark-native -R unit.ComponentsTest -LE models --output-on-failure`:
    **100% tests passed (77/77 tests passed, 2.57s total)**
- Verified compute status: `~/.local/bin/spark-job busy`: 0 GPU processes, 0 jobs running, `spark-56f5: free`.
