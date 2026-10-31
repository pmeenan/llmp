<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 NoPE, Unweighted QK-Norm, Value Scale, Squared-ReLU, LatentMoE & Expert-Input Scaling Report

- **Prospective Protocol:** `/tmp/protocol-m35-nope-chunked-attn-and-moe-variants.md`
- **Protocol SHA-256:** `59b501155b5504cf44673a70b1a7574bcfd1a26e6cde00cddff6fb170f9a2b2b`
- **Target Worktree:** `/home/pmeenan/src/llmp-u7a-hc-post`
- **Remote Host:** `spark-b` (NVIDIA DGX Spark, GB10, aarch64)

## 1. Summary of Changes

This spike implements the remaining attention, FFN, and MoE architectural variations needed for frontier and modern open models (Llama 4 Scout, MiMo V2, Nemotron 3 Super, `gpt-oss`, Kimi Linear, GLM-4.7) across `src/components/attention.cc`, `src/components/ffn.cc`, and `src/components/moe.{h,cc}`:

1. **Unweighted QK-Norm (`qk_norm_unweighted`):**
   - Added `Flag("qk_norm_unweighted")` to `kCommonParams` in `src/components/attention.cc` (supporting Llama 4 Scout's unweighted `use_qk_norm: true`).
   - In `Shapes`: enforced `!(qk_norm && qk_norm_unweighted)`. When `qk_norm_unweighted` is enabled, does not register or require `kQNorm` or `kKNorm` weight roles.
   - In `Emit`: passed `{}` (empty `TensorId`) for norm weights to `EmitHeadNormRope` / `EmitHeadNorm`, generating unweighted `RmsNorm` or `LayerNorm` operations on Q and K heads.
   - In `Reference`: passed empty weight spans to `RmsRows` / `LayerRows`, computing unweighted RMS / layer normalization.

2. **Attention Value Scale (`value_scale`) & Output Bias (`output_bias`):**
   - Added `ParamSpec value_scale` (`least = 1e-30, most = 1e6, fallback = 1.0`) and `Flag("output_bias")` to `kCommonParams` in `src/components/attention.cc` (supporting MiMo V2's `qk_dim != v_dim` scale factor and `gpt-oss` output projection bias).
   - Added `kOutputBias` (shape `{width}`, `kBiasEncodings`) to `WeightRole` catalog.
   - In `Shapes`: enforced `!(borrowed && value_scale != 1.0F)`. Required `kOutputBias` when `output_bias` is enabled.
   - In `Emit`: scaled `v` by `value_scale` via `b.Scale(v, d.value_scale)` before cache store and in stateless attention. When `output_bias` is enabled, added `b.Add(projected, w(kOutputBias))` after the output `MatMul`.
   - In `Reference`: scaled value elements by `d.value_scale` before attention and storage. Added `b[kOutputBias][c]` to `projected` output across both stateful and stateless execution paths.

3. **Squared-ReLU (`activation = "relu2"`, `ungated` flag) in `ffn.glu`:**
   - Added `"relu2"` to `kActivations` and optional `Flag("ungated")` to `ffn.glu` in `src/components/ffn.cc` (supporting Nemotron 3 Super's 2-matrix FFN).
   - In `Shapes`: enforced that `ungated` requires `activation == "relu2"`. When `ungated` is enabled, omitted `kGate`, emitting only `Role(kUp, {w, h})` and `Role(kDown, {h, w})`.
   - In `Emit`: for `ungated`, computed `u -> relu(u)^2 -> down` via `b.Mul(r, r)` where `r = b.Unary(u, ir::UnaryFn::kRelu)`. For gated `relu2`, computed `(relu(g)^2 * u) -> down`.
   - In `Reference`: implemented corresponding scalar computations for ungated and gated squared ReLU.

4. **MoE Capabilities (`src/components/moe.{h,cc}`):**
   - Added `"relu2"` to `kActivations`, and added optional flags `Flag("ungated")`, `ParamSpec latent_dim`, `Flag("router_bias")`, and `Flag("scale_expert_input")` to `kParams` in `ffn.moe`.
   - Added `kLatentIn` (`{width, latent_dim}`) and `kLatentOut` (`{latent_dim, width}`) weight roles when `latent_dim > 0` (supporting Nemotron 3 Super's 1024-wide latent expert routing).
   - In `Shapes`: routed experts operate at width `ew = latent_dim > 0 ? latent_dim : width`, while router and shared expert operate at `width`. Bound `kLatentIn` and `kLatentOut` when `latent_dim > 0`. Bound `kRouterBias` on `sigmoid_topk` and `softmax_topk` when `router_bias` is true. Refused `ungated` unless `activation == "relu2"`, and refused `stacked` or `gate_scale` with `ungated`.
   - In `EmitExperts` and `ExpertsReference`: when `scale_expert_input` is true (supporting Llama 4 Scout top-1 MoE), scaled slot input activations by `routed.weights` before expert projection, and performed `b.ExpertReduce` with unit weights. Computed squared ReLU activation for ungated (`relu(u)^2 -> down`) and gated (`relu(g)^2 * u -> down`).
   - In `defs::Emit` and `defs::Reference`: projected input through `kLatentIn` prior to expert execution when `latent_dim > 0`, and projected reduced expert output through `kLatentOut` back to `width`.

5. **Unit Tests (`tests/unit/components_test.cc`):**
   - Added format entries for `kRouterBias`, `kLatentIn`, and `kLatentOut` in `MoeFormats`.
   - Implemented 5 focused unit tests:
     - `DenseAttentionNoPeAndUnweightedQkNormMatchesReference`: verifies `rope_dims = 0` (NoPE) with `qk_norm_unweighted = true`.
     - `DenseAttentionValueScaleAndOutputBiasMatchesReference`: verifies `value_scale = 0.707` with `output_bias = true`.
     - `FfnUngatedSquaredReluMatchesReference`: verifies ungated 2-matrix FFN with `activation = "relu2"`.
     - `MoeLatentAndUngatedSquaredReluWithSigmoidBiasMatchesReference`: verifies LatentMoE (`latent_dim = 64`, `width = 32`), ungated `relu2`, and `sigmoid_topk` routing with `router_bias = true`.
     - `MoeScaleExpertInputMatchesReference`: verifies top-1 MoE with `scale_expert_input = true`.
   - Verified that `ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested` continues to pass cleanly across all components.

## 2. Verification

### Native (x86_64 Linux Workstation)
- Built `components_test` with `hostlock shared --label "llmp: build components_test"`.
- Executed all unit tests:
  - `ctest --test-dir build/native -R unit.ComponentsTest -LE models --output-on-failure`:
    **100% tests passed (72/72 tests passed, 2.26s total)**
- Static and boundary audits:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (765 files, 0 problems)
  - `git diff --check`: PASSED (clean, 0 whitespace errors)

### Remote (`spark-b`, GB10 aarch64)
- Synced worktree to `spark-b:~/llmp/` via `rsync -avz --delete --exclude 'build' --exclude '.git'`.
- Built target with `spark-job start --shared --name build-components-test`: completed cleanly (`rc 0`).
- Executed tests on NVIDIA GB10:
  - `tests/unit/components_test --gtest_filter="*NoPe*:*ValueScale*:*Ungated*:*Latent*:*ScaleExpert*:*EveryCatalog*"`:
    **7/7 tests passed (87 ms total)**
  - `ctest --test-dir build/spark-native -R unit.ComponentsTest -LE models --output-on-failure`:
    **100% tests passed (72/72 tests passed, 2.77s total)**
- Verified compute status: `~/.local/bin/spark-job busy`: 0 GPU processes, 0 jobs running, `spark-56f5: free`.
