<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F6-KIMI: Kimi-Linear-48B-A3B Q8_0 Bring-Up (KDA + MLA NoPE)

Bring-up of `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47` (`moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0`, 52.2 GB, 27 layers: 20 KDA layers + 7 MLA NoPE layers, layer 0 dense SwiGLU, layers 1–26 256-expert top-8 sigmoid MoE + 1 shared expert) through the shared component engine (D-107).

## 1. Root Cause Found and Fixed

The `attention.kda` v1 component (`src/components/kda.cc`), `attention.mla` v1 split-`k_b`/`v_b` + `nope` path (`src/components/mla.cc`), `KimiLinearMapping` (`src/spec/mappings/mla.cc`), and GGML CUDA KDA recurrence (`ggml.gated_delta_net` -> `gated_delta_net_cuda<128, KDA=true, snapshots=1>`) were already present, and GGUF import succeeded. However, serving refused to bind the imported artifact with:

```text
stored role format or extent differs from its source
```

**Cause:** `src/import/normalize.cc` applied component role unit-axis squeezes (`components::ImportTransform::squeeze_rank` / `squeeze_axes`) only inside `Assemble()` (the `IndexedSource` path for safetensors/MLX). The non-indexed GGUF normalization loop (`!assembled`) copied `tensor.format` verbatim into `plan.canonical_.tensors` without applying `RoleTransform`. In `Kimi-Linear-48B-A3B-Instruct-Q8_0`, `blk.{i}.ssm_a` is stored as 2D `[1, 32]` and `blk.{i}.ssm_conv1d_{q,k,v}.weight` as 3D `[4, 1, 4096]`. Because `components/step.cc` squeezes those shapes to `[32]` and `[4, 4096]` in memory while `index.json` retained the unsqueezed shapes, `runtime/component_bindings.cc` rejected `*resource.format != weight.format`.

**Fix (`src/import/normalize.cc`):** Extracted `ApplyRoleSqueeze()` and applied it in both `Assemble()` and the non-indexed GGUF normalization path (same payload bytes, canonical squeezed shape written to `index.json`).

## 2. Tests Added and Verified (`spark`, NVIDIA GB10, `~/src/llmp-f6kimi`)

| Check | Host / Job | Result |
| --- | --- | --- |
| `components_test --gtest_filter="*Kda*:*Mla*"` | `spark` / `f6kimi-build3` | **20/20 passed** (811 ms) |
| `spec_test --gtest_filter="*KimiLinear*"` | `spark` / `f6kimi-build3` | **1/1 passed** (1 ms) |
| `m35_qualification_test --gtest_filter="*AttentionKda*:*AttentionMla*"` | `spark` / `f6kimi-build3` | **2/2 passed** (10 ms) |
| `components_catalog_gpu_test --gtest_filter="...MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads"` | `spark` / `f6kimi-catgpu` | **1/1 passed** (137.2 s) |
| `import_normalize_test --gtest_filter="*KimiLinear*"` (`GgufRoleSqueezeAppliesToKimiLinearSsmTensors`) | `spark` / `f6kimi-ut2` | **1/1 passed** (1 ms) |
| `components_catalog_gpu_test --gtest_filter="...KdaProductionHeadDimAndMlaNoPeMatchFp64OnGpu"` (KDA `head_dim=128` prefill/decode verifying `ggml.gated_delta_net` + MLA NoPE split-`k_b`/`v_b` Q8_0 prefill/decode vs FP64 CPU reference) | `spark` / `f6kimi-ut2` | **1/1 passed** (344 ms) |
| `ctest -R "ImportNormalize|ImportWriter" -LE models` | `spark` / `f6kimi-imp-ctest` | **139/139 passed** (7.09 s) |
| `python3 tools/llmp_boundaries.py`, `python3 tools/llmp_headers.py`, `clang-format --dry-run --Werror`, `git diff --check` | workstation | **0 problems** |

## 3. Real-Weight Verification (`Kimi-Linear-48B-A3B-Instruct-Q8_0` on `spark`)

- **Staged checkpoint:** `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47` (`f6kimi-stage`, `rc 0`).
- **Imported artifact (`f6kimi-reimport`, `rc 0`):** `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07` (49 GiB store). Confirmed squeezed shapes in `index.json`: `blk.0.ssm_a` `[32]`, `blk.0.ssm_conv1d_{q,k,v}.weight` `[4, 4096]`.
- **Greedy coherence & plan inspection (`f6kimi-smoke3`, `--gpu-functional --mem 64G`, `rc 0`):**
  - Loaded 24,958 weight extents (52.36 GB, 59.16 GiB resident), CUDA graph recorded in 44 ms.
  - Turn 1 (`What is the capital of France? Answer in one sentence.`): `"The capital of France is Paris."` (stopped cleanly in 8 tokens).
  - Turn 2 (`Write a short Python function is_prime(n) that returns True if n is prime.`): coherent idiomatic Python `is_prime(n: int) -> bool` at **46.52 tok/s** decode.
  - Selected KDA/MoE kernels confirmed in `--debug-plans`: `ggml.gated_delta_net` (120), `ggml.ssm_conv` (360), `llmp.gdn.norm_gate` (120), `fused.mul_mat_id_glu` (156), `llmp.moe.ordered_combine` (154), `llmp.decode.vector.q8_0.ggml_blocks` (1358).
- **Real-weight teacher-forced logits sanity vs `llama.cpp v0.9.0` (`f6kimi-logits2`, `--gpu-functional --mem 64G`, `rc 0`):**
  - Prompt: first 128 tokens (127 targets) of `m3-reference-corpus.txt` (Kimi-Linear tokenizer).
  - Reference: `llmp-llamacpp-reference:20261107-v090` (`sha256:8472ec76…`, `llama.cpp v0.9.0 cd959bae`, `--n-batch 512 --n-ubatch 512 --flash-attn on`).
  - Candidate (`llmp-runtime`, chunk 512, F16 KV): PPL **32.2704** (NLL 3.47415) vs reference PPL **32.0151** (NLL 3.46621) -> **+0.797% PPL delta**, mean |ΔNLL| **0.0919** (max 0.5075 at pos 72), top-1 agreement **92.13%** (10 greedy mismatches: 9 near-ties within 0.5, 1 hard mismatch at pos 83 with ref gap 0.163), top-20 overlap **94.92%**.

## 4. Remaining for Full Quality & Speed Gate

1. **Full Q-gate (pre-registered):** 5-geometry `llama.cpp` self-variance on `short` (1,024 tokens) and `depth` (8,192+ tokens), pre-registered bounds, and native `llmp-runtime` comparison + 4-slot contamination check.
2. **Speed gate (`--gpu` exclusive):** Prefill (512 / 2K / 8K) and decode (C1 / C2 / C4) vs `llama-server` on GB10; note KDA currently uses `ggml.gated_delta_net` (non-chunked) for prefill — if 8K prefill trails `llama-server`, evaluate extending chunked/lanes GDN kernels to channelwise KDA gates (`g->ne[0] == 128`).
3. **Approval & matrix update:** Record `approvals.cc` entry, `docs/model-support.md` row, `docs/plan.md` / `docs/m35-schedule.md`, and `CHANGELOG.md` after full Q-gate + speed gate pass; run `-L models -R Import` and `ApprovalsModels` at merge/checkpoint.
