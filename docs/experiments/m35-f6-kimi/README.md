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

## 4. Full Pre-Registered Quality Gate (`spark`, `--gpu-functional --mem 64G`, 2026-11-22)

Pre-registration: [qgate-prereg.json](qgate-prereg.json), [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json).
Corpus: `m3-reference-corpus.txt` (`55381941…`), tokenized once with Kimi-Linear's tokenizer (no BOS):
- **short:** first 1,024 IDs (1,023 targets, `prompts-short.json` `42da2e79…`)
- **depth:** first 9,216 IDs (9,215 targets, `prompts-depth.json` `80ee88af…`)

### 4a. Reference Self-Variance (`llama.cpp v0.9.0`, job `kimigate-ref`, `rc 0`)

`llmp-llamacpp-reference:20261107-v090` (`sha256:8472ec76…`, `llama.cpp v0.9.0 cd959bae b12110`) across 5 geometries (`512`, `b8`, `b64`, `b2048`, `faoff`), 20 ordered pairs per phase:

| Phase | Reference PPL (`512` / range) | Worst hard | Worst mean \|ΔNLL\| | Worst \|PPL Δ%\| | Derived bounds (`hard` / `mean` / `\|PPL\|%`) |
| --- | --- | --- | --- | --- | --- |
| `short` (1,023 targets) | 16.9808 (16.8010–17.0252) | 5 | 0.08595 | 1.3342% | **15** / **0.108** / **2.6685%** |
| `depth` (9,215 targets) | 20.4594 (20.4462–20.4885) | 13 | 0.07145 | 0.2068% | **39** / **0.090** / **2.0000%** |

### 4b. Native Q-Gate & 4-Slot Contamination (`llmp-runtime`, job `kimigate-nat`, `rc 0`)

Native `llmp-runtime` (`~/src/llmp/build/spark-native/src/runtime/llmp-runtime`, `sha256:f81e5352…`, 1 slot, chunk 512, F16 K/V, `--context 10240`):
- **`short`:** PPL **16.9913** (NLL 2.83270) — **passes all 5 geometries:**
  - `vs-512`: PPL **+0.0613%**, mean \|ΔNLL\| **0.06260** (max 0.77243), **0** hard (39 near-ties), top-1 **96.19%**, top-20 **95.72%**
  - `vs-b8`: PPL **+1.1323%**, mean \|ΔNLL\| **0.08164**, **5** hard (48 near-ties)
  - `vs-b64`: PPL **+0.1799%**, mean \|ΔNLL\| **0.07440**, **2** hard (43 near-ties)
  - `vs-b2048`: PPL **−0.1993%**, mean \|ΔNLL\| **0.07697**, **2** hard (51 near-ties)
  - `vs-faoff`: PPL **+0.6328%**, mean \|ΔNLL\| **0.06965**, **0** hard (31 near-ties)
- **`depth`:** PPL **20.4869** (NLL 3.01979) — **passes all 5 geometries:**
  - `vs-512`: PPL **+0.1346%**, mean \|ΔNLL\| **0.06065** (max 1.05722), **1** hard (322 near-ties), top-1 **96.49%**, top-20 **96.03%**
  - `vs-b8`: PPL **−0.0075%**, mean \|ΔNLL\| **0.07048**, **11** hard (360 near-ties)
  - `vs-b64`: PPL **−0.0078%**, mean \|ΔNLL\| **0.06562**, **6** hard (326 near-ties)
  - `vs-b2048`: PPL **+0.1884%**, mean \|ΔNLL\| **0.06630**, **9** hard (336 near-ties)
  - `vs-faoff`: PPL **+0.1990%**, mean \|ΔNLL\| **0.06280**, **4** hard (307 near-ties)
- **4-slot contamination (`contamination.py`, 4 slots, `--context 4096 --chunk 4096`):** **PASS** — identical 128-token greedy outputs across arrival orders `(0,1,2,3)` vs `(3,1,0,2)` (4/4), identical across 4× same-prompt batch (4/4), and **0.0** mean/max \|ΔNLL\| solo vs batched teacher-forced for all 4 prompts.

## 5. Speed Gate (`spark`, `--gpu` exclusive, job `kimigate-spd`, `rc 0`, 2026-11-22)

Folded ABBA timing job with page cache dropped between arms (`llmp-drop-caches`). Comparator: `llama-server` (`llmp-llamacpp-reference:20261107-v090`, `-ngl 999 -fa on -ctk f16 -ctv f16`). Native `speed` used `--chunk 2048 --context 16384` (note: default `--chunk 0` / 4096 rows at `--context 16384` failed startup with `mul_mat operands beyond the selected implementation's indexing or grid` because `4096 × 16384 × 32 == 2^31`; job `kimigate-spd` ticket 3278); `batch` used `--chunk 2048 --context 4096` (`llama-server -c 6144 -np 4`).

| Cell | `llmp-runtime` | `llama-server v0.9.0` | Ratio (`native / ref`) | Verdict (D-085 ≥ 0.909x) |
| --- | --- | --- | --- | --- |
| 8K Prefill (tok/s, 3 repeats × 2 arms) | 1,210.2–1,218.4 (med **1,215.7**) | 1,462.6–1,472.3 (med **1,467.4**) | **0.828x** (−17.2%) | **FAIL** (needs chunked KDA prefill) |
| 8K-depth Decode slope (tok/s, 128→512) | 35.86–37.23 (med **36.33**) | 52.46–55.72 (med **54.13**) | **0.671x** (−32.9%) | **FAIL** (needs MLA 8K decode opt) |
| Batch C1 Decode / Wall (1K prompt, 128 gen) | **53.90** tok/s / **3.017** s | **54.56** tok/s / **3.071** s | **0.988x** (wall **1.018x**) | **PASS** (`greedy_ok: true`) |
| Batch C2 Decode / Wall (1K prompt, 128 gen) | **69.47** tok/s / **4.932** s | **70.35** tok/s / **5.082** s | **0.988x** (wall **1.030x**) | **PASS** (`greedy_ok: true`) |
| Batch C4 Decode / Wall (1K prompt, 128 gen) | **82.72** tok/s / **8.691** s | **84.93** tok/s / **8.897** s | **0.974x** (wall **1.024x**) | **PASS** (`greedy_ok: true`) |

Peak memory drop (`MemAvailable`): `llmp-runtime` 111.5–112.3 GiB (`speed`) / 105.0–105.1 GiB (`batch`) vs `llama-server` 51.2–51.4 GiB (`speed`) / 51.4–51.8 GiB (`batch`).

## 6. Next Steps

1. **Speed gaps to close before approval:**
   - **8K prefill (0.828x):** KDA currently uses non-chunked `ggml.gated_delta_net` for prefill; extend chunked/lanes GDN kernels to channelwise KDA gates (`g->ne[0] == 128`).
   - **8K-depth decode (0.671x):** C1 (1K-depth) decode is 53.90 tok/s (0.988x parity), but 8K-depth decode drops to 36.32 tok/s while `llama-server` stays at 54.13 tok/s — profile the 7 MLA NoPE layers at 8K context.
2. **Approval & matrix update:** Record `approvals.cc`, `docs/model-support.md`, `docs/plan.md` / `docs/m35-schedule.md`, and `CHANGELOG.md` after the speed gaps are closed.
