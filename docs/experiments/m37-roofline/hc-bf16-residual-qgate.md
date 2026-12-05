<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-126 Quality & Performance Gate: BF16 Internal Hyper-Connection Residual Carry (`hc.sigmoid_bf16_residual_carry`)

- **Date:** 2026-12-04
- **Host / Device:** `spark` (`spark-c4e2`, NVIDIA GB10, `sm_121a`, 48 SMs, 128 GiB unified LPDDR5X)
- **Base Commit:** `e03df7ca` (branch `m37/w31a-gb10-hc-false-mem-limit`)
- **Numerical Change:** `ir::NumericalChange::kBf16ResidualCarry`
- **Component Site:** `hc.mix` (`mix = "sigmoid"`, `semantic = "hc.sigmoid_bf16_residual_carry"`, anchor `FusedKind::kHcPrep`, origin `Op::kRmsNorm`, role `"norm"`, encoding `F32`)
- **Scope:** Compacting internal 4-stream HC residual buffers (`streams`, `[width, 4, T]`) between `HcPrep` / `MoeCombineHcPrep` / `MoeCombineHc` / `HcCombine` steps from `F32` to `BF16` while preserving full `F32` arithmetic inside every kernel and leaving graph outputs, kept tensors, partial views, and external consumers in `F32`.

## Quality Gate (F32 HC Residual vs BF16 HC Residual, `w31a-qgate7`, `--gpu-functional --mem 96G`)

Both arms ran the identical binary build with `kBf16ResidualCarry` excluded (`llmp-runtime.f32`) vs included (`llmp-runtime`), on `context = 4096`, `max_slots = 1`, `kv_cache_encoding = "f16"`.

### 1. `qwen3.8-flash-next-modelopt` (NVFP4, artifact `3d39c0923f2418aaefd4aa2cebe7dbe09bfac67ea7a238d5ea44103012dabc58`)

- **Prefill (`echo=true`, `N = 193` tokens, technical prose + Python code):**
  - `NLL (F32)` = `1.675137`, `NLL (BF16)` = `1.679691` → **`|ΔNLL| = 0.004554`**
  - `PPL (F32)` = `5.3395`, `PPL (BF16)` = `5.3639` → **`ΔPPL = +0.4564%`**
  - `mean |Δlogprob|` = `0.189466`, `max |Δlogprob|` = `2.166233`
  - Top-1 argmax agreement: **`174 / 193` (`90.16%`)**
- **Decode (`temperature = 0.0`, `max_tokens = 48`, 3 chat prompts):**
  - **Prompt 0 (factual QA):** Content exact match **`7 / 7`** (`"The capital of France is Paris."`), `NLL (F32) = 0.00402`, `NLL (BF16) = 0.00705`, **`|ΔNLL| = 0.00303`**.
  - **Prompts 1 & 2 (Python coding & systems explanation):** Coherent reasoning matching the F32 baseline prefix.
- **Verdict:** **PASS** (`|ΔNLL| = 0.004554 < 0.01`, `ΔPPL = +0.46% < 1.0%`, exact factual content match).

### 2. `qwen3.8-flash-next-mlx` (MLX 4-bit, artifact `ca7235082cef409929aaef4db3f1418f0d0ca40ba8b9dba5ba2a80afb29c41ed`)

- **Note on `e03df7ca` baseline state:** On `e03df7ca`, the F32 baseline itself produced `NLL = 10.603971` (`PPL = 40294.5106`) and degenerate 1-token chat outputs (`":"`, `"-"`) on this artifact. With BF16 HC residual carry enabled, prefill `NLL = 9.985971` (`PPL = 21719.6111`, `-46.10%` PPL). Recorded here for full provenance; quality qualification originally rested on the healthy `qwen3.8-flash-next-modelopt` NVFP4 checkpoint above.
- **Re-verification at `b55b3c84` (`spark-b`, `w40d-q38mlx-qprobe` vs TensorFold 0.6.6 `w40d-tf-qprobe`, `--gpu-functional`):** Subsequent M3.7 MLX/runtime fixes resolved the `e03df7ca` MLX baseline issue completely. At `b55b3c84` with BF16 HC residual carry enabled (`context = 4096`, `max_slots = 1`, `kv_cache_encoding = "f16"`):
  - **Prefill (`echo=true`, `N = 146` tokens, technical prose + Python code):** `NLL = 1.429369`, **`PPL = 4.1761`**.
  - **Chat decode (`temperature = 0.0`, `max_tokens = 64`):** Prompt 0 (`"What is the capital of France? Answer in one short sentence."`) produces `"The capital of France is Paris."` (`finish_reason = "stop"`) with reasoning and content matching independent reference `TensorFold 0.6.6 (cb2ebf0)` **character-for-character**; prompts 1 & 2 produce coherent reasoning and completions.

## Performance Verification (Matched Interleaved ABBA, `A1 -> B1 -> B2 -> A2`, `--gpu`, `--ignore-eos`, `depths=8192`, `cells=1,2,4`, `gen=64`)

Measured on `spark` combining `llmp.moe.combine_hc_prep` fusion + BF16 internal HC residual carry:

| Model | Cell | Baseline A mean | Optimized B mean | Ratio | Delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen3.8-flash-next-modelopt` | `prefill_8k` | `3232.04 tok/s` | `3429.29 tok/s` | `1.0610×` | **`+6.10%`** |
| `qwen3.8-flash-next-modelopt` | `decode_8k` | `28.28 tok/s` | `28.27 tok/s` | `0.9996×` | `-0.04%` |
| `qwen3.8-flash-next-modelopt` | `c1_wall_tok_s` | `24.08 tok/s` | `24.30 tok/s` | `1.0092×` | `+0.92%` |
| `qwen3.8-flash-next-modelopt` | `c2_wall_tok_s` | `36.31 tok/s` | `36.45 tok/s` | `1.0041×` | `+0.41%` |
| `qwen3.8-flash-next-modelopt` | `c4_wall_tok_s` | `51.93 tok/s` | `52.85 tok/s` | `1.0176×` | **`+1.76%`** |
| `qwen3.8-flash-next-mlx` | `prefill_8k` | `2785.44 tok/s` | `2917.22 tok/s` | `1.0473×` | **`+4.73%`** |
| `qwen3.8-flash-next-mlx` | `decode_8k` | `47.11 tok/s` | `47.39 tok/s` | `1.0060×` | `+0.60%` |
| `qwen3.8-flash-next-mlx` | `c1_wall_tok_s` | `31.03 tok/s` | `31.50 tok/s` | `1.0151×` | `+1.51%` |
| `qwen3.8-flash-next-mlx` | `c2_wall_tok_s` | `44.48 tok/s` | `44.88 tok/s` | `1.0090×` | `+0.90%` |
| `qwen3.8-flash-next-mlx` | `c4_wall_tok_s` | `59.82 tok/s` | `60.80 tok/s` | `1.0164×` | **`+1.64%`** |
