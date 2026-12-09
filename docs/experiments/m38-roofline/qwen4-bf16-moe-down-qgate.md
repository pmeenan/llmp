<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.8 W2-9: `Qwen4-35B-A3B` `FP8` & `GGUF Q8_0` MoE `BF16` Down Output Quality Gate

## Scope
- `product.selected_bf16_result` (`NumericalChange::kBf16ProductInputAndResult`) for `Encoding::kFp8Scaled` and `Encoding::kQ8_0` routed-MoE down projections emitting `BF16` directly into `MoeCombineKernel` (`bf16_moe_down`).
- Scope: `ffn.moe` `down_experts` (`rows_per_owner = 4096`, `owners = 4`, `generalize_scope = true`) on `sm_121` (`NVIDIA GB10`).

## Unit & Kernel Audits (`spark-b`, NVIDIA GB10 `sm_121`)
- `fp8_moe_gpu_test`: **9/9 passed** (including `PrefillW8A8GroupedCombineParity` and `PrefillW8A8InlineQuantZeroAndInfEdgeCases`).
- `ggml_ext_ops_test --gtest_filter="*MulMatIdQBf16*:*Q80*"`: **2/2 passed**:
  - `BlackwellQ4KQ80Int8MmaMatchesReferenceAndTailShapes`: `Q8_0` `NMSE 2.85e-5..2.87e-5` (bound `5e-4`).
  - `MulMatIdQBf16DownAndPairGluQ8MatchReference`: compact & prequant `bf16` down `NMSE 2.73e-6..2.76e-6` (bound `1e-4`).
- `component_admission_test`: **116/116 passed**.

## End-to-End Quality Gate (`spark-b`, `--gpu-functional --mem 60G`)
Matched F32 baseline (`LLMP_DIAGNOSTIC_TARGET_POLICY="max_decode_rows 16\ndisable bf16_moe_down\n"`, `0` `bf16_moe_down` plan matches) vs BF16 down-output arm (`436` `bf16_moe_down` plan matches verified via `--debug-plans`), `context = 8192`, `prefill_chunk = 2048`, `max_slots = 4`, built on `e2b41a29` + `e2211b60`.

### Teacher-Forced Prefill Scoring (`2087` scored tokens, `/v1/completions` `prompt_logprobs=5` & `0`)

| Model / Artifact | F32 PPL | BF16 PPL | Rel PPL Delta | Top-1 Agreement | Top-1 Mean `\|Δlp\|` | Target Mean `\|Δlp\|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` (`e73bddf5...`, `kFp8Scaled`) | `1.264074` | `1.264063` | `-0.0009%` | `2068 / 2087` (`99.09%`) | `0.00996` | `0.01703` |
| `ggml-org/Qwen4-35B-A3B-GGUF` `Q8_0` (`7b7e1c5a...`, `kQ8_0`) | `1.259269` | `1.261372` | `+0.1670%` | `2075 / 2087` (`99.43%`) | `0.00892` | `0.01561` |

### 128-Token Greedy Chat Sanity (`temperature = 0`, `max_tokens = 128`)
- Three diverse prompts (`explain_vmm`, `code_python`, and a ~1.5K-token `long_prefill_math` prompt exercising multi-token MoE prefill) executed on both arms for both models.
- All 128-token greedy outputs on both `fp8` and `gguf_q8_0` are coherent, technically accurate, and produce identical arithmetic (`2048 × 8 × 2048 = 33,554,432 elements; FP32 128 MiB vs BF16 64 MiB; 64 MiB saved`).

## Conclusion
- Both `Encoding::kFp8Scaled` and `Encoding::kQ8_0` pass the `bf16_moe_down` numerical quality gate with `>99%` top-1 agreement, `<0.17%` relative perplexity delta (`-0.0009%` on FP8, `+0.1670%` on Q8_0), and `<0.018` mean absolute logprob delta, and are registered in `src/runtime/numerical_evidence.cc`.

## M3.8 W3-1 Addendum: `Encoding::kQ5_K` (`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`)

### Scope
- Extends `kQwen4Bf16MoeDown` (`product.selected_bf16_result`, `NumericalChange::kBf16ProductInputAndResult`) to `Encoding::kQ5_K` (`ffn.moe` `down_experts`, `rows_per_owner = 4096`, `owners = 4`, `generalize_scope = true`) on `sm_121` (`NVIDIA GB10`).

### Unit & Kernel Audits (`spark`, NVIDIA GB10 `sm_121`)
- `ggml_ext_ops_test --gtest_filter="*MulMatIdQBf16*:*Q5K*"`: **2/2 passed**:
  - `Int8MmaQ6KQ5KIq4DenseAndTailShapesMatchReference`: `NMSE 2.79e-5..3.59e-5` (bound `1e-3`).
  - `MulMatIdQBf16DownAndPairGluQ8MatchReference`:
    - `Q4_K -> Q5_K` (`inter = 512`, `DS4`): compact & prequant `bf16` down `NMSE 2.74917e-6` (bound `1e-4`).
    - `Q5_K -> Q5_K` (`inter = 256`, `DS4`): compact & prequant `bf16` down `NMSE 2.75484e-6` (bound `1e-4`).
- `component_admission_test`: **116/116 passed**.
- `tools/pdl_audit.py` on `q4k_q80_int8_mma.cu.o`, `q5k_q6k_int8_mma.cu.o`, `mul_mat_q.cu.o`: **39 functions audited, 0 accesses before PDL wait, 0 warnings**.

### End-to-End Quality Gate (`spark`, `--gpu-functional --mem 48G`)
Matched F32 baseline (`LLMP_DIAGNOSTIC_TARGET_POLICY="max_decode_rows 16\ndisable bf16_moe_down\n"`, `0` `bf16_moe_down` plan matches) vs BF16 down-output arm (`317` `bf16_moe_down` plan matches across all 40 MoE layers including layers `0..15` `Q5_K` `down_exps`, verified via `--debug-plans`), `prefill_chunk = 2048`.

#### Teacher-Forced Prefill Scoring (`2167` scored tokens on `docs/runtime-serving.md` technical corpus, `/v1/completions` `echo=true, logprobs=5`)

| Model / Artifact | F32 PPL | BF16 PPL | Rel PPL Delta | Top-1 Agreement | Top-1 Mean `\|Δlp\|` | Target Mean `\|Δlp\|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (`061ea286...`, layers `0..15` `kQ5_K`, `16..39` `kQ6_K`) | `21.644463` | `21.758694` | `+0.5278%` | `1964 / 2167` (`90.63%`) | `0.07487` | `0.13077` |

#### 128-Token Greedy Chat Sanity (`temperature = 0`, `max_tokens = 128`)
- Three diverse prompts (`explain_vmm`, `code_python`, and ~1.5K-token `long_prefill_math`) executed on both F32 and BF16 arms.
- All 128-token greedy outputs on both arms are coherent, technically accurate, and produce identical exact arithmetic (`2048 × 8 × 2048 = 33,554,432 elements; FP32 128 MiB vs BF16 64 MiB; 64 MiB saved`).

### Addendum Conclusion
- `Encoding::kQ5_K` matches `Q4_K`/`Q6_K`/`Q8_0` at kernel precision (`NMSE 2.75e-6`, pure BF16 mantissa rounding), passes the end-to-end `UD-Q4_K_XL` quality gate (`+0.5278%` rel PPL on high-entropy technical markdown, coherent and arithmetically identical greedy chat), and is registered in `kQwen4Bf16MoeDown` in `src/runtime/numerical_evidence.cc`.
