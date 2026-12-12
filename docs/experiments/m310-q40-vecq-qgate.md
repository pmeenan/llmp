<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.10: `Encoding::kQ4_0` `VecQ` (`product.block32_q8`) Quality Gate

## Scope
- `product.block32_q8` (`NumericalChange::kQ8VectorReduction`) for `Encoding::kQ4_0` dense/GLU/sibling vector-reduction decode (`llmp.vecq.dense`, `llmp.vecq.glu`, `llmp.vecq.siblings`), `rows = 1..8`, `scope = kQ8ProductScope`, `incumbent_recipe = true`, `generalize_scope = true`.
- Measured on workstation discrete GPU `sm_86` (`NVIDIA GeForce RTX 3080 Ti`, `80` SMs, driver `595.112.07`, CUDA `13.2`). Because `MinArchForNumericalChange(NumericalChange::kQ8VectorReduction) == 80`, this evidence joins all precision-equivalent Ampere+ CUDA devices (`sm_86`, `sm_90`, `sm_120`, `sm_121`).

## Matched End-to-End Quality Gate (`RTX 3080 Ti sm_86`)
- **Baseline binary:** `/home/pmeenan/src/llmp/build/native-sm86/src/runtime/llmp-runtime` (HEAD `998c483a`, without `Encoding::kQ4_0` `product.block32_q8` receipt; `Q4_0` decode falls back from `llmp.vecq.*` to GGML `mul_mat_vec_q` + `quantize_q8_1`).
- **Treatment binary:** worktree `build/native-sm86/src/runtime/llmp-runtime` (with `Encoding::kQ4_0` `product.block32_q8` receipt registered in `src/runtime/numerical_evidence.cc`).
- **Config:** `context = 2048`, `max_slots = 1`, `speculation = false`, `history_rows = 0`, `wave_form = "plain"`.

### Plan Selection Verification (`--debug-plans`, `prefill_chunk = 1`)

| Model / Artifact | Arm | `llmp.vecq.dense` | `llmp.vecq.glu` | `llmp.vecq.siblings` | `max_missing_numerical_qualifications` |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-q4_0` (`bda98283...`) | Baseline | `4` | `0` | `0` | `84` |
| `qwen3-0.6b-q4_0` (`bda98283...`) | Treatment | `552` | `112` | `112` | `0` |
| `gemma4-12b-qat-q4_0` (`15707aa0...`) | Baseline | `4` | `0` | `0` | `144` |
| `gemma4-12b-qat-q4_0` (`15707aa0...`) | Treatment | `932` | `384` | `192` | `0` |

### Teacher-Forced Decode-Mode Scoring (`prefill_chunk = 1`, `/v1/completions` `echo=true, logprobs=5` on `docs/runtime-serving.md` prefix)

| Model / Artifact | Scored Tokens | Baseline `pf1` PPL | Treatment `pf1` PPL | Rel PPL Delta | Baseline `pf512` Ref PPL | Top-1 Agreement | Top-1 Mean `\|Δlp\|` | Target Mean `\|Δlp\|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-q4_0` (`bda98283...`) | `320` | `76.000081` | `75.723978` | `-0.3633%` | `76.455293` | `308 / 320` (`96.25%`) | `0.03178` | `0.05364` |
| `gemma4-12b-qat-q4_0` (`15707aa0...`) | `344` | `616.841684` | `593.320372` | `-3.8132%` | `592.929586` | `307 / 344` (`89.24%`) | `0.14204` | `0.48063` |

Note: On `gemma4-12b-qat-q4_0`, the `llmp.vecq` treatment (`593.320372`) tracks the high-precision `prefill_chunk = 512` reference (`592.929586`, `+0.0659%` delta) much more closely than the baseline GGML `mul_mat_vec_q` `pf1` path (`616.841684`, `+4.0329%` above `pf512`).

### 128-Token Greedy Chat Sanity (`temperature = 0`, `max_tokens = 128`, `prefill_chunk = 512`)
- Prompts: `explain_vmm` (explicit CUDA VMM reservation vs physical backing allocation/mapping) and `code_python` (`merge_intervals` + 3 asserts).
- `gemma4-12b-qat-q4_0`: **100% exact character-for-character match** between baseline and treatment on both `explain_vmm` (`691` chars) and `code_python` (`459` chars); both outputs are coherent and technically accurate.
- `qwen3-0.6b-q4_0`: identical prefix through the first ~50 tokens on both prompts with minor phrasing divergence thereafter; both arms produce coherent, on-topic reasoning across all 128 tokens.

### Quick Decode Speed Check (`prefill_chunk = 512`, 1 warmup + 3 timed 128-token streaming runs, median)

| Model | Baseline `ms/tok` | Baseline `tok/s` | Treatment `ms/tok` | Treatment `tok/s` | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen3-0.6b-q4_0` | `1.405` | `711.98` | `1.274` | `785.00` | `1.103×` |
| `gemma4-12b-qat-q4_0` | `10.892` | `91.81` | `10.834` | `92.30` | `1.005×` |

## Conclusion
- `Encoding::kQ4_0` passes the `product.block32_q8` (`NumericalChange::kQ8VectorReduction`, `rows = 1..8`) quality gate across both `qwen3-0.6b-q4_0` and `gemma4-12b-qat-q4_0`: perplexity improves relative to the baseline `mul_mat_vec_q` path (`-0.3633%` on `qwen3-0.6b-q4_0`, `-3.8132%` on `gemma4-12b-qat-q4_0`, matching `pf512` within `+0.0659%`), greedy 128-token outputs are coherent (100% exact match on `gemma4-12b-qat-q4_0`), `missing_numerical_qualifications` drops to `0`, and decode throughput improves (`1.103×` on `qwen3-0.6b-q4_0`, `1.005×` on `gemma4-12b-qat-q4_0`).
- Registered in `src/runtime/numerical_evidence.cc`.
