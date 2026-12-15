<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 16: `Encoding::kQ4_1` `VecQ` (`product.block32_q8`) Quality Gate

## Scope
- `product.block32_q8` (`NumericalChange::kQ8VectorReduction`) for `Encoding::kQ4_1` dense/GLU/sibling vector-reduction decode (`llmp.vecq.dense`, `llmp.vecq.glu`, `llmp.vecq.siblings`), `rows = 1..8`, `scope = kQ8ProductScope`, `incumbent_recipe = true`, `generalize_scope = true`.
- Measured on `spark-b` (`NVIDIA GB10`, `sm_121`, `48` SMs, 128 GiB unified LPDDR5X, driver `580.196.07`, CUDA `13.0`). Because `MinArchForNumericalChange(NumericalChange::kQ8VectorReduction) == 80`, this evidence joins all precision-equivalent Ampere+ CUDA devices (`sm_86`, `sm_90`, `sm_120`, `sm_121`).

## Matched End-to-End Quality Gate (`spark-b`, NVIDIA GB10 `sm_121`)
- **Baseline binary:** `~/src/llmp/build/spark-121a/src/runtime/llmp-runtime` (commit `f8889a67` / `4a09f4756` code, without `Encoding::kQ4_1` `product.block32_q8` receipt; `Q4_1` decode falls back from `llmp.vecq.*` to GGML `mul_mat_vec_q` + `quantize_q8_1`).
- **Treatment binary:** `~/llmp-d126-q41-8k/build/spark-121a/src/runtime/llmp-runtime` (with `kQ41Product` `product.block32_q8` receipt registered in `src/runtime/numerical_evidence.cc`).
- **Real `Q4_1` Models Exercised:**
  1. `Ternary-Bonsai-27B-PQ2_0` (`3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f`) + `Ternary-Bonsai-27B-dspark-Q4_1.gguf` (`ab9d977d932b1010420129e94d3b286a7c1d528e94c866856277b6107f8476f7`), `context = 8192`, `prefill_chunk = 4096`, `max_slots = 1`, `speculation = true` (job `d126-q41-bonsai3`, `--gpu-functional --mem 24G`).
  2. `GLM-5.3-Flash-EXL3-2.5bpw` (`33ab64b14f1b30b874836a58ab29a0024327d6eaf878f225372d33c52a00f476`) + `GLM-5.3-Flash-DFlash2` transcoded to `Q4_1` (`bb8cf288f2f1085091ace5c55c77b2f31a0daff601dc196ef7dda95f6b5745d4`, via `llmp import --component dflash2 --transcode q4_1`), `context = 16384`, `prefill_chunk = 8192`, `max_slots = 1`, `kv_cache_encoding = "fp8"`, `speculation = true` (job `d126-q41-glm53b`, `--gpu`).

### Plan Selection Verification (`--debug-plans`)

| Model / Drafter Artifacts | Arm | `max_missing_numerical_qualifications` | Missing Qualification Breakdown (across shapes) |
| --- | --- | ---: | --- |
| `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1` (`3fc02885` + `ab9d977d`) | Baseline | `12` | `36` `q8_vector_reduction:mul_mat`, `6` `q8_vector_reduction:fused.mul_mat_glu` |
| `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1` (`3fc02885` + `ab9d977d`) | Treatment | `0` | none |
| `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1` (`33ab64b1` + `bb8cf288`) | Baseline | `5` | `80` `q8_vector_reduction:mul_mat` |
| `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1` (`33ab64b1` + `bb8cf288`) | Treatment | `0` | none |

### Speculative Decoding Acceptance Parity (`serving final`, 6 × 128-token greedy requests = 768 completion tokens per arm)

| Model / Drafter | Arm | Speculative Units | Drafted | Accepted | Discarded | Accept Rate | Mean Accepted / Unit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1` | Baseline | `184` | `817` | `576` | `0` | `70.50%` | `3.130` |
| `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1` | Treatment | `184` | `820` | `576` | `0` | `70.24%` | `3.130` |
| `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1` | Baseline | `176` | `817` | `459` | `0` | `56.18%` | `2.608` |
| `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1` | Treatment | `187` | `855` | `470` | `0` | `54.97%` | `2.513` |

### 128-Token Greedy Chat Sanity (`temperature = 0`, `max_tokens = 128`)
- Prompts: `explain_vmm` (explicit CUDA VMM reservation vs physical backing allocation/mapping), `code_python` (`merge_intervals` + 3 asserts), and `tech_spec` (speculative decoding greedy vs temperature acceptance).
- `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1`: **100% exact character-for-character match** between baseline and treatment across all 3 prompts (`explain_vmm`: `592` chars, `code_python`: `537` chars, `tech_spec`: `583` chars).
- `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1`:
  - `explain_vmm`: **100% exact character-for-character match** (`603` chars).
  - `code_python`: identical prefix through char `185` (`"classic merge intervals algorithm"` vs `"standard algorithm"`), coherent and technically accurate across all 128 tokens on both arms.
  - `tech_spec`: identical prefix through char `98` (`"acceptance under"` vs `"acceptance rates under"`), coherent and technically accurate across all 128 tokens on both arms.

### Quick Decode Speed Check (1 warmup + 3 timed 128-token streaming runs, median)

| Model / Drafter | Baseline `ms/tok` | Baseline `tok/s` | Treatment `ms/tok` | Treatment `tok/s` | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Ternary-Bonsai-27B-PQ2_0` + `dspark-Q4_1` | `7.487` | `133.56` | `7.627` | `131.12` | `0.982×` |
| `GLM-5.3-Flash-EXL3-2.5bpw` + `DFlash2-Q4_1` | `30.284` | `33.02` | `30.225` | `33.08` | `1.002×` |

Note: `d126-q41-bonsai3` ran as `--gpu-functional` (non-exclusive) and `d126-q41-glm53b` ran as `--gpu` (exclusive, where all 3 timed runs improved on treatment: `33.02 → 33.08`, `44.01 → 44.25`, `23.71 → 24.35 tok/s`).

## Conclusion
- `Encoding::kQ4_1` passes the `product.block32_q8` (`NumericalChange::kQ8VectorReduction`, `rows = 1..8`) D-126 quality gate across both `Ternary-Bonsai-27B-PQ2_0 + dspark-Q4_1` and `GLM-5.3-Flash-EXL3-2.5bpw + DFlash2-Q4_1`:
  - `max_missing_numerical_qualifications` drops `12 → 0` on `dspark-Q4_1` and `5 → 0` on `DFlash2-Q4_1`.
  - Speculative draft acceptance stays tightly matched (`3.130` vs `3.130` accepted/unit on `dspark-Q4_1`; `2.608` vs `2.513` accepted/unit on `DFlash2-Q4_1`, `0` discarded on both).
  - Greedy 128-token outputs are 100% character-for-character identical on 3/3 `dspark-Q4_1` prompts and 1/3 `DFlash2-Q4_1` prompts (with coherent, semantically equivalent phrasing on the remaining 2/3).
- Registered as `kQ41Product` in `src/runtime/numerical_evidence.cc`.
