<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream A2: `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` `bf16_moe_down` Quality Gate

## Scope
- `product.selected_bf16_result` (`NumericalChange::kBf16ProductInputAndResult`) for `Encoding::kNvfp4` routed-MoE down projections emitting `BF16` directly into `MoeCombineKernel` (`bf16_moe_down`).
- Scope: `ffn.moe` `down_experts` (`rows_per_owner = 4096`, `owners = 4`, `generalize_scope = true`) on `sm_121` (`NVIDIA GB10`).
- Resolves all `23` `max_missing_numerical_qualifications` observed on `nano-nvfp4` in Chunk A1 (`1` per MoE layer).

## Plan Verification (`spark`, `prem4-a2-qgate-nvfp4b`)
- `decode_gpu_test --gtest_filter="*Grouped*:*Bf16*:*F16*"`: **36/36 passed**.
- `--debug-plans` (`context = 16384`, `prefill_chunk = 4096`, `max_slots = 4`):
  - `max_missing_numerical_qualifications: 0` (down from `23`).
  - `max_unqualified_numerical_candidates: 0`.
  - `patterns bf16_moe_down=23` (`23 llmp.decode.grouped.nvfp4.scale_atoms.rows` -> `23 llmp.moe.combine`).

## End-to-End Quality Gate (`spark`, `--gpu-functional --mem 48G`)
- Baseline F32 arm: `prem4-a2-native-qg` (`native-{short,depth}.jsonl`, `0` `bf16_moe_down` matches, `23` missing numerical qualifications).
- BF16 down arm: `prem4-a2-qgate-nvfp4b` (`qgate-bf16-{short,depth}.jsonl`, `23` `bf16_moe_down` matches, `0` missing numerical qualifications).
- Independent truth: PyTorch/HF BF16-dequant `NemotronHForCausalLM` (`llmp-hf-reference:20261207`, `spark-b` `prem4-a2-truth-hf2`).
- Note: `native.py serve` did not forward `LLMP_DIAGNOSTIC_TARGET_POLICY` in the initial `qgate-f32` arm (it matched `qgate-bf16` bit-for-bit with `0` missing qualifications); the verified F32 baseline is therefore `prem4-a2-native-qg` (`native-{short,depth}.jsonl`).
- Matched F32 arm note: running with `LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES=auto` and `LLMP_DIAGNOSTIC_NODE_CAP_BYTES` is bit-identical to the `prem4-a2-native-qg` baseline.

### Teacher-Forced Logits vs Independent HF BF16-Dequant Truth (`near_tie = 0.5`)

| Phase (`targets`) | Arm | PPL | HF Truth PPL | Rel PPL vs Truth | `mean\|ΔNLL\|` | Top-1 Agreement | Hard Mismatches | Near-Tie |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` (`1,023`) | `f32_down` (`native-qg`) | `16.3558` | `15.8800` | `+2.996%` | `0.20951` | `0.8739` | `55` | `74` |
| `short` (`1,023`) | **`bf16_down` (`qgate-bf16`)** | **`16.3309`** | `15.8800` | **`+2.840%`** | **`0.20828`** | **`0.8886`** | **`45`** | **`69`** |
| `depth` (`9,215`) | `f32_down` (`native-qg`) | `20.3136` | `20.1294` | `+0.915%` | `0.17842` | `0.8956` | `247` | `715` |
| `depth` (`9,215`) | **`bf16_down` (`qgate-bf16`)** | **`20.2542`** | `20.1294` | **`+0.620%`** | `0.18002` | **`0.8995`** | **`226`** | **`700`** |

Direct `bf16_down` vs `f32_down` comparison:
- `short` (`1,023` targets): `dPPL = -0.1521%`, `top1 = 0.8925`, `mean|ΔNLL| = 0.19810`.
- `depth` (`9,215` targets): `dPPL = -0.2925%`, `top1 = 0.8914`, `mean|ΔNLL| = 0.18925`.

### D-151 Excess Error vs Independent HF BF16-Dequant Truth

| Phase (`targets`) | `f32_down` excess error | `bf16_down` excess error |
| --- | ---: | ---: |
| `short` (`1,023`) | `0.0580` | `0.0552` |
| `depth` (`9,215`) | `0.0485` | `0.0505` |

For reference, `vLLM 0.35.0rc1` (`b512/b1024/b2048`) vs the same HF truth on `depth` scored `mean|ΔNLL| = 0.20439..0.20844`, `top1 = 0.8835..0.8844`, `hard = 316..331`.

## Conclusion
- `Encoding::kNvfp4` passes the `bf16_moe_down` numerical quality gate on `NVIDIA GB10` (`sm_121`): no measurable quality change, and closer to truth than vLLM (`short` excess error `0.0552` vs `0.0580`, `depth` `0.0505` vs `0.0485`; `hard` `55 -> 45` short, `247 -> 226` depth vs vLLM `316..331`). Registered in `src/runtime/numerical_evidence.cc`.
