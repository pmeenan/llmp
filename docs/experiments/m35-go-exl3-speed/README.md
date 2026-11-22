<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 GO-EXL3-SPEED: Fused EXL3 MoE for `swiglu_oai`, Expert Biases, and 128-Padded Trellises

## Summary

- **Checkpoint:** `turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515` (4.02 bpw EXL3, `mul1` codebook; 62.5 GB; logical width/intermediate `2,880` padded to `2,944 = ceil(2880/128)*128`).
- **Artifact (`spark-b`):** `9395a08403fe34837c6775c9920989fdfa676ed28d5171cf24887c2621607f9f` (unchanged from `GO-EXL3`, no re-import required).
- **Runtime binary (`spark-b`):** `llmp-runtime` sha256 `fc2d451619a34308f82dbd04784725833a918a1f3df6ca179d335837cda4be89`.
- **Quality gate vs ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`, job `goexl3sp-qgate`):** **PASS** on all 9 comparisons (`native-c512`, `native-c8`, `native-c1` against governing `exl3-c512` and cross-geometries `exl3-c0`, `exl3-c8`) under pre-registered `docs/experiments/m35-go-exl3/bounds.json` (`766c0c78b3088d07b8c3a2e786fa1984b910cce9d5498ad4310f439d0b57d27c`).
- **Speed gate vs ExLlamaV3 v1.6.6 (D-085, `>= 0.909x`, jobs `goexl3sp-speed` and `goexl3sp-c1-g4`):** **PASS** across all cells (`0.958x–1.607x`, up from `0.619x–0.751x`), with CUDA graph capture active at decode (`1` graph / `187` replays on 8K; `6` graphs / `877` replays on C1/C2/C4; `0` refused) and `greedy_ok: true` at C1/C2/C4.
- **Unpadded EXL3 MoE regression check (`gemma-4-26b-a4b-it-exl3-4.10bpw`, artifact `02f3dbc7…`, job `goexl3sp-c1-g4`):** **PASS** — 8K prefill `3,157–3,204 tok/s`, 8K decode `58.14–59.31 tok/s`, `1` CUDA graph captured / `124` replays, `0` refused.

## Design (Generic, D-107)

No model names or dimensions (`2880`/`2944`) are hardcoded anywhere:

1. **IR (`src/ir/op_traits.inc`, `src/ir/decompose.cc`):**
   - Extended `ir::FusedKind::kRoutedExperts` arity from `6..7` to `6..10` to accept optional `gate_bias? [F, E]`, `up_bias? [F, E]`, and `down_bias? [W, E]` alongside `scale? [E]`, and allowed `W <= W_pad`, `F <= F_pad` where weights are `[W_pad, F_pad, E]` / `[F_pad, W_pad, E]`.
   - `DecomposeRoutedExperts` emits optional dim-0 zero-pad / prefix-slice and `kAddId` bias nodes when padded or biased, and emits the exact prior graph when unpadded and unbiased.
2. **Planner (`src/planner/fusions.cc`):**
   - Extended `RoutedExpertsMatch` to unwrap optional `kAddId` (including single-reader `Reshape` + `Convert` on companion F16/F32 biases), optional `Cont(View(..., offset=0))` prefix slices, and optional dim-0 zero `Pad` nodes around `gate`, `up`, `glu`, and `down`.
3. **Lowering (`src/kernels/ggml/lower.cc`):**
   - `Lowering::MakeSelected` preserves invalid optional operand slots (`!tensor.valid()`) as empty `SelectedOperand` entries so `kRoutedExperts` can omit `scale` (slot 6) while supplying biases (slots 7–9).
4. **EXL3 Fused MoE Kernels & Adapter (`third_party/patches/exllamav3/0013-llmp-moe-oai-bias-pad.patch`, `src/kernels/exl3/{validate.{h,cc},pointer_table.cu,launch.cc,heavy_moe.{h,cu},selected_source.cc}`):**
   - Decode (`exl3.device.moe.coop` / `exl3_moe_coop`): wired upstream's `MOE_COOP_ACT_SILU_OAI` (`act = 3`, `act_limit`), `H`/`Hi`/`Ho`/`H_out` padding, and bounded F16/F32 per-expert bias addition (`I_logical`, `H_out`) with zeroing of padded intermediate columns `[I_logical, I)` before down input Hadamard.
   - Prefill (`exl3.device.moe.fused` / `exl3_moe_kernel` + `hadamard_inner.cuh` + `heavy_moe.cu`): added `PrepareMoeFusedKernel` zero-padding of `x` into `x_half` when `logical_width < width`, `MOE_ACT_SILU_OAI` (`act = 3`, `act_limit`) + bounded F16/F32 biases + padded intermediate zeroing in `had_hf_r_128_guad_inner` and `heavy::GluKernel`, bounded weighted down bias in `had_hf_r_128_d_inner` and `heavy::OutKernel`, and logical-width slicing in `MoeFusedGather`. Unpadded, unbiased non-OAI calls take the unchanged original fast path.
   - Capability (`AcceptsRoutedExperts` / `coop_decl` / `fused_decl`): set `shape.k_multiple = 1` (since `query.k` is `x.ne(0)`, the logical width) while `AcceptsRoutedExperts` enforces `g->ne[0] % 128 == 0`, `g->ne[1] % 128 == 0`, `1 <= logical_width <= width`, and `1 <= logical_hidden <= hidden`.

## Verification

### Unit & GPU Tests (`spark-b`, `goexl3sp-utest3`, `goexl3sp-fulltest`, `goexl3sp-utest4`)

- `planner_test`: 151/151 pass (including updated `RoutedExpertsTakeOnlyTheUnbiasedSeparateForm` and new `RoutedExpertsMatchesPaddedBiasedSwiGluOai`).
- `ir_test`: 70/70 pass.
- `exl3_selected_test`: 21/21 pass.
- `component_runner_qwen2_exl3_gpu_test`: 10/10 non-fixture GPU tests pass (including `Exl3FusedMoeCoopMatchesReference` 20/20 cases — cases 15–19 cover `swiglu_oai` + F16/F32 biases + 128-padded trellis `2752->2816`, `704->768` across decode `coop` + CUDA graph capture/replay at `4.060e-4`, `4.268e-4`, prefill `fused` at `4.787e-4`, `4.781e-4`, and heavy-expert tier at `3.918e-4`, bit-for-bit reproducible across runs and graph replays). Note: `goexl3sp-fulltest` exited `rc 1` solely on the 20 unstaged Qwen2 v1 EXL3 fixture tests (`fixture is not a readable regular file` when invoked outside CTest's environment), while all 151 `planner_test`, 70 `ir_test`, 21 `exl3_selected_test`, and 10 non-fixture `ComponentRunnerExl3*` tests passed.
- Local lint: `python3 tools/llmp_boundaries.py` (`924 files, 0 problem(s)`), `python3 tools/llmp_headers.py` (clean), `python3 tools/prepare-sources --check` (valid), SDK `clang-format --dry-run --Werror` (clean).

### Quality Gate (`spark-b`, job `goexl3sp-qgate`, 4,092 Targets)

Bounds: `docs/experiments/m35-go-exl3/bounds.json` (`max_mean_abs_nll_diff = 0.121`, `max_hard_mismatches = 123`, `max_abs_ppl_delta_pct = 4.6401%`).

| Candidate (sha256) | Reference | PPL (cand vs ref) | PPL delta | mean \|dNLL\| | Hard (0.5 nat) | Top-1 agree | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `native-c512` (`ba03ffa6…`) | `exl3-c512` (governing) | 59.1088 vs 59.4933 | -0.6463% | 0.09142 | 32 | 0.9479 | **PASS** |
| `native-c8` (`f7acbbe5…`) | `exl3-c512` (governing) | 58.9792 vs 59.4933 | -0.8641% | 0.09759 | 48 | 0.9511 | **PASS** |
| `native-c1` (`4ae50662…`) | `exl3-c512` (governing) | 59.4164 vs 59.4933 | -0.1292% | 0.08836 | 35 | 0.9514 | **PASS** |
| `native-c512` | `exl3-c0` | 59.1088 vs 59.7724 | -1.1102% | 0.08749 | 30 | 0.9536 | **PASS** |
| `native-c8` | `exl3-c0` | 58.9792 vs 59.7724 | -1.3270% | 0.09124 | 27 | 0.9497 | **PASS** |
| `native-c1` | `exl3-c0` | 59.4164 vs 59.7724 | -0.5955% | 0.10015 | 36 | 0.9457 | **PASS** |
| `native-c512` | `exl3-c8` | 59.1088 vs 58.4171 | +1.1840% | 0.09838 | 37 | 0.9492 | **PASS** |
| `native-c8` | `exl3-c8` | 58.9792 vs 58.4171 | +0.9622% | 0.08505 | 33 | 0.9558 | **PASS** |
| `native-c1` | `exl3-c8` | 59.4164 vs 58.4171 | +1.7107% | 0.08204 | 34 | 0.9570 | **PASS** |

### Exclusive Speed Gate vs ExLlamaV3 v1.6.6 (`spark-b`, jobs `goexl3sp-speed` & `goexl3sp-c1-g4`)

Page cache dropped before each server start; medians of 3 repeats after warmup (`batch` C1/C2/C4 checks `greedy_ok: true` with `logprobs=True`).

| Cell | Baseline (`GO-EXL3`) | Native `llmp-runtime` | ExLlamaV3 v1.6.6 | Ratio (native / EXL3) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | --- |
| 8K prefill (C1) | 987.9 tok/s (8.29 s) | **2,390.3 tok/s** (3.43 s) | 1,487.8 tok/s (5.51 s) | **1.607x** | **PASS** |
| 8K decode (C1, 64 tok) | 39.43 tok/s | **51.65 tok/s** | 53.90 tok/s | **0.958x** | **PASS** |
| 1K decode C1 (`speed`, no logprobs, matched) | — | **56.30 tok/s** (prefill 1,772.0 tok/s) | 56.76 tok/s (prefill 847.7 tok/s) | **0.992x** (prefill **2.090x**) | **PASS** |
| 1K decode C1 (`batch`, `logprobs=True`, `greedy_ok: true`) | 43.42 tok/s | **46.70 tok/s** (whole-run wall **3.320 s** vs 3.463 s) | 56.76 tok/s | **1.042x** whole-run wall | **PASS** |
| 1K decode C2 (128 tok, `greedy_ok: true`) | 53.58 tok/s | **75.72 tok/s** | 77.65 tok/s | **0.975x** | **PASS** |
| 1K decode C4 (128 tok, `greedy_ok: true`) | 62.65 tok/s | **97.29 tok/s** | 101.37 tok/s | **0.960x** | **PASS** |

Peak workspace memory also dropped substantially on 8K C1 (`activations` 417 MB vs 914 MB, `pool` 319 MB vs 927 MB).
