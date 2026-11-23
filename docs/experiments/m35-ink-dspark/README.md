<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-DSPARK: Inkling 2 Mini DSpark Drafter Bring-Up, Quality Gate, and Speed Gate (2026-11-23)

Slice `INK-DSPARK` of the `INK` plan item ([docs/plan.md](../../plan.md)) brings up, quality-gates,
and speed-gates the official DSpark speculative drafter (`mtp.safetensors`) for
`thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7` on `spark` (GB10).

## Artifacts and Provenance

| Role | Artifact ID | Source | Notes |
| --- | --- | --- | --- |
| Target (`inkling-2-mini`) | `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257` | `thinkingmachines/Inkling-2-Mini@ed40e7da` | Served (`APPR-INK`), NVFP4 + MXFP8 ModelOpt, 48 visits |
| Unfolded DSpark drafter | `7d81093cd00ac2d1976cfc71eb1b4ff04c5a9b16f7c19584f85be002eee6549b` | `mtp.safetensors` (`dspark`) | Reads target taps 5, 23, 41, 48; 7× `unembed.weight` per draft step |
| **Folded DSpark drafter** | **`e08a45c7995f5900eaf9454c61ecc8e9702780f01bc14e844b1440b16f76017b`** | `mtp.safetensors` + target `unembed.weight` | Import-time `lm_head @ hidden_out.{weight,bias}` fold (`markov_head.fold_weight` `[256, 200058]` BF16, `markov_head.fold_bias` `[200058]` F32) |

## Architecture and Code Changes

1. **Declarative mapping (`src/spec/mappings/drafters.{h,cc}`)**:
   `Inkling2DsparkMapping()` maps `mtp.safetensors` onto `inkling2_loop` targets:
   - Reads target layer taps `5, 23, 41, 48` (3-pass looped core boundaries + final post-norm).
   - 3 drafter layers (`lgl`: 2 local, 1 global; `fuse_weight` has 4 rows = 3 layers + 1 `f_rnn` row) with shared components (`embedding.inject` with `f_rnn` side output, `attention.dense` with injected global KV on layer 1, `ffn.glu`).
   - `head.linear` with `markov_rnn = true`, optional `markov_folded = true` (`FromTensor("output", "markov_folded", "markov_head.fold_weight")`), and `rows = 200058` over the shared padded target `unembed.weight` (`200192` rows).
2. **Import-time `lm_head @ hidden_out` fold (`src/cli/import.cc`)**:
   Matches upstream `vllm/models/inkling2/nvidia/dspark.py:353`. Unfolded `MarkovRnn` reads the 922 MB `unembed.weight` 7× per draft step (`6.45 GB` ≈ 24 ms). Pre-folding `fold_weight = lm_head[:vocab] @ hidden_out.weight` (`102 MB` BF16) and `fold_bias = lm_head[:vocab] @ hidden_out.bias` (`0.8 MB` F32) in FP64 at import reduces draft-head bandwidth 4× (1 batched `lm_head @ 7 rows` + 7× `fold_weight @ latent` = `1.63 GB` ≈ 7.4 ms, saving ~17–22 ms/step).
3. **Component & runtime fixes**:
   - `src/components/blocks.cc`: `MarkovRnn` unfolded + folded emitters and scalar FP64 `HeadReference` verification; packed strides for 1-column `slice_band` (`ggml.unary`).
   - `src/components/attention.cc`: `CellsOf` returns non-ring `{.capacity = ...}` when `d.injected && d.cells == 0` (global layer 1), matching `KeyOf(CellRule::kPerPosition)`.
   - `src/runtime/component_admission.cc`: allow shared padded target `unembed.weight` (`200192` rows) when `head.linear` declares `rows = 200058 <= vocabulary`.
   - `tests/unit/components_test.cc`: `ComponentsTest.DsparkMarkovRnnMatchesReferenceAtSingleAndMultiSlot` validates both unfolded and folded `MarkovRnn` against the FP64 reference at 1 and 2 slots, and verifies folded logits/tokens match unfolded within `1e-5`.
   - `tests/unit/inkling_mapping_test.cc`: `InklingMappingTest.DsparkDrafterComposesAndValidates`.

## Quality Verification (D-Gate, Independent `vllm-ink` Reference, 4-Slot Batching)

### 1. Teacher-Forced D-Gate: Folded vs Unfolded (`spark`, `ink-dsp-probe6` / `ink-dsp-fold-func3`, ticket 4061)
`llmp_dflash_teacher_forced` on `ink-ids-short.i32` (65 anchors, pos `64..128`, 7 draft rows/anchor = 455 draft rows):
- Exact greedy walk match: **65 / 65 anchors (100.00%)**
- Top-1 token agreement: **455 / 455 rows (100.00%)**
- Logprob delta (BF16 rounding of `fold_weight`): `mean |Δ target logprob| = 0.002323`, `max |Δ target logprob| = 0.010737`, `mean |Δ top-1 logprob| = 0.000956`.

### 2. Independent Reference Acceptance: Native `llmp` vs Official `vllm-ink` (`spark-b`, `ink-dsp-vllm2`, ticket 3789)
Identical 3 greedy chat prompts (`max_tokens = 256` each = 768 tokens total: TCP congestion control prose, Red-Black Tree Python code, Unix OS history):

| Engine | Config | Verifies | Drafted | Accepted | Tokens / Verify | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Official `vllm-ink` (`llmp-vllm-ink-reference:20261120`) | `num_speculative_tokens = 7`, probabilistic | 307 | 2,149 | 462 | **2.50** | 21.5% (per-pos: `0.616, 0.378, 0.215, 0.121, 0.078, 0.062, 0.036`; `189, 116, 66, 37, 24, 19, 11` / `307`) |
| Native `llmp` unfolded (`7d81093c…`) | `draft_rows = 7`, `wave_form = "speculative"` | 288 | 2,016 | 477 | **2.66** | 23.7% |
| Native `llmp` folded (`e08a45c7…`) | `draft_rows = 7`, `wave_form = "speculative"` | 288 | 2,016 | 477 | **2.66** | 23.7% (bit-identical to unfolded) |
| Native `llmp` folded (`e08a45c7…`) | `draft_rows = 4`, `wave_form = "speculative"` | 310 | 1,240 | 453 | **2.46** | 36.5% (retains 92.5% of accepted tokens with 43% fewer draft steps) |

### 3. Multi-Slot Contamination (`spark`, `ink-dsp-speed1`, ticket 4077)
`bench.py batch --cells 1,2,4 --prompt 1024 --gen 128`:
- `greedy_ok: true` across **all 3 cells (C1, C2, C4)** for plain (`f447ea0a…`), folded `draft_rows = 7` (`auto`), and folded `draft_rows = 4` (`auto`).

## Exclusive `--gpu` Speed Gate (`spark`, `ink-dsp-speed1`, ticket 4077)

All 5 arms ran back-to-back in one exclusive `--gpu` job on `spark` (`context = 10240`, `slots = 4`, `chunk = 1024`).

### 3-Prompt Chat Decode (256 tokens each, greedy)

| Arm | p0 (TCP prose) | p1 (Red-Black Tree code) | p2 (Unix history) | Avg tok/s | vs Plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain (`f447ea0a…`) | 32.66 | 33.19 | 32.93 | **32.93** | 1.000× |
| **Folded DSpark `draft_rows=4`, `auto`** | **37.22** (+14.0%) | **40.37** (+21.6%) | 32.63 (0.991×) | **36.46** | **1.107×** (PASS ≥ 1.05×) |
| Folded DSpark `draft_rows=4`, `spec` | 29.42 | 39.28 (+18.3%) | 31.79 | 33.00 | 1.002× |
| Folded DSpark `draft_rows=7`, `auto` | 32.51 | 32.54 | 32.52 | 32.53 | 0.988× (stays plain) |
| Folded DSpark `draft_rows=7`, `spec` | 27.90 | 35.02 (+5.5%) | 29.30 | 30.45 | 0.925× |

### Batch C1/C2/C4 (`ink-ids-depth.i32`, 1024 prompt, 128 gen)

| Arm | C1 tok/s (`greedy_ok`) | C2 tok/s (`greedy_ok`) | C4 tok/s (`greedy_ok`) | Steady-state `cost` (w=1/2/4) | Steady-state `kept` (w=1/2/4) |
| --- | ---: | ---: | ---: | --- | --- |
| Plain (`f447ea0a…`) | 33.82 (`true`) | 50.08 (`true`) | 67.42 (`true`) | — | — |
| Folded DSpark `draft_rows=4`, `auto` | 32.55 (`true`) | 40.43 (`true`) | 52.72 (`true`) | `2.167 / 2.485 / 2.233` | `2.194 / 2.566 / 2.559` |
| Folded DSpark `draft_rows=7`, `auto` | 32.60 (`true`) | 39.90 (`true`) | 50.78 (`true`) | `2.656 / 2.895 / 2.672` | `1.607 / 2.550 / 2.285` |

*Comparator note (`INK-1`, `spark-b` `ink-speed2`):* `vllm-ink`'s headline C1 `117.6 tok/s` was a first-token CUDA-graph warmup artifact (`prefill_wall_s = 2.731s`, total `wall_s = 3.811s` vs plain `3.906s`); steady-state `vllm-ink` DSpark decode at 8K was `37.8–41.3 tok/s` vs plain `35.1 tok/s` (`1.09–1.18×`), and batch C2/C4 were `57.9 / 73.4 tok/s`.

### Profiling Bottleneck & Open Follow-Up (`spark`, `ink-dsp-prof1`, ticket 4063)

`nsys` profiling of folded DSpark shows the drafter itself is fast (`~10–12 ms` total: `4.16 ms` batched `lm_head @ 7 rows` + `3.25 ms` for 7× `fold_weight @ latent`), while the 8-row target verify step dominates (`~70 ms`, `2.38×` a plain step):
- **NVFP4 MoE verify**: `GemvExperts<true,4,8>` (`465 µs`) + `GemvExperts<false,8,8>` (`285 µs`) = `750 µs` × 44 MoE visits = **33.0 ms/verify** (does not yet dispatch to CUTLASS grouped GEMM for multi-row verify).
- **MXFP8 MoE verify**: `TileKernel<Mxfp8Split>` (`1.56 ms`) + `TileKernel<Mxfp8Atoms>` (`0.76 ms`) = `2.31 ms` × 4 visits = **9.2 ms/verify**.

Because short 128-token C2/C4 batch runs pay `auto` exploration/capture overhead plus the multi-row verify MoE cost (putting C2/C4 below plain `50.1 / 67.4` and `vllm-ink` `57.9 / 73.4`), the drafter is **not yet enabled by default in `approvals.cc`**. Switching multi-row verify (`rows >= 4`) to CUTLASS grouped GEMM for NVFP4 MoE and optimizing MXFP8 verify is the follow-up required to clear the C1/C2/C4 batch speed gate and approve the drafter by default.

## Checks Run

- **Workstation (`build/cpu`, under `hostlock shared`)**: 21/21 targeted CPU tests pass (`SpecTest.*`, `InklingMappingTest.*` including `DsparkDrafterComposesAndValidates`, `ComponentsTest.DsparkMarkovRnnMatchesReferenceAtSingleAndMultiSlot` unfolded + folded).
- **Static checks**: `python3 tools/llmp_boundaries.py` (`946 files, 0 problem(s)`), `python3 tools/llmp_headers.py` (clean), `git diff --check` (clean).
- **Spark (`spark`, GB10)**: `ink-dsp-fold-build2` (ticket 4055, build + folded import), `ink-dsp-fold-func3` (ticket 4061, teacher-forced D-gate + chat + C1/C2/C4), `ink-dsp-prof1` (ticket 4063, `nsys`), `ink-dsp-depth1` (ticket 4069, `draft_rows=3/4` screen), `ink-dsp-speed1` (ticket 4077, exclusive `--gpu` 5-arm speed gate).
- **Spark-B (`spark-b`, GB10)**: `ink-dsp-vllm2` (ticket 3789, official `vllm-ink` 3-prompt acceptance reference).
