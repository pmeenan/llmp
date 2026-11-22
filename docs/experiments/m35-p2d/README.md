<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P2d-MTP: Ornith `blk.40` MTP mapping and Gemma 4 12B MTP assistant qualification

## 1. Summary

Implemented both halves of M3.5 slice **P2d-MTP** on the shared component/spec/importer engine (D-107):

1. **Ornith `blk.40` (`qwen35moe-mtp`) native import, mapping, and composition**
   ([src/spec/mappings/qwen35.cc](../../../src/spec/mappings/qwen35.cc),
   [src/spec/mappings/qwen35.h](../../../src/spec/mappings/qwen35.h),
   [src/spec/mapping.cc](../../../src/spec/mapping.cc),
   [src/import/normalize.cc](../../../src/import/normalize.cc)):
   - Extended `import::IgnoredTensor` (and all three callsites in `Bound()` and `Normalize()`) so a trailing-stage mapping declaring `source_layers_key` (`layer_base > 0`) ignores only canonical trunk layers `blk.<n>.` with `n < layer_base` (with full source-extent validation and fail-closed rejection of non-canonical leading-zero indices, unknown tensors inside `blk.<layer_base>`, and out-of-range layers). This lets a combined GGUF carrying both trunk layers (`blk.0..39`) and a trailing NextN block (`blk.40`) import `--component mtp` directly without external splitting.
   - Added `Qwen35MoeMtpMapping` (`architecture = "qwen35moe-mtp"`, `source_architectures = {"qwen35moe"}`, `stage = "mtp"`, `layer_count_key = "nextn_predict_layers"`, `source_layers_key = "block_count"`): `embedding.mtp` (`joined = true`, zero-centered norms), `attention.dense` (full attention with QK norms, output gate, NEOX rotation), `ffn.moe` (routed experts + optional gated shared expert), `norm.rms` (`features = true`), and `head.linear`, composing onto a `qwen35moe` target (`DraftRecipe::Shape::kMtp`).
   - Added synthetic unit test `ImportNormalizeTest.Qwen35MoeMtpNormalizesTrailingNextNBlockFromCombinedGguf` ([tests/unit/import_normalize_test.cc](../../../tests/unit/import_normalize_test.cc)), policy check in `MappingTest.Qwen35PromptsJoinUnder2048` ([tests/unit/spec_test.cc](../../../tests/unit/spec_test.cc)), and real-checkpoint test `DrafterPipelineTest.ArchivedOrnithMtpBlk40ComposesOntoOrnithTarget` ([tests/unit/drafter_pipeline_test.cc](../../../tests/unit/drafter_pipeline_test.cc)) on archived `Ornith-1.5-35B-Q4_K_M.gguf` (`blk.0..39` target + `blk.40` -> 22 canonical tensors, 2-stage composition, `components::ValidateSpec`, and `components::BuildStep`).
2. **Borrowed-state support in `llmp_mtp_teacher_forced`**
   ([tests/support/mtp_teacher_forced.h](../../../tests/support/mtp_teacher_forced.h),
   [benchmarks/mtp_teacher_forced.cc](../../../benchmarks/mtp_teacher_forced.cc)):
   - Added optional `[ARCHITECTURE]` CLI argument (default `"qwen35"`) and borrowed-state scoring (`SlotLifecycle::Borrow`, 1-row target step + 1-row draft step at `past == committed`) so `llmp_mtp_teacher_forced` scores `attention.borrowed` drafters (`gemma4-assistant`) as well as own-KV MTP drafters (`qwen35-mtp`, `qwen35moe-mtp`).
3. **Gemma 4 12B MTP assistant qualification on `spark-b`** (`3d28d6bb23174abea742d07b5104c045e9d88b6b1f4bf720be60168d67c4ffc9` against Q8_0 `d4d7660f…` and Q4_K_M `af98d2eb…`):
   - Confirmed `mtp-gemma-4-12b-it.gguf` composes to the same drafter artifact ID `3d28d6bb…` for both Q8_0 and Q4_K_M targets (identical model spec).
   - Ran teacher-forced draft logit scoring (1,022 scored positions), greedy walk equality (speculative vs plain), and folded exclusive `--gpu` A/B decode throughput across C1 / C2 / C4.

## 2. Verification & Provenance

### Local workstation (`x86_64`, `cpu` preset under `hostlock shared`)
- `python3 tools/llmp_boundaries.py`: **924 files, 0 problem(s)**.
- `python3 tools/llmp_headers.py`: **clean**.
- SDK `clang-format --dry-run --Werror` on all modified C++ files: **clean**.
- `ctest --preset cpu -R "^unit\.(SpecTest|MappingTest|ImportNormalize|DrafterPipelineTest)" -LE models`: **143/143 passed** (4.35 s).
- `DrafterPipelineTest.ArchivedOrnithMtpBlk40ComposesOntoOrnithTarget` on `/mnt/llm/checkpoints/hf/ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf`: **PASSED** (1,927 ms).

### `spark-b` (`spark-56f5`, GB10, `spark-native` preset, `~/src/llmp-p2d`, `--owner p2d`)
- `llmp-runtime` SHA-256: `cdf5e20e3166eea81dd4bacd880d9b1db859b7d0cf5cc12c17873f4f0369d96d`
- `llmp_mtp_teacher_forced` SHA-256: `82080f941fcdd8e39dafa08262cd79100153a244404a7d9af8c6bac240fa3ad4`

| Job | Class | Ticket | Result | Notes |
| --- | --- | --- | --- | --- |
| `p2d-build` | `--shared --mem 16G` | 3048 | tests passed (`rc 2` on CLI arg order after tests) | Built `llmp`, `llmp-runtime`, `llmp_mtp_teacher_forced`, `spec_test`, `import_normalize_test`, `drafter_pipeline_test`; **143/143** unit tests passed (1.67 s); `ArchivedOrnithMtpBlk40ComposesOntoOrnithTarget` **PASSED** (304 ms). |
| `p2d-prep` | `--shared --mem 8G` | 3058 | `done (rc 0)` | Imported `mtp-gemma-4-12b-it.gguf` against Q4_K_M (`af98d2eb…`) -> same artifact ID `3d28d6bb…`; prepared `ids-short.i32` (1,024 IDs) and `prompts-4x1024.json` from `m35-g4-12` corpus IDs. |
| `p2d-build3` | `--shared --mem 12G` | 3070 | `done (rc 0)` | Rebuilt `llmp_mtp_teacher_forced` with borrowed-state single-step scoring. |
| `p2d-func3` | `--gpu-functional --mem 24G` | 3072 | `done (rc 0)` | Teacher-forced draft logit scoring (1,022 positions) and C1 greedy walk equality for Q8_0 + `3d28d6bb…` and Q4_K_M + `3d28d6bb…`. |
| `p2d-timing` | `--gpu` (exclusive) | 3081 | `done (rc 0)` | Page cache dropped (`MemFree 115.8G`); folded A/B decode throughput + C1/C2/C4 greedy equality for Q8_0 and Q4_K_M (`--slots 4 --context 4096 --gen 128`, 4 × 1,024 corpus prompts). |

## 3. Gemma 4 12B MTP Assistant Qualification Results

- **Target Q8_0:** `d4d7660f9b1d2b45d556864c5d04344ecb987547e729ac04f3fca6240e284193` (`gemma-4-12b-it-Q8_0.gguf`)
- **Target Q4_K_M:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea` (`gemma-4-12b-it-Q4_K_M.gguf`)
- **Drafter (`gemma4-assistant`):** `3d28d6bb23174abea742d07b5104c045e9d88b6b1f4bf720be60168d67c4ffc9` (`mtp-gemma-4-12b-it.gguf`, 4 layers `lllg`, `draft_rows = 3`)

### 3.1 Teacher-forced draft logits (`p2d-func3`, 1,022 scored positions from `m35-g4-12` short corpus)

| Pair | Scored rows | Mean NLL | Draft PPL | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 + `3d28d6bb…` | 1,022 | 8.33239 | 4,156.32 | 20.06% | 38.45% |
| Q4_K_M + `3d28d6bb…` | 1,022 | 8.68555 | 5,916.77 | 19.47% | 37.67% |

Cross-quant draft logit comparison (Q8_0 vs Q4_K_M targets feeding the same `3d28d6bb…` drafter): `mean |ΔNLL| = 2.01146`, `top-1 agreement = 602 / 1,022 (58.90%)`. All logits finite across all 1,022 positions.

### 3.2 Folded exclusive `--gpu` A/B decode throughput & greedy equality (`p2d-timing`, ticket 3081)

4 × 1,024-token corpus prompts (`prompts-4x1024.json`), 128 greedy tokens/request (`508` decode tokens/cell), `--slots 4 --context 4096 --kv-cache-encoding f16`, `draft_rows = 3`:

| Target | Cell | Plain (tok/s) | Speculative (tok/s) | Spec / Plain | Verifies (judged / accepted) | Per-depth accept (d1 / d2 / d3) | Greedy equality vs plain |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| **Q8_0** (`d4d7660f…`) | C1 | 30.71 | 30.80 | **1.003x** | 211 (627 / 291) | 64.5% / 41.6% / 32.9% | **4/4 exact** |
| **Q8_0** (`d4d7660f…`) | C2 | 35.43 | **44.44** | **1.254x** | 209 (621 / 290) | 64.6% / 42.0% / 33.2% | **4/4 exact** |
| **Q8_0** (`d4d7660f…`) | C4 | 62.44 | 44.85 | 0.718x | 44 (132 / 33) | 36.4% / 22.7% / 15.9% | **4/4 exact** |
| **Q4_K_M** (`af98d2eb…`) | C1 | 41.31 | 42.48 | 1.028x | 247 (738 / 255) | 62.8% / 24.8% / 15.9% | 0/4 exact (2 near-tie, 2 fail) |
| **Q4_K_M** (`af98d2eb…`) | C2 | 58.73 | **64.83** | **1.104x** | 251 (749 / 255) | 57.4% / 28.8% / 15.7% | 0/4 exact (2 near-tie, 2 fail) |
| **Q4_K_M** (`af98d2eb…`) | C4 | 73.92 | **99.00** | **1.339x** | 201 (601 / 286) | 72.6% / 38.8% / 31.2% | 0/4 exact (2 near-tie, 2 fail) |

### Observations
- **Q8_0 + `3d28d6bb…`:** **12/12 requests 100% token-identical** across C1, C2, and C4 (0 near-ties, 0 failures). Delivers **+25.4% decode throughput at C2** (`44.44` vs `35.43 tok/s`) and parity at C1 (`1.003x`). At C4, the 16-row Q8_0 verify wave (`4 × 4`) is compute-bound (`0.718x`), and `SpeedPolicy` stopped speculating after 44 verifies.
- **Q4_K_M + `3d28d6bb…`:** Strong decode speedups at C2 (**1.104x**, `64.83` vs `58.73 tok/s`) and C4 (**1.339x**, `99.00` vs `73.92 tok/s`), but **fails greedy walk equality** (6 non-near-tie divergences across C1/C2/C4 with plain margins `0.92..3.56`), consistent with Gemma 4 Q4_K_M's 1-row `MMVQ` vs multi-row verify rounding sensitivity (open item `VQ`, `m35-g4-12/README.md` Section 5).

## 4. Open Follow-ups
- Full Ornith Q4_K_M + `blk.40` MTP (`qwen35moe-mtp`) store import, teacher-forced parity against `llama.cpp` (`mtp_logits`), and exclusive `--gpu` speculative decode gate on `spark-b`.
- Gemma 4 12B Q4_K_M row-invariant verify (`exact_verify` / `VQ`) to close the 6 non-near-tie greedy divergences under speculation, and `SpeedPolicy` tuning for Q8_0 C4 so speculation stays disabled where C4 verify cost exceeds gain (AGENTS.md rule 11).
- Muse assistant / DFlash drafters and Gemma 4 12B assistant independent `llama.cpp` reference draft-logit parity (once `llama.cpp`'s pinned reference image supports `gemma4-assistant`).
