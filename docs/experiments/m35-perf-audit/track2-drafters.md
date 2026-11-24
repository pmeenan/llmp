<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared Speculative Drafter Optimization vs `llama.cpp v1.0.0`

Date: 2026-11-24  
Hosts: `spark-b` (`spark-56f5`) and `spark` (NVIDIA GB10 `sm_121`, `--gpu` exclusive folded jobs, `--owner track2-drafters`)  
Comparator: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16 -c 16384 -np 4`)  
Candidate: cross-built `llmp-runtime` from branch `t3/optimize-speculative-drafter-perf` (based on `main` `d965b3a1`), `kv_cache_encoding = "f16"`, `context = 16384`, `max_slots = 4`

## Shared Code Changes

All optimizations land in shared planner, kernel-dispatch, component, runtime, and decoding code (D-107, zero per-model branches):

1. **`src/kernels/decode/implementations.cc` (`Q8VectorPriority`, `AcceptsVector`) & `src/planner/pattern.cc` (`I16ProductMatch`, `SharedI16Match`)**
   - Capped non-row-invariant `Encoding::kQ8_0` F32-activation vector dispatch (`llmp.decode.vector.q8_0.ggml_blocks`) and `i16_product`/`shared_i16` matching consistently at `<= 4` rows (`!q.row_invariant`).
   - Preserves exact F32 activations for all plain `Q8_0` C1/C2/C4 decode (`rows = 1..4`) and all D-092 `row_invariant` verify plans. A `<= 2` cap was tested and achieved `mtp-qwen3.8-27b-q4_0` C1 `1.0149×`, but a plain `Q8_0` C4 spot-check on `gemma4-e2b-q8_0` (`track2-q8-c4-check3`) showed a `1.505`-nat hard mismatch at `rows = 4` under `llmp.vecq.dense`, whereas `<= 4` (`track2-q8-c4-check4`) passed with `greedy_ok = True` (`exact = 2, near_tie = 2, hard = 0`). We therefore keep `<= 4` consistently across all four sites and keep `mtp-qwen3.8-27b-q4_0` at `PerformanceStatus::kSlower` pending a faster F32-exact 4-row `Q8_0` kernel for C1.
   - `nsys` profiling on GB10 (`track2-nsys-qwen3`) showed `VectorKernel<Q8_0Blocks, N>` loops over 4-row tiles past 4 rows re-reading `Q8_0` weights 2× at `N=8` (`308 µs` median = **33.4%** of DFlash2 C1 GPU time) and 4× at `N=16` (`578 µs` median = **33.3%** of DFlash2 C2 and **23.9%** of MTP C4 GPU time), whereas `llmp.mmvq.prepared` (`5..8` rows) and tensor-core `ggml.mul_mat.mmq` (`9..16` rows, `194–201 µs` median for 24–32 rows) are **1.8–2.98× faster**.
2. **`src/kernels/ggml/capabilities.cc` (`AcceptsVecQ`) & `tests/unit/ggml_lower_test.cc`**
   - Added `Routed(q)` to `AcceptsVecQ` so dense `llmp.vecq.dense` and `llmp.vecq.glu` hand off to tensor-core `ggml.mul_mat.mmq` past the MMVQ row band (`> 8` rows on GB10), while `AcceptsVecQRouted` keeps up to `16` tokens for routed MoE experts.
3. **`src/components/blocks.cc` (`SelectorWalk`, `HeadEmit`, `Markov`) & `tests/unit/components_test.cc`**
   - **`SelectorWalk` / `HeadEmit`**: Eliminated per-row vocab-wide (`248,320` floats = 1 MB) `-inf` `Fill` + `CacheStore` + vocab-wide `Argmax` in candidate-selector greedy decoding; `SelectorWalk` now runs k-element `Argmax` + `GetRows` directly to produce `[outputs]` `I32` token IDs.
   - **`Markov`**: Added a uniform-segment batched fast path (matching `MarkovRnn`) so `kMarkovW2` is read once per draft position across all active segments instead of `S` times (`2×` less `kMarkovW2` traffic at C2, `4×` less at C4). Covered by `ComponentsTest.DsparkMarkovMatchesReferenceAtSingleAndMultiSlot`.
4. **`src/runtime/model_settings.h`, `src/runtime/model_settings.cc`**
   - Recorded dense `target_weight_bytes` and `drafter_weight_bytes` in `ArtifactFacts` and derived bandwidth-bound MTP `depth_cost_ratio = (T + k*D) / (T + (k-1)*D)` when no recipe or calibration overrides it (`1.075` on dense 27B MTP instead of fallback `1.16`).
   - Derived a generic `draft_vocab = 98304` (96K) prefix cap for MTP drafters when `recipe.default_draft_vocab == 0` and `facts.vocabulary > 98304` (`99.18%` token coverage on Qwen's 248,320 BPE vocabulary while cutting MTP draft LM-head traffic by `2.53×`, saving `~6.9 ms/verify` without affecting target verify or greedy equality).
   - Derived `wave_read_align = 2048` for speculative models when `recipe.default_wave_read_align < 2048` to reduce plan/graph churn across KV depths.
5. **`src/engine/decoding.cc`**
   - Harmonized per-slot depths in joined multi-slot waves (`work.size() > 1`) for single adaptive autoregressive drafters (`shared_wave_depth == 0`) to `wave_depth = max(u.depth[0])` (bounded by per-slot context/reply room), eliminating combinatorial `2^C` plan/graph churn when slots have different adaptive depths.

---

## Targeted Bottleneck Profiling (`nsys` on GB10, `track2-nsys-qwen3`)

| Workload | Kernel | Rows (`N`) | Median Time (`µs`) | Share of GPU Time | Replacement |
| --- | --- | ---: | ---: | ---: | --- |
| MTP C1 verify | `VectorKernel<Q8_0Blocks, 4>` | 4 | `174` | — | `llmp.vecq.dense` |
| DFlash2 C1 verify | `VectorKernel<Q8_0Blocks, 8>` | 8 | `308` | **33.4%** | `llmp.mmvq.prepared` |
| DFlash2 C2 verify | `VectorKernel<Q8_0Blocks, 16>` | 16 | `578` | **33.3%** | `ggml.mul_mat.mmq` (`~194 µs`) |
| MTP C4 verify | `VectorKernel<Q8_0Blocks, 16>` | 16 | `577` | **23.9%** | `ggml.mul_mat.mmq` (`~194 µs`) |
| DFlash2 C4 verify (control) | `mul_mat_q<Q8_0, 24/32>` | 24–32 | `194–201` | — | Already tensor-core MMQ |

---

## Before vs After Targeted Probes (`spark-b`, `--gpu` exclusive)

Workload: 12 prompts (8 corpus 1024-tok + 4 agentic 1775–2566-tok), `gen = 128`, `temperature = 0`, C1 / C2 / C4.

### Qwen3.8-27B (`qwen3.8-27b-q4_k_m`) — Plain, MTP (`draft-mtp`, `n=3`), and DFlash2 (`draft-dflash`, `n=7`)

- Plain `llmp` baseline (`track2-probe-qwen3`, `spark-b`): C1 `11.56` (wall `10.28`), C2 `21.59` (wall `17.35`), C4 `38.74` (wall `26.79`) tok/s.
- Before probes: `track2-probe-qwen3` (`qwen_mtp_llmp`), `track2-probe-qwen-rest2` (`qwen_mtp_llama`, `qwen_dflash_llmp`, `qwen_dflash_llama`).
- After probes: `track2-after-qwen3` (`Q8_0 <= 4`), `track2-qwen-after4` (`Q8_0 <= 2`), `track2-qwen-mtp-abba3-r2` + `track2-qwen-mtp-b4` (`Q8_0 <= 2` + `draft_vocab = 98304`, `spark`).

| Pair | Cell | `llmp` Before (tok/s) | `llmp` After (tok/s) | Before→After | Plain `llmp` Cross-Check |
| --- | --- | ---: | ---: | ---: | ---: |
| `mtp-qwen3.8-27b-q4_0` | C1 decode (wall) | 22.88 (18.11) | **25.84 (19.80)** | **1.129×** | **2.235×** (1.926× wall) |
| | C2 decode (wall) | 34.31 (24.61) | **45.43 (29.50)** | **1.324×** | **2.104×** (1.700× wall) |
| | C4 decode (wall) | 43.18 (28.81) | **71.56 (38.65)** | **1.657×** | **1.847×** (1.443× wall) |
| `dflash2-qwen3.8-27b-q4_0` | C1 decode (wall) | 21.86 (17.48) | **28.05 (21.14)** | **1.283×** | **2.426×** (2.056× wall) |
| | C2 decode (wall) | 21.99 (17.63) *(disabled)* | **45.32 (29.73)** | **2.061×** | **2.099×** (1.714× wall) |
| | C4 decode (wall) | 67.09 (37.86) | **73.28 (39.55)** | **1.092×** | **1.892×** (1.476× wall) |

### DeepSeek-V4-Flash + DSpark (`dspark-deepseek-v4-flash-0731-q8_0`, `spark-b`)

- Before probe (`track2-probe-dsv4b`, `rc 0`):
  - `deepseek-v4-flash-0731-ud-q2_k_xl` plain `llmp`: C1 `21.18` (wall `15.73`), C2 `33.08` (wall `21.47`), C4 `47.05` (wall `26.40`) tok/s.
  - `deepseek-v4-flash-0731-ud-q2_k_xl` + `dspark` (`llmp`, pre-batched-Markov): C1 `31.56` (wall `20.80`), C2 `36.76` (wall `22.91`), C4 `43.89` (wall `25.41`) tok/s (`wave_costs[3] = 3.598`).
  - `deepseek-v4-flash-iq2xxs` plain `llmp`: C1 `19.59` (wall `15.34`), C2 `31.97` (wall `21.94`), C4 `44.95` (wall `27.30`) tok/s.
  - `deepseek-v4-flash-iq2xxs` + `dspark` (`llmp`, WITH batched `Markov`): C1 `30.07` (wall `21.00`, **1.535×** over plain), C2 `34.01` (wall `22.83`), C4 `42.95` (wall `26.40`) tok/s (`wave_costs[3] = 2.893`).
- After probe vs `llama.cpp v1.0.0` (`track2-dsv4-ud-probe`, `rc 0`, `spark-b`, `--spec-type draft-dspark --spec-draft-n-max 3`):

| Pair | Cell | `llmp` Before (tok/s) | `llmp` After (tok/s) | Before→After | `llama.cpp v1.0.0` (tok/s) | `llmp / llama` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dspark-deepseek-v4-flash-0731-q8_0` | C1 decode (wall) | 31.56 (20.80) | **34.64 (22.09)** | **1.098×** | 31.63 (17.27) | **1.095×** (**1.279×** wall) |
| (`deepseek-v4-flash-0731-ud-q2_k_xl`) | C2 decode (wall) | 36.76 (22.91) | **43.55 (25.34)** | **1.185×** | 37.51 (19.14) | **1.161×** (**1.324×** wall) |
| | C4 decode (wall) | 43.89 (25.41) | **47.36 (26.49)** | **1.079×** | 51.16 (21.77) | `0.926×` (**1.217×** wall) |

- **DSpark C4 diagnosis (remaining gap):** Batched `Markov` + `Q8_0 <= 2` cut `wave_costs[3]` from `3.598` to `2.576` (`spec_wave_ms = 212.7 ms`, **4.3% faster per C4 wave** than `llama.cpp`'s `221.9 ms`). However, `llmp`'s plain C4 is fast (`82.61 ms` / `47.36 tok/s`), so `SpeedPolicy::kWin * 2.576 = 2.704`; on the opening 37 verifies of C4 (`corpus-0..3`), `wave_kept` dipped to `2.389 < 2.704` and `AdaptiveWaveMode` switched C4 to plain decode (`47.36 tok/s`, still `1.007×` over plain `llmp` and `1.217×` wall vs `llama.cpp`, but `0.926×` decode vs `llama.cpp`'s speculative `51.16`). Because C4 decode is `< 1.000×`, `dspark-deepseek-v4-flash-0731-q8_0` stays `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.

---

## End-to-End Folded Interleaved ABBA Parity Gates (`tools/parity_gate.py`, D-142)

### 1. `mtp-qwen3.8-27b-q4_0` — Exploratory `n = 4` ABBA under `Q8_0 <= 2` (reverted to `Q8_0 <= 4`, remains `kSlower`)

Jobs: `track2-qwen-mtp-abba3-r2` (blocks 1–3, `spark`) + `track2-qwen-mtp-b4` (block 4, `spark`), measured under `Q8_0 <= 2` + `draft_vocab = 98304`.  
Verdict from `tools/parity_gate.py --json` under `Q8_0 <= 2`: `QUALIFIED` (`failing_cells: []`).  
**Final disposition:** Because `Q8_0 <= 2` caused a `1.505`-nat hard mismatch at C4 on plain `gemma4-e2b-q8_0` (`track2-q8-c4-check3`), we rolled the `Q8_0` cap back to `<= 4` (`track2-q8-c4-check4`: `greedy_ok = True, hard = 0`). C2 (`1.293×`) and C4 (`1.069×`) are unaffected by `<= 4` (`N = 8, 16`), while C1 (`N = 4`) returns to `VectorKernel<Q8_0Blocks, 4>`; accordingly, `mtp-qwen3.8-27b-q4_0` remains `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.

| Cell | Phase | N | Ratio | 95% CI | `llmp` Range (tok/s) | `llama.cpp v1.0.0` Range (tok/s) | Overlap | Status |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| C1 decode | decode | 4 | **1.0149×** | `[1.0102, 1.0195]` | `[25.784, 25.906]` | `[25.126, 25.661]` | No | **faster** |
| C1 wall | wall | 4 | **1.0575×** | `[1.0539, 1.0612]` | `[19.761, 19.845]` | `[18.530, 18.830]` | No | **faster** |
| C2 decode | decode | 4 | **1.2931×** | `[1.2774, 1.3090]` | `[44.593, 45.667]` | `[34.148, 35.595]` | No | **faster** |
| C2 wall | wall | 4 | **1.2655×** | `[1.2546, 1.2764]` | `[29.040, 29.641]` | `[22.871, 23.534]` | No | **faster** |
| C4 decode | decode | 4 | **1.0688×** | `[1.0250, 1.1146]` | `[71.275, 71.746]` | `[62.374, 69.746]` | No | **faster** |
| C4 wall | wall | 4 | **1.1383×** | `[1.1115, 1.1656]` | `[38.476, 38.724]` | `[32.741, 34.743]` | No | **faster** |

### 2. `dflash2-qwen3.8-27b-q4_0` — **NOT_QUALIFIED** (remains `kSlower` on C1 decode)

Job: `track2-qwen-dflash-abba3` (`spark`, timed out at 3600s during block 3 `b2`; 5 completed `llmp` arms and 5 completed `llama` arms across 2 full ABBA blocks + block 3 `a1`/`b1`).

| Cell | Phase | `llmp` Mean (tok/s) | `llama.cpp v1.0.0` Mean (tok/s) | Ratio | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| C1 decode | decode | 27.90 | 28.74 | `0.971×` | Identical per-verify latency (`107.7 ms/verify`); 2.9% gap is `496` vs `483` verifies (`1.996` vs `2.083` acc). Tested `MmvqRouted` `rows=8` MMQ in `track2-mmq8-probe2` (`27.98 tok/s`, neutral; not kept). |
| C1 wall | wall | **21.00** | 20.46 | **1.026×** | Faster prefill (`18.17s` vs `21.61s`) |
| C2 decode | decode | **44.57** | 37.55 | **1.187×** | +102.7% vs pre-fix `21.99` |
| C2 wall | wall | **29.27** | 24.39 | **1.200×** | |
| C4 decode | decode | **72.09** | 53.87 | **1.338×** | |
| C4 wall | wall | **39.00** | 30.36 | **1.285×** | |

Because C1 decode is `0.971× < 1.000×` (no offsetting under D-142), `dflash2-qwen3.8-27b-q4_0` remains `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.

---

## Greedy Equality & Golden GPU Tests

- **Greedy equality (`greedy_check.py`, 0.5-nat near-tie rule vs plain `llmp` C1):**
  - `mtp-qwen3.8-27b-q4_0` (`track2-qwen-after4`, 6 prompts × 128 tok): **`greedy_ok = True`** (`exact = 3`, `near_tie = 3`, `hard = 0`, max near-tie margin `0.0445` nats).
  - `dflash2-qwen3.8-27b-q4_0` (`track2-qwen-after4`, 6 prompts × 128 tok): **`greedy_ok = True`** (`exact = 2`, `near_tie = 4`, `hard = 0`, max near-tie margin `0.0445` nats).
  - `dspark-deepseek-v4-flash-0731-q8_0` (`track2-dsv4-ud-probe`, 4 prompts × 128 tok): **`greedy_ok = True`** (`exact = 0`, `near_tie = 4`, `hard = 0`, max near-tie margin `0.0930` nats).
- **Golden GPU tests (`track2-qwen-golden6`, `rc 0`, `spark-b`):**
  - `qwen35_mtp_golden_gpu_test`: **PASSED** (`mean |dNLL| 0.04762`, bound `0.07400`; `hard 0`, bound `1`; `near ties 4`).
  - `qwen38_dflash2_golden_gpu_test`: **PASSED** (`mean |dNLL| 0.12901`, bound `0.19000`; `hard 9`, bound `14`; `near ties 17`; `walks: 41 equal, 15 near-tie partings, 8 hard`, bound `15`).
