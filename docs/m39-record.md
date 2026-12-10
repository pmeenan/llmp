<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.9 Record — Hybrid Drafter + History-Copy Adaptive Speculation

Ran 2026-12-10 and exited `done` on `main` at `38ee23c5` across 12 slices
(`30f92704..38ee23c5`) with joint frontier-agent sign-off. M3.9 lifted the
mutual exclusion between neural drafters (MTP, companion assistant, and block
drafters such as DFlash2) and adaptive history-copy speculation, added
cross-conversation history pooling with principal isolation, extended canonical
multi-row history-copy verification (`H=15`, `{1, 4, 8, 16}`) across all 7
qualified LLM/VLM formats and Whisper ASR, and qualified hybrid and drafterless
workloads on GB10 without regressing high-entropy prose or D-092 exact
verification.

---

## Architecture & Slices Landed (12 Commits: `30f92704..38ee23c5`)

1. **`30f92704` — 32-tok suffix index & cross-conversation history pool:**
   Added 32-token backward-suffix `HistoryIndex`, `CrossHistoryRing` (44 B/tok
   monotonic ring, O(1) self-expiration, `shared_mutex`), `CrossHistoryPool`
   (128 MiB LRU keyed by `(principal_scope, tokenizer_fingerprint)`), and
   `ProposalSource::kCrossHistory`.
2. **`fc790686` — Hybrid drafter + history arbitration:**
   Lifted drafter/history mutual exclusion, sized
   `verify_rows() = max(drafter, history) + 1`, and added wave-level preemption,
   drafter-drop fallback, MTP `catch_up` preservation, and hybrid `Prewarm`.
3. **`46885f97` — Suffix chaining, cost-aware preemption & principal isolation:**
   Added post-drafter suffix chaining (`history_propose_match`), cost-aware
   preemption, immortal `SharedCrossHistoryPool`, 128-bit `XXH3`
   `tokenizer_fingerprint_`, HMAC-SHA256 `principal_scope` isolation across
   Bearer/`x-api-key` (`ChatWork` + branch reuse), and `VisionLlm` media-token
   guards.
4. **`d6782e02` — Whisper ASR batched prefill & multi-row verify:**
   Added `StagedExecution::RunLoopMulti`, Whisper ASR batched prefix prefill,
   and canonical `{1, 4, 8}` multi-row greedy history-copy verify.
5. **`ef61fc17` — Dynamic `H=15` buckets, persistence & verify-equiv tool:**
   Added dynamic `H=15` canonical verify buckets, `VerifyWidthSelector`
   `RuntimeTuningStore` persistence, and `benchmarks/verify_equiv_check.cc` GPU
   qualification tool.
6. **`b435d637` — Whisper ASR bucket-16 & single-pass verify:**
   Extended Whisper ASR to bucket-16 (`{1, 4, 8, 16}`), added single-pass
   contiguous WHCN `VerifyWhisperGreedyRows`, longest-suffix tie-break,
   `AudioTranscriptionRequest::principal_scope` isolation, and
   `CrossHistoryRing` `same_conv` continuity fix.
7. **`7c1774b7` — 7/7 format GPU verify-equiv validation:**
   Wired `llmp_verify_equiv_check` through `ComponentLlmBuild` and validated
   7/7 formats on GB10 across verify widths `{2, 4, 8, 16}`.
8. **`f1710526` — DFlash2 hybrid, MoE `H=15`, per-slot `C >= 2` & live publish:**
   Added `ObserveVerifyOnlyCost`, geometric prior cold-start, Prefix-Rollback
   Tail Splice (`K_pre=3`), MoE `H=15` with guardrails, per-slot `C >= 2`
   preemption + power-of-two padding, drafterless `7->11->15` fast ramp, and
   live prompt/256-tok cross-history publishing.
9. **`abfdd3e8` — All-format `multirow_verify_qualified` defaults:**
   Lifted the `container == "gguf"` gate and enabled
   `multirow_verify_qualified` defaults across all 7 qualified LLM/VLM formats
   (`gguf`, `safetensors`, `exl3`, `mlx`) while keeping D-092
   `exact_verify_qualified` strictly GGUF Gemma 3/4 only.
10. **`053f1848` — Canonical `{0, 1, 3, 7, 15}` snapping & tightened gates:**
    Added canonical `{0, 1, 3, 7, 15}` history snapping + `C=1` greedy
    `10..14->16` padding, full `keep=1..verify_rows_` `Phase::kCommit` prewarm,
    `drafter_verify_rows_` fix (`high_kept_shallow`), `JudgedDrafts` filler
    clamping, and tightened DFlash2/suffix-chain/tail-splice gates.
11. **`3249e5fa` — `ComponentSetupShapes` trim & `min_ngram` threading:**
    Reverted `ComponentSetupShapes` to 1 upper-bound frontier/width + multi-slot
    caps (restoring `Qwen4-NVFP4` VMM PLE residency and `ready = 6.88s`),
    threaded `min_match_own`/`min_match_cross` into
    `HistoryQueryOptions::min_ngram`, and tightened `has_block` `min_match >= 8`.
12. **`38ee23c5` — `ObserveVerifyOnlyCost` depth guard & prose plain probe:**
    Guarded `ObserveVerifyOnlyCost` to `<= max_depth_` and preserved the direct
    `w=0` plain calibration probe on low-acceptance prose.

---

## GB10 Qualification & Performance Evidence

### Formal Interleaved ABBA (`tools/parity_gate.py --equiv-bound 0.01`)

| Model / Drafter | Commit | Status | `code_edit` | `json_tool` | `prose` | `cross_conv` | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B` GGUF `Q4_K_M` + MTP | `3249e5fa` | `QUALIFIED` | `1.917×` (`268.1 tok/s`) | `1.688×` (`251.5 tok/s`) | `1.055×` (`n=5`, LB95 `1.049×`) | `1.004×` (LB95 `0.997×`) | `ready 6.65s`; Sampled `T=0.7` `code_edit 2.075×`; `C=4` clean (`0.994×`) |
| `Qwen4-35B-A3B` NVFP4 + DFlash2 | `38ee23c5` | `QUALIFIED` (`n=5`) | `1.3310×` (`130.8 tok/s`, LB95 `1.3264×`) | `1.0218×` (LB95 `1.0187×`) | `1.0465×` (LB95 `1.0427×`) | `1.0636×` (LB95 `1.0601×`) | `ready 6.88s` |
| `Gemma-4-26B-A4B` GGUF `UD-Q4_K_M` + Assistant | `053f1848` / `f1710526` | `PASS` | `1.197×–2.63×` (up to `331.5 tok/s`) | `1.106×–2.58×` (up to `330.9 tok/s`) | `1.026×` (LB95 `0.998×` PASS) | `1.004×` (exact) | D-092 `exact_verify = true` 100% bit-identical SHA across all 4 workloads (`code_edit 1.191×`, `json_tool 1.037×`, `prose 1.001×`, `cross_conv 1.004×`) |

### All 7/7 Drafterless Formats (`spark`, `abfdd3e8` + `053f1848`; `llmp_verify_equiv_check` `7c1774b7`)

All 7 LLM/VLM formats passed `llmp_verify_equiv_check` on GB10 across widths
`{2, 4, 8, 16}` (`7c1774b7`) and multi-row history-copy speedup checks:

| Format | Model | Overall Wall | `code_edit` | `prose` | Notes |
| --- | --- | --- | --- | --- | --- |
| GGUF | `Qwen3.8-27B` | `2.64×` | `6.39×` | `1.04×` | Sampled `T=0.7` `code_edit 6.41×` wall / `8.57×` decode (exact SHA); `C=4` `code_edit 2.02–2.06×` |
| MLX | `Qwen3.8-27B` | `2.53×` | `5.91×` | `1.01×` | — |
| BF16+PLE | `Gemma-4-E4B` | `2.53×` | `6.31×` | `1.01×` | — |
| NVFP4 | `Qwen3.8-27B` | `2.27×` | `4.45×` | `1.02×` | — |
| EXL3 | `Qwen3.8-27B` | `2.26×` | `4.04×` | `1.04×` | — |
| FP8 | `Qwen3.8-27B` | `1.95×` | `3.29×` | `1.01×` | — |
| MXFP8+NVFP4 MoE | `Inkling-2-Mini` (`053f1848`) | `1.022×` (`1.049×` decode) | `1.240×` | `1.017×` | — |

### Other Modalities

- **`VisionLlm` (`Gemma-4-26B` + Vision, `f1710526`):** Turn 1 OCR→JSON
  `1.10×`; Turn 2 JSON refine **`3.93×` decode / `3.12×` wall** (`231.2 tok/s`,
  exact SHA, zero `<image_pad>` corruption).
- **`Whisper ASR` (`whisper-large-v3-turbo`, `f1710526`):** `garden.wav`
  (26.3 s) **`2.12×–2.55×`** (`0.278s → 0.109s`, exact text parity, bucket-16,
  single-pass verify, `principal_scope` isolation).
- **`Qwen3-TTS` / `Breeze TTS`:** Documented physical skip — 16-codebook RVQ
  acoustic frames sampled at `T > 0` have ~0% exact n-gram repeat rate and are
  already fused per-frame.

---

## Verification Summary

- **Workstation `cpu` full suite:** `4,866` passed, `0` failed;
  `tools/llmp_boundaries.py` reported `0` problems across `1,006` files.
- **`spark` (`spark-native`):** `237/237` passed (`053f1848`); `136/136` targeted (`7a6c113d`).
- **`spark-b` (`spark-native`):** `283/283` passed (`3249e5fa`).

---

## M3.9.1 Polish: Runtime Self-Tuning, `nsys` Roofline & Cross-GPU Verification (`2b7b726c..7a6c113d`)

Follow-up pass replacing static M3.9 heuristics with runtime-measured self-tuning, fixing the FP8 `w=8/16` kernel roofline cliff exposed by `nsys`, and verifying across all three NVIDIA targets (`sm_121a`, `sm_89`, `sm_86`):

13. **`2b7b726c` — Runtime `VerifyBucketCosts` self-tuning, `fill_verify` fix & opportunistic `CrossHistoryPool`:**
    - Replaced static `moe_clamp_proposals` and drafterless max-bucket caps with `execution::VerifyBucketCosts` (`8x4x5` canonical buckets `{0, 1, 3, 7, 15}`, monotone interpolation/extrapolation, 1-step exploration + backoff, `RuntimeTuningStore` persistence) wired into `Llm::RunPlain` and `Llm::RunSpeculative`.
    - Fixed `C >= 2` drafterless `fill_verify` to pad live slots to `wave_fill_width = bit_ceil(max_live_rows)` (bounded by `ComponentSetupShapes` multi-slot ceiling) instead of unconditionally padding to `verify_rows()`.
    - Upgraded `CrossHistoryPool` to opportunistic, lowest-priority host-RAM sizing (`ConfigForHostBytes`: up to `min(avail_ram / 8, 4 GiB)`, floored at `32 MiB`), dynamic `GrowCapacity`/`ShrinkCapacity` on wrap + positive hit rate, `50 µs` per-lookup latency-budget `effective_scan_limit_` throttling, and `TrimToAvailableHostBytes` on model load & memory pressure.
14. **`7a6c113d` — FP8 `w=8/16` multi-row verify roofline fix & capability gating:**
    - Extended `VectorOutsKernel` (`kCoopX` SMEM staging, `Outs=4`) to `Cols=8/16` and added `Fp8VectorGluOutsKernel` (`Cols=2..16`, `Outs=2`, bit-exact `fmaf` order).
    - Removed `LaunchFp8Sm86VectorCommon`'s 4-row host re-launch loop (`rows=5..16` now single-pass on `sm_86`/`sm_89`), lowered `kFp8GemmMinRows` and `TryLaunchFp8MmaDequantGemm{,Glu}` to `16` rows (non-`row_invariant`), and migrated `VectorOutsDevice()` + `sm86_kernels.cu` to queried `DeviceCapabilities` / `Feature` flags (`0` `ARCH_GATING` violations).

### GB10 `nsys` Roofline Verification (`spark`)

- **`Qwen4-35B-A3B` GGUF + MTP hybrid (`4102979a`, `default h15`):** decode GPU active **`94.53%`** (`code_edit`) and **`94.65%`** (`prose`); true GPU-side graph-to-graph host bubble (incl. CPU `HistoryIndex` + `CrossHistoryPool` + scheduling) **`27.8 µs` median (`0.67%` of decode)** on `code_edit` and **`31.7 µs` median (`0.54%`)** on `prose`.
- **`whisper-large-v3-turbo` (`4102979a`, `garden.wav`):** `prompted` burst **`88.25%`** GPU busy; `plain_2` cross-history **`67.41%`** GPU busy (`5.76 ms` / `4.7%` DtoD across stage switches).
- **`Qwen3.8-27B-FP8` (`7a6c113d` post-Slice-13 vs `4102979a` pre-Slice-13):**
  - Marginal verify slope `c1`: `29.075 ms/row` → **`1.336 ms/row`** (`21.8×` lower).
  - `w=8`: `249.91 ms` → **`126.13 ms`** (**`1.98×` faster**, `kl_mean 2.83e-8`, `100%` argmax); `w=16`: `476.39 ms` → **`133.02 ms`** (**`3.58×` faster**, `8.31 ms/row`, `100%` argmax, `0` hard mismatches).
  - End-to-end A/B (`h0` vs `default h15`): `code_edit` **`7.669×` wall / `9.634×` decode** (`8.61 → 82.90 tok/s`, exact SHA), `json_tool` **`6.652×` wall / `8.487×` decode** (`8.59 → 72.94 tok/s`, exact SHA), `prose` **`1.010×` wall / `1.009×` decode** (exact SHA).
- **`Qwen4-35B-A3B` GGUF + MTP (`7a6c113d`, `VerifyBucketCosts` self-tuning):** `code_edit` **`2.210×`** decode (`322.0 tok/s`, exact SHA), `json_tool` **`2.029×`** decode (`299.1 tok/s`, exact SHA), `prose` **`0.999×`** decode (`87.6 tok/s`, exact SHA), `cross_conv` **`1.092×`**.

### Cross-GPU Discrete Verification (`sm_89` & `sm_86`)

- **WSL RTX 4080 SUPER (`sm_89`, 16 GiB VRAM, `4102979a`):**
  - `native-sm89` tests: **`254/254` passed** (incl. `4` GPU/`gpu-discrete`) + `15/15` `llm_policy_test`.
  - `Llama-3.2-1B-Instruct-Q4_K_M` (`h0` vs `default h15`, `verify_rows=16`, `kept=8.997`): `code_edit` **`2.760×`** decode (`533.8 → 1,473.1 tok/s`, exact SHA), `json_tool` **`5.600×`** decode (`534.0 → 2,990.2 tok/s`, exact SHA), `prose` `1.048×` wall / `0.996×` decode, `cross_conv` `1.185×` wall / `1.145×` decode.
  - `whisper-large-v3-turbo` (`garden.wav`): `0.1874s → 0.1016s` (**`1.844×`**, exact text parity).
- **Workstation RTX 3080 Ti (`sm_86`, 12 GiB VRAM, `7a6c113d` + `2c7a81b7`):**
  - `native` GPU + unit tests: **`448/448` passed (100%)** (`179` `gpu`, `176` `gpu-discrete`, `269` `unit`, incl. `Fp8VectorAndGluMultiRowVerifyParity` and `VerifyBucketCostsPersistAcrossModelRestart`; 23 expected `sm_89+`/`sm_120+` skips).
  - **Fixed pre-existing M3.8 12 GiB discrete-GPU bug (`2c7a81b7`, heavy-path reviewed):** separated `Server::startup_cap_` (host-RAM metadata/parser loan ceiling) from `Server::device_startup_cap_` (`ResolveStartupResidencyBudget`, discrete VRAM residency budget), passing `89/89` `MemoryModes|MemoryPolicy|Serving|ModelSettings` tests (`0` boundary issues).
  - **End-to-end `llmp-runtime` A/B on RTX 3080 Ti (`2c7a81b7`):**
    - `Llama-3.2-1B-Instruct-Q4_K_M` (`h0` vs `default h15`, 100% exact SHA-256 across all 4 workloads): `code_edit` **`1.959×`** (`531.3 → 1,040.9 tok/s`), `json_tool` **`2.567×`** (`556.4 → 1,428.6 tok/s`), `cross_conv` **`2.445×`** (`494.0 → 1,207.8 tok/s`), `prose` `0.977×` (single run, exact SHA).
    - `whisper-large-v3-turbo` (`garden.wav`, 26.32 s, exact text parity): `0.854s` cold → `0.169s` cross-history → **`0.109s`** prompted.
