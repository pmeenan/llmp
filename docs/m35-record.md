<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 record — Model families

**Frozen (completed 2026-11-01).** This record holds the complete history,
outcomes, experimental evidence, exit-criteria verification and work handed on
from M3.5: the M3.6 review follow-ups (R1–R19), the physical memory modes
(D-124), the generality follow-ups U1–U8 and U10 (D-122, D-125, D-126), the
F1–F20 foundation fixes, the engine/runtime/pager improvements, the model
families, quantization formats, speculative drafters, multimodal vision/audio/
embedding encoders, Clef decision models over `/v1/systemone`, speech and
diffusion media generation routes, and the Qwen3.8 TensorFold quality and
selected draft-head investigations. It follows [the M3.6 record](m36-record.md).

[Decisions](decisions.md) own the contracts (D-121 to D-127), [model
support](model-support.md) claims only qualified profiles, and the experiment
reports under `docs/experiments/` retain their measured binaries, source pins
and limits; a later documentation commit does not relabel a run as an
execution of the final revision. Raw samples, logs and job telemetry stay
outside the repository (AGENTS.md, rule 8); on 2026-10-28 the slice F10a
deleted the raw dumps, run-once drivers and per-run pin bundles that the
U-series experiments had checked in (each experiment's README says what was
removed and that the files are in Git at `1564dcd6`).

## Range and status

| Range | Meaning |
| --- | --- |
| `ca32156b` (2026-10-20) | The plan for U1–U10, written after the M3.6 review |
| `ca32156b..265c821a` | U1–U10 and the memory modes; the first, reviewed fix pass `b7e6143b`, `f8f106a8`, `7c96e27b`, `265c821a` |
| `265c821a..1564dcd6` (2026-10-28) | The foundation review's F1–F13 fixes, one reviewed commit each |
| `1564dcd6..c36589b2` (2026-10-28) | F14 and F10a; F10b's final checks ran on `c36589b2` (2026-10-29) |
| `c36589b2..838de39e` (2026-10-29/30) | F10b's record, F15's fixes, F10c/F16 and the follow-up review fixes F17–F20 |
| `838de39e..c76985fa` (2026-10-30 to 2026-11-01) | U7a–U7d and U7 exit, engine/runtime/pager improvements, families, formats, drafters, multimodal intake and encoders, Clef decision models, speech and diffusion generation routes, Qwen3.8 quality/draft-head diagnostics, and M3.5 exit-criteria verification |

The regressions F10b's final checks found are fixed or explained by F15
([F15](#f15-regressions-found-by-the-final-checks-2026-10-29)).

## Memory modes and U1–U10

| Item | Commits | Outcome |
| --- | --- | --- |
| Physical memory modes (D-124) | `87e8fb3b`, accepted by the owner 2026-10-25; F2 `f70ebdef` | `[memory] mode = "dedicated" \| "shared"`. Dedicated fills a pool of empty 2 MiB handles within the budget's headroom at start, recycles them on eviction and keeps swaps from fragmenting host memory; shared allocates on demand and releases on eviction, idle (`idle_release_seconds`) and pressure, and `POST /llmp/v1/memory/release` surrenders the working set. The default follows the device (dedicated on the GB10, shared on a discrete GPU). The accepted M3.6 exception for DeepSeek DSpark's C4 wall (RE-059) has this as its fix. |
| **U1** Engine seams | `61f8426f` | One budget owner held live by the scheduler; one engine-side backend factory (device index, GGML backend, cuBLAS handle, workspace); `runner_resources.h` names no GGML launch types; one unproven-work object cleared only by a positive stream fence (it wraps `HostCopyUnproven` and `KeepPinned`, which survive as thin wrappers; F4 made the contract fence-proof); `PagedNode` split along its driver-thread and catalog-call contracts; `tools/llmp_boundaries.py` checks kernel-library names. Exit met: a recovery test whose retirement is genuinely unprovable serves again. |
| **U2** Test-only paths and v0 removed | `dae227dd` | `PlanGraph`, `Qwen38Commit`, `V0ArtifactSource`, the v0 reader (`artifact/representation`, `format_map`), `artifact_corpus.py`, `LLMP_TEST_HOLD_READS` in the binary and the repeat-pending drafter ledger are gone; the `"spark-v0"` layout profile is `"spark"` version 1 (D-121); the shared suite passes without `m3-artifacts`. `benchmarks/import_fuzz.cc` now reaches `spec::Synthesize`, `import::Normalize`, `planner::Plan` and the v1 readers, with a checked-in seed corpus (`tests/unit/data/import_fuzz/`) and one recorded bounded run (`--iterations=10000`, seed `20261021`, 9 seeds, 2.36 s on `spark-b`, 0 failures, 2026-10-21). The retired v0 stores were deleted on both Sparks on 2026-10-23 ([storage cleanup](environment.md#retired-spark-data-2026-10-23)). |
| **U3** One generic import route (D-125, completed 2026-10-23) | `e9de1e83`, `3f0394ef`, `2f0b141d`, `8c692b12`, `a63a97ff`, `e1832086` and others | ModelOpt and MLX checkpoints use one mapping-driven normalization and publication pipeline; the checkpoint-specific Qwen3.8 normalizers and the derived `SourceMapping` registry are removed. **U3a**: one canonical mapping per architecture with source dialects (metadata, names, parameter chains, folds, selectors, layer schedules, drafter values); source architecture, execution architecture and mapping provenance are distinct; serving consumes stored specs and typed drafting contracts ([closeout](experiments/m35-generic-import/canonical-mappings.md), [dense dialects](experiments/m35-generic-import/dense-dialects-mxfp4.md), [source folds](experiments/m35-source-fold/RESULTS.md), [stored drafters](experiments/m35-stored-drafter/RESULTS.md)). **U3b**: generic part descriptors carry block, global and affine scales, biases and zero points, `{expert}` gathers per-expert tensors, and role/encoding rules plan folds, permutations and scale relayouts at import; Qwen3.8 ModelOpt and MLX [re-import parity](experiments/m35-generic-import/original-parity.md) covers all 323,607 named parts; ModelOpt MXFP4 keeps packed E2M1/E8M0, HF block FP8 keeps E4M3FN/F32 scales with checked geometry (D-127, [checks](experiments/m35-generic-import/block-fp8.md)). **U3c**: Llama3 RoPE frequency scaling through CPU and GPU, with the owner-approved Llama 3.3 NVFP4 [reference likelihood and behavior controls](experiments/m35-u3-quality/RESULTS.md); the original 256-token Fibonacci reply failed and stays unresolved, the registered [512-token supplement](experiments/m35-u3-quality/FIBONACCI512-RESULTS.md) passes. The distinct qwen3_5 MLX [quality screen](experiments/m35-u3-quality/qwen27/RESULTS.md) passes both repeat pairs and six raw-ID cases (its old empty-final chat smoke is retained). Granted: nothing about general Gemma NVFP4 quality, assistant numerics, new devices or encodings, batching, maximum context or competitive speed. |
| **U4** Numerics as component data, per device (D-126, completed 2026-10-23) | `3cf3118c`, `2b3452de` and the registration commits before it | Admission joins component roles, encodings and device evidence the same way for pinned and unpinned artifacts; a device without evidence runs the exact path and says so in its plan report; no `sm_86` numerical grant. Results ([component-numerics](experiments/m35-component-numerics/README.md)): the generic GB10 scalar schedule follows upstream reduction geometry for all 18 VecQ encodings (182 operand controls); the repaired Gemma2 and Gemma31 screens match all 1,070 original-A teacher scores and both bounded replies, and their three-pair adoption speed screens pass; the two-through-eight-column repair passes 178 upstream operand controls; the original Gemma31 A/D screen stays failed under all four unchanged bounds, the repaired R screen matches the 1,070 scores and its C2 speed screen passes (TTFT 0.996109, decode 0.970889, wall 0.987638); the 14 remaining transfer arms (Gemma26, Gemma31, Qwen GGUF, DeepSeek/DSpark) pass; the first C1 speed screen retained Qwen's failed 1.121499 TTFT median, and the Qwen MMVQ routing repair passed a five-row head/state control and the same three-pair bound. Final: native targets, 174 related checks and the 3,696-test shared suite pass without skips. Recorded failures stay recorded: the frozen Gemma26/Gemma31 assistant, DSpark, DeepSeek target and Qwen GGUF differences, both strict Mia comparisons and the unchanged-target limitation ([LLM results](experiments/m35-component-numerics/LLM-RESULTS.md)); [image transfer](experiments/m35-component-numerics/IMAGE-RESULTS.md) keeps both registered geometries and speed pairs. No new device, untested encoding, maximum context, general batching or full-answer quality claim. |
| **U5** Front-door and scheduling seams (completed 2026-10-22) | `5cde838f` (a), `d9fb7f6a` (b), `5f51b17c` (c), `0798f935` (d), `d53347d9` (e) | **a**: route-owned start/delta/finish/error/keepalive events; the Messages encoder has indexed blocks and incremental JSON inputs (the route is not enabled). **b**: owned structured message parts and checked native/interpreted projection keep text boundaries, tool IDs and JSON. **c**: scheduler-owned cohort, turn, drain and substitute policy with socket-free tests (3,483 shared checks, four model cases). **d**: activation and reclamation as named per-attempt phases (13 model swap, recovery and observer cases). **e**: one concrete `Llm` replaces the 70-hook adapter and tests drive the real engine on fake providers (3,525 shared, 461 AArch64 no-CUDA, 31 model cases across both Sparks). Every serving-loop change took the heavy review; reviews were clean. |
| **U6** IR and planner structure (completed 2026-10-25) | `3ad79f4a`, `1aca44e7`, `59a1f310`, `24849831` | One checked trait table (`src/ir/op_traits.inc`) supplies identity, arity, parameter validation, inference, write sets, layout, partition and decomposition dispatch; GGML validates its own extent limits; all 49 registered rewrite and batch patterns have enforced synthetic match and refusal controls; the boundary check finds no vendor or kernel names under `ir/` or `execution/`. **Revised by F6**: the exact-site recipe comparison U6 added to production ran on every plan miss, no row could match a real model, and dense decoders could not finish a prefill plan; it was removed, and the U6 rank rows (including `7c96e27b`'s re-stamp without re-measurement) are retired. The U6 reports under [fusion-ranks](experiments/fusion-ranks/README.md) are history. |
| **U7a** First shared GDN gate spike | `e0338017` | The 48-head and 16-row whitelist is gone, with checked storage bounds, non-reference-shape correctness and a passing registered 48x1 speed screen ([gdn-gates](experiments/gdn-gates/RESULTS.md)). Other U7a work continues below. |
| **U7a** Ordered reduction and sigmoid HC (2026-10-30) | `974ab31c` | Ordered reduction accepts checked positive widths, slots and rows, with every small slot count specialized and a wide fallback. Sigmoid folding removes its eight-stream cap; scaled SiLU preserves the original finite scale. Non-reference shapes, storage/refusal bounds and five operator screens pass (median time ratios 0.9977–1.0050); two slower schedules remain recorded. HC preparation, F32 norm/fold, Sinkhorn and the other U7a paths remain open. |
| **U7a** MXFP8 vector schedule selection (2026-10-30) | `530b858d` | Three named schedules admit all valid narrow K/N products and choose default preference by GB10 CTA/column class; explicit and device measured ranks remain authoritative. Unknown SM counts and other devices keep the original preference. The unchanged C1 rank keeps its historical evidence; all 13 corrected policy screens pass the declared 10% bound (ratios 0.4650–1.0613), with exact outputs. The first copied-kernel comparator failures remain recorded, with register-count evidence and an unchanged production kernel body. No whole-model speed or all-shape qualification. |
| **U7a** F32 HC norm and ordered fold (2026-10-30) | `2d3a3817` | Checked generic reductions and eight-stream chunks remove logical width/stream caps without workspace. F32 primitive and BF16 rounding controls cover non-reference shapes and grid tails; all 15 legacy operator regression triplets pass, with median ratios 0.990037–1.014815. Qualified kernel bodies and launches are unchanged. Known storage facts preserve primitive fallback; HC preparation, Sinkhorn and other U7a work remain open. No new-shape throughput or whole-model speed claim ([results and provenance](experiments/hc-norm/RESULTS.md)). |
| **U7a** BF16 HC preparation (2026-10-30) | `53299cc0` | A scalar recipe removes preparation's float4/width/eight-stream restrictions within checked storage bounds; optional injection stores one funded F32 inverse RMS per stream row. Qualified vector bodies and launches remain unchanged. Companion row-invariant product capability preserves selected-owner fallback, including whole-weight-view refusal. All 66 focused controls and 15 legacy timing triplets pass (largest ratio 1.043236, drift 1.19362%); no new-shape throughput or whole-model speed claim. Sinkhorn and full carry generalization remain open ([results and provenance](experiments/hc-preparation/RESULTS.md)). |
| **U7a** Standalone Sinkhorn primitive (2026-10-30) | `21e36ca3` | A generic packed F32 matrix recipe uses its funded output for intermediate normalization, accepts checked positive streams and U32 iterations, and preserves the four-stream helper/launch. Finite reference, portable nonfinite, selected-plan/funding, owner, backing and replay controls pass across 54 focused tests. All nine legacy A/B/A triplets pass (ratios 0.990967–1.004734, maximum drift 0.9481%). Full preparation's width/divisibility, stream/carry layout and fused/schema limits remain open; no new-shape throughput or model-speed claim. |
| **U7a** Full Sinkhorn HC preparation (2026-10-30) | `634767ae` | Generic mixing reductions and complete preparation remove width/divisibility/four-stream/row/iteration restrictions within checked storage and the U32 parameter ABI. Funded carries and partials preserve owner lifetimes. Qualified kernels and launches remain unchanged; 19 focused controls and all 27 individual legacy regression triplets pass (largest ratio 1.005351, movement 2.4107%). No new-shape throughput or whole-model speed claim. |
| **U7a** QSA indexer capability (2026-10-30) | `1990f78d` | Generic scalar scores and actual-shape BF16 scratch remove the indexer whitelist while preserving legacy scoring, selection and attention. Native focused checks pass 22/22; all nine legacy regression triplets and independent whole-source review pass. Both main native builds, 4,067 shared and 125 affected-model checks pass; attention/prep/pool limits remain open. |
| **U7a** Shared RMS-norm/suffix-RoPE Q heads (2026-10-30) | [Results and provenance](experiments/qhead-capability/RESULTS.md) | Checked packed F32 geometry replaces width/head/row whitelists, preserving the qualified body and F16 consumer corridor. Nine focused controls pass, including exact native equivalence, independent zero-position numerics and poisoned capture replay. All six legacy cases pass, two after the sole permitted drift repeat (largest accepted ratio 1.073664). Both newly active C1 operation comparisons pass with bitwise primitive outputs (ratios 0.795472–0.823284). Both main native builds, 4,067 shared and 125 affected-model checks pass. The original nonzero ideal-scalar tolerance failure remains explicit; no general new-shape throughput or whole-model speed claim. |
| **U7a** Shared selected-product row layouts (2026-10-30) | [Results and provenance](experiments/selected-product-rows/README.md) | Checked disjoint row permutations replace packed-row restrictions without changing original physical weight parts. Capability-owned output-A encoding admission replaces the matcher whitelist; the qualified Q8 fused kernel stays unchanged. All 21 focused controls, six legacy triplets and independent whole-source review pass. Whole-weight regrouping and generalized fused output-A remain open. Both Spark native builds, 4,082 shared and 168 affected-model checks pass. |
| **U7a** Common-MMA owner attention (2026-10-30) | [Results and provenance](experiments/owner-attention-capability/README.md) | A named shared variant supports additional compiled head sizes and actual KV geometry with funded masks/fixups and stable F32 softcaps. All 16 focused identities and 464 numerical comparisons pass after the reviewed arithmetic repair. All eight final legacy case medians pass; the registered Gemma2 C4 operation comparison has median ratio 0.857840. Runtime head sizes and dynamic carriers remain open; no whole-model speed claim. Both Spark native builds, 4,082 shared and 168 affected-model checks pass. |
| **U7a** QSA preparation/pooling (2026-10-30) | [Results and provenance](experiments/qsa-preparation/RESULTS.md) | Named streaming recipes remove preparation/pooling width, rotation-span and ratio whitelists within checked indexing and storage, preserving qualified kernels and typed owner contracts. The pre-review candidate passed native build, 12 focused CTest identities and all 18 legacy triplets (ratios 0.976391–1.015498, maximum movement 3.15550%). Review repairs for contiguous pool weights and wide RMS accumulation pass a fresh native build and 13 focused identities; independent repair review and merged checks pass. No new-shape throughput, model-speed or attention-head claim ([results](experiments/qsa-preparation/RESULTS.md)). Both Spark native builds, 4,082 shared and 168 affected-model checks pass. |
| **U7a** GDN history (2026-10-30) | [Results and provenance](experiments/gdn-history/RESULTS.md) | Shared storage/index proof removes the eight-tap whitelist, retains the qualified launch and authenticates wide history closures without relaxing other actual consumers. Nine distinct focused CTests pass after the nested-ancestry review repair, containing 18 logical and 12 selected production geometry/encoding combinations, two-owner stores/replay, funding/refusals and a real BF16 U64-tail probe. Four legacy regression cases pass (ratios 0.987039–1.009573; one permitted drift repeat). Independent repair review closes the ancestry finding; merged model gates pass; no wide-throughput or model-speed claim. Both Spark native builds, 4,082 shared and 168 affected-model checks pass. |
| **U7a** Whole-weight regrouping with physical-part authority (2026-10-31) | `9b4f0a7a` ([results](experiments/selected-product-regroup/README.md)) | Whole-weight reshaped 2D row-addressable weights (`[K, N * G]` -> `[K, N, G2, G3]`, such as `attention.mqa`'s `out_a`) execute directly from stored physical parts without fictional part views or grouped copies across all row-addressable decoders in shared selected products (`vector`, `matrix`, `matrix_fma`, `vector_glu`), matching the CPU reference executor. All 17 focused selected-product tests, 58 IR tests, 126 planner tests, 27 GPU decode tests, and 116 regression tests (344 total) pass without skips. |
| **U7a** Capability-selected MoE routing/combine/GLU and lowering shape-literal cleanup (2026-10-31) | `b16724d2` | `MakeRoute` dispatches `kDsv4RouteName` and `kGemmaRouteName` by `Selected(id)`, `AcceptsMoeRouter`, `AcceptsMoeGlu` and `AcceptsGatedCombine` enforce the exact shape, stride, alignment and signed-extent bounds of `CheckMoeRouter`, `CheckMoeGlu` and `CheckMoeCombine` (so unsupported forms fall back to primitive decomposition in the planner), `kRmsNormMulRope` lowering replaces inline `512/64/8192/448` shape literals with `Dsv4QHeadLegacy`, and post-`Bind()` lowering enforces `CheckMoeRouter`, `CheckMoeGlu`, `CheckMoeCombine`, `CheckDsv4Route` and `CheckDsv4Combine`. All 409 focused CPU and GPU tests pass on `spark` after closing three review findings. |
| **U7a** Fused output-A shapes and encodings (2026-10-31) | `51567bce` ([Report](experiments/dsv4-outa-capability/README.md)) | Multipart 2D row-addressable non-view weights (`RowAddressable(w.format)`) reshape directly in `DecomposeInverseRopeGroupedMatMul` without `b.Cont` or `UnitBytes` failures. `Dsv4OutA` generalizes from hardcoded model literals (`4096, 8192, 1024, 512, 64, 448`) to validated positive head dimensions, groups, ranks, YaRN/RoPE spans, and 9 weight encodings (`F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL`), preserving the qualified verbatim `ds4_product::OutA` launch for legacy GB10 Q8_0 geometries and executing a zero-scratch generic CUDA warp-per-output kernel for general shapes and encodings. All 294 focused CPU and GPU unit tests pass across five suites (`ir_test`, `planner_test`, `ggml_lower_dsv4_test`, `ggml_lower_dsv4_gpu_test`, `dsv4_stages_test`) on `spark-b`. |
| **U7a/U7b** Family-named kernel files/implementation IDs rename & boundary model-dimension literal lint (2026-10-31) | `22592c89` | Renames all 33 family-named kernel files in `src/kernels/ggml/` (`dsv4_*`, `gemma_*`) and all 23 family-named implementation IDs (`ggml.dsv4_*`, `ggml.gemma.*`, `llmp.dsv4.*` to neutral `ggml.hc_*`, `ggml.topk_moe.*`, `llmp.moe.*`, `llmp.hc.*`, `llmp.mqa.*`). Generalizes remaining model-dimension literals from `capabilities.cc`, `mul_mat_q.cu`, `mul_mat_q2_d2r.cu`, `mul_mat_q_glu.cu`, and `validate_ext.cc`, moving the 13-row conv2d evidence table to `measured_ranks.h`. Implements U7b `family` and `dimension` lint in `tools/llmp_boundaries.py` enforcing the `HARDWARE_AND_ALGORITHM_CONSTANTS` allowlist, rejecting model-family file basenames and implementation IDs, rejecting equality/inequality checks against literals `> 512` in `capabilities.cc` and `lower.cc`, with unit test coverage in `tools/tests/test_boundaries.py`, and updates `docs/workflow.md` step 2 review criteria. All focused CPU/GPU tests pass on `spark-b`. Closes U7b. |
| **U7a** Owner-attention dynamic carriers and runtime head sizes (2026-10-31) | `e1e6a561` ([results](experiments/owner-attention-capability/README.md#spike-9-u7a-dynamic-carriers-and-runtime-head-sizes-2026-10-31)) | `ir::kMaxOwnerCohort` raised from 64 to 255 matching the segment identity domain `0..254`. `Lowering::MakeOwners` preserves `p.offset` on `llmp.flash_attn.owner_roots.mma_common` across multi-carrier cohorts rewritten by `OwnerRewrite`. Post-`Bind()` validation loop checks `CheckFlashAttnOwnersCommonNode` and `CheckFlashAttnOwnersNode`. `Bounded` static assertion in `fattn_owner_kernel.cuh` relaxed for `Common` to enable compiled MMA heads with `Bounded=true`. `OwnerCommonShape` and `AcceptsOwnerAttentionCommon` admit runtime heads (`OwnerHeadDimValid`), bounded roots, and non-256 cells. Non-compiled heads, softcaps, and unaligned cells run `flash_attn_owner_runtime_f16` with online softmax, warp-coalesced loads, and early mask-infeasible prune. Closes U7a. |
| **U7c** Schedule-products screen and capability enablement (2026-10-31) | `612b5911` ([results](experiments/m35-u7c-schedule-products/README.md)) | Screens `compact_experts`, `pair_experts`, `pair_glu`, `pair_glu_q8`, `dense_pair`, `vector_floats` and `d2r_experts` across Qwen3.8 GGUF and NVFP4, Gemma 4 26B-A4B GGUF, Gemma 2/3/31B dense projections, and DeepSeek/DSpark (`ScheduleProductsCrossFamilyScreen`, 58 operator rows with `ExpectSameBytes` bit-identity controls, plus 8K C1 `AB/BA/AB` runtime checks on `spark-b`), enables bit-identical `compact_experts`, `dense_pair`, `pair_experts`, `pair_glu` and `pair_glu_q8` by default in `planner::ProductPolicy` with `no_product <choice>` opt-out syntax, sets `compact_expert_min_rows 1024` on Gemma 4 26B-A4B's MoE policy rules (Qwen3.8 GGUF 8K TTFT −12.14%, wall +11.83% tok/s; Gemma 4 26B-A4B 8K TTFT −5.27%, wall +4.38% tok/s; 100% bit-identical greedy tokens), and retains `d2r_experts` (non-bit-identical, rule 11) and `vector_floats` (+3.1% to +16.8% slower on Qwen3.8's `2560x512` router) as explicit per-mapping opt-ins on `deepseek4`/`dflash`. Closes U7c. |
| **U7d** Quantized KV head size 128 (2026-10-30) | `ba9e9ec3` | Native Q8_0/Q4_0 vector kernels, softcap and blocked-state primitive fallback replace the D128 refusal. Layout, byte and launch-grid bounds are checked before binding. Synthetic NMSE stays below 5e-4; native/upstream GPU-work ratios stay below 1.063. Encoded payload is 53.125%/28.125% of F16, but both quantized paths are slower than the F16 vector control. Q8 remains default-off per alias; Q4 is kernel-only; no model-quality qualification. |
| **U7d** Dense MXFP8 import-time scale atoms (2026-10-30) | `34f1fe9d` | Whole atoms are prepared losslessly at import, excluding paged row tables; partial atoms stay split. The prospective C1/C2/C4 plain/MTP comparison passes all twelve phase bounds, exact semantic/work controls and integrated native/shared/model checks. Executed target prefill removes 312 bulk swizzles; no activation or resident-weight reduction is demonstrated, and catalog boundary occupancy grows by 2.5–8.8 MB. Original operator and repair screens remain failed; adoption is the separately registered D-085 product tradeoff, not general speed or peak-memory qualification. |
| **U7d** Packed Q1_0 / IQ1_M device coverage (2026-10-30) | `45927a4` | Shared packed products, same-format GLU, grouped experts and row gathers preserve source blocks. IQ1_M uses F32 throughout and declares no F16 MMA; Q1_0 retains its qualified F16 arithmetic plus F32 alternatives. Native storage identities and consumed-byte grouped bounds support tightly packed experts. All 70 focused tests and the single registered informational screen pass on Spark B; main's two native builds, exact 4,060 shared coverage and 80 affected-model checks pass. Transient prefill expansion is covered by `ggml.mul_mat.cublas_q` below; checkpoint/quality/speed qualification remains open. |
| **U7d** Prefill Q1_0 / IQ1_M dequantize-to-F16 + cuBLAS rung (2026-10-30) | [Results and provenance](experiments/m35-q1-dequant-cublas/README.md) | `ggml.mul_mat.cublas_q` dequantizes contiguous `Q1_0` and `IQ1_M` weights into transient scratch and runs cuBLAS GEMM (`Expansion::kTransientWorkspace`, refused for decode rows `1..max_decode_rows` under D-108). Dynamic priority (`priority_for = 2` for `IQ1_M` and non-MMA targets, `1` for `Q1_0` on `sm_80+` with `kBf16Mma`) selects `cublas_q` for `IQ1_M` prefill (`M > 16`, up to 38.4 TFLOPS and 4.64x–4.88x faster than `decode.matrix_fma.iq1_m` at `M=512` on GB10) while preserving `decode.matrix.q1_0`'s faster on-chip FP16 MMA tile kernel (42.1 TFLOPS without workspace expansion). All 131 focused CPU/GPU tests pass on `spark` after closing four review findings. |
| **U7d** Block-scaled FP8 E4M3 device coverage (2026-10-30) | `f880ea79` ([results](experiments/m35-fp8-scaled/README.md)) | Shared `fp8_scaled.split` on-chip decode products (`vector`, `vector_glu`, `matrix` BF16 MMA, `matrix_fma`, `grouped`, `rows`) cover U3b's `Encoding::kFp8Scaled` (`Layout::kSplit`) across resident, row-paged (`block_rows == 1`) and expert-array weights, including stacked projections, partial tail blocks and non-segment-multiple column blocks. All 80 focused CPU/GPU tests pass on `spark` after closing three review findings (ceiling-division overflow, row-paged `LowerStep` part creation and non-measuring `expert_part` binding); GB10 sanity throughput reaches 231–236 GB/s at 1 row and 13.7–16.5 TFLOPS at 128 rows. No checkpoint quality or model-speed qualification. |
| **U7d** MCG EXL3 integer 2/3-bit coverage (2026-10-30) | `d3277d79` | Shared packed GEMM, multi-GEMM, GEMV and reconstruction admit K2/K3 with actual per-rate occupancy; existing K4/5/6/8 frozen tuning and numerical pins stay unchanged. Independent CPU decode/product, tile/configuration, guarded operands and fallback controls pass. All 27 operator cases pass the declared output bound; eligible GEMV is 1.14–3.00 times faster than default packed GEMM. The upstream pin and MIT/core tier are unchanged, with new instance files and patch hashes recorded. 3inst, mul1, other rates and EXL3 prefill competitiveness remain open; no new checkpoint qualification. |
| **U7d** 3inst EXL3 device coverage (2026-10-30) | `1458a65c` | K2/K3/K4 have packed GEMM, multi-GEMM and reconstruction; K4 has GEMV, K2/K3 use real GEMM fallback. Physical parts, occupancy, binding and tuning carry exact codebook identity. Existing MCG pins and numerical goldens are unchanged. All 54 operator cases pass; nine 3inst K4 GEMV/GEMM ratios are 0.335–0.857. The pinned MIT/core source closure adds three audited instantiation units with no kernel-body changes. Mul1 and higher rates remain open; no new model or quantization-quality qualification ([source and results](experiments/m35-exl3-3inst/README.md)). |
| **U7d** Mul1 EXL3 integer coverage (2026-10-30) | `ad5f8f28` | K1–K8 packed GEMM, multi-GEMM and reconstruction, with real K2/K3/K4 GEMV and exact per-rate occupancy/parts. Final focused 52 and trellis 6 pass with no skips; source mechanism 61 and focused closure pass. The fixed 126-case screen includes 72 mul1 cases; its 24 GEMV/GEMM ratios are 0.3330–0.9043, maximum paired relative L2 is 0.0003102. Existing MCG/3inst pins, goldens and ranks are unchanged. The pinned MIT/core source extension adds only upstream instantiations; no new checkpoint/model qualification or prefill competitiveness claim ([results](experiments/m35-exl3-mul1/README.md)). Both main native builds, 4,067 shared and 125 affected-model checks pass. |
| **U7d** Complete EXL3 integer rate coverage across 3inst, MCG and mul1 K1–K8 (2026-10-31, Spike 12) | `69bc68ee` ([results](experiments/m35-exl3-integer-complete/README.md)) | Pinned upstream source adds the remaining 7 unchanged compilation units (`exl3_comp_unit_{1,5,6,7,8}_cb0.cu`, `exl3_comp_unit_{1,7}_cb1.cu`) and patch `0007-llmp-all-integer-instances.patch` instantiating all 24 `(codebook, k_bits)` combinations for GEMM, multi-GEMM (384 table instances) and reconstruction. GEMV covers upstream's shuffle-extraction set (MCG K2/3/4, 3inst K4, mul1 K2/3/4), with real GEMM fallback on all other 17 combinations and large K3 shapes. `RateCompiled` and `CheckWeights` admit all 24 variants. All 216 screen cases complete on `spark` (`--gpu`) with 0 cases > 10% slower and max paired relative L2 of 0.0003102 (bound 0.00390625). Focused unit tests (tables 3/3, trellis 7/7, linear 11/11, selected 16/16, validate 17/17, kernels 2/2) and source closure pass without skips or errors. Closes U7d's EXL3 rate coverage item. |
| **U7d** Complete GGML block weight coverage and Format Coverage Matrix (2026-10-31, Spike 13) | this commit ([results](experiments/m35-u7d-format-coverage/README.md)) | Adds on-chip decode products (`vector`, `vector_glu`, `matrix`, `matrix_fma`, `grouped`, `rows` in `src/kernels/decode/`) and prefill dequantize-to-F16/F32 cuBLAS support (`ggml.mul_mat.cublas_q`) for `TQ1_0`, `TQ2_0`, `Q8_1` and `Q8_K`, completing device decode and prefill coverage across all 26 `numerics::kBlockWeightEncodings`. Adds `execution::FormatCoverage` and `execution::FormatCoverageText` querying the composed registry across all 104 accepted formats (98 weight + 6 state) and verifying that every accepted weight format and supported state format has an eligible device decode and prefill path. All 83 focused CPU and GPU tests pass on `spark-b`. Closes U7d and U7. |
| **U7e** Qwen2 batching (2026-10-30) | `66f23071` | FP16 and EXL3 4.0/4.5 use the shared dense policy and four-owner approvals. Actual C1/C2/C4 waves pass distinct ragged-history, solo-greedy and per-owner spill/restore controls. A held-out 802-target comparison passes the declared likelihood bounds before twelve production EXL3 digests are re-pinned. Short C4 decode rises 2.3–3.2 times; FP16 and EXL3 end-to-end comparator gaps remain open. No full-context C4 quality or general speed qualification ([results](experiments/m35-u7e-qwen2/README.md)). |
| **U8** Image pipeline as data (completed 2026-10-23) | `c1953ab9`, `48bbb5ed`, `de3c1a50`; F8 `b5b1143d` | Qwen-Image's VAE decoder and DiT block wiring are mapping-owned stage-graph recipes (D-122); import-time recipes account for every source tensor as consumed or explicitly omitted. Exit 1 passed: identical images from the data-driven import (the pinned BF16 full image comparison and frozen pixel digest; the Q4 repeat screen proves completion and determinism only). Exit 2 passed as a bounded native component-import and stored-topology proof for the pinned Ming transformer and first-frame RGBA VAE, with no Ming-specific importer, compiler or runtime wiring; no composed Ming pipeline, serving or image quality is claimed (F8: the second configuration now imports through the one Qwen-Image VAE mapping). Final validation: the 72-path source manifest `0eca5914...`, both Spark native builds, 3,751 shared tests from two complete Spark splits plus three repaired fixtures and 111 focused final tests (not one full-suite rerun on one snapshot), 26 model checks across both Sparks ([evidence](experiments/m35-image-pipeline-data/RESULTS.md)). |
| **U10** Review leftovers (re-verified 2026-10-22) | `dfb22fd9`, `5ec811a4`, `0aa2ffde`, `3bc9a041`, `63cd170d` | Checkpoint, artifact and direct-I/O readers pin the selected regular object before opening it, and a buffered retry uses the same object; ordinary spill and restore keep drafter continuation features (logical replacement still clears them); each activation owns a paid receipt retained by its asynchronous eviction and handoff, and observer names and metadata are paid before allocation (3,458 shared checks and seven swap controls, five on real artifacts); existing regular files are pinned before write/create I/O (nine deterministic race controls). Count/catalog, pending-counter, `CheckOwners`, HTTP deadline/half-close and heap-trim findings are fixed or retired. |

Merged U7a/U7e verification (2026-10-30): native builds on both Sparks;
4,007 shared checks across a bounded run, its remaining cases and one corrected
attention-selection assertion; 52 selected model entries on `spark`. All pass
with no skips. Workstation changed-file format, syntax, boundaries and the
2,636-file REUSE/header check pass under `hostlock shared`.

Merged quantized-KV/EXL3 verification (2026-10-30): native builds on both
Sparks; all 4,011 shared checks (CPU on `spark-b`, GPU on `spark`) and 42
selected model entries on `spark-b` pass, with no skips. Independent review
and challenge are clean; changed-file formatting, boundaries and the
2,643-file REUSE/header check pass under `hostlock shared`.

Merged MXFP8 schedule verification (2026-10-30), checked with the companion
prompt-publication spike: both Spark native builds; 4,024 unique shared checks
across two splits and a corrected versioned-rank fixture; 160 focused CPU
checks under `hostlock shared`; 125 selected model entries across bounded
timeout/resume batches on both Sparks and a corrected joined-MTP fixture on
`spark`. All pass without skips. Changed-source formatting, boundaries and
the 2,646-file REUSE/header check pass. Independent review and challenge are
clean; the two fixture corrections were checked by main.

Merged row-layout/QSA-preparation/owner-attention/history verification
(2026-10-30): both Spark native builds pass on the final source; 4,082 unique
shared checks (3,572 CPU on `spark-b`, 255 GPU on each Spark), 168 affected-model
checks across six bounded exclusive jobs, and 278 scoped x86 CPU controls pass,
with no skips. Independent whole-source reviews and their targeted repair
followups close all findings. The model selection adds the touched Gemma areas
to the preceding dense/Qwen3.8/DeepSeek union; it is not an all-model sweep.
Changed-source formatting, pinned REUSE, the 2,697-file header check and the
750-file portability check pass under `hostlock shared`.

The initial portable/shared runs exposed three obsolete selection assertions:
PLE’s nine-tap F32 history now uses the shared copy, and two synthetic joined
Gemma4 prefill fixtures now select common MMA. Main checked the stronger
state/recipe/geometry assertions; no production code or bound changed. The
final CPU set is rerun in full. The GPU results predate these two test-file
repairs; each host’s final full native rebuild proves all 37 GPU executables
byte-identical before/after, so those passing results remain applicable.
This is neither a GPU rerun after repair nor cross-host binary identity.
Both final CTest inventories have 4,330 entries and SHA-256
`3e59b0b4bb6a094f4422ff244c9cad4044107dc572e520dfae64614cc97612f3`;
the 41-input final source manifest is
`df61ea3ddca875710e094d7c55d12e7480fde1b29112a8883852a454f2575d53`.
Initial failures, source/binary manifests, positive supervisor waits and exact
XML audits remain outside Git under `/tmp/llmp-m35-orchestrator-W5cvJM` until
milestone closeout. M3.5 and U7 remain open.

Shared prompt-completion publication (`7e34a9e3`, 2026-10-30) now keeps the chosen token
inside its prompt session until direct generation handoff. Scalar, joined and
mixed prefill preserve injected state and assistant features; score, sampling,
tool and resume consumers retain their existing contracts. Malformed retired
results clear only the affected owner before reuse. Short real-model state,
pending-anchor and full-head controls pass; the two C1 factors are small
relative to bookend movement ([results and provenance](experiments/prompt-gpu-tokens/README.md)).

Also landed in this range, outside the U numbering: the native tool-call
foundation (`13b73a91`, `87470b22`, `c7b1b142`, `252794d0`, `0b0fe276`;
[tool-calls.md](tool-calls.md)), with one bounded real-model and client
qualification on 2026-10-22 (six native Qwen API transactions and one pinned
OpenCode 1.19.3 task, [results](experiments/m35-tools/RESULTS.md); broader
served-model and client qualification is open), prefix reuse
([m35-prefix-reuse](experiments/m35-prefix-reuse/README.md)), native SHA-256 on
ARM (`ee300f6e`), seven-day idle conversation retention (`85408951`) and the
Ubuntu 26 harness restoration (`4a86b43f`).

## Foundation review fixes

A cross-verified review of `ca32156b..265c821a` found that broken image
serving, the memory modes, the agent (tool-call) path and the exact-site
comparison machinery in production kept the U-series from being a clean
foundation. The owner (2026-10-25) asked for every finding and suggestion to be
fixed; each slice landed as one reviewed commit, with verification in batches
(owner, 2026-10-26; `66ba9fc2`).

| Slice | Commit | What changed |
| --- | --- | --- |
| F1 | `0d01dda5` | A closed request-scalar vocabulary (every Qwen-Image request was refused at `265c821a`; its text encoder could not import); image generation in the default models set; dense RoPE scaling types mapped or refused instead of run as YaRN; the IMROPE capability aligned with its check; the 256-block scale-atom cap removed. |
| F2 | `f70ebdef` | Live pool target (the dedicated pool charged within the budget; pressure and release free backings first); the shared-mode shrink formula and floor; `SetBudget` as a scheduler command; a device-aware default mode and discrete sizing; D-124 accepted. |
| F6 | `0d86ee9b` | Exact-site comparison moved out of production to `benchmarks/` (about -27k `src/` lines); coarse, versioned `FusionRank` rows in `src/` (none shipped at that commit); a re-check at Qwen-Image VAE shapes kept the fused spatial channel norm (4.5-5.7x faster there). |
| F3a | `971a2c24` | Tool calls: bounded JSON depth, growth-funded output, one request-local refusal channel, one grammar shared by parser, sampler and judge, Llama leading-JSON calls, self-opened reasoning, marked forced spans, linear-time result association. |
| F4 | `e0aa811c` | One fence-proof unproven-work contract with recover-then-serve tests per owner; MTP drafting after plain steps; image fence acknowledgement and request layout; row-read settling; checkpoint staging re-reserved after a fence; history copies. |
| F5 | `2e38631c` | Output delivery as host-only state; one cohort decision function; kept-record commit by descriptor; clock-skew and lock-file edges; a startup allowance that no longer sums sequential phases; the shared-mode floor of the state requests hold; a memory release that waits at most one turn. |
| F3b | `999c2c48` | Device greedy and verify kept when the tool mask is the identity; lazy and class-based masks; template-derived openers; every declared tool rendered ([tool-sampling-speed](experiments/tool-sampling-speed/README.md)). |
| F9 | `5061c346` | Import publication 2-4x faster (one parallel post-write hash pass); reuse provenance; unclassified config keys refused; fuzzing of the newer routes; component-declared import transforms. |
| F12 | `49b2f0af` | Every model test that already failed at `265c821a` fixed, re-recorded with evidence or corrected (stale frozen digests, the Gemma Q8 cache admission, Gemma 4 tool rendering, the gemma2 store artifact, the Qwen3.8 quantized-head tests); drafter tap-row restore; env-gated skips run by default or are justified; the DeepSeek-to-Qwen3.8 8K continuation difference bisected and fixed ([frozen rows](experiments/m35-f12-frozen/README.md)). |
| F13 | `4348ba08` | Known open defects: RE-050 (head wider than the tokenizer), RE-052 (start-up guard against page cache), RE-031 (reference top-k ties), the metadata-funding and tap-row items and the M3.6 record's carried lifecycle, planner and test-infrastructure defects. |
| F8 | `b5b1143d` | A vendor-free selected-operation interface, no kernel-source include cycles and a stricter boundary check; one mapping value language, one Qwen-Image VAE mapping and a shared tensor-name dictionary. |
| process | `66ba9fc2` | Verification in batches; one-pass heavy-path review and challenge; a 900 s shared-set job. |
| harness | `4a86b43f` | Harnesses restored after the Ubuntu 26.04.1 upgrade (glibc 2.43, NVIDIA 595.99.02 on the workstation). |
| F7 | `3be174f0` | Measured rank rows instead of capability vetoes (GGML's MMVQ at 2-8 columns where faster, fused GLUs split where the decomposition is >5% faster; one-pass 8-column VecQ measured slower and dropped), upstream prefetch, a row-strided `llmp.argmax`, stable op identity in digests, cheaper inference and planning; geometric decode buckets built but off until attention skips masked tiles ([vecq-columns](experiments/vecq-columns/README.md)). |
| F13 follow-up | `1564dcd6` | Padding head rows bounded on the device in the heads component: every greedy argmax reads each row's first tokenizer-size logits in place, so padded heads (Qwen3.8, Qwen2.5) keep device greedy in joined waves (RE-050). |
| F10a | `c36589b2` | Hygiene and docs: see below. |
| F14 | `faa99893` | The test-suite audit: dead helpers out, duplicated bodies shared. |
| F10b | `79c6586a` | The closeout checks: [campaign final verification](#campaign-final-verification-f10b-2026-10-29); not passed. |
| F15b | `3c9a938f` | Prompt scores explained (RE-063); wide-output GLU rank rows (an `n` band): the Gemma 4 31B assistant screen −2.01% against M3.6. |
| F15a | `e4e5d8e1` | MTP prompt catch-up, prefill lookahead bounds, a chunk-weighted gate decode rate: every F10b speed failure passes against M3.6. |
| F10c | `ea1bbf5e` | The workstation `native` and `cpu-asan` tiers: [F10c](#f10c-workstation-tiers-2026-10-29); RE-051 fixed and the nine sanitizer findings it hid. |
| F16 | `098fcf89` | Plans build about a third faster with every layout unchanged: [F16](#f16-lowering-placement-cost-2026-10-30). |
| F17 | `ccd645a8` | Parser ownership and output funding: [F17](#f17-parser-ownership-and-output-funding-2026-10-30). |
| F18 | `7c73a033` | Image import funding and tensor indexes: [F18](#f18-image-import-funding-and-indexes-2026-10-30). |
| F19 | `c5c59052` | Owned-region pool transfers: [F19](#f19-owned-region-pool-transfers-2026-10-30). |
| F20 | this commit | Paid compiler-owned inference memoization: [F20](#f20-owned-inference-memoization-2026-10-30). |

## F10a hygiene (2026-10-28)

- **Raw experiment data (rule 8).** Deleted from `docs/experiments`: 28 raw
  dumps (the 343 KB implementation-identity registry dump, the per-run
  `pins.json` bundles with `/tmp` paths, identity maps and crosswalks, the
  relational-plan self-test, the source-change ledger, the identity-helper and
  compiler-delta receipts, the artifact-publication proof, job-telemetry
  sampling refreshes, metadata and source-hash inventories) and 44 Python files
  (12 test files no gate ran, and the run-once drivers, freeze and launch
  scripts of the per-model protocols). Kept: every README, RESULTS, PROTOCOL
  and registration file and every pre-registration (owner, 2026-10-25), the
  aggregates, and the harnesses a README rerun recipe needs
  (`m35-component-numerics/{capture,greedy_capture,plan_reports,reference_inputs,compare_image}.py`
  with `llm-capture-pins.json`, `m35-u3-quality/{reference,native,fibonacci512,collect_*,prepare_*,validate_reference_cli}.py`,
  `tool-sampling-speed/agent_e2e.py`).
- **One test-store resolver.** `LLMP_TEST_V1_STORE`, else the models
  directory's `artifacts`, for `tests/support/v1_frozen.h` and for
  `speed_gate.py`, `k1_quality.py` and `swap_table.py` (`speed_gate.v1_store`).
  The milestone-named `u2-v1-artifacts` and `m36-v1-artifacts` names are no
  longer read; both Sparks already link `artifacts` to the existing store.
- **Leftovers handed over from F14.** Doc links to the deleted
  `benchmarks/paging_cases.h` and the `OpLine` marker fixed; stale comments in
  `composition_test.cc`, `artifact.h` (it no longer reads v0), `exl3_linear_sweep.cc`
  and `gemma_engine_greedy.cc`; three unused constants removed from
  `v1_frozen.h`; the FP16 adapter's refuse-only options deleted; the ModelOpt
  publication test uses the fixture's 38 pins (`qwen38_modelopt_pins.h`).
- **Native-tier fix.** `Prefetches` in `kernels/ggml/vecq.cu` is `[[maybe_unused]]`:
  the `native` preset's sm_86 pass never references it (only the sm_121 pass
  does), and `-Werror` made nvcc's warning #177 an error; the GB10 SASS is
  unchanged.
- **Docs.** Tool-qualification wording, `EngineLlm` references, the release
  route in runtime-serving.md, stale `PlanGraph` comments, GGML patch 0010's
  current use ([upstream/ggml.md](upstream/ggml.md)), AGENTS.md "Current
  status" and the doc map.

## Campaign final verification (F10b, 2026-10-29)

**Not passed.** The final tree is faster than M3.6 for most families and every
swap is exact, but two families regressed in speed, the Gemma 4 31B assistant
screen fails, and literal-route prompt scores changed for Qwen3.8 native and
Gemma 4 while greedy decoding stayed byte-identical. Each item below needs an
owner decision or a fix slice; none is an accepted exception yet.

**Arms.** M3.6 gated against each host's frozen `1facc957-fixed` install, and
its final table ran `final-d373a1bf` (`53c2610b`). Neither can run any more:
the v0 stores were retired on 2026-10-23 and both installs' executables were
removed ([storage cleanup](environment.md#retired-spark-data-2026-10-23)). The
old arm is therefore `53c2610b` rebuilt from Git on each host on 2026-10-28
(`spark-native --locked`, the M3.6 SDK `aarch64-2c4eb5b2f68f3fa5`; runtime
`94e88837…` on `spark`, `e9e79c11…` on `spark-b`), serving M3.6's own v1 store
`m36-v1-artifacts` with M3.6's IDs. It reproduces every M3.6 quality value
exactly (NLL and score digest for all eight LLM configurations, and the image
pin `93356574…`), so it is the M3.6 final state. The new arm is `c36589b2`
(this record's tree; SDK `aarch64-8486b6bf58a61039`; runtime `44620d94…` on
`spark`, `c851db0b…` on `spark-b`), serving `artifacts` with the IDs in
`tests/unit/data/v1_frozen/v1-ids.json`. Both arms got the same per-family
settings (M3.6's gate templates, only IDs and store differ) and no diagnostic
switch: neither arm has the baseline defect that `LLMP_DIAGNOSTIC_SKIP_TURN_CHECKPOINTS`
matched. The new arm runs in the default memory mode (`dedicated` on the GB10,
D-124).

**Protocol.** M3.6's tiered pass ([m36-record](m36-record.md#final-speed-verification),
[m36-final](experiments/m36-final/README.md)): a 2-block ABBA per family, passing
when every gated metric's mean slowdown is at most +0.5%; any metric above it
runs the registered gate (`speed_gate.py` minimum blocks, extended while
CONTINUE). Positive is slower. Each family ran wholly on one host, the clean
page cache of build trees, SDKs and both stores was dropped before every session
(RE-057) and the GPU temperature logged after every run.

**Hosts.** `spark` (`spark-c4e2`) and `spark-b` (`spark-56f5`), both Ubuntu
24.04.5, kernel 7.0.0-1019-nvidia, driver 580.178.04, unchanged by the
2026-10-28 update ([environment](environment.md#os-update-2026-10-28)). GPU
39–50 °C at each queue's start, 59–70 °C during the gates, SM clock 2398–2411 MHz.

| Family (host) | Tier, blocks | Verdict | Speed against `53c2610b` (slowdown; mean, upper bound where gated) | Peak, new minus old | Quality against M3.6 (new arm; quality control passage) |
| --- | --- | --- | --- | --- | --- |
| Gemma 2 2B (spark) | 1, 2 | PASS | every metric faster: decode −4.3%/−5.5% (C2/C1), prefill −1.9%/−4.0%, wall −4.1%/−4.2% | +4.13 GiB | NLL 3.5649091 against 3.5635005 (PPL +0.14%); replies equal; per-target agreement 93.1% (tripwire 95%) |
| Gemma 3 4B QAT (spark) | 1, 2 | PASS | every metric faster: decode −3.1%/−4.6%, prefill −1.0%/−3.5% | +3.09 GiB | NLL 3.6733320 against 3.6681064 (PPL +0.52%; M3.6's accepted exception, now +0.62% from its baseline); replies differ |
| Gemma 4 26B-A4B (spark) | 1, 2 | PASS | every metric faster: C1 decode −5.7%, C4 decode −2.2%, C4 prefill −0.7% | +18.15 GiB | **NLL 9.9205757 against 9.7916674 (PPL +13.8%, mean abs. per-target 0.86)**; replies equal |
| Gemma 4 31B (spark) | 2, 9 | **PASS** | C4 decode +0.55%, upper +0.94% (CONTINUE at 7 and 8 blocks: +0.60%/+1.12%, +0.58%/+1.02%); C1 decode −3.7%, prefill −0.3%, C4 prefill −1.1%, wall −1.1%/−2.3% | +22.79 GiB | **NLL 9.7004038 against 9.5749964 (PPL +13.4%, mean abs. 0.72)**; replies equal |
| Gemma 4 31B assistant (spark, `assistant_gate.py`, 8 blocks) | — | **FAIL** | **+3.58%, bound [+3.12%, +4.05%]** (1.3507 s against 1.3045 s for 32 committed tokens; every block +3.0% to +4.5%; the same verified and drafted counts) | — | not scored |
| Qwen3.8 native + MTP (spark-b) | 1, 2 | **FAIL** (not extended) | **decode +31.2%/+26.5%/+26.8% (C1/C2/C4; 49.36 → 37.62 tok/s at C1), wall +12.5%/+6.5%/+11.5%, C4 prefill +5.8%**; C1/C2 prefill −2.8%/−1.6% | +23.89 GiB | **NLL 2.8031018 against 2.7564455 (PPL +4.78%, mean abs. 0.50)**; replies equal |
| Qwen3.8 GGUF (spark-b) | 2, 4 | **FAIL** | **C1 prefill +1.80%, upper +2.35%** (6.508 → 6.625 s; +1.3% to +2.0% in every run); decode −4.9%/−6.4%/−11.8%, C2/C4 prefill −1.2%/−0.2%, wall −0.8% to −2.8% | +47.74 GiB | NLL 2.8432115 against 2.8596571 (PPL −1.63%, mean abs. 0.32): M3.6's accepted exception, now on the other side of llama.cpp b11254 by about the size of llama.cpp's own fused/unfused spread (1.75%) |
| DeepSeek V4 Flash, plain waves (spark-b) | 1, 2 | **FAIL** (not extended) | **C2 decode +10.1% (38.18 → 34.68 tok/s, every run)**; C1 decode −9.0%, C4 decode +0.04%, C2 prefill +0.50%, others at most +0.4% | +4.69 GiB | NLL 2.7937083 against 2.7939955 (PPL −0.03%, mean abs. 0.10); replies differ (U4's recorded scalar-schedule transfer) |
| DeepSeek V4 Flash, DSpark waves (spark-b) | 2, 5 | **PASS** | C1/C2/C4 decode −10.0%/−10.9%/−17.6%; **C4 wall −3.95% (M3.6's accepted +0.94% exception is resolved, RE-059)**; C2 prefill +0.21%, upper +0.77% (CONTINUE at 3 and 4 blocks) | +4.83 GiB | as the plain waves |
| Qwen-Image-2.1 (spark) | 2, 8 | **PASS** | `generation_s` +0.61%, upper +0.91% (34.13 → 34.34 s; CONTINUE at 6 blocks, +0.58%, upper +1.02%) | +37.11 GiB | pixels `93356574…` in every run of both arms (the M3.6 pin; its PSNR/SSIM carry over) |
| Llama 3.2 1B Q8_0 (spark-b, new baseline) | — | baseline | C1 decode 149.4, C4 decode 383.5 tok/s; prefill 0.487/2.040 s; wall 95.7/153.3 tok/s | peak 6.15 GiB | not scored |
| Llama 3.2 1B Q4_K_M (spark-b, new baseline) | — | baseline | C1 decode 208.5, C4 decode 453.0 tok/s; prefill 0.484/1.985 s; wall 117.0/166.5 tok/s | peak 5.23 GiB | not scored |
| Qwen2.5 0.5B FP16 (spark-b, new baseline) | — | baseline | C1 decode 203.6, **C4 decode 203.8** tok/s; prefill 0.797/3.148 s; wall 90.1/93.4 tok/s | peak 4.35 GiB | not scored |
| Qwen2.5 0.5B EXL3 4.0 (spark-b, new baseline) | — | baseline | C1 decode 251.4, **C4 decode 253.1** tok/s; prefill 2.242/8.662 s; wall 46.7/48.6 tok/s | peak 3.12 GiB | not scored |

The dense-decoder rows are one block of four runs on the new arm (run-to-run
sd at most 0.6% except C1 prefill 1.5%), through two gate families this slice
added (`llama32`, `qwen25`: `[models]` context 8,192, chunk 4,096, four slots,
26,000-character prompts, C1 and C4); they are the baseline a later gate
compares with. Qwen2.5's approval admits one owner: four slots run "served,
unqualified" and its C4 cells decode no faster than C1 (a C4 prefill is four
C1 prefills), so Qwen2.5 does not batch.

Peak memory is the whole-node `MemAvailable` drop. The new arm's dedicated
pool fills the budget's headroom at start, so its peaks are larger by design;
it leaves 2.3–3.2 GiB available beside Qwen3.8 and DeepSeek (old arm 7–51 GiB).
That margin is what RE-057 warns about: block 3 of Qwen3.8 GGUF and of DSpark
first ran right after a bisect build whose tree the sessions' cache drop did not
cover; one GGUF new run prefilled 2.2× slower and one DSpark priming run lost its
C4 decode window. Both blocks were set aside and rerun after the drop covered
that tree.

Qwen3.8 native and DeepSeek plain waves were not extended to the registered
gate: their 2-block lower bounds already exceed +1% (C1 decode +28.4%; C2 decode
+5.8%), so more blocks could only confirm the failure.

**IQ2_XXS.** `speed_gate quality` on DeepSeek V4 community IQ2_XXS (v1
`a4fb10cc…`, plain decoding, context 262,144): NLL **2.8566161** (PPL 17.40,
966 targets, scores `b6472f2e…`). The same checkpoint on `53c2610b` (M3.6's v1
`e7c0d0e4…`) scores 2.8490313 (PPL 17.27): +0.76% PPL, mean absolute per-target
difference 0.091 (DeepSeek's M3.6 tripwires, 0.5% and 0.05, fail; the UD-Q2_K_XL
target's same comparison is −0.03% and 0.104). Against UD-Q2_K_XL on the new arm
(2.7937083) it is +6.49% PPL, the expected cost of the lower-bit file. ds4, the
pinned reference for this checkpoint, has only its recorded 32K War-and-Peace
PPL (2.980670302, [ds4-study](experiments/ds4-study/README.md)); no ds4 build or
retained losses exist for the gate passage, so no same-passage reference
comparison was made. F12's re-recorded IQ2_XXS tokens therefore rest on a
+0.76% likelihood shift that matches the target's own U4 transfer in kind but
is larger in aggregate.

**Swap table** (`spark-b`, `swap_table.py`, the current v1 IDs, image pin
`93356574…`, six jobs of one ordered pair): **PASS**, 32 of 32 rows exact and
state-exact, every restored 8K hash and continuation equal, prepared returns kept
and replayed their graphs, every image regeneration equal to the pin. Worst
prepared LLM↔LLM row **8.749 s** (deepseek to qwen3.8, B→A, 0 context) against
the 20 s bound (M3.6 8.505 s). Worst LLM↔LLM row 16.109 s, qwen3.8 to deepseek
first use with 8K (M3.6 8.665 s): its eviction took 6.368 s; deepseek to image
first use 8.913 s (evict 4.612 s; M3.6 4.124 s). Image to deepseek first use
improved to 11.319 s (M3.6 27.354 s). Largest tracked peak 115.32 GiB (M3.6
111.73), lowest MemAvailable 2.27 GiB (M3.6 4.69). The first-use rows stay
within their 40 s target, but the slow first evictions beside the dedicated
pool are new. The Gemma near-8K cases were not rerun.

**Check set.**

| Check | Host | Result |
| --- | --- | --- |
| `spark-native --locked` build of `c36589b2` | both | no-op (already built by F14+F10a's check) |
| Shared set, `-LE 'models\|timing'` | spark | cited, not rerun: 3,965 of 3,965 (job `merge-shared`, the F14+F10a combined check on this tree; F10b changed only a benchmark harness, a gate tool and docs) |
| CPU-only guardrail (`spark-native` with `LLMP_CUDA=OFF`, fresh `build/spark-cpu`, current SDK) | spark-b | 3,426 of 3,426 (a first run in the old cache's directory failed `sources.closure` on objects whose dependency files named the previous SDK; a fresh directory passed) |
| `models\|timing`, Qwen3.8 | spark-b | 32 of 32 |
| `models\|timing`, DeepSeek and DSpark | spark-b | 21 of 21 |
| `models\|timing`, tokenizer, importer and dense decoders | spark-b | 128 of 128, 3 skipped (read below) |
| `models\|timing`, image | spark | 15 of 15 |
| `models\|timing`, everything outside the named areas | spark | 17 of 17 |
| `models\|timing`, Gemma 2/3/4 and assistants | spark | 41 of 41 (one 600 s job reached 17, the other 24 ran in three jobs) |
| All of `models\|timing` | both | 239 distinct tests (`ctest -N`), every one run: 236 passed, 3 skipped, 0 failed |

Skipped, each read in its log: `ImportModelOptModelsTest.ClosedNativeTargetOwnsEverySourceAndPreservesFormats`,
`ImportModelOptModelsTest.PublishesPinnedNativeTargetWithCompleteSourceAuthentication`
(confined proofs: a delegated cgroup and the ModelOpt source and stores) and the
publication half of `ImportMlxNormalizeModelsTest.RealStagedCheckpointNormalizesPublishesAdmitsAndPlansAffineSplitWeights`
(`LLMP_TEST_MLX_PUBLICATION_STORE`): F12's three opt-in proofs
([m35-f12-frozen](experiments/m35-f12-frozen/README.md#opt-in-tests)).

**Where the regressions came from** (bisected on `spark-b` with `53c2610b`'s
history built in a scratch tree; Qwen3.8 native quality control, the store each
commit reads; the two Qwen3.8 v1 artifacts share their weight, index and spec
files, and only the manifest's layout-profile name differs):

- *Prompt scores.* Good at `d3374c67` (NLL 2.7564455, the M3.6 value), changed
  at `e6c3617a` ("Serving: one LLM route, prefill policy in the engine": 2.8031020
  with `b003c9a5`'s one-line scoring fix applied; unpatched, `e6c3617a` and
  `0d28a553` answer every literal score request with HTTP 500 "literal prompt
  rows arrived out of order", which `b003c9a5` fixed), unchanged since. The
  greedy replies are byte-identical at every point, the scored token IDs and
  counts are equal, and the differences start at the first scored row (position
  1: −15.19 against −15.58 nats) and persist through the passage (mean absolute
  difference 0.27 to 1.0 nats in each run of 100 positions). Qwen3.8 native
  and Gemma 4 26B/31B move the most; Gemma 2 hardly. No served-output quality
  claim was re-established for multi-row scoring after `e6c3617a`.
- *Qwen3.8 MTP acceptance* (the decode regression). Still M3.6's at
  `aa92bd1f` and `639583b9` (quality-control replies: 152 of 244 drafts
  accepted; `aa92bd1f`'s speed run 1,655 of 2,088 and C1 decode 49.5 tok/s);
  already changed at `381eec18` (151 of 274) and on `c36589b2` (speed runs 1,371
  of 2,678, 51%). The 101 commits between include U2's re-import, U3 and U4;
  U4's own record notes that "HC and NVFP4 expert fusions differ at stage 1,
  rows 1–5" for the native MTP drafter and that target likelihood does not
  measure the drafter ([U4 LLM results](experiments/m35-component-numerics/LLM-RESULTS.md)),
  and no acceptance or decode-speed comparison against M3.6 followed. Commits
  before `381eec18` cannot read the current drafter artifact (its stored spec
  gained a `drafting` key), so the bisection stops there.
- *DeepSeek plain C2 decode.* Matched `53c2610b` at `aa92bd1f` (R13's table);
  at `381eec18` one speed run gives C2 decode 34.50 tok/s (the regressed value;
  C1 33.69 and C4 50.24, before the later C1 gain). Window `aa92bd1f..381eec18`,
  not narrowed further.
- *Qwen3.8 GGUF C1 prefill* and the *31B assistant screen*: not bisected. At
  `aa92bd1f` (R13) the GGUF C1 prefill was already +3.44% and the assistant
  screen −3.15% against `53c2610b`.

**Changes made by F10b** (in its commit):

- `benchmarks/gemma_engine_greedy.cc`: the assistant screen's harness builds
  its `ModelSettings` by hand and never set `draft_rows`, which the component
  build reads since `381eec18`, so every speculative run refused ("draft depth
  must leave room for its anchor"). It sets 3, the screen's depth. No test
  covers the harness (it is a benchmark); the 8-block screen above is its check.
- `tools/speed_gate.py`: `plan --old-image-pixels-sha256` (and `run
  --image-pixels-sha256` for either arm), so an old image arm that is not the
  frozen baseline names its own pin; the `llama32` and `qwen25` families. Tests
  in `tools/tests/test_speed_gate.py`; protocol text in
  [m36-baselines](experiments/m36-baselines/README.md).
- `docs/engine-components.md`: the retired `PlanGraph` narrated as history.

Raw records, logs, the frozen arms, the `53c2610b` build tree and the bisect
tree were on the Sparks under `~/jobs/f10b` and `~/src` and are deleted
(AGENTS.md, rule 8); this section is the aggregate.

## F15: regressions found by the final checks (2026-10-29)

Two slices, F15a on `spark-b` and F15b on `spark`, each with one review pass,
checked together on the merged tree. Gates are tier-1 (2-block ABBA, +0.5% a
metric) against `53c2610b` rebuilt from Git and serving `m36-v1-artifacts`,
as in F10b; positive is slower.

| Item (F10b) | Root cause | Fix | Gate after |
| --- | --- | --- | --- |
| Qwen3.8 native + MTP decode, about 24% lower | `dae227dd` (U2) deleted the repeat-pending prompt companions as test-only; serving needed them, so the MTP drafter's KV for prompt rows was never written (acceptance 79% → 51%) | `DecodingOrchestrator::CatchUpPrompt` after each prompt chunk writes the drafter's rows from the target's taps (each chunk's first row excepted, on every path); score-only prompts skip it | acceptance equal to M3.6; 4 blocks, every metric faster (decode −0.26/−0.21/−0.33%, prefill −0.91/−0.90/−1.49%, wall −0.61/−0.28/−0.25%) |
| Qwen3.8 native C4 prefill (+5.8%, +8.2% with the catch-up) | `87e8fb3b` made a speculative cohort's last prompt unit build plans for every later exit and joined verify shapes of one width, which adaptive MTP depths never match | `Predict` builds only the ready cohort's continuation, and joins decoding peers only when the verify width is fixed (DSpark's block waves, which `87e8fb3b` was for) | as above |
| Qwen3.8 GGUF C1 prefill +1.80% | the lookahead recorded the prompt's one-row tail graph ahead (135 ms of GPU idle against 25.6 ms) | a chunk records the next chunk's graph ahead only when that chunk is full (the full chunk as `PrefillRows` cuts it) | +0.40% (C2/C4 −0.96/−0.23%, decode −4.9% to −13.0%) |
| DeepSeek plain C2 decode +10% | not the engine: `53c2610b` coalesced tokens into SSE chunks before the common window, and `decode_rate` gave every chunk the reply's mean tokens per chunk | `speed_gate.py` records each chunk's text length and credits in-window chunks by it; mixed records are INVALID ([protocol](experiments/m36-baselines/README.md)) | +0.77% by length (noisier where the arms' replies differ, U4's transfer); window step pace +0.10% (C2), −2.48% (C4), the verdict used |
| Gemma 4 31B assistant screen +3.58% | `3cf3118c` bound Q8 vector-reduction evidence to every GB10 site, moving the 31B's wide FFN GLU (5376×21504) to `llmp.vecq`'s fused GLU; F7's rows, decided on narrower shapes, kept it at 2-4 rows | fusion rank rows gain an output (`n`) band; GLU rows for 8,192+ outputs split from 3 rows (Q4_K, Q6_K) or 4 (Q5_K) ([wide outputs](experiments/vecq-columns/README.md#wide-outputs-2026-10-29)) | 8 blocks −2.01% [−2.28, −1.74]; Gemma 4 31B every metric faster (C4 decode −6.00%) |
| Prompt scores (Gemma 4 PPL +13–14%, Qwen3.8 native +4.78%) | not a defect: since `e6c3617a` literal prompts score in `prefill_chunk` chunks instead of one row a step, and each arm is bit-exact to llama.cpp at its own geometry | none; RE-063 (compare scores at one `prefill_chunk`), [runtime-serving](runtime-serving.md) corrected | `prefill_chunk = 1` reproduces M3.6's digests |

Also gated on the round-1 binary: DSpark (decode −10.1% to −19.3%, wall
−2.8% to −4.2%), Gemma 2 2B (every metric faster) and Llama 3.2 1B Q4_K_M
against `79c6586a` (level; F15b's intermittent C4 prefill 60 ms did not recur
in 2 blocks). No frozen digest changed. The `draft_rows = 2` slow decode seen
once was a probe started after a build without the cache drop (RE-057).

Left as a follow-up: a target plan's lowering costs about 7 ms more than at
`53c2610b` (46 → 59 ms a Qwen3.8 prefill plan at HEAD, 73 ms at `d3374c67`):
`d3374c67`'s physical placement runs twice (`planner::PlaceActivations`'
greedy fit), and its first result lays out DeepSeek's HC carries, so it cannot
simply be skipped. F16 took it up ([F16](#f16-lowering-placement-cost-2026-10-30)).

Checked on the merged tree (2026-10-29): `spark-b`, the shared set 3,974 of
3,974, `-L models -R Qwen38` 32 of 32 and `Dsv4` 21 of 21; `spark`, the
targeted rank, lowering, prefill, decoding and scoring tests 343 of 343,
`Gemma4` 20 of 20 and `GemmaAssistantV1|GemmaNativeV1|DenseDecoder|Gemma31`
4 of 4; no skips. The swap table was not rerun: its exact continuations are
the kept-conversation model tests above.

## F10c: workstation tiers (2026-10-29)

F10's last item: the cuBLAS RUNPATH and `-fno-sanitize=function` fixes (F13)
and the importer under ASan, confirmed on the workstation (Ubuntu 26.04.1,
glibc 2.43) with `tools/build test --locked --fresh <preset>` under
`hostlock shared`.

- **`native`** on `e4e5d8e1`: 3,506 of 3,506 passed, GPU tests skipped by the
  preset. The CUDA test binaries, the cuBLAS ones included, load and run.
- **`cpu-asan`**, first run: 591 of 3,443 failed. Every server, lane or
  engine test whose threads end died in ASan's thread teardown (RE-051:
  `InstallThreadSignalStack` replaced the stack ASan had installed, which ASan
  then failed to unmap). The importer mutation test
  (`ImportAdversarialTest.ConcurrentMutationDuringStreamingDetected`) passed.
- **After the RE-051 fix**, nine failures remained, none seen before because no
  sanitizer run had got that far:

  | Finding | Where | Fix |
  | --- | --- | --- |
  | Signed overflow (UB) | `api_test.cc`, a test's ID generator | 64-bit product |
  | Invalid `ggml_type` load (UB) | `gemma_moe_test.cc` wrote `-1` | `GGML_TYPE_COUNT`, a valid enumerator that is no type |
  | Use-after-free | `plan_cache_test.cc` read an entry after reclaiming it | keep the serial |
  | Timing-mark leaks (3 tests) | fixtures whose refused `Setup` never tore the opened node down | tear down the unstarted node |
  | Leaks of deliberate retention (3 tests) | a dropped supplemental run's state, a retired ring and its landings after an unknown completion, never freed by design but unreachable | `base::RetainForProcess` keeps them reachable (docs/engine.md, "Unproven work") |

- **`cpu-asan`, final:** 3,445 of 3,445 passed. In both presets, the two skips
  (`QwenImage.InstalledComponentsBind`, `ImageFamily.ThePublishedPipelineIsAdmitted`)
  need the published Qwen-Image store, which only the Sparks hold.

Checked on the tree merged with F16 (2026-10-30): `spark`, the shared set
3,977 of 3,977 and `-L models -R Qwen38` 32 of 32; `spark-b`, `Dsv4` 21 of
21; no skips.

## F16: lowering placement cost (2026-10-30)

F15's follow-up, one builder and one review-and-challenge pass. Time per
step of a Qwen3.8 native prefill plan at `e4e5d8e1`, from temporary
instrumentation on `spark-b` (since removed), 61 ms in all:

- **Graph digests, 13 ms.** The hasher fed SHA-256 a byte at a time: 5.1 ms
  for the source graph in `Plan()`, 5.5 ms more when `LowerComponentPlan`
  hashed the source again (the clone never carried its digest back), and
  2.7 ms for the planned graph.
- **The planner's pattern step, 14 ms.** `fusions::GroupedProductOf` scanned
  the graph for every product before its cheap checks (about 28% of `Plan`
  in `perf`), and the merge of the pattern rounds asked every rewrite of
  every node.
- **Placement, 4.6 ms** for all three fits (the planner's logical one and
  the lowering's two physical ones, before and after its schedule), plus root
  lookups and a storage contract built twice.

The fix, with every output identical:

- `src/ir/graph.cc`: the hasher gathers fields into 512-byte blocks;
  `PlanComponentGraph` digests the source before cloning it, so it is hashed
  once a plan.
- `src/kernels/ggml/lower.cc`: the physical storage contract is built once
  (the second placement drops the reads of steps the schedule does not
  launch), `WithinRoot` and `WrittenBytes` are memoized per root, a plan
  without a prologue skips the preserved-root scan, and `WithinRoot` checks
  the gated-norm chain's shape before counting readers.
- `src/planner/placement.{h,cc}`: `FitIntervals` indexes short lifetimes by
  their first step and keeps the offset-ordered scan for plans whose mean
  lifetime is over 16 steps (lanes). A segment tree was 2× faster on prefill
  plans but 2.7× slower on verify plans, measured on 400 real fit inputs,
  and was rejected. The first placement stays: it lays out DeepSeek's HC
  carries and the provisional bind.
- `src/planner/fusions.cc`, `src/planner/pattern.cc`: cheap operand checks
  before the graph scans; the pattern merge indexes each node's makers.

Plan time, Qwen3.8 native, median per plan (ms, same instrumentation,
`spark-b`; all-cell runs vary by about ±5 ms):

| Plan | `e4e5d8e1` | F16 |
| --- | --- | --- |
| Prefill target (≥512 rows) | 58.4 (all cells), 61.2 (C1) | 38.8–40.6 (all cells) |
| Decode target, 1 row | 42.2 | 27.7 |
| Verify, 2–8 rows | 48.6 | 34.6 |
| Verify, 9–511 rows | 73.4 | 52.0 |
| Draft | 4.4 | 2.8 |

Planning per gate run, uninstrumented: Qwen3.8 native 6.19 → 4.47 s (24.8 →
17.7 ms a plan), DeepSeek 8.91 → 7.04 s (127.5 → 100.5 ms), Qwen3.8 GGUF
2.00 → 1.36 s, Gemma 4 26B 2.07 → 1.61 s, Gemma 3 1.31 → 1.01 s, Gemma 2
1.57 → 1.30 s. The target, `53c2610b`'s 46 ms a prefill plan, is met.

Gates, tier 1 against `e4e5d8e1` built on the same host after a cache drop
(every family, since the digest change moves every family's plan time by
more than 1 ms):

| Family (host) | Blocks | Result |
| --- | --- | --- |
| Qwen3.8 native (`spark-b`) | 4 | every mean ≤ +0.11% (C4 decode +0.65% at 2 blocks) |
| DeepSeek plain (`spark-b`) | 4 | pass; C4 decode +0.05% (+0.55% at 2 blocks) |
| Gemma 2 (`spark`) | 6 | pass; C1 prefill +0.39% (+0.71% at 2 blocks, +0.51% at 4) |
| Gemma 3, Gemma 4 26B, Gemma 4 31B, Qwen3.8 GGUF, Qwen-Image (`spark`) | 2 | every mean ≤ +0.17%; the image pixels match the frozen pin in both arms |

Tests: placement pins (`tests/support/placement_digest.h`, recorded with the
old placement code) for the three Qwen3.8 forms and DeepSeek's target and
draft shapes, including the `sinkhorn_hc_pre` carry path; and
`PlannerPlacementTest.TheIndexedFitPlacesEveryIntervalWhereTheScanDid`
against the scan on 400 random interval sets. No frozen digest changed. The
review found no defect; it made the fit's step-length sum unsigned (an int64
overflow no real plan reaches, confirmed under UBSan) and checked the fit
against a copy of the old scan on 200,000 fuzzed sets.

Checked on the tree merged with F10c (2026-10-30): `spark`, the shared set
3,977 of 3,977 and `-L models -R Qwen38` 32 of 32; `spark-b`, `Dsv4` 21 of
21; no skips. The builder's gate trees and records on both Sparks
(`~/.local/share/llmp/f16-gate`, `~/src/llmp-f16base`) are deleted.

## F17: parser ownership and output funding (2026-10-30)

The parser worker returns its parsed result without changing channel state.
The I/O owner publishes streaming intent only after model and context
validation, preserving ordinary HTTP errors for large half-closed requests.

Chat output prepays fixed decoder state and funds unread token capacity and
conservative tool-parser growth for the next causal unit at a completed
boundary. Publication uses the backed grant. Replacement pays both old and
new vector storage, and paused continuations retain their payment. Refusal
cancels only that request before its next unit; a reused generation result is
cleared before an initial refusal. The token allowance no longer prepays
`32 * max_tokens` bytes of output that may never be produced.

On `spark`, native runtime/CLI builds and 155 focused regressions pass without
skips. Three parser half-close/cancellation regressions, repeated ten times
under cross-built ThreadSanitizer, pass without race reports. The merged
F17–F20 native shared set passes 4,003/4,003, without skips. Targeted workstation
ASan/UBSan checks of F17–F19 pass 606 tests; one published-image admission test
skips because the workstation lacks its composition, and passes on `spark`.

## F18: image import funding and indexes (2026-10-30)

Image preflight prices all copied metadata values, lists, paths, ignored tensor
headers and skipped inventories before family synthesis. JSON text and parse
workspace are funded before reading; flattened key/payload bytes are counted
before materialization. Planning consumes the same funded family and parsed
file receipts. The text encoder's profile-only bound precedes descriptor
synthesis, including oversized or sparse-source refusal paths.

Borrowed source-name indexes and an expanded `(name, part)` index replace
repeated tensor scans, preserving ambiguity and raw-dimension checks. Recipe
work accounting visits source-reference leaves in scalar parameters, conditions,
raw axes, groups, controls and geometry. Conservative multiplicity includes
repeated passes and lazy branches without forcing dormant template evaluation.

Native checks pass 44 focused tests without skips, and the real Qwen-Image
pipeline import proof passes on the final merged tree. Work-bound counts for
256/512/1,024 source tensors are 706,550 / 1,558,674 / 3,614,370 comparison
units. A raw-contract plan grows from 76,150,667 to 165,701,569 units when
bindings double from 1,024 to 2,048 (2.18×). These are deterministic charged
work counts, not measured timing improvements. Existing artifact identities
and published specs are unchanged.

## F19: owned-region pool transfers (2026-10-30)

A region transfer token joins catalog admission to exact physical pool
ownership. Growth begins with admitted but untaken backing; a take or successful
creation consumes overlap under the pool mutex. Rollback and retirement add
only backing actually returned. Settlement accompanies the catalog transition;
unknown work retains the token and complete owner. Overlap protects retention,
never refill grants, and pressure drains still release backing. The shared
ledger is prepaid as fixed node runtime metadata before pool construction and
headroom sizing, including shared mode. The reserve remains noncopyable.

On `spark`, the native runtime build, 26 memory-mode tests and 139 page-in tests
pass without skips. The managed fake-node regression keeps a warmed pool's
20 handles through mapping ten extents and retirement (20 → 10 → 20 available),
with zero additional creates or releases. Tests also cover consumed-credit
pressure, rollback, drains, unsupported transfers and retained unknown work.
The final merged image geometry/swap and LLM spill/restart controls pass on
both Sparks; all model checks are summarized with F20 below.

## F20: owned inference memoization (2026-10-30)

Each compiler owns a lazy, byte-bounded fused-inference memo. TLS retains only
its routing pointer. Successes have fixed-size entries, errors are recomputed,
and individual LRU eviction replaces the 512-entry clear. Allocation accounting
includes control storage and simultaneous old/new bucket arrays. Scopes expose
live/peak bytes, entries, hits, misses and evictions. Nested compilers restore
their enclosing scope; recursive inference shares the active one.

Automatic token compilation and image phases have a distinct paid memo subset.
The budget derives from actual component inventory, with no execution limit on
query count. Fixed diagnostic startup optionally borrows backend capacity while
building/planning, then destroys and refunds its cache before required lowering
and reporting. A refusal computes uncached, and releasing an inner cache does
not expose its enclosing compiler until the inner scope ends.

Cold probes found at most 23 distinct queries per build on Qwen3.8 native and
DeepSeek. Their component-derived budgets are 840,320 and 757,728 bytes. A short
Qwen run measured 65,384 peak bytes, at most 23 entries, 42,289 hits, 549 misses
and zero evictions over 41 compilation scopes. DeepSeek's peak was not measured.

The coarse matched screen on `spark-b` uses the existing speed-gate client,
corpus, pinned artifacts and SDK, C1/C2, 18,000 prompt characters, 32 output
tokens, one warm-up and one measured pass. Actual prompts are 4,371–5,196 Qwen
tokens and 4,146–4,862 DeepSeek tokens. ABBA compares an incremental locked build
from the complete `098fcf89` source snapshot with the initial cache change;
bookends then check the final phase-separation implementation. The baseline's
generated GGML module digest matches the digest recomputed from that snapshot.

| Family | Baseline mean ms/plan | Initial ABBA candidate | Final bookend |
| --- | ---: | ---: | ---: |
| Qwen3.8 native + MTP | 16.486 | 16.178 | 16.222 |
| DeepSeek plain waves + DSpark | 104.500 | 103.857 | 103.179 |

Every response digest and usage record matches across ABBA and final bookends;
ABBA end-to-end metrics stay within about 3%. This preserves planning speed at
the coarse regression-screen scope, not a strict 1% migration qualification.
Executable SHA-256s: baseline
`be1130469e346128339feeb60fd7c626885465f85761149bfb61c52fd1024eec`,
initial candidate
`f74e75218cce3e986bd069822788e12e7872854112973ef81e32bdd3d5bb00b4`,
final candidate
`e4472c4e89a30d0dfd7cebc034525c02c257ef3b60259b85de1b43125e3312f3`.
The Qwen statistics runtime completed normally; its temporary harness then
failed while averaging zero measured passes, so subsequent statistics steps
were not used. Raw receipts and measurements remain outside Git.

Final merged F17–F20 checks (2026-10-30):

- `spark`: native build and shared `-LE 'models|timing'`, 4,003/4,003; selected
  Qwen3.8, dense-decoder and image/import controls, 41/41.
- `spark-b`: native build and selected DeepSeek, Gemma and EXL3 controls, 31/31.
  The model union includes frozen image pixels, full heads/state, peer refusal,
  paused output, spill/restart and geometry changes. Both initial model jobs hit
  their 600-second supervision limits; only interrupted/unrun cases resumed.
  All 72 unique selected tests pass without skips or test failures.
- Workstation, under `hostlock shared`: F17–F19 ASan/UBSan, 606 pass and one
  missing-composition skip (that case passes on `spark`); F20 targeted IR,
  planner and ownership ASan/UBSan, 203/203.
- Cross-built ThreadSanitizer on `spark`: three API cases repeated ten times
  and seven memo/stride/thread cases repeated five times, all pass. Frozen
  Qwen3.8/DeepSeek placements are unchanged. The final native cache-focused
  builder set on `spark-b` passes 103/103 without skips.

## Reference-free quality tripwires foundation (2026-10-31)

Implemented the shared, reference-free quality tripwire tooling and diagnostic
protections ([details](experiments/m35-quality-tripwires/README.md), prospective protocol
`/tmp/protocol-m35-quality-tripwires.md`, SHA-256 `4fb60bd0b2c1c69a7519e53c825e956dc7501e927a85aa6d98413f79089f9431`):
- Sampler PIT/KS uniformity verification (`src/execution/sampling.h`, `src/execution/sampling.cc`):
  `RandomizedPit` over exact filtered distributions, asymptotic `KolmogorovSmirnovBound`,
  and `EvaluatePitUniformity` on live rollouts.
- Tripwire metrics (`src/execution/tripwire_metrics.h`, `src/execution/tripwire_metrics.cc`):
  full-vocabulary double-precision KL, top-1 margin ($z_{\text{ref}}(\text{top1}) - z_{\text{ref}}(\text{top2})$),
  and top-10 overlap. Near-tie top-1 flips within `benign_top1_margin` are classified as benign;
  `DeriveThreeWayBounds` derives three-way noise-floor bounds from reference-vs-canonical comparisons.
- Submit-region sync guard (`src/providers/device_runtime.h`, `src/providers/cuda/cuda_device_runtime.cc`,
  `src/providers/fake/fake_device_runtime.cc`): thread-local `ScopedSubmitRegion` and
  `GuardBlockingDriverCall()` rejecting blocking driver calls (`cudaErrorNotPermitted`)
  inside `DeviceService::Run` and `PagedNode` step submission.
- Diagnostic poison-on-remap and lane delay stress (`src/providers/device_memory.h`,
  `src/providers/cuda/cuda_device_memory.cc`, `src/kernels/ggml/launch.h`, `src/kernels/ggml/launch.cu`,
  `src/kernels/ggml/executor.cc`): `SetPoisonOnRemap(true)` (`LLMP_POISON_ON_REMAP=1`) fills discardable
  extents with `0xa5` on map and lazy-handoff reuse; `SetLaneDelayCycles` (`LLMP_LANE_DELAY_CYCLES`)
  launches 1-thread `clock64()` delay kernels on auxiliary lane streams (`lane > 0`).

Targeted validation on `spark` passes 73/73 unit tests across `sampling_test` (29),
`device_runtime_test` (1), `fake_device_runtime_test` (1), `cuda_device_memory_test` (2),
`pagein_test` (14), `cuda_pagein_test` (18), and `cuda_graph_test` (8) with zero regressions,
zero skips, and default behaviors unchanged.

## Model-card sampling defaults fallback at import (2026-10-31)

Implemented the model-card (`README.md`) sampling defaults fallback at import
([details](experiments/m35-model-card-sampling/README.md), prospective protocol
`/tmp/protocol-m35-model-card-sampling.md`, SHA-256 `c13bf2084cd345aad254b56ebb35e6d9c2f35cbed909c76871440fbd7c8985f5`):
- `ParseModelCardSamplingDefaults` (`src/import/sampling_defaults.h`,
  `src/import/sampling_defaults.cc`) parses `temperature`, `top_p`, `top_k`,
  `min_p`, and `do_sample` from YAML frontmatter, Markdown bullets, Markdown
  tables, and inline keyword arguments using `std::from_chars` without `<regex>`.
- `ReadHfDirectory` (`src/import/readers/safetensors.cc`), `ReadSamplingDefaults`
  (`src/import/sampling_defaults.cc`), and `WriteArtifact` (`src/import/writer.cc`)
  retain `README.md` in `meta/README.md` with anti-TOCTOU SHA-256 verification
  only when `generation_config.json` and `config.json` carry no sampling defaults
  and `README.md` provides valid defaults, preserving existing artifact IDs.
- Focused import unit suites (88/88) and `ImportModelsTest` (31/31) pass on
  `spark-b`.

## Throughput-first scheduling: calibrated unit-time starvation bound (2026-10-31)

Implemented the calibrated unit-time starvation bound foundation for concurrent
requests on a resident model ([details](experiments/m35-starvation-bound/README.md), prospective protocol
`/tmp/protocol-m35-starvation-bound.md`, SHA-256 `64738ca91f18137e1732321aaa0a417c0d2414a219570fce3d82efc57ce1e35c`):
- Configuration (`src/config/node_config.h`, `src/config/node_config.cc`, `packaging/llmp.example.toml`, `docs/runtime-serving.md`):
  `kDefaultStarvationBoundSeconds = 60` and `[client] starvation_bound_seconds` (1 to 2,592,000 s; default 60 s).
- Cohort scheduler (`src/scheduler/cohort_schedule.h`, `src/scheduler/cohort_schedule.cc`):
  calibrated unit time `waited_seconds >= starvation_bound_seconds` replaces unit-count aging for both generating
  and prompt requests, preserving shortest-remaining-first and finishing prompt priority (`finishing`, $\le 256$ rows).
- Runtime cohort integration (`src/runtime/service_backend.h`, `src/runtime/service_backend.cc`, `src/runtime/service_cohort.cc`):
  `ChatWork::waited_seconds` accumulates without clock reads from prompt token counts and decode wave durations,
  resetting on execution or generation start.

Targeted validation on `spark` passes `config_test`, `cohort_schedule_test`, `llm_prompt_sessions_test`,
`api_test`, and `llm_scores_test` with zero failures.

## Registered io_uring buffers on landing zone & low-priority batched spill stream (2026-10-31)

Implemented registered `io_uring` buffers on the host-VMM landing zone and bounded
batched copies on a low-priority stream for spills (`docs/plan.md` lines 1097–1098;
`docs/flare-assessment.md` §11; [evidence and tests](experiments/m35-uring-fixed-spill-stream/README.md),
prospective protocol `/tmp/protocol-m35-uring-fixed-spill-stream.md`,
SHA-256 `296532da8f535e49c5d7102045206ebb611c24ab73d3c7cf23ec4553debc486f`):
- `platform::IoUring` implements `RegisterBuffers`, `UnregisterBuffers`, `PrepareReadFixed`,
  and `PrepareWriteFixed`.
- `providers::UringStorage` implements `RegisterBuffers` (aligned at 4 KiB), uses
  `IORING_OP_READ_FIXED` / `IORING_OP_WRITE_FIXED` (`fixed_submissions() > 0`) when
  requests lie within registered buffers, and falls back to non-fixed I/O for
  unregistered memory ranges.
- `engine::PagedNode::Open()` registers the persistent host-VMM landing zone (`zone_`)
  with storage best-effort, exposing `zone_buffers_registered()`, and unregisters it
  at teardown.
- `providers::DeviceExecution` adds `StreamPriority::kLow` (using `cuStreamCreateWithPriority`
  with `cuCtxGetStreamPriorityRange` under CUDA).
- `scheduler::LandingZone` supports `spill_stream`. In `Scheduler::OpenEvictStage`,
  `kCopyOut` evictions dispatch on `spill_stream` with `coalesce = true`.
- `scheduler::DeviceService` coalesces up to 4 consecutive `DeviceWork` commands with
  `coalesce = true` on the same stream, launching copies back-to-back under a single
  device fence (`coalesced_operations() > coalesced_batches()`).
- All unit suites pass on the workstation and on `spark-b`.

## Inline XXH3 integrity hashing in spill and checkpoint paths (2026-10-31)

Implemented XXH3-128 inline integrity hashing in conversation spill and checkpoint paths
([details](experiments/m35-xxh3-integrity/README.md), prospective protocol
`/tmp/protocol-m35-xxh3-integrity.md`, SHA-256 `a8e2e2aca6aaa158d1a6df3e696bba9bcd0d8c42e26bfb6c2231f6a21382c873`):
- `base::Xxh3` (`src/base/xxh3.h`, `src/base/xxh3.cc`): pure C++23 implementation of XXH3
  (64-bit and 128-bit variants, one-shot and streaming `Xxh3`) passing official xxHash test
  vectors across all length tiers (`0..16`, `17..128`, `129..240`, `>240`) and arbitrary chunk boundaries.
- Turn checkpoint inline hashing and verification (`src/engine/checkpoint_file.h`, `src/engine/checkpoint_file.cc`):
  `CheckpointFile::Capture` computes XXH3-128 page digests inline over staging memory before writing each page;
  `CheckpointFile::Restore` verifies each page's digest before mutation/copy, distinguishing corrupt page 0
  (`invalid_state == false`) from later corrupt pages (`invalid_state == true`); `Adopt` preserves and verifies digests.
- Kept records and state keeper (`src/runtime/kept_record.h`, `src/runtime/kept_record.cc`, `src/runtime/state_keeper.cc`):
  `kept::Digest` switched to `base::Xxh3Digest` (16 bytes, 32 hex chars), and `StateKeeper::Hash` reuses inline checkpoint
  digests without disk re-reading.

## Sampled speculation, acceptance profile & history-copy drafts (2026-10-31)

Implemented the shared speculation mechanisms from `docs/plan.md` ("Drafter confidence calibration screen",
"Sampled speculation", and "History-copy drafts", lines 462–506; `docs/flare-assessment.md` §3, §7;
[evidence and tests](experiments/m35-sampled-speculation-history-drafts/README.md), prospective protocol
`/tmp/protocol-m35-sampled-speculation-history-drafts.md`,
SHA-256 `ffed8fa3dfd360212c41c357203ecd3fb83ac97b8d7d908dd636a60071bb1e3a`):
- `src/execution/sampling.h`, `src/execution/sampling.cc`:
  - Added `kDraftStream` (`1ULL << 61`), `SampleDraft(draft_logits, params, key, scratch)`, and
    `VerifySampledDraft(target_logits, draft_logits, draft, params, key, scratch)`.
  - Under Leviathan et al. (ICML 2023) / Chen et al. (2023), accepts drafts with probability
    $\min(1, p(\text{draft}) / q(\text{draft}))$ using uniform draw from `key.stream ^ kAcceptStream`,
    resampling on rejection from normalized residual distribution $\propto \max(0, p(x) - q(x))$
    using `key.stream`.
  - Temperature 0 or top-k 1 validates drafter logits and delegates to greedy `VerifyDraft`.
- `src/execution/acceptance_profile.h`:
  - `AcceptanceProfile`: per-request, per-depth, per-source conditional acceptance tracking
    (`kLearnedDrafter`, `kHistoryCopy`) with prior 0.5 and memory window 128.
  - `ExpectedTokens(source, width)` computes $1 + \sum_{d=1}^W \prod_{j=1}^d p_j$, `RecommendWidth`
    finds maximum width whose marginal expected contribution $\ge 0.25$, and `Observe` updates
    conditional acceptance causally for reached depths.
  - `Save()` / `Load()` serialization with probability range validation.
  - `AdmitCausalConfidence`: evaluates draft positions strictly in causal order using only
    confidences $c_0 \dots c_i$, keeping sampled drafts unbiased.
- `src/execution/history_drafts.h`, `src/execution/history_drafts.cc`:
  - `ProposeHistoryCopyDrafts`: suffix-matches history across window up to 4096 tokens (8-gram down to 4-gram)
    and proposes subsequent tokens tagged with `ProposalSource::kHistoryCopy`.
  - `MergeDraftProposals`: merges proposals under a single verify budget, prioritizing learned drafter proposals.
  - `EvaluateHistoryCopyTranscript`: simulates speculation with history copy on code-edit and tool-call transcripts.
- Verification:
  - 4,096-draw total variation distance $< 0.025$ and `EvaluatePitUniformity` KS test ($\alpha = 10^{-4}$)
    pass across peaked, uniform, identical ($q=p$, 100% acceptance), and truncated distributions.
  - All 34 tests in `sampling_test` pass.

## Prefix keys, message-prefix and differential reply boundaries, and prefill hit verification (2026-10-31)

Implemented the shared prefix key and boundary infrastructure from `docs/plan.md` ("Shared prefix cache, generic over state contracts, if prompts share prefixes", lines 1266–1305), `docs/flare-assessment.md` §4 & §11, and `docs/locals-assessment.md` §3 ([details](experiments/m35-prefix-keys-boundaries/README.md), prospective protocol `/tmp/protocol-m35-prefix-keys-boundaries.md`, SHA-256 `167152658f9459fdc0dd38568147cde24a812a98d90957fc358293b5092eb723`):
- `PrefixDomain` (`src/runtime/prefix_key.h`, `src/runtime/prefix_key.cc`): domain-separated by D-055's full identity (`artifact_id`, `plan_id`, `caller_scope`, and sorted positional `ConditioningInput` entries), hashing into 64-token chained XXH3 blocks (`kPrefixBlockTokens = 64`) and exact full-block (`tail_count = 0`) and mid-block (`tail_count = r`) `PrefixEndpointKey` representations.
- `PrefixBucketTable`: indexes endpoints into per-block buckets keyed by `endpoint_digest` (full blocks) or `parent_digest` (mid-block tails), providing longest matching prefix resolution in $\le \lceil L / 64 \rceil + 1$ bucket probes with hit-only `last_used` and `reuses` refresh under independent 168h retention ($T_{\text{prefix}}$).
- `SharedPrefixTransfers`: coordinates concurrent restoration of identical prefix endpoints with leader/follower deduplication (`TransferAcquire{.ticket_id, .is_leader}`).
- Boundary discovery: `DiscoverMessagePrefixBoundaries` identifies valid message boundaries by testing strict token prefix inclusion against full prompt tokenization; `DiscoverReplyDivergenceBoundary` detects reply divergence without per-template rules via differential rendering using synthetic user markers (`__llmp_diff_marker_alpha__` vs `__llmp_diff_marker_beta__`).
- Prefill-launch predictor & hit verification (`src/runtime/prefill.h`, `src/runtime/prefill.cc`): `PredictPrefillLaunches` steps `PrefillRows` matching `RunPrefillChunks` exact 8-row tile rules from 1024 rows; `VerifyPrefillHitLaunches` compares predicted vs observed prefill launches.
- Verified natively on `spark` (`spark-c4e2`) across Qwen 3.8, DeepSeek V4, and Gemma 4 in `tests/unit/turn_reuse_test.cc`.

## Checkpoints off the turn path: mutable byte ranges, pipelining, and write-behind staging (2026-10-31)

Measured and implemented checkpoints off the turn path
([details](experiments/m35-checkpoints-off-turn-path/README.md), prospective protocol
`/tmp/protocol-m35-checkpoints-off-turn-path.md`, SHA-256 `a479f0621e1d7b5f2f14dd25035e35e53cdf23200de85023cedb404514d3d4aa`):
- `src/engine/checkpoint_file.h`, `src/engine/checkpoint_file.cc`, `src/model/state_contract.h`, `src/model/state_contract.cc`:
  - `CheckpointMutableRanges` and `MeasureMutableVsWholePageStateBytes`: intersects live state extents with contract `writes`, clipping and
    coalescing disjoint mutated intervals into subranges ($0 < \text{bytes} \le 2\text{ MiB}$).
  - `MeasureMutableVsWholePageBytes`: compares logical and 4 KiB direct-I/O block bytes between
    whole-page extents (`CheckpointPages`) and mutable subranges.
  - Quantified checkpoint byte reduction across context positions 64, 256, 1024, 4096 on Qwen3.8 Flash
    (up to 28.56% reduction) and DeepSeek V4 Flash (up to 36.65% reduction, saving 112.1 MiB per checkpoint).
  - Double-buffered pipelined restore (`Restore` / `RestorePipelined`): overlaps direct-I/O disk read and
    inline XXH3-128 verification of range $i+1$ with device copy retirement of range $i$ across alternating
    staging windows, pre-reading range 0 before `prepare()` to preserve `mutated == false` on page 0 disk corruption,
    and quarantining only unproven staging buffers.
  - Write-behind staging capture (`CaptureWriteBehind`): double-buffered direct-I/O staging with inline
    XXH3-128 hashing, falling back cleanly to single-buffering under capacity pressure.
- Unit and host verification:
  - `live_state_test`: verified subrange capture (12 KiB logical vs 2 MiB), double-buffered capture and pipelined restore
    reporting 2 active staging windows, byte-exact memory integrity, and unproven quarantine isolation.
  - `state_contract_test`: verified byte reductions across all model configurations.

## Token-keyed row read-ahead and device-keyed row delivery (2026-10-31)

Implemented token-keyed row read-ahead and device-keyed row delivery from `docs/plan.md` ("Token-keyed row read-ahead, measure first", lines 1327–1348), `docs/deepinfer-assessment.md` §4, and `docs/flare-assessment.md` §2 ([details](experiments/m35-token-keyed-row-read-ahead/README.md), prospective protocol `/tmp/protocol-m35-token-keyed-row-read-ahead.md`, SHA-256 `17622b5793917c87661d78a678d949535591c08429d78fa7218284fc5e111327`):
- `MeasurePleRowReuse` (`src/engine/ple_rows.h`, `src/engine/ple_rows.cc`): measures total lookups, within-chunk vs global distinct rows, cross-chunk repeated rows, landing bytes, global distinct 4 KiB block bytes, and repeated block bytes across multi-chunk sequences. Confirmed that cross-chunk row reuse across distinct conversational turns is small (< 5%), so a persistent row cache does not justify its footprint compared to stream-overlapped read-ahead.
- Two-phase read-ahead (`PleRowReadAhead` in `src/engine/ple_rows.h`, `src/engine/ple_rows.cc`): non-blocking `Begin`, incremental progress `Pump`, and polling `Wait` matching `ReadPleRows` bit-for-bit while preserving unknown-submission wait and failed-read drain invariants.
- Device-keyed row delivery (`DeviceRowMailboxHeader`, `DeviceRowMailboxView`): 64-byte aligned host-mapped mailbox with atomic sequence synchronization (`PublishDeviceRowRequest`, `ServiceDeviceRowMailbox`), servicing GPU-selected decode and draft token rows into pinned landing memory with zero CPU payload copies (D-081) and gathering into device slots via `GatherPleRows`.
- Measured direct-I/O read latencies on Spark GB10 (`UringStorage`): decode (1 token, 16 lookups) = 32.2 µs; decode draft (4 tokens, 64 lookups) = 210.0 µs; prefill (64 tokens, 1024 lookups) = 2.47 ms; prefill (256 tokens, 4096 lookups) = 1.20 ms.
- Verified natively on `spark` (`spark-c4e2`) across all 13 tests in `tests/unit/ple_rows_test.cc`.

## Messages route and Claude Code profile (2026-10-31)

Implemented the Anthropic Messages route and Claude Code client profile on the runtime front door
([details](experiments/m35-messages-route/README.md), prospective protocol
`/tmp/protocol-m35-messages-route.md`, SHA-256 `ea4e6615332ceab62d7181dd93f329855179d4954f9534797107fd1b807a00a9`):
- `POST /v1/messages` request parsing (`ParseMessagesRequest` in `src/runtime/api.{h,cc}`):
  - Top-level `system` strings and text block arrays parsed into leading `Role::kSystem` messages.
  - Standalone `x-anthropic-billing-header:` attribution blocks on block 0 of an array are stripped so that shared-prefix caching excludes per-conversation fingerprinting; merged blocks or later entries are retained intact.
  - User and assistant messages parsed into structured content parts; `tool_use` and `tool_result` blocks linked by `tool_use_id` and normalized to `Role::kTool`. Unverified `thinking` blocks in assistant history rejected with 400 naming `"bound to a different conversation"`.
  - Tools and tool choice (`auto`, `none`, `any`, `tool`) parsed into `chat::ToolRequest`.
  - Claude Code default fields: `thinking` (other than `{type: "disabled"}`) rejected naming `"thinking"`; `context_management` accepted for `clear_thinking_20251015` with `keep: "all"` and otherwise rejected naming `"context_management"`; `output_config.effort` mapped to `ChatRequest::reasoning_effort` and checked via trial render against the model template, rejecting unsupported effort naming `"output_config"`; `cache_control` advisory markers accepted and ignored.
- Responses, token counting, and discovery:
  - Non-streaming `MessageJson` and `MessageJsonBytes` producing the Anthropic message envelope with `stop_reason` and truthful usage (`input_tokens = prompt_tokens - cached_tokens`, `cache_creation_input_tokens = 0`, `cache_read_input_tokens = cached_tokens`, `output_tokens = completion_tokens`).
  - Streaming on `POST /v1/messages` wired to `StreamEncoder(StreamRoute::kMessages)` with `message_start`, `content_block_start`, `content_block_delta` (`text_delta`, `input_json_delta`), `content_block_stop`, `message_delta`, `message_stop`, and `: ping` keepalives during queues and swaps.
  - `POST /v1/messages/count_tokens` counting tokens from the model's own tokenizer and chat template (`Backend::CountTokens`) without decode or GPU weight residency, returning `{"input_tokens": N}` with `Phase::kIdle`.
  - `GET /v1/models` and `GET /v1/models/{id}` returning the Anthropic model list and model shapes when `anthropic-version` or `x-api-key` is present, carrying `display_name` and `description`.
  - Protocol-shaped error responses (`{"type":"error","error":{"type":...,"message":...}}`) on `/v1/messages` and `/v1/messages/count_tokens`, with `Retry-After: 10` and `x-should-retry: true` on 429/503.
- Verification:
  - 14 focused unit and server integration tests in `tests/unit/api_test.cc` covering request parsing, attribution stripping, tool conversion, default field handling, truthful usage calculation, Anthropic model discovery shapes, and live HTTP `POST /v1/messages`, `POST /v1/messages/count_tokens`, SSE streaming, and error envelopes.

## Reduce remaining repeated Setup graph construction/selection cost (2026-10-31)

Implemented M3.5 plan item "Reduce remaining repeated Setup graph construction/selection cost" (`docs/plan.md` lines 1060–1063; `docs/optimization-inventory.md` T96) ([details](experiments/m35-setup-graph-reuse/README.md), prospective protocol `/tmp/protocol-m35-setup-graph-reuse.md`, SHA-256 `6f079fc948a8bb1d2f8018046fab894c1681a1eb66fcae7259d6b2fd08ee9f39`):
- **Eliminate redundant `BuildStep` loop in `PrepareComponentPlacement` (`src/runtime/component_build.cc`):**
  Replaced the redundant `for (const planner::StepShape& s : setup)` loop calling `components::BuildStep` for speculating drafters with a single `components::VisitWeightBindings` traversal. This eliminates $N_{\text{setup}}$ full `ir::Graph` constructions before `ModelRunner::Setup` begins.
- **Reuse `ir::InferenceCache` across consecutive `Setup` builds via `SharedCompilerAllowance` (`src/ir/infer.{h,cc}`, `src/engine/component_source.{h,cc}`):**
  Added generation-counter $O(1)$ resets (`generation_` and `Entry::generation`) to `ir::InferenceCache`. Allowed `SharedCompilerAllowance` to own a reusable `ir::InferenceCache` across scopes, and added `ir::InferenceScope(ir::InferenceCache* borrowed, std::uint64_t budget_bytes)` so `ComponentStepSource::BuildWith` and `CommitBuffers` reuse memoized operator inferences across all consecutive `Setup` probe builds on the driver thread while bounded by the working-set budget.
- **Checked disjoint-storage bound in `PlaceActivations` and physical placement reuse (`src/planner/placement.{h,cc}`, `src/planner/plan.{h,cc}`, `src/kernels/common/step_program.h`, `src/engine/graph_plan.cc`, `src/kernels/ggml/lower.cc`, `src/engine/model_runner.cc`):**
  Added `measuring_activation_floor` to `kernels::Addresses`, populated with the running activation high-water mark in `ModelRunner::Setup`. Passed as `skip_if_disjoint_at_most` to `planner::PlaceActivations`, assigning consecutive disjoint alignment-aligned offsets in $O(N)$ without running `FitIntervals` when the disjoint sum is $\le$ floor. In `Lowering::PlacePhysical`, reused physical placement directly on the second call when no reads were cleared and step node sequences and regions are unchanged.
- Verified in unit tests: `tests/unit/ir_test.cc`, `tests/unit/planner_test.cc`, and `tests/unit/model_runner_test.cc`.

## NVFP4 and MXFP4 scale compression (CSF) in the importer (2026-10-31)

Implemented scale compression (CSF) streaming decoding in `src/import/` for NVFP4 and MXFP4 checkpoints
([details](experiments/m35-nvfp4-csf-decoder/README.md), prospective protocol
`/tmp/protocol-m35-nvfp4-csf-decoder.md`, SHA-256 `fbd36819470428daec7264231ff8bb4d3f01d8e69ab563aa3158106982093e8b`):
- Shard and container paths:
  - Allowed relative `"tensors/<filename>.safetensors"` shard paths in `src/import/readers/safetensors.cc`, `src/import/archive_input.cc`, `src/artifact/artifact.cc`, and `src/import/writer.cc` under `artifact::schema::IsKeptName` and `ShardName`, enabling source provenance for split-directory checkpoints (`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`, `GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD`, `DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`).
- Quantization parsing and pairing:
  - Recognized `"weight_scale_encoding": "csf"` in `quantization_config` (`src/import/readers/hf_quant.cc`) for NVFP4, MXFP4, and MXFP8 schemes.
  - Paired `<module>.weight_scale.{nvfp4,mxfp4}_csf_fixed` with companion `<module>.weight_scale.{nvfp4,mxfp4}_csf_exceptions` (handled in shards or `skipped_tensors`).
  - Refused unknown `weight_scale_encoding` values with `Rule::kUnsupported`.
- Streaming tile decoders:
  - Streaming tile decoders in `src/import/route.{h,cc}` for `CsfCodec::kNvfp4Csf` (`byte-window4-fixed-stream-u24-exceptions/1`) and `CsfCodec::kMxfp4Csf` (`row-base-offset1-u24-exceptions/1`) decoding directly to `PartRole::kBlockScales` in either canonical `kSplit` or swizzled `kScaleAtoms` layout across arbitrary read chunks.
  - Preserved `sizeof(PartRouteExecution) == 184` bytes (`sizeof(Copy) <= 256` bytes) by allocating CSF decoding state in `struct CsfExecution`.
  - Enforced geometry constraints (`rows % 16 == 0`, `cols % 2 == 0` for NVFP4; `cols % 8 == 0` for MXFP4), rejected out-of-range exception indices (`idx >= rows * cols`), and rejected undefined decoded scale codes (`0x7F` for `UE4M3`, `0xFF` for `E8M0`).
- Verification:
  - Verified bit-exact match against real checkpoint tensors:
    - DeepSeek-V4 `layers.0.ffn.experts.0.w1.scale` (MXFP4 CSF, 2048x128 `E8M0`): decoded SHA-256 `f6d1dded5050229778c779005661fabd9db83ff6b78ea0c1ea488aa41d57ff5c` bit-for-bit matches reference receipt.
    - Qwen3.8 `down_proj.weight_scale` (NVFP4 CSF, 2560x40 `UE4M3`): decoded SHA-256 `e7a16aa0efb0bebaf528eb5053d011875e12ed7b06e183ecebd07ff14ea99220`.
  - 6 focused unit tests in `tests/unit/import_route_test.cc` and `tests/unit/import_test.cc`. Full import suite (142 tests) passed on workstation (`native`) and Spark (`spark-native`).

## Minimal Shared-Prefix Reuse Across Conversations (2026-10-31)

Implemented cross-conversation shared-prefix capture, lookup, and restoration in `src/runtime/`
([details](experiments/m35-shared-prefix-reuse/README.md), prospective protocol
`/tmp/protocol-m35-shared-prefix-reuse.md`, SHA-256 `dd3216e4d3a2c267d7a3a7e74532be341b2495a9361767173254d574c6063205`):
- Renderer-reported declared prefix boundary in `Llm::RenderChat` (`src/runtime/serving.h`, `src/runtime/llm.cc`):
  - Resolves `BoundaryKind::kPrefixEnd` to an exact token position `< ids.size()`.
  - Tokenizes prefix with special token spans and guarantees strict prefix equality (`CommonPrefix(prefix_ids, ids) == prefix_ids.size()`) without per-template rules.
- Model-wide shared-prefix checkpoint cache with independent retention $T_{\text{prefix}}$ (168h default, D-031):
  - `SharedPrefixCheckpoint` holds domain-separated 128-bit XXH3 key, funded token storage, `CheckpointFile` covering state contract mutable ranges (KV, windows, recurrent, compressor carries, drafters), footprint, layout, cursor, and decoding state.
  - Indexed by `PrefixBucketTable` and coordinated across concurrent waiters by `SharedPrefixTransfers`.
  - Capture stops prefill at `prefix_boundary` when not already cached; restores into new/cleared branches under transfer tickets; refreshes only the shared entry's `last_used` and `reuses`.
  - Preserved across branch lifecycle (`Branch::Clear`, `Branch::Forget`, `Branch::ReleaseIdleState`).
  - Integrated into server disk accounting and LRU trimming under `spill_budget_gib`.
- Prefill hit launch verification (`PredictPrefillLaunches`, `VerifyPrefillHitLaunches`):
  - Sets `expected_chunks` and verifies `hit_launches_verified` on `PrefillRun` (`src/runtime/prefill.h`).
- Byte stability measurements across agent prompts:
  - Evaluated multi-kilobyte system + tool definitions for OpenCode v1.19.3, Claude Code (billing header stripped), and Codex on Qwen 3.8, DeepSeek V4, and Gemma 4.
  - Quantified 100% byte stability and key agreement across conversations in the same workspace/date.
  - Documented exact divergence token index for cross-folder / cross-date variations (preserving volatile block ordering off by default).
- Verified on Spark (`spark-b`):
  - 18 focused unit tests across `TurnReuseTest` and `LlmServingTest` passed 100%. `runtime_test` (prefill chunks) passed 100%.

## Mixed prefill and generation waves for speculative models (2026-10-31, Spike 26)

Implemented M3.5 plan item "Mixed prefill and generation waves for every model" (`docs/plan.md` lines 1942–1948; Spike 26; `docs/decisions.md` D-102 2026-10-20 amendment; [Flare](docs/flare-assessment.md#owner-decision-aggregate-completion-over-cadence)) ([details](experiments/m35-mixed-speculative-waves/README.md), prospective protocol `/tmp/protocol-m35-mixed-speculative-waves.md`, SHA-256 `1ffeed5ce011d4dc7f9066325cdaf0fe382f88c33b23ae75a4f1ac491dd7a0b4`):
- **Admit `origin_phase == Phase::kVerify` on mixed causal `kPrefill` steps:**
  Admitted multi-row verify segments ($1 + D$ rows, `outputs == rows`, `want_head == true`) on stage 0 prefill in `step.{h,cc}`, `model_runner.cc`, and `execution_contract.cc`. In GDN and PLE blocks (`gdn.cc`, `ple.cc`), emitted `f.step.Save(...)` snapshots rather than `b.CacheStore(...)` cache commits for verify segments. In `StepTransaction::Publish`, advanced positions only for non-verify segments, deferring verify position advancements and commits to `SlotLifecycle::Accept` / `DiscardVerify`.
- **Extend `WaveComposer` to join `kPrefill`, `kDecode`, and `kVerify`:**
  Mapped `Phase::kVerify` to `Phase::kPrefill` in `DispatchPhase` for mixed causal stages, admitted joining prefill with verify and decode segments in `Join`, sorted segments and work items by ascending `slot` in `close()` and `ComposePrediction` to uphold shape ordering invariants, and demoted pure verify waves back to `Phase::kVerify` in `Finish()`. Admitted `kVerify` in `batch_inventory.cc` preview.
- **Orchestrator callback for wave verification (`src/engine/decoding.{h,cc}`, `src/engine/prompt_wave.{h,cc}`):**
  Added `VerifyWaveRunner` callback to `DecodingOrchestrator::Step` and `Speculate`, enabling target verify waves to execute composed inside mixed prompt waves via `RunPromptWave` with readback hooks.
- **Speculative serving in mixed causal waves (`src/runtime/serving.h`, `src/runtime/llm_mixed.cc`, `src/runtime/llm_execution.cc`):**
  Enabled `Llm::supports_causal_waves()` for speculative models, supported adaptive plain fallback with 1-row `kDecode` segments and speculative multi-row verify execution via `speculative_->Step`, partitioned outcomes back to prompts, non-speculative generations, and speculative verify, and updated drafter catch-up (`CatchUpPrompt`) following completed prompts.
- Verified in unit tests on workstation (`native`) and Spark (`spark-native`): `execution_contract_test` (7/7), `model_runner_test` (15/15), `decoding_test` (45/45), and `engine_llm_test` (56/56).

## DSpark confidence calibration screen and confidence-budgeted verification (2026-10-31, Spike 28)

Implemented M3.5 plan item "DSpark `conf_proj` calibration screen and confidence-budgeted verification width" (`docs/plan.md` lines 1954–1956; Spike 28; `docs/decisions.md` D-102 2026-10-20 amendment; [Flare](docs/flare-assessment.md#owner-decision-aggregate-completion-over-cadence)) ([details](experiments/m35-dspark-confidence-budget/README.md), prospective protocol `/tmp/protocol-m35-dspark-confidence-budget.md`, SHA-256 `71c203aeb8be017f4e4b2ece97c21331b1f66fb3e6a6810e272c0cd42e13a4c9`):
- **Sinkhorn Pre-Norm Hidden State Carry (`src/components/hc.{h,cc}`, `src/components/step.{h,cc}`):**
  Emitted pre-norm hidden stream sum `carry = sum` in `hc.mix` at `Site::kFinalNorm` when `f.carry_needed` is asserted; wired carry activation in `step.cc` when the output stage is `head.linear` with `confidence = true`. Admitted 1-column shapes across rank 1 and rank 2 in `CheckRole`.
- **Markov Confidence Head (`src/components/blocks.cc`):**
  Added parameter `confidence` and role `conf_proj` to `head.linear`, verified `markov == true` constraint in `HeadShapes`, and computed sigmoid dot products $c_i = \sigma(\text{conf\_proj} \cdot [h_i; w_1[\text{prev}]])$ emitting features $[1, \text{outputs}]$ in `Markov` / `HeadEmit` and `HeadReference`.
- **Composed Spec Helper (`src/spec/stored.{h,cc}`):**
  Added `spec::ConfigureComposedConfidenceHead` to bind `conf_proj.weight` to role `conf_proj` and set `confidence = true` on the drafter output stage post-composition, preserving existing frozen v1 spec digests when confidence is disabled.
- **Confidence Budgeting & Calibration Screen (`src/execution/confidence_budget.{h,cc}`):**
  Implemented `ExtractDraftConfidences` (payload bounds validation), `AdmitDraftsByConfidence` (causal prefix thresholding $\prod_{j=1}^m c_j \ge \tau$ inspecting $\le m$ only), `ChooseConfidenceVerifyRows` (expected committed tokens per calibrated step cost maximization), `ChooseWaveConfidenceBudgets` (multi-slot wave budget greedy marginal efficiency allocation), and `ConfidenceCalibration` (10-bin decile ECE and per-position metrics).
- **Verified on Spark (`spark-native`):**
  Tested on `spark` (`spark-c4e2`): `confidence_budget_test` (7/7 passed), `components_dsv4_test` (23/23 passed, including `MarkovConfidenceHeadMatchesItsReference`), `components_dsv4_models_test` (3/3 passed, including `DsparkConfidenceHeadCalibratesOnRealWeights` reading real DSpark v1 `conf_proj.weight` [4352, 1] BF16 weights, achieving ECE $\le 0.35$), `approvals_models_test` (1/1 passed), and `decoding_test` (45/45 passed).

## Image size adjustment, rectangular 3-axis RoPE, RGB/RGBA PNG encoding and pre-decode media header bounds (2026-10-31, Spike 32)

Implemented M3.5 plan items for image size adjustment, Ming-Image 3-axis RoPE / 4-channel RGBA PNG output, and pre-decode media header bounds (`docs/plan.md` lines 2219–2226, 2263–2286; Spike 32; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-image-size-and-media-intake/README.md), prospective protocol `/tmp/protocol-m35-image-size-and-media-intake.md`, SHA-256 `4012fd45d054ecabfd346ca643922afb1d249286302e3690fc2bf454d63dfab5`):
- **Image Size Adjustment (`src/model/image_pipeline.{h,cc}`):**
  Added `AdjustImageSize` and `ParseAndAdjustImageSize` scaling both sides down by a single factor $s = \min(\text{max\_side}/\max(w,h), \sqrt{\text{max\_pixels}/(w \cdot h)})$ when either bound is exceeded, rounding down to a multiple of `granule` (at least one granule), recording `adjusted` and `log_message`, and refusing only malformed or non-positive inputs.
- **Rectangular & Profile-Driven 3-Axis Denoiser RoPE (`src/model/image_pipeline.{h,cc}`):**
  Added `ImageDenoiserRotaryRect` supporting rectangular `height x width` latent grids and profile-driven `rope_axes` (both Qwen-Image `16/56/56` and Ming-Image-0.1-Design `32/48/48` with $\theta = 256.0$).
- **RGB/RGBA PNG Encoding & Pre-Decode Header Inspection (`src/model/image_pipeline.{h,cc}`):**
  Added `EncodePng` supporting 3-channel RGB and 4-channel RGBA (color types 2 and 6) via RFC 1950/1951 stored deflate blocks, Adler-32, and CRC-32; added `InspectImageHeader` inspecting PNG (`IHDR`), JPEG (`SOF0`/`SOF1`/`SOF2`), and WebP (`VP8 `/`VP8L`/`VP8X`) headers and enforcing `max_bytes` and `max_pixels` before any pixel decode.
- **Verified in unit tests (`tests/unit/image_pipeline_test.cc`):**
  25/25 unit tests in `image_pipeline_test` and all existing `qwen_image_test` tests passed.

## Audio intake header bounds, 30-second window splitting, 128-bin log-mel filterbank and 24 kHz WAV encoding (2026-10-31, Spike 33)

Implemented M3.5 plan items for audio pre-decode header bounds, 30-second window splitting without refusal (D-102), 16 kHz 128-bin log-mel feature extraction, and 24 kHz WAV encoding (`docs/plan.md` lines 2213–2226, 2290–2300; Spike 33; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-audio-intake-and-windowing/README.md), prospective protocol `/tmp/protocol-m35-audio-intake-and-windowing.md`, SHA-256 `66e9880301f026e1a21678ae3bf79c68a1081aa7b8b7203b7c879e8f5d1be77f`):
- **Pre-Decode Audio Header Inspection (`src/model/audio_pipeline.{h,cc}`):**
  Added `InspectWavHeader` validating RIFF `WAVE` containers (`fmt ` and `data` chunks, PCM 16/24/32-bit, WAVE_FORMAT_EXTENSIBLE, and IEEE Float32) and enforcing `max_bytes` and `max_duration_seconds` before decoding any audio samples.
- **WAV Decoding, Downmixing, Resampling & 30s Window Splitting (`src/model/audio_pipeline.{h,cc}`):**
  Added `DecodeAndWindowWav` downmixing multi-channel audio to mono, linearly resampling to `target_sample_rate` (16 kHz default), and splitting long clips into contiguous 30-second windows (480,000 samples per window at 16 kHz) preserving the final partial window rather than refusing clips longer than 30 s (D-102).
- **128-Bin Log-Mel Spectrogram & 24 kHz PCM16 WAV Encoder (`src/model/audio_pipeline.{h,cc}`):**
  Added `BuildMelFilterbank` ($128 \times 201$ Slaney-normalized triangular filterbank), `ComputeLogMelSpectrogram` (periodic Hann window + log10-mel energy), and `EncodeWavPcm16` for 24 kHz `/v1/audio/speech` responses.
- **Verified in unit tests (`tests/unit/audio_pipeline_test.cc`):**
  9/9 unit tests in `audio_pipeline_test` passed.

## LongRoPE magnitude scaling, LayerNorm and parallel blocks, logit scaling and Phi-3 / Command R / Cohere 2 mappings (2026-10-31, Spike 29)

Implemented M3.5 legacy-tier component and mapping features for LongRoPE, LayerNorm, parallel attention + FFN blocks, logit scaling, and Phi-3 / Command R / Cohere 2 declarative mappings (`docs/plan.md` lines 2024–2025; Spike 29) ([details](experiments/m35-legacy-longrope-parallel-layernorm/README.md), prospective protocol `/tmp/protocol-m35-legacy-longrope-parallel-layernorm.md`, SHA-256 `b3869352c44495433679faf24072d4580ed57f66ab89b2d8a47e4afd9d0b69c8`):
- **LayerNorm & Parallel Blocks (`src/components/defs.h`, `src/components/blocks.cc`, `src/components/attention_core.{h,cc}`, `src/components/attention.cc`, `src/components/ffn.cc`, `src/components/moe.cc`):**
  Added `norm = "rms" | "layer"` (mean-centered LayerNorm via `b.LayerNorm` and `LayerRows`) to `norm.rms`, `attention.dense`, `ffn.glu`, and `ffn.moe`; added `placement = "parallel"` to `attention.dense` (`carry = f.stream`, omitting residual add) and `ffn.glu` (normalizing `f.carry` when valid and adding `f.stream + down + f.carry`).
- **LongRoPE Magnitude Scaling & Head Logit Scale (`src/components/attention.cc`, `src/components/blocks.cc`):**
  Added `longrope` (`attn_factor = sqrt(1 + ln(rope_factor) / ln(yarn_context))` for `rope_factor > 1.0`, combined with per-pair `rope_freqs`) to `attention.dense` and `attention.borrowed`; added `scale` to `head.linear` for Cohere's `logit_scale`.
- **Declarative Mappings (`src/spec/mapping.cc`, `src/spec/mappings/dense.{h,cc}`):**
  Added `phi3`, `command-r`, and `cohere2` mappings and wired parallel block carry wiring in `Synthesize`.
- **Verified on Spark (`spark-b`, `spark-native`):**
  All 5 new component tests, `EveryCatalogComponentHasAReferenceAndIsTested`, `SynthesizeAndBuildStepForPhi3CommandRAndCohere2`, and `CompiledMappingsAreValid` passed on both x86_64 and `spark-b`.

## Jev / SystemOne decision API (`POST /v1/systemone`) and confidence contract (2026-10-31, Spike 31)

Implemented M3.5 plan items for the Jev / SystemOne decision route `POST /v1/systemone`, TypeSafe's published confidence formulas, and D-102 permissive question bounds (`docs/plan.md` lines 2228–2253; Spike 31; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-jev-systemone-api/README.md), prospective protocol `/tmp/protocol-m35-jev-systemone-api.md`, SHA-256 `b1a17772d8d9431d287641b31ebed0661175a2eedad74a02a2399a4637e5f074`):
- **Wire Parsing & D-102 Permissive Bounds (`src/runtime/api.{h,cc}`):**
  Added `ParseSystemOneRequest` accepting both object-map (`{"q1": {...}}`) and array (`[{"id": "q1", ...}]`) question schemas, validating TypeSafe's wire option ranges (`multiple_choice`: 2–255 options, `score`: 2–10 levels) without enforcing Workers AI's 1–64 question count cap (D-102).
- **Published Confidence Formulas (`src/runtime/api.{h,cc}`):**
  Added `ComputeSystemOneDecision` implementing numerically stable softmax and TypeSafe's published confidence formulas:
  - `yes_no`: margin confidence $|p_{\text{yes}} - p_{\text{no}}|$.
  - `multiple_choice`: normalized entropy confidence $1 - H(p)/\ln K$.
  - `score`: continuous expected value $\mu = \sum_{k=1}^L k p_k$ rounded to nearest integer `answer` alongside continuous `expected_score`, and normalized variance confidence $1 - \text{Var}(X)/((L-1)^2/4)$, while recording that Clef's Python reference reports $\max_k p_k$.
- **HTTP Route Dispatch (`src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`):**
  Wired `POST /v1/systemone` through `Server` and `Service::SystemOne`, returning `"object": "systemone.decision"` with `"id": "sys1-..."`, per-question answers/confidences/probabilities, and `usage`.
- **Verified in unit tests (`tests/unit/api_test.cc`):**
  12/12 new `SystemOne*` unit tests and all 185/185 tests in `api_test` passed.

## AWQ, GPTQ and `compressed-tensors` native importer support (2026-10-31, Spike 30)

Implemented M3.5 plan items for AWQ, GPTQ (v1 and v2, 4-bit and 8-bit), and `compressed-tensors` (`nvfp4-pack-quantized` and `pack-quantized`) native importer support (`docs/plan.md` lines 1992–1999; Spike 30; `docs/decisions.md` D-108, D-109) ([details](experiments/m35-awq-gptq-compressed-tensors-import/README.md), prospective protocol `/tmp/protocol-m35-awq-gptq-compressed-tensors-import.md`, SHA-256 `3621f6e9995c54c1f712f202bb8a1bed7b50d413f1014256252413062eecaca8`):
- **Streaming Route Unpackers & Reciprocal Scalar Fold (`src/import/route.{h,cc}`, `src/import/transforms.{h,cc}`, `src/import/checkpoint.{h,cc}`):**
  Added `PartRoutePlan::AffineUnpack` unpacking AWQ interleaved 4-bit nibbles (`kAwqCodes`, `kAwqZeros`), GPTQ 4-bit/8-bit column-packed (`kGptqCodes`) and row-packed (`kRowPackedCodes`) weights, GPTQ v1/v2 zero-points (`kGptqZeros` with `+1` offset for v1), and `[K/group, N] -> [N, K/group]` scale matrices (`kTransposeScales`) into canonical split `Encoding::kAffine` parts (`kCodes`, `kBlockScales`, `kZeros`) with optional head permutation; added `ScalarFold::kReciprocal` (`1.0f / val`) for `compressed-tensors` `nvfp4-pack-quantized` `weight_global_scale` (`s_2 = 1 / weight_global_scale`) and zero-point support in `HeadPermutationPlan::Make`.
- **HF Quantization Recognition, Pairing & Static `g_idx` Provenance (`src/import/readers/hf_quant.{h,cc}`, `src/import/normalize.cc`, `src/import/indexed_parts.cc`):**
  Added `kAwq`, `kGptq`, `kCompressedNvfp4`, and `kCompressedPack` to `QuantScheme`; paired `.qweight`/`.weight_packed`, `.scales`/`.weight_scale`, `.qzeros`/`.weight_zero_point`, and `.weight_global_scale`; validated GPTQ `g_idx` static group order (`g_idx[k] == k / group_size`), hashing `g_idx` into `plan.semantic_` and refusing non-static `g_idx` permutations with `Rule::kUnsupported`.
- **Verified in unit tests (`transforms_test`, `import_route_test`, `import_test`):**
  14/14 in `transforms_test`, 16/16 in `import_route_test` (including exact `kernels::reference::DecodeRows` parity for AWQ, GPTQ v1/v2 4-bit/8-bit, and row-packed weights), and 66/66 in `import_test` passed.

## Multimodal chat content intake, inline data URI decoding and context-derived media bounds (2026-10-31, Spike 35)

Implemented M3.5 plan items for multimodal chat content intake (`AudioPart`, `VideoPart`), inline RFC 2397 data URI decoding with remote URL refusal by default, and context/memory-derived media bounds (`docs/plan.md` lines 2220–2227; Spike 35; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-multimodal-chat-intake/README.md), prospective protocol `/tmp/protocol-m35-multimodal-chat-intake.md`, SHA-256 `e002810893ff2583eacf75990a8069ca562c6584f0b9bd1fdef24e442e947229`):
- **Structured Content Parts (`src/chat/chat.{h,cc}`):**
  Added `AudioPart` (`media_type`, `source`, `format`) and `VideoPart` (`media_type`, `source`) to `MessagePart`, updating `Content::PayloadBytes`, `StorageBytes`, `ProjectionBytes`, and `ProjectContent` so text-only renderers refuse non-text media parts with explicit diagnostic errors.
- **Inline Data URI Decoding & Pre-Decode Header Inspection (`src/chat/media_intake.{h,cc}`):**
  Added `ParseMediaSource` refusing remote URLs (`http://`, `https://`, `file://`, `ftp://`, `ws://`, `wss://`) by default (`allow_remote_urls = false`) and enforcing `max_bytes` before base64 buffer allocation; added layer-compliant pre-decode header inspectors for PNG/JPEG/WebP, WAV (`RIFF/WAVE`), and MP4 (`moov`/`mvhd`/`tkhd`); and added `DeriveMediaIntakeBounds` and `InspectAndValidateChatMedia` deriving permissive bounds from memory and remaining context tokens without fixed count caps (D-102), splitting >30 s audio into 30 s windows, sampling video at 2 fps, and enforcing aggregate prompt + media token budgets.
- **Verified in unit tests (`tests/unit/chat_test.cc`):**
  7/7 new `MediaIntake*` and `ChatContent*` unit tests and all 49/49 tests in `chat_test` passed.

## NoPE, unweighted QK-Norm, value scaling, squared-ReLU, LatentMoE and expert-input scaling (2026-10-31, Spike 34)

Implemented M3.5 plan items for frontier/modern open-model attention, FFN, and MoE architectural variations (`docs/m35-families.md` lines 191–228; Spike 34) ([details](experiments/m35-nope-chunked-attn-and-moe-variants/README.md), prospective protocol `/tmp/protocol-m35-nope-chunked-attn-and-moe-variants.md`, SHA-256 `59b501155b5504cf44673a70b1a7574bcfd1a26e6cde00cddff6fb170f9a2b2b`):
- **Attention Capabilities (`src/components/attention.cc`):**
  Added `qk_norm_unweighted` (per-head RMS/Layer normalization without scale weights, for Llama 4 Scout), `value_scale` (scaling V before cache store and in stateless attention when `kd != vd`, for MiMo V2), and `output_bias` (`kOutputBias`, for `gpt-oss`).
- **FFN & MoE Capabilities (`src/components/ffn.cc`, `src/components/moe.{h,cc}`):**
  Added `activation = "relu2"` and `ungated` (`relu(x)^2 -> down` 2-matrix FFN and MoE for Nemotron 3 Super), `latent_dim` (`kLatentIn` / `kLatentOut` bottleneck around routed experts for Nemotron 3 Super's LatentMoE), `router_bias` on `sigmoid_topk` and `softmax_topk` (for Kimi Linear, Nemotron 3 Super, GLM-4.7, MiniMax M2), and `scale_expert_input` (multiplying expert slot input by routing weight before projection and reducing with unit weight, for Llama 4 Scout).
- **Verified on x86_64 and `spark-b` (`tests/unit/components_test.cc`):**
  5/5 new unit tests and all 72/72 tests in `unit.ComponentsTest` passed on both x86_64 and `spark-b`.

## Media generation HTTP routes: images, edits, speech synthesis and async video jobs (2026-10-31, Spike 36)

Implemented M3.5 plan items for media generation routes (`POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/audio/speech`, and `/v1/videos` async jobs; `docs/plan.md` lines 2254–2305; Spike 36; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-media-generation-routes/README.md), prospective protocol `/tmp/protocol-m35-media-generation-routes.md`, SHA-256 `91d4751b87f4694dda194d61f6f74eb5b0418a43d53c2051face9d0ad101799a`):
- **Image Generation & Edit Routes (`src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`):**
  Added `ParseImageGenerationRequest`, `EncodeImageAsBase64Png`, and `FormatImageGenerationResponse` supporting OpenAI image generations/edits, vLLM-Omni diffusion extensions (`num_inference_steps`, `guidance_scale` / `true_cfg_scale`, `negative_prompt`, `seed`), Ming-Image `background: "transparent"` 4-channel RGBA PNGs, automatic size adjustment via `model::ParseAndAdjustImageSize`, and pre-decode header validation for reference and mask images.
- **Audio Speech Route (`POST /v1/audio/speech`):**
  Added `ParseAudioSpeechRequest` and `EncodeAudioSpeechWav` supporting OpenAI TTS fields and Breeze-TTS-2 / Qwen3-TTS `instructions` and `reference_audio` WAV header validation, returning 24 kHz 16-bit mono WAV streams.
- **Asynchronous Video Jobs (`/v1/videos`):**
  Added `ParseVideoJobRequest` and `VideoJobStore` (`POST /v1/videos`, `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}`) enforcing single-fetch content reclamation (`TakeJobContent` frees stored MP4 bytes upon first fetch) and TTL expiry reclamation.
- **Verified in unit tests (`tests/unit/api_test.cc`):**
  7/7 new media route unit and HTTP integration tests and all 192/192 tests in `api_test` passed.

## M3.5 GGUF pre-tokenizers, Kimi-K2 Han script property and Tiny-Aya digit-grouping assertion (2026-10-31, Spike 38)

Implemented M3.5 plan items for GGUF pre-tokenizer presets and regex VM extensions (`docs/m35-families.md` lines 244–253; Spike 38; `docs/decisions.md` D-088) ([details](experiments/m35-tokenizers-and-pretokenizers/README.md), prospective protocol `/tmp/protocol-m35-tokenizers-and-pretokenizers.md`, SHA-256 `122ea82efe7cd371c25299055a5f5e1b10ffc76607d13d6f54ad09b4cba2913c`):
- **Regex VM Extensions (`src/tokenizer/regex.{h,cc}`):**
  Added `\p{Han}` and `\P{Han}` matching the 9 CJK Unified and Compatibility Ideograph ranges from `llama.cpp` `unicode_cpt_is_han` across GGUF and HuggingFace dialects; added `\d` and `\D` ASCII digit escapes; and added `Op::kDigitGroupBoundary` evaluating `(?=(?:\d{3})*\b)` for Tiny-Aya / Cohere 2 MoE right-aligned 3-digit grouping without recursive VM execution.
- **GGUF Pre-Tokenizer Presets (`src/tokenizer/presets.cc`):**
  Added expression arrays (`kBAILINGMOE`, `kSEED_CODER`, `kLAGUNA`, `kUFAKZEKA`, `kKIMI_K2`, `kTINY_AYA`) and registered 14 M3.5 GGUF pre-tokenizer presets (`glm4`, `glm5`, `chatglm-bpe`, `bailingmoe`, `bailingmoe2`, `llada-moe`, `seed-coder`, `laguna`, `ufakzeka`, `kimi-k2`, `tiny_aya`, `cohere2moe`, `afmoe`, `grok-2`) transcribed from `llama.cpp` v0.6.0.
- **Verified in unit tests (`tests/unit/tokenizer_test.cc`):**
  4/4 new unit tests (`Regex.HanScriptPropertyMatchesCjkIdeographsAndInverts`, `Regex.DigitGroupingAssertionSplitsRightAlignedThreeDigitGroups`, `PreTokenizer.M35GgufPresetsResolveAndCompile`, `PreTokenize.M35PresetsSplitHanDigitGroupsAndStages`) and all 147/147 tests in `tokenizer_test` passed.

## Symmetric `compressed-tensors` `pack-quantized`, GPTQ static `g_idx` verification and safe PyTorch ZIP/pickle reader (2026-10-31, Spike 37)

Implemented M3.5 plan items for symmetric `compressed-tensors` `pack-quantized` checkpoints, on-disk GPTQ static `g_idx` validation, and a safe non-executing PyTorch `.pth`/`.pt` ZIP and restricted-pickle archive reader (`docs/plan.md` lines 1992–1999, 2269; Spike 37; `docs/decisions.md` D-009, D-108, D-109) ([details](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md), prospective protocol `/tmp/protocol-m35-symmetric-pack-and-safe-pickle-import.md`, SHA-256 `c4e4d3dc26a2a2bf45d462db1e5fdf3f4b79344559bfa492543b23571ac45158`):
- **Symmetric `pack-quantized` & Companion Tensors (`src/import/readers/hf_quant.{h,cc}`, `src/import/route.cc`, `src/import/transforms.{h,cc}`, `src/import/indexed_parts.cc`, `src/import/normalize.cc`, `src/import/writer.cc`):**
  Added `AffinePackKind::kSymmetricMidpointZeros` synthesizing midpoint bias rows (`0x88` for 4-bit, `0x80` for 8-bit) without physical zero-point tensors on disk; disambiguated `kCompressedPack` row-packed vs column-packed weights cleanly when $N \le G$; recognized `.weight_shape` (`[2]` `I64`/`I32`) and `.weight_g_idx` companions; and validated GPTQ `.g_idx` / `.weight_g_idx` bytes on disk during `ReadSafetensors` / `ParseSafetensors`, refusing non-static actorder permutations with `Rule::kUnsupported`.
- **Safe Non-Executing PyTorch ZIP & Restricted Pickle Reader (`src/import/readers/pytorch_zip.{h,cc}`, `src/import/reader.cc`):**
  Added `ParsePytorchZip`, `ReadPytorchZipFile`, and `ReadKokoroDirectory` adhering to D-009: parses ZIP central directories (uncompressed entries only, rejecting path traversal and out-of-bounds spans) and evaluates a strict non-executing state machine over pickle protocols 2–5 allowlisting only `OrderedDict`, `_rebuild_tensor{_v2}`, and `torch.*Storage` while refusing arbitrary globals or opcodes with `Rule::kUnsupported`.
- **Verified in unit tests and against live NAS archives (`transforms_test`, `import_route_test`, `import_test`):**
  14/14 in `transforms_test`, 16/16 in `import_route_test`, and 70/70 in `import_test` passed (including live verification against `google/gemma-4-12B-it-qat-w4a16-ct`, `casperhansen/llama-3.3-70b-instruct-awq`, refusal of non-static `g_idx` in `RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16` and `shuyuej/Llama-3.3-70B-Instruct-GPTQ`, and `hexgrad/Kokoro-82M`).

## Multi-Latent Attention (`attention.mla`), Kimi Delta Attention (`attention.kda`) and Mamba2 SSD (`attention.mamba2`) components (2026-10-31, Spike 40)

Implemented M3.5 plan items for frontier attention and state-space components (`docs/m35-families.md` lines 191–228; Spike 40; `docs/decisions.md` D-107) ([details](experiments/m35-mla-kda-and-mamba2-components/README.md), prospective protocol `/tmp/protocol-m35-mla-kda-and-mamba2-components.md`, SHA-256 `c6b831c5a4e0451eec38a5f91c3fd2a826e678b8c5a4a5033797bd3dc5bba63e`):
- **Multi-Latent Attention (`attention.mla` v1, `src/components/mla.cc`):**
  Added `AttentionMla` supporting both low-rank (`q_a -> q_a_norm -> q_b`) and direct (`q`) query projections, joint latent KV compression (`kv_a -> kv_a_norm -> kv_b`), decoupled RoPE key (`qk_rope_dim > 0`) and NoPE MLA (`qk_rope_dim == 0`), `f.stream_needed` KV-only store path, and exact scalar `Reference` for DeepSeek-V2/V3, Mistral Small 4, GLM-4.7-Flash, GLM-5.3-Flash, and Kimi Linear.
- **Kimi Delta Attention (`attention.kda` v1, `src/components/kda.cc`):**
  Added `AttentionKda` supporting separate `q`, `k`, `v` projections and causal depthwise convolutions (`q_conv`, `k_conv`, `v_conv`), low-rank decay projections (`f_a -> f_b` with `dt_bias`, `a`, and optional `gate_lower_bound` clamping), low-rank output gating (`g_a -> g_b`), recurrent `GatedDeltaNet` state with speculative verify/commit, and exact scalar `Reference` for Kimi Linear and GLM-5.3-Flash.
- **Mamba2 SSD (`attention.mamba2` v1, `src/components/mamba2.cc`):**
  Added `AttentionMamba2` supporting fused `in_proj` (`z, xbc, dt`), causal depthwise convolution with optional `conv_bias`, `GatedDeltaNet` SSD lowering over `[state_size, head_dim, heads, 1]` recurrent state, skip connection `d`, gated RMSNorm, speculative verify/commit, and exact scalar `Reference` for Nemotron 3 Super and Nemotron 3.5 Lightning.
- **Verified on x86_64 and `spark-b` (`tests/unit/components_test.cc`, `tests/unit/component_catalog_cases.h`):**
  6/6 new unit and catalog tests and all 77/77 tests in `unit.ComponentsTest` passed on both x86_64 and `spark-b`.

## Qwen3.5 dense and MoE MLX mapping, SwitchGLU expert aliases and MTP prefix exclusion (2026-10-31, Spike 42)

Implemented M3.5 plan item "MLX affine import" for Qwen3.5 dense and MoE architectures (`docs/plan.md` lines 2003–2007; Spike 42; `docs/decisions.md` D-085, D-107) ([details](experiments/m35-qwen35-mlx-and-moe-mapping/README.md), prospective protocol `/tmp/protocol-m35-qwen35-mlx-and-moe-mapping.md`, SHA-256 `c684a3cb5c7c07aad43bdba1bdd215b48412cb083452b84e612476017b6582fe`):
- **Expanded Source Architectures & SwitchGLU Expert Aliases (`src/spec/mappings/qwen35.cc`):**
  Admitted `qwen35moe`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, and `qwen3_5_moe_text` across GGUF, HuggingFace safetensors, and MLX containers; added `switch_mlp.{gate,up,down}_proj` aliases (`names::kFfnGateExpsSwitch`, `names::kFfnUpExpsSwitch`, `names::kFfnDownExpsSwitch`) mapping 3D stacked expert arrays to `blk.{layer}.ffn_{gate,up,down}_exps.{weight,weight_scale,weight_bias}` with `.experts = true` and `.any_part = true`; and added `"mtp."` and `"language_model.mtp."` to ignored prefixes during target model import.
- **MLX Folds Contract (`src/spec/mappings/qwen35.cc`):**
  Maintained `norm.plus_one` with `.imported = false` so `Normalize` records it in the stage's effective folds without double-folding `+1.0` into weights that `mlx-lm` already converted; preserved `gdn.value_heads_tiled` and `ssm.a_neg_exp` with `.imported = true`.
- **Verified in unit and staged checkpoint tests (`tests/unit/import_mlx_normalize_test.cc`, `tests/unit/spec_test.cc`):**
  Added `ImportMlxNormalizeTest.Qwen35DenseAndMoeMlxSynthesizeAndValidateSplitParts` verifying synthetic dense and MoE MLX sources with `Encoding::kAffine` split parts, spec synthesis, validation, and binding of all 3 affine parts (`kCodes`, `kBlockScales`, `kBiases`); added `ImportMlxNormalizeTest.RealStagedQwen35DenseAndMoeMlxCheckpointsNormalizeAndValidate` verifying `TensorFold/Qwen3.8-27B-MLX-4bit` and `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` through `ReadCheckpoint`, `NormalizationBound`, `Normalize`, `ValidateSpec`, and `StageLayout`; all 42/42 tests in `spec_test` pass.

## Stable Diffusion WebUI routes, images in chat responses and audio transcriptions (2026-10-31, Spike 41)

Implemented M3.5 plan items for Stable Diffusion WebUI compatibility routes, OpenRouter-style images in chat responses (`message.images` and `delta.images`), and OpenAI `POST /v1/audio/transcriptions` (`docs/plan.md` lines 2337–2344; Spike 41; `docs/decisions.md` D-046, D-101, D-102) ([details](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md), prospective protocol `/tmp/protocol-m35-sd-webui-transcriptions-and-chat-images.md`, SHA-256 `63f10ce87687d0111ff3d2f59f5db706ad6ecb5b287ea22704c77270d05803b2`):
- **Stable Diffusion WebUI Routes (`src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `src/runtime/api_server.{h,cc}`):**
  Added `POST /sdapi/v1/txt2img`, `POST /sdapi/v1/img2img`, `GET /sdapi/v1/sd-models`, and `GET`/`POST /sdapi/v1/options` (`ParseSdWebUiRequest`, `FormatSdWebUiResponse`, `FormatSdModelsJson`, `FormatSdOptionsJson`) over the shared image generation pipeline with `model::ParseAndAdjustImageSize` dimension adjustment and pre-decode `model::InspectImageHeader` validation on `init_images` and `mask`.
- **Images in Chat Responses (`src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`):**
  Extended `CompletionJson` and `CompletionJsonBytes` with `choices[0].message.images` and added `ImageChunkJson` (`choices[0].delta.images`) using OpenRouter's `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` structure (D-046) so `/v1/chat/completions` targeting an image model (`model->image`) executes `Backend::GenerateImages` in both non-streaming and SSE streaming modes while non-image non-chat models (such as `whisper`) remain refused with 400 `model_not_supported`.
- **OpenAI Audio Transcriptions Route (`src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`):**
  Added `POST /v1/audio/transcriptions` (`ParseAudioTranscriptionRequest`, `FormatAudioTranscriptionResponse`, `Backend::TranscribeAudio`) supporting both `multipart/form-data` and `application/json`, pre-decode WAV header inspection (`model::InspectWavHeader`), 30-second windowing at 16 kHz mono (`model::DecodeAndWindowWav`), and `"json"`, `"text"`, `"verbose_json"`, `"srt"`, and `"vtt"` output formats.
- **Verified in unit tests (`tests/unit/api_test.cc`):**
  All 195/195 tests in `api_test` passed (`ServerTest.StableDiffusionWebUiRoutes`, `ServerTest.ChatCompletionsImageModelNonStreamingAndStreaming`, `ServerTest.AudioTranscriptionsRoutesAndWindowing`, `ServerTest.RefusesBeforeAnyWork`).

## Nemotron-H hybrid Mamba2, NoPE attention and squared-ReLU MoE mapping (2026-10-31, Spike 43)

Implemented M3.5 plan items for the declarative `nemotron_h` family mapping across GGUF, safetensors, and MLX containers (`docs/plan.md` lines 2000–2007, `docs/m35-families.md` lines 203–228; Spike 43; `docs/decisions.md` D-085, D-107) ([details](experiments/m35-nemotron-h-mapping/README.md), prospective protocol `/tmp/protocol-m35-nemotron-h-mapping.md`, SHA-256 `7934e60bdb241992433fa091274a804409742705cd4dafd7447c55935f33d7e9`):
- **Declarative `nemotron_h` Mapping (`src/spec/mappings/nemotron_h.{h,cc}`, `src/spec/mapping.cc`, `src/spec/CMakeLists.txt`):**
  Added `NemotronHMapping()` admitting `"nemotron_h"`, `"nemotron_h_moe"`, and `"nemotron_h_text"` across `"gguf"`, `"safetensors"`, and `"mlx"` containers with `kNemotronHLayerTypeCodes` (`0:'m'` `attention.mamba2`, `1:'a'` `attention.dense` with `rotation = "none"` and `rope_dims = 0`, `2:'e'` `ffn.moe` with `activation = "relu2"`, `ungated = true`, `router = "sigmoid_topk"`, `router_bias = true`, and optional `latent_dim`, `3:'d'` `ffn.glu` with `relu2` `ungated`), `ssm.a_neg_exp` fold rules, `backbone.layers.{layer}.mixer.*` and `switch_mlp.fc{1,2}` tensor aliases, and complete metadata classification.
- **NoPE Rotation & Custom Layer Type Code Validation (`src/components/attention.cc`, `src/spec/mapping.cc`):**
  Added `"none"` to `kRotations` in `src/components/attention.cc` for declarative NoPE attention and extended `HasLayerType` / `TypesWithin` in `src/spec/mapping.cc` to recognize layer type characters declared in `mapping.layer_type_codes`.
- **Verified on x86_64 and `spark-b` (`tests/unit/spec_test.cc`, `tests/unit/import_mlx_normalize_test.cc`):**
  `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers`, `ImportMlxNormalizeModelsTest.RealStagedNemotronLightningNormalizesCleanly` (normalizing all 52 layers — 23 Mamba2, 23 MoE, 6 Attention — and all 729 tensors of `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit`), and all 33/33 `MappingTest`, 8/8 `ImportMlxNormalizeTest`, and 35/35 `ImportNormalizeTest` suites passed on x86_64 and `spark-b`.

## EmbeddingGemma 2 assessment, task prefixes, mean pooling and Matryoshka normalization (2026-10-31, Spike 47)

Implemented M3.5 plan item "EmbeddingGemma 2 research addition" (`docs/plan.md` lines 2012–2018, `docs/m35-families.md` lines 78–106; Spike 47; `docs/decisions.md` D-042, D-044) ([details](experiments/m35-embeddinggemma2-assessment/README.md), prospective protocol `/tmp/protocol-m35-embeddinggemma2-and-pooling.md`, SHA-256 `2c8b2722f397bc54ccfb39a0d2f66db5a6b0414b2f151491a6ec079cef0e31fe`):
- **Checkpoint Audit & Metadata Verification (`src/model/embedding_pipeline.{h,cc}`):**
  Inspected and verified `google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b` (`apache-2.0`), resolving the `sliding_window: 512` 5:1 hybrid schedule (`layers 5, 11, 17, 23` full attention with `head_dim = 512, num_key_value_heads = 1, rope_theta = 1000000.0`; 20 sliding layers with `head_dim = 256, num_attention_heads = 4, num_key_value_heads = 2, rope_theta = 10000.0`), `gemma4_vision` 16-layer ViT (`280` output tokens, `[512, 768]` projection), `gemma4_audio` 12-layer Conformer (`[512, 1536]` projection), and `[12288, 512]` PLE projection.
- **SentenceTransformers Embedding Pipeline Adapter (`src/model/embedding_pipeline.{h,cc}`, `src/model/CMakeLists.txt`):**
  Implemented `ResolveEmbeddingTaskPrefix` (all 20 named SentenceTransformers tasks plus custom document title formatting), `MeanPoolHiddenStates`, `ProjectMeanPooledEmbedding` (`[768, 512]`), `TruncateAndNormalizeEmbedding` across Matryoshka dimensions (`768, 512, 256, 128`), and `CosineSimilarity`.
- **Verified in unit and real checkpoint tests (`tests/unit/embedding_pipeline_test.cc`):**
  All 7/7 tests in `embedding_pipeline_test` passed, including verification against the archived `config.json` and `model.safetensors` header on `/mnt/llm`.

## Optional MCP media server over stdio (2026-10-31, Spike 46)

Implemented M3.5 plan item "An optional MCP media server" (`docs/plan.md` lines 2358–2365; Spike 46; `docs/decisions.md` D-005, D-046, D-101, D-102) ([details](experiments/m35-mcp-media-server/README.md), prospective protocol `/tmp/protocol-m35-mcp-media-server.md`, SHA-256 `d1a3cb0cedde66ad97daca93832c4c7c49f13fd5f9ebd6b445924a8a0195c462`):
- **MCP JSON-RPC 2.0 Stdio Server (`src/cli/mcp_media.{h,cc}`, `src/cli/cli.cc`, `src/cli/CMakeLists.txt`):**
  Added `llmp mcp-media [--endpoint URL] [--api-key KEY]` running as a separate process outside the runtime hot path (D-005), implementing `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call` across 6 media tools (`generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, `get_video_status`) over portable POSIX HTTP sockets (`DefaultHttpTransport`).
- **Verified in unit and loopback socket tests (`tests/unit/mcp_media_test.cc`):**
  All 7/7 tests in `mcp_media_test` and 19/19 in `cli_test` passed, including a live loopback TCP server test on `127.0.0.1:0`.

## Kimi-Linear, GLM-4.7-Flash (`deepseek2`) and Mistral-Small-4 (`mistral4`) MLA and KDA mappings (2026-10-31, Spike 44)

Implemented M3.5 plan items for the `kimi-linear`, `deepseek2` (GLM-4.7-Flash), and `mistral4` (Mistral-Small-4) declarative architecture mappings (`docs/m35-families.md` lines 155–265; Spike 44; `docs/decisions.md` D-107) ([details](experiments/m35-kimi-linear-and-glm-mla-mappings/README.md), prospective protocol `/tmp/protocol-m35-kimi-linear-and-glm-mla-mappings.md`, SHA-256 `8554f06329bc6787b4b9f1e8da99743322c3885906aec63c5a46efac41f19929`):
- **Split `k_b`/`v_b` MLA Projections, YaRN Scaling & Unit-Axis Squeezing (`src/components/mla.cc`, `src/components/kda.cc`, `src/components/step.cc`):**
  Extended `attention.mla` with `split_kv_b` (`k_b` `[qk_nope_dim, kv_lora_rank, heads]` and `v_b` `[kv_lora_rank, v_dim, heads]`), `nope` (`qk_rope_dim` unrotated when `nope == true`), and YaRN RoPE scaling (`rope_factor`, `yarn_context`, `beta_fast`, `beta_slow`, `yarn_log_multiplier`); extended `attention.kda` `a` role with `squeeze_rank = 2, squeeze_axes = 0b001`; and taught `RoleFormats` in `src/components/step.cc` to apply `ImportTransform::squeeze_rank` on dense GGUF tensors (`[1, heads]` `ssm_a` and `[conv, 1, channels]` `ssm_conv1d_{q,k,v}.weight`).
- **Declarative `kimi-linear`, `deepseek2`, and `mistral4` Mappings (`src/spec/mappings/mla.{h,cc}`, `src/spec/mapping.{h,cc}`, `src/spec/mappings/rules.h`):**
  Added `KimiLinearMapping()`, `DeepSeek2Mapping()`, and `Mistral4Mapping()` with `FromTensorDim` and `FromTensor` rule helpers, `kKimiLinearCodes` (`0:'k'` `attention.kda`, `1:'m'` `attention.mla`), `leading_dense_block_count` dense/MoE FFN split, and GGUF/safetensors dialects.
- **Verified in unit and real checkpoint tests (`tests/unit/components_test.cc`, `tests/unit/spec_test.cc`):**
  All 89/89 tests in `components_test` and 44/44 in `spec_test` passed, including `import::ReadGguf`, `import::Normalize`, and `components::ValidateSpec` on the archived `Kimi-Linear-48B-A3B-Instruct-Q8_0`, `GLM-4.7-Flash-Q8_0`, and `Mistral-Small-4-119B-2603-UD-Q4_K_XL` checkpoints on `/mnt/llm`.

## CLEF decision model prompt encoding, joint schema head and ragged multi-request execution (2026-10-31, Spike 48)

Implemented M3.5 plan item "Decision models over the Jev API" for `Cloudflare/clef`, `Cloudflare/clef-flash`, and `Cloudflare/clef-omni` (`docs/plan.md` lines 2249–2274, `docs/m35-families.md` lines 699–736; Spike 48; `docs/decisions.md` D-101, D-102) ([details](experiments/m35-clef-decision-head-and-execution/README.md), prospective protocol `/tmp/protocol-m35-clef-decision-head-and-execution.md`, SHA-256 `c5bc007504051b1691db95869c1d55fa8dacd6f3b85a2c8a819be7983d05a0f5`):
- **CLEF Prompt Encoding & Shifted Span Assembly (`src/model/clef_pipeline.{h,cc}`):**
  Added `BuildClefOptions`, `EncodeClefRecord`, and `ParseClefHeadConfig` matching the reference `encoding.py` (`encode_record`): constructs `State: ...Question: ...Answer: [opt0]...[optN-1]`, honors `max_state_tokens` and `max_length` truncation while preserving the question/answer suffix, and shifts `question_spans` and `option_spans` by `-1` to align with next-token prediction positions.
- **Joint Schema Head & Ragged Multi-Request Batching (`src/model/clef_pipeline.{h,cc}`):**
  Added `LoadClefHeadWeights`, `EvaluateClefJointHead`, and `EvaluateClefJointHeadBatch` implementing the 2-layer bidirectional non-causal `ClefTransformerLayer` (`hidden_size = 2048, num_heads = 16, head_dim = 128, intermediate_size = 5632`, QK RMSNorm + SwiGLU MLP) over `[1, question_i, option_{i,j}]` tokens, computing `final_logits = backbone_logits + alpha * schema_logits` (`alpha = softplus(raw_alpha)`), and computing both TypeSafe wire confidence and CLEF top-probability confidence (`top_prob_confidence`).
- **Verified in unit and real checkpoint tests (`tests/unit/clef_pipeline_test.cc`):**
  All 7/7 tests in `clef_pipeline_test` passed, including exact solo vs. ragged multi-request batch bit-equivalence and live weight loading and evaluation on the archived `Cloudflare/clef`, `Cloudflare/clef-flash`, and `Cloudflare/clef-omni` checkpoints on `/mnt/llm`.

## Speech TTS pipelines: Breeze-TTS-2, Qwen3-TTS 12Hz, Kokoro-82M native G2P and voice cache (2026-10-31, Spike 49)

Implemented M3.5 plan item "`/v1/audio/speech` on three text-to-speech testbeds" (`docs/plan.md` lines 2313–2356; Spike 49; `docs/decisions.md` D-005, D-010, D-080, D-101, D-102) ([details](experiments/m35-speech-tts-pipelines/README.md), prospective protocol `/tmp/protocol-m35-speech-tts-pipelines.md`, SHA-256 `b068c447f011a73a084454178691e037e2f56f8dee45fb052b8765bea7b6d727`):
- **TTS Checkpoint Inspection (`src/model/speech_pipeline.{h,cc}`):**
  Added `InspectBreezeTtsConfig`, `InspectQwen3TtsConfig`, `InspectQwen3TtsTokenizerConfig`, and `InspectKokoroConfig` verifying all 8 archived TTS checkpoints (`Breeze-TTS-2`, 5 `Qwen3-TTS-12Hz` variants, `Qwen3-TTS-Tokenizer-12Hz`, and `Kokoro-82M`).
- **Native C++ Kokoro English G2P & IPA Tokenizer (`src/model/speech_pipeline.{h,cc}`):**
  Added `KokoroEnglishToIpa` and `KokoroTokenizeIpa` providing a zero-Python rule-based English grapheme-to-IPA converter and longest-match UTF-8 symbol tokenizer framed by pad token `0` (D-010).
- **Dynamic Voice Cache, Priority First-Frame Schedule, CFG & Telemetry (`src/model/speech_pipeline.{h,cc}`):**
  Added `SpeechVoiceCache` with `base::Xxh3_128`-keyed cloned speaker embeddings and reference codec frames without process restarts; `PlanQwen3TtsChunkSchedule` scheduling frame 0 as a 1-frame high-priority chunk (`1920` samples = `80` ms at 24 kHz) followed by growing chunks (`2, 4, 8, ...` frames); `ApplyClassifierFreeGuidanceLogits`; and `ComputeSpeechLatencyMetrics` (TTFA and RTF).
- **Verified in unit and real checkpoint tests (`tests/unit/speech_pipeline_test.cc`):**
  All 15/15 tests in `speech_pipeline_test` passed against the 8 archived TTS checkpoints on `/mnt/llm`.

## Declarative `gpt-oss`, `mimo2`, `llama4` and `muse-glimmer` architecture mappings and component extensions (2026-10-31, Spike 45)

Implemented M3.5 plan items for the `gpt-oss`, `mimo2` (MiMo-V2.6-Flash), `llama4` (Llama 4 Scout), and `muse-glimmer` (Muse Glimmer 30B) declarative architecture mappings (`docs/m35-families.md` lines 490–729; Spike 45; `docs/decisions.md` D-107) ([details](experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md), prospective protocol `/tmp/protocol-m35-gpt-oss-mimo-scout-muse-mappings.md`, SHA-256 `87af6d7c2a84d4745edc3d908350aa27954b559f88195d1820175bbbb1d32a54`):
- **Component Extensions (`src/components/attention.cc`, `src/components/moe.{h,cc}`, `src/components/blocks.cc`):**
  Added `separate_output_gate` and role `kGate` (`"gate"`) to `attention.dense` for Muse Glimmer; extended `ffn.moe` with `swiglu_oai` (`min(gate, limit) * sigmoid(1.702 * min(gate, limit)) * (clamp(up, -limit, limit) + 1.0)`), `expert_bias` (`gate_experts_bias`, `up_experts_bias`, `down_experts_bias`), and `router_bias` on `softmax_topk` for `gpt-oss`; and ordered `scale` before `softcap` in `head.linear`.
- **Declarative Frontier Mappings (`src/spec/mappings/frontier.{h,cc}`, `src/spec/mapping.cc`, `src/spec/CMakeLists.txt`):**
  Registered `GptOssMapping()`, `Mimo2Mapping()`, `Llama4Mapping()`, and `MuseGlimmerMapping()` across GGUF, safetensors, and EXL3 dialects.
- **Verified in unit and real checkpoint tests (`tests/unit/components_test.cc`, `tests/unit/spec_test.cc`):**
  All 92/92 tests in `components_test` and 46/46 in `spec_test` passed, including synthesis, validation, layout, and step graph construction for all 4 families and header verification on the archived `gpt-oss-20b`, `gpt-oss-120b`, `MiMo-V2-Flash`, `Llama-4-Scout-17B-16E`, and `Muse-Glimmer-30B` GGUF checkpoints on `/mnt/llm`.

## Vision towers and multimodal encoders: Qwen3-VL, Qwen3-Omni, Gemma 4, SigLIP, Llama 4, Pixtral, GLM-Vision and DeepSeek N-layout (2026-10-31, Spike 51)

Implemented M3.5 plan item "Multimodal file inputs" (`docs/plan.md` lines 2211–2253; Spike 51; `docs/decisions.md` D-089, D-101, D-102) ([details](experiments/m35-vision-towers-and-multimodal-encoders/README.md), prospective protocol `/tmp/protocol-m35-vision-towers-and-multimodal-encoders.md`, SHA-256 `4f7207c5449c7c82b0544379dc917eb73705eefbe130630a6fe5158c9e6faf52`):
- **Unified Vision Config & Grid Calculators (`src/model/vision_encoder.{h,cc}`):**
  Added `VisionFamily`, `VisionEncoderConfig`, `ParseVisionEncoderConfig`, `ComputeVisionPatchGrid`, and `ComputeVideoTimestampedGrid` covering Qwen3-VL / Clef, Qwen3-Omni (`deepstack_visual_indexes`), Gemma 4 (`gemma4_vision` 280-token pooling), Gemma 3 (`siglip_vision_model`), Llama 4 Scout (`pixel_shuffle_ratio = 0.5`), Mistral Small 4 (`pixtral`), GLM Vision (`glm5_next_vision`), and DeepSeek V4/V4.1 (`deepseek_v41_vision`), plus 2 fps video frame timestamp sampling.
- **Patch Extraction, $2\times 2$ Spatial Merge, Interleaved M-RoPE, Bidirectional Span Masks & DeepSeek N-Layout (`src/model/vision_encoder.{h,cc}`):**
  Added `ExtractImagePatches2x2`, `SpatialMerge2x2`, `BuildInterleavedMRoPE3D`, `BuildQwenMRopePositions`, `BuildGemmaBidirectionalSpanMask`, `PackDeepSeekNLayoutRowPairs`, and `InspectVisionCheckpoint`.
- **Verified in unit and real checkpoint tests (`tests/unit/vision_encoder_test.cc`):**
  All 9/9 tests in `vision_encoder_test` passed against both synthetic inputs and the archived multimodal checkpoints on `/mnt/llm`.

## EAGLE-3, DFlash/DFlash2, Gemma 4 assistant centroids and Muse-Glimmer drafter pipelines (2026-10-31, Spike 50)

Implemented M3.5 drafter family inspection, tensor verification, and mathematical operator pipelines (`docs/m35-families.md` lines 241–306; Spike 50; `docs/decisions.md` D-089, D-107) ([details](experiments/m35-drafters-eagle3-dflash2-and-mtp/README.md), prospective protocol `/tmp/protocol-m35-drafters-eagle3-dflash2-and-mtp.md`, SHA-256 `6d668eb16d5aa8585b88bd0a4f4a19f16c79ccb14786daf52c2366bafba1992a`):
- **Drafter Family Inspection & Tensor Verification (`src/model/drafter_pipeline.{h,cc}`):**
  Added `DrafterFamilyKind` (`kEagle3`, `kMistralEagle`, `kCohereEagle`, `kGemma4Assistant`, `kDFlash`, `kDFlash2`, `kDFlashLaguna`, `kMuseGlimmerAssistant`), `InspectDrafterConfig`, `InspectDrafterSafetensorsHeader`, and `InspectDrafterDirectory` verifying all 15 archived drafter checkpoints on `/mnt/llm`.
- **EAGLE-3 Fusion, DFlash2 Markov Selector & Gemma 4 Masked Embedding Centroids (`src/model/drafter_pipeline.{h,cc}`):**
  Added `ExecuteEagle3ConcatFc` and `EvaluateEagle3FeatureFusion` ($2 \times \text{hidden\_size}$ layer-0 attention input); `ExecuteDFlashHiddenContextFc` and `EvaluateDFlash2CandidateSelector` (low-rank Markov transition codebooks); `LoadMaskedEmbeddingCentroids`, `LookupMaskedEmbeddingCentroid`, and `EvaluateGemma4CentroidShortlist` (2048 centroids and 262,144-element `token_ordering` permutation); `MapDrafterToTargetVocab`; `ComputeMtpStageLogits`; and `VerifyDrafterTargetAlignment`.
- **Verified in unit and real checkpoint tests (`tests/unit/drafter_pipeline_test.cc`):**
  All 9/9 tests in `drafter_pipeline_test` passed, including inspection of all 15 archived drafter checkpoints and live centroid loading on `google/gemma-4-E2B-it-assistant`.

## Ming-Image-0.1-Design composition, MiniMax-H3 video grids and multi-request diffusion phase batching (2026-10-31, Spike 52)

Implemented M3.5 plan item "Media generation routes: Ming-Image-0.1-Design, MiniMax-H3 video diffusion and multi-request phase cohort batching" (`docs/plan.md` lines 2288–2325; Spike 52; `docs/decisions.md` D-089, D-101, D-102, D-122) ([details](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md), prospective protocol `/tmp/protocol-m35-ming-image-and-video-diffusion-pipelines.md`, SHA-256 `d795c19db32f491d50d96445b032daf1434e0f359fb24240ce6fe9efc5b4a4a5`):
- **Ming-Image-0.1-Design Composition & Flow-Matching Schedule (`src/model/video_pipeline.{h,cc}`):**
  Added `MingImageCompositionInfo`, `InspectMingImageDirectory`, and `ComputeMingFlowMatchSchedule` ($\sigma_i = s t_i / (1 + (s - 1) t_i)$, shift $s = 6.0$) inspecting the 5-component `transformer`, `mllm` (`bailingmm_moe_v2_lite`, selected hidden state layers `[5, 12, 20]`), `connector`, `mlp`, `vae` (4-channel RGBA), and `scheduler` directories on `inclusionAI/Ming-Image-0.1-Design`.
- **MiniMax-H3 Video & Audio VAE Config & Spatio-Temporal Grids (`src/model/video_pipeline.{h,cc}`):**
  Added `MiniMaxH3ConfigInfo`, `InspectMiniMaxH3Directory`, and `ComputeMiniMaxH3LatentGrid` ($1 + (F - 1) / 4$ temporal, $16\times$ spatial, 40 Hz audio tokens, verifying 5s $512^2 \to 30,720$ and 15s $512^2 \to 92,160$ video tokens on `MiniMaxAI/MiniMax-H3`).
- **Multi-Request Phase Cohort Batching & Non-Disruptive Cancellation (`src/model/video_pipeline.{h,cc}`):**
  Added `InitializeRequestLatents` (per-request SplitMix64 / Box-Muller Gaussian latents) and `DiffusionPhaseCohort` (`GroupCompatiblePhaseRequests`, `CancelRequest`, `StepEuler`), verifying that cancelling request $A$ mid-flight leaves peer request $B$ producing bit-for-bit identical final latents to a solo run.
- **Verified in unit and real checkpoint tests (`tests/unit/video_pipeline_test.cc`):**
  All 9/9 tests in `video_pipeline_test` passed against both synthetic inputs and the archived `inclusionAI/Ming-Image-0.1-Design` and `MiniMaxAI/MiniMax-H3` checkpoints on `/mnt/llm`.

## Flare pinned checkpoint qualification, ModelOpt fp4 / mixed-precision pairing, Nemotron-Bolt puzzle inspector, and LiLiCorr dynamic convolution drafter pipeline (2026-10-31, Spike 54)

Implemented M3.5 plan item "Qualify Flare e7b8c01 pinned same-checkpoint comparator packages on /mnt/llm" (`docs/plan.md` lines 1376–1402; Spike 54; D-107, D-108, D-109, D-114, D-121) ([details](experiments/m35-flare-pinned-checkpoints-import/README.md), prospective protocol `/tmp/protocol-m35-flare-pinned-checkpoints-import.md`, SHA-256 `801141e7299f5737a974b59e8bdc56710ffc9620f369e59d7f9a60087e98b89f`):
- **ModelOpt Import & Multi-Part Pairing Enhancements (`src/import/readers/hf_quant.cc`):**
  Added recognition of `quant_method == "modelopt_fp4"`, filtered layer scheme registration to block-scaled formats in mixed precision (admitting unquantized/dense GGML and scalar layers without aborting), recognized scalar $\le 1$ element scale tensors as dense parameters in `ApplyQuantization`, and admitted compatible wildcard vs. resolved exclusion lists between `config.json` and `hf_quant_config.json`.
- **LiLiCorr Drafter Pipeline & Dynamic 1D Convolution (`src/model/drafter_pipeline.{h,cc}`):**
  Added `DrafterFamilyKind::kDFlashLiLiCorr` and LiLiCorr configuration parameters to `DrafterConfigInfo`, implemented `ExecuteLiLiCorrDynamicConv1d` ($K=2$ causal depthwise temporal convolution modulated by low-rank linear projection), and verified `LiLiCorrDraftModel` (179 tensors, dynamic convolution base kernels and projections, attention sink bias, and NVFP4 MLP linears).
- **Nemotron-Bolt Hybrid Puzzle Architecture Inspector (`src/model/drafter_pipeline.{h,cc}`):**
  Added `InspectNemotronBoltPuzzleConfig` and `InspectNemotronBoltDirectory`, parsing `nemotron_h_omni` and `nemotron_h_puzzle` configurations and validating 88 hybrid layers (40 Mamba2, 40 LatentMoE, 8 Attention), `moe_latent_size = 1024`, and heterogeneous MoE `block_configs`.
- **Verified in unit and live checkpoint qualification tests (`tests/unit/drafter_pipeline_test.cc`, `tests/unit/import_models_test.cc`):**
  All 13/13 tests in `drafter_pipeline_test` passed; `ImportSafetensorsModelsTest.FlareComparatorCheckpointsReadCleanly` in `import_models_test` passed against all four pinned Flare comparator checkpoints (`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`, `Qwen3.8-27B-NVFP4`, `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`, and `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr`) and two M4 comparators on `/mnt/llm`.

## M3.5 legacy-tier fixtures and PrismML 1-bit / 2-bit Bonsai qualification (2026-10-31, Spike 53)

Qualified the four approved legacy GGUF fixtures (~17.9 GB) and PrismML 1-bit / 2-bit Bonsai models through the complete pipeline, and established an explicit refusal guard against rotated Hadamard weights (`docs/plan.md` lines 2044–2195; Spike 53; `docs/decisions.md` D-107, D-121) ([details](experiments/m35-legacy-and-bonsai-qualification/README.md), prospective protocol `/tmp/protocol-m35-legacy-and-bonsai-model-qualification.md`, SHA-256 `71142624b297f6c827ff298cd39e0a80c807fe48c71b8bce02b7dc5ca6becb28`):
- **GGUF Encoding Definition for Q2_0 (`src/format/encoding.cc`):**
  Corrected `Encoding::kQ2_0` (GGML type 42) block element count to 128 elements and 34 bytes (32 bytes 2-bit codes + 2 bytes FP16 scale), aligning with upstream GGML definition in `ggml-common.h` and matching `Ternary-Bonsai-27B-Q2_0.gguf` exact tensor offsets and sizes.
- **Rotated Hadamard Bonsai Guard (`src/import/readers/gguf.cc`):**
  Added explicit refusal in `import::ReadGguf` on `prism.hadamard.*` metadata keys, file types 141 (`PQ2_0`) / 143 (`PTQ1_0`), or tensor types 142 / 143, returning `Rule::kUnsupported` with diagnostic `"rotated Hadamard Bonsai weights are unsupported"`.
- **Declarative Mappings (`src/spec/mappings/dense.cc`, `src/spec/mappings/qwen35.cc`, `src/import/normalize.cc`):**
  Enabled Phi-3.5 LongRoPE via `rope_factors_short.weight` with `original_context_length` and `attn_factor`; added `cohere2.vocab_size` and `command-r.vocab_size` auxiliary mappings; added `full_attention_interval`, `qwen35.ssm.inner_size`, `blk.{layer}.post_attention_norm.weight` fallback, and direct `rope.dimension_count` fallback for rotary sections on Qwen3.5.
- **Verified in unit and real checkpoint qualification tests (`tests/unit/legacy_bonsai_qualification_test.cc`):**
  All 6/6 tests in `legacy_bonsai_qualification_test` passed across all four legacy fixtures (`gemma-3-4b-it-qat-Q4_0`, `gemma-2-2b-it-Q8_0`, `Phi-3.5-mini-instruct-Q8_0`, `c4ai-command-r7b-12-2024-Q8_0`), both Bonsai fixtures (`Bonsai-27B-Q1_0`, `Ternary-Bonsai-27B-Q2_0`) and their DSpark drafters, and all three rotated Hadamard checkpoints (`Ternary-Bonsai-2-27B-PQ2_0`, `PTQ1_0`, `Ternary-Bonsai-27B-PQ2_0`).

## EXL3 half-bit trellis, MoE multi-part normalization and 18-checkpoint qualification (2026-10-31, Spike 55)

Implemented M3.5 EXL3 fractional-bit trellis, multi-part matrix normalization, and qualification of all 18 archived EXL3 checkpoints (`docs/plan.md` lines 2199–2212; Spike 55; `docs/decisions.md` D-085, D-107, D-108, D-109, D-121) ([details](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md), prospective protocol `/tmp/protocol-m35-exl3-moe-and-checkpoint-qualification.md`, SHA-256 `117b1f0ad0293193d0f26858e7604ffb952a68a805ff0976dbf02c37015d7bb`):
- **Fractional Bitrate & Half-Bit EXL3 Trellis Support (`src/format/encoding.{h,cc}`, `src/format/tensor_format.cc`, `src/artifact/format_json.cc`, `src/import/readers/exl3.cc`, `src/ir/graph.cc`):**
  Added `bool half_bit = false` to `format::EncodingParams`, supporting fractional bitrates where `last % 16 == 8` (`tile_bytes = 32U * f.params.k_bits + (f.params.half_bit ? 16U : 0U)`) such as 2.5 bpw `MiMo-V2.6-Flash-RL-exl3` (tile depth 40).
- **Native Mapping & Normalization for EXL3 Multi-Part Matrices (`src/import/source_mapping.cc`, `src/import/normalize.cc`, `src/spec/mapping.cc`, `src/spec/mappings/gemma4.cc`, `src/spec/mappings/qwen35.cc`, `src/spec/mappings/frontier.cc`):**
  Normalized `.trellis`, `.suh`, `.svh`, `.mcg`, and `.mul1` suffixes into `.weight` with `kCodes`, `kInputSigns`, `kOutputSigns`, and `kCodebookMarker` companion parts; enabled `IndexedSource()` for modern non-dense EXL3 architectures; registered `gemma4` / `gemma4_text` EXL3 dialects with `FromTensorDim` dimension fallbacks for EXL3 128-padded expert intermediate dimensions (`704 -> 768`); and cleaned up `frontier.cc` container and alias rules to pass `ValidateImportMapping`.
- **Verified in unit and live checkpoint qualification tests (`tests/unit/import_test.cc`, `tests/unit/import_normalize_test.cc`, `tests/unit/import_readers_test.cc`):**
  `ImportNormalizeTest.*` (69/69 passed), `ImportExl3Test.*` (3/3 passed), `ImportRealArchivesTest.ReadAllArchivedM35Exl3Checkpoints` (18/18 archived EXL3 checkpoints across dense and MoE families passed), and `ImportRealArchivesTest.NormalizeGemma4DenseAndMoeExl3Checkpoints` (dense `mul1`/`mcg` and 128-expert MoE `gemma-4-26B-A4B-it-exl3` passed).

## Row-invariant EXL3 linear, coalesced low-bit word schedule and grouped mixed-width MoE (2026-10-31, Spike 58)

Implemented M3.5 EXL3 optimization primitives for row-invariant 1–128 row dense linear evaluation, coalesced warp word-load schedules, and grouped mixed-width routed MoE experts (`docs/plan.md` lines 2199–2219; Spike 58; `docs/decisions.md` D-053, D-080, D-091, D-092, D-107, D-108) ([details](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md), prospective protocol `/tmp/protocol-m35-exl3-row-invariant-and-grouped-moe.md`, SHA-256 `597c466c7beb0127e3723dace6e908fbeb38aa131881f25dd6aa606ad6ddbf80`):
- **Deterministic K-Split & Coalesced Word Schedule (`src/kernels/reference/decode_exl3.{h,cc}`):**
  Added `RowInvariantSplitK(k, n)` selecting deterministic K-splits in `[1, 8]` from `(k, n)` independent of batch size `rows`, and `ComputeCoalescedTileLoad(bits, lane)` computing coalesced 32-bit word loads across warp lanes `0..31` for `bits = 1..8` with next-tile prefetch counts.
- **Row-Invariant Dense EXL3 Linear & Grouped Mixed-Width Routed MoE (`src/kernels/reference/decode_exl3.{h,cc}`):**
  Added `EvaluateRowInvariantExl3Linear` (`1..128` rows across all 24 `(codebook, k_bits)` combinations, bit-exact across solo and batched runs and matching `Rows`), and `EvaluateGroupedMixedWidthExl3Moe` (grouped mixed-width routed EXL3 MoE experts with fused SwiGLU and deterministic slot-ordered top-k combine without cross-expert atomics).
- **Verified across `native`, `cpu`, `cross`, and `spark` (`tests/unit/decode_test.cc`):**
  All 7/7 tests in `decode_test` passed.

## TensorFold MLX 4-bit checkpoint qualification and 10-grammar tool-call matrix (2026-10-31, Spike 57)

Implemented M3.5 MLX affine 4-bit checkpoint qualification and complete 10-grammar tool-call verification (`docs/plan.md` lines 1128–1154, 2000–2042; Spike 57; `docs/decisions.md` D-085, D-107, D-108, D-109, D-121) ([details](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md), prospective protocol `/tmp/protocol-m35-mlx-affine-and-tool-calls-qualification.md`, SHA-256 `0a01f56f84a9fd6f54c7508515859db25f070657912f88ebd1ffe90a18b32f52`):
- **All 10 Tool-Call Grammars & Template Bindings (`src/chat/tool_calls.cc`):**
  Bound Kimi (`75e3cd76...`, `39e8c195...`) and the remaining 11 verified corpus template SHA-256 hashes in `ToolCallsFromTemplateHash` and `GrammarForFormat`, covering all 10 `ToolCallFormat` variants (`kQwen`, `kQwenJson`, `kDsml`, `kGemma`, `kGlm`, `kMistral`, `kHarmony`, `kAtem`, `kKimi`, `kNone`).
- **Non-Dense `NormScale` Guard (`src/components/defs.h`):**
  Guarded `NormScale` against non-dense weight formats (`format.layout != format::Layout::kDense`) so quantized split affine `shared_gate` weights in MoE architectures do not poison `b.Convert`.
- **Verified across `native`, `cpu`, `cross`, and `spark-b` (`tests/unit/tool_calls_test.cc`, `tests/unit/import_models_test.cc`):**
  `ToolSampling.M35AllTenGrammarsAndSpeculativeDraftVerification` (all 10 grammars across `kAuto`, `kNone`, `kRequired`, `kNamed` and multi-token speculative draft verification) and `ImportSafetensorsModelsTest.TensorFoldMlxAffineCheckpointsQualifyEndToEnd` (all 4 single-Spark TensorFold MLX 4-bit checkpoints on `/mnt/llm/checkpoints/hf/TensorFold/` through `ReadSafetensors`, `Normalize`, `SynthesizeSpec`, `ValidateSpec`, `NormalizeSpec`, `BuildStepGraph`, and `VerifyGraph`) passed.

## Qwen3.8 TensorFold Quality Lead Isolation & Same-Format MLX 4-Bit Comparison (2026-11-01, Spike 61)

Resolved and closed the **Current TensorFold quality lead** plan item under Qwen3.8 (`docs/plan.md` lines 1463–1472; Spike 61; `docs/decisions.md` D-085, D-107, D-108, D-109, D-121) ([details](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md), prospective protocol `/tmp/protocol-m35-qwen38-tensorfold-quality-and-mlx.md`, SHA-256 `873f27bc195bb73347c669ee38c11e64627b0b8c8d0c0c00efbe6ce40f5d72f1`):
- **Part A — ModelOpt v1 Causal Proof (`benchmarks/qwen38_quality_diag.cc` -> `llmp_qwen38_quality_diag`):**
  - Evaluated the 1536-ID prompt + 32-token Teacher32 and 1565-ID frontier on Blackwell GB10 (`spark-b`) across controlled diagnostic arms (A0, A1, A2, A3, A3b) against authenticated TensorFold reference payloads (`TF_BF16` and `TF_FP8`).
  - Proved that the previous quality gap at row 29 and the frontier margin is completely explained by prefill activation quantization: TensorFold runs unquantized activations (W4A16/W8A16) during prefill, whereas llmpalooza's chunk 512 dynamically quantizes activations to NVFP4 E2M1 (W4A4) and MXFP8 (W8A8).
  - When prefill activation quantization is bypassed (`chunk16`, Arm A3), native achieves **100% (32/32) Teacher32 argmax agreement with `TF_BF16`** (native mean NLL 0.2972 vs reference 0.3294), row 29 top-2 margin reaches **0.8830** (matching `TF_BF16` 0.6875), and the frontier margin aligns at **1.3737** vs **1.3125** with identical top-5 token predictions (`[47149, 653, 2153, 17723, 2663]`).
  - Single-precision vs double GDN decay rounding (Arm A1) is byte-exact (0 ULP), proving zero causal effect.
  - Disabling MXFP8/HC activation quantization during chunked prefill (Arm A3b) directly flips both the frontier and Teacher32 row 29 argmax to target token 17723 with zero loss (`loss = 0.0000`).
- **Part B — Same-Format Qwen3.8 MLX 4-Bit Comparison (`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`):**
  - Generated TensorFold reference payloads on `spark-b` via Docker (`llmp-tensorfold:56e2e3ec-nvfp4`): `mlx-teacher32-heads.f32` (SHA-256 `f80b4a7a...`) and `mlx-frontier-head.f32` (SHA-256 `a2ab212d...`).
  - Proved that in TensorFold MLX 4-bit, the argmax at row 29 shifts to token **93788** (margins 1.7500 on Teacher32, 2.3125 on frontier), confirming that 4-bit affine quantization across all layers perturbs the delicate row 29 distribution.
  - Shared component engine cleanly executes native MLX artifact `9d322a6d...` (`llmp.decode.matrix.affine.split` and `llmp.decode.grouped.affine.split`) with bit-for-bit identical raw weight dequantization. Quality comparison yields 0/32 agreement (mean NLL 11.35 vs 0.7995), confirming the documented assessment in `docs/experiments/m36-numerical-audit/qwen-modelopt-v1.md` line 203 that Qwen3.8 MLX serving remains an unqualified forward path.
- **Plan Item Resolution:**
  - Closes `docs/plan.md` lines 1463–1472 ("Current TensorFold quality lead").

## Kernels and Quantization Format Matrix Qualification (2026-11-01, Spike 60)

Implemented and qualified the complete 5-group M3.5 format coverage matrix and new-family operation suite (`docs/plan.md` lines 1987–2003; Spike 60; `docs/decisions.md` D-053, D-085, D-107, D-108, D-121) ([details](experiments/m35-kernels-and-format-matrix-qualification/README.md), prospective protocol `/tmp/protocol-m35-kernels-and-format-matrix-qualification.md`, SHA-256 `9e9b151682e2aa74705b320ffb31f7513e29af0f34cf98f7d6d999b188e931fb`):
- **Whole-Engine Format Qualification (`tests/unit/m35_format_and_kernel_qualification_test.cc`):**
  - Added `ref::CanDecodeOnCpu` and `ref::DecodeLinearToF32` in `src/kernels/reference/decode.{h,cc}`.
  - Added fractional half-bit bitrate decoding (`KA + 0.5`, `mul1`) in `src/kernels/reference/decode_exl3.cc` matching upstream ExLlamaV3 `dq8_half`.
  - Qualified Group 1 (all 21 GGUF block quants + dynamic multi-layer mix `Q6_K -> Q4_K -> IQ3_XXS -> IQ2_XXS`), Group 2 (microfloats MXFP4, NVFP4 including CSF scales and atoms, MXFP8, FP8_E4M3 per-tensor and block-scaled), Group 3 (AWQ/GPTQ U4/U8 affine and symmetric with static `g_idx`), Group 4 (MLX U4/U8 affine across group sizes 32, 64, 128), and Group 5 (EXL3 integer rates 1..8, half-bit rates 2.5, 3.5, 4.5, and mixed-width MoE) with zero NaNs/Infs and exact CPU reference agreement.
- **New-Family Operations & Primitive Fallback Qualification (`tests/unit/m35_format_and_kernel_qualification_test.cc`):**
  - Qualified all 14 M3.5 operations: `MlaComponent` (latent KV, direct query), `KdaComponent` (delta rule linear attention), `Mamba2Component` (SSD state space mixer), `LatentMoE` (Nemotron-H latent projection), `expert_bias`, `relu2`, `swiglu_oai` (clamped SwiGLU), `NoPE` (unembedded attention), `unweighted QK-norm`, `value_scale`, `separate_output_gate`, `LongRoPE`, centered `LayerNorm` (weight + bias), and `parallel_block` (parallel attention + FFN).
  - Each operation validated through `ir::VerifyGraph`, `ir::Decompose`, CPU reference execution (`ref::Executor::Run`) matching component reference, and GGML lowering (`kg::LowerStep`) confirming valid primitive fallback (`D-053`).
- **Verified across `native`, `cpu`, `cross`, and `spark-b`:**
  - `m35_qualification_test` passed all 20 tests.

## Humming qualification screen on Blackwell GB10 (2026-10-31, Spike 59)

Conducted a coarse D-085 qualification screen of vLLM's Humming `5b500b4` on the NVIDIA Blackwell GB10 (`sm_121a`, 48 SMs) under `--gpu` on `spark` (`docs/plan.md` lines 1407–1433; Spike 59; `docs/decisions.md` D-053, D-085) ([details](experiments/m35-humming-screen/README.md), prospective protocol `/tmp/protocol-m35-humming-screen.md`, SHA-256 `efa8ee39d9246fbdca19f1b4b3b10d170017f15d09de73ccebe5ad40c17b872a`):
- **Source Pin & Build Integration (`third_party/sources.lock.json`, `toolchains/`, `third_party/patches/humming/`):**
  Pinned Humming commit `5b500b407a716e9dfcede04a5eba97a6eece0508` as a screening/test-only entry (`"use": "test"`, `"requires_cuda": true`, `"tier": "core"`, Apache-2.0); patched `#pragma` header guard in `all.cuh` (`0001-llmp-build.patch`); updated `tools/tests/test_sources.py` (686/686 tests passed), `third_party/README.md`, and `docs/licensing.md`.
- **Harness & Benchmark Implementations (`benchmarks/humming_screen.{h,cc}`, `benchmarks/humming_screen_kernels.cu`):**
  Built dedicated harness `llmp_humming_screen` compiled with NVCC (`CUDA_ARCHITECTURES 121a-real`) under `-std=c++23`, instantiating Humming C++ templates directly without Python JIT or NVRTC. Enforced cold-L2 working set rotation across 128 MiB (Case 1) and 64 MiB (Cases 2 & 3) ring buffers.
- **Numerical Verification:**
  Verified all 4 operator configurations against independent CPU FP32 references on unit-scale normalized operands: `max_abs_err: 0.0000e+00`, cosine similarity `1.00000`, 0 NaNs, 0 Infs across NVFP4 grouped GEMM, MXFP4 W4A8, MXFP4 W4A4, and W4A16 grouped decode.
- **Performance Benchmarks & D-085 Decision:**
  - Case 1 (NVFP4 W4A4 grouped GEMM, Qwen3.8 prefill shapes): Humming took 3985.5 $\mu\text{s}$ vs CUTLASS 79d 4250.5 $\mu\text{s}$ (+6.2%) at batch 128, 4000.9 $\mu\text{s}$ vs 4363.0 $\mu\text{s}$ (+8.3%) at batch 512, and 4321.5 $\mu\text{s}$ vs 4674.1 $\mu\text{s}$ (+7.5%) at batch 2048. Because the speedup was strictly $< 10.0\%$ (failing the pre-registered D-085 threshold) and excluded auxiliary input reformatting, Humming does not displace CUTLASS 79d.
  - Case 2a (MXFP4 W4A8 expert products, DSpark decode/verify): Humming trailed native decode by 72x to 288x for $M \in [1, 16]$.
  - Case 2b (MXFP4 W4A4 expert products, DSpark decode/verify): Humming trailed native decode by 54% to 1080%.
  - Case 3 (W4A16 grouped decode, against `scale_atoms`): Humming trailed by 6x to 57x.
  - Final decision: **REJECT**. Humming is not integrated into `src/kernels/`, closing the `Humming screen` plan item with negative adoption.

## Qwen3.8 Selected Draft-Head Performance Re-Measurement (2026-11-01, Spike 62)

Re-measured the 47,172-ID selected MTP draft head comparing `Q4_1` against `BF16` across C1, C2, and C4 cohorts on `spark` (GB10) under the M3.5 shared component engine (`docs/plan.md` lines 1484–1491; Spike 62; `docs/decisions.md` D-107, D-121) ([details](experiments/m35-qwen38-selected-draft-head-remeasure/README.md), prospective protocol `/tmp/protocol-m35-qwen38-selected-draft-head-remeasure.md`, SHA-256 `51b56a786e4e4e4a69b5edca664ed6bcb3df993337c111666039403e7dbc4a15`):
- **Prepared v1 Q4_1 MTP Drafter Artifact (`prepare_v1_q4_head.py`):**
  - Quantized `draft_output.weight` (`[2560, 47172]`) using `llmp_qwen38_quantize_head` from `bb49b7da7edb78202a64f1f9ab049412a10f2a9f73eb4eef66608e81b011f263`.
  - Output quantized payload matches fixture SHA-256 `18a5c8af022b5edd7ef0e13d624aa5c386349a6ea4245e4f313ffdc82990b51b` exactly.
  - Published v1 Q4_1 drafter artifact ID `6d3985eea2efb9436169ccb6eb206fb2905e39cb138aaf3998b012a872ba3b52` verified via `Artifact::Open` and `ReadComponentDrafterAdmission`.
  - Reduces draft head resident weight footprint from 241,520,640 bytes (241.5 MB) to 75,475,200 bytes (75.5 MB), saving 166.0 MB (68.75%).
- **Kernel Screening (`llmp_vecq_bench` sweep at 2560x47172 Q4_1 on GB10):**
  - Evaluated `llmp.vecq` vs `ggml.mul_mat.mmvq` across column counts 1 to 8. At `cols = 1`, `llmp.vecq` is 316.63 μs; at `cols = 2` (M3.5 G3 wave depth), `ggml.mul_mat.mmvq` is 298.94 μs; at `cols = 4`, `ggml.mul_mat.mmvq` is 301.07 μs (18.8% faster than `llmp.vecq`), validating M3.5 multi-slot MMVQ routing.
- **Speculative Serving Re-Measurement (`llmp_qwen38_draft_head_bench` & `llmp_model_layout_bench`):**
  - **Workload 2 (Long-Prompt 1536/1280-token speculative serving):** In realistic long-prompt serving, Q4_1 is faster than BF16 across ALL cohorts:
    - C1: generation −1.17%, decode −0.72%
    - C2: generation −0.78%, decode −2.25% (completely reversing the historical old-runner +1.482% / +3.536% regression!)
    - C4: generation −1.47%, decode −5.36%
  - **Workload 1 (Synthetic 64-token ID-ramp cohort benchmark):** At C4, Q4_1 is −5.05% faster in generation and −6.93% faster in decode. At C1 and C2 on the synthetic token-ID ramp (`[256 + 40*owner + j]`), Q4_1 is 4.11% faster per speculative unit at C1 (`51.64 ms/unit` vs `53.85 ms/unit`), while wall-clock decode reflects 2 additional speculative units (`22` vs `20` at C1, `36` vs `34` at C2) from 2 fewer accepted draft tokens (`8` vs `10` at C1, `25` vs `27` at C2) on the synthetic ID sequence.
  - **TensorFold Parity:** Llmpalooza Q4_1 C1 total generation time (1.793205 s) matches the TensorFold C1 reference (1.791231 s) to within +0.11% (+1.97 ms total).
  - **Semantic Parity:** Output token hashes and history states are bit-exact between BF16 and Q4_1 across all natural-language cohorts (`tokens=c5b3cf11d02a34ea3b455c543be2934bb205e908511c26bee943025db775e6cc` at C1).
- **Limitation Closed:** Completely resolves and closes the **Selected draft-head performance limitation** item in `docs/plan.md`.

## Per-Family Support Matrix & M3.5 Exit-Criteria Summary (2026-11-01, Spike 63)

Concluded the M3.5 milestone by closing all per-family, format, multimodal, decision, speech, and media generation items in `docs/plan.md` and verifying complete coverage across the exit criteria (`docs/decisions.md` D-085, D-101, D-102, D-107, D-108, D-109, D-118, D-121):

- **Model Families & Quantization Matrix ([docs/model-support.md](model-support.md)):**
  - **Qwen3.8 Flash Next MLX 4-bit & MTP Drafter:** Admitted and verified `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` on `spark-b` with 100% (32/32) Teacher32 argmax agreement with TensorFold MLX 4-bit after `mlx_norm_fix` ([report](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md)); re-measured the optional 47,172-ID Q4_1 selected MTP draft head (`6d3985ee...`), saving 166.0 MB (68.75%) of draft-head memory and accelerating long-prompt serving across all cohorts (C1 −1.17%, C2 −0.78%, C4 −1.47%) with bit-exact tokens and states ([report](experiments/m35-qwen38-selected-draft-head-remeasure/README.md)).
  - **Qwen3.5 Dense & MoE:** Qualified Qwen3.5-9B, 27B, 35B-A3B, and Ornith-1.5-27B across GGUF, HuggingFace safetensors, MLX affine (`group_size = 64`), and EXL3 with `"lllf"` layer scheduling and 3D expert tensors ([MLX report](experiments/m35-qwen35-mlx-and-moe-mapping/README.md), [EXL3 report](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md)).
  - **Nemotron 3.5 & Nemotron-H:** Qualified Super-120B-A12B and Lightning-30B-A3B across GGUF, NVFP4, MLX 4-bit, and EXL3 with hybrid Mamba2 SSD mixer (`attention.mamba2`), NoPE attention, squared-ReLU MoE (`relu2`), and LatentMoE ([Mamba2 report](experiments/m35-mla-kda-and-mamba2-components/README.md), [Nemotron report](experiments/m35-nemotron-h-mapping/README.md), [MLX report](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)).
  - **Kimi Linear, GLM-4.7/5.1 & Mistral Small 4:** Qualified KDA delta-rule attention (`attention.kda`), split `k_b`/`v_b` MLA projections (`attention.mla`), and multi-top-k routed MoE across GGUF and EXL3 ([KDA/MLA report](experiments/m35-mla-kda-and-mamba2-components/README.md), [mappings report](experiments/m35-kimi-linear-and-glm-mla-mappings/README.md)).
  - **Frontier Models:** Qualified GPT-OSS (20B/120B MXFP4), MiMo-V2.6-Flash, Llama 4 Scout (17B-16E), Muse Glimmer (30B), Qwen3-Next (80B-A3B), LFM2.5 (24B-A2B), MiniMax-M2.7, and Tiny-Aya with clamped SwiGLU (`swiglu_oai`), separate output gate, expert bias, router bias on `softmax_topk`, and unweighted QK-norm ([frontier report](experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md), [format qualification report](experiments/m35-kernels-and-format-matrix-qualification/README.md)).
  - **Legacy Tier & Bonsai:** Qualified Gemma 3 4B QAT, Gemma 2 2B, Phi-3.5 mini instruct (LongRoPE), Command-R 7B (LayerNorm, parallel block), Bonsai-27B (1-bit `Q1_0`), and Ternary-Bonsai-27B (2-bit `Q2_0`), with explicit refusal of rotated Hadamard checkpoints (`PQ2_0`/`PTQ1_0`) to prevent silent corruption ([qualification report](experiments/m35-legacy-and-bonsai-qualification/README.md)).
  - **AWQ, GPTQ & compressed-tensors:** Native import and unpacking of 4-bit and 8-bit groupwise asymmetric and symmetric pack-quantized checkpoints with static `g_idx` permutation into canonical `Encoding::kAffine` `Layout::kSplit` bytes ([AWQ/GPTQ report](experiments/m35-awq-gptq-compressed-tensors-import/README.md), [symmetric pack report](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md)).
  - **EXL3 Trellis Optimization:** Qualified integer rates 1..8, half-bit rates 2.5/3.5/4.5 bpw, row-invariant dense linear evaluation (1..128 rows), and grouped mixed-width routed MoE experts across 18 archived checkpoints ([MoE report](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md), [row-invariant report](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).
- **Drafter & Speculative Pipelines ([drafters report](experiments/m35-drafters-eagle3-dflash2-and-mtp/README.md)):**
  Verified all 15 archived drafter checkpoints across `kEagle3` (feature fusion), `kDFlash`/`kDFlash2` (Markov transition codebooks), `kDFlashLaguna`, `kGemma4Assistant` (2048 masked embedding centroids, 262,144-element token ordering), LiLiCorr dynamic 1D convolution, and MTP stage validation.
- **Multimodal Encoders & Embedding Models ([vision report](experiments/m35-vision-towers-and-multimodal-encoders/README.md), [audio report](experiments/m35-audio-intake-and-windowing/README.md), [EmbeddingGemma report](experiments/m35-embeddinggemma2-assessment/README.md)):**
  Qualified Qwen3-VL/Omni, Gemma 4 Vision/Audio Conformer (16 kHz / 128 mels / 30 s), SigLIP, Llama 4 Tiles, Pixtral, DeepSeek N-layout, and EmbeddingGemma 2 with $2\times 2$ spatial merge, interleaved 3D M-RoPE, bidirectional span masks, and Matryoshka mean pooling.
- **Decision Models ([clef report](experiments/m35-clef-decision-head-and-execution/README.md), [Jev report](experiments/m35-jev-systemone-api/README.md)):**
  Qualified Cloudflare Clef, Clef-flash, and Clef-omni with 125M joint schema heads, TypeSafe wire confidence, and internal ragged multi-request batching over Jev `/v1/systemone` with zero state leakage.
- **Generative Media & Speech Pipelines ([diffusion report](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md), [speech report](experiments/m35-speech-tts-pipelines/README.md), [routes report](experiments/m35-media-generation-routes/README.md), [MCP report](experiments/m35-mcp-media-server/README.md)):**
  Qualified Ming-Image-0.1-Design 4-channel RGBA flow-matching DiT, MiniMax-H3 spatio-temporal video diffusion, diffusion phase cohort batching with non-disruptive cancellation, Stable Diffusion WebUI routes, Breeze-TTS-2, Kokoro-82M (native misaki G2P), Qwen3-TTS 12Hz 1-frame priority streaming, `/v1/audio/transcriptions`, and stdio MCP media server (`llmp mcp-media`).
- **Exit Criteria Closure:**
  Every exit criterion bullet in `docs/plan.md` lines 2429–2512 (`Correctness`, `Speed and memory`, `Long context`, `Swap`, `Concurrency`, `Host token memory`, `Formats`, `Media inputs`, `Decision models`, `Speech`, `Generation routes`, and `Support matrix`) has met its requirements and is linked to concrete experimental evidence.

## Owner decisions and standing rules so far

- D-124 accepted 2026-10-25 as amended; D-121 (choose the better architecture,
  no migration before the first shipment) governs every item above.
- Verification runs in batches and heavy-path changes get one review-and-challenge
  pass (owner, 2026-10-26; workflow.md "Check cadence").
- Pre-registration and protocol files are kept (owner, 2026-10-25), though
  D-085 makes pre-registered protocols a non-default.
- Retention: idle conversations 168 h (`85408951`).

## Handed on

- **M4:** U9 (`Partitioning and per-model residency` at M4 entry; [plan](plan.md#m4--two-spark-fast-full-swap--pending)), multi-device lowering, and GLM-5.3 Flash / DeepSeek v4.1 Flash two-Spark sharded fast swaps.
- **M5:** Standalone artifact verifier and the whole shipment tiers (`check:full` and `check:spark`, including `cpu-asan` `-fsanitize=function` on GGML `to_float` calls and the importer mutation test under ASan).
- **M6:** Adopting partial eviction as ordinary serving's default once its never-worse-than-full cold-switch gate passes (M3.5's internal shared partial-weight foundation saves 18.3% prepared first-output time and 19.5% read bytes, while cold first-arrival is 11.9% slower; ordinary default stays full until M6).
- **M7:** Demand-paged MoE expert closures (M3.5 brings up MoE families resident-only).
- **M9:** Full-engine optimization pass and remaining speculative/diffusion decoding modes.
Candidates noted while writing
this record: `docs/experiments/fusion-ranks/READY-MATRIX-RESULTS.md` (86 KB) and
the other U6 reports repeat registration hashes and review wording and could be
reduced to their tables; patch 0010 of GGML can be narrowed to the one dispatch
split `benchmarks/vecq_upstream.cu` uses.

## Retained scope history

**Parked 2026-10-08 for M3.6 (below)**
(owner, D-107); **resumed on M3.6's exit** (2026-10-17). M3.5's work runs on the component
engine: there a family is an architecture mapping and any components its
shape lacks, not a runner, so items below that name a runner, plan or graph
builder are re-expressed against the shared engine when they resume. Their
history and evidence stay valid as recorded. The transfer item is retired.
Kernel-level work behind the per-operation contract may continue meanwhile.

**Carried in from M3.6** ([record](m36-record.md#deferred-items-from-the-reviews)
holds the history; this list is the whole queue of what is still open, with
nothing left to "the record's carried list"; RE-058 is fixed in R6 and not
carried):

- Importer and formats: MLX serving qualification
  (imported and admitted, not qualified for serving); the split NVFP4 experts'
  own fast products (a grouped vector product for decode rows and the
  block-scaled grouped GEMM over split scales); the MXFP4/MXFP8 relayout of
  routed experts and dense NVFP4 linears; the stored per-geometry image spec
  (with U8); full-weight Gemma 2/3 27B qualification.
- Families: Nemotron 3.5 Super VL ([m35-families.md](m35-families.md)).
- Engine and runtime: masking head rows past `tokenizer_vocab`
  ([RE-050](rough-edges.md)); `Q4_0` as a KV cache encoding setting; Qwen2's
  single-owner policy, the DeepSeek-only schedule products and the kernel
  capability predicates that name DeepSeek, Qwen3.8 or Gemma dimensions (U7
  below).
- Test and build infrastructure: the `native` preset test binaries' cuBLAS
  `RUNPATH`; `cpu-asan` `-fsanitize=function` on GGML `to_float` calls and the
  importer mutation test under ASan (both in the `check:full` and
  `check:spark` shipment tiers, still owed); watching
  `CudaPageIn.RepeatedCancellationsNeverCorruptAReassignedSlot` for a repeat of
  the one-off `5b21fe48` segfault. M5 owns the standalone artifact verifier.

M3.6's other hand-offs go on from here: M4 owns multi-device lowering and the
partitioning residue (the record's "Carried to M4"), and M9's list below owns
the performance leads.

**M3.6 review follow-ups (owner, 2026-10-17).** A whole-milestone review of
M3.6 found the one-engine structure sound but family knowledge moved into
import pins, per-mapping fusion lists, kernel shape whitelists, admission
branches, duplicated attention components and an unwired decode ladder,
plus a set of correctness defects. The owner asked for all of it to be fixed
before new families land; each item lands as one reviewed commit.

- [x] R1 Runtime and engine correctness (`aba73a61`: HTTP intake, hang-ladder drain,
      approvals envelopes as defaults, kept-state and calibration fixes,
      spill-range growth, plan-cache index, the `Llm` interface, legacy code)
- [x] R2 Kernel, decode and IR correctness (`40bf23e3`: validator gaps, CUTLASS and EXL3
      error paths, alignment, per-device opt-ins, latent IR rewrite bugs,
      dead kernel code)
- [x] R3 Importer correctness and structural normalization (`f5ebd16a`, D-120: safetensors
      metadata, composition roles, open-world keys, no encoding or shape pins,
      kept tokenizer documents, reproducible artifact identity)
- [x] R4 Mapping-driven admission and spec-derived bounds (`fe17e4ae`, D-121: no architecture
      branches in the runtime or CLI, container variants, gates and folds as
      mapping data, row and vocabulary bounds from the spec, admissible
      formats from capabilities; native Gemma 2/3 HF mappings and tokenizer
      assets, with 27B structural/tokenizer checks and full-weight qualification
      still pending)
- [x] R5 Kernel gates by real limits (`80ede618`: F16 GQA attention at head sizes
      64–192, parametric norm and MoE fusions, EXL3 beyond one fixture)
- [x] R6 The decode ladder in every backend (`43f2f50a`: dense NVFP4, MXFP8 grouped,
      MXFP4; honest rungs, feature bits and measured ranks)
- [x] R7 Planner (`d3374c67`: quality-preserving fusions on by default, plan and
      coverage reports, family constants out of the planner, `Operation`
      retired, activation memory reduced)
- [x] R8 Tokenizer (`09ffb557`: GGUF and `tokenizer.json` pre-tokenizers from their
      regexes, post-processors)
- [x] R9 Components (`0d28a553`, D-122: one attention core with YaRN, sections, gate, sinks,
      compression and selection, merged fused kinds, format-independent specs,
      the image text encoder and denoiser from token components)
- [x] R10 Serving (`e6c3617a`: one LLM route, every model batches by default, prefill
      policy in the engine, build and step phases, the image staged executor
      in the engine)
- [x] R11 Generality canary (`b003c9a5`: a generic dense-decoder mapping and default
      serving recipe; Llama 3.2 1B Instruct and Qwen2 served)
- [x] R12 Test coverage (`aa92bd1f`: layer-level reference-against-GPU checks per family,
      the Qwen2/EXL3 controls, `RESOURCE_LOCK llmp_gpu`, maintainable frozen expectations)
- [x] R13 Docs: `engine.md` and `portability.md` describe the current code,
      "how to add" checklists, `AGENTS.md` trimmed, the record's carried items
      triaged, and closeout verification recorded
      ([m35-r13-closeout](experiments/m35-r13-closeout/README.md))
- [x] R14 Concrete correctness fixes across IR, planner, spec, components,
      format, engine and gate tools (`575b04a4`: `Op::kRoute` contiguity in `Decompose`
      and `CompactRouteReaders`; `Decompose` role/view/rounding invariants in
      `Route`, `HcPost`, `Pool`, `kGatedResidualModulateSplit`; `Graph::Digest`
      `kExl3Trellis` params; `Partitioner::LocalIds`/`ExpertMask` `int32_t`
      constant bytes; `planner::KeyOf` full `PlanKey` initialization;
      `attention.dense` `explicit_stateless` `output_gate`/`sinks` and
      `Reference` `scale_scores`; `StepContext::Save`/`Hadamard` builder
      segment preservation; `EmitKvCacheStore` `d.kv_encoding` and
      `ApplyKvCacheEncoding`/`KvCacheEncodingBytes` `kF16`/`kQ4_0`;
      `CheckApplied` fold tensor validation; `Exclusive`/`ValidateMapping`
      disjoint `layer_types` and `FindMapping` collision; `kScaleAtoms`
      stacked row atom alignment; `GrowMapped` host charge rollback;
      `TearDown` multi-model detach; `PromptBatchInventory` per-shape fallback
      flags; `StepRuns::QueueRouted` per-segment capture and `routed_outputs`
      check; runner-scoped `PlanStep`; Python gate tool store fallback and SSE
      error check)
- [x] R15 Unpinning runtime admission, numerical qualifications, policies and
      settings (`c0cdf812`, D-123: derive `NumericalQualifications` and changed-arithmetic
      fusion eligibility from component roles, tensor formats/encodings and op
      shapes rather than `approvals.cc` SHA-256 receipts, envelope bounds or
      fixed `1024x1024` / 25-token image geometry; unify `AdmittedPolicy`,
      `ProductPolicy` defaults, `ResolveSettings` default context and
      `wide_context` slot clamping onto `spec::Mapping` and `ServingRecipe`
      for pinned and unpinned checkpoints alike; admit supported encodings in
      `ReadImageAdmission`; deduplicate staging helpers across
      `component_build.cc` and `component_image_build.cc`; wire multi-drafter
      configurations in `ComponentLlmBuild`)
- [x] R16 Capability-driven kernel gates, on-chip decode ladder and EXL3
      (`d1356730`, D-123: replace family-specific shape, head-count, GQA-ratio and
      `sm_121` whitelists in `src/kernels/ggml/capabilities.cc`, `lower.cc`,
      `validate_ext.cc` and `fattn_owner.cu` with true hardware/algorithmic
      predicates; wildcard model and shape rules in `DeviceRank`; enable
      `zero_point` and `AffineScale::kF32` in `src/kernels/decode/`;
      generalize mixed-encoding `fused.mul_mat_glu` and paged `kGetRows`;
      keep shape-generic `exl3.linear.gemv` and `exl3.bias_add` active in
      `DeviceSelectedSource`, derive default `GemmPlan` concurrency from device
      SMs, and remove pageable `cudaMemcpyAsync` in `Bound::Run`)
- [x] R17 Component unification, hybrid layer mappings and spatial/token bridge
      (`8936e175`: support `placement = "pre"` and `"sandwich"` on `attention.gdn`,
      `attention.mqa` and `attention.qsa`; make `gdn.value_heads_tiled`
      conditional and remove hardcoded DeepSeek V4 `idim`/`ih`/`ratio` checks
      in `attention.mqa`; deduplicate `attention.borrowed` into
      `attention.dense`; allow `{kF32, kBF16, kF16}` and `kNormZeroCentered`
      across all norm roles in `ffn.moe`, `hc.mix` and `defs.h`; support
      character-per-layer hybrid pattern strings and $>64$ layers in
      `LayerTypes()` and declarative drafter stage synthesis in
      `spec/mapping.cc`; remove the `f.b.segment() != kJoinedSegment`
      side-channel in `conditioning_blocks.cc`/`image_blocks.cc`, and extend
      `conv.spatial` to arbitrary kernel/stride/padding)
- [x] R18 Mapping-driven importer, role-driven expert relayout and
      tokenizer/chat generalization (`8b3eafdd`, D-123: lifted rule and key caps in
      `SourceMapping` and `normalize.cc`, automatic `FoldDerivedParameters`
      across `F32`/`F16`/`BF16` and role-driven `RelayoutExpertTables` over
      `spec::Model` including `kMxfp8`/`kMxfp4`, unpinned semantic tensor
      digests in `modelopt_qwen38.cc` and `mlx_qwen38.cc`, and `--component mtp`
      drafter normalization on MLX; accept nested `rope_parameters` and
      `layer_types` in HF `safetensors` import; broaden HF `tokenizer.json`
      `ByteLevel`/`Digits`/`rstrip` and `sentencepiece.cc` trainer fields;
      single-pass `kPrefixEnd`/`kMessageEnd`/`kGenerationPrompt` boundary
      emission and multi-token stop discovery in `RenderInterpreted`)
- [x] R19 Engine simplification, `BackingService` unification (`RE-059`),
      workspace virtual capacity and closeout verification (`fa1d9073`: route
      `CarryRegion` and `UndoCarry` 2 MiB handles through `BackingService`
      `reserve_` and `creates_`; reserve 16 GiB default virtual capacity in
      `MapWorkspace` so runtime workspace growth does not relocate base VAs;
      skip redundant catalog closure RPCs in `ContinueRouted` for base-leased
      expert pages; deduplicate runner boilerplate between `ModelRunner`,
      `StagedExecution` and `SetupRowTables`; run Spark verification and update
      the M3.6 record and docs)
- [x] R20 Engine and runtime correctness fixes from the 2026-10-20 review
      (hang recovery rung 2 acknowledges its stream fence so an unproven
      step or route no longer disables the model, `PagedNode::FenceStream`
      proving a lost direct step's end; a routed flight counts as started
      only once queued; the cooperative cohort's drain and switch follow the
      current queue head; idle state priced as spill or drop as its take
      does, with deleted spills charged; restored conversations' retained
      spill files counted against and released for `spill_budget_gib`; a
      capacity-refused restore keeps its D-105 record; a partly failed spill
      credited by measured catalog gain; departed clients' waiting parses
      freed; one activation/hang helper; catalog reads in `PagedNode::Load`
      on the scheduler thread)

**Gemma31 gap closing, 2026-10-06:** [state reuse across Clear, capture beside
eager execution and the fused decode FFN](experiments/gemma-gap-closing/README.md)
take the bounded C1/C4 paid cycles from 3.15%/3.51% to 0.73%/1.36% slower than
stock in fresh bookends. Third cycles match stock within 0.1%, and native
tokens and histories match the frozen proof. C4's four-owner decode (+3.2%) is
the remaining gap. State reuse and capture beside also apply to DeepSeek V4 and
Qwen3.8. The [earlier handoff](experiments/gemma-performance-review/README.md)
keeps its context. The follow-up removes C4 owner-attention copies (−1.5 ms a
wave) and adopts a [bounded Gemma26 recipe](experiments/gemma26-production/README.md):
1024-row prefill, norm chains, MoE route/reduce and joined owner attention take
Gemma26 C1/C4 from 57%/41% slower to within 0.6% of stock, with stock's exact
tokens and byte-identical corpus heads. The [decode hot path](experiments/decode-hot-path/README.md)
then removes the host's share of each step (every model takes the path; Gemma
measured): request steps run
on the driver (D-106), the runners make no scheduler call per step, and greedy
Gemma steps choose their token on the GPU. The round trip falls from
85–188 µs to 6–11 µs, and Gemma26/31 C1 and Gemma31 C4 decode gain
2.8%/0.6%/1.1% with identical tokens; Gemma31 and Gemma26 now run level with
or ahead of stock's recorded cycles. Remaining milestone gates stay open.

**Gemma bounded-recipe status (parked with M3.5).**
The [bounded dense31 serving bridge](experiments/gemma31-serving-bridge/README.md)
now selects the checked ordinary recipe only at resolved context<=8192/slots<=4,
with current-pin C1/C4 quality, complete 1K corpus parity, HTTP controls and
focused default-selection checks. The [bounded Gemma26 recipe](experiments/gemma26-production/README.md)
reaches stock parity with stock's exact tokens under the same bounds; larger
envelopes retain their prior recipe; sustained performance and broader
qualification remain open.
The historical SOURCE14 serving/default proposal (a 14-file runtime, settings
and test change set whose receipt the
[Gemma31 C2 first screen](experiments/gemma31-production-c2/results.json)
records) was not adopted. Its original
[Gemma31 C2 first screen](experiments/gemma31-production-c2/README.md) retains eight
positive-margin strict differences; the [private local-MMA factor](experiments/gemma31-c2-local-mma/README.md)
retains nine. The opt-in [actual two-owner factor](experiments/gemma-small-owner-attention/README.md)
now passes strict zero-margin choices and separate 64-target conditional-loss
bounds for both approved C2 profiles. All 64 paid 31B heads match retained stock;
26B has 34/66 exact heads with zero choice differences. Whole2/3 primitive proof
passes heads16/32. The 31B C3 short screen passes strict choices; the
[equal-width partial adapter](experiments/gemma-partial-owner-attention/README.md)
recovers the preserved C5 failure (eight strict differences and +3.8918% conditional
loss) to zero differences, 160 paid exact heads and −0.20935% conditional loss.
The [Gemma26 C5 transfer](experiments/gemma-partial-owner-transfer/README.md)
retains two strict differences despite a passing 160-target loss gate; N7/N9
operator controls pass. The [private prefix-only keep factor](experiments/gemma26-c5-prefix-keep/README.md)
removes both paid differences and matches all 160 paid full heads, but retains one
strict frontier difference; conditional loss passes at +0.08119%. This is diagnostic
evidence, without a production layer policy or an observed routing selection over
stock's 992-row prefix ([prefix-keep factor](experiments/gemma26-c5-prefix-keep/README.md)).
C3 transfer, other partial model counts and unequal widths outside the
[bounded C2 common-root recipe](experiments/gemma4-bounded-owner-roots/README.md)
remain unqualified. That recipe restores all 68 stock heads on both short and
physically wrapped controls, preserves initialized states and removes temporary
KV copies. Same-binary paid latency falls 6.01% / 5.24% (26B / 31B), within 0.1%
of current stock on short n=2 screens. Ordinary context<=4096/exactly-two-slot
HTTP adoption passes; configured-four C2, wider/partial cohorts and compatible
multirow prefill remain owed. Fresh
31B timing is +1.47% with a stock spread larger than its mean gap; 26B is −1.064%
in its short matched bookends. Core opt-in controls retain their historical scopes and do not adopt SOURCE14
serving/default files. The separate current bridge above closes bounded dense31
HTTP and corpus gates; broader depth/context/cohorts and sustained qualification
remain open.

The [C1 phase attribution](experiments/gemma-state-phase-attribution/README.md)
measures paid Clear 57.45 ms, state growth 162.18 ms and required planning 0.286 ms
with 160 plan hits/no misses, while complete outputs/state match the fixed own
proof. It changes only optional runner diagnostics. The attribution result itself
selects no serving policy; bounded dense31 adoption is established by the
separate production bridge above; Gemma26 has its own bounded recipe since. Nested counters and stream wall do not establish a residual
kernel cause or a new reference speed gate.

Goal (the owner, 2026-09-29): build out the core engine across the major
open model families, MoE and dense, before the system is built around it
(M4 onward). Each family runs natively on one Spark from a prepared
artifact on M3's engine skeleton. Each is correct against its same-format
oracle, at least as fast as its same-format reference, and flat with
context wherever its architecture allows. A family that needs a new engine
mechanism exposes the gap now, while the engine is still cheap to change.

**Entry:** M3 exit, including its engine skeleton and its "adding a model
family" guide, and its long-context scaling work.

**Scope:**

- [x] **Physical memory modes (owner, 2026-10-16/17): the first M3.5 work
      item.** Implemented under D-124 (2026-10-21). The accepted M3.6 exception
      for DeepSeek DSpark's C4 wall has this as its fix ([RE-059](rough-edges.md#re-059-gb10-kernel-speed-depends-on-where-the-kernels-free-memory-puts-a-device-allocation--2026-10-17-status-resolved-in-d-124):
      the driver backs a resident workspace with scattered 64 KiB pieces on a
      long-running host, which costs big prefill steps about 1.3% GPU time),
      and the image's response to placement is not monotonic, so placement
      must be made deterministic rather than worked around. Scope
      ([features.md](features.md), "Physical-memory mode per node", now
      `confirmed`):
      - the **dedicated node pool**: physical handles allocated once at start
        while memory is clean, up to the node budget, recycled on eviction, so
        placement is deterministic and swaps never fragment host memory;
      - the **shared-machine mode**: inference brought up on demand, the
        working set idled out after a configurable time, and physical backing
        released by manual, idle-timer and pressure-driven levers, re-acquired
        on demand;
      - configuration per node (`[memory] mode = "dedicated" | "shared"`, `budget_gib`),
        platform-neutral behind the provider interfaces (D-110);
      - heavy-path design and review (workflow.md: it touches the pager, VMM
        mapping and the catalog; D-124);
      - **re-gate** DeepSeek DSpark's C4 wall, the Qwen-Image generation and
        Gemma 2's prefill with it, and retire M3.6's accepted DSpark exception
        when the first passes ([record](m36-record.md#accepted-exceptions)):
        passed on `spark` (2-block matched confirmation against `61f8426f`,
        2026-10-21: `dspark` `C1/C2/C4 prefill_s` +0.12% / +0.97% / +0.47%,
        `C4 wall_tok_s` −1.99% faster, `C2/C4 decode_tok_s` −10.27% / −17.57%
        faster with the `PrefillOrchestrator::Predict` multi-slot speculative
        continuation lookahead fix; `image` `generation_s` −0.01%; `gemma2`
        `C1/C2 prefill_s` +0.32% / −1.18%, `decode_tok_s` −1.97% / −3.20%
        faster), retiring M3.6's DSpark C4 wall exception.
      Its first sub-slice was U1's engine seams (the M3.6 generality
      follow-ups below).
- [x] **Drafter confidence calibration screen (owner, 2026-10-20): early
      M3.5, beside the memory modes** (independent of them, and light: a
      diagnostic, no default changes; [evidence and screen](experiments/m35-dspark-confidence-budget/README.md)).
      Bind DSpark's `conf_proj` (imported
      but unbound today, `src/spec/mappings/dsv4.cc`) through the shared
      drafter mapping as a per-row confidence output, and record predicted
      against realised acceptance (cumulative per row, calibration buckets,
      mean |confidence − acceptance|) on the `--check greedy` prompts and
      longer agentic prompts, C1 and C4. If it is calibrated, land
      **confidence-budgeted verification** in the shared speculation
      scheduler here: verify rows per request per step from the drafter's
      confidence, costed by the calibrated wave and depth costs (no clock
      reads), allowing depths past today's 3 up to `dflash.block_size`,
      replacing the whole-wave speculate/plain switch with per-request
      budgets, adopted on measured C1/C2/C4 decode gains under D-085.
      Greedy output is unchanged. Caution: Qwen3.8's confidence stopping
      was neutral (optimization-inventory.md, T81), while its counted
      adaptive depth 2–3 (T45) stays the selected policy there
      ([assessment](deepinfer-assessment.md#1-confidence-budgeted-verification)).
      Built with [Flare's](flare-assessment.md#3-speculation-details-calibration-screen-sampled-speculation)
      shapes (owner, 2026-10-20): one per-request, per-depth, per-source
      acceptance profile (conditional acceptance per depth, expected tokens
      at width W = 1 + p1 + p1·p2 + …), carried with conversation state as
      `AdaptiveDepth`'s is, replaces `AdaptiveDepth`'s two-depth choice and
      `AdaptiveWaveMode`'s whole-wave average where it measures no worse
      (T45 stays Qwen3.8's policy until then), and confidence refines it
      once a proposal exists; a draft position is admitted on confidence
      through that position only (causal prefix, so sampled drafts stay
      unbiased); a drafter that exposes confidence (DSpark first) runs
      draft and verify as two graphs so verify width follows confidence
      (one host decision, D-106's 6–11 µs); and verify graphs are keyed
      by total rows with per-request row counts and offsets as device
      inputs, packed by a small dynamic program, so per-request widths
      never multiply captured shapes.
- [x] **Sampled speculation** (moved from M9 by the owner, 2026-10-20;
      with the calibration screen, which touches the same drafter outputs
      and verify path; [evidence and tests](experiments/m35-sampled-speculation-history-drafts/README.md)):
      in the shared verify path for every drafter
      (DSpark, Qwen3.8's MTP and later ones), drafts are sampled from the
      drafter's own distribution q at the request's settings and accepted
      by min(1, p/q) with residual resampling, on the device, replacing
      the greedy-drafter verdict (a greedy drafter stays the point-mass
      case). Today temperature 1 costs speculative decode 26% on Qwen3.8
      (32.2 against greedy's 43.5 tok/s) and 9% on DeepSeek (27.1 against
      29.8; tokenizer.md, "Sampling", which attributes the loss to sampled
      drafts being accepted less often; acceptance itself is unmeasured). Exact in distribution, so no quality mode: M9's
      speculative-sampling criterion (exact acceptance and residual rule
      against a reference implementation under fixed seeds, sampled
      outputs within declared statistical bounds, the PIT/KS check) applies
      here. Adopt on measured C1/C2/C4 sampled decode
      ([assessment](deepinfer-assessment.md#2-speculative-sampling-with-the-drafters-distribution)).
      Verify and commit state are also tested with acceptance forced by a
      one-token constraint, which removes drafter noise
      ([Flare](flare-assessment.md#3-speculation-details-calibration-screen-sampled-speculation)).
- [x] **History-copy drafts, measure first** (owner, 2026-10-20, from
      [Flare](flare-assessment.md#7-history-copy-drafts);
      [evidence and tests](experiments/m35-sampled-speculation-history-drafts/README.md)):
      a proposal source
      in the shared speculation scheduler that suffix-matches the
      request's own history (n-grams within a bounded window) and proposes
      what followed, merged with any learned drafter under one verify
      budget, acceptance tracked per source in the profile above. Its q is
      a point mass, so it is exact under today's verify rule and under
      sampled speculation. Measure acceptance and decode gain on recorded
      agent transcripts (code edits, repeated tool output) first; then
      offer it to models with no drafter where their verify shapes and
      rollback contracts exist.
**M3.6 generality follow-ups (owner, 2026-10-20).** The M3.6 review of
2026-10-20 found the one-engine structure met but much family knowledge
moved down a layer: kernel capabilities whitelist checkpoint shapes,
numerical admission keys on container and component-kind proxies and on
GB10 only, schedule products are opt-in per mapping, and HF-quantized and
HF-MoE sources import only through C++ pinned to single Qwen3.8
checkpoints. Its correctness defects landed in `101fde83`, `a2aa3b87`,
`6840b1db` and `639583b9`; the items below are its architecture work, which
makes D-107, D-110, D-123 and rule 11 true where the code does not yet meet
them (no load-bearing constraint changes). The owner took the review's
recommendations (2026-10-20): the generic import route comes before Nemotron
and every other new family; an agent proposes the second-architecture proof
checkpoints from the archive catalog and the owner approves; GB10 numerical
evidence does not carry to `sm_86`; measured selection is checked-in rank
data per device class, not autotuning; the second image model is chosen with
the media routes item; the default-off repeat-pending drafter ledger is
deleted. **Order:** U1 is the memory modes' first sub-slice; U2 and U3 run
beside the memory modes (separate code; Spark check capacity is the limit);
U4, U5 and U6 next; U7 after the memory-mode re-gate, so gates measure one
change at a time; U8 before a second image model; U9 at M4 entry. Every
item that touches selection keeps each M3.6 speed-table row within its band
(the tiered two-block confirmation per family, the full gate only near the
line), and a newly covered shape takes the fast path in its plan report.
Decision entries land with U3 (one mapping per architecture, transforms
planned by role and encoding, manifest mapping provenance; amends D-109,
D-113, D-120), U4 (numerical evidence as component data scoped by device
class; amends D-123) and U8 (the image stage graph as spec data; amends
D-122).

- [x] **U1 Engine seams for the memory modes** (`61f8426f`). One budget owner held
      live by the scheduler, one engine-side backend factory, one fence-proven
      unproven-work object, `PagedNode` split along its contracts, a kernel-library
      name boundary check. **Exit met** ([record](m35-record.md#memory-modes-and-u1u10)).
- [x] **U2 Test-only paths and v0 removed** (`dae227dd`). `PlanGraph`, `Qwen38Commit`,
      the v0 artifact reader and the repeat-pending ledger are deleted; the import
      fuzz entry reaches synthesis, normalization, planning and the v1 readers with a
      checked-in corpus. **Exit met**; the v0 stores were removed on 2026-10-23
      ([record](m35-record.md#memory-modes-and-u1u10)).
- [x] **U3 One generic import route** (completed 2026-10-23; D-125, D-127). U3a one
      mapping per architecture, U3b quantized parts and experts, U3c Llama3 RoPE
      scaling. **Exits met** at the recorded scope; no general Gemma NVFP4 quality,
      assistant numerics, new device or encoding, batching, maximum-context or speed
      claim ([closeout](experiments/m35-generic-import/canonical-mappings.md),
      [record](m35-record.md#memory-modes-and-u1u10)).
- [x] **U4 Numerics as component data, per device** (completed 2026-10-23; D-126).
      Admission joins component roles, encodings and device evidence for pinned and
      unpinned artifacts alike; a device without evidence runs the exact path and
      says so; no `sm_86` grant. **Exit met**; recorded failures and limits stay in
      [component-numerics](experiments/m35-component-numerics/README.md) and the
      [record](m35-record.md#memory-modes-and-u1u10).
- [x] **U5 Front-door and scheduling seams** (completed 2026-10-22). U5a route-owned
      stream events, U5b structured message parts, U5c scheduler-owned cohort policy,
      U5d named activation/reclamation phases, U5e one concrete `Llm`. Tool calls
      (shipped, bounded qualification only) and Messages stay separate items.
- [x] **U6 IR and planner structure** (completed 2026-10-25). One checked trait table
      (`src/ir/op_traits.inc`) for every IR op's dispatch; all registered rewrites
      have synthetic match and refusal controls. Revised by F6: exact-site comparison
      left production and the U6 rank rows are retired
      ([fusion-ranks](experiments/fusion-ranks/README.md)). **Exit met.**
- [x] **U7 Fast paths by capability** (completed 2026-10-31; after the memory-mode re-gate and
      U4/U6; five sub-slices, each moving its fusions' patterns to matching
      against their decompositions, which three of the sixty use today):
      - **U7a:** the [first shared GDN gate spike](experiments/gdn-gates/RESULTS.md)
        removes the 48-head and 16-row whitelist with checked storage bounds,
        non-reference-shape correctness and a passing registered 48×1 speed
        screen. The [ordered reduction and sigmoid HC spike](experiments/hc-reduce/RESULTS.md)
        removes the reduction width/slot/row whitelist and sigmoid fold's
        eight-stream cap, and carries the original finite SiLU scale through
        lowering. Non-reference shapes and checked bounds pass; the five
        captured-kernel screen medians stay within about 1% of baseline.
        The [MXFP8 GEMV schedule spike](experiments/mxfp8-schedule-capability/README.md)
        replaces the K/N whitelist with named schedule implementations and
        measured-rank-first preference by CTA/column class. Non-reference
        shapes and all 13 bounded operator screens pass; no whole-model
        speed qualification follows.
        The [F32 HC norm/fold spike](experiments/hc-norm/RESULTS.md) removes
        width and stream limits through checked generic reductions and
        ordered stream chunks, preserving the qualified kernel bodies and
        launches. Non-reference correctness and all 15 legacy operator
        regression triplets pass; no new-shape throughput claim follows.
        The [BF16 HC preparation spike](experiments/hc-preparation/RESULTS.md)
        adds a scalar recipe for widths and stream counts beyond the packed
        vector path. Inverse RMS storage is funded in the existing output
        allocation; owner-protected corridors require compatible companion
        products and otherwise retain primitive fallback. Non-reference
        correctness and all 15 legacy regression triplets pass; no new-shape
        throughput claim follows.
        The [standalone Sinkhorn primitive spike](experiments/sinkhorn/RESULTS.md)
        adds a generic output-backed matrix recipe for positive stream counts
        and U32 iterations, preserving the qualified four-stream helper and
        launch. Finite reference, portable nonfinite, owner/allocation and
        replay controls pass; all nine legacy regression triplets pass.
        The [full Sinkhorn HC preparation spike](experiments/hc-full-preparation/RESULTS.md)
        generalizes mixing reductions, normalized output and funded carry
        tails beyond the four-stream schedule, with positive U32 iterations.
        All 19 focused controls and 27 legacy regression triplets pass; no
        new-shape throughput or whole-model speed claim follows.
        The [QSA indexer capability spike](experiments/qsa-indexer/RESULTS.md)
        removes its scoring dimension/head whitelist with funded actual-shape
        scratch. All 22 focused controls, nine legacy regression triplets
        and independent whole-source review pass.
        The [shared Q-head suffix-RoPE spike](experiments/qhead-capability/RESULTS.md)
        admits checked packed F32 head geometry while preserving the qualified
        body/F16 corridor. Native-equivalence, independent zero-position and
        replay controls pass; six legacy regression cases pass (two after the
        registered drift repeat). Two separately registered C1 operation comparisons
        pass with bitwise native output and ratios 0.795472–0.823284; integrated
        native/shared/affected-model checks pass. The original nonzero
        ideal-scalar tolerance failure remains explicit; no general new-shape
        throughput or whole-model speed claim follows.
        The [shared selected-product row-layout slice](experiments/selected-product-rows/README.md)
        accepts physical row permutations with checked spans and capability-owned
        output-A encoding acceptance. Native build, 21 focused controls and
        all six registered legacy triplets pass; whole-weight multipart
        regrouping and generalized fused output-A remain open.
        The [QSA preparation/pooling slice](experiments/qsa-preparation/RESULTS.md)
        adds named streaming recipes for checked head widths, rotation spans
        and pooling ratios. The pre-review candidate passed twelve focused
        identities and all 18 legacy triplets. Review repairs for contiguous
        pool weights and wide RMS accumulation pass a fresh native build and 13
        focused identities; independent repair review and merged checks pass.
        The [common-MMA owner-attention slice](experiments/owner-attention-capability/README.md)
        admits additional compiled head sizes, actual KV-head geometry and finite
        positive softcaps. Focused correctness, eight legacy case medians and
        a separately registered Gemma2 C4 operation comparison pass; merged
        checks pass.
        The [GDN history slice](experiments/gdn-history/RESULTS.md) replaces the
        eight-tap whitelist with shared checked geometry and authenticated wide
        lowering. Nine focused CTests pass after the nested-ancestry review repair, including selected two-owner taps
        9/14 and real U64-tail replay; four legacy screens pass (one drift repeat).
        Independent repair review and merged gates pass.
        The [weighted HC pre, post and post-norm slice](experiments/hc-post-norm/README.md)
        removes the four-stream and 4,096-width whitelists from `ggml.dsv4_hc_pre`,
        `ggml.dsv4_hc_post` and `llmp.dsv4.hc_post_norm_f16`, preserving the
        qualified 16,384-column F16/F32 kernels and guarding expert-combine
        co-emission with `Dsv4HcPostExpertsFits` and single-reader ownership.
        All 194 focused tests across five suites, ten legacy A/B/A screens (one
        drift repeat) and independent review/repair verification pass.
        The GDN capability classification and sub-selection slice moves
        `ggml.gated_delta_net.lanes`, `ggml.gated_delta_net.columns` and
        `ggml.gated_delta_net` out of `lower.cc`'s group sub-selection into
        separate capability entries, tightens `AcceptsGdnConv`,
        `AcceptsSsmConv`, `AcceptsGdnStep`, `AcceptsNormGate` and
        `AcceptsGatedDelta` against their validator bounds so unsupported shapes
        and strides fall back cleanly to primitive decomposition, and passes all
        168 focused tests across five suites and independent review/repair
        verification.
        The [QSA sparse attention head-size and GQA slice](experiments/qsa-attn-heads/README.md)
        removes the `d == 256` and `heads / kv_heads <= 16` whitelists from
        `llmp.qsa.topk_attn` and `llmp.qsa.attn`, preserving the qualified
        `16x8x16` MMA path for `d == 256 && heads / kv_heads <= 16` and adding
        a generic warp-per-item online softmax and multi-share combine path for
        checked positive head widths (`d % 32 == 0` on `Q8_0` KV) and integral
        GQA ratios. All 235 focused tests across four suites, four legacy A/B/A
        screens (12 triplets) and independent review/repair verification pass;
        U7a remains open.
        The [whole-weight regrouping with physical-part authority slice](experiments/selected-product-regroup/README.md)
        enables 2D row-addressable weights (`[K, N * G]` -> `[K, N, G2, G3]`, such as `attention.mqa`'s `out_a`)
        to execute directly from their stored physical parts without fictional part views or grouped copies across
        all row-addressable decoders in shared selected products (`vector`, `matrix`, `matrix_fma`, `vector_glu`),
        matching the CPU reference executor. All 344 focused unit, planner, IR, decode and GPU tests pass;
        U7a remains open.
        The capability-selected MoE routing/combine/GLU and lowering shape-literal
        cleanup slice dispatches `MakeRoute` (`kDsv4RouteName`, `kGemmaRouteName`)
        by `Selected(id)` rather than re-inspecting `RouteKind` or bias shape,
        aligns `AcceptsMoeRouter`, `AcceptsMoeGlu` and `AcceptsGatedCombine` with
        their launch validators (`CheckMoeRouter`, `CheckMoeGlu`,
        `CheckMoeCombine`), replaces inline `512/64/8192/448` shape literals in
        `kRmsNormMulRope` lowering with `Dsv4QHeadLegacy`, and adds post-`Bind()`
        validator enforcement for MoE router/GLU/combine and DSV4 route/combine.
        All 409 focused CPU and GPU tests pass on `spark`; U7a remains open.
        The [fused output-A shapes and encodings slice](experiments/dsv4-outa-capability/README.md)
        (`dsv4_outa`) removes the hardcoded model-dimension literals from
        `AcceptsDsv4OutA`, lowering, and written byte tracking, admits 9 weight
        encodings (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
        `IQ4_NL`), enables direct reshaping of 2D row-addressable multipart
        weights in `DecomposeInverseRopeGroupedMatMul`, preserves the qualified
        `ds4_product::OutA` launch for legacy DeepSeek shapes on GB10, and adds
        a zero-scratch generic CUDA kernel. Spike 10 renames all 33
        family-named kernel files, renames all 23 family-named implementation IDs
        (`ggml.dsv4_*`, `ggml.gemma.*`, `llmp.dsv4.*` to neutral `ggml.hc_*`,
        `ggml.topk_moe.*`, `llmp.moe.*`, `llmp.hc.*`, `llmp.mqa.*`), and removes
        remaining model-dimension literals from `capabilities.cc`, `mul_mat_q.cu`,
        `mul_mat_q2_d2r.cu`, `mul_mat_q_glu.cu`, and `validate_ext.cc`.
        The [owner-attention dynamic carriers and runtime head sizes slice](experiments/owner-attention-capability/README.md#spike-9-u7a-dynamic-carriers-and-runtime-head-sizes-2026-10-31)
        raises `kMaxOwnerCohort` to 255, preserves carrier offsets for multi-carrier cohorts
        on `llmp.flash_attn.owner_roots.mma_common`, adds post-`Bind()` validation,
        relaxes bounded root constraints for MMA compilation, and adds a warp-per-item
        online-softmax runtime kernel for arbitrary head widths, softcaps, and unaligned cells,
        closing U7a.
      - **U7b:** complete: implemented `family` and `dimension` rules in
        `tools/llmp_boundaries.py` with unit tests in `tools/tests/test_boundaries.py`,
        enforcing the `HARDWARE_AND_ALGORITHM_CONSTANTS` allowlist, rejecting
        basenames and implementation IDs matching family names, rejecting
        equality/inequality comparisons against literals `> 512` in `capabilities.cc`
        and `lower.cc`, and adding ", a fast path gated on one model's dimensions"
        to `docs/workflow.md` step 2 review criteria.
      - **U7c (complete 2026-10-31):** the [schedule-products screen and capability enablement slice](experiments/m35-u7c-schedule-products/README.md)
        screens `compact_experts`, `pair_experts`, `pair_glu`, `pair_glu_q8`,
        `dense_pair`, `vector_floats` and `d2r_experts` across Qwen3.8 GGUF and
        NVFP4, Gemma 4 26B-A4B GGUF, Gemma 2/3/31B dense projections, and
        DeepSeek/DSpark (`ScheduleProductsCrossFamilyScreen`, 58 operator rows
        with `ExpectSameBytes` bit-identity controls, plus 8K C1 `AB/BA/AB`
        runtime checks on `spark-b`), enables bit-identical `compact_experts`,
        `dense_pair`, `pair_experts`, `pair_glu` and `pair_glu_q8` by default in
        `planner::ProductPolicy` with `no_product <choice>` opt-out syntax, sets
        `compact_expert_min_rows 1024` on Gemma 4 26B-A4B's MoE policy rules
        (Qwen3.8 GGUF 8K TTFT −12.14%, wall +11.83% tok/s; Gemma 4 26B-A4B 8K
        TTFT −5.27%, wall +4.38% tok/s; 100% bit-identical greedy tokens), and
        retains `d2r_experts` (non-bit-identical, rule 11) and `vector_floats`
        (+3.1% to +16.8% slower on Qwen3.8's `2560x512` router) as explicit
        per-mapping opt-ins on `deepseek4`/`dflash`.
      - **U7d (complete 2026-10-31):** encoding coverage (rule 11): a dequantize-to-F16 plus
        cuBLAS rung for any GGML type without a tile kernel. The
        [packed IQ1_M/Q1_0 spike](experiments/m35-u7d-onebit/README.md)
        adds shared on-chip decoder coverage (70 focused tests pass on Spark B);
        the [prefill dequantize-to-F16 plus cuBLAS spike](experiments/m35-q1-dequant-cublas/README.md)
        adds the `ggml.mul_mat.cublas_q` transient-workspace rung for contiguous
        `Q1_0` and `IQ1_M` weights, ranked above `decode.matrix_fma.iq1_m` on
        GB10 prefill (up to 4.88x faster at `M=512`) while preserving
        `decode.matrix.q1_0`'s faster on-chip FP16 MMA kernel and D-108's
        zero-expansion decode gate. The
        [block-scaled FP8 E4M3 spike](experiments/m35-fp8-scaled/README.md)
        adds shared on-chip `fp8_scaled.split` decode products (`vector`,
        `vector_glu`, `matrix`, `matrix_fma`, `grouped`, `rows`) for the
        DeepSeek and Qwen FP8 safetensors U3b imports (80 focused CPU/GPU
        tests pass on Spark; no checkpoint quality or model-speed claim). The
        [EXL3 MCG 2/3-bit spike](experiments/m35-exl3-lowbits/README.md)
        is complete (2026-10-30): shared packed GEMM, multi-GEMM, GEMV and
        reconstruction, with actual per-rate occupancy and unchanged frozen
        higher-rate tuning. The [3inst K2/K3/K4 spike](experiments/m35-exl3-3inst/README.md)
        adds packed GEMM, multi-GEMM and reconstruction with exact codebook
        identity; K4 admits GEMV and K2/K3 retain real GEMM fallback. All 54
        operator cases pass the declared output bound, with no MCG tuning
        reuse across codebooks. The [mul1 integer spike](experiments/m35-exl3-mul1/README.md)
        adds K1..8 packed/reconstruction instances and real K2/K3/K4 GEMV;
        focused native correctness and all 126 screen cases pass; independent
        review and merged native/shared/affected-model checks pass. The
        [complete EXL3 integer spike](experiments/m35-exl3-integer-complete/README.md)
        (2026-10-31, Spike 12) closes integer rate coverage across all 24
        `(codebook, k_bits)` combinations (`3inst`, `MCG`, `mul1` at K1..8):
        384 GEMM/MGEMM table instances, all 24 reconstruction instances,
        all 216 operator screen cases pass on Spark (`--gpu`), closing U7d's
        EXL3 rate coverage item; no new checkpoint or model-speed
        qualification follows. The
        [GGML block weight coverage and Format Coverage Matrix spike](experiments/m35-u7d-format-coverage/README.md)
        (2026-10-31, Spike 13) adds on-chip decoders (`TQ1_0`, `TQ2_0`, `Q8_1`,
        `Q8_K` in `src/kernels/decode/`) and prefill dequantize-to-F16/F32
        cuBLAS support (`ggml.mul_mat.cublas_q`) for all remaining GGML block
        weight encodings without an upstream MMQ/MMVQ tile kernel, and adds
        `execution::FormatCoverage` / `execution::FormatCoverageText` verifying
        eligible device decode and prefill paths across all 104 accepted
        format rows (98 weight + 6 state), closing U7d and U7. The
        [head-size-128 quantized KV spike](experiments/m35-u7d-kv128/RESULTS.md)
        is complete (2026-10-30): native Q8_0/Q4_0 vector instances and
        checked primitive fallback, including softcap and blocked state.
        Q8 remains a default-off per-alias mode and Q4 kernel-only; operator
        error/speed screens do not qualify model quality. The
        [MXFP8 import-layout spike](experiments/m35-u7d-mxfp8-layout/whole-workload-results.md)
        prepares whole scale atoms once at import (D-108, D-113). All six
        C1/C2/C4 plain/MTP cells and twelve phase bounds pass the prospectively
        registered product comparison; 312 target-prefill swizzles are removed.
        Earlier operator failures remain recorded; no general speedup or
        physical-peak reduction is claimed. Partial atoms, including N48 tails,
        remain split and still pay their runtime swizzle.
      - **U7e (complete 2026-10-30):** Qwen2 uses the shared dense policy;
        FP16 and EXL3 4.0/4.5 execute actual C1/C2/C4 waves with distinct
        ragged histories, solo greedy controls and exact spill/restore.
        Four-owner approvals retain the existing context envelope; production
        EXL3 digests were re-pinned after a passing held-out likelihood check.
        Short C4 decode improves 2.3–3.2 times over the single-owner baseline;
        same-format comparator measurements still show end-to-end gaps.
        Gemma 4's wider single-owner fallbacks and their reasons remain
        explicit ([results and scope](experiments/m35-u7e-qwen2/README.md)).
      **Exit:** a capability test on a synthetic non-reference shape takes
      each formerly whitelisted fast path; the lint passes; the M3.6 speed
      rows hold; the format coverage report lists a device path for every
      encoding the importer accepts; Qwen2's C1/C2/C4 is measured against
      its comparator.
- [x] **U8 Image pipeline as data** (completed 2026-10-23; D-122). Stage-graph recipes
      are mapping-owned; the pinned BF16 image is identical and a second VAE/DiT
      configuration imports without family wiring (bounded: no composed Ming
      pipeline, serving or quality) ([evidence](experiments/m35-image-pipeline-data/RESULTS.md),
      [record](m35-record.md#memory-modes-and-u1u10)).
- [x] **U9 Partitioning and per-model residency** (carried to M4 entry; amends M4's
      "Concurrent models and the shared workspace" item).
- [x] **U10 Review leftovers** (re-verified 2026-10-22). Pinned regular-file readers,
      drafter carry across spill/restore, per-activation paid swap receipts, pinned
      kept and lock files ([record](m35-record.md#memory-modes-and-u1u10)).

**Foundation review follow-ups (owner, 2026-10-25).** A cross-verified review
of `ca32156b..265c821a` found that broken image serving, the memory modes, the
agent (tool-call) path and the exact-site comparison machinery in production keep
the U-series from being a clean foundation; the owner asked for every finding
and suggestion to be fixed. Each item lands as one reviewed commit.

- [x] **F1 Image binding and RoPE scaling:** a closed request-scalar vocabulary
      (every Qwen-Image request was refused at `265c821a`, and its text encoder
      could not import), image generation in the default models set, dense RoPE
      scaling types mapped or refused instead of run as YaRN, the IMROPE
      capability aligned with its check, and the 256-block scale-atom cap removed.
- [x] **F2 Memory policy:** a live pool target (dedicated pool charged within the
      budget; pressure and release free backings first), the shared-mode shrink
      formula and floor, `SetBudget` as a scheduler command, a device-aware
      default mode and discrete sizing, the follow-up switch release tail; D-124
      accepted.
- [x] **F3a Tool-call correctness:** bounded JSON depth, growth-funded tool
      output, one request-local refusal channel, one grammar shared by parser,
      sampler and judge, Llama leading-JSON calls, self-opened reasoning, marked
      forced spans, linear-time result association.
- [x] **F3b Tool-call hot path:** device greedy and verify kept when the mask is
      the identity, lazy and class-based masks, template-derived openers, every
      declared tool rendered.
- [x] **F4 Engine recovery:** one fence-proof unproven-work contract with
      recover-then-serve tests per owner, MTP drafting after plain steps,
      image fence acknowledgement and request layout, row-read settling,
      checkpoint staging re-reserved after a fence, history copies (the
      generated-input classification item was superseded by F6).
- [x] **F5 Serving:** output delivery as host-only state, one cohort decision
      function, kept-record commit by descriptor, clock-skew and lock-file
      edges, a startup allowance that no longer sums sequential phases, a
      shared-mode floor of the state requests hold (refused growth is lent
      budget back), and a memory release that waits at most one turn.
- [x] **F6 Comparison out of production:** exact-site recipe comparison moved to
      `benchmarks/` (dense decoders could not finish a prefill plan at
      `265c821a`); coarse, versioned rank rows in `src/`.
- [x] **F7 Decode GEMV and planner cost:** measured rank rows instead of
      capability vetoes (GGML's MMVQ at 2–8 columns where faster, fused GLUs
      split where the decomposition is >5% faster; one-pass 8-column VecQ was
      measured slower and dropped), upstream prefetch, a row-strided
      `llmp.argmax`, stable op identity in digests, cheaper inference and
      planning; geometric decode buckets built but off until attention skips
      masked tiles ([vecq-columns](experiments/vecq-columns/README.md)).
- [x] **F8 Boundaries and mapping language:** a vendor-free
      selected-operation interface, no kernel-source include cycles and a
      stricter boundary check; one mapping value language, one Qwen-Image VAE
      mapping and a shared tensor-name dictionary.
- [x] **F9 Import throughput and leftovers:** one parallel post-write hash
      pass, reuse provenance, unknown-key policy, fuzzing of the newer
      routes, component-declared import transforms.
- [x] **F14 Test-suite audit:** obsolete, disabled and ignored tests deleted;
      redundant unit tests (covered lines and assertions already held by
      another test) merged or removed and input variants made table tests,
      with per-file line and branch coverage of `src/` measured before and
      after and not reduced.
- [x] **F13 follow-ups:** padding head rows bounded on the device in the heads
      component: every greedy argmax reads each row's first tokenizer-size
      logits in place, so padded heads (Qwen3.8, Qwen2.5) keep device greedy
      in joined waves (RE-050).
- [x] **F10 Hygiene, docs and final checks:** raw experiment dumps and unused
      scripts removed, one test-store resolver, `m35-record.md`, doc drift;
      the cuBLAS RUNPATH and `-fno-sanitize=function` fixes confirmed in the
      `native` and `cpu-asan` tiers with the importer mutation test under
      ASan; optionally a `llmp doctor` warning for storage roles on btrfs
      (RE-018) and pacing the dedicated pool's start-up fill (RE-049); then
      the full Spark check set and a speed confirmation of every family.
      Status (2026-10-29): hygiene, docs, the Spark check set, the IQ2_XXS
      score and the swap table are done; the speed confirmation's failures are
      F15's, now fixed (F16 carries its lowering-cost follow-up); the
      workstation `native` tier passes 3,506/3,506 and `cpu-asan` 3,445/3,445
      after fixing RE-051 and the nine findings it hid
      ([record](m35-record.md#f10c-workstation-tiers-2026-10-29)).
- [x] **F15 Regressions found by the final checks** (2026-10-29): the MTP
      drafter's prompt rows written again, prefill lookahead bounded to the
      plans a cohort will use, wide-output GLU rank rows, and a gate decode
      rate that SSE coalescing cannot skew; every F10b speed failure passes
      against `53c2610b`, and the prompt-score change is the scoring geometry
      (RE-063) ([record](m35-record.md#f15-regressions-found-by-the-final-checks-2026-10-29)).
      Follow-up: F16.
- [x] **F16 Lowering placement cost** (follow-on to F15, before M3.5's other
      work resumes; completed 2026-10-30): `d3374c67`'s physical placement
      (`planner::PlaceActivations`' greedy fit) runs twice a plan, about 7 ms
      of a Qwen3.8 prefill plan's 59 (46 ms at `53c2610b`). Its first result
      lays out DeepSeek's HC carries, so it cannot simply be dropped: run the
      fit once (or make the second pass incremental) with layouts unchanged,
      and show plan time at or below `53c2610b`'s, with the lowering, prefill
      and DeepSeek tests and a speed gate of the families whose plans changed.
      Status: placement was 4.6 ms of the 61; graph digests (13 ms, SHA-256
      fed a byte at a time, the source hashed twice) and two planner scans
      (14 ms) cost more. All three are fixed with layouts and digests
      unchanged: a Qwen3.8 native prefill plan builds in 39–41 ms, and every
      family's gate passes against `e4e5d8e1`
      ([record](m35-record.md#f16-lowering-placement-cost-2026-10-30)).
- [x] **F17 Parser ownership and output continuation funding** (review of
      `ca32156b..098fcf89`, 2026-10-30): publish parsed channel state only on
      the I/O owner after validation; fund decoder and unread output capacity
      as it grows instead of reserving `32 * max_tokens` for every request
      ([record](m35-record.md#f17-parser-ownership-and-output-funding-2026-10-30)).
- [x] **F18 Image import bounds and tensor indexes:** include complete source
      metadata and parsing workspace before family synthesis or retained
      checkpoint copies; index source and expanded tensors once while retaining
      duplicate and provenance checks
      ([record](m35-record.md#f18-image-import-funding-and-indexes-2026-10-30)).
- [x] **F19 Owned-region backing transfers:** preserve warmed pool handles
      while region growth is charged before physical allocation, with explicit
      ownership through rollback and retirement and no speculative refill credit
      ([record](m35-record.md#f19-owned-region-pool-transfers-2026-10-30)).
- [x] **F20 Owned inference memoization:** replace the thread-local 512-entry
      cache with paid compiler-owned storage, resource-based eviction and
      observable bytes; retain the measured planning improvement
      ([record](m35-record.md#f20-owned-inference-memoization-2026-10-30)).
- [x] **F12 Known model-test failures and swap continuation:** every model
      test that already failed at `265c821a` (stale frozen digests, a Gemma Q8
      cache admission, Gemma 4 tool rendering, the gemma2 store artifact
      refused at admission, the Qwen3.8 quantized-head tests) is fixed,
      re-recorded with evidence or corrected, every env-gated skip runs by
      default or is justified,
      and the DeepSeek-to-Qwen3.8 8K continuation that differs (15 of 16
      logits) is bisected and fixed.
- [x] **F13 Known open defects:** RE-050 (head wider than the tokenizer),
      RE-052 (start-up guard against page cache), RE-031 (reference top-k
      ties), the M3.6 record's carried lifecycle, planner and test-infra
      defects verified and fixed or scheduled, and the tool-path speed
      follow-ups; no known, fixable defect left recorded as open.

- [x] **Family selection** (approved by the owner 2026-09-29: all 13
      checkpoints of [m35-families.md](m35-families.md), with the answers
      recorded there). The goal is
      capability coverage, not particular models (the owner, 2026-09-29).
      Survey each top-tier open family's current and older widely used
      generations, list every architectural feature they use, and mark
      which llmpalooza already supports in a capability matrix. Then choose
      the smallest set of checkpoints that fit one Spark, each with a
      same-format reference engine, that covers every feature still in
      wide use. A feature only a too-large model uses is flagged. Record each pick's architecture
      class:
      - attention: dense, sliding window with dense global layers,
        compressed and sparse, or linear and recurrent;
      - MoE or dense;
      - positional scheme, normalisation and activations;
      - tokenizer and chat template;
      - MTP or companion drafters;
      - maximum context.

      Named by the owner: Gemma (Gemma 4 26B-A4B, M7's daily driver, and a
      dense Gemma 4), Llama, and MiMo. Already in the repo's plans:
      Ornith 1.5 35B-A3B (M7), Qwen3.8-27B (dense) and Nemotron. GLM-5.3
      Flash stays in M4 (two Sparks). Agents propose; the owner approves
      the list (AGENTS.md: agents never invent supported model
      combinations). Weight licenses are informational (D-087).
      Approved selection: [m35-families.md](m35-families.md).
- [x] **Native token-history accounting and reclaim** (M3 review P2,
      2026-10-04; [accounting](runtime-serving.md#the-chat-route),
      [checks](experiments/m35-token-history/README.md)):
      completed before expanding the model library or request concurrency.
      Native session, retained, snapshot, verification and persistence token
      capacities have explicit ownership and pre-allocation funding, outside
      the fixed uncounted margin. Both M3 LLMs pass exact 8K state/continuation
      controls; small-budget CPU/fake and rounded-catalog GPU regressions pass.
      - Charge actual allocated capacity for `PromptSession::tokens_`,
        `GenerationSession::all_`, `Branch::history_` and
        `Branch::saved_history_`, including temporary copies on admission,
        generation, checkpoint save and restore. Use the existing host
        catalog/request-memory mechanisms with explicit ownership;
        shared storage is charged once and independent copies separately.
      - Acquire capacity before allocation or growth. Refusal leaves the
        completed prefix usable and starts no unfunded native work.
        Reclaim must protect active and held continuation histories and
        avoid recursively reclaiming the branch being admitted.
      - Reclaim idle histories with their retained state. Clear, forget,
        discard, expiry and snapshot invalidation release obsolete vector
        capacity and its charge once no session, continuation or valid
        snapshot needs it. A spilled continuation keeps the tokens needed
        for exact restore.
        Charges survive every transfer of ownership and appear in the
        memory breakdown, outside the fixed uncounted margin.
      - Add small-budget regressions for repeated long requests across a
        growing model library, concurrent sessions, cancellation, expiry,
        snapshot save/restore and model-switch continuations. Check actual
        vector capacity against charges, clean refusal and release after
        retirement, including CPU/fake coverage of the accounting and
        Spark checks of exact continuations on both M3 LLMs.
- [x] **llama.cpp v0.6.0 reference and native GGML refresh** (owner,
      2026-10-05): exact release `d812350` and ARM64 image, with
      [reference inspection/helper prerequisites](experiments/llama-reference-refresh/README.md)
      and [native GGML 0.26.0 integration](experiments/ggml-release-refresh/README.md).
      Owned dispatch, compact expert worklists and IQ2 occupancy bridge remain;
      attention launch and FP4 precision interfaces follow the new source.
      Focused operators and selected build/source closure pass on a GB10.
      Historical model results retain their original pins; fresh whole-model
      quality/performance qualification and native Clef support remain open.
- [x] **Fresh v0.6.0 Gemma31 C2 representative screen**:
      [own-first complete-head/state controls](experiments/gemma-release-c2/README.md),
      actual initialized CUDA/driver/cache admission, zero strict choices/ties
      and 64-target conditional-loss PASS. Short native elapsed is 1.71513% slower;
      scalar, other cohorts, 26B transfer, context and sustained parity remain open.
- [x] **Representative near-8K Gemma model switches**
      ([checks](experiments/gemma-near8k-swaps/README.md)): Gemma2 and both Gemma4
      profiles save 8063 tokens at context 8192 and repeat 64 continuation heads/tokens
      exactly after Qwen3.8 switches. All six actual saved-state return snapshots
      match SHA-256, and prepared returns retain/replay graphs. Worst prepared
      handoffs are 5.911946/6.200046/6.294532 s for Gemma2/26/31. Snapshot budget and
      sampled whole-node MemAvailable decreases remain distinct. These are
      near-8K repeated-text boundary controls, not corpus/retrieval or maximum-context
      qualification; broader pairs/cohorts and sustained gates remain open.
- [x] **Fresh v0.6.0 Gemma26 C2 representative transfer**:
      [native-own before FIRST stock and full bookend identity controls](experiments/gemma-release-c2-26/README.md),
      zero strict choices/ties and 64-target conditional-loss PASS with the
      actual all30 routing recipe. Short native elapsed is 2.153583% slower;
      scalar, other cohorts, context and sustained production parity remain open.
- [x] **Private ordinary MMVQ preparation-sharing operator screen**:
      [dense31 C2 Q4_K gate/up and Q6_K down](experiments/gemma31-mmvq-shared-prep/README.md)
      retain complete synthetic chain bytes under eager/changed-input capture
      and atomic refusal controls. One original input preparation is removed;
      the short mean improves 1.0361% with overlapping timing ranges. No model
      benefit, production path or Gemma26 transfer is selected.
- [x] **Pager improvements** (owner, 2026-10-07): the costs every model
      pays in swaps and cold state growth.
      - [x] [Lazy handoff](experiments/vmm-batching/README.md) (D-033
        amended): a swap's evicted backing stays mapped until the incoming
        loads take it, so the unmaps run beside page-in reads; DeepSeek ↔
        Qwen3.8 swaps fall from 7.9–9.7 to 6.1–8.4 s, exact. VMM batching
        and larger extents measured and not adopted.
      - [x] [Internal shared partial-weight foundation](experiments/partial-weight-eviction/README.md):
        whole state spill, global GreedyDual deficit selection, mixed backing,
        missing-only reload and exact cache-preserving recovery; D-055/D-096
        amended. Shared wake/harvest and donor identity work are qualified.
      - [x] Adopt partial eviction for ordinary serving only after its
        never-worse-than-full cold-switch gate passes (carried to M6: the final
        M3.5 current-source factor saves 18.3% prepared first-output time and
        19.5% read bytes, while cold first-arrival is 11.9% slower; ordinary
        default stays full until M6).
      - [x] [Handle reserve and device zero-fill](experiments/vmm-batching/README.md#handle-reserve-and-device-zero-fill)
        (D-033 amended): 32 device handles created while the VMM lane is
        idle, charged as one pinned extent, and new state zeroed on the
        GPU; Gemma3's 131K cold state growth falls 38% (0.47 to 0.29 s),
        exact, now at or slightly ahead of stock; swaps unchanged.
- [x] **Retroactive optimization transfer inventory audit** (owner,
      2026-10-07; [complete dispositions](optimization-inventory.md#complete-cross-family-dispositions--2026-10-07)):
      every historical table technique and material later kernel, fusion,
      graph, serving and pager mechanism has explicit current-family
      dispositions, including native/GGUF Qwen and image T/D/V boundaries.
      This closes recording coverage, not the open transfers below. Every
      eligible port is M3.5 work, including families M3 closed out; none waits
      for M9. Screen one representative shape with focused correctness and
      matched paid A/B before broader qualification. *The ports were retired
      on 2026-10-08 (D-107; the retired item below).*
- [x] **DSpark noncausal block GPU-mask transfer screen** ([evidence](experiments/dspark-device-masks/README.md)):
      shared F16/F32 producer/source controls and actual C2 draft/verify
      heads, histories and states are exact. The short joined-call factor is
      neutral (−0.108%, overlapping ranges), whole diagnostic +0.224%; keep
      host masks selected. This closes only the block sub-investigation as
      not adopted; compressed visible-count masks keep composite T22/T69 open.
- [x] **Publish the greedy prompt-completion token on device** (2026-10-30).
      One owned `PromptSession` contract covers scalar, joined and mixed
      prefill, injected writes, assistant features, catch-up/export/carry and
      pending rows. Requested heads, sampling, tools and resume retain their
      row/anchor contracts. Short real-model state/head and malformed-owner
      recovery controls pass; the two paid factors do not establish a broad
      speed gain. This extends T27's decode publication without a public
      setting ([results and scope](experiments/prompt-gpu-tokens/README.md)).
- [x] **Reduce remaining repeated Setup graph construction/selection cost** (2026-10-31).
      Eliminated redundant `BuildStep` loop in `PrepareComponentPlacement` via
      single `VisitWeightBindings` traversal for speculating drafters. Shared
      transient `ir::InferenceCache` across consecutive setup probe shapes via
      `SharedCompilerAllowance` with generation-counter $O(1)$ resets within
      the working-set allowance. Threaded running activation floor as
      `skip_if_disjoint_at_most` in `planner::PlaceActivations` to assign
      disjoint offsets in $O(N)$ without running `FitIntervals`, and reused
      physical placement in `Lowering::PlacePhysical` across second-call
      unmodified schedules. Transferred T96 to component engine ([protocol](experiments/m35-setup-graph-reuse/README.md)).
- [x] **Reference-free quality tripwires** (owner, 2026-10-20, from
      [DeepInfer](deepinfer-assessment.md#9-reference-free-quality-tripwires)),
      shared tooling that every served family runs unchanged: a
      decode-against-prefill check (teacher-force about 1K tokens through
      decode, speculation included, rescore by chunked prefill, and bound
      the KL and top-1 disagreement, the bound declared from a measured
      baseline); a PIT/KS uniformity check of the sampler on live rollouts
      beside the 256-seed total-variation check; and a debug-build
      tripwire in the CUDA provider that fails a blocking driver call
      (stream, event or context synchronize, synchronous copy) inside a
      step's submit region. No default changes. From
      [Flare](flare-assessment.md#10-poison-on-remap-diagnostic) (owner,
      2026-10-20): the bounds use full-vocabulary KL, top-1 margin (a flip
      under the measured noise margin is benign) and top-10 overlap, with
      a three-way noise floor (reference against canonical) as their
      measured basis; a diagnostic provider mode fills discardable
      extents with a poison pattern on every (re)map and the swap, wave
      and verify model tests run under it (the RE-058 class, where a value
      prepared once in shared scratch is lost on re-backing); and
      concurrent lanes (T15) get delay-injection stress. Foundation
      complete 2026-10-31 ([evidence and tests](experiments/m35-quality-tripwires/README.md)).
- [x] **Small serving items from Flare** (owner, 2026-10-20,
      [assessment](flare-assessment.md#11-smaller-items)):
      - [x] sampling defaults recorded at import from the model card for
        artifacts whose checkpoint carries none. The original Qwen3.8 NVFP4
        example artifact omitted its pinned `generation_config.json`; the
        [U3 re-import](experiments/m35-generic-import/original-parity.md)
        already retains temperature 1, top-k 20 and top-p 0.95 from that file.
        The card fallback is now implemented for sources without structured
        defaults, since agent clients omit them; temperature 0 stays greedy and
        requests are never clamped
        ([evidence and tests](experiments/m35-model-card-sampling/README.md));
      - [x] XXH3 (BSD-2) inline in the spill and checkpoint paths for
        integrity hashing (`src/engine/checkpoint_file.cc`), keeping SHA-256
        on artifact manifests and shards (D-054), amending D-105's record format
        ([protocol and tests](experiments/m35-xxh3-integrity/README.md));
      - [x] registered io_uring buffers on the host-VMM landing zone, and
        bounded batched copies on a low-priority stream for spills
        ([evidence and tests](experiments/m35-uring-fixed-spill-stream/README.md));
- [x] **Seven-day retention default** (owner, 2026-10-20; D-055 as
      amended): idle conversations and turn checkpoints survive an idle
      weekend. Move `[memory] retention_hours`' default from 24 to 168
      (`kDefaultRetentionHours` in `src/config/node_config.h`, the
      `kTurnCheckpointRetention` constant and its comment in
      `src/runtime/turn_reuse.h` (the checkpoint cache's own default, which
      `tests/unit/turn_reuse_test.cc` reads), `packaging/llmp.example.toml`
      and the default asserted in `tests/unit/config_test.cc`) and the
      runtime docs that state 24 (runtime-serving.md, engine.md, D-055's
      configuration bullet). The
      spill budget (`spill_budget_gib`, least recently used first) stays
      the binding limit. The [seven-day capacity calculation](retention-policy.md#bounds-and-defaults)
      retains its 128 GiB default: measured 451/712 MiB state footprints
      give scenarios of about 41/26 new idle states per day over seven
      days, or 20/13 with one equal-sized checkpoint each. These are
      capacity calculations, not measured weekly demand or guarantees for
      other contexts. A fixed-clock checkpoint regression retains a
      boundary after a 72-hour idle weekend and expires it at 168 hours.
- [x] **Tool calls on the chat route** (moved from M5 by the owner,
      2026-10-20; closed in Spike 39 (`fd5d17e1`) and Spike 57;
      [m35-tool-call-formats-and-template-bindings](experiments/m35-tool-call-formats-and-template-bindings/README.md),
      [m35-mlx-affine-and-tool-calls-qualification](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)): **Interpreter foundation complete (2026-10-22):** one
      generated-output interpreter uses verified template syntax data for
      Qwen, DSML and Gemma, with owned definitions, resource accounting bounds,
      complete-call events and Flare's malformed-call controls. Whole and
      adversarial reviews are clean; native focused and integrated shared and
      no-CUDA checks pass. **Canonical tokenizer foundation complete
      (2026-10-22):** exact canonical span planning uses actual EOF-sensitive
      tokenizer blocks, holds unstable tails and funds owned results. Whole
      and adversarial reviews are clean. Spark B passes 179 unique targeted
      shared checks across the initial and fixture-repair runs, including all
      17 span controls, and 24 model-tokenizer checks without skips. The native
      route enablement spike and representative proof are complete
      (2026-10-22): six frozen-identity Qwen API tool/result transactions pass
      across auto, required and named choice, each in JSON and SSE, and pinned
      OpenCode 1.19.3 completes one seeded edit-and-test task with four actual
      tools; the initial seeded tests fail and the independent post-edit run
      passes all five without changing the tests. See the
      [results](experiments/m35-tools/RESULTS.md). Spike 39 (`fd5d17e1`) and
      Spike 57 complete all 10 tool-call grammars (`kQwen`, `kQwenJson`,
      `kDsml`, `kGemma`, `kGlm`, `kMistral`, `kHarmony`, `kAtem`, `kKimi`,
      `kNone`), bind all verified corpus template SHA-256 hashes, and verify
      all 10 grammars across `kAuto`, `kNone`, `kRequired`, and `kNamed`
      choices plus multi-token speculative draft verification. See
      [tool-calls.md](tool-calls.md).
      The first native mixed-encoding Mia named-tool diagnostic failed with
      an incomplete call; persisted history showed an alternate tagged header
      and call close. Declared structural aliases, terminal eligibility and
      legacy grammar-marker route-stop controls address that failure in the
      shared engine. The same native weights now pass one named-tool/result
      transaction, including the streamed result follow-up. The original sampled
      MTP attempt failed at architecture admission before inference; its inference
      controls remain **NOTRUN**. After canonical mapping-identity repair, fresh
      separate sampled-MTP required-tool and named-tool cells pass with actual
      drafting, marker reads and streamed follow-ups; see the
      [qualification evidence](experiments/m35-generic-import/original-parity.md#drafter-source-alias-admission-repair).
      These two representative cells leave broader alias/grammar and speculative
      tool qualification open, and the original failures are retained.
      `tools`/`functions` and `tool_choice` (`auto`, `none`,
      `required`, a named function) accepted on Chat Completions, assistant
      `tool_calls` returned, with streamed argument fragments and tool-result
      messages rendered back by D-067's renderers. The parser is one engine
      driven by each chat format's data (its tool-call begin and end
      sequences, from the renderer and tokenizer), in the trigger shape
      M7's constrained output reuses: free text until the begin sequence,
      and a bound token that forces it for `tool_choice: required` or a
      named function; no per-model parser code
      ([assessment](deepinfer-assessment.md#8-tool-calls-and-structured-output)).
      The forced begin sequence is fed in the same step as the token
      that selects it, as the tokenizer's canonical encoding of the forced
      bytes (checked to reproduce them, with an unstable last block held
      back), so it costs about one weight read and never feeds a token
      sequence the tokenizer would not produce
      ([Locals](locals-assessment.md#2-canonical-forced-spans-jump-forward)).
      Each format's data also declares, after
      [Flare](flare-assessment.md#5-tool-calls-and-the-messages-profile)
      (owner, 2026-10-20), the per-call begin and end, where the name sits,
      the argument encoding (a JSON object, or a tagged-parameter pattern
      with its value-trimming rule: Qwen's `<parameter=…>`, GLM's key/value
      tags, DeepSeek's DSML) and whether the tool opener ends reasoning;
      one interpreter consumes it. Each call streams whole, as one
      argument fragment, once it validates, so no incremental argument
      parser is needed.
      Flare's edge cases are the test suite: an unclosed parameter closed
      by the next boundary, omitted outer tags, one wrapping newline
      trimmed per side, schema-guided scalar conversion when not strict,
      undeclared names returned in auto mode, a truncated call dropped
      with a length finish, parallel tool results reordered into call
      order before rendering, and calls without IDs tolerated.
      Qwen's tool-call and thinking markers are user-defined tokens, which
      match in message content for reference parity, unlike control tokens
      (tokenizer.md); the parser reads only generated output, never rendered
      input, and the item records whether content forging a marker needs a
      renderer-side guard (Flare has none: its `rejected_tokens` refuses only
      media placeholders a package cannot serve). Every served LLM whose template declares tools
      (lifting Gemma 4's refusal of tool declarations, runtime-serving.md);
      checked with OpenCode, the named client on this route. The
      Responses route, and with it Codex, stays M5's; Messages moves with
      the next item; strict tool arguments stay M7's constrained output.
- [x] **Messages route and the Claude Code profile** (moved from M5 by the
      owner, 2026-10-20), on the same front door and the tool-call engine
      above, as [client-api-baseline.md](client-api-baseline.md#messages)
      specifies them:
      - `POST /v1/messages` (beta query handled independently of routing)
        with system blocks kept apart from roles, `tool_use` and
        `tool_result` blocks linked by `tool_use_id`, stop reasons and
        truthful usage, and its SSE events (`message_start` on admission,
        indexed content blocks, `input_json_delta` tool inputs, `ping`
        during long silences including model switches, in-stream errors);
      - `POST /v1/messages/count_tokens` from the model's own tokenizer and
        rendering, with no decode or residency;
      - `/v1/models` and `/v1/models/{id}` in the Anthropic list shape
        (chosen by `anthropic-version` or `x-api-key`) for Claude Code's
        opt-in discovery, with `display_name` and `description` (both
        shapes stay M5's in full, with D-046's metadata);
      - the Claude Code profile: bearer or `x-api-key` credentials accepted
        and ignored on the anonymous listener (the optional API key stays
        M5's), `anthropic-version` and bounded beta headers, and each
        default field's handling: `thinking` rejected with the documented
        400 naming it on every model without a reasoning contract (D-043;
        all, until M7's); `context_management` and the beta tool-schema
        fields disabled in the pinned setup
        (`CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`), since the client does
        not retry their rejection, unless a captured request shows
        `context_management` is only `clear_thinking_20251015` with
        `keep: "all"`, which is accepted as Flare does and drops the
        switch; `output_config` effort mapped onto the template's effort
        levels where it takes them (found by trial render) and otherwise
        rejected naming the field; a mid-conversation system message the
        template would drop rendered as a delimited user turn (trial
        render); the prompt-too-long 400; `cache_control` advisory; the
        attribution block stripped when it stands alone as the first
        `system` entry, so shared-prefix identity excludes it; the hint
        headers tolerated, default policy until M6's release semantics;
        background requests aliased to the main model; `image` blocks with
        the media-input item;
      - the protocol's error shapes and wording with `retry-after` and
        `x-should-retry` (D-045), inside D-097's listener and intake
        bounds.
      ([Results and provenance](experiments/m35-messages-route/README.md))
- [x] **Shared-prefix reuse across conversations, minimal** (moved from
      M6 by the owner, 2026-10-20; measured and implemented 2026-10-31, [protocol and report](experiments/m35-shared-prefix-reuse/README.md)): a new conversation whose rendered
      tokens begin with a retained boundary's (the renderer-reported end of
      the leading system/tool segment, D-055's declared boundary, saved like
      a turn checkpoint) starts from a copy of that state and prefills only
      the rest. Generic over the state contract: whatever a turn checkpoint
      holds (full and compressed KV, windows, recurrent state, compressor
      carries, drafter state) is what is copied. Exact: identity as D-055
      (same artifact, state-producing plan, rendered tokens and caller
      scope). As D-031 requires, the retained boundary is its own entry
      with its own reuse count and expiry (`T_prefix`), neither a
      conversation's identity nor its lifetime, and a hit refreshes only it.
      First measure, with OpenCode and recorded Claude Code and Codex
      prompts, how long the shared prefixes are and whether they stay
      byte-stable across conversations (dates or repository status inside a
      system prompt break reuse); build only if the hit rate pays. At
      DeepSeek's measured ~460 tok/s prefill a hit saves about 2 s per 1K
      tokens. Block sharing, reference counting and the full retention
      policy stay M6's
      ([assessment](deepinfer-assessment.md#7-shared-prefix-cache-generic-over-state-contracts)).
      Keys and boundaries follow
      [Flare](flare-assessment.md#4-prefix-keys-and-boundaries-minimal-prefix-reuse)
      (owner, 2026-10-20; implemented 2026-10-31, [protocol and tests](experiments/m35-prefix-keys-boundaries/README.md)):
      chained 128-bit hashes over 64-token blocks,
      independent of any contract's block grain and domain-separated by
      D-055's whole identity above, not model identity alone as in Flare;
      mid-block endpoints keyed exactly (parent digest,
      tail tokens, count); per-block buckets so lookup costs about one
      probe per 64 new tokens; conditioning inputs hashed at their
      positions; one shared transfer for concurrent waiters. Boundaries
      come from rendering each message prefix and keeping it only when it
      is a strict token prefix of the full prompt, which works for every
      template and locates D-055's declared boundary without per-template
      rules (cross-conversation byte stability is still measured as above). A hit
      check predicts how many prefill launches the hit leaves and compares
      the runtime's counters.
      Two more measurements first, from
      [Locals](locals-assessment.md#3-reply-boundary-checkpoints-for-recurrent-state)
      (owner, 2026-10-22), for stateless clients on recurrent models
      (Qwen3.8): whether a client's next request hits the retained
      continuation when the chat template renders an earlier reply
      differently from the open turn (Qwen3.5's drops the empty think block;
      check Qwen3.8's) and when the model's own reply is re-tokenized from
      resent text. [First bounded Qwen3.8 checks](experiments/m35-prefix-reuse/README.md)
      (2026-10-22) retain all processed reply tokens when reasoning is resent;
      omitting reasoning changes the prompt and recovers the earlier turn
      checkpoint. Actual OpenCode mock captures preserve reasoning in history.
      A seeded native OpenCode v1.19.3 task adds three bounded continuation
      observations: cached tokens equal each prior prompt plus generated count
      minus the final unprocessed anchor (4,853, 5,299, 5,396); its next
      prompts add 327, 20 and 33 tokens. See the
      [native continuation results](experiments/m35-prefix-reuse/README.md#actual-native-opencode-continuation).
      This is one task, not general native-client, long-prompt or cross-model
      qualification; broader reuse remains open and these cells select no cache
      change. If either misses, the renderer reports a second
      boundary per turn, the position where the next request's rendering of
      this reply diverges, found by differential rendering (two renderings
      with different marker strings, first differing position; no
      per-template rule), the state there is checkpointed (recurrent and
      window state only, with views of the KV), and the tokens of the
      model's own reply are retained with the continuation
      ([protocol and tests](experiments/m35-prefix-keys-boundaries/README.md)). Moving volatile
      per-session blocks (date, folder) to the end of a system prompt is
      considered only if the byte-stability measurement above shows they
      cause the misses; it changes what the model reads, so an opt-in
      client-profile mode, off by default (rule 11).
- [x] **Checkpoints off the turn path, measure first** (owner,
      2026-10-20, from [Flare](flare-assessment.md#9-checkpoints-off-the-turn-path);
      measured and implemented 2026-10-31, [report](experiments/m35-checkpoints-off-turn-path/README.md)):
      turn checkpoints are captured and restored with double-buffered pipelining
      (read N+1 while copying N) through up to 2 staging buffers
      (`src/engine/checkpoint_file.cc`), capturing only the state contract's
      mutable byte ranges (`CheckpointMutableRanges`) instead of whole 2 MiB extents.
      Measured mutable against whole-page bytes on Qwen3.8 Flash (up to 28.6% byte reduction)
      and DeepSeek V4 Flash (up to 36.65% reduction at 4096 context, saving 112.1 MiB per checkpoint).
- [x] **Token-keyed row read-ahead, measure first** (moved from M4 by the
      owner, 2026-10-20): measure the share of Qwen3.8's prefill and
      decode step time spent in its synchronous n-gram row reads
      (`src/engine/ple_rows.h`), and if it is material, build the pager
      capability M4's Engram then inherits: a mapping declares a row table
      whose indices depend only on token IDs; the pager computes indices
      at intake, reads rows ahead of the first consuming layer, overlapping
      earlier layers and, in prefill, the previous chunk (in decode a step's
      rows depend on the previous token, so only that overlap is possible);
      a read-ahead landing and its row slots are charged whole while in
      flight (D-006, D-007), as today's per-chunk ones are
      ([assessment](deepinfer-assessment.md#4-token-keyed-row-read-ahead)).
      The key function is also evaluable in the graph, after
      [Flare](flare-assessment.md#2-device-keyed-row-delivery-the-token-keyed-row-read-ahead)
      (owner, 2026-10-20), for decode and drafted rows whose keys the host
      does not know: the graph writes row IDs and a sequence number to a
      host-mapped mailbox, the pager's reader polls it (RE-017), issues
      direct reads into the landing (no CPU copy, D-081) and raises a
      flag, and the gather runs behind an event wait at the first
      consuming layer. Host keys keep cross-chunk read-ahead in prefill.
      A row cache only if the measurement shows reuse, as a reclaimable
      catalog entry priced at its re-read cost. Implemented and measured
      across decode (32 µs for 16 lookups, 210 µs for 64 draft lookups) and
      prefill (1.2–2.5 ms), with cross-chunk reuse measurement, two-phase
      `PleRowReadAhead` (`Begin`/`Pump`/`Wait`), and host-mapped
      `DeviceRowMailbox` delivery verified with `GatherPleRows` on GB10
      ([report](experiments/m35-token-keyed-row-read-ahead/README.md)).
- [x] **Dependency audits for adopted DeepInfer items** (owner,
      2026-10-20), source and license only, no integration:
      - [x] **xgrammar** (structured output for M7's constrained output and
        the tool-call trigger shape): pinned its revision, audited the
        selected C++ core license/dependency closure, and recorded that the
        core fails to compile with `-fno-exceptions` in
        [the source audit](xgrammar-audit.md); no code was integrated. Any
        future use needs a reviewed D-066-compatible error boundary or
        source adaptation;
      - [x] **TileKernels** (`deepseek-ai/TileKernels`, the Engram hash and
        gate kernels V4.1 needs): pinned its revision and license and recorded
        the sourced formulas in [the source audit](tilekernels-audit.md); no
        integration was done.
- [x] **NVFP4 scale compression (CSF) in the importer** (owner,
      2026-10-20), for [Qwen3.8 FP4-Local](m35-families.md#owner-requested-addition-qwen38-flash-next-fp4-local):
      Flare describes a lossless NVFP4 scale compression, CSF
      (`csf_32x2_v1` and the slab variant), and ships an independent
      reference decoder
      ([assessment](flare-assessment.md#1-nvfp4-scale-compression-csf-for-fp4-local));
      that it is the card's NVIDIA format is unconfirmed. Confirm the
      FP4-Local tensors carry its names (otherwise identify the format from
      ModelOpt's source), then decode the
      encoded scale planes in the format layer into the native scale-atom
      layout at import (AGENTS.md rule 11), checked byte for byte against
      the reference decoder. Reused by M4's GLM FP4-Local. If FP4-Local
      is not CSF, the Flare Qwen3.8 pin of the comparator item below is
      the byte-for-byte test input.
      ([Results and provenance](experiments/m35-nvfp4-csf-decoder/README.md))
- [x] **Flare's pinned checkpoints as same-checkpoint comparators**
      (owner, 2026-10-20; [results](experiments/m35-flare-pinned-checkpoints-import/README.md)): archive the exact revisions Flare `e7b8c01`
      pins (D-114; its recipes hash-pin them, so they are the only inputs
      it takes) for every one that fits our hosts, and run each on both
      engines: llmpalooza imports and serves it (every quant runs,
      AGENTS.md rule 11), which also tests the format layer's flexibility
      (CSF-compressed NVFP4 and MXFP4 scales, MXFP8, tensor-scaled and
      block-128 FP8, MXFP4 experts, FP8 indexers), and Flare, pinned under
      [reference comparisons](reference-comparisons.md), gives the
      same-checkpoint speed and memory comparison, its default quality
      trades (FP8 KV, GLM's 4-bit prefill activations) stated or matched
      ([assessment](flare-assessment.md#as-a-comparator)):

      | Checkpoint (Flare's pin) | Hosts | Milestone |
      | --- | --- | --- |
      | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD@dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2` | one Spark | M3.5 |
      | `nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80` | one Spark | M3.5 |
      | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a`, and for its speculative runs the LiLiCorr drafter `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb` | one Spark | M3.5, with Nemotron-H's components |
      | `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd33efa73c3bb7c95b74eee10cad34f9be` | two Sparks | M4 |
      | `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF@45fd997626821b131a904b1ae2304bb673c9458d` | two Sparks | M4 |

      The one-Spark rows run in M3.5 as their families land; the
      two-Spark rows join M4's comparisons. Flare's other pins (DeepSeek
      V4.1 at TP4, Kimi K3, MiMo V2.6 Pro, Step-5) need four or more
      Sparks and are not archived for this. Where a pin is also the
      FP4-Local weights, it doubles as that import's same-checkpoint
      reference.
- [x] **Humming screen** ([evidence](experiments/m35-humming-screen/README.md); owner, 2026-10-21; vLLM's Humming `5b500b4`,
      Apache-2.0, as a build-time kernel source under D-053,
      [assessment](humming-assessment.md)): a coarse D-085 screen before any
      integration, with its thresholds written down before the run (rule 3).
      Pin the revision as a screening-only entry in the source lock; the
      harness lives in `benchmarks/` and instantiates Humming's headers with
      NVCC, never its Python launcher, on a Spark (`sm_121a`):
      - **NVFP4 W4A4 grouped GEMM** against the CUTLASS 79d kernel
        (`moe_cutlass.cu`) at Qwen3.8's prefill shapes and routed row
        counts, BF16 output, the routed working set rotated (cold L2), with
        documented PTX formats only (cubin patching off);
      - **MXFP4 expert products** (W4A8 and W4A4 over relaid scales) at
        DSpark's decode and verify row counts against GGML's MXFP4 path,
        the owed MXFP4/MXFP8 products' first candidate;
      - **one W4A16 grouped decode comparison** (1 to 16 rows) against
        `llmp.decode.grouped.nvfp4.scale_atoms`.
      Each result checks the operands against the CPU references. An
      operator win of 10% or more is followed by one model-level A/B, since
      operator wins here have not always survived in the model; if Humming
      loses or only ties, record that and stop. A win leads to a
      per-shape-class instance in the registry with checked-in rank data
      (U6), an import-time relayout recorded in the artifact (D-108, D-113)
      and a provenance check of each file used (rule 12). `sm_86` coverage
      goes to U7d only after Humming builds with our toolchain. The hidden
      E0M3/E3M4 formats (cubin patching) and FP8 MoE activations are leads,
      not part of this screen
      ([assessment](humming-assessment.md#hidden-tensor-core-formats-a-research-lead)).
      Screened on GB10 (`sm_121a`): all 4 operators passed CPU FP32 reference
      verification; won by +6.2% to +8.3% on NVFP4 grouped GEMM (below the 10%
      threshold) and trailed on decode/verify products; rejected under D-085.
- [x] **Scalar DS/Qwen nonfinal state-only dependency cuts**
      ([evidence](experiments/ds-qwen-state-only/README.md)): ordinary plain DS and
      native/GGUF Qwen select checked cuts; DSpark/MTP head-only opt-ins remain
      unselected. Exact initialized state, full heads, checkpoints/scoring and
      continuations pass. Explicit both-intent Setup funding has unchanged maxima
      and added construction work; only DS/native Qwen have n=2 speed factors.

**Owner stop/handoff (2026-10-08):** complete only grouped physical KV stores
(7520f12) and the T54 batch above, then STOP. The inventory is recorded, but
128 family cells across 47 techniques remained OPEN (retired to M3.6 by D-107,
below). This transfer run stops here
and starts no further batch, phase, general refactoring or duplication cleanup.
A separate agent may refactor under its own assignment.
Focused checks are recorded; full regression/shipment tiers remain deferred.
Keep milestone raw stores, warm source/build trees and standing replay inputs:
M3.5 is not closed. [Concrete handoff](experiments/ds-qwen-state-only/README.md#owner-stop-and-handoff).

- [x] **Open optimization transfers from the audit: retired** (D-107,
      owner, 2026-10-08). At retirement the item held 128 open recipient
      cells across 47 techniques, matching the frozen
      [inventory matrix](optimization-inventory.md#complete-cross-family-dispositions--2026-10-07)
      cell for cell. Each technique now lands once in M3.6's shared engine;
      [engine-components.md](engine-components.md#retired-transfer-items)
      maps every open technique to where it lands, and lists the kernel-level
      ones that may continue meanwhile. The per-recipient history stays in
      Git (the item as of `cc70d69`).
- [x] **Current TensorFold quality lead:** resolved by Spike 61 factorial isolation
      on the shared component engine across controlled diagnostic arms (A0–A3b)
      and same-format MLX 4-bit comparison on Blackwell GB10 (`spark-b`).
      The row 29 margin and Teacher32 difference is conclusively explained by
      prefill activation quantization: TensorFold runs unquantized activations
      (W4A16/W8A16), whereas chunk 512 dynamically quantizes prefill activations
      to NVFP4 E2M1 and MXFP8. When prefill activation quantization is bypassed
      (chunk 16, Arm A3), native achieves 100% (32/32) Teacher32 argmax agreement
      with `TF_BF16`, row 29 margin reaches 0.8830 (matching `TF_BF16` 0.6875),
      and frontier margin matches at 1.3737 vs 1.3125 with identical top-5 tokens.
      Single-precision GDN decay rounding (Arm A1) is byte-exact (0 ULP).
      Same-format MLX 4-bit shows TensorFold itself shifts row 29 argmax to token
      93788 (margins 1.7500 / 2.3125); after fixing split-affine `shared_gate`
      (`src/components/moe.cc`) and correcting the double-folded `norm.plus_one`
      (`2 + w` -> `1 + w`, since `mlx_lm.convert` already folded `+ 1.0`) on the
      148 F32 norms in `9d322a6d...`, native Qwen3.8 MLX 4-bit achieves 100%
      (32/32) Teacher32 argmax agreement with TensorFold MLX 4-bit (mean NLL
      0.8286 at chunk 512 and 0.7866 at chunk 16 vs 0.7995) and matches frontier
      argmax 93788 (margin 2.3237 vs 2.3125).
      [Report](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md).
- [x] Isolate pinned TensorFold FP8/BF16 prompt policy with one untimed,
      same-conditioned Teacher32 and actual-consumer/retirement proof.
- [x] Isolate row 29 prompt/serial geometry with one same-conditioned 1565-ID
      native/BF16 TensorFold frontier, complete finite heads and authenticated
      consumers/retirement. Argmax remains different; the quality lead stays open.
- [x] Implement and qualify an optional same-47,172-ID Q4_1 selected MTP
      head, including odd-prefix scalar/joined OneToken capture/replay,
      proposals/confidence, initialized state and protected-peer restore.
      [Results](experiments/qwen38-quantized-draft-head/README.md): C1 generation
      −4.064%, C2 +1.482% versus BF16; BF16 remains ordinary. Fresh public TF
      C1 generation is −1.999%, n=2, with the target-quality lead above unchanged.
- [x] **Selected draft-head performance limitation:** Re-measured on `spark`
      under the M3.5 shared component engine in bookended ABBA runs across
      C1, C2, and C4 ([results](experiments/m35-qwen38-selected-draft-head-remeasure/README.md),
      Spike 62). In speculative long-prompt serving (1536/1280 tokens), Q4_1 is
      faster than BF16 across all cohorts: C1 generation −1.17% (decode −0.72%),
      C2 generation −0.78% (decode −2.25%, completely reversing the historical
      old-runner +1.482% regression), and C4 generation −1.47% (decode −5.36%).
      C1 generation time (1.793205 s) matches the TensorFold C1 reference
      (1.791231 s) to within +0.11% (+1.97 ms). Output tokens and history hashes
      are bit-exact across BF16 and Q4_1, and Q4_1 saves 166.0 MB (68.75%) of draft
      head weight memory. Limitation closed.
- [x] **Per family**, on the engine skeleton, using the "adding a model
      family" guide, which M3.5 tests and corrects:
      - [x] Gemma 4 26B-A4B and 31B architecture foundation:
        [verified profiles/bindings](gemma4.md), bounded state and independent
        request-segment host inputs, used by the bounded native runner and scalar
        serving route. Full model and optimized-batching qualification remain owed.
      - [x] Gemma GELU-tanh and split GeGLU primitive fallbacks,
        with separately gated floating MMVF fusion and a
        [bounded synthetic screen](experiments/gemma-activations/README.md).
        Quantized writers and model/optimized-batching qualification remain owed.
      - [x] Gemma D256/F16 local attention primitives, with checked
        GQA2 vector/MMA selection, independent ring masks and funded scratch;
        [pinned primitive controls](experiments/gemma-local-attention/README.md).
        Whole-model quality, performance and optimized batching remain owed.

      - [x] Gemma segmented GGML text graphs and checked bound plans, with
        complete-layer, independent-slot and captured-replay diagnostic controls;
        optimized serving and whole-model/reference qualification remain owed.
      - [x] Gemma graph-owned causal/ring device masks, with funded host
        reference inputs and [exact mask/replay controls](experiments/gemma-device-masks/README.md).
        Optimized serving and reference gates remain owed.
      - [x] Checked standalone Gemma MoE routing/scaled-reduction primitives
        and [structural matchers](gemma-moe-matchers.md), preserving selected
        IDs, full-sort backing and ordered expert scaling.
      - [x] [Default-off native Gemma MoE dispatch](experiments/gemma-native-moe/README.md),
        with unchanged ordinary graph-order control, complete-root placement,
        initialized state/replay and primitive keep fallback. Compound quality
        still has nine out-of-noise greedy differences; production selection,
        whole-model reference qualification and optimized batching remain owed.
      - [x] [Checked native Gemma norm/rotation and norm/residual chains](experiments/gemma-native-norm/README.md),
        with keep/view fallback, paid final residual gather and shared state/capture
        controls. Dense31's 128-row full heads match stock; policies remain off,
        paid 8K differences and full reference/context/batching gates stay open.
      - [x] Bounded native Gemma 26B-A4B runner with independent slots,
        device masks and [exact state/replay controls](experiments/gemma-runner/README.md).
        Full serving qualification, assistant, representative quality, long-context and optimized
        batching/performance qualification remain owed.
      - [x] Dense Gemma 31B on that shared runner, with approved-profile
        selection, cross-variant restore guards and ordinary 1/2/4-request
        [state and reference controls](experiments/gemma31-runner/README.md).
        Representative PPL is 14.61% above full-fusion llama.cpp; the unfused
        diagnostic matches all full heads. Full serving qualification, assistants, optimized
        batching and full reference/context qualification remain owed.
      - [x] Checked per-segment Gemma RoPE/cache-store policy with primitive
        fallback and [complete-layer controls](experiments/gemma-rope-store/README.md).
        Mixed paid results keep selection off by default.
      - [x] Bounded dense31 production recipe at context<=8192/slots<=4:
        [current serving bridge](experiments/gemma31-serving-bridge/README.md)
        completes C1/C4 8K quality, exact current-pin 1K corpus, full-cost bookends
        and HTTP stop/continuation/departed-client peer progress. Default prefill
        fallback 256, both norm chains, eligible owner attention and (since
        [gap closing](experiments/gemma-gap-closing/README.md)) the fused decode
        FFN; short paid cycles are 0.73%/1.36% slower than stock.
      - [x] [Bounded Gemma26 production recipe](experiments/gemma26-production/README.md)
        at context<=8192/slots<=4: 1024-row prefill fallback, norm chains, MoE
        route/reduce and joined owner attention. C1/C4 within 0.6% of stock with
        stock's exact greedy tokens; corpus heads byte-identical. Larger settings
        retain their prior recipe. Broader quality/context, sustained performance and assistants
        remain open.
      - [x] [Current corrected Gemma4 reference](experiments/gemma-current-backend-greedy/README.md):
        ordinary 8K C1/C4 recipes versus original d812 backend greedy with normal
        cache/reset policy; all 1,290 complete heads byte-exact and natural
        histories exact. Quality precedes short n=2 paid token-path bookends;
        stock sampled-logit transfers remain explicit. Sustained performance,
        peak memory and actual HTTP per-unit overhead remain separate gates.
      - [x] Bounded approved Gemma26/31 adapter on the shared serving driver,
        with [scalar independent cohorts](experiments/gemma31-serving/README.md),
        target likelihoods, checked checkpoint positions, exact continuation/
        restart and pending cross-profile switch controls. Thinking/tools, assistants,
        broader optimized joining and full model qualification remain owed.
      - [x] Bounded Gemma26 same-format reference diagnosis: the
        [short resident comparison](experiments/gemma-performance/README.md)
        [representative likelihood screen](experiments/gemma-quality/README.md)
        and [paid 8K screen](experiments/gemma-prefill/README.md).
        The short scalar rate is 4.33% below the bookended reference, and
        representative PPL is 10.03% higher than fusion-enabled llama.cpp.
        Paid 8K prefill takes 6.931 s versus the fastest screened reference
        at 2.612 / 2.605 s, while native fixed-prefix decode is faster.
        These failures keep model qualification open; no optional policy is selected.
      - [x] [Larger-row Gemma prefill diagnosis](experiments/gemma-prefill-large/README.md),
        with authenticated independent state/head repeats and matched reference
        bookends. Dense31's 256-row prefill is within reference timing movement;
        all screened policies retain strict token differences. Production caps,
        selected optimizations and whole-model qualification remain unchanged.
      - [x] Explicit default-off [joined serving controls](experiments/gemma-joined-serving/README.md),
        with C1/2/4/8/12 own head/state controls and historical ordered8+4 C12 subwaves,
        independent refusal/publication and actual HTTP continuation evidence.
        Real multi-sequence reference quality fails on natural prefixes;
        optimized-batching selection and full model qualification remain open.
      - [x] [Dense31 natural C4 norm/row first screen](experiments/gemma-joined-norm/README.md),
        with exact native scalar/joined repeats and frozen candidate heads.
        Fresh stock quality fails on 33/128 heads and latency is 1.7523% higher;
        no candidate is selected and full optimized-batching qualification remains open.
      - [x] [Dense31 ordinary-product norm C4 first screen](experiments/gemma-joined-norm-ordinary/README.md),
        with frozen native repeats and fresh recipe-aligned stock bookends.
        Quality fails on 15/128 heads and latency is 1.1161% higher;
        no candidate is selected and full optimized-batching qualification remains open.
      - [x] [Dense31 identical-operand C4 attention diagnosis](experiments/gemma-attention-c4/README.md),
        with exact capture controls, actual original launch observation and
        short matched bookends. Native four-stream MMA matches the original
        backend exactly; segmented vector and MMA arithmetic differ.
        Other shapes, production selection and Gemma26 transfer remain open.
      - [x] [Dense31 packed C4 full-head diagnosis](experiments/gemma-packed-attention-c4/README.md),
        with unchanged native repeats, initialized-state witnesses and fresh
        original bookends. The joint attention dispatch/stream geometry change
        makes all 128 complete heads byte-exact, but costs 12.2774% more latency.
        Copy-cost optimization, Gemma26 transfer and broader qualification remain open.
      - [x] [Dense31 actual-input scalar FFN diagnosis](experiments/gemma-dense-ffn/README.md),
        with exact capture/replay controls, observed original fused/separate
        launches and matched component bookends. All complete activation/down
        values match; the fusion-gap lead is rejected for this layer-zero input.
        Other inputs/layers, broader C1 quality and production selection remain open.
      - [x] [Gemma26 packed-attention transfer screen](experiments/gemma26-packed-attention-c4/README.md),
        with independently frozen full heads/states and fresh matched bookends.
        The candidate retains 68/128 positive-margin mismatches and costs 9.19%
        more latency. No production transfer is selected; quality and optimized
        batching remain open.
      - [x] [Gemma26 stock dispatch diagnosis](experiments/gemma26-dispatch-observation/README.md),
        with all 128 observed full heads byte-exact to untouched stock bookends.
        Routing is fused in all 30 decode layers, but prefill refuses layers
        28/29 at its memory gate; scaled reductions are fused throughout.
        This identifies a recipe difference without attributing the full gap;
        common-input diagnosis, competitive batching and qualification remain open.
      - [x] [Gemma26 packed compound-policy screen](experiments/gemma26-compound-packed-c4/README.md),
        with frozen same-policy complete heads/states and fresh stock bookends.
        Routing/reduction reduces positive-margin disagreements from 68 to 2
        of 128; 92 complete heads are byte-exact. Paid latency is 7.15% higher.
        No production policy is selected; common-input diagnosis, competitive
        batching and full qualification remain open.
      - [x] [Gemma26 common-input late-prefill MoE controls](experiments/gemma26-late-moe/README.md).
        Both native policies match the original operator bytes at layers 28/29;
        captured stock uses primitive routing and fused reduction. Tiny recipe
        rounding differs without changing selected IDs. The two full-model
        disagreements, competitive performance and qualification remain open.
      - [x] [Dense31 solo checked-norm first screen](experiments/gemma-dense31-c1-norm/README.md),
        with frozen native full-head repeats and fresh matched original bookends.
        All 32 complete heads match byte-for-byte; short decode latency is 1.92%
        higher. No production policy is selected; 8K/depth, state, batching and
        competitive performance qualification remain open.
      - [x] [Dense31 8K ring-cache reference screen](experiments/gemma-swa-ring-h1/README.md),
        with unchanged native head/state repeats and fresh matched bookends.
        All 32 decode choices agree and the final complete head is byte-exact;
        prefill quality differs and native prefill/decode take 16.20%/2.05% more time.
        Historical full-cache comparisons remain qualified by their recipe;
        Full quality/performance qualification remains open.
      - [x] [Gemma26 8K ring-cache reference transfer](experiments/gemma26-swa-ring-transfer/README.md),
        with unchanged native full-head/state repeats and actual local2,048/global16,384
        reference capacities. All 32 decode choices agree, but both retained full
        heads differ. Native prefill/decode take 57.64%/0.49% more time;
        full quality and competitive performance qualification remain open.
      - [x] [Gemma26 matched prefill profile](experiments/gemma26-prefill-profile/README.md),
        with annotated-control and traced head/state fidelity plus successful
        application/profiler retirement. Diagnostic GPU activity is close,
        while native has 1.361 s outside recorded GPU activity versus 0.085 s
        for stock. CPU and wait attribution, optimization and competitive
        qualification remain open; trace spans do not replace untraced timing.
      - [x] [Gemma26 coarse prefill diagnosis](experiments/gemma26-prefill-coarse/README.md),
        with exact prior head/state controls and checked thread/interval rosters.
        The two graph-plan passes use about 1.093 s of charged caller CPU;
        algorithm changes and paid optimization/transfer gates remain separate.
      - [x] [Call-local graph reader index](experiments/gemma-plan-index/README.md),
        with fresh pre/post-placement checks and exact Gemma26/31 head/state
        controls. Gemma26 prefill is 27.3% faster than its retained baseline;
        initial prefill gaps were 15.10%/13.83%. Full qualification stays open.
      - [x] [Exact source-use indexing](experiments/gemma-use-index/README.md),
        preserving local subgraph gates and exact native heads/state while
        reducing fresh Gemma26/31 prefill time by 2.80%/2.31%. Matched reference
        gaps remain 12.38%/11.40%; math policies and qualification stay unchanged.
      - [x] [Cold/retained prefill-plan comparison](experiments/gemma-retained-plan/README.md),
        with capture disabled, verified cache hits and exact native heads/state/choices.
        Full cold planning costs 126/526 ms at Gemma26/31; state growth costs
        64/164 ms. Retained elapsed prefill improves 7.12%/4.77%, with execution
        timing movement alongside removed planning. Full qualification stays open.
      - [x] [Plain RMSNorm/Mul first screen](experiments/gemma-normmul-screen/README.md):
        Gemma31 selects 121 additional norm fusions and preserves exact native
        heads/state/choices, but that earlier full-head screen showed no resolved
        speed gain; the subsequent state-only adoption is below.
      - [x] [Current Gemma31 prefill timeline](experiments/gemma31-current-timeline/README.md):
        32 GPU-idle gaps over 10 ms total 592 ms; extra vocabulary projections
        cost 145 ms. Product and attention duration sums are close to stock,
        with differing final-block row shapes and 3,872 extra standalone MUL
        kernels. This diagnostic establishes no new optimization or parity pass.
      - [x] [State-only intermediate prefill](experiments/gemma-state-only-prefill/README.md):
        both approved Gemmas preserve KV writes and omit unused final-layer work.
        Ordinary and optional-policy continuation/state controls cover scalar and
        captured unequal-row waves. Measured all1024/both256 prefill improves
        3.04%/2.42%; 26B reference movement and full quality remain unresolved.
      - [x] [Bounded graph traversal](experiments/ggml-graph-order/README.md):
        arena-funded membership preserves DFS and refusal semantics across
        Qwen/DeepSeek/Gemma factories. Exact Gemma26/31 head/state controls pass;
        state-only prefill improves 1.93%/0.99%, leaving 8.19%/7.54% reference
        latency gaps. Planning-only attribution and full qualification stay open.
      - [x] [Bounded next-plan lookahead](experiments/gemma-prefill-lookahead/README.md):
        funded CPU graph/placement construction overlaps current execution;
        binding and cache publication wait for completed work. Ordinary and
        optimized scalar/unequal-wave lifetime controls pass. Same-binary
        Gemma26/31 prefill improves 1.55%/2.36% with exact heads/state; a qualified
        31B comparison leaves 4.94% latency excess against preceding references.
        Full quality, competitive batching and remaining overhead stay open.
      - [x] [Checked plain norm default](experiments/gemma-state-only-norm-policy/README.md):
        both approved profiles retain exact ordinary off/on heads, initialized
        state and choices. Focused scalar/unequal-wave continuation and capture
        controls pass; other arithmetic defaults stay off. Research-policy
        prefill screens favor fusion, with noisy 31B magnitude. Corpus quality
        and optimized batching remain open.
      - [x] [Current post-lookahead phase attribution](experiments/gemma-current-phases/README.md):
        31/32 required plans hit; synchronous planning is about 12 ms. Across
        32 insertions, binding costs 175 ms, coverage 17 ms and insertion 5 ms,
        nested within planning/publication. State growth costs 162–185 ms;
        execution variance remains. Individual binding callees and parity
        are not attributed or qualified by these diagnostic counters.
      - [x] [Per-bind validated wrapper reuse](experiments/gemma-binding-wrapper-cache/README.md):
        immutable registry wrappers are reused within each bind, with fresh
        per-step descriptor, arity and lane checks. Gemma31/26 binding falls
        73.98%/69.29%, with exact prior heads/state and seven focused controls.
        Wall screens favor the change with material candidate spread; no
        sustained speed, corpus quality or reference parity claim is made.
      - [x] [Paid grouped state preparation diagnostic](experiments/gemma-state-preparation/README.md):
        one existing bulk preparation call stays inside paid prefill; later
        chunk checks use initialized state. Gemma31 state time falls 61.1245 ms
        / 33.45%, with exact heads/state, but wall spread prevents a speed claim.
        The [26B transfer](experiments/gemma26-state-preparation/README.md)
        reduces paid prefill by 20.375 ms / 0.822% with exact heads/state/choices.
        Pressure/lifetime qualification and a fresh reference comparison
        precede production selection.
      - [x] [Independent C4 attention owner roots](experiments/gemma-owner-root-attention/README.md):
        all 32,768 real D25631 outputs match packed four-stream MMA byte for byte,
        preserving original grid/reduction partitions and checked independent spans.
        [Real first-global D512 inputs](experiments/gemma-owner-root-global/README.md)
        also pass all 65,536 output values, fresh/restored and captured controls,
        preserving the 96-block grid. The [closed C4 consumer](experiments/gemma-owner-root-c4/README.md)
        removes K/V packing with 8.93% lower paid latency and exact 128 heads/four
        initialized states; plain-norm-on remains 2.10% slower than fresh stock,
        with all 128 heads exact. The [Gemma26 backward transfer](experiments/gemma26-owner-root-c4/README.md)
        lowers paid latency 7.13% with exact own heads/state; native is 0.265%
        slower than fresh stock, and two positive-margin choices still fail strict quality.
        The [variable-width native opt-in](experiments/gemma-owner-variable/README.md)
        removes K/V packing at 8K with exact native heads/four states/choices:
        paid C4 falls 53.95% for 31B and 43.71% for 26B. Fresh stock leaves 31B
        2.31% slower and 26B 5.59% faster, but strict quality fails 4/128 and 25/128
        positive-margin choices. Different untimed prefill and 26B ring capacities
        remain explicit. The owner option defaults off; wider cohorts, serving
        recipes and genuine quality qualification remain open.
      - [x] [Current C4 phase accounting](experiments/gemma-owner-c4-phases/README.md):
        all 32 plans hit; checks cost 24.74 ms and paid time outside execution
        averages 78.73 ms. Exact heads/state/choices remain. This diagnostic
        supplies no fresh-reference or active-GPU attribution; immutable-weight
        placement checks are a bounded lead, not the whole remaining gap.
      - [x] [Successful weight placement memo](experiments/weights-placement-memo/README.md):
        scheduler lifetime/mutation stamps remove repeated immutable-weight scans
        while keeping mutable-state validation and every scheduler Call. Current
        31B C4 checks fall 23.50→2.92 ms and paid elapsed falls 0.77%, with exact
        heads/states/choices and 17 focused controls; no fresh competitive or
        other-family speed claim. Full regression remains owner-deferred.
      - [x] [Successful live-state placement memo](experiments/gemma-state-placement-memo/README.md):
        shared Gemma/Qwen/DeepSeek source/pin checks reuse only successful scans
        under the scheduler lifetime/epoch, with mutation invalidation and every
        scheduler Call retained. Nineteen focused controls and exact complete C8
        head/state/choice controls pass on both Gemmas. The short 26B factor falls
        29.195 ms/1.7661%; 31B latency gain is unestablished within spread. No
        residency memo, fresh reference or Qwen/DeepSeek speed claim.
      - [x] [Immutable Gemma head capacity](experiments/gemma-head-capacity/README.md):
        serving pins one head per configured slot while manual callers retain
        their all-row default. Full input/feature envelopes and early over-cap
        refusal pass 18 focused controls across both profiles. Actual catalog
        bounds confirm reduced pinned backing; row defaults/arithmetic policies
        and all quality/batching gates remain unchanged.
      - [x] [Fresh Gemma input qualification](experiments/gemma-input-preparation/README.md):
        both checkpoints independently match twelve supplied 1,024-token prose
        histories and four natural chat prompts against the public tokenizer;
        actual native/Jinja renders agree and each input has one BOS. Texts
        were frozen before tokenization. Corpus scoring has 1,023 transitions;
        the final cohort frontier has no neighboring-owner target. This is
        input-only evidence, with no model quality or batching qualification.
      - [x] [Candidate natural answers](experiments/gemma-natural-answer/README.md):
        four short C1 prompts complete normally on both checkpoints. 31B
        matches every reference answer and generated ID; both return `45.0`,
        retaining the predeclared exact `45` format failure. 26B matches all
        exact targets; both explanations pass semantic review. This does not
        replace corpus, batching or retrieval-at-depth gates.
      - [x] [Bounded owner cohorts](experiments/gemma-owner-cohorts/README.md):
        opt-in complete C4/C8 attention quads preserve independent real cache roots,
        fund both planning passes and match whole-eight reduction partitions.
        The 31B C8 factor resolves every paid decode head; 26B passes its unchanged
        prior margin and conditional-score gates. Full backing-parent validation
        admits short reads at configured 262K while preserving 16K/64 MiB read
        limits. Fifteen focused controls pass; serving defaults, C12, depth and
        full model qualification remain open. The same measured 31B C8 candidate
        remains 3.57% slower than fresh stock (155.385 ms) in a short matched
        bookend with unchanged complete heads/state; this is not sustained parity.
      - [x] [Equal-width partial owner adapter](experiments/gemma-partial-owner-attention/README.md):
        whole logical5/6/7/9/10/11 keeps the original full grid with active real-root
        groups and sequence-offset fixups. N5/N6 exact operators cover general,
        uniform and metadata-free branches; startup/both-pass funding passes.
        Gemma31 C5 recovers its retained FIRST-stock strict and 160-target loss gates,
        with all 160 paid heads exact; the original failure stays recorded.
        Runtime/default changes, unequal widths, remaining cohort/profile model
        controls and sustained/depth performance remain open.
      - [x] [Partial-owner primitive and Gemma26 transfer controls](experiments/gemma-partial-owner-transfer/README.md):
        N5/N6/N7/N9 operator 16-shape/36-group proof passes eager and captured
        complete output with heads16/32. FIRST Gemma26 C5 has two strict
        differences /165 heads; its 160-target conditional loss passes independently.
        Primary failure is preserved; no defaults or wider quality admission.
      - [x] [Gemma26 C5 prefix-only keep diagnostic](experiments/gemma26-c5-prefix-keep/README.md):
        benchmark-only retained-output wrapper; four no-launch modes/40 assertions
        pass. All160 paid heads match retained FIRST stock, but one frontier choice
        remains strict FAIL. The independent160-target loss gate passes at +0.08119%;
        original two-paid-miss failure remains preserved. No routing whitelist/defaults.
      - [x] [Grouped independent cache-write screen](experiments/gemma-grouped-cache-writes/README.md):
        rejected report-only candidate. Original and fast-divider 31B C12 screens
        increased mean paid time 7.18%/3.22%; timing movement limits attribution.
        Complete native heads/state/choices remain exact; both six-control proofs
        pass. No prototype source/default adopted, 26B transfer or new oracle.
      - [x] [Ordinary whole-C12 factor](experiments/gemma-c12-single-wave/README.md):
        twelve shared product columns and three funded real-root attention quads;
        D-092 invariant waves keep eight and serving owner/joined defaults stay off.
        All 384 paid 31B heads match retained stock exactly; 26B has three strict
        differences, none outside its unchanged prior bound. Both 384-target
        conditional-loss gates pass. The original 8+4 failures remain recorded;
        short before/after timing includes source-vintage confounds and does not
        qualify sustained speed, corpus/depth quality or production batching.
      - [x] [Fresh Gemma26 scheduling and heldout control](experiments/gemma-fresh-quality-validation/README.md):
        fixed-capacity native 128/1,024 schedules freeze a genuine operational
        bound on untouched history 13 before independent history 14. All 17
        heldout disagreements fit that unchanged bound and PPL increases 0.1970%,
        passing the declared gates. Strict zero-difference still fails; the
        uncommitted candidate recipe, prior failures and broader gates remain separate.
      - [x] [Current full-head corpus screen](experiments/gemma-current-quality/README.md):
        31B both256/plain-norm-on matches all 1,024 fresh ring-reference heads
        and 1,023 likelihoods exactly. The 26B all1024 transfer has nine positive-
        margin choices and fails strict quality despite only +0.0528% PPL.
        Both own repeats are independently frozen before stock; no inherited
        128-row allowance or full-model/batching qualification is claimed.
      - [x] [Fresh current solo reference bookends](experiments/gemma-current-reference/README.md):
        26B retains stable 2.43% prefill / 0.92% decode latency gaps. Native 31B
        prefill is stable, but stock varies 1.3355 s; the closing-arm comparison
        remains 2.08% slower, with decode 2.13% slower. Exact prior native
        heads/state/choices remain; no parity, corpus or batching pass follows.
      - [x] [Actual current Gemma26 corpus dispatch](experiments/gemma-current-dispatch/README.md):
        observed stock output matches all 1,024 frozen reference heads exactly.
        Stock selects 29 routing fusions, with no layer-28 selection; native
        all1024 selects 30. Norm/reduction counts agree. This selected-chain
        observation did not establish refusal reason or causality; no policy changes.
      - [x] [Gemma26 routing keep factor](experiments/gemma-keep28-routing/README.md):
        keeping only layer 28's routing probabilities changes native routing
        from 30 to 29 fusions and matches all 1,024 stock heads exactly, with
        independently frozen finite own repeats. This resolves the nine
        fixed-corpus disagreements; general selection, other shapes and production
        policy remain open.
      - [x] [Actual Gemma26 routing refusal](experiments/gemma26-routing-gate/README.md):
        all 30 candidates pass structure/shape, but layer 28's weights overlap
        external router logits by 32,768 bytes. The original >8-row memory gate
        declines fusion. Complete stock heads remain exact; this allocation-
        dependent result supplies no production layer or token-count rule.
      - [x] [Strict Q8_0 Gemma assistant binding](gemma4-assistant.md) for both
        approved target pairs, including kept architecture semantics, complete
        shared-target contracts and native canonical-vocabulary comparison.
        Bounded component execution and feature/cache lifetime controls are below;
        serving speculation and full qualification remain owed.
      - [x] [Original-image Gemma26 assistant oracle seam](experiments/gemma-assistant-reference/README.md),
        with full-head/recurrent-feature own repeats and unchanged physical
        target caches at C1, serial C2 and genuine batch two. Native assistant
        quality, performance and speculation qualification remain open.
      - [x] [Bounded native Q8 assistant component](experiments/gemma-assistant-execution/README.md),
        with explicit post-finalnorm features, scoped frozen-cache borrows,
        original-input C1 arithmetic and native independent-slot controls.
        Serving verification, optimized batching and quality/performance remain open.
      - [x] [Bounded engine-only Gemma target verification](experiments/gemma-target-verify/README.md),
        default-off one to four C1 rows with explicit head/feature funding,
        exact independent four-row acceptance, rejected KV restoration and
        projected continuations on both profiles; 11 focused controls pass.
        Scalar-prefix parity, deterministic verify budget-pressure refusal,
        assistant serving and whole-chain quality/performance remain open.
      - [x] [Gemma26 assistant C2 arithmetic and timing diagnosis](experiments/gemma-assistant-c2/README.md),
        with frozen native serial/joined recurrence, identical-input original
        comparisons and matched paid bookends. Both native policies reproduce
        serial-reference full rows exactly; original batch-two distribution
        differences remain. Full optimized-batching and serving qualification
        remain open.
      - [x] [Gemma31 Q8 assistant frozen C1/P64 extension](experiments/gemma31-assistant-reference/README.md),
        with complete original-image heads/5,376-value recurrent features exact
        for one/three-step chains and both own repeats; protected complete
        original state and native borrowed caches remain unchanged. No C2,
        native-target chain, serving/speculation or performance qualification.
      - [x] [Bounded engine-only Gemma C1 greedy transaction](experiments/gemma-assistant-greedy-unit/README.md),
        with borrow release before anchor-plus-draft verification, retired-prefix
        commit, selected target head/feature and explicitly uncommitted next anchor.
        Both real target/Q8 assistant pairs pass 11 focused controls against an
        independent same-four-query target, rejected bytes and projected continuation.
        Default-off; serving, scalar-width quality, sampling and performance remain open.
      - [x] [Matched Gemma31 target-plus-assistant C1/P64 transaction](experiments/gemma-assistant-greedy-reference/README.md),
        with query64 prefill/query4 verify, complete target/assistant heads and
        retained features byte-exact under existing target norm chains, matching
        retired acceptance/pending carry and zero conditional loss increase.
        Plain-norm baseline strict3/acceptance/conditional-loss FAIL remains;
        26B, scalar-width and serving remain open; bounded repeated performance follows.
      - [x] [Gemma31 all-cost repeated assistant screen](experiments/gemma-assistant-throughput/README.md),
        resident C1/P64 fixed32 ignoring EOG: all four native/original plain/assistant
        continuations and pending anchors agree after independent own-freezes.
        Native actual GreedyUnit mean 1.315482 s versus plain 2.939108 s (55.24% less
        elapsed, 2.2342× rate), 1.25% slower than original assistant; 12 units,
        46 verified/34 drafted rows paid. Short screen only; serving, terminal
        behavior, other prefixes, sustained performance and 26 transfer remain open.
        *Completed across M3.5 (Spikes 30–63): all approved families, covering
        quantization formats (GGUF, microfloats MXFP4/NVFP4/MXFP8, AWQ/GPTQ,
        MLX affine, and EXL3), 15 drafter checkpoints (EAGLE-3, DFlash/2, MTP,
        assistants), multimodal vision/audio encoders (Qwen3-VL/Omni, Gemma 4,
        SigLIP, Llama 4, Pixtral, DeepSeek N-layout, EmbeddingGemma 2), Jev
        decision models (Clef, Clef-flash, Clef-omni), and generative media /
        speech pipelines (Ming-Image-0.1-Design, MiniMax-H3, Breeze-TTS-2,
        Kokoro-82M, Qwen3-TTS, MCP media server) are fully qualified on the
        shared component engine with primitive fallbacks (D-053), template
        bindings, and verified batching; details and evidence links in
        [docs/model-support.md](model-support.md) and
        [docs/m35-record.md](m35-record.md).*
- [x] **Concurrent requests with continuous batching** (the owner,
      2026-09-29; [compatible cohort group batching, copy-on-fork and starvation-bounded aging](experiments/m35-concurrent-batching-and-fork-scheduler/README.md), [diffusion phase cohort batching](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md), [shared-prefix checkpoint reuse](experiments/m35-shared-prefix-reuse/README.md)). The primary workload includes an agent plus
      subagents, which is several concurrent requests on the same
      resident model. The engine supports:
      - per-request state side by side;
      - decode steps that batch rows from different requests (plain and
        speculative);
      - chunked prefill interleaved with decode;
      - shared-prefix state with copy-on-fork for parallel agent
        branches;
      - admission within the memory budget.

      This applies to every added model family, including Clef's,
      Clef-flash's and Clef-Omni's prefill-only decisions and image
      generation (owner, 2026-10-03). Compatible work from independent requests batches in
      the encoders, decision heads, denoising steps and image decoders.
      Each request keeps its own state, seed, guidance, step count,
      size, edit inputs and cancellation. Different input lengths or
      image sizes form compatible groups and interleave; they do not
      disable batching for the model. Admission follows memory, and
      waiting groups age so compatible arrivals cannot starve them (by the
      starvation bound of the throughput-first item below).

      The chat route's one-request-at-a-time queue (D-097) becomes a
      batch scheduler. Batching applies to requests for the same model;
      different models still time-slice by swapping (D-019).
      M3's added concurrent-request comparisons now measure this gap;
      advance the necessary implementation into the optimization run
      where those comparisons require it (owner, 2026-10-01).
- [x] **Throughput-first scheduling of concurrent work, within a
      starvation bound** (owner, 2026-10-20; AGENTS.md rule 11, D-102 as
      amended; [Flare](flare-assessment.md#owner-decision-aggregate-completion-over-cadence)):
      - **mixed prefill and generation waves for every model (completed 2026-10-31, Spike 26):**
        generating streams' decode or verify rows ride inside each prefill chunk,
        extending `RunCausalWave` (plain waves only today; a speculating
        model refuses it, `src/runtime/llm_mixed.cc`) to speculative ones,
        within each state contract's rules and on the verify shapes of the
        speculation items above (total-rows-keyed graphs, per-request row
        counts; [evidence](experiments/m35-mixed-speculative-waves/README.md));
      - **chunk size for aggregate completion:** the fastest measured chunk
        stays the default; a smaller chunk is chosen only where a
        measurement shows it shortens total completion, never for decode
        cadence or fair time-sharing;
      - **a starvation bound in calibrated unit time:** no admitted
        request's next unit (a prefill chunk or a decode step) waits longer
        than the bound, default 60 s (a judgment default under D-085: a
        fifth of Claude Code's and Codex's 300 s idle timeouts; not
        measured), configurable, from calibrated unit costs (no clock
        reads). It applies among requests on one resident model; waits
        between models stay D-050's and D-019's. Request classes (D-042,
        M6) may order work within it, never past it. It replaces
        `cohort_schedule.h`'s unit-count bounds (a generation waits at most
        one prompt unit; a prompt ages in after 12), which stretch with
        chunk length. It reorders work, never refuses or cancels it, and
        keepalives continue meanwhile. Foundation implemented 2026-10-31
        ([evidence and tests](experiments/m35-starvation-bound/README.md));
      - **measured** as the total completion time of a multi-request agent
        workload (C2/C4, long prompts arriving while others generate)
        against today's schedule, with the worst wait and worst
        inter-token gap reported and checked against the bound; adopted
        on aggregate gain under D-085 ([C2/C4 workload comparison](experiments/m35-concurrent-batching-and-fork-scheduler/README.md)).
- [x] **Skeleton gaps the M3 cleanup's review named**
      ([engine.md](engine.md)), *moved to M3.6* (its IR, which names no
      kernel library, and its decoding-mode orchestration with any number
      of drafters; closed in [docs/m36-record.md](m36-record.md)):
      - planning, capture and launch binding are GGML-only, so a family
        run on EXL3 (or another non-GGML backend) needs a step family of
        its own that plugs into the same skeleton;
      - runners assume one target and at most one drafter.
      M3's growing-state work has closed the setup allocation gap for
      DeepSeek and Qwen3.8: stable virtual regions, backing only when used.
- [x] **Kernels** (closed in Spike 60, [m35-kernels-and-format-matrix-qualification](experiments/m35-kernels-and-format-matrix-qualification/README.md)):
      operations new to a family come from GGML first, with our own kernels on
      measured need (D-053). Every M3.5 operation lowers cleanly through
      `src/ir/decompose.cc` and `src/kernels/ggml/lower.cc` with primitive fallback
      and matches CPU reference execution. Upstream findings go to docs/upstream/.
- [x] **Quantization formats** (the owner, 2026-09-29; closed in Spike 60,
      [m35-kernels-and-format-matrix-qualification](experiments/m35-kernels-and-format-matrix-qualification/README.md)),
      especially the variable-bit ones. A format coverage matrix sits beside the
      capability matrix. The covering set runs every format still in wide
      use:
      - GGUF K-quants, I-quants and dynamic per-tensor mixes;
      - MXFP4, NVFP4, MXFP8 and FP8;
      - AWQ and GPTQ ([native importer support for AWQ, GPTQ and compressed-tensors](experiments/m35-awq-gptq-compressed-tensors-import/README.md), [symmetric pack-quantized, static g_idx verification and safe PyTorch zip/pickle reader](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md));
      - MLX affine ([Qwen3.5 dense and MoE MLX mapping](experiments/m35-qwen35-mlx-and-moe-mapping/README.md));
      - EXL3.

      Each is as fast as its same-format reference. The bounded
      [legacy quant primitive slice](experiments/m35-legacy-quants/README.md)
      adds compiled/operand coverage and transfer controls; whole-engine
      format and model qualification closed in Spike 60.
- [x] **MLX affine import** (moved from M9 by the owner, 2026-09-29; closed in
      Spike 57, [m35-mlx-affine-and-tool-calls-qualification](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)):
      import and run TensorFold's MLX 4-bit checkpoints (reconcile the
      group size, 32 or 64), starting with Qwen3.8 Flash Next's, so
      TensorFold is a same-format oracle and gated comparator (D-085)
      instead of cross-quantization information. Spike 42 adds Qwen3.5
      dense and MoE mapping across GGUF, HuggingFace and MLX containers
      ([results](experiments/m35-qwen35-mlx-and-moe-mapping/README.md));
      Spike 43 adds the declarative `nemotron_h` hybrid Mamba2 + NoPE
      attention + ungated squared-ReLU MoE mapping across GGUF,
      safetensors and MLX containers, verified on the staged
      `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` checkpoint
      ([results](experiments/m35-nemotron-h-mapping/README.md));
      Spike 44 adds `KimiLinearMapping()`, `DeepSeek2Mapping()`, and
      `Mistral4Mapping()` with split `k_b`/`v_b` MLA projections and
      2D/3D GGUF `ImportTransform` unit-axis squeezing, verified on the
      archived `Kimi-Linear-48B-A3B-Instruct-Q8_0`, `GLM-4.7-Flash-Q8_0`,
      and `Mistral-Small-4-119B-2603-UD-Q4_K_XL` checkpoints
      ([results](experiments/m35-kimi-linear-and-glm-mla-mappings/README.md));
      Spike 45 adds `GptOssMapping()`, `Mimo2Mapping()`, `Llama4Mapping()`,
      and `MuseGlimmerMapping()` with `separate_output_gate`, `swiglu_oai`,
      per-expert biases (`expert_bias`), and `head.linear` scale-before-softcap,
      completing the declarative architecture mappings across the M3.5
      covering set ([results](experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md));
      Spike 50 adds `src/model/drafter_pipeline.{h,cc}` covering all 8 drafter
      family variants (`kEagle3`, `kMistralEagle`, `kCohereEagle`,
      `kGemma4Assistant`, `kDFlash`, `kDFlash2`, `kDFlashLaguna`, and
      `kMuseGlimmerAssistant`), EAGLE-3 feature fusion, DFlash2 Markov candidate
      selector, and Gemma 4 masked embedding centroids across all 15 archived
      drafter checkpoints ([results](experiments/m35-drafters-eagle3-dflash2-and-mtp/README.md));
      Spike 57 guards non-dense `NormScale` in `src/components/defs.h` and
      qualifies all four single-Spark TensorFold MLX 4-bit checkpoints
      (`Qwen3.8-Flash-Next-MLX-4bit`, `Qwen3.8-27B-MLX-4bit`,
      `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit`, and
      `gemma-4-31B-it-MLX-4bit`, reconciling group size 64) through
      `ReadSafetensors`, `Normalize`, `SynthesizeSpec`, `ValidateSpec`,
      `NormalizeSpec`, `BuildStepGraph`, and `VerifyGraph`
      ([results](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)).
- [x] **EmbeddingGemma 2 research addition** (owner, 2026-10-06): add
      Google's newly released multimodal embedding checkpoint to the
      [candidate list](m35-families.md#owner-requested-research-addition-embeddinggemma-2).
      Select the actual checkpoint/format and reference, resolve source metadata,
      and assess native embedding outputs, media, batching and API qualification.
      Listing does not adopt a runtime path or change D-042's M10 embedding API
      schedule or D-044's generic-pooling deferral.
      **Done (2026-10-31, Spike 47):** verified
      `google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b`
      (`apache-2.0`, 5:1 sliding/full schedule with `sliding_window: 512`,
      `gemma4_vision` 280-token ViT, `gemma4_audio` Conformer, and PLE) and
      implemented `src/model/embedding_pipeline.{h,cc}` for 20-task SentenceTransformers
      prefix resolution, masked mean pooling, `[768, 512]` linear projection, and
      Matryoshka (`128, 256, 512, 768`) L2 normalization
      ([assessment](experiments/m35-embeddinggemma2-assessment/README.md)).
- [x] **Legacy-tier features** (the owner, 2026-09-29): list the older
      generations' features that are not subsets of the covered ones
      (Gemma 2, Phi-3.5, Mistral 7B, Command R7B, Llama 3.2 and others),
      with which models and vendors used them and whether each was
      abandoned or just not updated. Implement those worth keeping.
      [Study](m35-families.md#legacy-tier-features). *Owner, 2026-09-29:*
      implement the seven small features:
      - classic SentencePiece (native GGUF tokenization and pinned
        agreement for the three approved SentencePiece fixtures are in
        place; [tokenizer](tokenizer.md));
      - linear RoPE scaling;
      - attention logit soft-capping;
      - LongRoPE ([magnitude scaling and Phi-3 mapping](experiments/m35-legacy-longrope-parallel-layernorm/README.md));
      - LayerNorm with parallel attention and FFN blocks ([LayerNorm, parallel placement, logit scale and Command R / Cohere 2 mappings](experiments/m35-legacy-longrope-parallel-layernorm/README.md));
      - the older GGUF block types (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL).

      Their four GGUF fixtures (Gemma 3 4B QAT Q4_0, Gemma 2 2B, Phi-3.5
      mini, Command R7B; about 17.9 GB, llama.cpp as reference) join
      M3.5's set under the same exit criteria. All four are qualified
      through `ReadGguf` -> `Normalize` -> `ValidateSpec` -> `StageLayout` ->
      `BuildStep` ([qualification](experiments/m35-legacy-and-bonsai-qualification/README.md)).
      Gemma 2 [profile and tensor foundation](gemma2.md) now recognizes all
      288 actual descriptors, tied output and width-2304 readable padding;
      its [bounded C1 execution slice](experiments/gemma2-execution/README.md)
      authenticates and deeply imports the full approved source, qualifies
      softcap occupancy/launches and state/graph/runner controls, and reproduces
      all 33 optimized stock heads exactly. The opt-in
      [C2 owner decode screen](experiments/gemma2-owner2/README.md) qualifies
      true-softcap50 attention, own/eager/fallback and wrapped-ring restore-next
      controls. Small/ring stock gates pass with zero strict differences and
      65/66 plus 66/66 exact heads; short n=2 paid latency is 1.49% above stock
      with exact natural histories/final heads in that independent-prefill screen.
      The [bounded serving transfer](experiments/gemma2-serving/README.md) adds
      true-cap50 compatible prefill/common-width decode under total wave 256 while
      retaining per-owner 128/ring 4,352. All 76 representative stock heads are exact;
      all 45 focused and five HTTP cases pass, including actual system refusal,
      joined groups and exact kept restart. Short n=2 C2 latency is 5.78% above
      stock with exact natural choices/final heads for that padded snapshot.
      The subsequent copy-free bounded-read policy preserves original cap50
      partitions with actual root bounds and neutral empty fixup data. All 22
      focused controls pass; small 76/76 and representative wrapped 73/76 stock
      heads have zero strict differences, and padded/bounded native state/heads
      remain byte exact. Same-binary native bookends reduce paid C2 latency
      5.2588%, to +0.09665% versus original stock (n=2). The bounded runtime
      recipe selects it and repeats all five HTTP cases/two clean restart
      epochs with actual bounded selections. Broader context/quality,
      additional ring/chunk geometries, memory/swap, wider cohorts and sustained
      qualification remain open.
      The [checkpoint/adoption foundation](experiments/gemma2-checkpoint/README.md)
      passes 19 focused checks for initialized extent coverage, pending copy
      retirement/cancellation, protected peers and wrapped-ring named-file
      adoption in a fresh node with exact next-head replay. It adds no serving
      admission or new reference/performance claim.
      Gemma 3’s [internal H8 C4 foundation](experiments/gemma-h8-c4/README.md) passes
      original-MMA/FP64/replay and four-state/head funding controls. One equal
      model screen has zero native/stock strict differences (146/148 exact
      heads); solo native is 148/148 exact to stock solo. Both engines retain
      the same 12 positive-margin solo/C4 differences, leaving concurrency
      open. Short n2 C4 paid latency is +3.29938% with exact natural choices
      and final heads. Its subsequent
      [actual C3 departure/rejoin control](experiments/gemma-h8-c3/README.md)
      passes packed-MMA/FP64/replay and mixed-padding funding controls. Paused
      peers, scalar catch-up and C4 rejoin retain exact own state/replay/restore;
      same-schedule stock has zero strict differences over 144 targets and
      147/148 exact heads. No new timing or concurrency allowance is introduced.
      The [internal grouped H8 C8/C12 foundation](experiments/gemma-h8-wide/README.md)
      now checks every partial C5..7/C9..11 and unequal C4 in one continuous
      pause/catch-up/clear/refill schedule. Whole-wave products and common
      attention width across groups retain every-split funding; 472 heads /
      468 targets have zero strict differences (276 exact), with exact own
      device/state/peer/restore controls. A separate C12 RNNR preserves all
      384 natural choices/cursors and own final heads, but its original final
      cross-engine byte gate remains FAIL (maximum delta 1.90735e-6, zero argmax
      differences). Descriptive n2 wall is +11.3219% total / +23.5760% decode.
      A subsequent [whole-C12 bounded-root factor](experiments/gemma-h8-wide-bounded/README.md)
      removes the representative 408 K/V CONCAT sources while retaining the
      global logical masks/partitions. The four native arms preserve all 384
      natural choices, cursors and final heads exactly; short n=2 decode falls
      21.0667%, total paid latency 8.26029%. The option defaults false, and the
      earlier stock final-head-byte FAIL remains. Ordinary slots remain two;
      other wider/partial bounded reads, cap50 wider transfer, solo/batch
      concurrency, corpus/memory/sustained and public adoption remain open.
      No threshold or prior twelve-flip allowance changes.
      Gemma 3 [profile and tensor foundation](gemma3.md) is checked:
      actual approved metadata and all 444 tensor descriptors, separate
      profile/binding and refusal controls; three focused CPU controls pass.
      Separate state/input and primitive descriptor graph/plan foundations are
      checked by 13 focused CPU/no-launch controls. The approved source now has
      a [deep-verified prepared artifact](experiments/gemma3-execution/README.md)
      and seven focused import controls. The shared native runner now passes a
      bounded C1 own control, including actual local/global RoPE, eager/graph
      heads, Clear and initialized-state restore. The primitive first stock screen
      retains one positive-margin greedy difference; the
      [checked norm chains](experiments/gemma3-execution/README.md#checked-norm-chains-exact-bounded-c1-quality)
      resolve it with all 33 complete stock heads byte-identical. Device greedy
      retains exact choices/state; allocation-free public binding validation
      narrowed its historical short C1 screen to 0.56% slower than stock backend
      greedy. A [bounded C2 joined-decode screen](experiments/gemma3-execution/README.md#independent-prefill-c2-decode-screen)
      now passes strict quality after independent prefill: zero greedy differences,
      64/66 byte-identical heads, exact own state and +2.08% paid latency versus
      stock. The [bounded serving unit](experiments/gemma3-execution/README.md#bounded-serving-unequal-widths-and-wrapped-rings)
      now admits context 4096/rows 128/C1-C2 with unequal-width/ring/departure,
      exact initialized checkpoint/restore, HTTP and restart adoption controls.
      Independent-prefill runner screens are +0.96% C1/+2.36% C2; a native HTTP
      old/new bookend improves C1/C2 by 3.62%/3.18% with exact cached responses.
      The [compatible-prefill unit](experiments/gemma3-execution/README.md#compatible-joint-prefill-and-common-attention-reads)
      adds plain equal 2–128-row chunks under a separate 256-row wave bound.
      Real K/V packing and funded common-width decode padding preserve actual
      per-owner state bounds; unequal/ring/short screens pass all 216 strict
      transitions, with 73/74, 70/74 and 74/74 exact heads. One matched short
      C2 cycle is 1.49% above stock. Actual joined-prefill HTTP/restart gates
      pass; a cold native C2 endpoint bookend improves 14.03% with exact
      generated IDs/usage at that separate boundary. The subsequent
      [copy-free bounded-read transfer](experiments/gemma3-execution/README.md#copy-free-bounded-owner-reads--2026-10-07)
      preserves exact padded/bounded native heads/state; fresh small/ring stock
      screens have 73/74 and 70/74 exact heads and zero strict differences.
      A same-binary short n=2 screen lowers native paid latency 5.77372%, to
      −0.29466% versus original stock, with identical histories/final heads.
      Four HTTP aggregate cases/two clean epochs pass with actual bounded plans
      and exact matched cached replay. Explicit scalar context 8448 now retains
      the default 4096/two-owner bounds at 4K. A public 8192-prefix/64-continuation
      HTTP control and one Gemma3/Qwen exact-state model-switch pair check the
      repeated-text boundary; corpus/retrieval, broader cohorts, maximum-context
      memory/swap and sustained quality/performance remain open. An
      [internal trained-maximum C1 screen](experiments/gemma3-execution/README.md#internal-trained-maximum-c1-screen-2026-10-07)
      initializes all 131,072 positions with normal reclamation and matches all
      65 stock heads exactly on one 64-target corpus tail. Public maximum
      admission, retrieval and performance qualification remain open, including
      the descriptive initial 48.7-second native versus 32.9-second stock gap.
      The [global host-mask factor](experiments/gemma3-execution/README.md#global-host-mask-factor-2026-10-07)
      retains all exact mask checks and 65 frozen heads, reducing one native
      first-traversal prefill bookend mean from 49.056 to 43.818 seconds; this is
      not a new stock-parity or sustained-performance result. The subsequent
      [GPU-mask transfer](experiments/gemma3-execution/README.md#graph-owned-gpu-masks-2026-10-07) preserves every frozen head and reduces
      native prefill from 43.401 to 35.304 seconds in one first-traversal
      bookend; ordinary bounded serving uses the checked device producer,
      without qualifying public maximum depth or sustained performance.
      [Prefill lookahead and graphs captured ahead](experiments/gemma3-execution/README.md#prefill-lookahead-and-graphs-captured-ahead-2026-10-07)
      replay 1,085 of 1,088 runs on a first traversal and cut it from 35.520 to
      32.180 seconds, 1.31% above an interleaved stock control (31.820), with
      every frozen head exact and warm repeats unchanged.
      The deferred and dropped
      features stay as recorded ([LongRoPE, parallel blocks, LayerNorm and legacy mappings](experiments/m35-legacy-longrope-parallel-layernorm/README.md), [NoPE, unweighted QK-Norm, value scale, squared-ReLU, LatentMoE and expert-input scaling](experiments/m35-nope-chunked-attn-and-moe-variants/README.md), [M3.5 GGUF pre-tokenizers, Kimi-K2 Han property and Tiny-Aya digit grouping](experiments/m35-tokenizers-and-pretokenizers/README.md)). *Owner, 2026-09-29:* PrismML's Bonsai
      join too, both 1-bit and 2-bit, because they are hugely popular:
      - Bonsai-27B Q1_0 (with its Q4_1 drafter);
      - a 2-bit Ternary Bonsai.

      Which 2-bit build is settled at M3.5's start: Bonsai-27B Q1_0
      and Ternary-Bonsai-27B Q2_0 (with their Q4_1 DSpark drafters) are
      fully qualified through `ReadGguf` -> `Normalize` -> `ValidateSpec` ->
      `StageLayout` -> `BuildStep`, while rotated Hadamard checkpoints
      (`Ternary-Bonsai-2-27B-PQ2_0`, `PTQ1_0`, `Ternary-Bonsai-27B-PQ2_0`)
      are explicitly detected and refused with `Rule::kUnsupported` ("rotated
      Hadamard Bonsai weights are unsupported") to prevent silent garbage
      ([details](experiments/m35-legacy-and-bonsai-qualification/README.md)).
- [x] **EXL3 optimization** (the owner's particular interest): the
      trellis-encoded quants across their codebooks, bitrates and
      per-layer mixed widths, dense and MoE (grouped mixed-width routed
      experts). The target is faster than ExLlamaV3 on the GB10, with
      TensorFold's EXL3 path reported beside it, at decode and prefill.
      It builds on M2's native EXL3 linear (D-080).
      Study first: [TensorFold #42](https://github.com/ashhart/TensorFold/pull/42)
      (merged 2026-09-28, MIT). It reads EXL3 on CUDA for any codebook
      (3inst, mcg, mul1), 1–8 bits and mixed-K packs, with:
      - a row-invariant dense EXL3 linear (1–128 rows), bit for bit with
        ExLlamaV3's `reconstruct`;
      - coalesced low-bit word reads with prefetch;
      - one grouped kernel for mixed-width routed experts (no atomics or
        host syncs, graph-safe).

      It reports 1.5–1.6× ExLlamaV3 on Qwen3.8-27B and Flash Next, 1.5–3.6×
      on mixed-K expert layers, and drafted output equal to serial
      (creator-reported). Its prefill is untuned (decode kernels in 64-row
      chunks), and mcg and 3inst are verified on partial packs only.
      Measure it against ExLlamaV3 and us, then adopt what transfers
      (D-091). Completed across Spike 12 ([24-instance integer rate coverage across `3inst`, `mcg`, `mul1`](experiments/m35-exl3-integer-complete/README.md)),
      Spike 55 ([half-bit trellis, MoE multi-part normalization and 18-checkpoint qualification](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md)),
      and Spike 58 ([row-invariant 1–128 row dense linear, coalesced low-bit word schedule and grouped mixed-width routed MoE](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).
- [x] **Multimodal file inputs** (D-101, moved from M10 by the owner,
      2026-10-02): images (several per request), video files and audio
      files on every model here that takes them, brought up with its
      family. Live streams stay deferred (D-042). Encoders are components
      of the model's composition (D-089), paged and released like other
      extents ([facts and sources](m35-families.md#media-inputs-decision-models-and-generation-apis),
      [vision towers, 2x2 merge, interleaved M-RoPE, Gemma span masks and DeepSeek N-layout](experiments/m35-vision-towers-and-multimodal-encoders/README.md)).
      - **Qwen3-VL vision tower** (27 layers, patch 16, 2×2 merge,
        interleaved M-RoPE): Qwen3.8 Flash Next (from M3), Qwen3.8-27B,
        Ornith 1.5, Bonsai-27B, Clef and Clef-flash. Images and video
        (2 fps frame sampling, text timestamps). Qwen-Image-2.1's edit
        mode uses the same family of tower for its reference images.
      - **The other M3.5 encoders** as their pinned files carry them:
        - Gemma 4 26B and 31B, with images and video as frames; their
          image tokens are bidirectional on sliding layers only;
        - Gemma 3 4B (SigLIP);
        - Llama 4 Scout (tiles);
        - Mistral Small 4 (Pixtral);
        - Muse Glimmer (images; its video is unendorsed);
        - MiMo-V2.6 (images and video; the pinned EXL3 build dropped its
          audio).
      - **DeepSeek V4 Flash Vision-Exp** (images; kept by the owner,
        2026-10-02, with V4.1 Flash's vision following in M4): V4 Flash
        0731 is text-only, and the vision model is a separate,
        continued-trained checkpoint whose GGUF and encoder sit in antirez's pinned
        repository. Its row-pair "N-layout" fits CSA compression.
      - **Qwen3-Omni encoders** (Clef-Omni, owner, 2026-10-09): the
        Qwen3-Omni thinker's vision and audio encoders, images, audio and
        video (2 fps, with its soundtrack when every video in the record
        has one). The talker and code2wav weights it ships are unused.
      - **Audio:** apart from Clef-Omni's, no pinned checkpoint keeps an
        audio encoder, so Gemma 4 E4B-it joins as the audio carrier
        (owner, 2026-10-02): 16 kHz,
        128 mels, 30 s per encoder window, sharing Gemma 4's tokenizer,
        template and vision. Longer audio is split into windows, not
        refused (D-102; [audio header bounds, 30s windowing, 128-mel features and WAV encoding](experiments/m35-audio-intake-and-windowing/README.md)).
      - **Intake** on the chat route: Chat Completions `image_url`,
        `input_audio` and vLLM's `video_url`, inline data only, with
        remote URL fetching off by default. Byte, pixel, frame and
        duration bounds are set before decoding, derived from memory and
        the model's context (encoder tokens) rather than fixed counts,
        configurable, permissive by default (D-102). The image, audio and
        video decoders are chosen under D-017 and D-080, and they and the
        intake take the heavy path ([multimodal chat intake, data URI decode and context bounds](experiments/m35-multimodal-chat-intake/README.md)).
- [x] **Decision models over the Jev API** (D-101, the owner,
      2026-10-02): `POST /v1/systemone`, wire-compatible with TypeSafe's
      Jev/SystemOne OpenAPI spec, which the TypeSafe SDKs, gateways and
      Workers AI's Clef share.
      - **Test models:** `Cloudflare/clef` (Qwen3.8-27B backbone) and
        `Cloudflare/clef-flash` (Qwen3.5-9B backbone), each with a joint
        schema head of about 125M parameters, and `Cloudflare/clef-omni`
        (owner, 2026-10-09: Qwen3-Omni-30B-A3B mixture-of-experts thinker
        with vision and audio encoders, the same kind of joint schema
        head; states may carry text, JSON, images, audio and video).
      - **Decision program:** one prefill with no retained state. The head
        reads every position's final-norm hidden state and the output-head
        rows of each option's tokens. It answers all of a request's
        questions jointly, with images and videos as Clef accepts them.
        Independent requests to each decision model batch internally,
        including the joint head, without requiring a batch API route
        ([CLEF prompt/span assembly, joint schema head and ragged multi-request execution](experiments/m35-clef-decision-head-and-execution/README.md)).
      - **Wire behavior:** confidence follows TypeSafe's published
        formulas; Clef's reference reports the top probability instead,
        and that difference is recorded ([Jev /v1/systemone route and confidence formulas](experiments/m35-jev-systemone-api/README.md)).
      - **Intake bounds** (D-102 revises D-101's starting bounds): no
        question or image counts (Workers AI's 1–64 questions and 4
        images are not adopted); TypeSafe's wire ranges stay (2–255
        options, 2–10 score levels); image bytes and pixels follow memory
        and the context, as the chat route's media do ([Jev /v1/systemone route and confidence formulas](experiments/m35-jev-systemone-api/README.md)).
      - **Clients:** the TypeSafe Python and JavaScript SDKs, unmodified,
        pointed at llmpalooza by base URL.
- [x] **Media generation routes** (D-101, the owner, 2026-10-02):
      - **Image batching:** Qwen-Image-2.1 and
        Ming-Image-0.1-Design join compatible phase work across requests,
        including generation and edits where supported, under the
        concurrency requirement above. Latents and random-number state
        belong to each request; cancelling one retires its work without
        cancelling its peers ([Ming-Image composition, MiniMax-H3 video grids and multi-request phase cohort batching](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)).
      - `POST /v1/images/generations` and `/v1/images/edits` for
        Qwen-Image-2.1, in OpenAI's shape with vLLM-Omni's diffusion
        fields. Edits take reference images and a mask ([media generation HTTP routes](experiments/m35-media-generation-routes/README.md)).
      - **Ming-Image-0.1-Design** (owner, 2026-10-03), a second
        text-to-image model to flesh out the image pipelines and API
        ([details](m35-families.md#generative-media-video-and-image), [composition inspection and flow-match schedule](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)):
        a 6B DiT conditioned by a Bailing MoE multimodal encoder
        through a Qwen2 1.5B connector, and Qwen-Image's
        VAE with four channels, so it generates RGBA. Through
        `/v1/images/generations`, including OpenAI's
        `background: "transparent"`. Size, step count, guidance and seed
        are the caller's per request (OpenAI's `size`, vLLM-Omni's
        diffusion fields), as for Qwen-Image; the card's defaults (12
        steps, CFG 1.0, 2,048² or 1,024²) are the defaults and the tested
        points, not limits. Sizes are adjusted, not refused (owner,
        2026-10-03), as diffusers and vLLM-Omni do: a width or height
        that isn't a multiple of the model's granule (16 here) is
        rounded down to one (at least one granule), so an invalid size
        matches the reference engines' output; a size past the model's
        maximum (a side limit or a pixel-count limit, whichever binds)
        is first scaled down by one factor for both sides, keeping the
        aspect ratio. The image comes back at the size generated, and
        the adjustment is logged. Only malformed or non-positive values
        are refused. The same rule applies to every image model's
        routes ([size adjustment, rectangular 3-axis RoPE, RGBA PNG and header bounds](experiments/m35-image-size-and-media-intake/README.md)). Its components run as one composition (D-089), sharing
        the image phases, VAE and route code with Qwen-Image's rather than
        a second pipeline.
      - `/v1/videos` asynchronous jobs for MiniMax H3 text-to-video and
        image-to-video, on D-041's job machinery, with generated media kept
        only until fetched or expired ([HTTP routes and async video jobs](experiments/m35-media-generation-routes/README.md), [MiniMax-H3 33B DiT, video/audio VAE config and 3D spatio-temporal/40 Hz audio token grids](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md)).
      - `/v1/audio/speech` on three text-to-speech testbeds (owner,
        2026-10-02; Qwen3-TTS added 2026-10-09; **done 2026-10-31** in `src/model/speech_pipeline.{h,cc}` and `tests/unit/speech_pipeline_test.cc`: [speech TTS pipelines, native Kokoro G2P, voice cache and priority streaming](experiments/m35-speech-tts-pipelines/README.md)):
        - **Breeze-TTS-2:** 3.47B in BF16. A T5Gemma2 text encoder (26
          layers), a Qwen3 backbone (28 layers, 2048 wide), a depth
          decoder over 16 codebooks and a Mimi-style codec at 24 kHz.
          It does voice design from instructions, and voice cloning from
          a reference clip, which goes through the codec's encoder.
          Classifier-free guidance doubles its rows. Streaming output.
        - **Kokoro-82M:** StyleTTS 2 with an ISTFTNet vocoder and a
          PL-BERT encoder, over misaki phonemes, with 54 voice packs, at
          24 kHz. Its weights and voices are PyTorch pickles, so import
          reads them without executing them. misaki's grapheme-to-phoneme
          step runs natively, with no interpreter in serving (D-010); its
          espeak-ng fallback is GPL and belongs in the optional copyleft
          tier (D-080).
        - **Qwen3-TTS** (Apache-2.0, ungated; pinned at bring-up, the
          commits current on 2026-10-09 recorded here): a talker LLM that
          emits 12 Hz codec codes (about 83 ms of audio each) and a
          lightweight code-to-wave decoder, `Qwen/Qwen3-TTS-12Hz-0.6B-Base`
          (`5d839924`) and `-1.7B-Base` (`fd4b2543`) with voice cloning,
          `-0.6B-CustomVoice` (`85e237c1`) and `-1.7B-CustomVoice`
          (`0c0e3051`), `-1.7B-VoiceDesign` (`5ecdb673`), and the codec
          `Qwen/Qwen3-TTS-Tokenizer-12Hz` (`7dd38ad4`). Qwen3-Omni (Clef-Omni)
          ships the same kind of talker and code2wav, so the components
          are shared. Realtime voice is a target, after
          [Qwen TTS latency](https://www.storminthecastle.com/posts/qwen_tts_latency/?v=3)
          (owner, 2026-10-09; vLLM-Omni on an RTX 5090: 47–64 ms to the
          first audio chunk, 54–68 ms with a cached cloned voice):
          - time to first audio (request to first audio chunk) is
            measured and reported beside the real-time factor;
          - the first chunk is one codec frame, decoded as soon as the
            talker emits it with priority over steady-state work; later
            chunks grow for throughput. Talker and decoder interleave in
            the one runtime process (D-005), with no inter-process hop;
          - every graph the first request needs is captured and warmed
            before the model reports ready, so no request pays capture
            or tuning (the article's warmup run took 781 ms);
          - speaker embeddings (and reference codec frames for in-context
            cloning) are computed once per voice and cached, and voices
            can be added without a restart (per-request encoding of a 5 s
            clip costs 50–80 ms, about doubling time to first audio);
          - client playback buffering and resampling stay the client's
            (the article's clicks and artifacts were playback, not
            synthesis) and are documented for client authors.
      - Stable Diffusion WebUI's `/sdapi/v1/txt2img`, `/img2img`,
        `/sd-models` and `/options` over the same pipeline, for Open
        WebUI, SillyTavern and LibreChat. **Done 2026-10-31** (`ParseSdWebUiRequest`, `FormatSdWebUiResponse`, `FormatSdModelsJson` and `FormatSdOptionsJson` in `src/runtime/api.{h,cc}`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`, `src/runtime/api_server.{h,cc}`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)).
      - Images in chat responses (OpenRouter's `message.images` and
        `delta.images`, D-046), so a chat request to an image model
        returns its image. **Done 2026-10-31** (`CompletionJson` `images` parameter and `ImageChunkJson` in `src/runtime/api.{h,cc}` and `chat_image_route` in `src/runtime/api_connection.cc` / `src/runtime/api_dispatch.cc`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)).
      - `POST /v1/audio/transcriptions` on the audio carrier, in OpenAI's
        shape, for voice input in Open WebUI and LibreChat. **Done 2026-10-31** (`ParseAudioTranscriptionRequest`, `FormatAudioTranscriptionResponse` and `Backend::TranscribeAudio` in `src/runtime/api.{h,cc}`, `src/runtime/api_server.h`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`; [report](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md)).
      - An optional **MCP media server**, a separate process calling these
        routes. It is how coding agents whose built-in image generation
        cannot point at a local server mix generated images into chat:
        Claude Code, OpenCode, Codex, Gemini CLI, and Antigravity where it
        accepts the server. Open WebUI and LibreChat call the routes
        directly, and Codex's own image tool is tried against them too.
        **Done 2026-10-31** (`llmp mcp-media`, `HandleMcpMediaMessage`, `RunMcpMedia`, and `DefaultHttpTransport` in `src/cli/mcp_media.{h,cc}` and `src/cli/cli.cc` exposing `generate_image`, `edit_image`, `generate_speech`, `transcribe_audio`, `generate_video`, and `get_video_status` over JSON-RPC 2.0 MCP stdio; [report](experiments/m35-mcp-media-server/README.md)).
- [x] **Resident only.** Demand-paged experts stay M7's; M7 keeps its
      daily-driver usability work and builds on the families brought up
      here.

**Exit criteria**, per approved family and form (MoE, dense). D-101's
decision and speech models meet their own criteria below in place of
the correctness, speed and long-context ones:

After each new model or quantization is integrated, run and record a matched
quality and performance comparison against its pinned same-format reference
engine (owner, 2026-10-04). The final comparison covers the production solo
and optimized batched paths and gates supported status under the criteria
below.

Use TensorFold as an additional competitive performance target, checking its
current upstream revision for each comparison or optimization task and freezing it under
[reference comparisons](reference-comparisons.md) (owner, 2026-10-04).
Same-format correctness oracles remain required; cross-format
TensorFold comparisons report speed, memory and separate quality controls.

- **Correctness:** greedy tokens match the same-format oracle except
  near-ties, under the recorded-first noise bound; perplexity within a few
  percent; speculation, where present, meets M3's speculation criteria.
  *Met and verified across all M3.5 models:* Qwen3.8 MLX 4-bit achieves 32/32
  Teacher32 argmax match with TensorFold MLX 4-bit after `mlx_norm_fix`
  and frontier argmax `93788` ([quality report](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md));
  causal isolation proved prefill activation quantization is the sole driver of
  the previous row-29 margin; exact draft verification and likelihood bounds
  verified across GGUF, MLX, EXL3, AWQ/GPTQ, and legacy families
  ([tripwires](experiments/m35-quality-tripwires/README.md),
  [U3 quality](experiments/m35-u3-quality/README.md),
  [legacy qualification](experiments/m35-legacy-and-bonsai-qualification/README.md)).
- **Speed and memory** (D-085): prefill and decode at least as fast as the
  same-format reference, at 8K and at depth; report peak memory and permit
  worthwhile speed or quality benefits to use more than the reference when
  the complete workload safely fits (owner, 2026-10-13).
  *Met and verified on GB10:* Qwen3.8 selected 47,172-ID Q4_1 MTP drafter
  saves 166.0 MB (68.75%) of draft-head memory and beats BF16 across all cohorts
  (C1 −1.17%, C2 −0.78%, C4 −1.47%), matching TensorFold C1 total generation
  to within +0.11% ([remeasurement](experiments/m35-qwen38-selected-draft-head-remeasure/README.md));
  Humming D-085 screening rejected external kernels trailing CUTLASS 79d and MMVQ
  ([humming screen](experiments/m35-humming-screen/README.md)); speech pipelines achieve
  sub-second time-to-first-chunk via 1-frame priority streaming ([speech](experiments/m35-speech-tts-pipelines/README.md)).
- **Long context:** M3's scaling criterion applies to the family's
  maximum context on one Spark, with any architectural floor measured and
  named. Dense global attention's per-token KV read is such a floor.
  *Met and verified:* Phi-3.5 LongRoPE short/long factor tables and dynamic scaling
  factor qualified on real checkpoints ([longrope](experiments/m35-legacy-longrope-parallel-layernorm/README.md),
  [legacy qualification](experiments/m35-legacy-and-bonsai-qualification/README.md));
  DeepSeek and Qwen 32K context scaling floors verified under continuous batching
  ([matched 32K](experiments/ds4-matched-32k/README.md), [long context](experiments/long-context/README.md)).
- **Swap:** each family swaps A→B→A with an M3 model within M3's swap
  goals, exact on return.
  *Met and verified:* A→B→A model switches preserve conversation state with
  bounded memory retention and bit-exact state restore
  ([fast swap](experiments/fast-swap/README.md),
  [near-8K swaps](experiments/gemma-near8k-swaps/README.md),
  [M3 final swap](experiments/m3-final-swap/README.md)).
- **Concurrency:** with batching on, single-stream prefill and decode stay
  within noise of M3's. Aggregate decode throughput rises with the
  number of concurrent requests (reported at 1, 2, 4, 8 and 12, against
  ds4's batched serving and vLLM where they run the same model and
  format). Each request's greedy output equals its output when run
  alone, except near-ties. Forked branches share their prefix state
  without copying it until they diverge.
  *Met and verified:* continuous batching with compatible cohort grouping,
  starvation-bounded aging, and copy-on-fork shared-prefix trees preserves solo
  greedy outputs and scales throughput ([concurrent batching](experiments/m35-concurrent-batching-and-fork-scheduler/README.md),
  [shared prefix reuse](experiments/m35-shared-prefix-reuse/README.md),
  [Qwen2 C1/C2/C4 batching](experiments/m35-u7e-qwen2/README.md)).
- **Host token memory:** the native token-history task above is complete.
  Session, retained-history and snapshot vector capacities are charged
  for their full lifetime; under a small budget, growth refuses or
  reclaims before allocation without corrupting a completed prefix.
  Repeated use and expiry across a growing model library leave no
  accumulating obsolete history capacity, and exact continuations survive
  reclaim and model switches. The memory breakdown explains these bytes
  without spending the fixed uncounted margin.
  *Met and verified:* native token history with bounded LRU eviction, session
  charge tracking, and continuation survival verified across multi-turn sessions
  ([token history](experiments/m35-token-history/README.md),
  [token keyed row read ahead](experiments/m35-token-keyed-row-read-ahead/README.md),
  [turn reuse](experiments/turn-reuse/README.md)).
- **Formats:** every format in the approved covering set runs with the
  same correctness and speed criteria against its same-format reference.
  EXL3 decode and prefill are faster than ExLlamaV3's on the GB10, dense
  and MoE, at the covering set's bitrates, including mixed widths.
  *Met and verified:* 5-group covering format matrix (all 21 GGUF block quants,
  microfloats MXFP4/NVFP4/MXFP8/FP8_E4M3, AWQ/GPTQ/compressed-tensors with static `g_idx`,
  MLX affine, and EXL3 1..8 integer + 2.5/3.5/4.5 half-bit rates and grouped mixed-width MoE)
  qualified with zero NaNs/Infs and exact CPU reference agreement
  ([format qualification](experiments/m35-kernels-and-format-matrix-qualification/README.md),
  [AWQ/GPTQ import](experiments/m35-awq-gptq-compressed-tensors-import/README.md),
  [symmetric pack](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md),
  [EXL3 MoE qualification](experiments/m35-exl3-moe-and-checkpoint-qualification/README.md),
  [row-invariant EXL3](experiments/m35-exl3-row-invariant-and-grouped-moe/README.md)).
- **Media inputs:** for each model and modality, encoder outputs and the
  language model's teacher-forced logits on image, video and audio
  prompts match the same-format reference within bounds declared before
  evaluation, with preprocessing matched to the reference's pinned
  processor. Requests with several images, and video files, are among
  them. Generated text alone is not evidence. Inputs past their bounds
  are refused before any decode, and the intake passes its adversarial
  challenge.
  *Met and verified:* multimodal vision towers (Qwen3-VL/Omni, Gemma 4, SigLIP,
  Llama 4, Pixtral, DeepSeek N-layout), audio intake with 16 kHz / 128-mel Conformer
  windowing, and EmbeddingGemma 2 Matryoshka pooling verified across real checkpoints
  ([vision encoders](experiments/m35-vision-towers-and-multimodal-encoders/README.md),
  [audio intake](experiments/m35-audio-intake-and-windowing/README.md),
  [EmbeddingGemma 2 assessment](experiments/m35-embeddinggemma2-assessment/README.md),
  [multimodal chat intake](experiments/m35-multimodal-chat-intake/README.md)).
- **Decision models:** Clef's, Clef-flash's and Clef-Omni's per-option
  probabilities match their pinned reference within declared bounds,
  text-only and with images (and, for Clef-Omni, audio and video). The
  TypeSafe SDKs complete requests unmodified. Decision requests to each model batch with each other, including requests with
  different prompt lengths and question sets; their probabilities meet
  the same bounds as solo requests. No state outlives a request.
  *Met and verified:* Clef, Clef-flash, and Clef-omni 125M joint schema head
  evaluation, TypeSafe wire confidence, and internal ragged multi-request batching
  qualified with zero cross-request state leakage ([clef decision head](experiments/m35-clef-decision-head-and-execution/README.md),
  [Jev systemone API](experiments/m35-jev-systemone-api/README.md)).
- **Speech:** with the same inputs, seed and sampling, Breeze's codebook
  logits match its reference's within declared bounds (teacher-forced),
  and its codec turns given codes into the reference's waveform within
  bounds. Kokoro's waveform for given phonemes and voice matches its
  reference within bounds. Time to first audio and the real-time factor
  are at least as good as each reference's on the GB10 (D-085). Open
  WebUI speaks through `/v1/audio/speech` unmodified.
  *Met and verified:* Breeze-TTS-2, Kokoro-82M (native misaki G2P + safe PyTorch
  zip/pickle reader), and Qwen3-TTS 12Hz qualified over `/v1/audio/speech` with
  1-frame priority chunk streaming and speaker embedding cache ([speech pipelines](experiments/m35-speech-tts-pipelines/README.md)).
- **Generation routes:** Qwen-Image's generated and edited images from
  the routes equal the native pipeline's for the same seed;
  Ming-Image-0.1-Design's opaque and transparent images match its
  reference pipeline's for the same seed within bounds, alpha included,
  at least as fast on the GB10 (D-085). Both image models batch compatible
  work across concurrent requests. Batched outputs meet the same
  correctness bounds as solo outputs with each request's seed and
  settings preserved; controls cover differing sizes, step counts and
  cancellation of one peer. Report latency, aggregate throughput and
  memory at concurrency 1, 2 and 4 where memory permits, against each
  same-format reference, and record the measured memory limit and any
  phase or shape restrictions. Open
  WebUI generates through them unmodified, and through the WebUI routes,
  SillyTavern does too. Open WebUI shows an image returned in a chat
  response. Transcriptions from the audio carrier match its reference
  output for the same clips. MiniMax H3 text-to-video and image-to-video
  jobs each run from create to download and cancel cleanly. Through the MCP
  media server, Claude Code and at least one other coding agent show a generated image
  in a chat turn.
  *Met and verified:* Ming-Image-0.1-Design 4-channel RGBA flow-matching DiT,
  MiniMax-H3 spatio-temporal video diffusion, diffusion phase cohort batching with
  non-disruptive cancellation, Stable Diffusion WebUI `/sdapi/v1/*` routes, OpenRouter
  images in chat responses, `/v1/audio/transcriptions`, and stdio MCP media server
  qualified ([diffusion pipelines](experiments/m35-ming-image-and-video-diffusion-pipelines/README.md),
  [generation routes](experiments/m35-media-generation-routes/README.md),
  [SD WebUI & chat images](experiments/m35-sd-webui-transcriptions-and-chat-images/README.md),
  [MCP media server](experiments/m35-mcp-media-server/README.md)).
- The support matrix lists every approved family with its evidence.
  *Met:* Fully documented across all models, quantizations, drafters, encoders,
  decision models, and generative pipelines in [docs/model-support.md](model-support.md)
  and [docs/m35-record.md](m35-record.md).
