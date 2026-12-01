<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 remaining-work schedule (2026-11-12)

> [!NOTE]
> **Historical schedule — M3.5 closed 2026-11-30 (`f24d44b5`).** See the
> authoritative closeout record, reconciled `src/runtime/approvals.cc` counts
> (`87/101 kQualified`, `9 kSlower`, `5 kUnmeasured`), and M3.7/M3.8/M5 carry
> list in [docs/m35-record.md](m35-record.md#ic6-closeout-record-2026-11-30) and
> [docs/plan.md](plan.md#m37--hardware-roofline-optimizations--pending).

## Hand-off state (2026-11-26)

The owner paused this orchestration run to hand M3.5 D-142 qualification to
another conversation. State at hand-off: `main` at the commit that adds this
section (immediately following `a6196138`); all in-flight delegates completed
and landed; 0 spark-job jobs running or queued on `spark` or `spark-b`; all
session worktrees removed and `fstrim` run on `spark` (`45.1 GiB` trimmed);
two pre-existing untracked files remain in the root (`orig_mistral4.py`,
`orig_modular.py` — do not `git add -A`).

**D-142 qualification scorecard (`src/runtime/approvals.cc` at `a6196138`):**
- **`PerformanceStatus::kQualified`:** **53** entries (+ `FLUX.2-klein-9B` BF16
  `QUALIFIED` in [model-support.md](model-support.md)). **+13 `kQualified`**
  landed in this session (`qwen2.5-0.5b-instruct-fp16`, `glm-4.7-flash-q8_0`,
  `glm-4.7-flash-mxfp4_moe`, `kimi-linear-48b-a3b-instruct-q8_0`,
  `gemma-4-31b-it-exl3-{3.00,4.00}bpw`, `gpt-oss-120b-mxfp4`,
  `gemma-4-31b-it-ud-q4_k_xl`, `command-r7b-12-2024-q8_0`, `bonsai-27b-q1_0`,
  `qwen3.5-4b-nvfp4-gguf`, `gemma-4-12b-it-q8_0`,
  `gemma-4-26b-a4b-it-ud-q4_k_m`, `qwen3.8-flash-next-ud-iq3_xxs`).
- **`PerformanceStatus::kUnresolved`:** **3** (`gemma-3-4b-it-qat-q4_0`,
  `gemma-4-12b-it-q4_k_m`, `breeze-tts-2`).
- **`PerformanceStatus::kUnmeasured`:** **1** explicit LLM
  (`qwen3.8-flash-next-mlx`) + `SpeechApproval` defaults
  (`qwen3-tts-12hz-0.6b-customvoice`, `whisper-large-v3-turbo`).
- **`PerformanceStatus::kSlower`:** **34** (6 drafters, 2 M2 EXL3 fixtures,
  26 LLM targets across EXL3, NVFP4/FP8, GPTQ/W4A16, PQ2_0, MLX, and M3 core).

**Policy & tooling updates landed this session (owner-approved 2026-11-26):**
- `54651efe`: Adopted standard predeclared **1% parity bound**
  (`--equiv-bound 0.01`, `n >= 3`, `ci_high >= 1.000`, 95% one-sided lower
  bound `>= 0.990×`) in [decisions.md](decisions.md) (D-142), `AGENTS.md`,
  and defaulted in `tools/fast_abba.py`.
- `5ca35d57`: Made `greedy_ok=false` in concurrent speed benchmarks
  **diagnostic-only** per D-085 (4-slot contamination is gated by quality
  gates); `tools/fast_abba.py` no longer early-stops or blocks qualification
  on `greedy_ok=false`.

**Kernel / engine wins landed this session (stage a fresh `/tmp/llmp-main/<head>/`
AArch64 `cross` binary on `spark`/`spark-b` before new Track 1 sweeps, since
`/tmp/llmp-main/cf7e8d91` predates the last three C++/CUDA commits):**
- `15b34eb1`: Gemma 4 GGUF GB10 MMVQ/VecQ/FA batch-invariance fixes & GGML
  patch 0027.
- `58ccfaaa`: `GdnGateProductsVecKernel` (`tokens <= 16`), D256 GQA=6 Split-K
  FA, GB10 EXL3 `mul1` tuning, and GDN `__ldcs`/`__stcs`.
- `a44e4f08`: Shared Q8 input preparation (`kPrepareQ8Rows` /
  `kPreparedQ8Product`) & 4-warp `Q1_0` row kernels — qualified
  `bonsai-27b-q1_0` (`8/8 faster`, `1.034–1.167×` vs PrismML).
- `c95db3ce`: BF16 GDN output staging, `DequantNvfp4`, and PDL NVFP4 vector
  kernel (with D-126 quality gate `track2-nvfp4-qgate9`) — qualified
  `qwen3.5-4b-nvfp4-gguf` (`8/8 faster` vs `llama.cpp`).

**Prioritized next items for the next conversation:**
1. **Stage fresh `main` binary** (`cross` preset → `/tmp/llmp-main/<head>/` on
   `spark` & `spark-b`), then re-run Track 1 on `kUnresolved` / near-miss
   targets benefiting from `58ccfaaa`/`a44e4f08`/`c95db3ce` + `--equiv-bound 0.01`:
   - `gemma-4-31b-it-nvfp4` (`c4_decode` already `0.9980×` `parity`; only
     `c4_wall_tok_s` `0.9904×` `[0.9826, 0.9982]` was 0.2% shy — may already
     pass after `c95db3ce` NVFP4 vector PDL / `58ccfaaa` D256 GQA=6 Split-K).
   - `gemma-4-31b-it-exl3-2.00bpw` (`8/9 faster`, only `8k_c1_decode`
     `0.9871×` open — benefits from `58ccfaaa` `mul1` + D256 Split-K).
   - `gemma-4-12b-it-q4_k_m` & `gemma-3-4b-it-qat-q4_0` (`kUnresolved`,
     now unblocked from `greedy_ok` early-stop).
2. **High-leverage Track 2 kernel fixes (diagnosed gaps from this session):**
   - **EXL3 GDN recurrent state precision (`qwen3.8-27b-exl3-{3.0,4.0}bpw`):**
     Native EXL3 GEMM is already `2.25 ms/step` faster than ExLlamaV3; the
     entire remaining `1k_c4_decode` gap (`+3.50 ms/step`) is Native's default
     F32 GDN recurrent state vs ExLlamaV3's default FP16 recurrent state.
   - **EXL3 C4 prefill/wall overhead (`mistral-small-4-119b-exl3-{3.03,4.03}bpw`):**
     Every prefill & decode phase is already `> 1.000×`; only `1k_c4_wall`
     (`0.975–0.981×`) is slower (inter-prompt C4 prefill overhead).
   - **Act-order `g_idx` in `decode_affine.cu` (`llama-3.3-70b-instruct-{gptq,w4a16}`):**
     Already beats vLLM on `prefill_8k` (`1.090–1.098×`); ~4–5% decode gap is
     `Layout::kPermutedSplit` (non-act-order AWQ is already `8/8 faster`).
   - **Nemotron NVFP4:** `nemotron-3-super-120b-a12b-nvfp4` beats vLLM on
     prefill/8K/C1/C2 (`1.032–1.065×`, only `c4_decode` `0.931×` open);
     `nemotron-3.5-bolt-74b` beats vLLM on all decode cells (`1.024–1.210×`,
     only `prefill_8k` `0.944×` open).
   - **`ternary-bonsai-27b-pq2_0`:** Apply `a44e4f08`'s shared Q8 prep /
     4-warp row kernel pattern to `PQ2_0` (`8K/C1` decode `0.949/0.943×`).

## Hand-off state (2026-11-21)

The owner paused this orchestration run to hand M3.5 to another agent. State at
hand-off: main at the commit that adds this section; every slice landed; no
spark-job jobs running or queued; no slice worktrees open. 50 commits landed
since `0ad8b5a3` (`git log 0ad8b5a3..`); plan.md entries carry each result.

**Landed this run (highlights).** Inkling 2 Mini end to end through a
quality gate (INK-1..INK-4b: D-141 layer schedule, attention.dense extensions,
conv.short, block residuals, message gates, ModelOpt parameter-group experts;
artifact `f447ea0a…` on spark-b, not approved). Gemma 4 E4B vision tower and
image+audio in one model (AUDIO-3; typed encoder list), the E4B safetensors
audio tower (AUDIO-2), multi-sample audio gates (AUDIO-G). Qwen-Image batching
by measured cost, 512² decode 2.1x + 1.11x (IMGB, NORMW-7). F32 norm widening
at import for every non-EXL3 artifact except Gemma 4 E4B QAT (NORMW-2..6).
Approvals: Gemma 4 31B EXL3 (all five quants), Qwen3.8-27B EXL3 4.0/3.0, E4B
audio and vision towers. Speed: GLM-4.7-Flash 32K 1.49x llama.cpp (GLM-MX,
GLM32K), Qwen3.5/3.6 decode and prefill (Q35-C9, Q35PF, Q35-DQ, Q35FUSE),
Ornith NVFP4 batched decode (ORN-DEC), Qwen3.8-27B NVFP4 prefill 1.11x
(nv4bias). Tooling: spark-job peak-based `--mem`, timing windows, queue cap,
per-test ctest timeouts, RE-089 fixed (sjtune).

**Open items to take next (numbers in plan.md):**
1. Inkling 2 Mini: speed vs vLLM (INK-5 closed all 52 fallbacks + fused softcapped SwiGLU/block.mix:
   8K 474 tok/s vs vLLM 2,832; C1/C2/C4 24.1/31.1/41.0 vs 35.9/54.4/45.9); next: NVFP4 MoE W4A4
   grouped GEMM in prefill, fused biased flash attention, DSpark drafter, vision tower, GGUF/MLX.
2. Qwen3.8-27B NVFP4 and FP8: quality passed (NV4-REGATE); **FP8 approved (APPR-Q27-FP8,
   8K 0.931x, C4 0.919x vLLM)**; NVFP4 C4 passed (0.926x, NV4-SPEED), 8K prefill 0.737x vLLM
   (needs BF16 intermediate activations). MLX misses quality and speed (F10a).
3. Qwen3.6-35B MLX 8K prefill 0.683x TensorFold (5,108 tok/s after Q35-MLX-PF2):
   BF16 input into `AffineGroupedPipeKernel`, BF16 GLU output into down, BF16 expert outputs (quality gate).
4. GLM MXFP4/Q4_K_M/Q8_0: C4 decode ~0.98x llama.cpp; router-id export;
   BF16 quality gate for MXFP4 (BF16 checkpoint 59.9 GB absent from archive); GGML patch 0026
   causal-mask hint & one-stage kernels done (GLM-0026).
5. Gemma 4 E4B QAT w4a16 F32-norm re-import (slightly farther from truth;
   bisect the widened tensor); DFlash2 drafter re-import; stale `fcd26f3d`.
6. Carried open lists in plan.md (U9, C8/C9, families and formats, closeout).

**Rulings in force from this run (owner, 2026-11-20/21):** XM2d option 1
(peer independence only at a fixed wave kind; RE-087); Clef decisions gated on
implementation spread (RE-090); multi-geometry PPL rule for chunk-noisy quants
(RE-093); timing windows and one shared set per slice (AGENTS.md 9-10); model
tiers instead of families (CLAUDE.md maps them for Claude Code). Re-gates that
worked: fresh disjoint rows, bounds from the reference's and native's own
measured spread plus the truth's eager-vs-sdpa spread, written before any dump.

**Host and store state.**
- spark-b's shared store holds every approved artifact (run `ApprovalsModels`
  there); spark lacks four (`017caadc`, `95ca772e`, `9e722ce4`, `9f2cbb61`).
  spark-b lacks Clef's BF16 backbone composition (BF16 Clef tests run on spark).
- Kept staged on spark: Qwen3.8-27B MLX (MLX import test), DFlash2, Qwen3.6-35B
  MLX, Gemma 4 31B EXL3 2.5/mcg; on spark-b: Inkling-2-Mini, E4B HF and GGUF.
- Parked worktrees from before this run, unmerged, for the owner: `f17c`,
  `g6c`, `importreplace`, `stableid` (spark also holds a 56 GB copy of
  `stableid`). Small leftover scripts under `~/scratch` on both Sparks.
- Four tests sharing RE-089's legacy-stream memset pattern: audited and fixed across 9 GPU tests in RE089-AUDIT.

Sources: AGENTS.md (rules 9-13), docs/workflow-reference.md ("Keeping the pipeline full",
check cadence, long runs), docs/plan.md M3.5 (lines 162-3535), docs/model-support.md,
docs/m35-families.md, the NAS archive listing, `git worktree list`, and
`spark-job busy` on both hosts (read 2026-11-12). Anything marked **(inf)** is
my inference, not read from a doc.

Host state at writing: `spark-b` holds d3ai's exclusive queue (1 running, 4 waiting:
`d3ai-diag1`, `-quality`, `-ds-01..03`); `spark` runs `d5-new-shared` (1 of 2 shared
slots). Any shared build submitted to spark-b now waits behind d3ai's tickets.

Excluded as in flight or parked: d3ai (D3a-h residue: DeepSeek C2/C4, `fc`), d5,
tools3a, tools3b, D3b/D3c (wait for GGML v0.10.0), D3a-fa (human-authored upstream
PR only). U9 is M4 entry. D3a-f and D3a-g close with d3ai (orchestrator S, docs only).

Resource key: **C** = CPU or docs (workstation-light, or Spark `--shared`);
**F** = functional GPU (model tests; `--gpu` until tools3b's gpu-functional class
lands); **X** = exclusive timing (1% or 10% gates, nsys); **W** = workstation
RTX 3080 Ti (hostlock); **D** = download to the NAS archive.

Conflict-group key (files/kernels two slices must not edit at once):
- **FA**: GGML flash attention (`fattn-*.cuh`; ggml patches 0007/0008/0013/0017/0018/0019; `lower.cc` attention selection; `fattn_owner.cu`).
- **MMQ**: ggml patches 0004/0005/0014/0015/0016, G6c, MMQ crossovers in `measured_ranks.h`.
- **VEC**: vector/I16 products, `llmp.vecq`, `measured_ranks.h` vector ranks (d3ai's area).
- **EXL3**: `src/kernels/exl3/*`, exllamav3 patches. **D5 already edits `recon_gemm.cc` and `ggml/cublas.cc`**.
- **SPEC**: speculation scheduler, verify path, drafter outputs, `component_build.cc` lane scratch.
- **PLANKEY**: plan keys, lowering cache, captured-shape keys.
- **SAMP**: device sampling and logprob kernels.
- **IMP**: importer (`normalize.cc`, readers, transforms). Heavy path.
- **MEDIA**: `api_media.cc`, `engine::MediaKey`, media prefill orchestration, injected rows.
- **PIPE**: `EnginePipeline`, `Server::Make` registration (C8).
- **POOL**: pager, physical pool, `BackingService`, VMM. Heavy path.
- **PINS**: `runtime/approvals.cc`, `v1-ids.json`, `tests/support/v1_frozen.h`, `tests/unit/data` goldens.
- **DOCS**: `plan.md`, `model-support.md`, `CHANGELOG.md`, `m35-record.md`. Orchestrator writes these at merge.

## 1. Open items

Size: S < ~2 h with few or no GPU runs; M = about 0.5-2 days; L = multi-day, split shown.
Owner? = needs the owner under rule 3 (license/provenance permission, commit outside
standing authorization, load-bearing constraint). "plan says owner" marks items the
plan routes to the owner although rule 3 would not.

### Dependency refresh, kernels, speed

| ID | Item | Size | Res | Deps / conflicts | Owner? | Model |
| --- | --- | --- | --- | --- | --- | --- |
| D3a-close | Close D3a-f/-g/-h after d3ai | S | C | d3ai | no | orch |
| D2f (D2f-1 7531a620, 1c 7fe5b4d7, 2 b0a7bd23, 2a edbfc13a, 2b 250efe5f landed; 2c, 2d, 3 open) | EXL3 0.18-0.39x of ExLlamaV3 (D2 follow-up, also the core of "EXL3 optimization"). Split: **D2f-1** reconstruct-into-cuBLAS for large rows (prefill); **D2f-2** grouped mixed-width routed-expert kernel (TensorFold #42 study); **D2f-3** ExLlamaV3 and TensorFold speed table on Muse/Gemma4/Qwen3.8-27B EXL3 | L (3×M) | F, X | EXL3; **after D5 lands** (D5 edits `recon_gemm.cc`, `cublas.cc`). Unblocks MiMo, CP-c, Muse EXL3 C1-C12 | no | frontier (D2f-3 runs: worker) |
| RingW | Window rings sized by the window plus a bounded slack (not the chunk); chunks past it attend in sub-segments; blocks D2f-2d's larger default chunk | M | F, X | FA-adjacent (`attention.cc` Emit, `step.cc` masks, `lower.cc` host masks), MEDIA (`llm_prompt.cc` PlanRows) | no | frontier |
| K2+I2D256 | Grouped FA tile for query-head group 4 (E4B, Llama 3.2 1B) and the D256 ncols2=4 MMA instance (Clef-Flash, Qwen3.5-9B) | M | F, X | FA; after G4 (same kernel family) | no | frontier |
| G4 | `mma_common` FA accumulates P·V in F16 when F32 is asked (RE-068): quality vs truth at 32K-262K, A/B speed, then F32 default or IR-contract change + decision entry | M | F, X (long runs) | FA; first in the FA chain; may resolve F16f | no (agent logs decision) | frontier |
| F16f (done 4a8eb4eb, bda2ccea) | E2B Q8_0 PPL fails with FA on (MMA path suspect) | S-M | F | FA; after G4 | no | frontier |
| F4a | Sinks operand on `fused.owner_attention` / `flash_attn_ext.owners*` (+2.2 ms a C4 step, gpt-oss) | M | F, X | FA; after K2 | no | frontier |
| F4b | Host turnaround between decode steps (6.2-7.3 ms idle vs 4.1 ms; the C8 gap) | M | F, X | runtime step loop; touches every model's decode, so time Gemma and gpt-oss | no | frontier |
| F4c (done) | MMVQ bias/GLU MoE fusion (`mul_mat_vec_q_moe`): `GLM-4.7-Flash Q4_K_M` C1 +1.74% E2E (`f4c-ab7`, bit-exact), +9.8–25.1% `Q4_K` operator (`f4c-mrun3`), zero regressions | M | F, X | VEC; **after d3ai lands** | no | frontier |
| G5 | TF32-allowed declared precision kind for PREC_F32 roles where neutral (DSv4, Qwen3.8) | M | F, X | numerics (D-126), `cublas.cc` (**D5 conflict**), PINS; after d3ai and D5 | no | frontier |
| G6 (+G6c) | Q8_1-activation FP4 MMQ prefill within 10% of FP4 | L | X | **external: GGML v0.10.0 via D3b**; MMQ | no | frontier |
| G7/G8 | G8 batch the ~24k pool-regrowth creates after a load; G7 prove or drop per-step churn | M | F, X (swap table first-output) | POOL, heavy path | no | frontier |
| S1 | Size `kLaneScratchBytes` from need (D-102); DSpark confidence as its own output kind; `deepseek4-dspark` GGUF mapping | M | C, F | SPEC; before S1b | no | frontier |
| S1b | (= Drafter confidence calibration screen's remainder) **S1b-1** per-request/per-depth acceptance profile replacing AdaptiveDepth where no worse; **S1b-2** verify graphs keyed by total rows (per-request rows/offsets as device inputs); **S1b-3** draft and verify as two graphs for confidence drafters; re-measure C2/C4 | L (3×M) | F, X (DSpark, Qwen3.8) | SPEC, PLANKEY; after S1; after d3ai (same DeepSeek baselines) | no | frontier |
| SampSpec (done 9010714d, 09ee7107) | Sampled speculation: device-native sampled verify, measured C1/C2/C4 + M9 criterion (PIT/KS, fixed seeds) | M-L | F, X | SPEC, SAMP; after S1b-2 and T6a | no | frontier |
| J1c (done 2909680f, eef90acf) | Slot-independent plans (state addresses as inputs); re-measure joined prefill on K1; drop the 2,048-row cap if unneeded | M-L | F, X | PLANKEY (conflicts S1b-2: do J1c first or give both to one builder) | no | frontier |
| T6a (done 4d432b0f, 1d9d5017) | One device pass for sampling, logsumexp and gathered logprobs (C1/C8 on Qwen3.8, DSv4; literal-route 4K) | M | F, X | SAMP; before SampSpec | no | frontier |
| T5 (done) | Make shared-prefix checkpoint reuse eligibility deterministic (VisionServingGpu cohorts 2-3) | S-M | F | runtime `llm.cc` prefix reuse | no | frontier |
| CP | Carried perf. **CP-a** safetensors MXFP4 expert relayout at import (gpt-oss vs vLLM); **CP-b** NVFP4 attention projections on `fp8_scaled.split` (Ornith/Muse vs vLLM); **CP-c** = D2f-3; **CP-d** serving-level ExLlamaV3 harness | L | F, X; CP-d C | CP-a: IMP + layout read by MMQ, **after D3b** (inf); CP-b independent; CP-d tooling only | no | frontier; CP-d worker |
| SplitNVFP4 | Split NVFP4 experts' fast products (grouped vector decode product, block-scaled grouped GEMM over split scales); MXFP4/MXFP8 relayout of dense NVFP4 linears (carried from M3.6) | M-L | F, X | fold into CP-b (same NVFP4 projections) **(inf)** | no | frontier |
| I2BI | Per-alias batch-invariant mode (cuBLAS split-K, MMQ stream-k); F4's gpt-oss C4 contamination check first | M-L | F, X | MMQ → **after D3b**; contamination check (S, F) can run now | no | frontier |
| G6-crossovers | Re-measure vector-to-tile row boundary, `vector_rows`, gpt-oss 4,096 chunk, K1 threshold under Q8_1 | M | X | part of G6, after D3b | no | worker runs, frontier reads |

### Gemma 4, attention, audio, media plumbing

| ID | Item | Size | Res | Deps / conflicts | Owner? | Model |
| --- | --- | --- | --- | --- | --- | --- |
| VQ | D-092 row-invariant verify plans for Gemma 3 and Gemma 4 26B/31B; D256 vec attention for verify rows; measure DSv4 and Qwen3.8 MTP verify-vs-decode parity | M | F, X | `lower.cc` verify selection (FA-adjacent: after K2); SPEC | no | frontier |
| J3 | Gemma 4 joined owners beyond 8,192 ctx / 4 slots; lift `owners_alone` where quality and speed hold | M | F, X | `gemma4.cc` (MAP-G4), after VQ | no | frontier |
| F16-N (done) | F16 N2-N4 (`CheckReads` borrow, `PleLandingBound` default, `FromTensorAbsent` overload); S5 is M4 | S | C | none | no | worker |
| F16e-rest | E4B/E2B leftovers: ~~qat UD-Q2_K_XL~~ (approved 2026-11-14); w4a16 ct (imports since F11-1; gate vs vLLM owed, speed after F11-2b); E2B's other formats (after F16f); history speculation for PLE/KV-shared targets (S3g-style gate) | L (4×S-M) | F, X | IMP for F16b; after F16f | no | frontier; gate runs worker |
| P4b-mt | Read the media token id from the checkpoint (not a mapping constant) | S | C, F | MAP-G4, IMP | no | worker + frontier review |
| N2 | Full encoder-input identity for media-key reuse; `RunPrefill` backstop unreachable | S-M | C, F | MEDIA | no | frontier |
| N3 | Plan each audio clip once per request, with a test | S | C | MEDIA | no | worker |
| AudioG | Multi-sample precision spreads for audio gates; audio beside images in one model (E4B vision tower); safetensors audio tower | M (3×S-M) | F; tower: IMP | MEDIA; E4B vision tower overlaps P3b | no | spreads: worker; towers: frontier |
| I3-left | N5 media chunks as plain shapes in `Predict`; N6 host-metadata pay; N7 `last_outputs` caller; M-RoPE position input (with P3b-1); device-port injected rows (discrete) | S each; device-port M | C; device-port W | MEDIA | no | worker (N5-N7), frontier (M-RoPE, device-port) |
| MediaAPI | `ParseAudioSpeechRequest` base64 peak, transcription copy, MP4 results unspillable (with P8), `ReadSafetensorsFileHeader` only in tests | S-M | C | MEDIA; parser = heavy path | no | frontier |

### Quality, formats, API, tests

| ID | Item | Size | Res | Deps / conflicts | Owner? | Model |
| --- | --- | --- | --- | --- | --- | --- |
| F11b (done d5005e1b, cbbe4e91) | GPTQ `desc_act` and compressed-tensors `actorder=group` (act-order permutation, every quant); then C9's GPTQ decode vs its library | M | C, F | IMP (heavy path); unblocks F11 GPTQ and C9 | no | frontier |
| DL-types | Archive checkpoints carrying EXL3 3inst and GGML Q5_0/Q8_1/Q8_K/IQ1_S/IQ1_M/TQ1_0/NVFP4/Q2_0 tensors; real-tensor decode tests (C9 owed) | S + S | D, then C/F | none | no | worker |
| SelfArt (done e6717772, c70f41a9) | Self-contained artifacts: import keeps every serving input; config tokenizer/template paths are overrides; tools/tests read artifacts; reference runs stage on demand | M | C, F | IMP (safetensors reader; F7c rebase), PINS (Qwen3.8 ModelOpt/MLX re-import, store link) | no | frontier |
| CTK (done 98129ea6) | `chat_template_kwargs` on the chat route and template interpreter (Muse `reasoning_strength`) | M | C, F | public API = heavy path; **plan says owner** for the canonical Muse template (checkpoint vs GGUF); rule 3 would let the agent choose and record. Ask once, don't block: implement both, choose default after | plan says owner | frontier |
| NormFold (done) | `FoldTensors`/`ValidateFoldReceipts` flag-aware; Muse folds only flagged norms | S-M | C, F (Muse model test) | IMP, PINS (Muse NVFP4/EXL3 + Gemma 4 audio safetensors spec digest changes → re-import) | no | frontier |
| GLM-F5 | q8_0 KV refusal at planning; `trailing_layers_key` without NextN; router-id export; archive a GLM-4.7-Flash K-quant and MXFP4_MOE | M (3×S) + D | C, F, D | IMP for trailing key | no | worker (download), frontier (fixes) |
| Ornith-F2 | NVFP4 qualification (optional per-alias W8A8 FP8); C1-C12, swap, long context | M | F, X | CP-b first for useful speed numbers; MTP head = P2d | no | worker runs, frontier |
| Muse-F3 | Dialect types a prefixed `text_config.layer_types` key; NVFP4/EXL3 C1-C12, swap, long ctx | S + M | C; F, X | key: IMP; runs after CP-b / D2f | no | worker |
| I1-left | Negative `CheckMulMat` alignment test; MMVF 4-not-8 stride GPU test; iSTFT decomposed taps; `conv1d.direct` measure; `kConv3d` (with P5); cumsum/interp and LSTM `h_seq` (with P6c Kokoro) | S each | C, F | per pipeline | no | worker / frontier for kernels |
| P2a-d (done) | Qwen3.8-27B Q8_0/BF16 MTP: depth gate, greedy equality, C2/C4, plain control at 230K | M | X (long) | Qwen3.8 baselines (spark-b) | no | worker runs |
| EAGLE3-f (partial; `d2t` vocab waits) | `norm_before_fc` precedence, `target_layers` sort, `as_llama` refusal reason (done, fill1); drafter vs target `d2t` vocab check waits for archived `d2t` checkpoint or upstream read | S | C | `spec/mappings/drafters.cc`; before P2c | no | worker |
| ImgPin | Bisect commit that moved `IMAGE_PIXELS_SHA256` (3b7770ca→93356574), record, update pin | S-M | F (image gen per bisect step) | PINS; **plan says owner decision** to update the pin | plan says owner | worker bisect, frontier judgment |
| R0 | Hash-lock reference images (pip transitive deps, TTS apt); refresh baked driver copies; record espeak-ng (GPL, reference-only) under D-017 | S-M | C (docker builds on Spark `--shared`) | none | **yes: GPL tool record is a license entry** (confirm category) | worker |
| ClefSeed | Clef rebuild seed recovery (with P1b); Alibaba copyright line on `tests/support/clef_head_oracle.*` (rule 12) | S | C | P1b | rule-12 judgment (agent) | worker |
| ImpHelper | Share flattened-array parent classification (`image_pipeline.cc`, `normalize.cc`) | S | C | IMP (light) | no | worker |
| CheckTiers | `mise run check`: format, headers, cross (workstation qemu lacks `/lib/ld-linux-aarch64.so.1`), tidy (~11.4K hits). Split: **CT-1** format+headers (S); **CT-2** qemu loader (S; may need a host package, **(inf)** possibly owner sudo); **CT-3** tidy by module (L, mechanical, many small slices) | M-L | C (W under hostlock) | touches many files: run CT-3 per module only where no builder is active | CT-2 maybe | worker |
| Lint-rest (done) | `x>=N && x<=N`, `(x^N)==0`, constexpr width fns, `std::array` sizes in `llmp_boundaries.py` | S | C | none | no | worker |
| KVQ4 | `Q4_0` as a KV-cache encoding setting (carried from M3.6). **Done 2026-11-16 as a refusal:** choice, kernels (0024, `llmp.kv_decode.f16`) and plumbing landed; gate fails, `q4_0` refuses at setup; follow-up KVQ4-2 | S-M | C, F | config schema (public = heavy path) | no | frontier |
| Clef-ctx | Explicit 262,144 context refuses at setup; Clef-Flash GGUF fixed ~11 ms a request | S + M | F, X | decision runner | no | frontier |
| Tripwires | Run decode-against-prefill (KL/top-1/top-10, three-way noise floor) and sampler PIT/KS on every served family's real rollouts; declare bounds from measured baselines first | M | F (models) | after T6a for logprobs **(inf)**; no default changes | no | frontier designs bounds, worker runs |
| Pager-PE | Adopt partial eviction for ordinary serving only after a never-worse-than-full cold-switch gate (cold first-arrival now +11.9%) | L | X (swap tables, whole host) | POOL (conflicts G8), heavy path; load-bearing floor "never worse than a full swap" is kept, not changed | no (unless the floor is relaxed) | frontier |
| C7 (done 1359249b) | Remove fabricated PCM speaker embeddings and dummy codec codes from the speech reference helper; voice-cache key; refuse cloning without a bound speaker encoder | S-M | C | PIPE; before P6 | no | frontier (rule 11 correctness) |
| C9-rest | Real-weight comparisons for model-step tests (Phi-3.5, Command-R, Bonsai, Llama 4, gpt-oss, Nemotron-H, Muse); DSpark confidence-head independent reference; final support-matrix reassessment | rides on family slices; final S-M | F | each family's Q-gate; closeout | no | frontier |
| FamClose (done 2026-11-24) | Orchestrator review-and-land of F1, P2a, P2b, F2, F4, F3, F5: all 7 ticked `[x]` in `plan.md`; remaining D-142 performance gaps (`kSlower`/`kUnresolved`) and sibling-format follow-ups verified captured in `approvals.cc`, `scorecard.md`, `model-support.md`, and `plan.md` | S each (M total) | C | DOCS | no | frontier reviewer |

### Families, formats, pipelines (the big blocks)

| ID | Item | Size | Res | Deps / conflicts | Owner? | Model |
| --- | --- | --- | --- | --- | --- | --- |
| F9a (done) | Phi-3.5 + Command-R 7B real-weight Q-gate vs llama.cpp (legacy tier) | M | F, X | archived; reuse generic dense mapping | no | frontier build, worker gates |
| F9b (done; APPR-F9b-BONSAI) | Bonsai-27B Q1_0 (+Q4_1 DSpark drafter), Ternary Q2_0/PQ2_0 vs PrismML's llama.cpp fork | M | F, X | reference container for the fork (provenance record, MIT **(inf)**); `bonsai-27b-q1_0` (`230937be…`) and `ternary-bonsai-27b-pq2_0` (`3fc02885…`) approved (20/20 Q-gate + all D-085 speed cells PASS in `F9b-C1-SPEED`); DSpark Q4_1 drafter composition remains open | no | frontier |
| F9c | Rotated Hadamard Bonsai-2 (`prism.hadamard.*`) instead of refusing | M | F | new IR/kernel op; after F9b | no | frontier |
| F9d (done; APPR-F9d-GEMMA27B) | Full-weight Gemma 2 27B / Gemma 3 27B qualification (archived safetensors) | M | F, X | Gemma bounded recipes; approved (`06a4ca76…`, `208ef050…`, `F9d` `93dd3473` + `F9d-BF16-PREFILL` `e86af38f`) | no | frontier |
| F6 | Kimi-Linear-48B-A3B Q8_0 (KDA + MLA NoPE) | L | F, X | mapping exists (Spike 44); KDA kernel; archived | no | frontier |
| F7 (F7a f731dcb7, F7b 8480340f, F7c 987ef692, F7d c7db71b5 landed; F7e open) | Llama 4 Scout GGUF UD-Q4_K_XL (+NVFP4): chunked attention, top-1 sigmoid routing | L | F, X | archived both | no | frontier |
| F8 (GGUF + EXL3 2.03/3.03/4.03 done; APPR-MISTRAL4-EXL3) | Mistral Small 4 119B GGUF/EXL3 + EAGLE on MLA | L | F, X | EXL3 2.03/3.03/4.03 approved (Q-gates + 0.979x–1.069x D-085 speed vs ExLlamaV3 v1.6.6 PASS); EAGLE after EAGLE3-f/P2c | no | frontier |
| F11 (done; `APPR-F11-NEMOTRON`) | Llama 3.3 70B AWQ (+GPTQ/ct, F11-4) vs vLLM; Nemotron 3 Super 120B NVFP4 vs vLLM (`nemotron-3-super-120b-a12b-nvfp4`, `ba2b9951…`, Q-gate + 8/8 D-085 speed cells PASS) | L (2×M-L) | F, X | F11b for GPTQ; vLLM reference containers | no | frontier |
| F12 | MLX affine: serve-qualify Qwen3.8 Flash Next MLX (and 27B MLX) against TensorFold, same format | M | F, X | TensorFold pin stays until exit re-pin | no | worker runs, frontier |
| F13 | Nemotron 3.5 Super VL NVFP4 (+P2e LiLiCorr) | L | F, X | after F11's Nemotron and P3b tower work | no | frontier |
| F14 | Qwen3.8 Flash Next FP4-Local (CSF importer done) | M | F, X | Qwen3.8 baselines (spark-b) | no | frontier |
| F15 | Ripple-65B Preview | L | F, X | **external: merged llama.cpp #31692 / vLLM #65745 release**; re-pin "Preview" at bring-up | no | frontier |
| MiMo (done; APPR-MIMO-EXL3) | MiMo-V2.6-Flash-RL EXL3 2.27 bpw (+MTP, DFlash) | L | F, X | after D2f-2 (grouped mixed-width experts); EXL3 2.27 bpw approved (15/15 Q-gate + all 8 speed cells PASS); MTP/DFlash drafters open | no | frontier |
| P2c (done) | EAGLE-3 for gpt-oss (YaRN `truncate:false`, joined-tap feature input) | M | F, X | after EAGLE3-f; D3c moves YaRN `truncate` (re-touch after D3b/D3c) | no | frontier |
| P2d | Ornith MTP head (blk.40), Muse assistant/DFlash, Gemma 4 MTP drafters | M each | F, X | SPEC | no | frontier |
| A2 (done) | Stricter coding-agent acceptance (exact-byte edit with terminal LF, failing-tool recovery, no invalid tool calls) | M | F | tool-call interpreter | no | frontier |
| QFmt | Quantization-formats umbrella: speed parity vs same-format refs per format; closes when CP, D2f, F11, F12, F14 report by format | rollup S | C | those slices | no | orch |
| P3b-1 | Qwen3-VL vision tower (27 layers, 2×2 merge, interleaved M-RoPE) for Qwen3.8-27B/Ornith/Bonsai/Clef; wires I3's M-RoPE input (P3b-1a 4251451f M-RoPE and P3b-1b 3e539765 the tower landed; remaining: Ornith/Bonsai images, Clef-Omni, edits) | L | F, X | MEDIA, PIPE; unlocks P1c, P7a, P5 | no | frontier |
| P3b-2 | Other towers: Llama 4 tiles, Pixtral (Mistral 4), Muse images, MiMo, DSv4 Vision-Exp N-layout (CSF archived) | L (per tower M) | F | each after its family LLM | no | frontier |
| P5 | Video input (Gemma 4 frames, Qwen3-VL 2 fps, `kConv3d`) | L | F | after P3b-1 | no | frontier |
| P1b/P1c | Clef-Omni (Qwen3-Omni thinker + encoders) and Clef/Clef-Flash images; KEV | L | F, X | after P3b-1; ClefSeed | no | frontier |
| P6a | Qwen3-TTS (talker + code2wav; shared with Omni's), voice cache, TTFA | L | F, X | after C7; PIPE | no | frontier |
| P6b | Breeze-TTS-2 | L | F | after P6a (codec/depth decoder reuse **(inf)**) | no | frontier |
| P6c | Kokoro-82M (misaki G2P native; espeak-ng fallback in the copyleft tier, D-080) | L | F | I1 cumsum/interp/LSTM; pickle import exists | copyleft module already allowed by D-080 | frontier |
| P7a (done a2693222) | Qwen-Image edits (`/v1/images/edits`, `/sdapi/v1/img2img`) | M-L | F | reference-image tower (P3b-1 family **(inf)**); ImgPin first so the image gate is citable | no | frontier |
| P7b (Qwen-Image waves done; Ming-Image open) | Image batched waves (`n > 1` T2I IMGB + Edit waves P7b: 56.07–59.58 dB vs solo, 1.05–1.14× at 256²/512² `n=2/4`, uint64 seeds); Ming-Image-0.1-Design composition (RGBA, open: needs BailingMM2 MoE + Qwen2 connector + 5-component pipeline + reference oracle) | L | F, X | after P7a | no | frontier |
| P8 | MiniMax H3 text/image-to-video on `/v1/videos` jobs; MP4 result spill (moved from MediaAPI) | L | F | after P5/P7 phase sharing | no (license informational, D-087) | frontier |
| StoredImgSpec | Stored per-geometry image spec (with U8; carried from M3.6) | M | C, F | with P7a/P7b | no | frontier |
| IC6 | Closeout: full all-models sweep (split across both Sparks), `cpu` preset build, `check:full`/`check:spark`, TensorFold re-pin, support matrix, M3.5 record | L | X (both hosts), W | everything | commit of record only (standing auth) | frontier orch, worker runs |

### Unserved inventory (2026-11-16)

AGENTS.md rule 11: "not served" is never an outcome; each row is open until served and approved.
Sources checked 2026-11-16: model-support.md, plan.md, `src/runtime/approvals.cc`, the NAS catalog
(Present rows), `git log`. Rows above marked done landed since 2026-11-12; so did IC-8 to IC-12,
StepGap (f1a85aa4), AttnSeg (da93ea77), SelfArt-2 and P3b-1a/1b (plan text had them "in review").
Active slices: SpeedPolicy-1, KVQ4, RingW, IC-13, F8, F7e; D2f-2d is parked on RingW.
"Appr." = no `approvals.cc` entry. "New" = plan item added by INV (plan.md "Unserved-inventory items").

| Model x format / feature | Missing (numbers) | Plan item | Active | Blocker |
| --- | --- | --- | --- | --- |
| Llama 4 Scout NVFP4 | speed vs vLLM: 8K prefill 1722-1742 tok/s (-42%), C2 26.86 (-11%), C4 31.34 (-32%); 8K decode, C1 pass; one C4 request parts from solo (1.6 nats, I2); Appr. | F7 | F7d | shared NVFP4 MoE lowering |
| Llama 4 Scout GGUF UD-Q4_K_XL | vision tower (text approved in approvals.cc, 9f2cbb61, APPR) | F7, P3b-2 | none | vision tower |
| Mistral Small 4 119B (GGUF Q4_K_XL, MXFP4_MOE, EXL3 2.03/3.03/4.03, EAGLE) | GGUF and EXL3 2.03/3.03/4.03 served and approved (APPR-MISTRAL4-EXL3: 0.979x–1.069x vs ExLlamaV3 v1.6.6 across all D-085 cells; 2.03 on spark, 3.03/4.03 on spark-b); EAGLE and Pixtral tower open | F8 | none | EAGLE after P2c; Pixtral tower P3b-2 |
| Kimi-Linear-48B Q8_0 | imports & runs greedy (46.52 tok/s, +0.797% PPL sanity, F6-KIMI); full Q-gate & speed gate open | F6 | none | full Q-gate + speed gate |
| Qwen3.5/3.6 (4B NVFP4 GGUF, 35B-A3B MLX; 9B, 27B not archived) | no real-weight comparison | Q35 (new) | none | F12 for MLX; download |
| Qwen3.8-27B EXL3 4.0/3.0, FP8, NVFP4, MLX 4-bit | no gate, Appr. | F10a, F11c (new), F12 | none | D2f-3, F7d, F12 |
| Qwen3.8 Flash Next FP4-Local, CSF-QAD, EXL3 3.05, Q3_K_XL | imported only; Appr. covers modelopt, mlx, IQ3_XXS | F14, D2f-3 | none | spark-b baselines |
| Ornith NVFP4, BF16 | slower than vLLM at 8K prefill; Appr. | CP-b, Ornith-F2 | none | CP-b |
| Muse Glimmer 30B NVFP4 | 8K prefill -65.7%; Appr. | CP-b, Muse-F3 | none | CP-b |
| Muse Glimmer 30B EXL3 4.0 | decode 0.93x ExLlamaV3 at 8K, 0.93-0.95x at 1K/C1-C4 (passes D-085 after D2f-1d) | D2f-1c | none | none |
| Gemma 4 26B-A4B EXL3 | decode 0.96-1.04x ExLlamaV3 (D2f-2c done); prefill 0.12-0.46x past 8,192 ctx (D2f-2d); Appr. | D2f-2c, D2f-2d | RingW, then D2f-2d | RingW |
| Gemma 4 31B EXL3 (five rates), 31B decode | decode 0.93x ExLlamaV3 at 8K, C1 0.94x, C2 0.906x, C4 0.891x (D2f-1d); no gate, Appr. | G4-31 (new), D2f-3, D2f-1c | none | C2/C4: per-kernel diff vs ExLlamaV3 (rule 13) |
| Gemma 4 NVFP4 (26B, 31B), w4a16-ct, MXFP4_MOE, QAT, BF16 | 26B NVFP4 (`nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`) approved (`gemma-4-26b-a4b-nvfp4`, `de8e5b24…`, `APPR-G4-NV-26B`: 8K prefill 0.912x, decode 1.283x, C1/C2/C4 1.308x/0.985x/0.943x vs vLLM, 3/3 Q-gate + 4-slot 0.0); 31B NVFP4 (`nvidia/Gemma-4-31B-IT-NVFP4@4135a98a`) approved (`gemma-4-31b-it-nvfp4`, `52782f78…`, `APPR-G4-31B-NVFP4`: 8K prefill 0.931x, decode 1.010x, C1/C2/C4 1.024x/0.979x/0.930x vs vLLM, 3/3 Q-gate + 4-slot 0.0); w4a16-ct, MXFP4_MOE, QAT, BF16 no gate | G4-31 (new) | none | F7d |
| Gemma 4 12B family | no mapping or gate | G4-12 (new) | none | P2d for MTP |
| Gemma 4 E2B/E4B rest, Gemma 2/3 full weights | w4a16-ct gate vs vLLM; E2B others; Gemma 2/3 27B BF16 approved (`06a4ca76…`, `208ef050…`, `APPR-F9d-GEMMA27B`) | F16e-rest, F9d (done) | none | F11-2b |
| Gemma/Qwen drafters, MTP (Ornith, Muse, Gemma 4, Qwen3.8-27B Q8_0/BF16) | not imported or short gate only | P2a-d, P2d | SpeedPolicy-1 (policy) | SPEC |
| Bonsai Q1_0, Ternary; Bonsai-2 Hadamard | no real-weight comparison; Hadamard refused | F9b, F9c | none | PrismML container (Phi-3.5 and Command-R 7B Q8_0 served: F9a) |
| Nemotron 3 Super NVFP4 (done; `APPR-F11-NEMOTRON`), 3.5 Lightning; Bolt-74B; Super-VL | 3 Super approved (`ba2b9951…`); Lightning/Super-VL import only; Bolt no item before INV | F11 (done for 3 Super), NB (new), F13 | none | vLLM containers |
| Llama 3.3 70B AWQ, GPTQ, ct, NVFP4 | C4 0.87-0.91 of vLLM (AWQ 20.62 vs 22.70 = 0.908; GPTQ 19.93 = 0.883); Appr. | F11 | none | C4 step GPU span |
| Llama 3.3 FP8-dynamic, Llama 3.1 70B | no gate; 3.1 not archived | FAM-OPT (new) | none | download |
| GLM-4.7-Flash MXFP4_MOE, Q4_K_M; q8_0 KV | quants unmeasured; q8_0 KV refused at planning | GLM/F5, KVQ4 | KVQ4 (Q4_0 only) | MLA latent q8_0 |
| gpt-oss-120b EXL3; safetensors MXFP4; gpt-oss-20b | EXL3 refuses (2,880 padded to 2,944); safetensors prefill -58..62%, decode -11..13% vs vLLM; 20b unserved; C12 decode -11.5% | GO (new), CP-a | none | none |
| EAGLE-3 drafters (gpt-oss, MiniMax, Mistral, North) | every import refuses (YaRN `truncate:false`, joined-tap input) | P2c, EAGLE3-f | none | D3c |
| MiMo-V2.6-Flash-RL, Ripple-65B | MiMo-V2.6-Flash-RL EXL3 2.27 bpw approved (`mimo-v2.6-flash-rl-exl3`, `24ee7041…`); Ripple-65B archived | MiMo (done for EXL3), F15 | none | Ripple: upstream release |
| MiniMax-M2.7, Laguna-S-2.1, Step-3.7-Flash, Ling-3.0-flash, North-Mini-Code, Mistral Medium 3.5, Mistral-7B, TriLM | no mapping or gate | FAM-OPT (new) | none | none |
| GLM-5.3 Flash, DSv4.1 Flash EXL3, DSv4 Vision-Exp | need two Sparks | M4 | none | M4 |
| Vision towers: Qwen3-VL for Ornith, Bonsai; Llama 4, Pixtral, Muse, MiMo, DSv4 | Qwen3.8-27B tower landed (3e539765); others missing | P3b-2 | none | each LLM |
| Video input | Gemma 4 26B-A4B only; 31B count clip blind | P5 | none | P3b-1 |
| Audio input, `/v1/audio/transcriptions` | Gemma 4 E4B & Whisper-large-v3-turbo Q-gated (0.0000 WER vs HF, WH); Whisper exclusive D-085 speed gate open (needs decoder KV cache) | AudioG, WH (Q-gate done; speed open) | none | decoder KV cache |
| Clef-Omni; Clef BF16 big images, Clef-Flash Q8_0 text; Clef-Flash image time | refused; fail; image records 1.3-1.6x references | P1b, P1c | none | Qwen3-Omni encoders |
| Qwen3-TTS 1.7B (3 variants), 0.6B Base, Breeze-TTS-2, Kokoro | 0.6B CustomVoice (P6a-2g/2h), Breeze-TTS-2 (P6b: 0.0% WER, 2.30x functional), Kokoro-82M (P6c: 0.0% WER, 2.36x functional) Q-gated; `kSpeech` approval schema & exclusive `--gpu` timing open | P6a, P6b (Q-gate done), P6c (Q-gate done) | none | speaker encoder / `kSpeech` approvals |
| Image edits, `n>1`, Ming-Image; FLUX.2-klein-9B, ideogram-4-fp8 | refused 400 / import only | P7a, P7b, IMG2 (new) | none | P7a |
| Video generation (MiniMax-H3, LTX-2.5) | `/v1/videos` refuses all | P8 | none | P5/P7 |
| EmbeddingGemma-2, embeddings route | `/v1/embeddings` Q-gated (0.999994–0.999998 cos vs HF FP32, EMB); speed gate vs HF open | EMB (Q-gate done; speed open) | none | speed gate |
| Q4_0 KV mode | not a setting | KVQ4 | KVQ4 | none |
| Gemma mixed-ring long prefill, verify plans | ring/joint gaps; Gemma 4/3 verify not row-invariant | D2f-2d, VQ | RingW | FA group |
| DSpark confidence head, drafter calibration, HDraft | open items | C9-rest, S1b, HDraft | SpeedPolicy-1 | SPEC |
| Approvals reconciliation | Gemma 4 EXL3, Muse/Ornith NVFP4/EXL3, Llama 3.3 formats lack entries | APPR (new), C9-rest | none | per family |

## 2. Lanes

Four builders plus the orchestrator. Host roles: **spark-b = timing host for the
DeepSeek/Qwen3.8/gpt-oss baselines; spark = build/functional host, which also runs
Gemma/E4B/Muse/GLM timing in short windows.** At most one exclusive-timing slice per
host. Workstation: hostlocked `--gpu` discrete tests and light work only.

| Lane | Builder | Timing host | Theme |
| --- | --- | --- | --- |
| A | frontier | spark-b | DeepSeek/Qwen3.8 numerics and speculation; takes D3b when v0.10.0 ships |
| B | frontier | spark | GGML flash-attention chain and Gemma 4, then EXL3 |
| C | frontier (with worker executors) | both, short windows | LLM families and import |
| D | frontier | spark (functional) | C8 pipelines: towers, decision, TTS, image, video |
| Filler | worker executors, spawned by the orchestrator | shared slots only | S pool below; gate and harness queues for A-D |

## 3. Queues per lane (in order; → = hard edge)

**Lane A (spark-b timing)**
1. d3ai (in flight) → D3a-close (orch).
2. G5. Needs d3ai landed and **D5 landed** (`cublas.cc`).
3. S1 → S1b-1 → S1b-2 → S1b-3 → HDraft (history drafts beside a drafter, across turns and requests; needs S1b's acceptance profile). Do J1c first or in the same builder, since S1b-2 and J1c both change plan/graph keys (PLANKEY).
4. T6a. It can run in Lane C if A is busy, but must land before step 5.
5. SampSpec.
6. P2a-d gate runs (worker), F14, F12 timing. These are fillers for spark-b's queue between A's gates.
7. **Pre-empt when GGML v0.10.0 ships:** D3b (prep in `llmp-wt/d3b`, base 57c3bc88; rebase onto current main) + G6/G6c → D3c → G6-crossovers → I2BI → CP-a.

**Lane B (spark timing, after D5's Gemma gate)**
1. D5 (in flight) finishes its matched Gemma gate on spark.
2. G4 → F16f → K2+I2D256 → F4a. All FA, so one builder and one patch series. Allocate the GGML patch numbers at merge.
3. VQ → J3 (MAP-G4).
4. F16e-rest.
5. D2f-1 → D2f-2 → D2f-3/CP-c. Starts only after D5 lands (EXL3/cuBLAS files). Then MiMo (or hand MiMo to Lane C).
6. F4b and G7/G8 if A or C has not taken them.

**Lane C (families and import)**
1. FamClose reviews (orch, start now; read-only).
2. F11b → F11 (Llama 3.3 AWQ/GPTQ, Nemotron 3 Super).
3. F9a → F9b → F9d → F9c.
4. NormFold + Muse-F3 key, then CTK (heavy path).
5. CP-b (+SplitNVFP4) → Ornith-F2 NVFP4, Muse-F3 NVFP4 runs.
6. F6 Kimi → F7 Llama 4 Scout → F8 Mistral Small 4 (EXL3 pack after D2f; EAGLE after EAGLE3-f) → P2c → P2d → F13 (after P3b-1 and F11 Nemotron) → MiMo (if B has not).
7. F15 Ripple when a merged reference release exists. Check at each integration checkpoint.

**Lane D (pipelines / C8)**
1. C7 (small; clears the rule-11 debt first).
2. P3b-1 (Qwen3-VL tower + M-RoPE; folds I3's M-RoPE item).
3. P1b/P1c Clef-Omni and Clef images (+ClefSeed, Clef-ctx).
4. P6a Qwen3-TTS (shares the talker/code2wav with Omni) → P6b → P6c.
5. ImgPin (filler, before P7) → P7a → P7b (+Ming, StoredImgSpec).
6. P5 video input → P8 MiniMax H3 (with the MP4 result spill).
7. AudioG towers, P3b-2 towers as each family LLM lands in Lane C.

Lane D is the critical path (8+ L items) **(inf)**. When B finishes the FA chain, move
one TTS or video item to a second pipeline builder rather than starting more kernel
work, keeping four builders.

**Landed 2026-11-12/13** (plan.md holds each item's status): D5, fill1, tools3a, fail-fast, F11b-1,
fill2, tools3b, C7, F11b-2, fill3 (N3, N5, N6; N7 closed), D3b, D3a-h, MediaAPI (MP4 spill moved
to P8), D3a-i, G5, P3b-1a, D3a-j, P3b-1b, S1, IC-2 fixes, tools4 (spark-job backfill, deployed), PScope, J1c, xbuild (tools/cross-run), P1c, S1b-1, S1b-2, G4 (one orchestrator-accepted Clef exception). Also landed: VEncFA (measured, not adopted), F11-1, F11-2c, S1b-3, HDraft-a, K2+I2D256, VQ. In flight: F11-2a, HDraft-b, MediaIn. Planned: MediaIn, DocIn, HDraft. Reopened: G6c
(rewrite on b12318). New: F11b-3.

**Integration checkpoints** (full shared `-LE 'models|timing'` set on the merged tree):
- **IC-1:** after d3ai, D5, tools3a and tools3b land. Afterwards every timing baseline is post-D5.
  *Passed 2026-11-13 on main f2339d8a (spark-b, job `ic1`): 4,744/4,744, none skipped; one
  `DISABLED_` timing benchmark not run by design. It also covers D3b (landed f41c6748).*
- **IC-2:** after D3a-i, G5, P3b-1a, D3a-j and P3b-1b. *Failed 3 of 4,768 on main 3e539765
  (spark-b, job `ic2`): `merge.spatial` (P3b-1b) missing from the component catalog's CPU and GPU
  recipes, and G5's `product.tf32` site on `attention.gdn` lacking the sigmoid-gate condition its
  sibling sites carry. Fixed in slice ic2fix (the catalog recipes also cover the P3b-1b
  options: paired `conv.spatial`, resized `embedding.position` both corner conventions,
  `rope.spatial` vision/qkv, `merge.spatial` both orders); then 4,768/4,768 on the fixed tree
  (spark-b, job `ic2fix-3`), none skipped; one `DISABLED_` timing benchmark not run by design.
  Qwen3.8 GGUF's frozen heads, state and spill pin unchanged (`ic2fix-pin`).*
- **IC-3:** after S1, IC-2 fixes, tools4, PScope and J1c. *Failed 3 of 4,772 on J1c's merged tree
  (main 963e3bf1 + J1c; spark-b, job `ic3`): routed and selected-expert lowering refused by J1c's
  new descriptor check. Fixed (the routed workspace tail records no descriptor), then 4,772/4,772
  (job `j1c-ic3fix`); one `DISABLED_` timing benchmark not run by design.*
- **IC-4:** after S1b-1, P1c, xbuild, S1b-2 and G4. *2026-11-14 on main cb410f9c (G4's merged tree;
  spark, job `g4-merge`): 4,777/4,777 shared, then FrozenDigests, GGML attention ops, VerifyEquivalence
  and DecisionServing 96/96; one `DISABLED_` timing benchmark not run.*
- **IC-5:** after VEncFA, F11-1, S1b-3 and K2. *2026-11-14 on K2's merged tree (spark, job `ic5`): 4,787/4,788
  shared and 98/99 FrozenDigests, attention and model tests; the one failure was K2's stale
  `CommonMmaGroupsEightQueryHeadsForGptOssPrefill` expectation (ratio 4 now takes the 4-head tile),
  fixed, then GgmlExtOpsTest 94/94 (job `k2-fix`).*
- **IC-6:** after F4a, F11-2a and MediaIn. *2026-11-14 on MediaIn's merged tree (spark, job `ic6`):
  4,827/4,827 shared, then FrozenDigests, GGML attention ops, Vision and Audio serving 96/96; one
  `DISABLED_` timing benchmark not run.*
- **IC-7:** after VQ, xdav1d, P5, DocIn-1, CatFlake, J3, DocIn-2a and HDraft-b. *2026-11-14 on main
  9a629eda (HDraft-b's merged tree): 4,849/4,850 shared (spark, job `ic7`; the one skip is the
  core-profile `MediaDecode` case), then 46/46 Gemma 3/4, verify-equivalence, history-row, vision
  and Qwen3.8 models tests (spark-b, job `ic7b-models`; the two video-prompt G4 cases skip by design
  while P5 refuses video). One `DISABLED_` timing benchmark not run. HExp (dd7d8ca2) and DocIn-2b
  (7c5f657f) landed after it with their own shared-set runs.*
- **IC-8:** after HExp, DocIn-2b, T6a-1, F16e, P6a-1, D2f-1, T6a-2, P6a-2a, P6a-2b and F11-2b.
  *2026-11-15 on main 42739f1d: 4,893/4,894 shared (spark-b, job `ic8`; the one skip is the
  core-profile `MediaDecode` case; two `DISABLED_` timing benchmarks not run), then 83/85 models
  tests (spark, job `ic8-models`: Gemma 3/4, verify, history rows, vision, audio, Qwen3.8, DeepSeek,
  dense decoders, EXL3, M35 real weights, hidden export, TTS; the two G4 video-prompt cases skip by
  design). The spark-job page-cache drop (fc434ea4) and PCache (06746a9a) landed after it.*
- **IC-9:** after PCache, T6a-3, P6a-2c, SampSpec-1, P6a-2d, F16f-q, CTK, D2f-2a, FILL4, P6a-2e,
  P5b, D2f-2, F16f-a and DGPU. *2026-11-15 on main 8c31b5ad: 4,932/4,932 run in the shared set
  (spark-b, job `ic9b`; the core-profile `MediaDecode` case skips at gtest level; two `DISABLED_`
  timing benchmarks not run), then 91/91 models tests (spark, job `ic9-models3`, 2h03m; the two G4
  video-prompt cases skip by design with `LLMP_VIDEO_G4` unset).*
- **IC-10:** on main 3d8e7c45 (after DevThresh, F7a, P6a-2f, Flake2, DocIn-2c, FILL5):
  4,943/4,943 shared (spark-b, job `ic10-shared`; 1 profile skip, 3 disabled Timing);
  263/265 models (spark, `ic10-models`, 4h12m). `DecisionServingGpu` failed once at 626 s and
  passed 14/14 on rerun (unexplained, watch); `VisionServingGpu.PdfPagesReachTheModelAsImages`
  fails without its reference-page environment (DocIn-2c), fixed by DocIn-2d.
- **IC-11:** on main 9cfecafc (after P6a-2g, T6a-4, F11-2d, F7b): 4,959/4,959 shared (spark-b,
  `ic11-shared`; 1 profile skip, 3 disabled Timing); 266/267 models (spark, `ic11-models`, 2h46m).
  The one failure is again `VisionServingGpu.PdfPagesReachTheModelAsImages` (reference-page
  environment, DocIn-2d); `DecisionServingGpu` passed. The 3 skips are F12's opt-in proofs
  (by design).
- **IC-12:** on main d600d42c (after DocIn-2d, FILL8, FILL9, FILL10): 4,962/4,963 shared (spark-b,
  `ic12-shared`; 1 profile skip, 3 disabled Timing); 267/267 models (spark, `ic12-models`, 2h43m of
  tests). `VisionServingGpu` passes with no extra environment (DocIn-2d). The one shared failure,
  `ImportModelOptDrafterTest.ReadsAStrictAscendingDraftHeadList`, was a -j6 race (four tests wrote
  the same `ids.txt` in a shared `TempDir()`); it passed alone 3/3, and the tests now write one
  directory each. The 3 models skips are F12's opt-in proofs (by design).
- **IC-13:** on main 987ef692 (after StepGap, FILL11, FILL12, FILL13, D2f-1c, SelfArt, SelfArt-2,
  F7c): 4,981/4,981 shared (spark-b, `ic13-shared`; 1 profile skip, 3 disabled Timing); 267/267 models
  (spark, `ic13-models`, 2h43m of tests). No failures. The 3 models skips are opt-in proofs (two F12
  confined ModelOpt proofs, the MLX 106 GB publication half); no importer test hit a "stage with" skip.
- **IC-3..n:** every 3-5 landed slices.
- Immediately **before and after D3b**, which lands alone, then D3c alone.
- IC6 at closeout.

## 4. Filler pool (S; CPU or short functional; take whenever a builder waits)

Pure CPU or docs (Spark `--shared` or workstation-light). Triaged in FILL5 (2026-11-15); the rest of the
earlier list is done (F16-N, N3, I3-left N5/N6/N7, EAGLE3-f except the `d2t` vocab check, ImpHelper, Lint-rest,
CT-1, ClefSeed copyright line, GLM-F5 `trailing_layers_key` and the q8_0-KV configuration refusal, Muse-F3
`layer_types` key, S1's lane sizing):
- P4b-mt: reading `media_token` from the checkpoint changes the Gemma 4 spec, so it re-pins `approvals.cc`
  (orchestrator-owned) and touches the importer's auxiliary tokenizer keys: an IMP/MAP-G4 slice, not a filler.
- EAGLE3-f vocab check: waits for an archived `d2t` checkpoint or a pinned upstream read.
- CT-3 tidy, one module per filler, only in modules no builder is touching. Done: catalog, config, format
  (FILL5; `ids.h`, `node_config.h`), pdf and speech (FILL6), chat (FILL7), cli (FILL8), tokenizer (FILL9), providers (FILL10; `cuda/` not in the cpu database, untidied), memory (FILL11; already clean, no change), model, platform, scheduler and base (FILL12), artifact (FILL-ARTIFACT; 14 findings across 6 files), engine (FILL-ENGINE; 410 findings across 54 files), spec (FILL-SPEC; 448 findings across 22 files), runtime (FILL-RUNTIME; 631 findings across 60 files), ir and execution (FILL-IR-EXEC; 147 findings across 22 files), components (FILL-COMPONENTS; 686 findings across 32 files). Left: the modules by size: kernels, planner, import.
- KVQ4 config parsing half: not a filler (the `q4_0` choice must reach `attention.cc`, `state_encoding.cc` and
  the settings together; the GGML KV kernels already take Q4_0). Run it as the KVQ4 slice.
- QFmt coverage-by-format table update (orch)
- List the old U7 worktrees (`llmp-m35-u7*`, `llmp-u7a-*`, the two prunable `/tmp` ones) for the owner, per rule 8

Downloads and staging (worker; hostlock; never stage onto a host while it runs a timing gate):
- DL-types
- GLM-4.7-Flash K-quant + MXFP4_MOE
- gemma-4-26B MXFP4_MOE **(inf: not in the archive listing)**
- Stage gpt-oss-20b, Kimi, Llama 4 Scout, Mistral Small 4 and Nemotron 3 Super to spark ahead of Lane C

Short functional (one model test or a handful of runs):
- I1-left tests
- T5
- gpt-oss C4 contamination check (I2BI's first step)
- ImgPin bisect (each step is one image generation)
- AudioG multi-sample spreads
- R0 hash lock (docker builds as `--shared`)
- Tripwire harness runs on already-served families once bounds are declared

**Cross-model slices XM1-XM9 (owner, 2026-11-18; [plan](plan.md)).** Conflict edges:
F7f, FP8P → XM1 (activation quantization); FP8P, Q35-C7 → XM4 (product input paths);
MLA-MHA2 → XM2 (attention capability and tiles); XM1 before XM4 where both touch input
quantization; F7e → XM7. XM3, XM5, XM6, XM8 and XM9 have no open predecessor. At most two
timing-heavy XM slices run at once, so exclusive time stays available for gates.

## 5. Deadlock and hazard notes

1. **D5 vs everything that times.** D5 changes the SDK identity. SDKs live side by side under `~/.local/share/llmp/sdk/<identity>`, so other worktrees keep building until they rebase.
   - A matched gate must never span D5: both arms on one SDK.
   - d3ai's gate against v0.6.0 must finish on the pre-D5 SDK. Land D5 **after** d3ai's gates, at IC-1.
   - D5 also edits `recon_gemm.cc` and `cublas.cc`. D2f and G5 start only after D5 lands.
2. **D3b (GGML v0.10.0) vs FA/MMQ/VEC work.** The release bump rebases every ggml patch.
   - Land FA-chain patches before D3b starts, and have D3b re-derive whatever is on main then.
   - Do not start new MMQ work (G6, G6c, I2BI's stream-k, CP-a) before D3b. They would be re-derived twice.
   - D3c renumbers `GGML_OP` and re-freezes records. Land it alone, directly after D3b, with nothing else touching PINS.
   - When v0.10.0 ships, D3b pre-empts Lane A's queue. Lane A's in-progress slice parks at a buildable checkpoint, never mid-gate.
3. **Frozen pins race (PINS).**
   - d3ai, D5, G4, G5, K2, NormFold, I2BI, D3b, D3c and CP-a can all move digests.
   - Rule: a slice re-records pins only after rebasing onto the latest main and after its own gates pass. Only one pin-moving slice lands per merge.
   - Any slice in review when another pin-mover lands rebases and re-verifies its pins: it does not reuse the earlier recording.
   - The orchestrator owns merges of `approvals.cc`, `v1-ids.json` and `v1_frozen.h`.
4. **Exclusive queues starve builds.** Shared jobs arriving after a waiting exclusive ticket wait for it.
   - Never send a builder's shared build to spark-b while d3ai (or Lane A) has queued `--gpu` jobs. Build on spark and queue only the timing pair on spark-b.
   - A timing job needs a build on its own host, so submit that host's shared build immediately before the gate ticket.
   - Until tools3b's gpu-functional class lands, model tests are `--gpu` and block spark's shared slots. Keep them short and batch them.
5. **One exclusive-timing slice per host.**
   - Lane B's timing and Lane C/D's model gates share spark: B's gates have priority; C/D queue short functional jobs between them.
   - Lane C's speed gates for DeepSeek/Qwen-family rows go to spark-b between Lane A gates.
   - Staging or copying checkpoints onto a host running a 1% gate perturbs it (disk/NUMA). Stage only to the non-timing host. Thermal soak also skews gates (memory note): run sensitive gates first after idle.
6. **Shared-file conflicts.**
   - FA: G4, F16f, K2, I2D256, F4a and VQ belong to one builder. VQ touches verify selection in `lower.cc`.
   - SPEC/PLANKEY: S1, S1b, J1c and SampSpec run in order in Lane A.
   - SAMP: T6a goes before SampSpec.
   - MEDIA: N2, N3, P4b-mt, I3-left, MediaAPI, AudioG and P3b-1 must not run in parallel. Bundle the small ones into one filler slice.
   - MAP-G4: J3 and P4b-mt.
   - IMP: F11b, NormFold, F16b, GLM trailing key and CP-a are all heavy-path import work. Run at most two at once, in different files.
   - POOL: G8 and Pager-PE run serially, each with an adversarial review.
   - DOCS: builders put status in handoff notes, and the orchestrator edits plan.md, model-support.md and CHANGELOG at merge. This removes the commonest merge conflict.
   - GGML patch numbers are assigned at merge (G6c already must renumber past 0019).
7. **External waits, never blocking a lane:**
   - GGML v0.10.0 (D3b, D3c, G6, G6c, I2BI-MMQ, CP-a, G6-crossovers)
   - merged Ripple references (F15)
   - the human-authored D3a-fa upstream PR
   - TensorFold re-pin only at exit (IC6)

   Check them at each checkpoint, and keep parked worktrees (`llmp-wt/d3b`, `llmp-wt/g6c`) untouched.
8. **Owner items.** Settled 2026-11-12: R0's espeak-ng is approved as a
   reference-only GPL tool; ImgPin's update is delegated (explained change plus a
   passing image quality gate); CTK uses each artifact's GGUF-embedded Muse
   template. D-130's drafter clause was already accepted (2026-11-06, "Keep
   drafter FP4"). Still open: CT-2, if a host package needs sudo **(inf)**.
9. **Checkpoint failure handling.** If an IC fails, bisect across the slices since the previous IC before more land. Pausing merges must not pause builders; they keep working in their worktrees.
10. **Ten-minute rule.** Long-context gates (G4 at 262K, P2a at 230K, F14) are needed now, so they run, each with its expected time and reason in its first log line. Batch them so one model load serves several rungs.

## 6. Worker vs frontier models

**Worker model (mechanical):**
- downloads and staging
- gate, harness and rerun queues (D2f-3, P2a-d, F12, Ornith/Muse C1-C12, AudioG spreads, Tripwire runs, G6-crossovers)
- the ImgPin bisect
- R0 hash lock
- CT-1, CT-3 tidy and Lint-rest
- F16-N, N3, I3 N5-N7, EAGLE3-f, ImpHelper
- worktree cleanup lists
- the DOCS drafts the orchestrator then edits
- triage of Spark logs

**Frontier model:**
- every kernel slice (FA chain, D2f-1/2, F4a/c, CP-a/b, SplitNVFP4, G6, D3b, I2BI)
- numerics and IR contracts (G4, G5)
- scheduler and graph keys (S1, S1b, J1c, SampSpec, T6a, F4b)
- heavy-path slices (F11b, CTK, MediaAPI, N2, KVQ4, G7/G8, Pager-PE)
- every new family and pipeline (F6-F15, MiMo, P-slices)
- C7 and C9 judgments
- FamClose reviews and every adversarial review

## 7. Suggested first moves (today)

- **spark-b:** leave d3ai's queue alone.
- **spark:** D5's shared work continues. Start Lane C's F11b build there (`--shared`, one slot) and Lane D's C7 (CPU).
- **Orchestrator:** FamClose reviews (read-only); spawn one worker executor for DL-types, the GLM downloads and the U7 worktree list.
- **Lane B:** start G4's code and quality harness now (CPU and build only), and queue its first exclusive run after D5's Gemma gate on spark.
- **Lane A:** write S1's lane-scratch sizing (CPU) while d3ai finishes; start G5 at IC-1.
