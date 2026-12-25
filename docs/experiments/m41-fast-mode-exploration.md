<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4.1 Part D — Cross-GPU Fast-Mode Exploration Matrix

**Date:** 2026-12-25 · **Source:** `37731cc0c` (discrete GPUs), `e411424a9` (GB10 Sparks)  
**Scope:** Empirical screening of runtime quantization, precision, vision, DiT-step, and companion-quant knobs across `sm_86` (RTX 3080 Ti, 12 GiB, 850 GB/s), `sm_89` (RTX 4080 SUPER, 16 GiB, 714 GB/s), and `sm_121a` (DGX Spark GB10, 128 GiB unified, 235 GB/s, `kHwFp4 | kBlockScaledMma`).  
**Rule:** Zero modification to thinking/reasoning parameters (`enable_thinking`, `reasoning_effort`, `thinking_budget_tokens`). Exploration screening only; no D-142 qualification claim.

## Executive Summary & Recommendation

Across **10 models**, **8 structural families (`F1`–`F8`)**, **1K–32K contexts**, **C1 and C4 concurrency**, and **>3,000 interleaved ABBA runs + 190+ teacher-forced quality evaluations**, **no runtime precision/KV/recurrent/indexer knob delivered a consistent, generalizable speedup inside acceptable quality bounds**:

1. **Runtime W4A4 (`fp4_activation_encoding="fp4"`):** On GB10 (`kHwFp4`), ModelOpt NVFP4 checkpoints (`Llama-3.1-8B-Instruct NVFP4`, `Nemotron-3.5-Decision-8B NVFP4`, `Qwen4-35B-A3B NVFP4`) **already dispatch W4A4 by default** (`Nvfp4GroupedGemmGluQuantKernel` / `prepared_fp4_gemm.nvfp4.scale_atoms` confirmed via `nsys` and debug plans). Explicit `"fp4"` is a bit-identical no-op (`0.999–1.003×`, `0.000 ΔNLL`, `100%` top-1) on GB10 and falls back cleanly on `sm_86`/`sm_89`.
2. **Runtime KV-cache quantization (`q8_0`, `fp8`, `q4_1`, `q4_0`, `nvfp4`):**
   - **Discrete GPUs (`sm_86`, `sm_89`, 1K–8K):** Zero candidates cleared `1.10×` across both phases. `q8_0` was near-lossless (`≤0.2%` ΔPPL) at `0.82–1.07×`; `fp8` and 4-bit KV regressed C4 decode to `0.37–0.75×`, and 4-bit KV degraded PPL by `+2.7–7.5%`.
   - **GB10 (`sm_121a`, 1K–32K):** Mixed and phase-conflicting:
     - `q8_0` consistently regressed prefill (`0.43–0.89×` at 8K–32K) even when C4 decode improved (`1.18–1.60×`), leaving net wall slower (`0.75–0.91×`).
     - `fp8` was flat on `GLM-5.3` MLA (`0.99–1.00×`), improved C1 decode at 32K on `Qwen3-8B` (`1.19×` decode / `0.94×` prefill, `+0.36%` ΔPPL; regressed to `0.94×` at C4) and C4 decode at 8K–16K on `Qwen4-35B-A3B` (`1.33–1.63×` decode / `1.04–1.05×` net wall; regressed to `0.91×` at 1K C4), and regressed 32K decode on `Llama-3.1-8B` (`0.73–0.79×`) and `Nano-9B` (`0.76×` C4).
     - 4-bit KV (`q4_1`, `q4_0`, `nvfp4`) incurred large quality loss (`+2.7%` to `+9.8%` ΔPPL, `80–89%` top-1) while still regressing C4 decode (`0.69–0.95×`).
3. **Recurrent state (`recurrent_state_encoding="f16"` vs `"q16_0"`):** Flat across `Nemotron-Nano-9B-v2` (Mamba-2), `Qwen4-35B-A3B` (GDN), and `GLM-5.3-Flash` (KDA) (`0.96–1.02×` wall).
4. **DSA sparse indexer (`indexer_precision="fp4"`):** On `GLM-5.3-Flash EXL3 2.5bpw`, FP4 indexing **regressed** wall throughput to `0.825×` (8K C1), `0.720×` (8K C4), `0.679×` (16K C1), and `0.546×` (16K C4).
5. **Vision (`detail: "low"` + `image_reduced_decode=true`):** Delivered `5.31×` (`sm_89`), `6.25×` (`sm_86`), and `9.26×` (`sm_121a`) warm TTFT on `Gemma-4-E2B-it` (`12/12` simple VQA), **but** OpenAI Chat/Responses callers already control `detail: "low"` directly, and silently overriding `detail` risks breaking OCR/small-object tasks.
6. **DiT steps (`FLUX.2-klein-9B`, distilled 4 → 2 steps):** `1.77–1.78×` wall speedup (`2.09s → 1.17s`), but SSIM dropped to `0.622–0.847` (PSNR `15.5–18.2 dB`), and callers already pass `steps` directly.
7. **Companion quant pairing:**
   - `Nemotron-3.5-Decision-8B` BF16 → NVFP4: `1.49–1.85×` wall speedup with `|Δscore| ≤ 0.0035`. Because NVFP4 already passes our full quality gate (`kQualified` in `src/runtime/approvals.cc`), using NVFP4 directly is better than pairing.
   - `Qwen4-35B-A3B` Official FP8 → RadixArk NVFP4: `1.29–1.34×` prefill and `1.06–1.07×` decode at C1 (`1.13–1.27×` wall, `ΔPPL -0.18% to -0.23%`), `1.16×` wall at 1K C4, but `0.83×` decode at 8K C4 (`1.04×` wall).

**Recommended policy (pending owner sign-off):**
- Keep **automatic runtime-knob fast mode as an honest no-op / no-alias default** across `sm_86`, `sm_89`, and `sm_121a` (no automatic KV/recurrent/indexer/vision-detail/DiT-step overrides).
- Keep the already-landed M4.1-D1 protocol surface (`service_tier`, `speed`, truthful echo, `<model>-fast` companion alias) gated strictly on **explicit operator-configured companion quant pairings** (or future verified lossless/bounded fast paths that clear our gate across both phases).
- Separately consider enabling `image_reduced_decode` automatically only when a caller *already* requests `detail: "low"` (which added `+2.4×` on GB10 and `+2.85×` on `sm_86` on top of `detail: "low"`).

---

## Cross-GPU Summary Matrix

### 1. Text Runtime Knobs (`sm_86` / `sm_89` / `sm_121a`)

| Family & Model | Knob | GPU | Context | Prefill × (C1 / C4) | Decode × (C1 / C4) | ΔPPL % | Top-1 % | Needle | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **F1 Dense GQA** `Qwen3-8B Q4_0` | `kv=q8_0` | `sm_86` | 8K | `0.82 / 0.82` | `1.02 / 0.82` | `+0.22%` | `97.9%` | inc. | Prefill & C4 loss |
| | `kv=q8_0` | `sm_121a` | 32K | `0.51 / 0.52` | `1.08 / 0.53` | `+0.09%` | `97.8%` | — | Severe prefill/C4 loss |
| | `kv=fp8` | `sm_121a` | 32K | `0.94 / 0.95` | `1.19 / 0.94` | `+0.36%` | `93.9%` | — | C1-only 32K gain; C4 loss |
| | `kv=q4_1` | `sm_121a` | 32K | `0.94 / 0.94` | `1.38 / 0.95` | `+9.82%` | `81.8%` | — | Quality loss; C4 loss |
| | `kv=q4_0` | `sm_121a` | 32K | `0.92 / 0.92` | `1.20 / 0.93` | `+2.83%` | `89.3%` | — | Quality loss; C4 loss |
| **F1/F5 Dense NVFP4** `Llama-3.1-8B NVFP4` | `fp4` act | `sm_86`/`sm_89` | 1K–8K | `1.00 / 1.00` | `0.99 / 1.00` | `0.00%` | `100%` | hit | Clean fallback (`!kHwFp4`) |
| | `fp4` act | `sm_121a` | 1K–32K | `0.99–1.00 / 1.00–1.12` | `0.92–1.00 / 1.00–1.10` | `0.00%` | `100%` | hit | Already W4A4 by default |
| | `kv=q8_0` | `sm_121a` | 32K | `0.43 / 0.42` | `0.85 / 0.93` | `+0.54%` | `85.5%` | hit | Severe prefill loss |
| | `kv=fp8` | `sm_121a` | 32K | `0.92 / 0.93` | `0.79 / 0.73` | `+1.30%` | `84.7%` | hit | Both phases regress |
| | `kv=nvfp4` | `sm_121a` | 16K / 32K | `0.96 / 0.94` | `1.19 / 0.56–0.70` | `+7.5–8.0%` | `80.0%` | hit | Quality loss; 32K regress |
| **F2 MoE Hybrid** `LFM2.5-8B-A1B Q8_0` | `kv=fp8` | `sm_121a` | 8K / 16K | `1.00 / 1.00` | `1.12–0.99 / 1.01–0.99` | `-1.1–-0.7%` | `86–88%` | hit | Flat at 16K |
| | `kv=q8_0` | `sm_121a` | 16K | `0.86 / 0.86` | `0.94 / 0.89` | `-0.28%` | `91.4%` | hit | Both phases regress |
| **F3 MLA + DSA + KDA** `GLM-5.3-Flash EXL3 2.5bpw` | `kv=fp8` | `sm_121a` | 1K–16K | `0.99–1.00 / 1.00` | `1.00–1.01 / 0.94–1.01` | `0.01–1.27%` | `90–91%` | hit | Wall parity (`0.995–0.999×`) |
| | `kv=q8_0` | `sm_121a` | 1K–16K | `0.98–1.00 / 0.98–1.00` | `0.97–1.00 / 0.91–1.00` | `0.14–1.09%` | `90–91%` | hit | Wall `0.984–0.997×` |
| | `rec=f16` | `sm_121a` | 1K–16K | `1.00 / 1.00` | `1.00 / 0.91–1.02` | `-0.17–1.16%` | `90–91%` | hit | Wall `0.994–1.002×` |
| | `idx=fp4` | `sm_121a` | 8K / 16K | `0.81–0.67 / 0.70–0.53` | `0.98–0.96 / 0.90–0.92` | `-0.02–0.45%` | `90–91%` | hit | **Severe regression** (`0.55×` wall) |
| **F4 Mamba-2 Hybrid** `Nemotron-Nano-9B-v2 Q4_K_M` | `rec=f16` | `sm_121a` | 1K–32K | `1.00 / 0.99–1.00` | `0.99–1.01 / 0.96–1.41` | `-0.08–0.00%` | `98.4%` | hit | Flat at 32K (`0.96×` C4) |
| | `kv=q8_0` | `sm_121a` | 16K / 32K | `0.94–0.89 / 0.94–0.89` | `1.00–1.04 / 1.55–1.18` | `+0.01–0.02%` | `98.5%` | hit | Prefill regresses at 16K–32K |
| | `kv=fp8` | `sm_121a` | 16K / 32K | `1.00 / 0.99` | `1.00–1.02 / 0.91–0.76` | `+0.18–0.28%` | `96.2%` | hit | C4 decode regresses |
| **F5 MoE NVFP4 + GDN** `Qwen4-35B-A3B NVFP4` | `fp4` act | `sm_121a` | 1K–16K | `1.00 / 1.00` | `1.00 / 1.00` | `0.00%` | `100%` | hit | Already W4A4 (`nsys` verified) |
| | `kv=fp8` | `sm_121a` | 8K / 16K | `1.00–0.99 / 1.00–0.98` | `1.00–1.06 / 1.33–1.63` | `-0.11–-0.15%` | `89.5–90.3%` | hit | Wall `1.04–1.05×` at C4; `0.91×` at 1K C4 |
| | `kv=q8_0` | `sm_121a` | 1K–16K | `0.53–0.82 / 0.60–0.86` | `0.95–1.00 / 0.99–1.60` | `-0.38–+1.23%` | `89.2–91.5%` | hit | Wall `0.75–0.91×` (prefill loss) |
| | `rec=f16` | `sm_121a` | 1K–16K | `1.00 / 1.00` | `1.00–1.09 / 0.92–0.99` | `-0.28–+0.90%` | `89.4–95.0%` | hit | Wall `0.99–1.02×` |

### 2. Vision, Companion Quant Pairing & DiT Steps

| Family & Model | Variant | GPU | Speedup | Quality / Fidelity | Notes |
| --- | --- | --- | --- | --- | --- |
| **F6 Vision** `Gemma-4-E2B-it` | `detail="low"` only | `sm_86` / `sm_121a` | `3.40×` / `6.87×` warm TTFT | `12/12` simple VQA | Already caller-controllable on OpenAI routes |
| | `detail="low"` + `reduced_decode` | `sm_86` / `sm_89` / `sm_121a` | **`6.25×` / `5.31×` / `9.26×`** warm TTFT | `12/12` simple VQA | Lossy JPEG IDCT downscale; single-photo check only |
| | `detail="high"` + `reduced_decode` | `sm_86` / `sm_121a` | `0.99×` / `1.00×` warm TTFT | `12/12` | No benefit at high detail |
| **F7 Pairing** `Decision-8B` | `BF16 → NVFP4` | `sm_121a` | **`1.49–1.85×`** wall (1K–8K, C1/C4) | `|Δscore| 0.0017–0.0035` | NVFP4 already `kQualified` — default to NVFP4 directly |
| **F7 Pairing** `Qwen4-35B-A3B` | `Official FP8 → NVFP4` | `sm_121a` | `1.13–1.27×` C1 wall (`1.34×` prefill); `1.04×` 8K C4 wall (`0.83×` decode) | `ΔPPL -0.18 to -0.23%`, `88.4–91.1%` top-1, needle hit | Workload-dependent; explicit operator pairing only |
| **F8 DiT Steps** `FLUX.2-klein-9B` | `4 → 2` steps (512×512) | `sm_121a` | **`1.77–1.78×`** wall (`2.09s → 1.17s`) | SSIM `0.622–0.847`, PSNR `15.5–18.2 dB` | Noticeable divergence; callers already control `steps` |

## Evidence Locations

- Discrete GPUs (`sm_86` + `sm_89`, 1,008 timed text runs + 84 quality runs): workstation scratch `/tmp/llmp-m41-fastmode-discrete/report.md` & `summary.csv`.
- GB10 Part 1 (`spark`, 168 ABBA summary rows, 1,920 timed text requests + 76 quality sequences): workstation scratch `/tmp/llmp-m41-fastmode-gb10-spark/report.md` & `summary.csv`.
- GB10 Part 2 (`spark-b`, 195 ABBA summary rows, GLM-5.3 + Qwen4-35B + FLUX.2-klein-9B): workstation scratch `/tmp/llmp-m41-fastmode-gb10-sparkb/report.md` & `summary.csv`.
