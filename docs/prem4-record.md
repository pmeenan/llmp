<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 record — Single-Spark frontier models & FITQ trellis quantization

**Closed:** 2026-12-23 (`main` commit `c3c9113dc`, owner direction).

## Summary of outcomes

Pre-M4 brought up five new frontier single-Spark model families and FITQ 1.0 /
FITQ 2.0 trellis quantization ahead of M4's two-Spark sharding, landing shared
backbones, quantization formats, external Engram streaming, and GB10 roofline
optimizations reused by M4. Every stream went through 3-way adversarial review
and merged-tree verification, followed by a full closeout sweep (`build/cpu`
1,039 targets, `tools/tests` 1,158/1,158, `llmp_boundaries.py` 1,235 files 0
problems, `spark` `-L sources`, and `spark-b` 7,199-test `-LE "models|timing"`
sweep with all 10 surfaced failures fixed in `c3c9113dc`).

## Landed streams and evidence

- **Stream A — Nemotron-Labs Cascade-3-30B-A3B & NVIDIA-Nemotron-3-Nano-30B-A3B
  (`A1`–`A5`, `0f0dcd1a1`, `7269fef7e`):**
  - Declarative `nemotron_h` mapping (`src/spec/mappings/nemotron_h.cc`),
    52-layer Mamba-2/MoE/Attention (`relu2`, `nano_v3` reasoning, `qwen3_coder`
    tool calls), NVFP4 zero-scale & NaN/Inf safety (`REG:73 STACK:0`), and
    James-Stein variance-debiased adaptive skew guard.
  - **All 4 archived checkpoints are `PerformanceStatus::kQualified`** under
    D-142 interleaved ABBA (`--unique-prompts`, `--equiv-bound 0.01`,
    `cache_n_violations=0`) and D-151 quality gates:
    - `nvidia/Nemotron-Labs-Cascade-3-30B-A3B@69f8b672` BF16 ([A3](experiments/prem4-nemotron-a3/README.md): `n=3` swap, `8/8 faster`).
    - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317` ([A4](experiments/prem4-nemotron-a4/README.md): `n=5` swap, `greedy_ok=true`, `4 faster + 1 parity`, `c4_decode 1.0317×`).
    - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8@9bee1944` ([A5](experiments/prem4-nemotron-a5/README.md): `n=5` swap, `greedy_ok=true`, `5/5 faster`, `c4_decode 1.0190×`, `c4_wall 1.0089× parity`).
    - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4@6efb4a2a` ([A5](experiments/prem4-nemotron-a5/README.md): `n=5` swap, `5/5 faster`, `c4_decode 1.0142×`, `c4_wall 0.9964× parity`; two near-tie greedy divergences documented).
- **Stream B — Muse Glimmer 1.5 30B + DFlash-2 + ViT-G/14 (`B1`–`B6`,
  `09245ab80`, `8f81d827e`):**
  - Declarative `muse_glimmer_text` + 1.5 ViT-G/14 (`use_ij_pos_encoding`),
    ATEM 1.5 chat/reasoning/tool-call (`16/16` pass), opt-in hybrid 4-bit
    global-only KV (`q4_1`/`nvfp4`) + `QuantVerifyGqaKernel`, `fractional_q4`
    W4A8/W4A16 (`1.19–1.37×` prefill, `1.72–3.17×` decode), retiled
    `Bf16CompactMmaKernel` + `bf16_sibling_products` (`252/252` cold BF16
    operator medians beat B5, `227–235.4 GB/s`), joined prefill workspace
    sizing, and multi-row owner FA.
  - **`Muse-Glimmer-1.5-30B-GGUF` (`Q4_K` + DFlash-2) is `kQualified`**
    ([B5](experiments/prem4-muse15-b5/README.md): `18/18 faster`, `1.359–3.050×`
    vs `llmp-llamacpp-reference:20261207`; B6 direct A/B `1.0006–1.2005×`).
  - **BF16 + DFlash-2** ([B6](experiments/prem4-muse15-b6/README.md)): closed
    all slower cells vs `llmp-sglang-reference:20261207` (`runai_streamer`,
    `gen_tokens=256`, `n=5` swap ABBA): `4 faster, 2 parity, 6 unresolved, 0
    slower` (`c4_1k_prefill 1.0343×`, `c4_8k_decode 1.0327×`, `c1_1k_decode
    1.1392×`, `64/64` 1K greedy, `cache_n_violations=0`; `approvals.cc` kept
    honestly `NOT_QUALIFIED` pending tighter-CI run).
- **Stream C — FITQ 1.0 & FITQ 2.0 trellis quantization (`C1`–`C5`,
  `46bb086c3`):**
  - Pulled forward from M9.5 (2026-12-22): audited & implemented native FITQ
    1.0 (`.fitq`, all 6 storage kinds & 7 `V=4` trellis codes) and FITQ 2.0
    (`fitq_manifest.json` + `.safetensors`, `fq2p5`/`fq3p5`/`fq4p5`/`fq6`)
    importers, heterogeneous variable-size `ExpertArray` slabs, asymmetric TP2
    packed gate/up rotation, and branchless LUT-free A16/A8/MoE GPU kernels
    (`fitq_gpu_test` 11/11, `fitq_e2e_test` 5/5).
  - Validated and GB10 roofline-optimized across all 5 archived checkpoints
    ([C5](experiments/prem4-fitq-c5/README.md)): `Qwen4-35B-A3B` FITQ 1.0
    (`pp8192 2,329 tok/s`, `tg128 50.71 tok/s`, +DFlash2 `tg24 156.47 tok/s`),
    FITQ 2.0 (`pp8192 2,045 tok/s`, `tg128 54.70 tok/s`), and
    `Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2` D-151 PASS.
- **Stream D — Mistral 5 Nano / NemoChonk-95B (`D1`–`D5`, `efb244b42`):**
  - Native Tekken `n4-v6` tokenizer, declarative `mistral_large5` + Pixtral
    30L + `mistral_large5_mtp` mappings, `PackMxfp4RoutedExperts` + MXFP8
    streaming, latent MoE, >2048 sparse DSA, GDP Householder-3, `wide_residual`,
    and `depth=3` MTP (`64/64` exact).
  - GB10 roofline ([D4](experiments/prem4-nemochonk-d4/README.md),
    [D5](experiments/prem4-nemochonk-d5/README.md)): `n=3` ABBA vs D4 `1.629×`
    prefill, `1.054–1.108×` C1–C4 decode, `1.053×` MTP; pre-registered D-151
    `9/9 + 12/12` PASS.
- **Stream E — Single-Spark DeepSeek-V4.1-Flash-1214 (`E1`–`E7`, `33849be4a`,
  `18134e25e`):**
  - Shared external Engram resolution (`--engram`, automatic SHA-256 shard
    matching, `O_DIRECT` row paging, `external_engram_test` 10/10), DeepSeek
    V4.1 backbone (CSA2/YOCO, shifted HC, on-demand ViT), TFQ6 (`*.tffp6`)
    format/reader/kernels, and EXL3 `mul1` 1-bit (`K2=2`) mixed-K2 MoE kernels
    + tight single-Spark memory handling (`kUncountedMargin = 6.0 GiB` intact).
  - Live single-Spark GB10 imports, `llmp verify`, generation smoke, and
    matched GSM8K (`19/22` on both) for `TFQ-Micro-1.15bpw` (`ready in 7.570 s`
    at `14.05 GB/s`), `TFQ-Micro-1.00bpw`, and `Mia One-DGX-Spark@79cfc0c7`
    ([E6](experiments/prem4-dsv41-e6/README.md)); E7 routed MoE decode roofline
    (`REG = 80, STACK = 0`, [E7](experiments/prem4-dsv41-e7/README.md)): EXL3
    mixed-K2 `183.6/197.6/211.3 GB/s` (C1/C2/C4, `+7.0–8.5%` Mia plain decode)
    and TFQ6 `167.2/176.0/190.4 GB/s` (`+5.7–6.2%` E2E decode).
- **Rule-10 pre-existing GPU & closeout test fixes (`0eea1e97a`, `c3c9113dc`):**
  - EXL3 patch `0040` (row-invariant split-K reduction order), Qwen `ple.cc`
    `UnaryFn::kSgn` (restoring all 11 frozen GGUF digests), entry-store restart
    & feature-drafter tap restoration + corrupt-metadata guards (with D-105
    wording aligned to M6 `be5d3754b`), BP-22 joined MTP funding, `mistral5.cc`
    duplicate-auxiliary-key & `source_mapping.cc` `per_layer` `kString` fixes,
    and 9 stale unit-test expectations updated for Streams B3/B6/E7.

## Carried forward

- **Muse Glimmer 1.5 remaining gates:** BF16 + DFlash-2 tighter-CI formal
  qualification (`6` unresolved cells, `0` slower), NVFP4 reference comparator
  (blocked upstream: both `sglang` and `vllm` fail loading packed FP4
  `embed_tokens`), and ViT-G/14 strict `0.995` cosine gate.
- **DeepSeek-V4.1 upstream reference qualification:** `llmp-tensorfold-reference`
  (`1.4.0`) does not yet support `deepseek_v41`, and `llmp-exl3-reference`
  lacks a mixed-K2 fast path (carried into M4 alongside two-Spark DSv4.1).
- **Optional future expansions:** community quantized/drafter companions for
  Cascade-3, Nemotron 3 Nano, and Mistral 5 Nano once released.
