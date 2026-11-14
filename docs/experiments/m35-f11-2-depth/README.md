<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-2c: native's error at depth (M3.5, 2026-11-14)

F11-1 ([report](../m35-f11-llama33-70b/README.md), section 4) measured native's
mean |ΔNLL| from an FP32 truth rising over the 9,216-ID depth prompt in every
Llama 3.3 70B format (AWQ 0.0046 → 0.0106 by ninths), while vLLM stayed flat.
GGML's RoPE (`powf` angles, fast-math `cosf`/`sinf`) was the suspect.

**Verdict: no model drifts on main, and no RoPE change was made (prereg
outcome A).**

- The F11-1 dumps (2026-11-13 16:19) predate G4 (`cb410f9c`, F32 P·V
  flash-attention accumulators, RE-068).
- On main `ec9bce9b`, the Llama 3.3 depth errors are flat in all three
  formats (AWQ, GPTQ and compressed-tensors). Every served dense model is
  flat on main and on main just before G4.
- **The cause is isolated.** Main rebuilt with G4's own F16 diagnostic
  (`LLMP_FATTN_VKQ_F32=0`, nothing else changed) reproduces F11-1's AWQ and
  GPTQ ninths to four decimals. The drift was therefore flash attention's F16
  P·V accumulation, which G4 removed, and none of the other commits since
  F11-1's runs.
- RoPE angle precision shows in no model at 9K positions.

## Method

[prereg.json](prereg.json) holds the metric, bounds and decision tree. It was
written before any run. The Qwen2.5 prompt length was amended to 8,000 IDs
before any Qwen run, because the qwen2 runner refuses a context above 8,192.

- **Metric.** Mean |ΔNLL| against the FP32 truth per ninth of the scored
  positions ([ninths.py](ninths.py)). Excess is the last ninth minus the
  first.
- **Served models** ([depth.sh](depth.sh)). These are Llama 3.2 1B Q8_0 and
  Q4_K_M (F11's 9,216 Llama 3 IDs) and Qwen2.5 0.5B FP16 (the corpus's first
  8,000 Qwen IDs).
  - Native runs `llmp-runtime` at prefill chunk 512 with F16 K/V.
  - The truth is transformers 5.22.1 in FP32 over the GGUF's dequantized
    weights, with SDPA and TF32 off ([truth_gguf.py](truth_gguf.py)).
  - Transformers' GGUF reader drops Llama 3's llama3 RoPE scaling, so the
    wrapper installs transformers' own llama3 inverse frequencies. Before it
    does, it checks them against the GGUF's `rope_freqs`: they agree to a
    maximum relative 7.9e-8.
- **Llama 3.3 70B.** F11's `gate.sh native` and `quality` ran on main over
  F11-1's artifacts. The prompts, FP32 truth and vLLM dumps are F11-1's.
- **Arms.**
  - "main" is the spark-native build of `ec9bce9b`.
  - "main, F16 P·V" is the same tree built with
    `NVCC_APPEND_FLAGS=-DLLMP_FATTN_VKQ_F32=0` (runtime `9e913c86…`). That is
    the control, run on Llama 3.3 only.
  - "pre-G4" is the `6b517fec` refbuild, run on the served models only.
- **Jobs.** `f112-c1`, `f112-c1b`, `f112-f16pv-build` and `f112-c2`, all on
  spark-b.

## Results

Each ninth is the mean |ΔNLL| against the truth ([results.json](results.json)).

| Model | Arm | First ninth → last ninth | Excess | Bound | Flat |
| --- | --- | --- | ---: | ---: | --- |
| Llama 3.3 AWQ | F11-1 (pre-G4) | 0.0046 → 0.0106 | +0.0060 | 0.0013 | no |
| Llama 3.3 AWQ | main | 0.0048 → 0.0048 | +0.0000 | 0.0013 | yes |
| Llama 3.3 GPTQ | F11-1 (pre-G4) | 0.0053 → 0.0100 | +0.0047 | 0.0043 | no |
| Llama 3.3 AWQ | main, F16 P·V | 0.0046 → 0.0106 | +0.0060 | 0.0013 | no |
| Llama 3.3 GPTQ | main | 0.0053 → 0.0058 | +0.0005 | 0.0043 | yes |
| Llama 3.3 GPTQ | main, F16 P·V | 0.0053 → 0.0100 | +0.0047 | 0.0043 | no |
| Llama 3.3 compressed-tensors | F11-1 (pre-G4) | 0.0048 → 0.0135 | +0.0087 | 0.0070 | no |
| Llama 3.3 compressed-tensors | main | 0.0048 → 0.0056 | +0.0008 | 0.0070 | yes |
| Llama 3.2 1B Q8_0 | pre-G4 / main | 0.0257 → 0.0242 / 0.0250 → 0.0248 | −0.0015 / −0.0002 | 0.0063 | yes |
| Llama 3.2 1B Q4_K_M | pre-G4 / main | 0.0249 → 0.0260 / 0.0263 → 0.0258 | +0.0011 / −0.0005 | 0.0066 | yes |
| Qwen2.5 0.5B FP16 | pre-G4 / main | 0.0118 → 0.0119 / 0.0019 → 0.0024 | +0.0001 / +0.0005 | 0.0010 | yes |

- Each Llama 3.3 bound is vLLM's largest excess over its three geometries plus
  0.0010: AWQ +0.0003, GPTQ +0.0033, compressed-tensors +0.0060.
- The served models did not drift before G4 either. Their head size is 64
  (Llama 3.2 1B, Qwen2.5 0.5B), against Llama 3.3's 128.
  - Why d64 stays flat was not measured.
  - The Llama 3.2 arms are weak evidence. Their noise floor, about 0.025 (the
    quantized activations, which an FP32 truth over the same weights does not
    share), gives bounds near 0.006. Those bounds are as large as Llama 3.3's
    whole drift.
  - Qwen2.5 FP16 is the sensitive served arm (bound 0.0010), and it is flat
    in both arms.
- Qwen2.5's level differs between the arms (0.0115 pre-G4, 0.0021 on main)
  at every depth alike.
  - F11-1's F32 output for F16 cuBLAS products (RE-073) landed between them.
    It measured Qwen2.5 FP16 moving closer to its truth (F11 report,
    section 8).
  - That attribution was not isolated here.
- **F11's quality rule on main** (`gate.sh quality`):
  - GPTQ passes both phases: short 0.0053 and depth 0.0059, against vLLM's
    0.0213 and 0.0234.
  - Compressed-tensors passes both: short 0.0048 and depth 0.0051, against
    0.0204 and 0.0228.
  - AWQ still fails both phases: short 0.0048 and depth 0.0051, against
    vLLM's 0.0027 and 0.0030. Its depth gap is now level across the whole
    prompt. That is the BF16 rounding in the affine tiles, which F11-2a's
    activation-dtype rule addresses.

## Files

- [prereg.json](prereg.json): the rules and decision tree.
- [results.json](results.json): every ninth.
- [depth.sh](depth.sh), [truth_gguf.py](truth_gguf.py) and
  [ninths.py](ninths.py): the runs.
