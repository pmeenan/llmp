<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Llama 4 Scout 17B-16E NVFP4 (ModelOpt) text decoder (M3.5 slice F7b, 2026-11-16)

Checkpoint `nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c9bc99b359f3ac66d1346ecd54249888e`
(ModelOpt NVFP4, group 16, FP8 KV scales; lm_head, vision tower and projector BF16 and excluded from
the text artifact). Artifact `11ae7530ae64657901a4f1f568b56b008822eda9917f6b46ca4d31aba0ab2ea8`.

| Format | Import | Quality | Speed vs vLLM v0.33.0 | Status |
| --- | --- | --- | --- | --- |
| NVFP4 (ModelOpt) | yes | **passes by truth** (section 2): far closer to a float32 truth than vLLM | **fails D-085** in every cell (section 3) | quality-qualified, **not served** (speed exception open) |

Scripts: [gate.sh](gate.sh) (F1's and F11's Q-gate scripts underneath), the truth arm
[tools/reference/llama4_nvfp4_forward.py](../../../tools/reference/llama4_nvfp4_forward.py).
Pre-registration: [prereg.json](prereg.json), bounds from vLLM's own spread
([bounds-short-nvfp4.json](bounds-short-nvfp4.json), [bounds-depth-nvfp4.json](bounds-depth-nvfp4.json)),
written before any native run.

## 1. What the slice changed

- **Import.** ModelOpt stores the routed experts stacked and input-major (U8 codes `[E, K/2, N]`, E4M3
  block scales `[E, K/16, N]`, gate then up along N in `gate_up_proj`; one scalar `weight_scale_2` for
  all experts of a projection). The importer reads `gate_up_proj` as a gate and an up table over their
  halves, transposes each plane losslessly to output-major rows written as 128-row scale atoms (D-108;
  code byte j holds inputs 2j and 2j+1, low nibble first), and broadcasts the tensor scale into the
  per-expert `gate_scale`/`up_scale`/`down_scale` vectors (`src/import/readers/hf_quant.cc`,
  `expert_relayout.cc`, `route.cc`; unit tests in `import_expert_relayout_test.cc`,
  `import_route_test.cc`, `import_indexed_parts_test.cc`).
- **Llama 3 RoPE with equal frequency factors.** Scout's HF `rope_scaling` has
  `low_freq_factor = high_freq_factor = 1` (factor 16, original context 8,192). HF's
  `_compute_llama3_parameters` makes that a step with no smoothing band (wavelengths past 8,192 divided
  by 16, the rest kept). The attention component already accepted it, but `ir/infer.cc` and the GGML
  validators (`validate.cc`, `validate_ext.cc`) refused `high == low`. All three implementations
  (CUDA `rope_scaled.cuh`, the CPU reference, `rotation_reference.cc`) already smooth only when
  `high > low`, so the checks now accept equality for Llama 3 (YaRN still needs `beta_fast > beta_slow`).
  Tests: `IrTest.Llama3Rope...`, `ComponentsTest.Llama3SmoothFrequency...` (HF's step at position
  1,000), `KvQuantTest.Llama3RotationMatchesTheIndependentReference` (GPU kernel against the reference
  executor, both factor sets). The GGUF artifact (F7a) is unaffected: it carries `rope_freqs` instead.
- **Diagnostics.** A step whose graph builder refused an earlier node used to report it as "reads an
  earlier layer's state that this step does not hold"; `components/step.cc` now reports the builder's
  own error. That was what hid the RoPE refusal.

## 2. Quality (jobs `f7b-vllm`, `f7b-q5`, `f7b-truth`; spark-b, functional)

Prompts: F7a's corpus IDs (GGUF tokenizer, the same Llama 4 vocabulary; short 1,024 IDs, depth 9,216
IDs, past one 8,192 chunk). Native: one slot, prefill chunk 512, F16 K/V, production defaults
(`fp4_activation_encoding = mxfp8`). vLLM: `--max-num-batched-tokens` 512/1024/2048, eager, W4A4.

**Agreement (prereg (a)) fails on |PPL change| alone:** native against each vLLM dump, short:
PPL -6.20/-6.20/-8.40% (b1024/b2048/b512), mean |dNLL| 0.287-0.302 (bound 0.358), hard 92-100 (bound 105); depth (b1024/b2048/b512):
-5.53/-6.04/-5.84%, 0.281-0.283 (bound 0.345), hard 627-703 (bound 785). The PPL bounds (3.0058% and
1.0%) fail: native's perplexity is consistently about 6% *lower* than vLLM's. vLLM is noisy against
itself too (its own worst pair: mean |dNLL| 0.286 short).

**Truth (prereg (b)) passes:** transformers 5.22.1's own Llama 4 text modules in float32 over the
checkpoint's NVFP4 weights dequantized exactly to float32 (activation `input_scale`s ignored, as native's
W4 products also ignore them; float32 activations), layer by layer
(peak 30.9 GiB). Truth PPL 18.601 short, 21.357 depth. Against the truth:

| phase | engine | mean \|dNLL\| | \|PPL change\| | hard |
| --- | --- | --- | --- | --- |
| short | native | **0.0145** | **0.064%** | **1** |
| short | vLLM b512 / b1024 / b2048 | 0.302 / 0.287 / 0.287 | 9.24 / 6.67 / 6.67% | 100 / 92 / 92 |
| depth | native | **0.0147** | **0.008%** | **2** |
| depth | vLLM b512 / b1024 / b2048 | 0.282 / 0.281 / 0.283 | 6.21 / 5.87 / 6.44% | 706 / 671 / 630 |

Native is closer to the truth than every vLLM dump on every measure, by about 20x on mean |dNLL|.
The likely cause is vLLM's NVFP4 activations (W4A4) against native's MXFP8 activations (an
attribution, not measured: there is no W4A16 vLLM arm). Native's closeness to
an independently written dequantization also checks the importer's nibble order and expert layout.
Truth dumps: `a4f68397...` (short), `6d503528...` (depth). Smoke: "The capital of France is Paris."

## 3. Speed (job `f7b-speed`; spark-b, exclusive, engines alternated native/vLLM/vLLM/native, page cache dropped per arm)

vLLM: `--max-model-len 16384 --gpu-memory-utilization 0.6`, CUDA graphs, no prefix cache. Native:
production defaults, F16 K/V, context 16,384. `bench.py`, exact IDs.

| cell | native a / b | vLLM a / b | native vs vLLM |
| --- | --- | --- | --- |
| 8K prefill tok/s | 502-504 / 503-505 | 2,960-3,030 / 2,976-3,035 | **-83%** |
| 8K decode tok/s (128 tokens) | 13.64-13.70 / 13.59-13.66 | 18.49-18.64 / 18.67-18.81 | **-27%** |
| C1 aggregate decode | 14.0 / 13.9 | 18.3 / 18.5 | **-24%** |
| C2 | 19.9 / 19.7 | 29.7 / 30.7 | **-34%** |
| C4 | 24.7 / 25.2 | 47.4 / 48.8 | **-48%** |

Every cell fails D-085, so Scout NVFP4 is **not served**: an open speed exception (prereg decision
tree). Native's greedy runs all match solo at C1-C4; vLLM's part from solo at C2 (near-tie) and C4.

**Why (from `--debug-plans`, job `f7b-dbgplans`, a 22-token smoke: plans for rows 1, 4, 17 and 21
only):** every routed expert product (`mul_mat_id`) lowers to `llmp.decode.grouped.nvfp4.scale_atoms`,
the decode GEMV; prefill-chunk shapes were not planned in that run, so the prefill kernel is inferred,
not observed. The NVFP4 grouped tensor-core path Qwen's MoE takes (`llmp.moe.experts.cutlass`,
`MoeExpertsMatch` in `src/planner/fusions.cc`) forms only on (a) one *stacked* gate-and-up `mul_mat_id`
read through two views and (b) a sigmoid-gated shared-expert sum. This slice's importer reads
`gate_up_proj` as separate gate and up tables (`moe.stacked` false), so (a) cannot hold, and Scout's
shared expert is ungated, so (b) fails too. The D2f-2 fused decode MoE path is not taken either. The
only primitive fallbacks are `route` and `expert_reduce`. Follow-up (open): read `gate_up_proj` as one
stacked table (one transpose of the whole plane already gives gate-then-up rows), let the shared MoE
fusion accept an ungated shared expert, then re-import, re-gate and re-measure; in the shared lowering,
not a Scout override. For comparison, the F7a GGUF on the same Spark decodes 8K at 19.7-20.2 tok/s and
C1 at 20.5.

## 4. Chat template

NVIDIA's repository ships no chat template. Native serves with the Llama 4 Scout instruct template
from the unsloth `UD-Q4_K_XL` GGUF (F7a's model), its `tokenizer.chat_template`, extracted to a file
outside the repository (it embeds Meta's licence text): sha256
`93c6a232af67e2b3bc9218179ec3fea5176ec88b2a4a4fb66e51feb2ef63c0bd`. `gate.sh` passes it as
`chat_template = "<path>"` (`F7B_TEMPLATE`, default `$data/chat_template.jinja`). Logit gates use raw
IDs and do not depend on it.
