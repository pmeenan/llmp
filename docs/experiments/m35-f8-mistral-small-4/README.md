<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mistral Small 4 119B text decoder on the shared MLA component (M3.5 slice F8, 2026-11-16)

Mistral Small 4 (`mistral4`: MLA with q-LoRA, 128 experts softmax top-4 plus one shared expert,
36 layers, YaRN factor 128 over an 8,192 original context, Llama 4 query scaling) runs on the
shared `attention.mla` and `moe_ffn` components. The slice added, generically:

- the Llama 4 position query scale to `attention.mla` (`attn_temp_scale`, `attn_temp_length`:
  the whole query times `1 + beta ln(1 + floor(pos / length))` after RoPE; the graph is keyed by
  the rows' bucket), and a refusal of a scale without its length;
- an EXL3-only padded `kv_a` width view (turboderp's exports pad kv_a's 320 outputs to 384;
  ExLlamaV3's `trim_padded_out` reads the first 320, and so does the component);
- the `mistral4` mapping's transformers-form and EXL3 dialects (keys, tensor names, the
  Pixtral tower excluded for P3b-2), and `tools/reference/logits_exl3.py --yarn-mscale-fold`.

Pre-registrations: [prereg.json](prereg.json) (GGUF), [prereg-exl3.json](prereg-exl3.json)
(EXL3); scripts [gate.sh](gate.sh), [env.sh](env.sh), [gguf_meta.py](gguf_meta.py).

## 1. The checkpoint's own arithmetic (sources, 2026-11-16)

### 1a. The Llama 4 query scale is the checkpoint's, never a default

transformers' `models/mistral4/modeling_mistral4.py` (main 44a7a209) multiplies the query,
after RoPE, by `get_llama_4_attn_scale` (lines 358-360: `1 + beta * log(1 + floor(pos /
original_max_position_embeddings))`), with `beta = rope_parameters["llama_4_scaling_beta"]`
(lines 478-482). llama.cpp's deepseek2 graph (v0.6.0 d8123504 `src/models/deepseek2.cpp`
lines 452-456, 585-588; `src/llama-graph.cpp` lines 190-202) computes the same from
`attention.temperature_scale` and `attention.temperature_length` when the scale is non-zero,
and nothing otherwise. vLLM's Mistral-format path (`deepseek_v2.py` `_get_llama_4_scaling`)
reads `params.json`'s `llama_4_scaling` the same way.

The published GGUFs (unsloth bd93c721, both quants) carry no `mistral4.attention.temperature_*`
key: llama.cpp's converter (master 9581154a `conversion/mistral3.py`) writes
`add_attn_temperature_scale` for Ministral 3 (line 32) but `Mistral4Model` (lines 51-59, a
`DeepseekV2Model`) does not. The GGUF repository has no `config.json`, so nothing in that
checkpoint states beta. The mapping therefore takes `attn_temp_scale` only from
`attention.temperature_scale` (a GGUF key, or `rope_parameters.llama_4_scaling_beta` in a
transformers-form or EXL3 config: turboderp's exports state 0.1) and `attn_temp_length` from
`attention.temperature_length`, else the YaRN original context (transformers' formula). A source
that does not declare the scale is served only where the scale is 1: its stage context is the
scale's length (8,192 for both GGUFs), so a longer request is refused by the runtime's context
ceiling ("the admitted stored spec 8192") instead of being computed without the scale, as
llama.cpp does past 8,192 (an upstream converter gap: docs/upstream/ggml.md). The earlier draft's
`Real(attn_temp_scale, 0.1)` fallback is gone; `SpecTest.Mistral4GgufAndHfNormalize...` checks
both cases, `ComponentsTest.MlaQueryTemperatureWithoutLengthIsRefused` the refusal.

### 1b. The softmax scale: plain 1/sqrt(128), RoPE magnitude 1

| Implementation | Softmax scale | RoPE magnitude | Source |
| --- | --- | --- | --- |
| Mistral's transformers contribution (Julien Denize, 2026-03-16) | plain `qk_head_dim ** -0.5` (overrides DeepseekV3Attention's) | 1 | huggingface/transformers 3b5032739b `modular_mistral4.py` line 147 (`modeling_mistral4.py` line 415) |
| Mistral's `params.json` | `yarn.apply_scale: false` | — | archived `params.json` (EXL3 and eagle repositories) |
| vLLM, Mistral format (the model card's `vllm serve mistralai/Mistral-Small-4-119B-2603` picks it: `transformers_utils/config.py` lines 926-935) | `apply_scale: false` -> `attention_factor: 1.0` (`configs/mistral.py` lines 145-148) -> `deepseek_llama_scaling`, no mscale^2 | `yarn_get_mscale(f, 1) / yarn_get_mscale(f, mscale_all_dim 1)` = 1 | vllm main 444a9f5b `deepseek_v2.py` lines 545-566; `mistral_large_3.py` (a DeepseekV3ForCausalLM) |
| ExLlamaV3 v1.6.6 | plain `qk_head_dim ** -0.5` ("as Mistral's own params.json specifies ... the release's perplexity does not support" mscale^2) | 1 | turboderp-org/exllamav3 v1.6.6 `exllamav3/architecture/mistral4.py` lines 70-82 |
| transformers main | `* mscale^2`, `mscale = 0.1 * mscale_all_dim * ln(factor) + 1` = 1.4852 | `get_mscale(f, mscale) / get_mscale(f, mscale_all_dim)` = 1 | `modeling_mistral4.py` (main 44a7a209) lines 271-283, 419; added by 4a1c4b1a69 (PR #47435, 2026-07-20: "added it to Mistral 4 which appeared to be missing this", by analogy with DeepSeek V2) |
| transformers' converter | writes `mscale_all_dim: 1.0`, `mscale: 1.0` whatever `apply_scale` says; weights not rescaled | — | `convert_mistral4_weight_to_hf.py` lines 420-431 |
| llama.cpp v0.6.0 deepseek2 graph | always `mscale^2 / sqrt(n_embd_head_k_mla)` with YaRN on: `attn_factor_org` re-derives `get_mscale(f, 1)` whatever `yarn_log_multiplier` holds | 1 when `yarn_log_multiplier` is non-zero, 1.4852 when it is 0 | `src/llama-context.cpp` lines 187-213, `src/models/deepseek2.cpp` lines 29-33, 425-444 |

The model author's implementation is plain: Mistral's own transformers port, its `params.json`
and its recommended serving path (vLLM's Mistral format), with ExLlamaV3 agreeing. mscale^2
entered transformers four months later as a DeepSeek analogy, and llama.cpp's deepseek2 graph
cannot express anything else (its `attn_factor_org` always restores DeepSeek's mscale). The
mapping therefore sets `plain_softmax` for Mistral 4 in every container (a new
`attention.mla` flag: the YaRN multiplier still cancels the RoPE magnitude, the softmax stays
`1/sqrt(qk_dim)`), and takes the multiplier only from the checkpoint (HF `mscale_all_dim` or
GGUF `yarn_log_multiplier`; the draft's `Real(yarn_log_multiplier, 1.0)` fallback is gone).

The earlier draft chose mscale^2 by perplexity over a llama.cpp "plain" arm that set
`yarn_log_multiplier` to 0. That arm did not compute the plain scale: with the key 0, llama.cpp
keeps `kq_scale = mscale^2 / sqrt(128)` and leaves the RoPE magnitude at 1.4852 (rows above), so
its 34.16 / 56.21 perplexity measured a broken function. The references are now (dated addendum
[prereg-addendum-20261116.json](prereg-addendum-20261116.json), written before their runs):
llama.cpp on the GGUF with shard 1's `yarn_log_multiplier` 0 and `rope.scaling.attn_factor`
0.6733086 (`1 / (1 + 0.1 ln 128)`), which makes llama.cpp's own kernels compute `kq_scale =
1/sqrt(128)` with RoPE magnitude 1 (`gate.sh metaarm mistral`); and stock ExLlamaV3 for EXL3.
The published-arm and fold-arm (`--yarn-mscale-fold`) perplexities are recorded beside them as
corroboration, not as the decider. Upstream records: docs/upstream/other.md (transformers'
mscale^2 for Mistral 4), docs/upstream/ggml.md (llama.cpp: the converter drops the temperature
keys; deepseek2 forces mscale^2).

## 2. References and their spread (spark-b, functional jobs)

Corpus perplexity, llama.cpp v0.6.0 on MXFP4_MOE, short phase (1,023 targets, 512-row batches):
Mistral's arithmetic (arm `mistral`) **12.77**, the published metadata (mscale^2) 15.65, the
earlier draft's `yarn_log_multiplier` 0 arm (mscale^2 with RoPE magnitude 1.4852) 34.16. The
author's arithmetic is also the lowest-perplexity one, by 18% against the published arm (the
published arm's own five-geometry spread is 5.5%).

Reference stability (job `f8-diag1`, `f8-diag2`): llama.cpp v0.6.0 and v0.9.0 each reproduce a
dump bit for bit at a fixed geometry (512-row repeat identical in both). Their spread across the
five geometries is the same size: short-phase worst mean |dNLL| 0.333 (v0.6.0) and 0.328
(v0.9.0), worst |PPL change| 5.5% and 8.5%, worst hard mismatches 111 and 122. v0.9.0 is not
more stable, so the GGUF bounds stay on v0.6.0 (prereg.json); the spread is llama.cpp's
batch-shape-dependent MXFP4 arithmetic, not run-to-run noise.

## 3. Quality gates (spark-b, functional jobs `f8-nat2`, `f8-nat3`, `f8-q4nat`, `f8-q4nat3`, 2026-11-17)

Native dumps: one slot, 512-row chunks, F16 K/V, the GGUF stage context 8,192 (README 1a), so the
depth phase's 8,192 IDs are scored prompt-only (`LLMP_QG_MAX_TOKENS` 0: `logits.py --max-tokens`;
a scoring request asking for one completion token does not fit a full context). Each row: PPL
change %, mean |dNLL|, hard mismatches (near ties). Every cell passes.

| Format, phase | Bounds (PPL %, mean, hard) | Against each reference geometry |
| --- | --- | --- |
| MXFP4_MOE short, vs llama.cpp `mistral` arm | 3.99, 0.246, 126 | 512: +0.08, 0.190, 35 · b8: -1.05, 0.119, 10 · b64: +0.77, 0.194, 49 · b2048: -1.20, 0.185, 35 · fa off: +0.20, 0.191, 35 |
| MXFP4_MOE depth | 2.0, 0.204, 621 | 512: -0.27, 0.160, 176 · b8: -0.44, 0.095, 32 · b64: -0.04, 0.161, 203 · b2048: -0.96, 0.162, 167 · fa off: -0.47, 0.163, 182 |
| UD-Q4_K_XL short, vs llama.cpp `mistral` arm | 2.0, 0.149, 48 | 512: -0.34, 0.104, 11 · b8: -0.23, 0.110, 9 · b64: -0.62, 0.101, 13 · b2048: -0.05, 0.112, 19 · fa off: +0.05, 0.106, 12 |
| UD-Q4_K_XL depth | 2.0, 0.118, 120 | 512: -0.14, 0.092, 34 · b8: +0.18, 0.087, 22 · b64: -0.10, 0.092, 36 · b2048: +0.14, 0.091, 37 · fa off: +0.07, 0.090, 37 |
| EXL3 2.03 short, vs ExLlamaV3 v1.6.6 stock | 1.0, 0.095, 7 | c0: +0.01, 0.069, 0 · c512: +0.25, 0.064, 0 · c64: +0.01, 0.073, 3 · c8: +0.03, 0.055, 0 |
| EXL3 2.03 depth | 1.0, 0.069, 14 | c0: +0.03, 0.045, 4 · c512: +0.20, 0.050, 6 · c64: -0.00, 0.053, 8 · c8: +0.27, 0.048, 5 |
| EXL3 2.03 long (9,216 IDs, recorded with the depth limits) | 1.0, 0.069, 14 | c512: +0.18, 0.050, 7 (9,215 targets; positions past 8,192 carry the Llama 4 query scale) |

EXL3 needed one more mapping fact. turboderp's exports (ExLlamaV3 1.4.0, all three bit rates)
store every routed expert's up projection times 1/128 (`interm_div` in ExLlamaV3's
`architecture/mistral4.py`, against FP16 overflow) and a BF16 [128] tensor `mlp.None` of 128.0
in each of the 36 layers. ExLlamaV3 v1.6.6 does not read that tensor; it rebuilds 128 from
`interm_div` and multiplies it into the routed weights. The mapping binds `mlp.None` to
`ffn.moe`'s per-expert `expert_scale` (the shared expert is unscaled). The EXL3 dialect requires
it, because without it a 1.6.6 export would still be pre-scaled and would serve 128x small. Before
this, EXL3 2.03 scored short PPL +4,535% (hard 819 of 1,023).

C4 contamination (job `f8-cont-*`, 4 slots, F5's `contamination.py`): MXFP4_MOE, UD-Q4_K_XL and
EXL3 2.03 each give identical outputs in every arrival order and teacher-forced scores equal to
solo (mean and max |dNLL| 0.0).

EXL3 4.03 (`turboderp/...-exl3@1aabb209`, artifact `b322f515…`; bounds
[short](bounds-short-exl3-4.json) 1.0 / 0.093 / 8 and [depth](bounds-depth-exl3-4.json) 1.0 /
0.077 / 13, written by `f8-x4ref2` before the native run `f8-x4nat`). Every cell passes:

| Phase | c0 | c512 | c64 | c8 |
| --- | --- | --- | --- | --- |
| short | +0.82, 0.066, 4 | +0.40, 0.065, 2 | +0.49, 0.065, 2 | +0.65, 0.057, 4 |
| depth | +0.15, 0.052, 4 | +0.31, 0.059, 8 | +0.27, 0.059, 7 | +0.23, 0.055, 8 |
| long (depth limits) | | +0.30, 0.059, 11 | | |

EXL3 3.03 (`turboderp/...-exl3@0c2fc726`, artifact `40f14dee…`; bounds
[short](bounds-short-exl3-3.json) 1.0 / 0.093 / 2 and [depth](bounds-depth-exl3-3.json) 1.0 /
0.077 / 15, written by `f8-x3ref` before the native run `f8-x3nat`, both spark-b, 2026-11-17).
Every cell passes:

| Phase | c0 | c512 | c64 | c8 |
| --- | --- | --- | --- | --- |
| short | +0.47, 0.069, 2 | -0.03, 0.068, 0 | +0.40, 0.072, 0 | -0.02, 0.057, 0 |
| depth | +0.00, 0.053, 6 | +0.09, 0.058, 5 | +0.03, 0.060, 9 | +0.10, 0.052, 5 |
| long (depth limits) | | +0.18, 0.058, 6 | | |

## 4. Speed (spark-b, `--gpu` job `f8-spd4`, 2026-11-18; spark-native build of main 3e1ce1a3, MLA320, plus this slice)

Depth 7,680 (the GGUF stage context is 8,192), 512 generated tokens, 3 repeats, arms
alternated (a/b); each cell is the range over both arms. Batch: 1,024-token prompts, 128
tokens each, C1/C2/C4; "wall" is a request's tokens over the cell's wall time, "decode" the
decode-window rate. Native: production defaults (one slot or four, F16 K/V, the fused
K 320 / V 256 MLA attention from slice MLA320).

**Comparator.** llama.cpp v0.6.0 (the image the gates used) decodes this architecture at
1.72 tok/s at every depth and batch, with flash attention on or off. That is a v0.6.0 engine
defect, not configuration: its own `llama-bench` (job `f8-ctxdiag`, `-ngl 999`, pp512/tg32)
gives tg32 1.72 with FA off and on, while llama.cpp **v1.0.0** (`b12359`, `b1b770d9`, image
`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a38…` = `full-cuda13-v1.0.0-b12359-b1b770d` arm64)
gives tg32 39.6 / 40.5 and pp512 1,048 / 1,122 on the same GGUF. The decode gate is against
v1.0.0, run by F1's `job.sh` with `LLMP_QG_LLAMA_IMAGE` (all layers on the GPU, flash
attention on, F16 K/V, continuous batching). MXFP4's v1.0.0 arms ran in `f8-spd3` (same
host, same settings, a day earlier); UD-Q4_K_XL's in `f8-spd4`.

| Format | Engine | Prefill tok/s | Decode tok/s | C1 / C2 / C4 decode | C1 / C2 / C4 wall |
| --- | --- | --- | --- | --- | --- |
| MXFP4_MOE | llmpalooza | 1,620-1,632 | 39.9-40.6 | 43.1 / 56.3 / 68.0-68.2 | 33.2 / 41.4-41.5 / 47.4-47.6 |
| MXFP4_MOE | llama.cpp v1.0.0 | 895-903 | 36.5-37.8 | 38.2-38.8 / 50.9-52.1 / 62.9-63.5 | 29.0-29.4 / 35.9-36.5 / 41.4-41.8 |
| UD-Q4_K_XL | llmpalooza | 1,577-1,583 | 38.7-39.5 | 41.8-41.9 / 52.3-52.4 / 61.6 | 32.1 / 38.7 / 43.6 |
| UD-Q4_K_XL | llama.cpp v1.0.0 | 796-801 | 36.4-37.1 | 37.8 / 48.5-49.6 / 60.0-60.8 | 27.8-27.9 / 33.5-33.9 / 38.5-38.8 |
| EXL3 2.03 | llmpalooza | 847-849 | 47.3-47.7 | 51.4-51.8 / 77.8-78.0 / 112.7-114.9 | 24.7 / 29.8 / 33.8-33.9 |
| EXL3 2.03 | ExLlamaV3 v1.6.6 | 2,272-2,288 | 54.9-55.2 | 58.1 / 89.0 / 125.8 | |
| EXL3 4.03 | llmpalooza | 827-831 | 37.6-38.0 | 40.1-40.3 / 58.1-58.3 / 80.5-81.6 | 21.3 / 25.7-25.8 / 29.3-29.4 |
| EXL3 4.03 | ExLlamaV3 v1.6.6 | 2,058-2,077 | 42.2-42.4 | 44.1 / 64.8 / 85.9 | |

- **GGUF passes against llama.cpp v1.0.0** in every cell: prefill 1.8x / 2.0x, decode 1.07x /
  1.06x at depth 7,680, batch decode and wall faster at C1, C2 and C4 (Q4_K_XL C4 decode
  1.01-1.03x). The fused MLA attention (MLA320) took decode at depth from 18.9-19.2 (`f8-spd3`,
  before it) to 39.9-40.6 and prefill from 445-447 to 1,620-1,632.
- **EXL3 fails against ExLlamaV3**: decode 0.86x (2.03) and 0.89x (4.03), prefill 0.37x and
  0.40x, batch decode 0.89-0.91x. GGUF prefill on the same attention and MoE routing is 1,600
  tok/s, so the gap is in the EXL3 linear layers (prefill-row trellis GEMM, decode GEMV), not
  attention. This is open and is a per-op diff against ExLlamaV3's kernels (rule 13).
- **Context:** with the fused attention the EXL3 artifacts start and serve at 65,536 (2.03) and
  1,048,576 (4.03) (`f8-ctx16`). Before MLA320, the decomposed scores of a 4,096-row chunk
  reached 2^31 elements at 16,384, and Setup refused ("mul_mat operands beyond the selected
  implementation's indexing or grid", job `f8-spd-x2`).
- EXL3 3.03 speed was not measured.

## Held EXL3 approvals

The EXL3 exports pass quality but not speed (decode 0.86-0.89x, prefill 0.37-0.40x of ExLlamaV3), so
they are not approved. Their receipts and admission digests, measured for F8, are kept here for the
slice that closes the speed gap:

```cpp
constexpr std::array kMistral4Trellis2Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "44ba1fc01de731b66a2a301ccd504537fdf824a60fa8ac8cbf87febe8d86a59e",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00004.safetensors",
                  "21dc85f463a9676e98127184da89cc5ebb12c5ff108ca5726edd0295e3d96409",
                  7797603161ULL},
    SourceReceipt{"model-00002-of-00004.safetensors",
                  "04805bee7d8e6413b02fcc6b354f2c8ad52c04a5e4659a1bc3fe07db72dfe5ed",
                  8404834906ULL},
    SourceReceipt{"model-00003-of-00004.safetensors",
                  "b07fb083acc18d1a9b07ff7a680b3f15d788a9de27c2975a8a65a40795bf3761",
                  8404838048ULL},
    SourceReceipt{"model-00004-of-00004.safetensors",
                  "0a65082ea4a0c4a03ceb772d77c3d2f0618b17e1515204d2b025c600014af59c",
                  7983776561ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "849925a60214e949e329527659dc9f99e1d363119cecc4b5108df5af8f456d02", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};
constexpr std::array kMistral4Trellis3Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "5f7f15a7fda85385f9c889c7196f355d35f69fdb7ea3181239b3f7c40c935197",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00007.safetensors",
                  "ea2b4b39ee99b98bbac28e270e30b050a42e182511aa2c6189ba302e90562cc4",
                  8571485345ULL},
    SourceReceipt{"model-00002-of-00007.safetensors",
                  "3ed9a6e292cfde931d2afc005f91596536aa7be2742a1d572f0b86d3560f1c08",
                  7497743710ULL},
    SourceReceipt{"model-00003-of-00007.safetensors",
                  "0d70a118eaee215f0e603677fd0c938575cc24d79d8b8238321a011c2e2f0c4d",
                  7497749994ULL},
    SourceReceipt{"model-00004-of-00007.safetensors",
                  "bfc1dc063cf5f729e4c27235265784bae9dbe7977e74519c309739c9f2e15f46",
                  7497749994ULL},
    SourceReceipt{"model-00005-of-00007.safetensors",
                  "8a263ab824fb540d9a1587c90c749abde0fa509e61240f5643e10e47c761098a",
                  7497749994ULL},
    SourceReceipt{"model-00006-of-00007.safetensors",
                  "5ab90c66d25318680326a82df86a835f94965d1a59f089408c57d621dbeae11c",
                  8588657387ULL},
    SourceReceipt{"model-00007-of-00007.safetensors",
                  "c37b6912795b68584e40486413f06b290061782c4bc3c2c11e3c30a336abfbc2", 168999441ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "7e0bc47168e9d0f4ae6640ee79f662852076eb569bcdb85a1ee770271d3bba6f", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};
constexpr std::array kMistral4Trellis4Sources{
    SourceReceipt{"chat_template.jinja",
                  "de56319deee1deb2b88cf576cf20bdc57a8789723f7ff75f9c54acd740d15ecb", 15168ULL},
    SourceReceipt{"config.json", "3f10b2003c9a84e6c74c5329f2919a1b68cb9a824fbe94fa28df47619bfde7cc",
                  3143ULL},
    SourceReceipt{"generation_config.json",
                  "28133232e34985995465918c59046b361186c9a707cfc4de90571fac028cb2f5", 132ULL},
    SourceReceipt{"model-00001-of-00008.safetensors",
                  "70ff70f75d17795d6dadab5e0e741c0622b54d4ec3c9b5644acc3481052a1ec7",
                  7708802537ULL},
    SourceReceipt{"model-00002-of-00008.safetensors",
                  "a285f29cb2f585eea204d50929d279df7a30ccdf9e32b392cf81efe82570a8e3",
                  8293823612ULL},
    SourceReceipt{"model-00003-of-00008.safetensors",
                  "d0c7963fcafd08b8bd29be5f16c76256f3b4500791867bf7a2e37fca5217835a",
                  8293829896ULL},
    SourceReceipt{"model-00004-of-00008.safetensors",
                  "ae0b38dbc9d8b20b768f223dd0c84a99bcb907b6513b957bd10f3457504e7305",
                  8293831467ULL},
    SourceReceipt{"model-00005-of-00008.safetensors",
                  "e54e5bb92ca7c4c0c72e7ec754635187cae91fc2af904638826abec28eccb4b2",
                  8293831467ULL},
    SourceReceipt{"model-00006-of-00008.safetensors",
                  "8be83f61823df57c13d85fd237e35c116274084fcc856e48f730c3092bc65eac",
                  8293831467ULL},
    SourceReceipt{"model-00007-of-00008.safetensors",
                  "d0b5adafa5120b81847e6b28c945350087b78dea15d0ae12fefc83bd4db64577",
                  8293831467ULL},
    SourceReceipt{"model-00008-of-00008.safetensors",
                  "5b89913e31676bdcb0a5073755bb7a929304a5da62d9876a19b73dcde3d838af",
                  4577438269ULL},
    SourceReceipt{"model.safetensors.index.json",
                  "b996cf494b7b15079470fccad2edfc4b06e45993407b0361fe45fab790db66e9", 6099034ULL},
    SourceReceipt{"processor_config.json",
                  "75fd59fef06dfa512cda2a8db466816f65dce0577d767088e1cac60335051da6", 701ULL},
    SourceReceipt{"tokenizer.json",
                  "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd", 17077420ULL},
    SourceReceipt{"tokenizer_config.json",
                  "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec", 21140ULL},
};

    Approval{.name = "mistral-small-4-119b-exl3-2.03bpw",
             .label = "Mistral Small 4 EXL3",
             .architecture = "mistral3",
             .container = "exl3",
             .sources = kMistral4Trellis2Sources,
             .tensors = 1698,
             .arrays = 432,
             .inventory = "735955f0248a52f0dd8a1aaa2473d536f69638ef2ae26cac3a2acfa144f3308e",
             .spec = "dae141de756dc1dea10d83c1d32c2a040acbbc96d95478ef1e43a60eeafe4334",
             .max_context = 1048576,
             .max_slots = 4},
    Approval{.name = "mistral-small-4-119b-exl3-3.03bpw",
             .label = "Mistral Small 4 EXL3",
             .architecture = "mistral3",
             .container = "exl3",
             .sources = kMistral4Trellis3Sources,
             .tensors = 1698,
             .arrays = 432,
             .inventory = "cea2fe7c4b0a57002293b742b8f397c340a6df3224d4bce57bf56ac05b835dcb",
             .spec = "dae141de756dc1dea10d83c1d32c2a040acbbc96d95478ef1e43a60eeafe4334",
             .max_context = 1048576,
             .max_slots = 4},
    Approval{.name = "mistral-small-4-119b-exl3-4.03bpw",
             .label = "Mistral Small 4 EXL3",
             .architecture = "mistral3",
             .container = "exl3",
             .sources = kMistral4Trellis4Sources,
             .tensors = 1698,
             .arrays = 432,
             .inventory = "c9e85338cee8cd6be2a06c27f0f4dd1d65234e438726f5463b0fa8056bdbfd58",
             .spec = "dae141de756dc1dea10d83c1d32c2a040acbbc96d95478ef1e43a60eeafe4334",
             .max_context = 1048576,
             .max_slots = 4},
```
