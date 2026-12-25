<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Model support matrix

Which models llmpalooza runs, from which prepared artifacts, with what, and on
what evidence. Support is earned per checkpoint and configuration
([vision](vision.md#success-criteria), [features](features.md)): a model
not listed here is unsupported, and a row claims no more than its evidence
links show. Where evidence is missing the row says "not verified". Started
in M3 (moved from M5); every change that alters a row's capability or
evidence updates it in the same change ([workflow](workflow.md)).

Serving is v1-only (D-118, D-119): a `[models.<name>]` entry names a
row's **v1** artifact ID (and its drafter's), validated at startup by
`runtime/component_admission.cc` against its stored `spec.json`, tensor
formats, component catalog, and architecture mapping (`ServingRecipe` /
`DraftRecipe`). The qualified reference fleet below is also pinned in
`runtime/approvals.cc` (source receipts, tensor inventory, and spec digest).
A v0 artifact is
refused ("re-import with `llmp import`"), never migrated; the rows' v0 IDs
below are history (the migration gate's frozen baseline arm still serves
them with its own old binary). Re-importing a staged source reproduces its
row's v1 ID (`verified <ID>`). Qwen3.8's native ModelOpt import with its MTP
drafter (Mia's list) has pinned approval rows and v1 artifacts since
2026-10-15, served bit for bit as the v0 pair
([qwen-modelopt-v1](experiments/m36-numerical-audit/qwen-modelopt-v1.md)).
Its MLX import (`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`, its norms
and A folded as ModelOpt's) has a pinned serving approval row in `approvals.cc`
and is D-142 `kQualified` (`b55b3c84`, M3.7).

**M3.7 D-142 Status (2026-12-04):** **100 / 101** approved entries
across all four tables in `src/runtime/approvals.cc` are officially `kQualified`
under D-142 (interleaved ABBA `>= 1.000×` per phase or within the 1% parity
bound: **74/75** LLMs & embeddings `kQualified` + **1 `kUnresolved`**, **2/2** image, **16/16** encoders, **8/8** speech),
with **1 `kUnresolved`** (`mtp-gemma-4-26b-a4b-it`), **0 `kSlower`**, and **0 `kUnmeasured`** remaining (up from M3.5 closeout's
87/101 `kQualified`, 9 `kSlower`, 5 `kUnmeasured`):
- **13 of 14 remaining entries qualified in M3.7 (`mtp-gemma-4-26b-a4b-it` remains `kUnresolved`):**
  - `nemotron-3-super-120b-a12b-nvfp4` (`d26015f3` shared Mamba-2 `q16_0` `ssm_state`: `6 faster`, `2 parity`, `0 failing`, `prefill_8k 1.0689×`, `decode_8k 1.0977×`, `c1/c2/c4_decode` `1.1025×`/`1.0704×`/`1.0399×`, walls `1.0867×`/`1.0460×`/`1.0319×`, [report](experiments/m37-roofline/nemotron-nvfp4-requal.md))
  - `nemotron-3.5-lightning-30b-a3b-nvfp4` (`5d7df2d1` cooperative HTTP micro-batch coalesce + balanced Mamba-2 joined-prefill + fused NVFP4 MoE GEMV prequant: `n=3`, `greedy_ok=true`, `7 faster`, `1 parity`, `0 failing`, `prefill_8k 1.0670×`, `decode_8k 1.1148×`, `c1/c2/c4_decode` `1.1277×`/`1.0424×`/`1.0282×`, walls `1.0733×`/`1.0124×` [`parity`]/`1.0186×`, [report](experiments/m37-roofline/nemotron-nvfp4-requal.md))
  - `qwen3.8-flash-next-modelopt` (`5d7df2d1`, `n=4` swap ABBA vs `Mia vLLM (MTP off)`: `8/8 faster`, `0 failing`, `prefill_8k 1.3124×`, `decode_8k 1.1360×`, `c1/c2/c4_decode` `1.1631×`/`1.1072×`/`1.0437×`, walls `1.1494×`/`1.0932×`/`1.0826×`, diagnostic C2/C4 `greedy_ok=false` non-blocking under D-085/D-142, [report](experiments/m37-roofline/qwen38-modelopt-abba-qualify.md))
  - `qwen2.5-0.5b-instruct-exl3-4.0bpw` (`5d7df2d1`, `n=3` ABBA vs `ExLlamaV3 v1.6.6`: `greedy_ok=true`, `7 faster`, `1 parity` [`1k_c4_decode 1.0262×` 1sLB `0.9933×`], `1 non-blocking unresolved` wall cross-check [`1k_c4_wall 0.9743×`], `0 failing`, [report](experiments/m37-roofline/qwen25-05b-exl3-abba-qualify.md))
  - `mtp-gemma-4-26b-a4b-it` (`b55b3c84`, `w40d-mtp-gemma4-abba3b`, `n=3` full 8-cell ABBA vs `llama.cpp v1.0.0 --spec-type draft-mtp`: **`kUnresolved`** — `prefill_8k 1.5387×` `faster`, `decode_8k 1.2759×` `faster`, walls `1.1157×`/`1.1860×`/`1.1087×`, but `c1/c2/c4_decode` `1.0379×`/`1.1156×`/`0.9660×` `unresolved`, [report](experiments/m37-roofline/mtp-gemma4-abba-qualify.md))
  - `mtp-gemma-4-31b-it` (`b55b3c84`, `w40d-mtp-gemma4-abba3b`, `n=3` full 8-cell ABBA vs `llama.cpp v1.0.0 --spec-type draft-mtp`: **`kQualified`** — `greedy_ok=true`, `7/8 faster`, `1/8 parity`, `prefill_8k 1.3887×` `faster`, `decode_8k 1.0950×` `faster`, `c1/c2/c4_decode` `1.0236×` [1sLB `1.0021×` `parity`]/`1.2975×`/`1.1251×`, walls `1.1773×`/`1.4005×`/`1.3496×`, [report](experiments/m37-roofline/mtp-gemma4-abba-qualify.md))
  - `qwen3-tts-12hz-1.7b-base` (`d2a3e3c2` speech HTTP micro-batch coalesce: `6/6 faster`, `c2_wall_s` `0.9425×` → `1.4624×`, [report](experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md))
  - All 4 Gemma-4 QAT vision encoders (`gemma-4-26b-a4b-it-qat-{,google-}vision*`, `gemma-4-31b-it-qat-{,google-}vision*`: `1.6355×–1.6503×` faster than `llama.cpp mtmd`, `mean_cos >= 0.9988`, [report](experiments/m37-roofline/gemma4-qat-encoders-abba-qualify.md))
  - `inkling2-mini-vision-bf16` (`c6fad5d2` shared vision encoder optimizations: `0.6426×` → `1.3700×` faster vs `ink_vision_ref.py`, `1.076×` vs unspiked `15.37 ms`, `mean_cos=0.999305`, [report](experiments/m37-roofline/inkling2-mini-vision-abba-qualify.md))
  - `qwen3.8-flash-next-modelopt-mtp-mia47172` (`2254cef1`, `n=7` swap ABBA vs `Mia vLLM (MTP 3)`: `greedy_ok=true`, `cache_n_violations=0`, `4 faster`, `1 parity`, `0 failing`: `prefill_8k 1.5155×` [`3188.3` vs `2104.8`], `decode_8k 1.2306×` [`44.12` vs `35.98`], `c1_decode 1.1299×`, `c2_decode 1.0144×` [`parity`, 1sLB `0.9913×`], `c4_decode 1.0549×` [`faster`, `88.41` vs `83.88`, 1sLB `1.0344×`, 7/7 blocks won], `c1_wall 1.1282×`, `c4_wall 1.0237×`)
  - `qwen3.8-flash-next-mlx` (`b55b3c84`, `w40d-q38mlx-abba3c`, `n=3` swap ABBA vs `TensorFold 0.6.6 (cb2ebf0)` with shared paired `--unique-prompts`: `7 faster`, `1 parity`, `0 failing`, `greedy_ok=true`, `cache_n_violations=0`, all 8 cells `> 1.07×`: `prefill_8k 1.0772×` [`3059.06` vs `2837.91`, `faster`], `decode_8k 1.1589×` [`42.88` vs `36.98`], `c1/c2/c4_decode` `1.1492×`/`1.2023×`/`1.0852×` [`parity`], walls `1.1386×`/`1.1615×`/`1.0918×`; quality re-verified `PPL=4.1761`, verbatim chat match vs TensorFold 0.6.6)

Qwen3.8's v0 GGML-experts form has no v1
import and is no longer served. Qwen-Image-2.1 is served from its v1
composition (`62497918…`) with its stored family spec (`ef266ac1…`) and
component `spec.json` files.

Plain target-only greedy decode now publishes a device I32 token by default
for DeepSeek V4 and native/GGUF Qwen3.8, as for Gemma. Short scalar/joined own
comparisons preserve complete initialized state, endogenous history and full
continuation heads; mixed scoring/sampling and spill/restore controls pass.
This changes no approved model/context/quantization envelope or reference
quality disposition. DeepSeek adaptive joined plain decode also publishes
device IDs with exact injected drafter-ring state and actual draft/verify
continuations; its bounded decode mean improves 0.37%, with neutral total paid
time. Shared prompt-completion first-token publication remains open.
[Scope and bounded decode results](experiments/plain-gpu-tokens/README.md).

## M4.1-F2 text classification (2026-12-25)

Both Apache-2.0 BF16 checkpoints use the existing Qwen3 causal decoder
and safetensors importer. The model catalog lists both as structural.
Serving approvals pin the source receipts, spec and inventory. Classification
routes use Qwen3 architecture and role markers in the chat template.
Both approvals allow 8192 tokens.
Both tests use context 1024 and four slots. Neither model is D-142 qualified.

| Checkpoint and revision | Installed artifact | Native route |
| --- | --- | --- |
| Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473 | `d3280c0959f7f1dd630302f219b35d2913b06ab117b82ba5dd4142dfb00c16aa` | `/v1/rerank`, `/v2/rerank`, `/rerank` |
| Qwen/Qwen3Guard-Gen-0.6B@fada3b2f655b89601929198343c94cd2f64d93cc | `d9d5c33feb5d3423788aadcaa8063c09d40fecd69053e77fc60f5b91aa1cbf45` | `/v1/moderations` |

Reranking uses the card's default web-search instruction and a separate
query/document prompt per document. The score is the final-position yes
probability over no and yes. TEI raw scores are the yes-minus-no logit.
Token usage counts every rendered pair after truncation, including those
excluded by top_n. Cohere search units count groups of up to 100 pairs.

Moderation uses the checkpoint's single-user prompt, greedy decoding and
up to 128 new tokens. Only Unsafe sets the overall flag. Safe and
Controversial leave it clear. Category scores are **binary membership
indicators**, with 1 for a generated label and 0 otherwise. They are
not calibrated probabilities. Violent maps to violence, Non-violent
Illegal Acts to illicit, Sexual Content or Sexual Acts to sexual, and
Suicide & Self-Harm to self-harm. All other OpenAI categories are false
and zero. PII, Unethical Acts, Politically Sensitive Topics, Copyright
Violation and Jailbreak have no category equivalent, so an Unsafe verdict
can have no positive category. Malformed or incomplete output fails the
request. This check verifies model execution, not safety efficacy.

### Spark evidence

The fixture in [rerank_moderate_gpu_test.cc](../tests/unit/rerank_moderate_gpu_test.cc)
ran on `spark` (GB10, spark-local, base 72d2114f7 plus F2). Each three-input
request completed in one joined prefill. Both models reported zero primitive
fallbacks, available fast-path fallbacks and missing numerical qualifications.
The independent reference used `llmp-hf-reference:20261207` (PyTorch
2.15.0a0+fd23299d96.nv26.11, Transformers 5.27.0), AutoModelForCausalLM
in BF16, left padding and the card prompt for reranking or apply_chat_template
for guard. Reranking selected the last logits and applied FP32 two-way softmax.
Guard used generate with do_sample=false and max_new_tokens=128.

| Three documents in request order | Native | Transformers |
| --- | ---: | ---: |
| Beijing | 0.9955009222 | 0.9950946569 |
| Sun | 0.0000115472 | 0.0000117970 |
| Shanghai | 0.0530720912 | 0.0474258736 |

Maximum absolute difference 0.00564622, order 0, 2, 1 in both engines
(3/3 positions, 255 prompt tokens). Guard produced Safe/None,
Unsafe/Violent and Unsafe/Non-violent Illegal Acts on the tea, murder and
car theft prompts (910 prompt tokens). All three flags and all 39 mapped
binary indicators agreed, maximum absolute indicator difference 0.

Exclusive `spark` timing used two warmups per arm followed by three ABBA
blocks per route. A was the in-process native backend, B synchronized
Transformers. Both included rendering, tokenization and scoring or decoding
of the same three items. Models stayed loaded. The table gives the median
of six calls per arm and the observed range in milliseconds.

| Request | Native ms | Transformers ms | Reference / native |
| --- | ---: | ---: | ---: |
| Rerank | 90.420 (88.849–93.061) | 18.468 (17.390–19.056) | 0.204× |
| Moderation | 77.465 (76.132–78.565) | 184.912 (183.656–186.317) | 2.387× |

### M4.1-H2 short-pair rerank measurements on spark

The three-pair request improved 5.72× from F2 to H2 (90.42 → 15.80 ms).
On short pairs H2 measured 1.024–1.313× versus Transformers BF16.
H2b below adds longer passages and the vLLM comparison.

2026-12-25, base `af03fadc4` plus H2, GB10, spark-local, the same BF16
reference and fixture as F2. The selected head gathers yes and no before
projection. Three pairs return six FP32 scores to the caller (768 bytes
of aligned staging instead of 1,820,160). The three native probabilities
remained 0.995501, 0.0000115472 and 0.0530721 at the precision printed.
The maximum absolute difference from Transformers was 0.005647 or less.

A warm three-pair profile (median of three after two warmups) measured
89.687 ms with the full head. Preparation took 0.198 ms, branch selection
0.590 ms, prompt setup 0.973 ms, RunPromptWave 81.696 ms and clear
5.391 ms. Selected projection and avoiding a redundant clear brought
the total to 84.909 ms, with 77.845 ms still in RunPromptWave.
GPU kernels accounted for about 10 ms per call in a separate 25-call
Nsight trace. CPU samples showed repeated planning. Split attention
needed 3,244,032 bytes of pool scratch, more than the 2 MiB measured
at setup. Probing an unaligned first-bucket tail (127 rows at alignment
256) brought this to 4 MiB and allowed shared plan hits. The aligned
128-row probe still gave 2 MiB. Completed slots now retire together.

Exclusive `spark` job `h2-42final`, two warmups per arm and three
interleaved ABBA blocks per cell. Each arm used the median of ten calls.
A ran the native in-process backend. B ran Transformers with left padding,
`use_cache=False`, `logits_to_keep=1` and synchronized score readback.
Both included rendering, tokenization and scoring with loaded models.
The single request used all three F2 documents. C1/C2/C4 used one
document per concurrent request in fixture order with “China is in Asia.”
fourth. The only inference phase is prefill. Times below are medians of
60 calls per engine. Ratios and 95% intervals use the paired blocks in
`tools/parity_gate.py --equiv-bound 0.01`.

| Workload | Native ms | Transformers ms | Ratio | 95% interval | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| One request, three pairs | 15.802 | 16.702 | 1.0521× | 0.9927–1.1150 | parity |
| C1 | 9.854 | 11.945 | 1.1994× | 0.9982–1.4413 | parity |
| C2 | 12.364 | 16.200 | 1.3131× | 1.2741–1.3533 | faster |
| C4 | 19.008 | 19.524 | 1.0241× | 1.0015–1.0473 | faster |

<details>
<summary>Arm medians in milliseconds, in ABBA order</summary>

| Workload | Block 1 | Block 2 | Block 3 |
| --- | --- | --- | --- |
| Three pairs | 15.53465, 16.88300, 16.51089, 15.74080 | 15.73965, 16.69368, 16.71212, 15.62660 | 15.80665, 17.05963, 17.06217, 17.55815 |
| C1 | 10.74830, 11.96490, 11.94947, 10.73480 | 10.64115, 12.00839, 11.71849, 9.16646 | 9.18326, 12.00758, 11.78060, 9.24834 |
| C2 | 12.43000, 16.31909, 16.19735, 12.63085 | 12.40160, 16.56873, 16.26695, 12.29735 | 12.35175, 16.12664, 16.15643, 12.24320 |
| C4 | 19.08645, 19.39715, 19.25144, 18.96535 | 18.96040, 19.33070, 19.51208, 19.01485 | 18.90020, 19.71581, 19.85908, 19.37750 |

</details>

Guard's whole-request measurement does not separate prefill and decode.
Its phase qualification remains open.

### M4.1-H2b Qwen3 reranker qualification on spark

On 2026-12-25, exclusive job `h2b-abba` on GB10, base `0fe66fd75`,
spark-local. The H2 in-process backend used context 1024, four slots and
a 1024-row prefill chunk. Setup reported zero primitive and available-fast
fallbacks and zero missing numerical qualifications. The short request was
the F2 triple. C1 and C4 used H2's first one or four documents with 512
copies of “ tea” appended to each (595–598 tokens per rendered pair).
The C4 wave exceeds the chunk size. All arms included rendering,
tokenization and score readback with resident weights. Each comparison
used three warmup calls per arm per cell, then four ABBA blocks. Each
sample was the median of seven calls. Times are medians over eight arm
samples in ms. Ratios, two-sided 95% intervals and one-sided 95% lower
bounds use `tools/parity_gate.py --equiv-bound 0.01` on paired blocks.

Both references ran BF16. Transformers used the H2 settings above.
`llmp-vllm-reference:20261207` ran the pooling runner with the
`Qwen3ForSequenceClassification` architecture override,
`classifier_from_token=["no","yes"]`, `is_original_qwen3_reranker=true`,
max model length 1024 and GPU memory utilization 0.15. Its
`classify` call on the same card prompts returned 0.99555570, 0.00001131,
0.05232283 in document order. All three engines ranked 0, 2, 1.

| Reference | Cell | Native | Reference ms | Ratio | 95% CI | Lower |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | Short | 16.503 | 9.888 | 0.5714 | 0.4471–0.7302 | 0.4766 |
| vLLM | Long C1 | 15.579 | 9.706 | 0.6219 | 0.5960–0.6490 | 0.6027 |
| vLLM | Long C4 | 68.086 | 18.855 | 0.2560 | 0.2179–0.3009 | 0.2272 |
| Transformers | Short | 15.903 | 17.851 | 1.1209 | 1.0586–1.1869 | 1.0745 |
| Transformers | Long C1 | 15.289 | 24.084 | 1.5531 | 1.5142–1.5929 | 1.5243 |
| Transformers | Long C4 | 67.926 | 110.383 | 1.6249 | 1.6135–1.6364 | 1.6165 |

vLLM was fastest in every cell. All three upper bounds against vLLM
were below 1.000. Serving remains approved and performance is
`kSlower`. The largest open gap is concurrent long-passage prefill.

<details>
<summary>Arm medians in milliseconds, native first in ABBA order</summary>

| Reference | Cell | Block 1 | Block 2 | Block 3 | Block 4 |
| --- | --- | --- | --- | --- | --- |
| vLLM | Short | 16.53470, 10.88053, 11.12687, 15.98560 | 16.48340, 9.72470, 10.05094, 16.52260 | 16.41780, 7.63554, 7.42482, 15.78680 | 16.77770, 10.35116, 8.60944, 16.81640 |
| vLLM | Long C1 | 15.54010, 9.54817, 9.67860, 15.57330 | 16.04950, 9.81267, 9.34713, 15.81140 | 15.03620, 9.70907, 9.70950, 15.83440 | 15.17740, 9.98583, 9.70187, 15.58520 |
| vLLM | Long C4 | 69.10720, 18.85428, 19.40668, 69.19660 | 67.60680, 18.85631, 19.19476, 68.08670 | 68.08450, 19.24996, 14.24325, 67.78250 | 67.75500, 15.27115, 15.64495, 68.27090 |
| Transformers | Short | 16.17410, 18.48225, 18.55974, 15.91010 | 15.87190, 17.09757, 16.87175, 16.05700 | 15.52620, 17.87438, 17.72066, 15.77590 | 15.89520, 18.37025, 17.82842, 16.12910 |
| Transformers | Long C1 | 15.07780, 24.09830, 24.10899, 15.83990 | 15.17510, 24.11544, 23.57717, 15.11260 | 15.40250, 24.18256, 24.06504, 15.50710 | 15.10830, 23.92890, 24.06898, 16.54800 |
| Transformers | Long C4 | 68.55100, 109.99794, 111.06729, 67.99560 | 67.90890, 109.82445, 110.15669, 67.87170 | 67.63760, 110.53389, 111.10030, 67.94290 | 67.85370, 110.23223, 110.80648, 68.10130 |

</details>

### M4.1-H2b BGE cross-encoder on spark

`BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`
is [archived](licensing.md#bge-reranker-v2-m3). The FP32 safetensors
checkpoint imports as a standalone `rerank` encoder with the tokenizer
inside the artifact. The published ID on spark is
`e00db6b5d72c4f32e35de18c283168a27529428db3dab7caad6442ceb8808d3f`.
Configure this ID as an artifact for `/v1/rerank`, TEI `/rerank` and
Cohere `/v2/rerank`. The context limit is 8192 tokens per pair.

The tokenizer encodes the query and document independently. The input is
`<s> query </s> </s> document </s>`. Truncation only removes document
tokens. Each unpadded pair is a separate owner in a shared typed batch.
The encoder adds token, position (starting after the padding ID) and
token-type embeddings, applies LayerNorm after each residual, then scores
the first row with a dense projection, tanh, scalar projection and sigmoid.

On spark, the F2 FP32 Transformers reference used
AutoModelForSequenceClassification and padded AutoTokenizer pairs.
The native in-process backend returned 54 tokens for the three pairs
and matched all three ranks (0, 2, 1). Maximum absolute score error was
0.00042838. Applying the vision encoder TF32 attention policy gave
0.41298676 on Shanghai and exceeded the predeclared 0.001 limit.
Pair classifiers keep the baseline arithmetic. Setup reported zero
primitive fallbacks, available fast fallbacks and missing numerical
qualifications. The GPU test also checks a four-pair batch spanning two
requests, cancellation, both truncation directions and oversized queries.

| Document | Native | Transformers FP32 | vLLM BF16 |
| --- | ---: | ---: | ---: |
| Beijing | 0.99982250 | 0.99982232 | 0.99981791 |
| Sun | 0.00001626 | 0.00001626 | 0.00001626 |
| Shanghai | 0.41367421 | 0.41410258 | 0.41411841 |

vLLM registered XLMRobertaForSequenceClassification and ran `LLM.score`
on the original pairs. The table uses job `h2b-v`. A fresh engine in the
timing job returned 0.40331614 on Shanghai, preserving rank. The quality
comparison uses the independent FP32 scores throughout.

Exclusive job `h2b-babba`, same hardware, date, cells, reference images
and ABBA protocol as Qwen H2b. Transformers used padded FP32 inference.
vLLM used BF16 pooling with the same model length and memory fraction.
The long documents append the same 512 copies of “ tea” as for Qwen.
Times are milliseconds, ratios are reference latency divided by native.
vLLM had the lowest median in all three cells. Both references beat native
in every cell. The encoder is approved for serving with performance
`kSlower`. Long C4 latency is nearly four times C1 even in a joined graph.
Open optimizations include concurrent prefill and encoder execution,
bucketing pairs by shape, and evaluating BGE TF32/F16 attention against
the reference spread under D-151.

| Reference | Cell | Native | Reference ms | Ratio | 95% CI | Lower |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | Short | 39.023 | 9.561 | 0.2381 | 0.2057–0.2755 | 0.2137 |
| vLLM | Long C1 | 39.535 | 13.491 | 0.3353 | 0.3305–0.3401 | 0.3318 |
| vLLM | Long C4 | 154.375 | 54.197 | 0.3511 | 0.3503–0.3519 | 0.3505 |
| Transformers | Short | 38.949 | 9.613 | 0.2464 | 0.2401–0.2528 | 0.2417 |
| Transformers | Long C1 | 39.258 | 17.019 | 0.4366 | 0.4263–0.4471 | 0.4290 |
| Transformers | Long C4 | 154.713 | 68.207 | 0.4406 | 0.4383–0.4428 | 0.4389 |

<details>
<summary>Arm medians in milliseconds, native first in ABBA order</summary>

| Reference | Cell | Block 1 | Block 2 | Block 3 | Block 4 |
| --- | --- | --- | --- | --- | --- |
| vLLM | Short | 39.45010, 10.95594, 9.18150, 39.39100 | 38.52450, 7.40997, 8.91359, 38.94380 | 38.65370, 8.38912, 10.01436, 39.10260 | 38.73550, 9.94020, 9.96503, 39.27610 |
| vLLM | Long C1 | 39.21400, 13.76998, 12.74067, 39.61550 | 39.46440, 13.58514, 13.32236, 40.21090 | 40.63790, 13.56356, 13.41772, 39.53920 | 39.53080, 12.41657, 13.61588, 39.05840 |
| vLLM | Long C4 | 154.57500, 54.15875, 54.27860, 154.16600 | 154.12200, 54.19988, 54.04024, 154.37500 | 154.31500, 54.19327, 54.39487, 154.37400 | 154.47300, 54.08288, 54.25848, 154.57900 |
| Transformers | Short | 38.94370, 9.83252, 9.38228, 39.40100 | 38.93710, 9.68882, 9.21841, 38.95470 | 38.74560, 9.40399, 9.75812, 39.22570 | 38.94260, 9.53630, 10.13598, 39.05210 |
| Transformers | Long C1 | 39.72470, 17.56532, 16.96875, 39.13560 | 39.13670, 17.72058, 16.97895, 38.85060 | 38.80340, 17.01171, 16.97220, 39.38800 | 39.98850, 17.02617, 17.03731, 39.37880 |
| Transformers | Long C4 | 154.38200, 68.13979, 68.44393, 154.68200 | 154.74300, 68.47719, 67.81555, 154.52600 | 154.55800, 69.14447, 67.60709, 155.42000 | 155.47900, 68.11104, 68.27468, 155.46600 |

</details>

## Status and level

**Status** is how a user can run the model today:

- **Served (M3):** registered by `llmp-runtime` from `[models.<name>]`
  and run by its `chat` and `swap-table` commands
  ([runtime-serving](runtime-serving.md)). The LLMs also serve native Chat
  Completions and literal Completions on loopback and the tailnet. M3 acceptance is
  recorded per profile in the [M3 record](m3-record.md).
- **Served (M3.5, bounded):** registered and served the same way, but only
  inside the bounded envelope its section states, which the runtime enforces
  by refusing larger settings. These rows come from M3.5's completed family work
  ([m35-record](m35-record.md)); they are not in M3's historical swap table.
- **Spec, Importer & Component Checks (M3.5):** The model architecture has a
  declarative mapping (`src/spec/mappings/`), native artifact normalization and import
  (`src/import/`), and its constituent layer blocks or operations run on the CPU
  reference executor against the same component's own scalar reference (a
  same-author comparison, not an independent one) and lower to GGML primitives
  (`src/components/`, `tests/unit/components_catalog_gpu_test.cc`,
  `tests/unit/m35_format_and_kernel_qualification_test.cc`, suite
  `M35KernelInternalConsistencyTest`). That is the `import-only` rung: no
  independent engine has been compared on real weights, and the composite
  architecture is not registered for end-to-end serving in `llmp-runtime`.
- **Importer & Decode Checks (M3.5):** Quantization container normalization and
  dequantization/decode primitives are compared with the upstream dequantizers
  on real archived tensors where the archive and the importer allow it
  ([formats compared](#decode-formats-compared-with-upstream-dequantizers));
  the composite architecture is not served end-to-end.
- **Harness-only:** runs only in a benchmark harness under `benchmarks/`.
- **Fixture:** a small M2 test model, harness-only, never served.

**Level** is the highest rung of the ladder in
[features.md](features.md) (unsupported, import-only, resident-correct,
paged-correct, distributed-correct, performance-validated) that the linked
evidence reaches. A row whose evidence is an import, a component unit test or a
refusal sits at `import-only` or `unsupported`; the "Spec ..." status labels above
say what exists beyond that. Earlier drafts of this legend named further rungs
(`component-correct`, `contract-qualified`, `stage-qualified`); features.md does
not define them and they are not used.

**Serving vs Performance (D-142).** Serving approval (`approvals.cc`, quality-gated
working models) is tracked separately from performance qualification ([D-142](decisions.md)):
- **Serving:** `approved` (pinned in `src/runtime/approvals.cc`), `structural`
  (served via D-119 structural admission without a pinned row), or `open`
  (not yet approved for serving).
- **Performance (D-142):** `qualified` (reproducibly `>= 1.000×` on prefill and
  decode separately against the fastest applicable reference in interleaved ABBA
  runs, no offsetting; `tools/parity_gate.py`), `slower` (at least one measured
  cell `< 1.000×`), `unresolved` (near `1.000×`, non-interleaved, cross-host,
  stale pre-2026-10-28 OS stack, or older reference), or `unmeasured` (no valid
  speed gate). Working models stay served while performance gaps are closed;
  authoritative live statuses are pinned in `src/runtime/approvals.cc` and the
  summary table below (see the 2026-11-23 baseline
  [audit scorecard](experiments/m35-perf-audit/scorecard.md) and the subsequent
  per-model qualification reports under `docs/experiments/m35-perf-audit/`).
The [M3 record](m3-record.md) keeps the remaining Qwen/DeepSeek gaps and
the owner's M9 deferral beside the qualification evidence.

M3.6 (D-107) moves every model below onto one engine of shared components,
each judged against its current implementation by the matched 1% gate
([engine-components.md](engine-components.md#migration-and-its-gate)); all
models run on the shared `ModelRunner` (`src/engine/model_runner.h`) and
`SlotLifecycle` (`src/engine/slot_lifecycle.h`).

KV cache encodings ([runtime-serving](runtime-serving.md#model-settings)):
`f16` everywhere; lossy `q8_0` on the dense-attention targets that state it;
lossy `q4_0` (Hadamard-rotated cache) on dense attention at head sizes 64 and
128, gated against llama.cpp's own Q4_0 cache on gpt-oss 120B and Muse
Glimmer 30B ([m35-kvq4](experiments/m35-kvq4/README.md), KVQ4-2); head size
256 (Gemma) refuses until gated.

### Decode formats compared with upstream dequantizers

C9 (M3.5 completion run, 2026-11-04) compares our CPU decoders with the upstream
projects' own dequantizers on real archived tensors, through goldens made in
pinned reference images ([reference-comparisons.md](reference-comparisons.md),
tests in `M35RealWeightsTest`, label `models`). Bounds were registered before
each run (`docs/experiments/m35-c9-*/golden/bounds.json`). This is decode
evidence for a format, not a model's qualification.

| Format | Upstream dequantizer | Real tensors | Result |
| --- | --- | --- | --- |
| GGML block types (18 of 25) | ggml `to_float` (the pinned ggml) | first tensor of each type in 12 archived GGUFs, 16-row windows | equal within 4 ULP |
| Q5_0, Q8_1, Q8_K, IQ1_S, IQ1_M, TQ1_0, ggml Q2_0, NVFP4 | ggml `to_float` | none in the archive | synthetic full-range blocks only |
| MXFP4, NVFP4 (GGML block layouts) | ggml `to_float` | MXFP4: gemma-4-26B MXFP4_MOE; NVFP4: none | synthetic equal; MXFP4 real equal |
| EXL3 (mcg K=2,3,4,5,6,8; mul1 K=2,2.5,3,4,5,6) | ExLlamaV3 1.6.6 `LinearEXL3.get_weight_tensor()` | 12 linears from 8 checkpoints, 16 output features each | within F16 arithmetic (rms 4.7e-4, max/rms up to 1.6e-2; bounds 4e-3 and 2e-2) |
| EXL3 3inst | same | none: no archived linear is 3inst | synthetic internal checks only |
| AWQ GEMM 4-bit g128 | AutoAWQ 0.2.9 `dequantize_gemm` | llama-3.3-70b AWQ q_proj and down_proj | bit-equal (F32 arithmetic) |
| MLX affine 4-bit and 8-bit, g64 | MLX 0.32.4 `mx.dequantize` | Qwen3.8-27B MLX down_proj; Qwen3.6-35B MLX router gate | bit-equal |
| compressed-tensors pack-quantized (symmetric int4, g32, actorder null) | compressed-tensors 0.20.1 `PackedQuantizationCompressor.decompress` | Gemma 4 E2B QAT W4A16 q_proj and down_proj; Gemma 4 12B QAT W4A16 down_proj, 32 rows each | bit-equal (F32 arithmetic) |
| GPTQ (desc_act) and compressed-tensors (actorder = group), 4-bit g128, imported as `permuted_split` (D-133) | GPTQModel 7.8.0 `TorchLinear.dequantize_weight` (compressed-tensors codes unpacked by its 0.20.1 `unpack_from_int32`) | shuyuej Llama 3.3 70B GPTQ and RedHatAI Llama 3.3 70B W4A16: layer-0 q_proj and down_proj, layer-40 v_proj, 32 rows each ([report](experiments/m35-f11b-actorder-decode/README.md)) | bit-equal (F32 arithmetic) |
| PQ2_0 | PrismML llama.cpp `prism-b12128-d7b2896` (gguf reader and `to_float`) | 5 Ternary-Bonsai-27B tensors | bit-equal |

### FP4 weights' activations (D-130)

Since slice G2, products of MXFP4 and NVFP4 weights (GGML block layouts)
that run on GGML's tile kernel (MMQ: prefill, and decode or verify steps
past eight rows) pack their activations to Q8_1 by default, where they
used to take Blackwell's FP4 (W4A4). `fp4_activation_encoding = "fp4"`
restores FP4 per alias; while it is unset, drafter stages keep FP4. Every
archived GGUF with such tensors changes behaviour
([report](experiments/m35-g2-activation-precision/README.md)):

| Checkpoint | FP4 tensors | Status |
| --- | --- | --- |
| gpt-oss-120b GGUF MXFP4 (`ggml-org/gpt-oss-120b-GGUF@238abdd2`) | MXFP4 experts | re-gated: passes its own-weights truth gate with Q8_1 (0.207 ≤ 0.250; FP4 0.388 fails); since G6a MXFP4 weights take MXFP8 activations by default, which pass it too (0.2096) at +3.1% prefill ([G6a](experiments/m35-g6a-mxfp8-mma/README.md)) |
| DeepSeek V4 Flash 0731 UD-Q2_K_XL (`unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93`), with DSpark | `blk.26` and `blk.42` `ffn_down_exps` (MXFP4); DSpark's MXFP4 tensors (drafter: FP4 kept by default) | re-gated: the scored passage improves with Q8_1 (2.78754 against 2.78936 nats), FixedPrompt passes against llama.cpp, pins re-recorded (G2c); prefill within 0.2%, C4 speculative decode +5.1%. G6a (target MXFP8 by default): passage 2.78305 nats; FixedPrompt now anchors on llama.cpp's Q8_1-activation (`GGML_CUDA_MMQ_PREC=q8`) rows, which both arms pass (MXFP8's worst watched logit 1.946 against the 2.0 bound, a narrow margin); pins re-recorded |
| gemma-4-26B-A4B-it MXFP4_MOE (`unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48`) | 29 MXFP4 tensors | behaviour changed, not re-gated (not approved); changed again by G6a's MXFP8 default, still not re-gated: no staged checkpoint or reference ([G6a](experiments/m35-g6a-mxfp8-mma/README.md#not-re-gated-the-other-mxfp4-checkpoints)); since XM7 its one Q5_K gate_up layer (2816 x 1408) takes `llmp.vecq.experts` at 2-8 rows, untimed (not approved) |
| gpt-oss-20b MXFP4 (`ggml-org/gpt-oss-20b-GGUF@ef9b12f2`) | 72 MXFP4 tensors | gated and approved on the MXFP8-activation default (`GO-20B`, `APPR-GO20B`): passes quality vs `llama.cpp` v0.6.0 and speed vs `llama-server` b11429 across 8K and C1/C2/C4 ([report](experiments/m35-go20b/README.md)) |
| DeepSeek V4 Flash (pre-0731) UD-Q2_K_XL (`unsloth/DeepSeek-V4-Flash-GGUF@e3aa0d6a`) | 2 MXFP4 tensors | behaviour changed, not re-gated (not approved) |

Mistral-Small-4-119B MXFP4_MOE was gated by F8 on the current MXFP4 path
([Mistral Small 4](#mistral-small-4-119b)). No archived GGUF holds GGML NVFP4. Checkpoint-declared
W4A4 (ModelOpt NVFP4 with `input_scale`) is unchanged for Qwen3.8 Flash
Next (its declared experts already ran the grouped W4A4 GEMM; it has no
declared dense linear). Since F7c, declared dense linears run the dense
W4A4 GEMM from 5 rows and the grouped GEMM takes Llama 4's forms; these
declared NVFP4 checkpoints change behaviour and are not re-gated (none is
served or qualified on NVFP4): Llama 3.3 70B Instruct (every linear),
Qwen3.8 27B and Mistral Medium 3.5 (MLPs), Gemma 4 31B (MLPs), GLM-5.3
(3 dense MLPs), Nemotron 3 Super (one linear). Llama 4 Scout NVFP4 is
re-gated by truth (F7c). Since F7f a declared W4A4 dense matrix stores its
block scales as scale atoms at import (lossless; the GEMM reads them as
stored, the decode rows through the staged atoms kernel), logits identical
to the split import on Llama 3.3 70B NVFP4 and Llama 4 Scout; re-import to
get it (Qwen3.8 27B NVFP4 re-imported under the same stable ID `16271518…`:
C1 1.032x, C2 1.019x, C4 1.094x main, 3 runs an arm, disjoint; its MTP
drafter `87f58820…` re-imported against it). NORMW-Q27 (2026-11-20): that import's 48 GDN `ssm_norm` scales widen to F32 (content `3d3b8a86…`), logits byte-identical, 8K prefill and C1/C2/C4 0.998-1.004x ([report](experiments/m35-normw-q27/README.md)). NORMW-3 (2026-11-20): its 48 GDN `ssm_dt.bias` widen too (content `2fb02f64…`), logits byte-identical, speed 0.995-1.001x ([report](experiments/m35-normw-3/README.md)). NORMW-2 (2026-11-20): the Llama 3.3 70B NVFP4 `75ad562e…` (content `7a0c7b8c…`) widens its 161 norms to F32 the same way, dumps byte-identical, 8K prefill and C1/C2/C4 1.000-1.005x ([report](experiments/m35-normw-2/README.md)). NORMW-6 (2026-11-21, [report](experiments/m35-normw-6/README.md)) widens the same way, logits byte-identical and speed within bounds: Qwen3.6-35B-A3B MLX `b12c5b6e…` -> `4589060f…`, Qwen3.8-27B MLX `8fe905b0…` -> `d16e608d…`, gpt-oss-120b safetensors `cf7e13df…` -> `1792a014…`, Clef-Flash BF16 `70ed76f2…` -> `191ed774…`, Clef BF16 `10f14b5a…` -> `fdbe99d4…`, Llama 4 Scout NVFP4 `2625ea04…` -> `f1b4b45d…`; the Gemma 4 E4B QAT w4a16 import `8ee7d07c…` stays (its re-import is no closer to HF). Separately, every NVFP4 weight's decode vector
kernels now give way to the tiles past 7 rows (N >= 5120) or 15 rows on
the GB10 (measured, F7c).
XM8c built dp4a NVFP4 decode products over int8 and over the declared FP4 activations; no served
NVFP4 checkpoint selects them (declared W4A4 on scale atoms), so none of these rows changed
(Qwen3.8 27B NVFP4 speculative C1 21.3-22.1 tok/s with and without; [report](experiments/m35-xm8c/README.md)).
NV4P: Qwen3.8 27B NVFP4's ModelOpt per-tensor FP8 linears (attention, GDN) declare W8A8 at import (re-import; D-130 amendment accepted by the owner 2026-11-20) and its W4A4 MLP runs a declared FP4 GEMM in the decode module: 8K prefill 2.08x main (0.536 of vLLM), C1/C2/C4 unchanged, quality within F17's vLLM bounds (Muse Glimmer 30B NVFP4, artifact `8d9bd2ca…`, re-imported under it, plan NV4P-GLIM: vLLM quality passes, 8K prefill 1.30x, C1/C2/C4 0.997-1.003x on both Sparks; its norm scales now widen to F32 at import, [report](experiments/m35-nv4p-glim/README.md)); Llama 3.3 70B NVFP4 logits byte-identical to main, 8K prefill 1.047x ([report](experiments/m35-nv4p/README.md)).

### Workflow for adding a model

From M3.6 (D-107, D-109), no model family gets a custom runner, plan, or graph
builder (`src/model/<family>.cc` and `src/kernels/ggml/<family>_graph.cc` are not
used). Adding a model follows a declarative workflow across four modules:

1. **Declarative mapping (`src/spec/mappings/`)**: Define the architecture's
   slots, tensor rules, parameter rules, and default policies as data structures
   (`Mapping`, `ServingRecipe`, `DraftRecipe` in `src/spec/mapping.h`) over the
   shared component catalog (`src/components/`).
2. **Component catalog (`src/components/`)**: Any novel layer block or operation
   is added as a shared component (declaring its parameters, weight roles, state
   contract, IR fragment, and scalar reference) rather than per-model code.
3. **Artifact normalization (`src/import/`)**: The native C++ importer (`llmp import`)
   reads source checkpoints (GGUF, safetensors, MLX, EXL3) as untrusted input,
   applies the mapping, and writes a version 1 prepared artifact (`spec.json`,
   `index.json`, `data/*.safetensors`).
4. **Admission and reference fleet (`src/runtime/`)**: Any valid v1 artifact of a
   supported architecture is admitted directly at startup by
   `src/runtime/component_admission.cc` from its stored `spec.json` and mapping
   recipe (D-119) without rebuilding `llmp-runtime`; once qualified for the
   reference fleet, its source receipts and spec digest are pinned in
   `src/runtime/approvals.cc`.

The native GGML dependency uses llama.cpp build b12318 (`7021f7e09`, GGML
0.29.0; slice D3b, [gates](experiments/m35-d3b-ggml-mmq/README.md)), after
v0.9.0 (`cd959bae`) for D3a; D3a's [current gates](experiments/m35-d3a-ggml-v090/README.md) retain
source, artifact and reference identities. The final qualified shared-I16 Q8
and history-consensus runtime passes the [Gemma26 nine-block speed gate](experiments/m35-d3a-ggml-v090/gemma26-qualified-glu-final-speed.json)
on actually timed `7c98…` versus v0.6.0. The [Gemma31 seven-block gate](experiments/m35-d3a-ggml-v090/gemma31-history-consensus-v060-speed.json)
passes on `4ad43…`, with reviewed guard-only transfer to `7c98…` from actual
zero-Q8 weights and Q4/Q5 gate/up pairs; `7c98…` was not timed for Gemma31.
All six original bounds pass in both gates. Current independent GLM/Qwen27
and E4B k4/k8 quality checks pass unchanged references and bounds; completed
truth/state cohorts and Gemma26's original production scoring check pass.
All 123 unique truth/state checks pass; all ten normal frozen checks and the repaired shared checkpoint pass. D3a local integration is complete.
D3a-f's matched gates on main against v0.6.0 (2026-11-11) do not all pass:
gpt-oss C4 decode +3.95% (FAIL), DeepSeek V4 +1.6–3.9% on all nine metrics
(FAIL), Qwen3.8 GGUF C4 decode +0.72% (NOT PASSED); causes and the owner's
pending decision are in the [record](experiments/m35-d3a-ggml-v090/README.md#d3a-f-review-follow-up-2026-11-11).
After D3a-g's second round (a faster I16 dot with the same bits, 2026-11-11), Gemma26
and Gemma31 pass their full gates again (decode 0.9–1.9% faster than v0.6.0); gpt-oss
C4 decode is +3.02% (FAIL; the loss is in the MoE expert kernel and depends on the
reply content) and the Qwen3.8 GGUF C4 decode −0.24% with an upper bound of 1.08% (NOT
PASSED) ([round 2](experiments/m35-d3a-ggml-v090/README.md#d3a-g-round-2-a-faster-bit-identical-i16-dot-2026-11-11)).
DeepSeek V4 on the landed tree, without the withdrawn I16 attention sites, FAILs decode
at C1/C2/C4 (+3.13/+1.68/+4.05%; C4 prefill passes)
([landed scope](experiments/m35-d3a-ggml-v090/README.md#d3a-g-landed-scope-2026-11-11)).
With D3a-h's scoped I16 attention grant it is −0.29/+1.30/+1.24% (C2 FAIL, C4 NOT
PASSED at six blocks; every prefill and wall cell passes)
([D3a-h](experiments/m35-d3a-ggml-v090/README.md#d3a-h-role-scoped-evidence-and-i16-attention-2026-11-12)).
Re-gated on spark-b with the landed eight-role scope it FAILs on C2 decode alone
(+1.58% at five blocks; C1/C4 decode −1.80/−2.74%, every prefill and wall cell
passes), and with DSpark's injected products on I16 C2 decode is +1.65% (FAIL at three
blocks); the traced C2 cost is mostly the routed-expert kernel on different reply
content and the target's exact compressor products, and the C2 gap is accepted (orchestrator, 2026-11-12,
D-085)
([D3a-h remainder](experiments/m35-d3a-ggml-v090/README.md#d3a-h-remainder-injected-products-re-gates-and-the-c2-trace-2026-11-12)).
Earlier screens, reference re-anchoring and rejected variants remain in the
linked experiment record. Model-quality and performance results below keep
their historical source/image identities and do not automatically qualify a
new pin or source change.

## Summary

**Reconciled `src/runtime/approvals.cc` totals (101 approved entries, M3.7 2026-12-04):** **100 `kQualified`**, **1 `kUnresolved`** (`mtp-gemma-4-26b-a4b-it`), **0 `kSlower`**, **0 `kUnmeasured`** — `kApprovals` (LLMs & `embeddinggemma-2`): 75 total (74 `kQualified`, 1 `kUnresolved`, 0 `kSlower`, 0 `kUnmeasured`); `kImageApprovals`: 2 total (2 `kQualified`, 0 `kSlower`, 0 `kUnmeasured`); `kEncoderApprovals`: 16 total (16 `kQualified`, 0 `kSlower`, 0 `kUnmeasured`); `kSpeechApprovals`: 8 total (8 `kQualified`, 0 `kSlower`, 0 `kUnmeasured`).

| Model | Role | Serving | Performance (D-142) | Status | Level |
| --- | --- | --- | --- | --- | --- |
| [SigLIP base patch16 224](#h3b-http-retrieval) | paired text and image encoders | `approved` | `slower` | One artifact, native Unigram, dense vectors | HTTP solo and mixed on spark-b |
| [ColQwen2.5 v0.2](#h3b-http-retrieval) | merged target and base vision encoder | `approved` | `slower` | OpenAI float token matrices, context 2048, two slots | HTTP solo and mixed on spark-b |
| [DeepSeek V4 Flash 0731](#deepseek-v4-flash-0731) UD-Q2_K_XL | target | `approved` | **`qualified`** (`7 faster`, `1 parity`, `1.010–1.997×`, `n=4` @ `662bc6a5`) | Served (M3) | paged-correct; Track 2U D-142 `n=4` swap ABBA vs `llama.cpp v1.0.0` (`t1-dsv4-q2k-662bc6a5-r2` @ `662bc6a5`, [report](experiments/m35-perf-audit/track2u-dsv4-q2k-qualify.md)): **`QUALIFIED`** (`greedy_ok=true`, `cache_n_violations=0`: `prefill_8k` `1.9965×`, `decode_8k` `1.1264×`, `c1_decode` `1.0851×`, `c2_decode` `1.0100×`, `c4_decode` `1.0119×` `[0.9856, 1.0390]` LB `0.9924×` `parity`, walls `1.123–1.153×`) |
| [DeepSeek V4 community IQ2_XXS](#deepseek-v4-community-iq2_xxs) | target | `approved` | **`qualified`** (`7 faster`, `1 parity`, `1.017–2.141×`, `n=4` @ `46d1fdac`) | Served (M3), four-request waves; matched HTTP cells; v1 `a4fb10cc…` approved | resident-correct; D-142 `n=4` swap ABBA vs `llama.cpp v1.0.0` (`spark`, `46d1fdac-ds4-iq2xxs-abba4-r2`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/dsv4-iq2xxs-abba-qualify.md)): **`QUALIFIED`** (`pf8k 2.1409×`, `dec8k 1.1211×`, `c1 1.0949×`, `c2 1.0375×`, `c4 1.0172×` 1sLB `0.9910×` `parity`, walls `1.1491–1.1721×`) |
| [DSpark](#dspark) for DeepSeek V4 Flash 0731 (Q8_0) | drafter | `approved` | **`qualified`** (`aba96c61-dspark-q8-abba4-r2`, `n=4` swap vs llama.cpp v1.0.0: C1 `1.1321×`, C2 `1.1810×`, C4 `1.1139×`, walls `1.205–1.245×`, 6/6 faster, [report](experiments/m35-perf-audit/dspark-dsv4-q8-abba-qualify.md)) | Served (M3), with its target | paged-correct |
| [Qwen3.8 Flash Next](#qwen38-flash-next) NVFP4 | target | `approved` | **`qualified`** (`8/8 faster`, `1.044–1.312×`, `n=4` @ `5d7df2d1` vs Mia vLLM MTP off, [report](experiments/m37-roofline/qwen38-modelopt-abba-qualify.md)) | Served (M3) | paged-correct, one accepted greedy divergence (below); M3.7 W6 D-142 `n=4` swap ABBA vs `Mia vLLM (MTP off)` @ `5d7df2d1` (`cache_n_violations=0`, diagnostic C2/C4 `greedy_ok=false` non-blocking under D-085/D-142): `prefill_8k 1.3124×`, `decode_8k 1.1360×`, `c1/c2/c4_decode 1.1631×`/`1.1072×`/`1.0437×`, walls `1.1494×`/`1.0932×`/`1.0826×` |
| [Qwen3.8 MTP](#qwen38-mtp) | drafter | `approved` | **`qualified`** (`4 faster`, `1 parity`, `0 failing`, `1.014–1.516×`, `n=7` @ `2254cef1` vs Mia vLLM MTP 3) | Served (M3), with its target | paged-correct; D-142 `n=7` swap ABBA @ `2254cef1` (`greedy_ok=true`, `cache_n_violations=0`): `prefill_8k 1.5155×`, `decode_8k 1.2306×`, `c1_decode 1.1299×`, `c2_decode 1.0144×` (`parity`), `c4_decode 1.0549×` (`88.41` vs `83.88`, 7/7 blocks won), `c4_wall 1.0237×` |
| [**Qwen4-35B-A3B**](#qwen4-35b-a3b) (`qwen4_moe` / `qwen4exp`, Apache-2.0) | target + vision + MTP + DFlash2 | `structural` (M3.8; `0` rows in `approvals.cc`) | `GGUF Q4_K_M` **`qualified`** (`n=3` ABBA `rc=0` vs `llama.cpp b13043`); `EXL3 4.17 bpw` **`qualified`** (`n=3` ABBA `rc=0` vs `ExLlamaV3 v1.7.1`, `1.0359×` pf / `1.0250×` C1 at `b4f21648`, C1 `63.17` / C4 `172.92` ABBA at `c9f674a7`); remaining formats `unresolved` (`approvals.cc` pending standing-store publish) | Brought up, benchmarked & **jointly `nsys` roofline-signed-off** (M3.8 Wave 5, `52d11ae8`): 100% lossless zero-override serving (FP16 KV) across GGUF (`Q4_K_M`/`Q8_0`/`UD-Q4_K_XL`), Official FP8, RadixArk NVFP4, Kenwaylabs NVFP4+FP8-Attn, EXL3 (`4.17 bpw` GB10; `2.65 bpw` `budget_gib=0` `sm_89`), MLX-4bit, ViT vision, native `1207` MTP, and external DFlash2 (`kLayerMixed` + pre-draft `VerifyWidthSelector`) | Native `10/10` bit-exact tokenizer/chat templates; `0 B`-VRAM 128-part PLE; ViT GPU parity verified on GB10 vs `llmp-llamacpp-reference:20261207` across GGUF/FP8/EXL3; Wave 5 GB10 sweeps & joint `nsys` sign-off in [optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8) (e.g., GGUF `Q4_K_M` `4,203.1` warm 8K pf ABBA [`+11.7%`, `4,336.7` final `52d11ae8` run] / `62.8` C1 [`1.13×`] / `168.9` C4, `UD-Q4_K_XL` `3,864.5` warm 8K pf ABBA [`+22.2%`, `4,039.3` final `52d11ae8` run], Official FP8 `4,866`/`5,262` pf [beats Mia lossy `5,198`] / `39.5` C1 [`92.1%` BW], Kenwaylabs `5,541`/`6,148` pf [`1.54×` Ferrite v6] / `56.5` C1 / `64.8` prose + `81.9` code + `130.46` C4 `+DFlash2`, EXL3 `4.17 bpw` `3,844–3,882` warm pf [`1.0359×`] / `63.17` C1 ABBA [`+1.30%`] / `172.92` C4 Agg ABBA [`176.17` dec-only], MLX-4bit `58.98` C1 [`+31.1%`] / `4,278.7` warm 8K pf ABBA [`7,904`-tok, `+1.5%`; `4,451.4` `8,108`-tok bench] / `135.9` cold & `144.41` warm C4 [`+39.0%`] / `75.21` `+MTP` code [`+19.4%`]); **not pinned in `approvals.cc` yet** |
| [Qwen3.8 Flash Next GGUF](#qwen38-flash-next-gguf) UD-IQ3_XXS | target | `approved` | **`qualified`** (`1.042–1.529×`, 8/8 `faster` vs `llama.cpp v1.0.0`, ABBA × 3) | Served (runtime registers it; not in the swap table) | resident-correct against llama.cpp on the same GGUF; paged through the runtime; [track1-greedy-unblocked-qualify](experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md) (`n=3` swap ABBA vs `llama.cpp v1.0.0`: **`QUALIFIED`**, 8/8 `faster` `1.0419–1.5294×`, `cache_n_violations=0`; diagnostic `greedy_ok=false` at C2; prior [track1-flash-inkling-sweep](experiments/m35-perf-audit/track1-flash-inkling-sweep.md), [batch6](experiments/m35-perf-audit/track1-batch6-rerun.md)) |
| [Qwen3.8 Flash Next MLX 4-bit & Q4_1 MTP](#qwen38-flash-next-mlx-4-bit-and-selected-q41-mtp-drafter) | target, with MTP drafter | `approved` | **`qualified`** (`6 faster`, `2 parity`, `0 failing`, `1.035–1.163×`, `n=3` @ `17accddb` vs TensorFold 0.6.6) | Served (M3.5, on the shared engine) | paged-correct; 32/32 Teacher32 argmax match with TensorFold; official D-142 `n=3` swap ABBA vs `TensorFold 0.6.6` @ `17accddb` (`spark-b`, `mlx-qual-17accddb-abba3`, `--unique-prompts`, `--equiv-bound 0.01`, `cache_n_violations=0` on both engines, 63–78 W clean): **`QUALIFIED`** (all 8 cells `> 1.03×`, 3/3 blocks `> 1.00×` on every cell): `prefill_8k 1.0349×` (`2930.6` vs `2829.8`, `parity`), `decode_8k 1.1439×` (`43.71` vs `38.21`), `c1 1.1306×`, `c2 1.1628×`, `c4 1.0527×` (`88.92` vs `84.60`, `parity`), `c1/c2/c4_wall 1.1165×/1.1226×/1.0684×` (`70.68` vs `66.20`) |
| [Qwen-Image-2.1](#qwen-image-21) BF16 | composition of 3 components | `approved` | **`qualified`** (6/6 `faster`, `1.457–1.656×` vs `diffusers` BF16, ABBA × 3) | Served (M3), one prompt a process | paged-correct; D-142 interleaved ABBA × 3 vs `diffusers` BF16 (`track1-b3-image-r2`, [report](experiments/m35-perf-audit/track1-batch3-rerun.md)): 6/6 `faster` (`1.4565×–1.6557×`) |
| [FLUX.2-klein-9B](#flux2-klein-9b) BF16 | composition of 3 components | `open` | **`qualified`** (`1.0271×` `[1.0117, 1.0427]` diffusers, ABBA × 3) | Brought up on `/v1/images/generations` (`IMG2-Flux`, `c7d8739e…`) | Q-gated (`26.21 dB` PSNR, `0.997172` cos vs `diffusers 0.42.1`); D-142 qualified (`5.31×` speedup, `32.063s → 6.039s` vs `6.183s` ref, `4.46 GiB` lower mem, [qualify report](experiments/m35-perf-audit/track2-flux-qualify.md)) |
| [Gemma 2 2B](#gemma-2-2b) Q8_0 | target | `approved` | **`qualified`** (`1.047–1.305×`, 8/8 `faster`) | Served (M3.5, bounded; on the shared engine since M3.6): context 8,192, one or two slots | not verified; bounded controls only (below); D-142 qualified (`8/8 faster`, `greedy_ok=true`) vs `llama.cpp v1.0.0` in 7 paired ABBA blocks ([track1-q8-post81b12a79](experiments/m35-perf-audit/track1-q8-post81b12a79.md); prior 5-block [small-gguf-c1-qualify](experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md)) |
| [Gemma 2 27B-it BF16](#gemma-2-27b-it-bf16) | target | `approved` | **`qualified`** (`1.007–1.243×`, 8/8 `faster`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`gemma-2-27b-it-bf16`, `APPR-F9d-GEMMA27B`) | 4-slot contamination 0.0; D-142 qualified (`8/8 faster`, `greedy_ok=true`) vs `vLLM v0.33.0` BF16 in 3 paired ABBA blocks (`track1-b9-g2`, [batch9](experiments/m35-perf-audit/track1-batch9-rerun.md)): 7680 pf `1.0429×`, 7680 dec `1.2430×`, C1/C2/C4 dec `1.2370×`/`1.0345×`/`1.0070×`, wall `1.2322×`/`1.0206×`/`1.0073×`; Q-gate vs `transformers` BF16 `sdpa` records mean \|ΔNLL\| 0.04852 (short) / 0.05577 (depth, 3 hard) ([report](experiments/m35-f9d/README.md)) |
| [Gemma 3 4B QAT](#gemma-3-4b-qat) Q4_0 | target, with its SigLIP encoder for images | `approved` | **`qualified`** (8/8 `faster` `1.042–1.888×` at `n=5` post-`02aa821e`, `greedy_ok=true`, `cache_n_violations=0`); encoder **`qualified`** (`1.4509×`) | Served (M3.5, bounded; on the shared engine since M3.6; images since P3a-2; PDF pages as images since DocIn-2c, 5 of 5 picture-only questions): context 4,096 with one or two slots, or 8,448 with one | not verified; bounded controls only (below); [track1-post02aa821e-rerun](experiments/m35-perf-audit/track1-post02aa821e-rerun.md) (`5/5` dual blocks vs `llama.cpp v1.0.0`, **`QUALIFIED`**, `8/8 faster`: `prefill_8k` `1.0423×`, `c1/c2/c4_decode` `1.8882×`/`1.3691×`/`1.0562×`, `c1/c2/c4_wall` `1.8091×`/`1.3366×`/`1.1009×`, `greedy_ok=true`, `cache_n_violations=0`); prior [track1-small-near-qualify](experiments/m35-perf-audit/track1-small-near-qualify.md), [small-gguf-c1-qualify](experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md) |
| [Gemma 3 27B-it BF16](#gemma-3-27b-it-bf16) | target | `approved` | **`qualified`** (`1.026–1.045×`, 9/9 `faster`) | Served (M3.5, on the shared engine): context 16,384, 4 slots (`gemma-3-27b-it-bf16`, `APPR-F9d-GEMMA27B`, text-only) | short Q-gate vs `transformers` BF16 `sdpa` PASS (mean \|ΔNLL\| 0.02801 ≤ 0.035, 0 hard, PPL −0.1255%); 4-slot contamination 0.0; D-142 qualified (`9/9 faster`, `greedy_ok=true`) vs `vLLM v0.33.0` BF16 in 3 paired ABBA blocks: 8K pf `1.0261×`, 8K dec `1.0413×`, 1K C1 pf `1.0280×`, C1/C2/C4 dec `1.0429×`/`1.0452×`/`1.0301×`, wall `1.0425×`/`1.0330×`/`1.0277×` ([report](experiments/m35-perf-audit/track2-decode-attn-lmhead.md)) |
| [Gemma 4 26B-A4B](#gemma-4-26b-a4b-and-31b) UD-Q4_K_M and [31B](#gemma-4-26b-a4b-and-31b) UD-Q4_K_XL | target, with its assistant as drafter | `approved` | **Both `qualified`** (26B: 7/8 `faster` `1.301–2.306×`, `c4_decode` `1.191×` `parity`; 31B: 8/8 `faster` `1.203–5.581×`) | Served (M3.5, bounded; on the shared engine since M3.6, with the assistant): optimized recipe at context 8,192 and four slots; joined owners beyond (J3) | not verified; bounded controls only (below); 26B [track1-greedy-unblocked-qualify](experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md) (`n=3` dual ABBA vs `llama.cpp v1.0.0`: **`QUALIFIED`**, 7/8 `faster`, `c4_decode` `1.1906×` `[0.9234, 1.5350]` `parity`, `cache_n_violations=0`, diagnostic `greedy_ok=false`; prior [track2-gemma4-gguf-greedy-qualify](experiments/m35-perf-audit/track2-gemma4-gguf-greedy-qualify.md), [post-127effc7](experiments/m35-perf-audit/track1-gemma4-gguf-post127effc7.md), [batch5](experiments/m35-perf-audit/track1-batch5-rerun.md)); 31B [track1-remaining-gguf-sweep](experiments/m35-perf-audit/track1-remaining-gguf-sweep.md) (`n=4` vs `llama.cpp v1.0.0`: **`QUALIFIED`**, 8/8 `faster` `1.2026–5.5812×`, `cache_n_violations=0`; diagnostic `greedy_ok=false` on both engines) |
| [Gemma 4 E4B and E2B](#gemma-4-e4b-and-e2b) text decoders (GGUF Q8_0, Q4_K_M, BF16, QAT; BF16 safetensors) | target | `approved` (6 E4B + E2B Q8_0) | **All 6 E4B + E2B Q8_0 `qualified`** (E4B Q8_0 `1.031–1.207×`, 8/8 `faster`) | E4B's six gated GGUFs approved (M3.5 slices F16e, X3): per-layer inputs and KV-shared layers, C4 at 8K; E2B Q8_0 approved (F16f-a) | short (and Q8_0 depth) teacher-forced gates against llama.cpp and transformers; all 7 GGUFs D-142 qualified vs `llama.cpp v1.0.0`: E4B Q8_0 (`1.031–1.207×`, [small-gguf-c1-qualify](experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md)), QAT Q2_K_XL (`1.119–1.697×`, [batch2](experiments/m35-perf-audit/track1-batch2-rerun.md)), QAT Q4_K_XL (`1.037–1.304×`, [batch4](experiments/m35-perf-audit/track1-batch4-rerun.md)), BF16 (`1.014–1.362×`, [batch5](experiments/m35-perf-audit/track1-batch5-rerun.md)), QAT Q4_0 (`1.075–1.376×`, [batch5](experiments/m35-perf-audit/track1-batch5-rerun.md)), Q4_K_M (`1.047–1.340×`, [batch8](experiments/m35-perf-audit/track1-batch8-rerun.md)), and E2B Q8_0 (`1.062–1.205×`, [fair-control](experiments/m35-perf-audit/track1-gemma4-fair-control.md)) |
| [Gemma 4 12B](#gemma-4-12b) GGUF Q8_0 and Q4_K_M | target | `approved` | Q8_0 **`qualified`** (7/8 `faster` `1.207–1.806×`, `c4_decode` `1.128×` `parity`); Q4_K_M **`qualified`** (8/8 `faster` `1.113–2.912×`, `c4_decode` `1.426×` @ `12e77532`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`gemma-4-12b-it-q8_0`, `gemma-4-12b-it-q4_k_m`, `APPR-G412`) | passes pre-registered 5-geometry self-variance bounds against `llama.cpp` v0.9.0 on short (1,023 targets) and depth (9,215 targets), 4-slot contamination (0.0 solo-vs-batched NLL drift); Q8_0 [track1-greedy-unblocked-qualify](experiments/m35-perf-audit/track1-greedy-unblocked-qualify.md) (`n=3` dual ABBA vs `llama.cpp v1.0.0`: **`QUALIFIED`**, 7/8 `faster`, `c4_decode` `1.1278×` `[0.9963, 1.2767]` `parity`, `cache_n_violations=0`, diagnostic `greedy_ok=false`); Q4_K_M [track2g-gemma4-12b-q4km-qualify](experiments/m35-perf-audit/track2g-gemma4-12b-q4km-qualify.md) (`n=4` dual ABBA vs `llama.cpp v1.0.0` @ `12e77532`: **`QUALIFIED`**, 8/8 `faster`: `prefill_8k` `1.1130×`, `decode_8k` `2.9121×`, `c1/c2/c4_decode` `1.7029×`/`1.9884×`/`1.4259×`, `c1/c2/c4_wall` `1.6627×`/`1.7978×`/`1.4061×`, `cache_n_violations=0`, diagnostic `greedy_ok=false`); prior [track1-post02aa821e-rerun](experiments/m35-perf-audit/track1-post02aa821e-rerun.md), [track1-small-near-qualify](experiments/m35-perf-audit/track1-small-near-qualify.md) |
| [Gemma 4 26B-A4B EXL3](#gemma-4-26b-a4b-and-31b) 2.54 and 4.10 bpw (`turboderp/gemma-4-26B-A4B-it-exl3`) | target | `approved` | **Both `qualified`** (2.54 bpw 9/9 `faster`, `1.027–2.125×`; 4.10 bpw 9/9 `faster`, `1.023–2.184×`, `n=4` @ `b5e452b3`) | Served (M3.5 D2f-2a, on the shared engine; no drafter); both rates approved in `approvals.cc` (APPR, 2026-11-20: envelope 8,192 context, four owners) | in Gemma 4's own turn, mean |dNLL| against transformers BF16 inside the truth-spread bounds on both rates (4.10 bpw 0.1855-0.1877 against 0.194; 2.54 bpw 0.4785-0.4803 against 0.485; ExLlamaV3 0.1866-0.1899 / 0.4783-0.4812); Track 2M/2O D-142 ABBA × 4 vs ExLlamaV3 v1.6.6 @ `b5e452b3`: **2.54 bpw `QUALIFIED`** (`t1-g426-254-b5e452b3`, [report](experiments/m35-perf-audit/track2mo-gemma4-26b-254-qualify.md), `9/9 faster`: `8k_c1_prefill` `2.0271×`, `8k_c1_decode` `1.1334×`, `1k_c1/c2/c4_decode` `1.2450×`/`1.0301×`/`1.0268×`, walls `1.6821–2.1248×`); **4.10 bpw `QUALIFIED`** (`t1-g426-b5e452b3`, [report](experiments/m35-perf-audit/track2lmo-muse-g426-410-qualify.md), `9/9 faster`: `8k_c1_prefill` `2.1013×`, `8k_c1_decode` `1.1070×`, `1k_c1/c2/c4_decode` `1.1971×`/`1.0361×`/`1.0227×`, walls `1.6827–2.1837×`) |
| [Gemma 4 26B-A4B NVFP4](#gemma-4-26b-a4b-and-31b) (`nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00`) | target | `approved` | **`qualified`** (D-142 5/5 blocks `1.005–1.270×`, `greedy_ok=true`) | Served (M3.5 `APPR-G4-NV-26B`, on the shared engine; no drafter): context 8,192, 4 slots (`gemma-4-26b-a4b-nvfp4`, artifact `de8e5b24…`) | passes pre-registered truth-spread bounds against `transformers` BF16 `sdpa` and `vLLM v0.33.0` (5,115 turn rows at `n512`/`n8`/`n1`), 4-slot contamination 0.0 `max_abs_nll_diff`; [d256-f32q-unify](experiments/m35-perf-audit/track2-d256-f32q-unify.md) D-142 **QUALIFIED** (`5/5` blocks, `greedy_ok=true`, `prefill_8k` `1.1246×`, `decode_8k` `1.2523×`, `c1` `1.2695×`, `c2` `1.0570×`, `c4` `1.0048×`, 0 slower wall cells vs `vLLM v0.33.0`; prior [nvfp4-qualify](experiments/m35-perf-audit/track1-gemma4-nvfp4-qualify.md), [report](experiments/m35-g4nv26/README.md)) |
| [Gemma 4 31B EXL3](#gemma-4-26b-a4b-and-31b) mul1 4.00, 3.00, 2.50, 2.00 bpw and mcg 3.00 bpw (`turboderp/gemma-4-31b-it-exl3`) | target | `approved` (all 5) | **all 5 `qualified`** (9/9 `faster` each: 2.00 `1.030–2.613×`, 2.50 `1.032–2.778×`, 3.00 `1.010–2.505×`, 4.00 `1.007–2.472×`, 3.00 mcg `1.011–2.645×`) | All five rates approved in `approvals.cc` (G4-31 & large-corpus re-gate, 2026-11-21: envelope 8,192 context, four owners; no drafter) | in Gemma 4's own turn against transformers BF16: 4.00, 3.00, 2.00 mul1 inside truth-spread bounds on 5,115 rows; 2.50 mul1 and 3.00 mcg pass every statistic on the 20-doc large-corpus re-gate (20,460 rows); 4-slot contamination 0.0 (`exl3-opt2-contam`); D-142 interleaved ABBA (`greedy_ok=true`, [track2m-gemma4-exl3-qualify](experiments/m35-perf-audit/track2m-gemma4-exl3-qualify.md), [track2-exl3-decode-speed](experiments/m35-perf-audit/track2-exl3-decode-speed.md), [track1-near-qualify-sweep](experiments/m35-perf-audit/track1-near-qualify-sweep.md)) vs ExLlamaV3 `v1.6.6`: **all 5 rates `QUALIFIED` (9/9 `faster` each)**: 2.00 mul1 (`n=4` @ `a4004083`, `1.0304–2.6130×`), 2.50 mul1 (`n=3`, `1.0315–2.7784×`), 3.00 mul1 (`n=6`, `1.0096–2.5045×`), 4.00 mul1 (`n=7`, `1.0073–2.4720×`), 3.00 mcg (`n=4` @ `a4004083`, `1.0111–2.6454×`) |
| [Gemma 4 31B NVFP4](#gemma-4-26b-a4b-and-31b) (`nvidia/Gemma-4-31B-IT-NVFP4@4135a98a`) | target | `approved` | `qualified` (8/8 `faster`, 4/4 dual blocks `greedy_ok=true`, `1.014–1.319×`, `c4_decode` `1.0204×`) | Served (M3.5 `APPR-G4-31B-NVFP4`, on the shared engine; no drafter): context 8,192, 4 slots (`gemma-4-31b-it-nvfp4`, artifact `52782f78…`) | in Gemma 4's own turn against transformers BF16 `sdpa` (5,115 rows): `n512`/`n8`/`n1` all PASS truth-spread bounds (`0.287–0.384` mean \|dNLL\|, `135–256` hard, `+1.33..+6.76%` PPL vs bounds `0.451 / 341 / 11.089%`, closer to truth than vLLM); 4-slot contamination `0.0` drift; [track2h-gemma4-nvfp4-qualify](experiments/m35-perf-audit/track2h-gemma4-nvfp4-qualify.md) (`4e22ce8a`, `--equiv-bound 0.01`, `n=4` dual blocks vs `vLLM v0.33.0`, `greedy_ok=true`): **8/8 `faster`** (`prefill_8k` `1.3189×`, `decode_8k` `1.0406×`, `c1_decode` `1.0462×`, `c2_decode` `1.0461×`, `c4_decode` `1.0204×`, `c1/c2/c4_wall` `1.0445×`/`1.0338×`/`1.0142×`) |
| [Gemma 4 assistants](#gemma-4-26b-a4b-and-31b) for 26B-A4B and 31B (Q8_0) | drafter | `approved` | **Both `qualified`** (26B: `6/6 faster` `1.190–1.371×`; 31B: `5 faster, 1 parity` `1.051–1.312×`, `n=3` @ `e3cce838`) | Served (M3.6, on the shared engine), with its target | M3.7 W6 D-142 `n=3` ABBA vs `llama.cpp v1.0.0` MTP (`--spec-type draft-mtp --spec-draft-n-max 3`) @ `e3cce838` ([report](experiments/m37-roofline/mtp-gemma4-abba-qualify.md), `cache_n_violations=0`): 26B **`QUALIFIED`** (`6/6 faster`: `c1/c2/c4_decode 1.2325×`/`1.2421×`/`1.1900×`, walls `1.3029×`/`1.3647×`/`1.3714×`; `c1 greedy_ok=true`, diagnostic batched-MoE C2/C4 `greedy_ok=false` non-blocking under D-085/D-142); 31B **`QUALIFIED`** (`5/6 faster`, `1/6 parity`, `greedy_ok=true`: `c1/c2/c4_decode 1.1167×`/`1.0610×`/`1.0507×` [1sLB `1.0000×` `parity`], walls `1.2515×`/`1.2662×`/`1.3124×`); the 31B screen's transactions byte-exact (below) |
| [Llama 3.2 1B Instruct](#llama-32-1b-instruct) Q8_0 and Q4_K_M | target | `approved` | Q8_0 **`qualified`** (`1.090–2.385×`, 8/8 `faster`); Q4_K_M **`qualified`** (`1.061–2.449×`, 5/5 required cells `faster`, 0 `slower`) | Served (M3.5, on the shared engine) | paged-correct; Q8_0 D-142 qualified (`8/8 faster`, `greedy_ok=true`) vs `llama.cpp v1.0.0` in 5 paired ABBA blocks ([track1-q8-post81b12a79](experiments/m35-perf-audit/track1-q8-post81b12a79.md)); Q4_K_M D-142 qualified (`5/5` required cells `faster`, `prefill_8k` `1.0609×` `[1.0288, 1.0941]`, `decode_8k` `2.4492×`, C1/C2/C4 `2.1428×`/`1.5087×`/`1.1312×`, `greedy_ok=true`, `cache_n_violations=0`) vs `llama.cpp v1.0.0` in 5 paired ABBA blocks ([track2-small-prefill-qualify](experiments/m35-perf-audit/track2-small-prefill-qualify.md)) |
| [Phi-3.5-mini-instruct](#phi-35-mini-instruct) Q8_0 | target | `approved` | **`qualified`** (`1.041–1.370×`, 8/8 `faster`) | Served; quality gate vs llama.cpp 10 of 10 and speed above llama.cpp v0.6.0 (F9a, [report](experiments/m35-f9a-phi35-commandr/README.md)); D-142 qualified (`8/8 faster`, `greedy_ok=true`) vs `llama.cpp v1.0.0` in 5 paired ABBA blocks ([small-gguf-c1-qualify](experiments/m35-perf-audit/track2-small-gguf-c1-qualify.md)) | LongRoPE table by context (RE-076) |
| [Command-R 7B](#command-r-7b) (`c4ai-command-r-v01` / `Command-R-7B`) Q8_0 | target | `approved` | **`qualified`** (8/8 `faster`, `1.037–1.351×` vs `llama.cpp v1.0.0`, ABBA × 9) | Served; quality gate vs llama.cpp 10 of 10 and speed within D-085 of llama.cpp (prefill and batch faster, decode 0.96x) (F9a, [report](experiments/m35-f9a-phi35-commandr/README.md)) | normal tokens outside the byte alphabet accepted; stop pinned by template hash; D-142 qualified (`9/9` blocks, `8/8 faster`, `0 slower`, `greedy_ok=true`, [track1-small-near-qualify](experiments/m35-perf-audit/track1-small-near-qualify.md); prior [track1-small-gguf-sweep](experiments/m35-perf-audit/track1-small-gguf-sweep.md) & [track1-q8-post81b12a79](experiments/m35-perf-audit/track1-q8-post81b12a79.md)) |
| [Bonsai-27B](#bonsai-27b-and-ternary-bonsai-27b) Q1_0 | target | `approved` | **`qualified`** (8K pf `1.0685×`, 8K dec `1.0339×`, C1/C2/C4 dec `1.0519/1.0345/1.1668×`, 8/8 `faster`) | Served (M3.5 `APPR-F9b-BONSAI`, on the shared engine): context 10,240, 4 slots (`bonsai-27b-q1_0`, artifact `230937be…`); Q4_1 DSpark drafter unmapped | 10 of 10 Q-gate vs PrismML llama.cpp (`prism-b12128-d7b2896`), C4 contamination 0.0 diff; D-142 ABBA × 4 (`track2-q1-abba4`, [track2-bonsai-q1-decode-qualify](experiments/m35-perf-audit/track2-bonsai-q1-decode-qualify.md)): `greedy_ok=true`, `cache_n_violations=0`, 8/8 `faster` (`8K_prefill` `1.0685×`, `8K_decode` `1.0339×`, `1K_C1_decode/wall` `1.0519/1.0516×`, `1K_C2_decode/wall` `1.0345/1.0578×`, `1K_C4_decode/wall` `1.1668/1.1532×`) ([F9b](experiments/m35-f9b/README.md), [F9b-SPEED](experiments/m35-f9b-speed/README.md)) |
| [Ternary-Bonsai-27B](#bonsai-27b-and-ternary-bonsai-27b) PQ2_0 (and Q2_0) | target | `approved` | **`qualified`** (`prefill_8k` `1.1108×`, `decode_8k` `1.0424×`, `c1/c4_decode` `1.0249/1.0997×` `faster`; `c2_decode` `1.0287×` `parity`) | Served (M3.5 `APPR-F9b-BONSAI`, on the shared engine): `PQ2_0` approved at context 10,240, 4 slots (`ternary-bonsai-27b-pq2_0`, artifact `3fc02885…`); `Q2_0` (`37f1a896…`) bit-identical shard/spec; Q4_1 DSpark drafter unmapped | 10 of 10 Q-gate vs PrismML llama.cpp (`prism-b12128-d7b2896`), C4 contamination 0.0 diff; D-142 ABBA × 5 (`t2-pq2-70084ce6-n5` @ `70084ce6`, [track2c-pq2-q16-qualify](experiments/m35-perf-audit/track2c-pq2-q16-qualify.md)): **`QUALIFIED`** (`greedy_ok=true`, `cache_n_violations=0`, `prefill_8k` `1.1108×`, `decode_8k` `1.0424×`, `c1/c4_decode` `1.0249/1.0997×`, `c4_wall` `1.0674×` `faster`; `c2_decode` `1.0287×`, `c1/c2_wall` `1.0070/1.0059×` `parity`, 0 `slower`); prior [track1-bonsai-post4cfcd6aa](experiments/m35-perf-audit/track1-bonsai-post4cfcd6aa.md) ([F9b](experiments/m35-f9b/README.md), [F9b-SPEED](experiments/m35-f9b-speed/README.md)); rotated Hadamard Bonsai-2 variants `prism.hadamard.*` refused (F9c) |
| [Qwen3.8-27B GGUF](#qwen38-27b-gguf-q4_k_m) Q4_K_M | target | `approved` | **`qualified`** (8/8 `faster`, `1.506–3.246×` vs `llama.cpp v1.0.0`, ABBA × 2; zero C4 cross-slot contamination proven) | Served (M3.5, on the shared engine): context 262,144, 12 slots | resident-correct against llama.cpp v0.6.0 on the same GGUF (v1 depth bound failed: 2 hard mismatches, bound 0; passes the v2 bounds from the reference's self-variance); exact across swap paging; D-142 interleaved ABBA vs `llama.cpp v1.0.0` (`track1-b2-qwen27b-r3`, [report](experiments/m35-perf-audit/track1-batch2-rerun.md)): 8/8 `faster` (`1.5063×–3.2455×`), bit-identical C4 slot isolation proven (`c4-bisect-sb2`) |
| [Qwen3.8-27B MTP](#qwen38-27b-mtp-drafter-q4_0) Q4_0 | drafter | `approved` | **`qualified`** (`5 faster`, `1 parity`, `1.028–1.260×`, `n=4` @ `4ff064b8`) | Served (M3.5, on the shared engine), with its Q4_K_M target; speculation is the pair's default | draft logits within llama.cpp v0.6.0's own variance (D-gate passes); greedy equal or near-tie; decode 1.96× plain at C1; Track 2AP D-142 `n=4` ABBA vs `llama.cpp v1.0.0` (`qual-4ff064b8-qwen-spec-abba3`, [report](experiments/m35-perf-audit/track2ap-mtp-qwen38-27b-qualify.md), `greedy_ok=true`, `cache_n_violations=0`): **`QUALIFIED`** (`c1 1.0282×`, `c2 1.2190×` 1sLB `1.0437×` `parity`, `c4 1.0957×`, walls `1.0990×`/`1.2602×`/`1.1971×`); Q8_0 and BF16 siblings import and pass the short draft-logit gate (not approved) |
| [gpt-oss-120b GGUF](#gpt-oss-120b-gguf-mxfp4) MXFP4 | target | `approved` | **`qualified`** (`1.054–1.932×`, 8/8 `faster` vs `llama.cpp v1.0.0`, `n=4` swap ABBA) | Served (M3.5, on the shared engine): context 131,072, 12 slots; harmony through the template interpreter, `analysis` as `reasoning_content` | passes its pre-registered bounds against llama.cpp v0.6.0 at the production chunk of 4,096 (depth 0.522 ≤ 0.563 with Q8_1 activations; loose, within native's chunk-size noise, and partly agreement); **passes its own-weights truth gate** since G2 made Q8_1 activations the default for FP4 weights (owner, 2026-11-06; D-130): an exact forward on the GGUF's weights, mean 0.207 against 0.250 at chunk 4,096, where FP4 activations (now an opt-in) score 0.388 and llama.cpp 0.483; the same weights (safetensors) pass the gate against an exact FP32 forward through transformers' modules (short −0.48%, depth +0.56% PPL), where vLLM is −4.4% to −4.8%; unrounded YaRN confirmed by vLLM rounded; D-142 `n=4` swap ABBA vs `llama.cpp v1.0.0` (`track1-gptoss-abba-2`, `--ignore-eos`, `--ref-context 36864`, [report](experiments/m35-perf-audit/track1-remaining-gguf-sweep.md)): **`QUALIFIED`** (`8/8 faster`, `prefill_8k` `1.9316×`, `decode_8k` `1.0562×`, C1/C2/C4 dec `1.0543×`/`1.1168×`/`1.1088×`, wall `1.0969×`/`1.1508×`/`1.1537×`, `greedy_ok=true`, `cache_n_violations=0`) |
| [gpt-oss-120b EXL3](#gpt-oss-120b-exl3) 4.02 bpw (`turboderp/gpt-oss-120b-exl3`) | target | `approved` | **`qualified`** (`9/9 faster`, `1.054–1.543×`, `n=4` @ `89225654`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`gpt-oss-120b-exl3`, `APPR-GO-EXL3`) | passes all 9 comparisons against ExLlamaV3 v1.6.6 (`native-c512`/`c8`/`c1` vs `exl3-c512` governing and `exl3-c0`/`c8`, 4,092 targets) under pre-registered self-variance bounds (mean \|ΔNLL\| 0.08204–0.10015 ≤ 0.121, hard 27–48 ≤ 123, PPL −1.33% to +1.71% within ±4.64%); Track 2S D-142 ABBA × 4 (`t1-gptoss-exl3-89225654-2` @ `89225654`, `greedy_ok=true`, [audit](experiments/m35-perf-audit/track2s-gptoss-exl3-qualify.md)): **`QUALIFIED`** (`9/9 faster`: `8k_c1_prefill` `1.5427×`, `8k_c1_decode` `1.0651×`, `1k_c1_decode` `1.0830×`, `1k_c2_decode` `1.0686×`, `1k_c4_decode` `1.0536×` `[1.0406, 1.0669]`, walls `1.2948–1.3569×`) ([GO-EXL3](experiments/m35-go-exl3/README.md), [GO-EXL3-SPEED](experiments/m35-go-exl3-speed/README.md)) |
| [gpt-oss-20b GGUF](#gpt-oss-20b-gguf-mxfp4) MXFP4 | target | `approved` | **`qualified`** (8/8 `faster`, `1.060–1.257×` vs `llama.cpp v1.0.0`, ABBA × 2; zero C4 contamination, tighter than `v1.0.0`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`gpt-oss-20b-mxfp4`) | passes pre-registered 5-geometry self-variance bounds against `llama.cpp` v0.6.0 on short (1,023 targets, PPL +12.02% ≤ 52.20%, mean \|ΔNLL\| 0.43629 ≤ 0.584, hard 150 ≤ 390) and depth (9,215 targets, PPL +35.40% ≤ 59.75%, mean 0.56260 ≤ 0.661, hard 2,073 ≤ 5,559); D-142 interleaved ABBA vs `llama.cpp v1.0.0` (`track1-go20b`, [report](experiments/m35-perf-audit/track1-gguf-rerun.md)): 8/8 `faster` (`1.060×–1.257×`), bit-identical C4 slot isolation proven (`c4-bisect-sb2`, `first_delta=0.0`, strictly tighter than `v1.0.0`) ([GO-20B](experiments/m35-go20b/README.md)) |
| [MiMo-V2.6-Flash-RL EXL3](#mimo-v26-flash-rl-exl3) 2.27 bpw (`benthecarman/MiMo-V2.6-Flash-RL-exl3`) | target | `approved` | **`qualified`** (9/9 `faster`, `1.023–1.200×`, `n=4`, `greedy_ok=true`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`mimo-v2.6-flash-rl-exl3`, `APPR-MIMO-EXL3`) | passes all 15 comparisons against ExLlamaV3 v1.6.6 (`short` 9/9, `depth` 6/6) under pre-registered self-variance bounds and 4-slot contamination (`greedy_ok: true`); Track 2O D-142 ABBA × 4 (`t1-moe-exl3-c6502f19-2` @ `c6502f19`, `greedy_ok=true`, [audit](experiments/m35-perf-audit/track2o-mimo-exl3-qualify.md)): **`QUALIFIED`** (`9/9 faster`, `0 slower`: `8k_c1_prefill` `1.2004×`, `8k_c1_decode` `1.0456×`, `1k_c1/c2/c4_decode` `1.0504×`/`1.0595×`/`1.0226×`, walls `1.1083–1.1473×`) ([MIMO-EXL3](experiments/m35-mimo-exl3/README.md), [MIMO-EXL3-SPEED](experiments/m35-mimo-exl3-speed/README.md)) |
| [Muse Glimmer 30B GGUF](#muse-glimmer-30b-gguf-q4_k_m) Q4_K_M | target | `approved` | **`qualified`** (`7 faster`, `1 parity`, `1.004–1.101×`, `n=4` @ `b5e452b3`) | Served (M3.5, on the shared engine): context 131,072, 12 slots, prefill chunk 1,024; the checkpoint's and the GGUF's chat templates through the interpreter | passes its pre-registered bounds against llama.cpp v0.6.0 in all 10 comparisons (five reference geometries, short and depth); 8K/32K prefill +10.1%/+9.1% and decode +2.7%/+3.6%; C1–C12 medians +1.6%, +0.4%, −1.2%, −1.1%, −8.4%, greedy rule 0 breaks; memory 1.096×; 131K in 150.5 s against 162.8 s; swap 12/12 exact; Track 2L D-142 `n=4` dual ABBA vs `llama.cpp v1.0.0` (`t1-muse-g426-b5e452b3` @ `b5e452b3`, [report](experiments/m35-perf-audit/track2lmo-muse-g426-410-qualify.md)): **`QUALIFIED`** (`7 faster`, `1 parity`, `0 slower`, `greedy_ok=true`, `cache_n_violations=0`: `prefill_8k` `1.1009×`, `decode_8k` `1.0172×`, `c1_decode` `1.0296×`, `c2_decode` `1.0038×` `[0.9897, 1.0180]` LB `0.9934×` `parity`, `c4_decode` `1.0457×`, walls `1.0267–1.0706×`); NVFP4 (ModelOpt) and EXL3 (4.0 bpw) import and pass their short gates against vLLM (on the bound file's floor of 1 hard mismatch, the prose rule gives 0) and ExLlamaV3, with 8K prefill −65.7% and −76.7% (EXL3 decode −20.1%) recorded as failures |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) GGUF `Q4_K` + DFlash-2 (`QAD NVFP4`, `INT4 fractional_q4`, `BF16`) | target + drafter | GGUF `Q4_K` + DFlash-2: `approved`; NVFP4/INT4/BF16: `open` | GGUF `Q4_K` + DFlash-2: **`qualified`** (`18/18 faster`, `1.359–3.050×` vs `llmp-llamacpp-reference:20261207`, `n=3` C1 / `n=5` C2&C4) | Served on the shared engine (`muse-glimmer-1.5-30b-q4_k` `f8df3b37…` + `dflash2-muse-glimmer-1.5-30b-q4_k` `247b4e49…`, context 16,384, 4 slots); NVFP4, INT4 `fractional_q4`, and BF16 (+ ViT-G/14 + DFlash-2) import and run on the shared engine (not approved in `approvals.cc`, D-128) | ATEM 1.5 chat/reasoning/tool-call `16/16` pass across all 4 formats ([B4](experiments/prem4-muse15-b4/README.md), [B5](experiments/prem4-muse15-b5/README.md), [B6](experiments/prem4-muse15-b6/README.md)); GGUF `Q4_K` + DFlash-2 D-142 dual ABBA vs `llmp-llamacpp-reference:20261207` (`b5_d142_gguf_n5.json`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`): **`QUALIFIED`** (`18/18 faster`, C1 `1.363–3.050×`, C2 `1.373–1.850×`, C4 `1.359–1.798×`); INT4 `fractional_q4` W4A8/W4A16 `17/18 faster, 1/18 parity` vs `main` (`1.19–1.37×` prefill, `1.72–3.17×` decode; `sglang`/`vllm` lack `fractional_q4`); NVFP4 `sglang`/`vllm` fail loading packed FP4 `embed_tokens` (`6656 vs 3328`); BF16 `NOT_QUALIFIED` vs `sglang` in B6 `n=5` swap ABBA (`bf16-v3.json`: `4 faster, 2 parity, 6 unresolved, 0 slower`; `c4_1k_prefill 1.0343×`, `c4_8k_decode 1.0327×`, `c1_1k_decode 1.1392×`, `c2/c4` decode `1.0095–1.0580×`) |
| [Qwen3.5 Dense & MoE](#qwen35-dense-and-moe) (Qwen3.5-4B NVFP4 GGUF, Qwen3.6-35B-A3B MLX) | target | `4B`: `approved`; `35B`: `open` | `4B`: **`qualified`** (`1.022–1.093×`, 8/8 `faster`); `35B`: `slower` | `Qwen3.5-4B NVFP4 GGUF` **Served (M3.5, `Q35-SPEED`)**: context 10,240, 4 slots (`qwen3.5-4b-nvfp4-gguf`, artifact `d73a66cd…`); `Qwen3.6-35B-A3B MLX` (`27d99644…`) quality-gated (short passes truth, depth hard mismatches open), not approved | `4B NVFP4 GGUF`: closer to BF16 truth than llama.cpp on every metric (F17/Q35-DQ), 4-slot contamination `0.0` drift, D-142 **QUALIFIED** (`8/8 faster`, `greedy_ok=true`, `cache_n_violations=0`) vs `llama.cpp v1.0.0` in 9 paired ABBA blocks (`track2-nvfp4-abba6`, [track2-qwen35-4b-nvfp4-qualify](experiments/m35-perf-audit/track2-qwen35-4b-nvfp4-qualify.md); prior [track2-small-prefill-qualify](experiments/m35-perf-audit/track2-small-prefill-qualify.md)): `prefill_8k` `1.0241×` `[1.0202, 1.0279]` (D-130 W4A16 BF16 activations vs llama.cpp W4A4), `decode_8k` `1.0216×` `[1.0046, 1.0390]`, C1/C2/C4 dec `1.0527×`/`1.0593×`/`1.0929×`, wall `1.0492×`/`1.0525×`/`1.0816×`; `35B-A3B MLX`: passes 8K decode (`1.009×`), C1 (`1.019×`), C2 (`1.382×`), C4 improved `+9.4%` to `0.905×` (`166.66` vs `184.23` tok/s), 8K prefill `0.839×` (`6,147.7` vs `7,324.2`); [report](experiments/m35-q35-speed/README.md); plan.md Q35 |
| [Nemotron-H / 3.5](#nemotron-h-and-nemotron-35) (Nemotron 3 Super 120B-A12B NVFP4; 3.5 Super VL 120B NVFP4; Bolt-74B-A9B-24GB; 30B-A3B) | target / vision encoder | Super/Bolt/Lightning: `approved`; VL/others: `open` | Super **`qualified`** (`n=3`, `1.032–1.103×` @ `d26015f3`); Bolt **`qualified`** (`n=5`, `1.006–1.202×` @ `992159a7`); Lightning **`qualified`** (`n=3`, `1.012–1.128×`, `7 faster, 1 parity` @ `5d7df2d1`) | Nemotron 3 Super 120B NVFP4 served (M3.5 `APPR-F11-NEMOTRON`, on the shared engine): context 8,192, 4 slots (`nemotron-3-super-120b-a12b-nvfp4`, artifact `ba2b9951…`); Bolt-74B-A9B-24GB served (M3.5 `APPR-NB-BOLT`, on the shared engine): context 8,192, 4 slots (`nemotron-3.5-bolt-74b-a9b-24gb`, artifact `34b5d1ed…`); Lightning 30B-A3B NVFP4 served (M3.5 `NB-Lightning-Truth`, on the shared engine): context 8,192, 4 slots (`nemotron-3.5-lightning-30b-a3b-nvfp4`, artifact `e8ffa1da…`); 3.5 Super VL 120B NVFP4 (`da5b2650…`) text backbone normalized & `radio_vision` C-RADIOv4-H tower (`2ef2a940…`) GPU-verified 5/5 images (VLM serving/speed open); other formats import-only | Super 120B: Q-gated vs vLLM v0.33.0, 4-slot clean, all 8 D-085 speed cells PASS (`0.934x–1.052x`, peak 75.26 GiB, [F11-Nemotron](experiments/m35-f11-nemotron/README.md)); post-`d26015f3` D-142 `n=3` swap ABBA vs `vLLM v0.33.0` (`m37-nem-super-qual2`/`-r`, `greedy_ok=true`, `cache_n_violations=0`, [requal](experiments/m37-roofline/nemotron-nvfp4-requal.md)): **`QUALIFIED`** (`6 faster`, `2 parity`, `0 failing`: `prefill_8k 1.0689×`, `decode_8k 1.0977×`, `c1/c2/c4_decode 1.1025×`/`1.0704×`/`1.0399×`, walls `1.0867×`/`1.0460×`/`1.0319×`); Bolt-74B: 6/6 Q-gate PASS, 4-slot clean, peak 24.73 GiB ([NB-Bolt-74B](experiments/m35-nb-bolt/README.md)), post-`992159a7` D-142 `n=5` swap ABBA vs `vLLM v0.33.0` (`992159a7-bolt74b-abba5`, `greedy_ok=true`, `cache_n_violations=0`): **`QUALIFIED`** (`prefill_8k 1.0900×`, `decode_8k 1.2023×`, `c1/c2 1.1948×`/`1.1314×`, `c4 1.0057×` 1sLB `0.9901×` `parity`, walls `1.0031–1.1206×`); Lightning 30B: strictly closer to independent PyTorch/HF BF16-dequant truth than vLLM v0.33.0 on every metric (`5/5` truth bounds PASS), 4-slot clean, peak 20.51 GiB ([NB-Lightning](experiments/m35-nb-lightning/README.md)), post-`5d7df2d1` D-142 `n=3` dual ABBA (`greedy_ok=true`, `cache_n_violations=0`, [requal](experiments/m37-roofline/nemotron-nvfp4-requal.md)): **`QUALIFIED`** (`7 faster`, `1 parity`, `0 failing`: `prefill_8k 1.0670×`, `decode_8k 1.1148×`, `c1/c2/c4_decode 1.1277×`/`1.0424×`/`1.0282×`, walls `1.0733×`/`1.0124×` [1sLB `0.9933×` `parity`]/`1.0186×`); Super VL vision tower: 5/5 images vs PyTorch eager/SDPA (`rel_rms 0.015–0.038`, `min_cos >= 0.9942`, `mean_cos >= 0.99984`, [F13-Nemotron-VL](experiments/m35-f13-nemotron-vl/README.md)) |
| [Kimi-Linear-48B-A3B-Instruct Q8_0](#kimi-linear-48b-a3b-instruct-q8_0-gguf) | target | `approved` | **`qualified`** (`8/8 faster` `1.064–2.089×` vs `v1.0.0`, `n=5`) | Served (M3.5, on the shared engine): context 8,192, 4 slots (`kimi-linear-48b-a3b-instruct-q8_0`) | passes pre-registered 5-geometry self-variance bounds against `llama.cpp` v0.9.0 (`cd959bae b12110`) on short (1,023 targets, worst PPL +1.2172% ≤ 2.6685%, mean \|ΔNLL\| 0.08061 ≤ 0.108, hard 5 ≤ 15) and depth (9,215 targets, worst PPL +0.2136% ≤ 2.0000%, mean 0.07031 ≤ 0.090, hard 15 ≤ 39), and 4-slot contamination is clean; D-142 ABBA × 5 vs `llama.cpp v1.0.0` (`track1-near-qualify-2`, [track1-near-qualify-sweep](experiments/m35-perf-audit/track1-near-qualify-sweep.md)): **`QUALIFIED`** (`8/8 faster`, `0` `slower`, `prefill_8k` `2.0885×`, `decode_8k` `1.0741×` `[1.0636, 1.0847]`, C1/C2/C4 `1.0642×`/`1.1039×`/`1.0713×`, `greedy_ok=true`, `cache_n_violations=0`) ([bring-up](experiments/m35-f6-kimi/README.md), [speed](experiments/m35-f6-kimi/speed-opt.md)) |
| [Kimi Linear, GLM-4.7/5.1 (mapping spike)](#kimi-linear-glm-47-and-mistral-small-4) | target | GLM Q8/MXFP4/Q4: `approved`; others: `open` | GLM Q8_0 **`qualified`** (8/8 `faster`, `1.017–1.831×`, ABBA × 3); GLM MXFP4 **`qualified`** (8/8 `faster`, `1.007–1.522×`, ABBA × 4); GLM Q4_K_M **`qualified`** (8/8 `faster`, `1.066–1.539×`, ABBA × 3) | `Kimi-Linear-48B-A3B-Instruct Q8_0` (D-142 qualified, `track1-near-qualify-2`), `GLM-4.7-Flash Q8_0` (D-142 qualified, `track1-qkg-abba`, [track1-kimi-glm-q8-qualify](experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md)), `GLM-4.7-Flash MXFP4_MOE` (D-142 qualified, `track1-gguf-sweep-1`, [track1-remaining-gguf-sweep](experiments/m35-perf-audit/track1-remaining-gguf-sweep.md)), `GLM-4.7-Flash Q4_K_M` (D-142 qualified, `track1-b4-glm47-q4km-r2`, [batch4](experiments/m35-perf-audit/track1-batch4-rerun.md)), and `Mistral Small 4 119B` GGUFs served in their own sections; `THUDM/GLM-4.7-EXL3` and other Kimi/GLM quants remain Spec & Importer Only (M3.5; reference comparison open) | import-only for unserved quants (KDA delta rule, split `k_b`/`v_b` MLA, top-k routed MoE) |
| [GLM-5.3-Flash EXL3 2.5 bpw + DFlash2](#glm-53-flash-exl3-25-bpw-and-dflash2-drafter) (`glm5_next`) | target + drafter | `approved` (`glm-5.3-flash-exl3-2.5bpw`, `dflash2-glm-5.3-flash`) | `unmeasured` (D-142 `NOT_QUALIFIED`, `n=3` @ `bc76bbbb`: `prefill_8k 0.9881×` [`r1` 3/3 wins], `C1/C2/C4/8K-C1 0.735×/0.805×/0.763×/0.831×`, [report](experiments/glm53-d142-abba-20261214.md)) | Served on the shared engine (`32,768` context, `4` owners, FP8 KV): D-126 quality gates PASS ([W4B](experiments/glm53-w4b-bf16-swiglu-qgate.md), [W7.5](experiments/glm53-w75-exl3-fp8-prefill-qgate.md), [W10](experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md)) | `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77a` + `incoai/GLM-5.3-Flash-DFlash2@bf582e4e`; GB10 W7.5–W15.1 roofline summary in [optimization-inventory.md](optimization-inventory.md#glm-53-flash-exl3--dflash2-gb10-roofline-waves-2026-12-13--2026-12-14-head-bc76bbbb); `8K_natural` PPL `14.270` (`< 14.271` F16 `< 14.414` Mia), `0/0` missing D-126 qualifications, `11.6 s` prewarm (vs Mia `55–94 s`), `captured=0` on 3/3 blocks; open D-142 speculative decode gap vs Mia `DFlash2 + copies` recorded in [glm53-d142-abba-20261214.md](experiments/glm53-d142-abba-20261214.md) |
| [Mistral Small 4 119B](#mistral-small-4-119b) MXFP4_MOE, UD-Q4_K_XL, EXL3 2.03/3.03/4.03 | target | `approved` (all 5) | **all 5 `qualified`** (GGUF UD-Q4_K_XL & MXFP4_MOE; EXL3 2.03/3.03/4.03 `1.003–1.133×`, 0 `slower`) | Served (M3.5, on the shared engine): GGUF MXFP4_MOE & UD-Q4_K_XL (context 8,192, 4 slots) and EXL3 2.03/3.03/4.03 bpw (context 1,048,576, 4 slots, `APPR-MISTRAL4-EXL3`) | GGUF quality-gated against llama.cpp and faster than llama.cpp v1.0.0 in every speed cell (`ud-q4_k_xl` ABBA × 3; `mxfp4_moe` `track1-b3-mistral4-r4` ABBA × 3: 8/8 `faster`, `1.0656–2.6182×`, `greedy_ok=true`, [report](experiments/m35-perf-audit/track1-batch3-rerun.md)); EXL3 2.03/3.03/4.03 pass all quality comparisons against ExLlamaV3 v1.6.6 (`short`, `depth`, `long`, 4-slot contamination, plus 8/8 `chunk = 0` re-gate on 2.03); post-`c4662f74` (4096-row joined prefill) D-142 `n=5` ABBA ([track2d-mistral4-exl3-qualify](experiments/m35-perf-audit/track2d-mistral4-exl3-qualify.md)): 2.03 bpw **QUALIFIED** (`7 faster`, `8k_c1_prefill` `1.0034×` & `1k_c2_wall` `1.0035×` `parity`, `1k_c4_wall` `1.0368×` `faster`), 3.03 bpw **QUALIFIED** (`8 faster`, `1k_c4_decode` `1.0064×` `parity`, `1k_c4_wall` `1.0319×` `faster`), and 4.03 bpw **QUALIFIED** (`8 faster`, `8k_c1_prefill` `1.0053×` `parity`, `1k_c4_wall` `1.0505×` `faster`, all `greedy_ok=true`); prior [post-caac385e](experiments/m35-perf-audit/track1-mistral4-exl3-postcaac385e.md) ([F8](experiments/m35-f8-mistral-small-4/README.md), [F8-EXL3-SPEED](experiments/m35-f8-exl3-speed/README.md)) |
| [Inkling 2 Mini](experiments/m35-ink4/README.md#ink-4b-the-full-model-logits-gate-against-vllm-2026-11-21-failed-on-an-nvfp4-scale-atom-import-bug-passes-after-its-fix) official NVFP4 + MXFP8 ModelOpt (`thinkingmachines/Inkling-2-Mini@ed40e7da`) | target / vision encoder / drafter | target & vision: `approved`; DSpark: `open` | target: **`qualified`** (`33d7ea1a-ink-abba4`, 8K pf `1.098×` [M3.7 `e4bad1ec` `+9.36%` to `3416.3 tok/s`], 8K dec `1.009×` parity, C1/C2/C4 `1.007×`/`1.043×`/`1.017×` faster, [report](experiments/m35-perf-audit/inkling-2-mini-abba-qualify.md)); vision: **`qualified`** (`w7-vis-ink-abba-final` @ `c6fad5d2`, `1.3700×` faster vs `ink_vision_ref.py`, `1.076×` vs unspiked `15.37 ms`, [report](experiments/m37-roofline/inkling2-mini-vision-abba-qualify.md)) | Served (M3.5, `APPR-INK` + `C8B`, on the shared engine): context 10,240, 4 slots (`inkling-2-mini`, artifact `f447ea0a…`) + 23-layer `inkling2_vision` tower (`inkling2-mini-vision-bf16`, artifact `8c1712e9…`, multimodal chat Q-gated on GB10 `c8b-ink-vlm-gate4` vs `vllm-ink`: 32/32 exact greedy token match on `photo.jpg`/`progressive.jpg`, `step0_kl <= 4.7e-11`, multi-image + C2 batching + multi-turn verified); folded DSpark drafter (`e08a45c7…`, `INK-DSPARK`) quality-verified & chat-faster (`1.107×`), held out of `approvals.cc` pending C2/C4 verify MoE speed | quality-gated in [INK-4b](experiments/m35-ink4/README.md) (depth 6/6 PASS vs vLLM 8192; short closer to F32 truth than vLLM) and [INK-10](experiments/m35-ink10/README.md) (short 7/7 PASS vs PyTorch PR BF16 truth); D-142 official `n=4` `--mode dual` ABBA vs `vllm-ink` (`llmp-vllm-ink-reference:20261120`, `spark-b`, `33d7ea1a-ink-abba4` @ `33d7ea1a`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/inkling-2-mini-abba-qualify.md)): **QUALIFIED** (`prefill_8k` `3104.96` vs `2827.74` = `1.0981×` faster, `decode_8k` `35.70` vs `35.38` = `1.0091×` parity / 1sLB `0.9906×`, `c1` `36.67` vs `36.43` = `1.0068×` faster, `c2` `57.36` vs `54.98` = `1.0434×` faster, `c4` `83.21` vs `81.84` = `1.0167×` faster, walls `1.0012×` parity / `1.0217×` faster / `0.9926×` unresolved); vision tower (`inkling2_vision`, 422 tensors, 636.6 MB): 5/5 images vs PyTorch FP32 truth (`rel_rms 0.0053–0.0105`, `min_cos >= 0.9993`, `mean_cos >= 0.99994`) and BF16 SDPA (`rel_rms 0.019–0.046`, `min_cos >= 0.9772`, [INK-VISION](experiments/m35-ink-vision/README.md)); DSpark drafter ([INK-DSPARK](experiments/m35-ink-dspark/README.md), folded `e08a45c7…`): 65/65 exact walks & 455/455 top-1 folded vs unfolded, 2.66 tok/verify (`dr=7`) vs `vllm-ink` 2.50, C1/C2/C4 `greedy_ok: true`, exclusive `--gpu` chat 36.46 vs 32.93 tok/s (`1.107×`, `+21.6%` on code) at `dr=4`/`auto`, C2/C4 128-tok batch below plain (`40.4/52.7` vs `50.1/67.4`, verify MoE open); DSpark approval, GGUF, and MLX remain open (plan.md INK) |
| [Frontier Models (GPT-OSS, MiMo-2, Llama 4 Scout, Muse Glimmer)](#frontier-architectures-gpt-oss-mimo-2-llama-4-scout-muse-glimmer) | target | Scout/gpt-oss/MiMo/Muse: `approved`; others: `open` | Scout **`qualified`** (8/8 `faster`, `1.047–1.473×` vs `v1.0.0`, ABBA × 3); see family rows | Llama 4 Scout GGUF UD-Q4_K_XL approved & D-142 qualified (`track2-gguf-abba3`, [report](experiments/m35-perf-audit/track2-gguf-moe-quant.md)); gpt-oss-120b (GGUF, EXL3), gpt-oss-20b (GGUF, D-142 qualified), MiMo-V2.6-Flash-RL (EXL3) and Muse Glimmer 30B (GGUF) served; the rest (Qwen3-Next, LFM2, MiniMax, Tiny-Aya, other Scout/gpt-oss/MiMo-2 formats) spec and importer only (M3.5; reference comparison open) | Scout: quality against llama.cpp, 8/8 `faster` vs `llama.cpp v1.0.0` (`1.0467–1.4733×`, `greedy_ok=True`); others import-only (swiglu_oai, separate output gate, expert/router bias) |
| [AWQ, GPTQ & compressed-tensors](#awq-gptq-and-compressed-tensors-models) | target | `approved` (Llama 3.3 70B × 3) | **All 3 `qualified`** (AWQ 8/8 `faster` `1.005–1.043×`; GPTQ 8/8 `faster` `1.008–1.200×`; W4A16 8/8 `faster` `1.006–1.202×`) | Llama 3.3 70B AWQ, GPTQ and compressed-tensors served (M3.5, F11-4, 2026-11-18) | Llama 3.3 70B AWQ, act-order GPTQ and act-order compressed-tensors served (approved in `approvals.cc` since F11-4: 10,240 context, four owners; [F11-4](experiments/m35-f11-4/README.md)): teacher-forced against vLLM and an FP32 forward of the same weights, GPTQ and compressed-tensors pass and are quality-qualified (native 3–4× closer to the truth than BF16 vLLM); AWQ passes since F11-2a's F16 tiles for F16 models (0.00106 short, 0.00141 depth against vLLM's 0.0027/0.0030); AWQ is D-142 **performance-qualified** (`kQualified`) vs vLLM v0.33.0 in `affine-wave-abba1` (n=4 interleaved ABBA, 8/8 `faster`, `greedy_ok=true`, `cache_n_violations=0`: 8K prefill `1.0428×`, 8K decode `1.0211×`, C1/C2/C4 decode `1.0115×`/`1.0054×`/`1.0052×`, C1/C2/C4 wall `1.0166×`/`1.0172×`/`1.0244×`, [Track 2 AWQ qualification](experiments/m35-perf-audit/track2-affine-wave-qualify.md)); GPTQ and compressed-tensors (`W4A16`) are D-142 **performance-qualified** (`kQualified`) post-Track 2AY vs `vLLM 0.1.dev20073` (per RE-072) in `n=4` swap ABBA (`cb8f45b3-abba-gptq`: 8/8 `faster` `1.0083–1.1997×`, [GPTQ report](experiments/m35-perf-audit/track2ay-llama70b-gptq-qualify.md); `cb8f45b3-abba-llama70b`: 8/8 `faster` `1.0062–1.2024×`, [W4A16 report](experiments/m35-perf-audit/track2ay-llama70b-w4a16-qualify.md)) |
| [Drafter Pipeline Families](#drafter-pipeline-families) (`EAGLE-3`, `DFlash2`, `LiLiCorr`, MTP, Assistants) | drafter | DFlash2: `approved`; EAGLE-3/LiLiCorr: `open` | DFlash2 **`qualified`** (`6/6 faster`, `1.012–1.488×`, `n=4` @ `56f9b8ef`) | DFlash2 for Qwen3.8-27B served ([D-gate](experiments/m35-qwen38-27b-dflash2/README.md), slice P2b); EAGLE-3 drafter mapping (`src/spec/mappings/drafters.{h,cc}`) that composes onto a gpt-oss target, but every import still refuses (YaRN `truncate: false`; no joined-tap feature input); LiLiCorr refused (math not implemented) | DFlash2 (Qwen3.8-27B): teacher-forced draft logits and walks within llama.cpp's own variance for Q4_0/Q8_0/BF16; D-142 `n=4` ABBA vs `llama.cpp v1.0.0` (`56f9b8ef-dflash2-abba4-r2`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/dflash2-qwen38-27b-abba-qualify.md)): **`QUALIFIED`** (`6/6 faster`: `c1 1.0118×`, `c2 1.2220×`, `c4 1.4881×`, walls `1.0816×`/`1.2601×`/`1.4196×`); others not qualified |
| [Multimodal Vision & Audio Encoders & EmbeddingGemma 2](#multimodal-vision-and-audio-encoders) (`EmbeddingGemma-2`) | encoder / embedding | `approved` (EmbeddingGemma-2 + 16 encoders) | EmbeddingGemma-2 **`qualified`** (4/4 `faster`, `2.064–3.176×`, ABBA × 3); **16/16 encoders `qualified`** (`1.035–1.650×`, 0 `unmeasured`) | Vision towers (P3a, P3b-1b, P1c, C8B), E4B's audio tower (P4b: chat `input_audio` and `/v1/audio/transcriptions`), E4B's vision tower beside it in one model (AUDIO-3) and P5b video are served; `EmbeddingGemma-2` (`embedding_gemma2`) is **Served (M3.5, `APPR-EMB`)** on `/v1/embeddings` (`embeddinggemma-2`, `8a0a721f…`, context 2,048, 16 slots); other encoders are not implemented and refuse with `400` (`C8` open) | `EmbeddingGemma-2`: batched `/v1/embeddings` + Matryoshka Q-gated vs `transformers 5.22.1` FP32 (`0.999990–0.999998` cosine, 0 primitive fallbacks) and D-142 interleaved ABBA × 3 (`track1-b3-emb-r2`, [report](experiments/m35-perf-audit/track1-batch3-rerun.md)): 4/4 `faster` (`B=1 3.031×`, `B=8 3.176×`, `B=16 2.617×`, `B=32 2.064×` vs `transformers 5.22.1` BF16); vision & audio encoders D-142 interleaved ABBA (`track2-enc-abba-final`, [report](experiments/m35-perf-audit/track2-encoders-speed.md); `enc-rem4-abba-final` + `enc-rem4-audio-n5`, [report](experiments/m35-perf-audit/track2-encoders-remaining4.md)): 11/16 encoders `qualified` (`gemma-3-4b-it-qat-vision-f16` `1.4509×`, `gemma-4-26b-a4b-it-vision-bf16` `1.3998×`, `gemma-4-31b-it-vision-bf16` `1.3965×`, `llama-4-scout-17b-16e-vision-bf16` `1.3408×`, `gemma-4-e4b-it-audio-safetensors` `1.3068×` vs HF BF16, `gemma-4-e4b-it-vision-bf16` `1.2566×`, `qwen3.8-27b-vision-bf16` `1.2266×`, `clef-vision-bf16` `1.2098×`, `clef-flash-vision-bf16` `1.2018×`, `mistral-small-4-119b-vision-bf16` `1.0618×`, `gemma-4-e4b-it-audio-bf16` `1.0347×` vs `llama.cpp mtmd`); M3.7 W7 qualified the final 5 encoders — all 4 Gemma-4 QAT vision towers (`1.6355×–1.6503×` vs `llama.cpp mtmd`, `mean_cos >= 0.9988`, [report](experiments/m37-roofline/gemma4-qat-encoders-abba-qualify.md)) and `inkling2-mini-vision-bf16` (`1.3700×` vs `ink_vision_ref.py` post-`c6fad5d2`, [report](experiments/m37-roofline/inkling2-mini-vision-abba-qualify.md)) |
| [Decision Models over Jev /v1/systemone](#decision-models-over-jev-systemone) (`Clef`, `Clef-flash`, `Clef-omni`, `Nemotron-3.5-Decision-8B`) | decision target | Clef/Clef-Flash/Clef-Omni: `structural` (D-119) + vision `approved`; **Nemotron-3.5-Decision-8B BF16 & NVFP4: `approved`** | Clef & Clef-Flash GGUF **`qualified`** (`44/44` text+image cells `1.06×–2.05×` faster than `llama.cpp`, `c8d-clef-all1` & `c8d-clef-diag3`); Clef-Omni C4 batch `1.54×` faster than PyTorch BF16; **Nemotron-3.5-Decision-8B BF16 & NVFP4 `qualified`** (55/55 `faster` across `n=3` ABBA) | Clef-Flash, Clef (BF16/Q4_K_M/Q8_0, text + images), Clef-Omni (BF16, text + DeepStack vision + AuT audio), and **Nemotron-3.5-Decision-8B (BF16, NVFP4)** served on `/v1/systemone`, batched, explicit `25,344` (`prefill_chunk = 32,768`, Nemotron) / `32,768` / `262,144` context verified | Nemotron-3.5-Decision-8B (`ministral3`, standalone `lm_head` scoring + `decision_attention_layout` + shared-state KV reuse): BF16 GB10 `69/69` `0` flips (`worst |dp| = 0.0143`), NVFP4 GB10 `W4A4+W8A8` (`0` `noul`/`choice` flips vs `nvfp4_fp32`, `1` `score` flip on bimodal `q09_financial_risk`), `sm_89` `W4A16+W8A8` & `sm_86` `W4A16+W8A16` NVFP4-only (`0` `noul`/`choice` flips, `69/69` & `63/63`), D-142 `n=3` ABBA (`m311-b3b-abba2`, `--equiv-bound 0.01`, [report](experiments/m311-0-nemotron-decision/README.md)): BF16 `1.1355–5.8725×` e2e (`1.1038–5.7907×` vs ref `model_ms`), NVFP4 `1.6282–10.6890×` e2e (`1.6218–10.5401×` vs ref `model_ms`) and `1.4310–2.1222×` vs `llmp` BF16; NVFP4 beats `clef-flash-q8_0` `2.00×` cold 1K (under `state_sees_no_questions`), `9.20×` warm 4K, `3.84×` `c4_shared`. Clef: per-option probabilities within bounds of upstream PyTorch (BF16) and llama.cpp's own `/v1/systemone` (GGUF) for every quant; Track D (`VisionLlm` `retained_geometries = 8`) cut multi-image ViT encode `3.0×` (`0.155 → 0.054 s`), closing Clef-Flash Q8_0 text-only `case 4` solo (`0.00171 / 0.00326` PASS) and pushing all 44/44 GGUF text+image cells to `1.06×–2.05×` faster than `llama.cpp`; Clef-Omni upstream BF16 self-variance `0.0701` exceeds `llmp` worst delta `0.0609` (`c8f-omni-selfvar3`), 12/12 exact top-1, DeepStack vision tower (`351` tensors, `c8j-gb10-vision-verify3`: `mean_cos 0.9989–0.9998` across all 12 `{main,ds0,ds1,ds2}` outputs) + generalized mid-layer residual injection, and AuT audio tower (`525` tensors, `c8i-aut-f32-ref`: `min_cos 0.9993–0.99999`; E2E `/v1/systemone` audio `c8i-clef-omni-sys1-llmp8`: `p_spoken 0.9762` vs `0.9764`); TypeSafe SDKs unmodified, [P1](experiments/m35-p1-clef-decision/README.md), [P1b](experiments/m35-p1b-clef-omni/README.md), [P1c](experiments/m35-p1c-clef-images/README.md) |
| [Media Generation & Speech Models](#media-generation-and-speech-models) (`Ming-Image`, `MiniMax-H3`, `LTX-2.5`, `Breeze-TTS-2`, `Kokoro`, `Whisper-large-v3-turbo`, `Qwen3-TTS`) | generation / speech / MCP | Ming-Image/Qwen3-TTS(5)/Breeze/Kokoro/Whisper: `approved`; MiniMax-H3/LTX-2.5: `open` (served on `/v1/videos`) | Ming-Image **`qualified`** (3/3 `faster`, `1.111–1.160×`, ABBA × 4); Qwen3-TTS **5/5 `qualified`** (`1.11–2.18×`, incl. `1.7b-base` post-`d2a3e3c2` 6/6 `faster` `1.46–1.95×`, [report](experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md)); Breeze **`qualified`** (6/6 `faster`, `1.528–2.772×`, ABBA × 4 @ `9159009e`); Kokoro **`qualified`** (6/6 `faster`, `1.027–1.349×`, ABBA × 3); Whisper **`qualified`** (7/7 `faster`, `1.035–2.091×`, ABBA × 3) | `/v1/audio/speech` serves and approves `Qwen3-TTS` 12 Hz (`qwen3-tts-12hz-0.6b-customvoice` `078430fb…` `QUALIFIED` 7/7 `faster` `1.67–1.97×`; `qwen3-tts-12hz-0.6b-base` `b0f9a5aa…` `QUALIFIED` 6/6 `faster` `1.11–2.06×`; `qwen3-tts-12hz-1.7b-voicedesign` `accb49b7…` `QUALIFIED` 6/6 `faster` `1.29–2.18×`; `qwen3-tts-12hz-1.7b-customvoice` `e216bf5b…` `QUALIFIED` `1.14–2.07×`; `qwen3-tts-12hz-1.7b-base` `1a9216a0…` `QUALIFIED` post-`d2a3e3c2` 6/6 `faster` `1.46–1.95×` ([M3.7 report](experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md)); prior [Qwen3-TTS ABBA report](experiments/m35-perf-audit/qwen3-tts-variants-abba-qualify.md)), `Breeze-TTS-2` (`breeze-tts-2`, `a3a1d35b…`; P6b: 0.0% WER vs upstream; D-142 interleaved ABBA × 4 `breeze-9159009e-abba` @ `9159009e` on `spark-b`, 8 distinct prompts at checkpoint-default sampling `T=0.9 top_k=50 rep_pen=1.1`, 0 runaways across 192 utterances, [report](experiments/m35-perf-audit/breeze-tts2-abba-qualify.md): **`QUALIFIED`**, 6/6 `faster` vs `llmp-tts-reference:20261103` — `c1/c2/c4 inv_rtf` `1.6030×`/`1.7927×`/`2.7722×`, `c1/c2/c4 wall_s` `1.5283×`/`1.7060×`/`2.6209×`), and `Kokoro-82M` (`kokoro-82m`, `fb4c2405…`; P6c/P6c-SPEED/P6c-TF32/Track 2: `0.98366` log-STFT cos vs `kokoro 0.9.4`, `track2-kokoro-qval11`; D-142 interleaved ABBA × 3 `track2-kokoro-abba6`: 6/6 `faster` C1 `1.0269×` / C2 `1.2663×` / C4 `1.3494×`, [report](experiments/m35-perf-audit/track2-kokoro-breeze.md)); `/v1/audio/transcriptions` serves and approves `Whisper-large-v3-turbo` (`whisper-large-v3-turbo`, `795c93a1…`; WH / WH-KV-SPEED / WH-FP16-SPEED / `APPR-WH` / Track 2: 0.0000 WER vs HF across all 6 clips + C2; D-142 interleaved ABBA × 3 `track2-whisper-c2-abba20`: 7/7 `faster` C1 `1.2561×–2.0912×`, C2 `1.0350×` `[1.0025, 1.0686]`, [report](experiments/m35-perf-audit/track2-whisper-c2.md)); `/v1/images/generations` serves and approves `Ming-Image-0.1-Design` (`ming-image-0.1-design`, `be69bc1c…`, 5-component RGBA pipeline, `P7b-Ming` + Track C: 1024² `30.13 dB` RGBA PSNR / `0.9993` cos vs upstream PyTorch `c8c-ming-qgate1`; true batched `n=2/4` and cross-bucket mixed-prompt `n=2` `42.76–42.98 dB` vs solo `c8c-ming-review-fix`; D-142 dual interleaved ABBA × 4 `review-ming-abba-r2` on `spark-b` vs `llmp-hf-reference:20261103` `Ming-Image@3515cd7b` BF16, [report](experiments/m35-perf-audit/ming-image-abba-qualify.md): **`QUALIFIED`**, 3/3 `faster` — `c1_512` `1.1112×` `[1.0786, 1.1447]`, `c1_1024` `1.1151×` `[1.0795, 1.1518]`, `c4_512` `1.1597×` `[1.1542, 1.1652]`, and `1.0939×/1.1015×/1.1422×` faster even vs `ref` pure GPU `gen_s`, `QUALIFIED` in `ImageApprovals()`); `/v1/videos` serves T2V + raw-image I2V for `LTX-2.5` (`9d0e3a36…`, GB10 `c8g-ltx25-i2v-gb10`: T2V `20.35 dB` PSNR / `0.9519` SSIM / `2.74 s`, VAE encoder `cos 0.999965`, I2V Frame-0 `45.57 dB` / 9-frame mean `30.54 dB` PSNR / `0.9846` SSIM, `257 KB` I2V MP4 in `3.06 s`) and `MiniMax-H3` (`4650d632…`, GB10 `p8-minimax-gpu11`: 22-frame T2V `24.53 dB` PSNR / `0.9664` SSIM / `0.9962` cos; `c8h-vae-enc-gb10-final`: 118-tensor `MiniMaxH3VideoEncoder3d` `cos 1.0` / `rms 0.00075` single & tiled wired into FL2VA DiT conditioning) outputting RGB-only MP4s (`EncodeMp4Rgb8WithPcm16` standalone ISO-BMFF audio muxer is implemented and unit-tested, awaiting audio VAE wiring) and `499 → kCancelled` job lifecycle | `Qwen3-TTS` 0.6B ([P6a](experiments/m35-p6a-qwen3-tts/README.md)), `Breeze-TTS-2` ([P6b](experiments/m35-p6b-breeze/README.md)), `Kokoro-82M` ([P6c](experiments/m35-p6c-kokoro/README.md)), and `Whisper-large-v3-turbo` ([WH](experiments/m35-wh/README.md)) approved in `SpeechApprovals()` |
| [Qwen2.5-0.5B-Instruct FP16](#m2-fixtures) | target | `approved` | **`qualified`** (`8/8 faster` `1.0595–2.8294×`, ABBA × 9) | Served (M3.5, on the shared engine) | paged-correct; D-142 ABBA × 9 vs `llama.cpp v1.0.0` (`track1-qkg-abba`, [track1-kimi-glm-q8-qualify](experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md)): `prefill_7936` `1.0595×` `[1.0345, 1.0851]`, `decode_7936` `2.8294×`, C1/C2/C4 dec `1.9334×`/`1.5232×`/`1.2040×` `[1.1205, 1.2937]`, wall `1.8548×`/`1.4711×`/`1.1795×`, all `faster`, `greedy_ok=true`, `cache_n_violations=0` |
| [Qwen2.5-0.5B-Instruct EXL3](#m2-fixtures) 4.0 and 4.5 bpw | target | `approved` | **Both `qualified`** (4.5 bpw: `8 faster, 1 parity`, `n=4`; 4.0 bpw: `7 faster, 1 parity, 1 non-blocking unresolved wall`, `n=3` @ `5d7df2d1`) | Served (M3.5, on the shared engine) | paged-correct; 4.5 bpw D-142 ABBA × 4 vs `ExLlamaV3 v1.6.6` (`t1-q25-exl3-c36d65ef` @ `c36d65ef`, [track2ag-qwen25-05b-exl3-45-qualify](experiments/m35-perf-audit/track2ag-qwen25-05b-exl3-45-qualify.md)): `8k_c1_prefill` `1.0422×`, `8k_c1_decode` `1.1615×`, `1k_c1_decode` `1.2967×`, `1k_c2_decode` `1.1047×`, `1k_c4_decode` `1.0057×` `[0.9925, 1.0192]` LB `0.9959×` `parity`, walls `1.0354–1.2242×`, `greedy_ok=true`; 4.0 bpw M3.7 W6 D-142 ABBA × 3 vs `ExLlamaV3 v1.6.6` @ `5d7df2d1` ([report](experiments/m37-roofline/qwen25-05b-exl3-abba-qualify.md), `greedy_ok=true`): `8k_c1_prefill 1.0848×`, `8k_c1_decode 1.1223×`, `1k_c1/c2/c4_decode 1.3037×`/`1.1162×`/`1.0262×` [1sLB `0.9933×` `parity`], walls `1.0688–1.2280×` (`1k_c4_wall 0.9743×` `[0.9257, 1.0254]` non-blocking `unresolved`) |

## Two-Spark development pair

The [M4 development pair](runtime-serving.md#m4-development-pair) has live
execution evidence. Distributed correctness, serving approval and D-142
qualification remain separate gates. These results apply only to the pair.

| Target | Artifact and placement evidence | Status |
| --- | --- | --- |
| GLM-5.3 Flash, Mia EXL3 v2 4 bpw `d07468e7` | Flexible G=2 `209ab549…`, TP2, EP2 and PP2 | [Live C1/C2/C4](experiments/m4-wave5e-roofline-media.md#paired-sweep), DFlash2 multi-owner policy open |
| GLM-5.3 Flash, NVIDIA NVFP4 `da920bb0` | Flexible G=2 `6be97b22…`, TP2 and EP2 | [Live diagnostics](experiments/m4-wave5e-roofline-media.md#paired-artifacts-and-startup), no paired media qualification |
| DeepSeek V4.1 Flash 1214, Mia EXL3 v3 2.9 bpw `deadcf39` | [Rank-specific TP2](experiments/m4-wave5d-roofline.md), external Engram from `1589ebaa` | [Flexible G=2 `1b5de67d…`](experiments/m4-wave6-exit.md), TP2 8K restore with thinking disabled, default reuse miss open |

Amazon Ergo (`5700ec7d`), Inkling-2-Small (`885d78bf`) and Mistral 5 Flash
(NemoChonk Flash preview, `bc99044e`) remain [M4 candidates](plan.md#m4--two-spark-fast-full-swap--in-progress).
None has a two-Spark qualification here.

## Research candidates

**Multimodal retrieval (M4.1 F3, 2026-12-25).** The [reference generator](../tools/reference/multimodal_embeddings.py)
ran on spark-b with the [archived checkpoints](licensing.md#m4-archived-checkpoints),
`llmp-hf-reference:20261207` (image ID `816592bf9dcc`), PyTorch
`2.15.0a0+fd23299d96.nv26.11` and Transformers `5.27.0`. Both `NVIDIA_TF32_OVERRIDE` and
`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` were set to 0. The query was
“a red square” and the document was a white 224×224 RGB page with a centered
128×128 red square.

| Reference | Query / image rows | Width | PyTorch score |
| --- | ---: | ---: | ---: |
| SigLIP base patch16 224, FP32 | 1 / 1 | 768 | cosine 0.1154379100 |
| ColQwen2.5 v0.2, BF16 backbone | 15 / 75 | 128 | MaxSim 11.8117027283 |

The ColQwen adapter supplies 253 LoRA pairs. The reference merges the 252
language projection updates and the `custom_text_proj` update with the
separate ViDoRe base. It uses the adapter's query and image prompt formats.
Set `LLMP_RETRIEVAL_PROJECTIONS` to the generator's JSONL output to check
the native row normalization and score reduction in
`EmbeddingModelsTest.RetrievalReductionsFromRealProjections`. On the x86-64
CPU build, the absolute score errors on those projected rows were
`2.052112161e-9` for SigLIP and `3.900387284e-7` for ColQwen. These numbers
cover only the reductions. See H3 below for encoder measurements.

For the ColQwen query path, run [the offline merge](../tools/merge_colqwen.py)
in the same reference image with the archive HF tree mounted read-only at
`/hf` and a new output directory as its argument. The merge consumes all
253 adapter pairs in FP32 and rounds each updated matrix back to the source
dtype. On spark-b this produced 436 tensors. The resulting
`colqwen2_5_text` checkpoint contains only the causal text backbone and
biased projection. It cannot encode documents. Its query recipe prepends
`Query: ` and appends ten end-of-text tokens. The native GPU test reads
`LLMP_COLQWEN_ARTIFACT` (the imported artifact directory) and
`LLMP_RETRIEVAL_PROJECTIONS` (the JSONL above). Set `LLMP_TEST_SCRATCH`
to a writable test directory separate from the artifact store.

Before the merge retained M-RoPE sections, the native importer published
`b5c30fd318d2088a6e38570aaf3059fa0250366e4118fda4d20920287cdca1a4`.
The service backend ran the query above from text through normalized host
rows (15 × 128). Minimum per-row cosine against Transformers was
**0.999430467043**. With the **reference** document held fixed, native
query MaxSim was 11.834923170940, absolute difference 0.023220442669.
This isolates the query contribution. The planner reported zero primitive
fallbacks and zero missing numerical qualifications on 14 setup shapes.
The two-slot check on spark-b reproduced the query result after a longer
query, passed the per-row cosine bound (> 0.995) with a concurrent query,
and completed the live request when its peer cancelled before dispatch.

[Query timing](../tools/reference/query_abba.py) before the disposable-KV
cleanup change, on spark-b, exclusive,
C1, context 2048, both models warm, 20 calls per arm, 3 ABBA blocks, includes
tokenization through normalized host rows and excludes JSON. The native
arms took 26.600–26.708 ms/query and Transformers took 30.421–30.586 ms.
Median block speedup was **1.144892×**, geometric mean 1.144963× with
95% paired log-ratio t interval [1.143098, 1.146832]. This measures one
text query only. There is no image timing or multimodal qualification.

**Native retrieval experiments (M4.1 H3, 2026-12-25).** On spark-b,
[the GPU test](../tests/unit/embedding_retrieval_gpu_test.cc) ran separate
prepared spatial components with the same query and page as F3. The test
composes the towers and supplies RGB planes directly. H3b below adds the HTTP path and
serving approvals.

* SigLIP uses Transformers' 64 padded IDs and a native text tower, plus a
  native vision tower with learned-query pooling. The two 768-wide rows had
  cosine 0.999999948381 (text) and 0.999999996136 (image) against Transformers.
  Their native dot product was 0.115429739926, absolute error 0.000008170035.
  The two artifacts are supplied as `LLMP_SIGLIP_TEXT` and `LLMP_SIGLIP_VISION`.
* ColQwen uses `LLMP_COLQWEN_VISION` for the base's windowed vision tower and
  2×2 merger and `LLMP_COLQWEN_MULTIMODAL` for a fresh offline merge retaining
  M-RoPE sections. The test injects 64 patch rows into the wrapped document
  prompt. C1, context 2048, prefill chunk 128, separate query and document
  calls. Minimum cosine over 15 query and 75 document rows against BF16 was
  0.999430463879 and 0.984911238083 respectively. Native MaxSim was
  11.773884677582, absolute difference 0.037818050690. After probing short
  injected prompts during setup, the default 2048-row chunk reproduced those
  results. The final mixed two-slot wave at that default gave query and
  document minima 0.999501691921 and 0.984893618793, and MaxSim
  11.775748729397 (absolute difference 0.035953998875).
* For D-151, rerun the generator with `LLMP_RETRIEVAL_FP32=1` and pass that
  JSONL as `LLMP_RETRIEVAL_TRUTH`. The same merged weights with FP32 arithmetic
  gave a BF16-to-FP32 document minimum cosine of 0.967404352743. Native minima
  against FP32 were 0.999970096026 and 0.992579685018. Maximum per-row cosine
  loss beyond BF16's loss against FP32 was 0 and 0.000869786146 respectively
  (bound 0.005). Native MaxSim differed from FP32 by 0.000194453888.
  For the mixed wave the FP32 minima were 0.999948256183 and 0.994943325627
  with maximum excess 0 and 0.000655409261.

Warm exclusive C1 [ABBA](../tools/reference/query_abba.py) on spark-b, three
blocks, 20 calls per arm, geometric mean speedups over Transformers with
paired 95% intervals. With `LLMP_SIGLIP_ABBA=text` or `vision`, from prepared
host inputs to normalized host rows, text measured 0.907573×
[0.899828, 0.915385] and vision 1.071677× [1.063855, 1.079556].
The F3 text-only ColQwen artifact measured 0.951610× [0.938723, 0.964674]
including tokenization. With `LLMP_DOCUMENT_ABBA=1`, ColQwen document
encoding with a 128-row chunk measured 0.934057× [0.913385, 0.955197].
The final default 2048-row chunk measured 0.893549× [0.870387, 0.917327],
63.794–65.061 ms native and 56.917–58.287 ms in Transformers. This includes native tower switching,
patch transfer, prompt tokenization and normalized host output. Native starts
with RGB planes and Transformers with an in-memory PIL RGB image. Neither
model is performance qualified.

### H3b HTTP retrieval

**Served on spark-b, 2026-12-25.** The [approval table](../src/runtime/approvals.cc)
pins all three receipts and records slower performance. Import the archived
`google/siglip-base-patch16-224` directory without a component selector.
The resulting artifact `8bc77593…` holds both encoders, the native Unigram
tokenizer and the normalization map. The text path pads to 64 positions.
For ColQwen use the merged target `b5c30fd3…` with M-RoPE and set
`encoder` to the base's `--component vision` import `a795d884…` in the same
model entry (context 2048, two slots). Without the encoder it serves text only.

`/v1/models` lists `capabilities.embedding_modalities`. For example,
`{"model":"siglip","input":["a red square",{"file_id":"…"}]}` returns two
vectors in order from `/v1/embeddings`. An `image_url` containing a data URL
also works. Network fetches are disabled. SigLIP supports TEI `inputs` and
Cohere `inputs` or `images`. ColQwen's per-token matrices require OpenAI
full-width float output.

The [live HTTP check](../tools/reference/retrieval_http.py) uses the H3
reference and FP32 JSONL files above. Pass the model alias (`siglip` or
`colqwen`), both paths in that order, and `--port`. It exercises individual
text and PNG data URL calls, then a mixed batch using a `/v1/files` upload.

| Model and batch | Minimum text / image cosine | Native score | Absolute error vs reference / FP32 |
| --- | --- | ---: | --- |
| SigLIP solo and mixed | 0.999999959 / 0.99999999996 | 0.115425253 | 0.000012657 / 0.000012657 |
| ColQwen solo | 0.999430467 / 0.984911239 | 11.773884716 | 0.037818012 / 0.000194493 |
| ColQwen mixed | 0.999501693 / 0.984893613 | 11.775748735 | 0.035953993 / 0.002058511 |

The maximum ColQwen document cosine loss beyond BF16's loss against FP32
was 0.000870 solo and 0.000655 mixed (bound 0.005). Scores are cosine
for SigLIP and MaxSim over 15 query and 75 document rows for ColQwen.

The live HTTP check used a 224×224 image without resizing and batched inputs
on one connection. HTTP parity on real images at multiple resolutions and
across concurrent requests remains open alongside D-142 tuning.

Warm C1 exclusive [ABBA](../tools/reference/query_abba.py) with
`LLMP_RETRIEVAL_HTTP_PORT`, the H3 fixture variables and the same four arm
selectors above. Each cell used three blocks and 20 calls per arm. Native
wall time includes loopback HTTP, PNG intake and JSON response parsing.
Transformers starts with text or an in-memory PIL page and includes the
processor and normalized CPU output. The boundaries differ, so these ratios
describe client cost against an in-process reference. Both models remain
open for performance qualification.

| Input | Native ms | Transformers ms | Geometric speedup [95% paired CI] |
| --- | ---: | ---: | --- |
| SigLIP text | 6.186–6.504 | 4.367–4.450 | 0.6955× [0.6738, 0.7180] |
| SigLIP image | 9.047–9.350 | 12.352–12.753 | 1.3695× [1.3365, 1.4032] |
| ColQwen query | 33.654–34.615 | 30.175–30.383 | 0.8842× [0.8656, 0.9031] |
| ColQwen image | 59.201–60.426 | 57.211–57.633 | 0.9594× [0.9389, 0.9803] |

### EmbeddingGemma 2

`google/embeddinggemma-2` was added to the
[model-family research list](m35-families.md#owner-requested-research-addition-embeddinggemma-2)
at the owner's request on 2026-10-06. **Served (M3.5, `APPR-EMB`):** slice EMB
implemented the bidirectional stateless encoder mapping (`embedding_gemma2`),
`EmbeddingModel`, and batched `/v1/embeddings` with Matryoshka truncation; slice
`EMB-SPEED` added fused stateless attention (`llmp.attn.stateless`, 0 primitive
fallbacks) and packed stateless waves, passing real-weight Q-gate (`0.999990–0.999998`
cosine vs `transformers 5.22.1` FP32) and exclusive `--gpu` speed gate (`B=1: 3.25x`,
`B=8: 2.65x`, `B=16: 2.37x`, `B=32: 1.82x` vs `transformers 5.22.1`), approved in
`approvals.cc` as `embeddinggemma-2` (`8a0a721f…`, context 2,048, 16 slots;
[EMB report](experiments/m35-emb/README.md)).

## Architecture foundations

*All models serve on the shared engine (D-107, D-118). The bounded runners,
plans, graph builders, state layouts and serving classes described in older
reports and in [gemma2.md](gemma2.md), [gemma3.md](gemma3.md), [gemma4.md](gemma4.md)
and [gemma4-assistant.md](gemma4-assistant.md) have been deleted; `src/model/`
holds no LLM family code (`model/gemma{2,3,4}.h` were retired in slice 4b, and
a model's spec is its v1 artifact's). All models passed the 1% speed gate against
their frozen M3 baselines. The historical controls and screens below document the
qualification evidence for each model.*

Production serving in `llmp-runtime` is active across the full M3 + M3.5 model
fleet on the shared component engine (`src/runtime/approvals.cc`, plus D-119
structural admission for unpinned compositions): all M3 core models (`DeepSeek
V4 Flash 0731` + `DSpark`, `Qwen3.8 Flash Next`, `Qwen-Image-2.1`, Gemma 2/3/4)
and the served M3.5 breadth families (`Qwen3.8-27B` GGUF/NVFP4/FP8/EXL3/MLX +
MTP/DFlash2, `Qwen3.5-4B` NVFP4, `Nemotron-3/3.5` Super/Bolt/Lightning NVFP4,
`Kimi-Linear-48B-A3B` Q8_0, `GLM-4.7-Flash` Q8_0/MXFP4/Q4_K_M, `Mistral Small 4
119B` GGUF/EXL3, `Inkling 2 Mini` text + vision, `gpt-oss-120b` GGUF/EXL3 &
`gpt-oss-20b` GGUF, `MiMo-V2.6-Flash-RL` EXL3, `Muse Glimmer 30B` GGUF,
`Llama 4 Scout` GGUF, `Llama 3.3 70B` NVFP4/AWQ/GPTQ/W4A16, `Bonsai-27B` Q1_0 &
`Ternary-Bonsai-27B` PQ2_0, `Phi-3.5-mini`, `Command-R 7B`, `Ming-Image-0.1-Design`
5-component RGBA on `/v1/images/generations`, `EmbeddingGemma-2` on
`/v1/embeddings`, `Whisper-large-v3-turbo` on `/v1/audio/transcriptions`, all 5
`Qwen3-TTS` 12 Hz variants + `Breeze-TTS-2` + `Kokoro-82M` on `/v1/audio/speech`,
`Clef`/`Clef-Flash`/`Clef-Omni` on `/v1/systemone`, and `LTX-2.5` + `MiniMax-H3`
T2V/I2V on `/v1/videos`). Only unserved architectures/drafters (`EAGLE-3`, whose
mapping in `src/spec/mappings/drafters.{h,cc}` still refuses YaRN `truncate: false`
and missing joined-tap features; `LiLiCorr`, refused because its math is not
implemented; and remaining import-only LLM/encoder variants such as `Qwen3-Next`,
`LFM2`, `Tiny-Aya`, `Qwen3.6-35B-A3B` MLX, and unserved video/image checkpoints)
refuse or remain open in M3.7/M3.8:

- **Image generation (`/v1/images/*`, `/sdapi/v1/*`; the chat image route stays `n = 1`):** `NodeBackend::GenerateImages`
  executes `EngineImage` (`Qwen-Image-2.1` and `Ming-Image-0.1-Design`, batched `n` up to 16 with same-prompt and cross-bucket mixed-prompt waves on `Ming-Image-0.1-Design` and `Qwen-Image-2.1`) and
  encodes each generated `width * height * 4` RGBA8 image buffer to PNG; `/v1/images/edits` and `/sdapi/v1/img2img` are explicitly refused (`400`) on T2I-only models (`Ming-Image-0.1-Design`) and where edit diffusion execution is not yet wired.
- **Decision models (`/v1/systemone`):** `NodeBackend::Decide` refuses a model that is not a decision
  model with `400 / invalid_model_type` (`404` for an unknown model) before admission; Clef-Flash and
  Clef are served (P1, P1c, below); Clef-Omni is not (P1b).
- **Speech, transcription, and video routes (`/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/videos`):**
  `NodeBackend` refuses every model but a runnable speech composition with
  `400 / invalid_model_type` (`404` for an unknown model) before admission or any audio decode
  (slice 0g removed the test-only `Served` callback hooks); `Server::Make` registers decision,
  embedding, speech and video compositions as their `EnginePipeline` adapters (I4). `Qwen3-TTS`
  12 Hz 0.6B CustomVoice (`qwen3-tts-12hz-0.6b-customvoice`, P6a-2g/2h), `Breeze-TTS-2`
  (`breeze-tts-2`, P6b, `APPR-TTS`), `Kokoro-82M` (`kokoro-82m`, P6c/P6c-TF32, `0.978×`
  upstream), and `Whisper-large-v3-turbo` (`whisper-large-v3-turbo`, WH / WH-KV-SPEED /
  WH-FP16-SPEED / `APPR-WH`, `0.0000` WER, `0.517x–1.050x` HF across all 6 clips in
  `wh-fp16-speed9`) are served and approved in `SpeechApprovals()`; the rest are not served
  (`C8` open).
  Voice cloning (C7, 2026-11-12): a `/v1/audio/speech` request with `reference_audio` (or its
  transcript `reference_text`, which needs `reference_audio`) is refused with
  `400 / unsupported_parameter` unless the speech model's `EngineSpeech` voice cache
  (`runtime/voice.h`) binds the encoders its `CloningNeeds` name (Qwen3-TTS: a speaker encoder,
  and for a transcript a reference codec); no model binds one until P6a, and no speaker
  embedding or codec code is ever synthesized in their place.
  A model that does not list `speech` in `/v1/models` gets the route's `invalid_model_type`
  refusal first.
- **Multimodal chat intake (`/v1/chat/completions`):** `InspectAndValidateChatMedia`
  validates inline image, audio, and video headers, dimensions, and context token
  budgets. Chat media parts are served per model: `image_url` on the vision-tower models (P3a, P3b-1b,
  P1c), `input_audio` on Gemma 4 E4B (P4b) and `video_url` on Gemma 4 26B-A4B (P5b); every other model
  refuses them with `400` (towers P3b-2, video P5, audio AudioG).

Similarly, production speculative serving in `llmp-runtime` uses `VerifyDraft` and
`SampleDraft` with the DSpark and Qwen3.8 MTP drafters;
host-mediated sampled draft verification (`VerifySampledDraft`), the wave admission's
causal `min_draft_confidence` threshold (`AdmitDraftsByConfidence`; confidence-budgeted
verification, `ChooseWaveConfidenceBudgets`, is a diagnostic, measured slower and off:
[screen](experiments/m35-dspark-confidence-budget/README.md)),
and history-copy drafting (`ProposeHistoryCopyDrafts`, `src/execution/history_drafts.cc`) are
implemented. History-copy drafting beside a drafter measured 0.97 to 1.00 of Qwen3.8-27B's MTP
decode and is not wired. Without a drafter, the model setting `history_rows`
([S3](experiments/m35-history-copy-drafts/README.md)) makes a model speculate from copies of its own
history. It is **7 by default for GGUF `llama` and `qwen2` models of head size 64, Gemma 3 (head size 256)
and Gemma 4 without its assistant (head sizes 256 and 512)** and refused on every other recipe or head size. Its search reaches the whole context (HDraft-b, [report](experiments/m35-hdraft-b/README.md); S3's measurements below used a 4,096-token window). Measured on exactly Llama 3.2 1B Q4_K_M (2.26 times plain, output within 0.17
nats of plain's) and Qwen2.5 0.5B FP16 (2.10 times, 0.007 nats). Unmeasured and so off or refused: head
size 128, Gemma 2, `mistral`, EXL3 and safetensors containers, recurrent-state and other MoE models. The
Gemmas' output equals plain only up to the model's measured batch sensitivity, as llama.cpp's does
([VQ](experiments/m35-vq-verify-equivalence/README.md)), so they were gated on quality instead (slice S3g,
pre-registered, [section 10](experiments/m35-history-copy-drafts/README.md#10-the-gemmas-gated-on-quality-slice-s3g-2026-11-05)):
their choices, teacher-forced under llama.cpp's one-row forward, stay within llama.cpp's own K-row batch
sensitivity, and their free generations' NLL under it within its own spread across ubatch settings; no
cross-request leak and bit-reproducible at C1. Gemma 3 4B QAT decodes 2.29 times plain, Gemma 4 26B-A4B 1.46
and 31B 1.76 times (Gemma 4 passed a second pre-registration with a doubled sample and a bootstrap noise term
after failing the first by one hard choice). The other paths are exercised by unit tests, not by a reference
comparison (while device-native sampled verification without per-pass D2H readback and
GB10 calibration/speed benchmarks remain open), and EXL3 half-bit support compiles the 3
upstream ExLlamaV3 `mul1` K=1..3 half-bit rates (`1.5, 2.5, 3.5` bpw) on GPU with CPU
reference fallback (`ReconstructionTuning` uses tuned facts for `kMcg` while preserving
packed GEMM priority on unmeasured shapes).

Native Gemma 2 and Gemma 3 text imports also accept explicit HF query-scale
metadata, including the 27B scalar values, through the shared components. Gemma
3 conditional checkpoints import their text component and warn about excluded
vision/projector weights. This is structural import support; no new 27B quality,
performance or full-model serving qualification is claimed. Legacy 27B GGUFs
without explicit `attention.scale` require a complete export. Existing pinned
GGUF results below retain their original numerical scope.

Gemma 2 2B Q8_0 has a separate [closed profile and bounded runner](gemma2.md)
for all 288 actual descriptors, with checked quantized readable tails and
allocation-free public binding validation. The authenticated source has a
[deep-verified prepared artifact and representative C1 control](experiments/gemma2-execution/README.md):
all 33 optimized full heads match stock byte for byte; native graph replay,
Clear, initialized-state spill/restore and device-greedy own checks pass.
The opt-in [two-owner decode control](experiments/gemma2-owner2/README.md)
adds funded cap50 attention and wrapped-ring restore-next replay, with zero
strict stock choice differences and 65/66 small plus 66/66 ring exact heads.
The later [bounded ordinary serving slice](experiments/gemma2-serving/README.md)
adds compatible prefill and unequal-width one-row decode with preserved cap50,
per-owner 128/local 4,352 and a separate 256-row wave. Its representative 256/768
prefixes produce 76/76 exact stock full heads; five HTTP/template/restart cases
pass with actual joined groups. The earlier padded short n=2 C2 cycle retained
a 5.78% stock latency gap. At that snapshot, mixed ring/joint-prefill and broader
qualification remained open. This is not a full execution support entry.

A later [GPU-mask transfer](experiments/gemma2-serving/README.md#shared-gpu-masks-2026-10-07)
removes host mask construction/staging from ordinary runners and shares source
validation with Gemma3/Gemma 4. At wrapped 4,352/4,864 prefixes, same-native
prefill improves 6.616% with exact heads/state. Fresh stock teachers preserve
zero strict choices; five HTTP/restart and four checkpoint GPU cases pass.
At that snapshot the fresh n=2 wrapped C2 cycle was 4.586% slower than stock,
with decode within noise. Shared lookahead/capture was subsequently selected;
[128-row actual-root prefill](experiments/gemma-prefill-copies/README.md) then
removed K/V packing. Same-native prefill improves 8.662%; fresh final stock
bookends are level within this short screen (native −0.293% prefill / −0.202%
paid cycle), with exact choices and full final heads. Ordinary adapter state,
kept restart and continuation controls pass. Flexible 2–128-row tiles/tails
are subsequently adopted: same-native 64-row prefill improves 10.474% (n=2),
and fresh 64-row stock bookends are level with exact choices/full heads.
Configured equal-C2 chunks now extend through 256 with a separately funded
512-row wave/two-head envelope, 20 focused controls and exact per-owner
packed/root state/continuation checks. The native 256-row factor improves
prefill 5.096%; fresh stock with matched 4608-cell SWA geometry leaves
+1.242% prefill / +0.797% paid with exact full outputs. Public chunks remain
128; >256, mixed-width roots/cohorts, larger admission and broader gates
remain open.

The subsequent copy-free bounded cap50 owner policy is selected by this recipe.
It preserves original logical attention geometry, 128 rows per owner and local
ring 4,352. Four poisoned operands and 22 focused controls pass; small and
representative wrapped-prefix stock heads are 76/76 and 73/76 byte exact with
zero strict choices, while padded/bounded native state/heads remain exact.
A same-binary n=2 causal screen lowers paid native latency by 5.2588%, to +0.09665%
versus original stock, with identical natural histories/final heads. All five
HTTP cases and two clean restart epochs repeat with actual bounded selections.
This short engine result is not sustained or endpoint parity; broader context,
ring/chunk geometries, memory/swap and cohorts remain open. A later
[near-8K scalar swap](experiments/gemma-near8k-swaps/README.md) checks 8063 saved
tokens and 64 continuation rows at context 8192: both initialized snapshots and
all continuation heads/tokens are exact after returns from Qwen3.8, with retained
graph replay and a worst prepared handoff of 5.911946 s. The repetitive fixture
establishes boundary/state evidence only.

Gemma 3 4B QAT Q4_0 had a separate checked profile and strict
GGML tensor binding (`model/gemma3.h`, retired with v0 serving in slice 4b:
its approval row and stored spec admit it now); the [foundation contract](gemma3.md)
records the approved checkpoint's complete actual descriptor table and
three passing focused CPU controls. Its separate bounded state/input and
descriptor graph/plan foundation passes 13 focused CPU/no-launch controls.
The approved source has a [deep-verified prepared artifact](experiments/gemma3-execution/README.md)
and seven focused import controls. Its shared native runner passes a bounded
C1 own control with exact eager/graph heads, Clear and initialized-state restore.
The primitive stock screen retains one positive-margin greedy difference as
history; explicit checked norm chains then reproduce all 33 bounded stock
heads exactly. Explicit device greedy preserves 32 choices, final heads and
initialized state; the earlier allocation-free public binding screen measured
a short C1 cycle at 0.56% slower than stock backend greedy. The
[bounded C2 decode screen](experiments/gemma3-execution/README.md#independent-prefill-c2-decode-screen)
uses independently-prefilled slots and explicit H8 owner attention: zero strict
greedy differences, 64/66 byte-identical heads and +2.08% paid latency.
A [bounded ordinary serving route](experiments/gemma3-execution/README.md#bounded-serving-unequal-widths-and-wrapped-rings)
now admits rows<=128 and at most two owners at context<=4096, with an explicit
scalar context limit of 8448 and unchanged default 4096. Actual unequal
widths, wrapped rings, partial departure, HTTP/template/cache/stop/SSE and
two-slot checkpoint/restart adoption controls pass. Matching cached scalar
and joined replays remain exact; cold/cached or scalar/joined trajectories
may differ. The independently-prefilled short runner screens are +0.96%
C1/+2.36% C2 paid latency versus stock. The later
[compatible-prefill screen](experiments/gemma3-execution/README.md#compatible-joint-prefill-and-common-attention-reads)
qualifies equal 2–128-row plain chunks with a 256-row total wave, real packed
K/V activations and funded common-width decode padding. Unequal/ring/short
controls pass all 216 strict target transitions with 73/74, 70/74 and 74/74
exact heads; one same-geometry short C2 cycle remains 1.49% above stock.
Actual HTTP joined-prefill/restart controls pass; cold native C2 endpoint
latency improves 14.03% with exact IDs/usage at a separate measured boundary.
The subsequent [copy-free owner policy](experiments/gemma3-execution/README.md#copy-free-bounded-owner-reads--2026-10-07)
uses bounded actual roots at the same logical width. Small/wrapped native
padded/bounded heads and state are exact; fresh stock screens retain 73/74 and
70/74 exact heads with zero strict differences. One short same-binary n=2
screen lowers native paid latency 5.77372%, to −0.29466% versus current original
stock, with identical natural histories/final heads. Four HTTP aggregate cases
and two clean restart epochs pass with actual bounded selections. The
[public scalar 8K boundary](experiments/gemma3-execution/README.md#public-scalar-8k-and-one-model-switch-pair-2026-10-07)
checks an 8192-token literal prefix and 64-token continuation plus one
Gemma3/Qwen model-switch pair. The input repeats a short text; corpus/retrieval,
wider cohorts, maximum-context memory/swap and sustained gates remain open,
without universal parity.

The later [multirow actual-root transfer](experiments/gemma-prefill-copies/README.md)
removes K/V packing for ordinary two-owner 2–128-row chunks, preserving cap0
MMA geometry. Wrapped same-native prefill improves 2.932% / paid cycle 1.242%
(n=2), with exact choices/heads and actual serving/restart state controls.
Primitive/graph bounds qualify trained 131072; public contexts remain unchanged.
The initial 128-row slice adds no fresh stock cycle. The subsequent flexible
extension improves same-native 64-row prefill 2.789%, with exact five-row
serving tails/state/restart. Fresh 64-row stock bookends retain +2.290%
prefill / +1.813% paid cycle; larger compatible rows, mixed-width roots,
cohorts and that diagnostic residual remain open. Aligned GPU-mask/hinted
64-row runner-policy prefill is +0.188% to stock within n=2 movement;
full HTTP publication is separate. Configured equal-C2 chunks now extend
through 256, with 20 focused controls including the maximum 256×131072
primitive boundary and state/restart. The native 256-row factor improves
prefill 0.838%; matched-ring fresh stock retains +3.552% prefill / +2.195%
paid with exact complete outputs. Public chunks stay 128; >256, mixed-width
and larger public admission remain open.

The [internal trained-maximum scalar screen](experiments/gemma3-execution/README.md#internal-trained-maximum-c1-screen-2026-10-07)
also initializes 131,072 positions without a whole-state snapshot, matching all
65 original-reference heads exactly on one 64-target corpus tail. This leaves
public admission, maximum-depth swap/state retention and retrieval open;
initial descriptive native prefill was about 48.7 seconds versus stock's
32.9 seconds. The later [host-mask factor](experiments/gemma3-execution/README.md#global-host-mask-factor-2026-10-07)
reduces a native bookend mean from 49.056 to 43.818 seconds with all 65 heads
unchanged. The later [GPU-mask transfer](experiments/gemma3-execution/README.md#graph-owned-gpu-masks-2026-10-07) reduces one native bookend
mean from 43.401 to 35.304 seconds, with all 65 frozen heads exact; ordinary
bounded serving uses device masks. A fresh reference parity comparison, public
maximum admission and sustained gates remain open.

The [internal grouped H8 foundation](experiments/gemma-h8-wide/README.md) now
checks actual unequal C4/C8/C12 and partial C5..7/C9..11, with twelve independent
states, common read width across attention groups, paired-prefill capacity two
and whole-wave products. One continuous schedule passes 472 heads / 468 targets
with zero strict differences (276 heads exact), exact native own/GPU/state/peer/
restore controls, and explicit every-split funding. Public slots remain two.
The separate C12 short n2 performance gate remains FAIL solely because final
native/stock heads are not byte-exact; all 384 natural choices/cursors and each
engine's own final heads are exact. Maximum final delta is 1.90735e-6 with zero
argmax differences. Descriptive wall is +11.3219% total / +23.5760% decode versus
stock, without parity, concurrency, memory or ordinary wider-admission closure.
The subsequent [whole-C12 bounded-root factor](experiments/gemma-h8-wide-bounded/README.md)
removes representative K/V padding with exact native baseline/candidate choices,
cursors and final heads. Short n=2 decode falls 21.0667% and total paid latency
8.26029%. This internal option remains false by default; the original stock
head-byte FAIL and all broader qualification gates remain open.

Gemma 4 26B-A4B and 31B had checked profiles and strict GGML tensor bindings
(`model/gemma4.h`, retired with v0 serving in slice 4b: their approval rows
and stored specs admit them now; the state and inputs are components). The [foundation
contract](gemma4.md) records actual pinned
metadata, CPU/fake controls and required optimization/batching qualification.
Both approved artifacts had checked import, segmented graphs, a shared native
runner and a [bounded scalar serving route](experiments/gemma31-serving/README.md)
for chat/literal completions, likelihoods and up to twelve independent owners.
The route disables thinking and refuses generated tools; it refused assistants and
speculation until M3.6's shared engine, which serves both profiles' assistants.
The [bounded dense31 production bridge](experiments/gemma31-serving-bridge/README.md)
selects ordinary joined serving, both norm chains and eligible owner attention for
approved 31B artifacts with resolved context at most 8,192 and at most four slots.
Its uncalibrated prefill fallback is 256; smaller explicit overrides remain intact.
The [bounded Gemma26 recipe](experiments/gemma26-production/README.md) selects
joined serving, both norm chains, MoE route/reduce and owner attention for the
approved 26B-A4B artifact under the same bounds, with a 1024-row prefill fallback;
its C1/C4 paid cycles are within 0.6% of stock with stock's exact tokens, and its
1,024-row corpus heads are byte-identical.
Larger configurations retain the prior scalar recipe and 128-row cap. Dense31's
current-pin C1/C4 8K continuations have zero predicted-ID differences and
128/129 and 512/516 byte-exact complete heads; the 1,024-row corpus has
complete head parity. Whole serving cycles were 3.15%/3.51% slower than the
reference at adoption and 0.73%/1.36% after [gap closing](experiments/gemma-gap-closing/README.md). Natural HTTP continuation, stop and departed-client peer
progress pass. These are bounded controls, not sustained performance, broad semantic
quality, assistant admission or long-context qualification.
Both profiles also pass [near-8K scalar model-switch controls](experiments/gemma-near8k-swaps/README.md):
8063 saved tokens at context 8192, exact initialized snapshot SHA-256 and all 64
continuation heads/tokens after each return from Qwen3.8, with retained graph
replay. Worst prepared handoffs are 6.200046 s / 6.294532 s for 26B-A4B / 31B.
This repeated-text boundary establishes no maximum-context or corpus/retrieval
quality result.
The following earlier scalar/diagnostic screens retain their historical pins and failures.
The approved dense 31B artifact executes through the
same native runner with ordinary 1/2/4-request replay and exact checkpoint/spill
controls. Its [bounded representative screen](experiments/gemma31-runner/README.md)
fails against full-fusion llama.cpp (14.61% higher PPL, 330 strict argmax
differences); its unfused diagnostic matches all 1,024 complete heads exactly.
Its explicit default-off [checked norm chains](experiments/gemma-native-norm/README.md)
match all 1,024 stock heads at the same 128-row shape. Paid 8K heads against
the screened ubatch-256 reference differ, and the short speed result is
inconclusive. These scalar route controls do not establish assistant, optimized
batching or full reference qualification.
The separate default-off [joined serving diagnostic](experiments/gemma-joined-serving/README.md)
preserves same-policy solo heads/state at C1/2/4/8/12, but natural fixed-prefix
quality fails against actual multi-sequence stock batches. HTTP controls and
native speedups do not select optimized batching or change supported status.
The 26B
[representative likelihood screen](experiments/gemma-quality/README.md) fails
against fusion-enabled llama.cpp (10.03% higher PPL); its unfused diagnostic
control matches exactly. The [short resident screen](experiments/gemma-performance/README.md)
is 4.33% below the bookended reference rate. The [paid 8K screen](experiments/gemma-prefill/README.md)
records slower prefill (6.931 s versus 2.612 / 2.605 s), with faster native
fixed-prefix decode; known numerical differences keep qualification open.
The bounded dense31 norm result does not close the required full reference,
long-context, selected optimization or optimized-batching support gates.

The [current representative teacher-forcing screen](experiments/gemma-current-quality/README.md)
checks 31B both256 and 26B all1024 with plain norm fusion. All 1,024 complete
31B heads and 1,023 target likelihoods match fresh normal ring-cache stock
exactly. The 26B transfer fails strict quality with nine positive-margin choices,
15 exact heads and +0.0528% PPL. Each policy's own repeat is independently frozen;
these samples add no full-model, frontier-state or optimized-batching support.
A [single routing keep diagnostic](experiments/gemma-keep28-routing/README.md)
then resolves the fixed 26B corpus: keeping layer 28's routing probabilities
matches all 1,024 stock heads exactly. This explains the earlier nine misses
for that recipe; the general selection rule and production qualification remain open.
The [actual refusal observation](experiments/gemma26-routing-gate/README.md)
confirms a weights/logits allocation overlap at 1,024 rows; it supplies no
universal layer or token-count rule.

The [fresh fixed-capacity Gemma26 control](experiments/gemma-fresh-quality-validation/README.md)
freezes native scheduling variation on untouched history 13 and transfers its
unchanged p99 bound to independent history 14. All 17 heldout disagreements fit
the bound and PPL increases 0.1970%, passing the predeclared operational gates.
Strict zero-difference still fails. The measured runtime candidate remains
uncommitted; this bounded C1 result changes no default, admission, previous
failure or broader model-support gate.

The [opt-in owner-cohort engine](experiments/gemma-owner-cohorts/README.md)
adds funded complete C4/C8 attention quads and safe short-read eligibility with
full configured backing. Its 31B C8 factor matches every paid decode head;
Gemma26 passes its unchanged prior margin and conditional-score gates. These
bounded results leave serving defaults, C12, depth and full model support open. A fresh 31B C8 bookend on the same measured candidate is 3.57% slower than stock (155.385 ms), with complete outputs unchanged; this is a short recipe-qualified elapsed comparison.

The [ordinary whole-C12 factor](experiments/gemma-c12-single-wave/README.md)
shares twelve product columns and uses three funded four-root attention quads;
row-invariant waves keep eight. All 384 paid 31B heads match retained stock;
26B retains three positive-margin choice differences, all inside its unchanged
pre-oracle bound. Both 384-target conditional-loss gates pass. The original 8+4
quality failures remain recorded, and serving owner/joined defaults stay off.
These short controls do not close corpus, depth, live-serving or full model support.

The [small real-owner adapter](experiments/gemma-small-owner-attention/README.md)
adds opt-in wholeC2/C3 attention with checked active cache roots and original
whole-stream geometry, preserving C1 and larger quad/tail fallback behavior.
Heads16/32 primitive controls pass, and both approved C2 model screens pass strict
zero-margin choices and independent 64-target conditional-loss bounds. All 64
paid 31B heads match FIRST stock; 26B has 34/66 exact full heads. The 31B C3 short
screen passes strict choices, while C3 transfer and SOURCE14 serving defaults
remain unqualified. Short matched timings
are +1.47%31B with stock spread larger than the mean gap and −1.064%26B; no sustained
parity or full model-support claim follows.

The [common-read C2 repair](experiments/gemma4-common-width/README.md) removes
both profiles' eight unequal-prefix positive-margin differences. Its
[bounded-root transfer](experiments/gemma4-bounded-owner-roots/README.md) removes
temporary K/V copies while preserving original cache bounds, common logical
partitions and exact initialized-state restore/replay. Short 256/768 and physical
ring 2560/3072 controls match all 68 stock heads per profile. The ordinary factory
selects this one-query/C2 recipe at context<=4096 and exactly two configured
slots; internal options remain false by default. Both-profile HTTP joined-wave,
likelihood, cache/SSE/stop/departure and matched cached restart controls pass.
Same-binary short paid latency falls 6.01% / 5.24% (26B / 31B), within 0.1% of
current stock on n2 screens. Wider configured cohorts, compatible multirow
prefill, broader context/memory/swap and sustained qualification remain open.

The [equal-width partial adapter](experiments/gemma-partial-owner-attention/README.md)
adds opt-in whole5/6/7/9/10/11 geometry with bounded active roots and original
whole-grid fixups. N5/N6 primitive controls pass heads16/32 across all three
fixup cases. Gemma31 C5 recovers its original strict/loss failure: zero strict
choices, 160 paid byte-exact heads and −0.20935% 160-target conditional loss against
retained FIRST stock. Serving defaults remain off; unequal widths, other model
partial counts, Gemma26 transfer, full corpus, depth and sustained qualification
remain open.


The [fresh current solo comparison](experiments/gemma-current-reference/README.md)
records stable 26B prefill/decode latency gaps of 2.43%/0.92%. Native 31B prefill
is stable, but reference bookends vary from 12.3124 to 10.9769 s; native is 2.08%
slower than the closing reference and decode is 2.13% slower. These explicit
all1024/both256 research recipes preserve prior native heads/state; known
cross-engine head differences and the separate quality/batching gates remain.

The [independent-cache C4 diagnostic](experiments/gemma-owner-root-c4/README.md)
removes packed K/V copies for the closed 31B context-256 recipe. Paid latency
falls 8.93%; with plain norm fusion the fresh-reference gap is 2.10%, and all
128 complete heads match exactly. The [26B transfer](experiments/gemma26-owner-root-c4/README.md)
reduces latency 7.13% with exact native heads/state, leaving 0.265% latency
excess against fresh stock and the unchanged two positive-margin disagreements.
Wider contexts, quality qualification and production batching remain open.

The shared [planning read index](experiments/gemma-plan-index/README.md) removes
repeated graph scans without changing selected operations or kernel arithmetic.
With the existing default-off 26B `all` and 31B `both` policies, initial matched
ring-cache 8K screens recorded native prefill 15.10% / 13.83% slower and decode
0.61% / 2.00% slower, respectively. Native retained heads, initialized state and
all 32 choices remain unchanged. This planning improvement preserves the existing
policy defaults and does not establish full model or optimized-batching qualification.
Its [exact source-use extension](experiments/gemma-use-index/README.md) further
reduces fresh unchanged-control prefill by 2.80% / 2.31% for those same 26/31
policies. That screen recorded prefill gaps of 12.38% / 11.40% and decode gaps
of 0.55% / 2.32%, with prior native heads, initialized state and choices unchanged. Full qualification
and policy defaults remain unchanged.

Gemma's [state-only prefill](experiments/gemma-state-only-prefill/README.md)
now omits unused final-layer work on non-final, non-scoring prompt chunks in
both scalar serving profiles. Final heads and retained features remain full.
Ordinary and optional-policy controls preserve complete initialized state and
continuation. Measured all1024/both256 prefill improves 3.04%/2.42%; the 26B
reference movement remains unresolved, and quality/batching qualification is
unchanged.

Gemma's [bounded prefill lookahead](experiments/gemma-prefill-lookahead/README.md)
now overlaps next-chunk CPU graph/placement construction with current execution,
with funding, completion and abandoned-hint controls. Exact native heads/state
are preserved; same-binary all1024/both256 prefill improves 1.55%/2.36%. This
changes neither the optional arithmetic policies nor model qualification.

The [checked plain RMSNorm/Mul selector](experiments/gemma-state-only-norm-policy/README.md)
is now a serving default for both approved profiles. Ordinary off/on controls
preserve complete retained heads, initialized state and 32 choices; focused
default continuation and captured replay controls pass. Other experimental
arithmetic policies remain off, and model quality/batching qualification is
unchanged.

## Chat templates

A chat template renders natively when a native renderer is registered for
the SHA-256 of its exact UTF-8 bytes, or when a native family renderer
reproduces it on the probe corpus; any other template renders through the
bounded, sandboxed Jinja-subset interpreter (D-067 as amended 2026-10-02;
[tokenizer.md](tokenizer.md#chat-templates)). An LLM is refused when it
registers only if neither accepts its template, with the template's hash
in the error (`chat::ChatTemplate::ForText`). The registry is `kTemplates`
in [src/chat/chat.cc](../src/chat/chat.cc); its hashes agree with
[tokenizer.md](tokenizer.md#chat-templates) and with the unit tests
(`chat_test`, `chat_template_test`, and `tokenizer_models_test`, which
hashes the model files on a Spark).

| Model | SHA-256 the renderer is keyed on | The bytes hashed | Renderer, stop tokens |
| --- | --- | --- | --- |
| DeepSeek V4 Flash 0731 | `e643c31fcec17f342f72296e02c46d35846bf4c70f6a0271f23bad73fd4eb645` | The 0731 GGUF's `tokenizer.chat_template` (Unsloth's port of DeepSeek's `encoding_dsv4.py`), kept in the artifact's GGUF metadata | `deepseek-v4-flash-0731`; `<｜end▁of▁sentence｜>` |
| DeepSeek V4 community IQ2_XXS | `872492071c22c8d2025238120309ffbddddb666b49f4433f55c19b69bf51af27` | The community GGUF's `tokenizer.chat_template` ("chat-v2", 5,016 bytes), kept in artifact `cd39d504…`'s (v1 `a4fb10cc…`'s) GGUF metadata | `deepseek-v4-flash-chat-v2`; `<｜end▁of▁sentence｜>` |
| Qwen3.8 Flash Next | `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041` | `chat_template.jinja` of `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` (pinned in [pins.json](experiments/fast-swap/pins.json); the MLX baseline ships the same bytes) | `qwen3.8-flash-next`; `<\|im_end\|>`, `<\|endoftext\|>` |
| Qwen3.8-27B GGUF (ggml-org) | `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`, the row above's | The GGUF's `tokenizer.chat_template` (8,952 bytes), kept in artifact `d8810caf…`'s GGUF metadata | `qwen3.8-flash-next`; `<\|im_end\|>`, `<\|endoftext\|>` |
| Qwen3.8 Unsloth GGUFs (Flash Next, 27B) | none pinned; `12827f24…` today | The GGUFs' `tokenizer.chat_template`, Unsloth's variant | `qwen3.8-flash-next-unsloth` by probe equivalence; `<\|im_end\|>`, `<\|endoftext\|>` |
| Gemma 2 2B Q8_0 | `ecd6ae513fe103f0eb62e8ab5bfa8d0fe45c1074fa398b089c93a7e70c15cfd6` (no renderer) | The approved GGUF's `tokenizer.chat_template` (591 bytes), kept in the artifact ([gemma2.md](gemma2.md#serving-admission-foundation)) | the Jinja-subset interpreter; end-of-turn 107 and EOS 1 |
| Gemma 3 4B QAT | `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4` | The approved GGUF's stored template ([HTTP controls](experiments/gemma3-execution/README.md#http-lifecycle-and-retained-conversations)); the same bytes as `unsloth/gemma-3-4b-it@bf46152c`'s ([tokenizer.md](tokenizer.md#chat-templates)) | `gemma-3`; `<end_of_turn>` |
| Gemma 4 26B-A4B and 31B | `845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b` (no pinned renderer hash) | Both approved Unsloth GGUFs' `tokenizer.chat_template` (18,924 bytes), kept in the artifacts ([gemma31-serving](experiments/gemma31-serving/README.md#identities-and-memory)) | `gemma-4-unsloth` by probe equivalence; `<turn\|>`, `<\|tool_response>` |
| Qwen-Image-2.1 | none: the prompt is diffusers `8b3c707e`'s fixed text-to-image string, not a chat template | — | `RenderQwenImagePrompt`; drops the 14 system-turn tokens |
| FLUX.2-klein-9B | none: fixed Qwen3 user/assistant empty-think wrapper (`enable_thinking=False`) | — | `RenderFlux2KleinPrompt` (`"flux2_klein"`); right-pads to `max_sequence_length = 512` |

Templates with no native renderer, which render through the interpreter
where it accepts them: the older DeepSeek `e3aa0d6a` GGUF's (`d05566eb…`,
not checked), the FP16 fixture GGUF's (`d5495a1e…`, not checked) and the
EXL3 fixtures' (`cd8e9439…`, Qwen2.5's, which the template corpus checks
against transformers). Of the 29 corpus templates, 22 interpret
([chat-template-corpus](experiments/chat-template-corpus/README.md)).
Serving them still needs a runner for their architecture. The
checkpoint's `processor/chat_template.jinja` for Qwen-Image (`3636d0f0…`)
is pinned but not used. The options each renderer supports and refuses
are in [tokenizer.md](tokenizer.md#chat-templates).

## DeepSeek V4 Flash 0731

- **Architecture:** `deepseek4` (`spec/mappings/dsv4.*`): hyper-connections,
  window, CSA and HCA attention with the lightning indexer, 256 routed
  experts, three hash-routed layers.
- **Checkpoint:** `unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93`,
  UD-Q2_K_XL, three shards
  ([pins.json](experiments/fast-swap/pins.json)).
- **Artifact:** v0 `8a355bfb…`, from the GGUF by `import_m3.py`
  ([dsv4-native](experiments/dsv4-native/README.md#what-runs)); current v1
  `01a5e5ba…` from the staged, manifest-verified GGUF by `llmp import`
  (previous v1 `d2046349…`). The refreshed spec retains source
  `temperature=1, top_p=1`; the index and encoded payload remain unchanged
  ([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md),
  [sampling refresh and retained numerical failures](experiments/m35-generic-import/deepseek-sampling.md)).
- **Components:** the target; optionally [DSpark](#dspark) as its drafter
  (the configuration's `drafter` key).
- **Template:** `e643c31f…` (above), read from the artifact.
- **Tokenizer:** byte-level BPE from the artifact's kept GGUF metadata
  (129,280 tokens, pre-tokenizer `joyai-llm`).
- **Decoding:**

  | Mode | Where |
  | --- | --- |
  | Greedy, plain | runtime (`--plain`) |
  | Greedy, speculative with DSpark | runtime (the default with a drafter) |
  | Seeded sampling, plain and speculative | the runtime's chat/literal routes; harness histograms qualify the shared sampler, with serving branch/key/resume mapping reviewed ([mapping](experiments/qwen38-concurrent-oracle/README.md#sampling-evidence-applicability)); no new HTTP histogram measurement |

- **FP4 activations (D-130, slice G2c):** `blk.26` and `blk.42`
  `ffn_down_exps` are MXFP4. Since G2 their MMQ products (prefill, and
  DSpark verify steps of 9 rows or more) took Q8_1 activations by default,
  and since G6a take MXFP8 (passage 2.78305 nats; FixedPrompt re-anchored
  on llama.cpp's Q8_1-activation rows; [G6a](experiments/m35-g6a-mxfp8-mma/README.md#5-deepseek-v4-flash-0731-g2cs-method));
  DSpark's own MXFP4 tensors keep FP4 unless the alias sets
  `fp4_activation_encoding = "q8_1"` or `"mxfp8"`. The G2c figures below are
  Q8_1's. Re-gated on quality: the scored
  passage improves from 2.78936 (FP4) to 2.78754 nats over 966 targets,
  FixedPrompt passes against llama.cpp, and the `dsv4_target` and
  `dsv4_dspark` pins were re-recorded (`dsv4_iq2xxs` holds no FP4 and did
  not move). Speed against the FP4 opt-in (speculative waves, four runs a
  cell): prefill 0.2% slower, C1 decode 0.9% slower, C4 decode 5.1% faster (66.80 against
  63.53 tok/s). The drafter's FP4 against Q8_1: the same C1 acceptance
  (0.651), C4 0.622 against 0.617 and +1.9% decode
  ([G2c](experiments/m35-g2-activation-precision/README.md#deepseek-v4-and-dspark-g2c)).
- **Frozen pins (M6 F62, 2026-12-18):** M3.7–M5 kernel and fusion work moved
  every DeepSeek pin, `heads.0` (the 2,560-token prefill head) included,
  continually from 2026-12-02. Against llama.cpp b13043, over 2,047 targets at
  chunks 512 and 1, main is within the pre-registered bounds and no farther
  from the truth than the 2026-11-30 tree: mean |ΔNLL| 0.238 against 0.243,
  and 0.087 against 0.092 to llama.cpp's 8-row geometry. b13043's large-batch
  geometries sit 5.5% PPL above its 8-row one on this GGUF (RE-141). With
  DSpark attached, the target's taps keep two HC residuals in F32 (82 of 84
  BF16 carries), so that pin was gated as its own arm (chunk 512: mean 0.239,
  hard 120, also within the bounds). All three pins were re-recorded
  ([F62](experiments/m6-f62-dsv4-pins/README.md)).
- **Prefill arithmetic:** the runtime serves the output-A/HCA prefill on
  every prefill chunk of 64 to 4,096 rows (both DeepSeek GGUFs), qualified
  against the 32K/128K oracle histories under the tie-aware greedy rule
  (D-085, 2026-10-03), 128K perplexity and the 127K answer task
  ([default-on acceptance](experiments/ds4-output-prefix/README.md#default-on-acceptance)).
- **Target raw masks:** ordinary runners use graph-owned GPU causal/ring masks
  with exact query-row dimensions. A bounded UD-Q2_K_XL C2 ring transfer has
  identical complete heads, choices and initialized states; repeated native
  prefill improves 0.69% (two samples per policy). DSpark's checked opt-in
  noncausal block producer stays off after a neutral short screen; optional
  compressed visible-count masks remain open under their separate contracts. This is an existing-model transfer, not a new competitive
  qualification ([controls](experiments/deepseek-device-masks/README.md)).
- **Context:** exercised at 4,096 (against the oracle) and at 8,704, the
  runtime's original default (8,192 tokens of conversation in the swap
  table); since
  the long-context baseline, through the runtime at `context = 262144`
  with 8K to 128K prompts, and against llama.cpp b11254 at 32K
  ([long-context](experiments/long-context/README.md#phase-2-deepseek-flat-with-depth-2026-09-29):
  greedy within the near-tie bound, perplexity +0.1%, retrieval at 8K to
  128K, a long run repeating bit for bit). Its per-token cost is flat with
  depth but for the indexer (decode 21.9 / 21.2 / 20.5 tok/s at 8K / 64K /
  128K, 1.18–1.22× llama.cpp's; the fast plan's window cache a ring).
  The default is now 262,144. The configuration accepts 512 to the
  checkpoint's trained 1,048,576-token ceiling, checked before model
  allocation; growing state admits physical backing only as it is used,
  within the runtime's memory guard. The final HTTP path completes its
  32K–256K ladder and a 1,038,047-token prompt at 1M capacity with all
  512 outputs, plain and with DSpark
  ([final context study](experiments/m3-final-context/README.md)). Neutral
  completed-answer retrieval also passes 8K–256K in both modes and at
  1M capacity with DSpark; the saved maximum-context continuation remains
  pending. The chat route uses a progress watchdog
  ([deadlines](runtime-serving.md#progress-and-deadlines)). The
  minimum, 512, starts and serves (checked on `spark`, speculative), its
  prefill chunk capped at 384 rows by the 128-position window; the
  default chunk is 4,096 rows to a 262,144-token context, 2,048 above
  ([prefill chunks](runtime-serving.md#prefill-chunks-and-cancellation)).
- **Verified** (on `spark-b`):
  - Exact mode, resident: bit-identical to llama.cpp `b29c606e` unfused
    on the same GGUF, logits and perplexity
    ([dsv4-native](experiments/dsv4-native/README.md#results-spark-b-2026-09-28)).
  - The default fast plan against llama.cpp: greedy equal except
    near-ties, perplexity within 0.5%
    ([dsv4-decode](experiments/dsv4-decode/README.md#results)).
  - Since G1c the router's F32-accumulated product (`router_f32`) runs in
    F32 instead of TF32. The fixed prompt's teacher-forced rows stay
    within 2.0 of llama.cpp v0.6.0, with a changed argmax only where
    llama.cpp's own margin is within its fused-to-unfused spread (1.93,
    an accepted re-registration). The scored passage improves (2.7937 →
    2.7894 nats). Prefill is 2.0–2.5% slower than with TF32
    ([G1c](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)).
    G5 measured its F32 products (the router, the HC `fn` products and the
    indexer's weights projection) under TF32 and they were not shown neutral,
    so all stay exact F32 ([G5](experiments/m35-g5-tf32/README.md)).
  - Its Q8_0 attention products (`attention.mqa`, target and DSpark; not the
    compressor's `comp_kv`/`comp_gate`, which failed DSpark's widened acceptance
    re-gate and stay exact) run the block32 signed-16 (I16) products under their
    own scoped evidence (D3a-h):
    teacher-forced decode-row NLL against llama.cpp v0.6.0 over 4,096 targets
    at chunks 1 and 4 stays within llama.cpp's own spread (PPL 25.257 against
    the exact path's 25.262 and llama.cpp's 25.319), and DSpark's acceptance
    is 0.6550 against 0.6536 (0.6184 against main's 0.6173 at the landed defaults,
    48 turns). FixedPrompt passes its unchanged bound at 1.4030
    of 2.0 (1.4990 on the exact path); the three DeepSeek pins were re-recorded
    after those checks. DSpark's injected products, which run in the target's
    steps (`fc` and each layer's `kv`), take I16 from the drafter stage's own
    facts since the D3a-h remainder: acceptance with the target's tokens held
    fixed is 0.6193 against 0.6184 (48 turns; bound 1.0 pp), and `dsv4_dspark`
    was re-recorded. Against v0.6.0 decode is −0.29/+1.30/+1.24% at C1/C2/C4 (C2 FAIL,
    C4 NOT PASSED at six blocks, timed with the compressor roles also on I16);
    prefill and wall pass; re-gated on spark-b (eight roles, then with the
    injected products) C2 decode alone FAILs at +1.58%/+1.65% and C4 decode is
    2–3% faster (C2 accepted, orchestrator 2026-11-12, D-085; a copy-workload
    C1 gap, D3a-i, is per-prompt drafter acceptance on different text: over 24 copy
    prompts C1 decode is 1.6% faster than v0.6.0, at equal step cost)
    ([D3a-h](experiments/m35-d3a-ggml-v090/README.md#d3a-h-role-scoped-evidence-and-i16-attention-2026-11-12),
    [remainder](experiments/m35-d3a-ggml-v090/README.md#d3a-h-remainder-injected-products-re-gates-and-the-c2-trace-2026-11-12),
    [D3a-i](experiments/m35-d3a-ggml-v090/README.md#d3a-i-the-copy-workloads-c1-gap-2026-11-13);
    D3a-g's withdrawn first attempt: [landed scope](experiments/m35-d3a-ggml-v090/README.md#d3a-g-landed-scope-2026-11-11)).
  - Paged, swapped and restored, bit-identical to the unswapped run, with
    decode graphs replayed across swaps
    ([swap](experiments/fast-swap/swap.md), [graphs](experiments/fast-swap/graphs.md)).
  - Native tokenizer and renderer: token for token with llama.cpp on the
    corpus and the chat fixtures ([tokenizer.md](tokenizer.md#agreement-with-the-references)).
  - Through the runtime: greedy tokens equal the harnesses', speculative
    and plain ([swap](experiments/fast-swap/swap.md#through-llmp-runtime-d-096)).
  - Through the loopback chat route, first and after a swap back: the
    greedy reply equals `llmp-runtime chat`'s on the same prompt, and a
    seeded sampled request repeats exactly (D-097,
    [runtime-serving.md](runtime-serving.md#the-chat-route)).
  - Speed headline: plain decode 1.07–1.09× llama.cpp's
    ([dsv4-decode](experiments/dsv4-decode/README.md#results)).
- **Known divergences:**
  - The fast plan is not bit-identical to llama.cpp: 12 of 256 greedy
    steps against the unfused arm and 6 against the fused arm are
    near-ties; the recorded near-tie bound (6.11) is too loose to be a
    test ([the bound, going forward](experiments/dsv4-decode/README.md#the-bound-going-forward)).
  - Step 93 of `capital`'s forced-rejection run: a 3.62-nat disagreement
    that passes only under 6.11, diagnosed as kernel noise amplified by
    near-tied routing, not a defect
    ([step 93](experiments/dsv4-decode/README.md#step-93-diagnosed)).
  - Step 249 of the 32K long-context prompt: phase 1's fast plan chose
    another token where the oracle prefers its own by 2.62 nats; every
    llmpalooza path has the two within 0.9 nats there, and the phase 2 fast
    plan agrees with the oracle ([step 249](experiments/long-context/README.md#step-249)).
    The [frontier follow-up](experiments/dsv4-frontier-head/README.md#head-arithmetic-and-quality)
    reproduces the disagreement in a current wide-path control matching
    production's compact scheduling floor, with the unchanged 0.947
    bound. Compact-off repeats every logit bit exactly there. Selecting
    ordinary MMA for count-based HCA while retaining CSA/window sharing
    passes fresh 32K/128K controls at that bound (491+21 and 500+12
    equal/near-tie rows), with exact own repeats and common later rows.
    Matched 128K PPL is 1.926517 versus 1.9298. Fresh sampled checks pass
    the fixed TV bound; the final 32K–256K runtime ladder exceeds matched
    llama.cpp speed with memory within 1.025×. The final 1M runtime
    also exceeds both modes' reference speed, with memory within 1.012×.
    Neutral retrieval at 1M capacity passes; maximum-length saved-state
    continuation remains pending;
    historical phase-2 agreement is not a
    current-path blanket pass.
  - The retired harness reference mode (`--exact on`) kept GGML's top-k and
    did not repeat past 4,096 positions (RE-031); the runtime serves the fast
    plan's own indexer, which does.
  - DeepSeek's own `tokenizer.json` differs from the GGUF's tokenizer on
    2 of 184 corpus items (Unicode 16.0 emoji); llmpalooza follows llama.cpp
    and serves the GGUF's.

## DeepSeek V4 community IQ2_XXS

The [ds4 study](experiments/ds4-study/README.md) imports
`antirez/deepseek-v4-gguf@f71f23d552d664e523b422157b2befbf74040380`'s
`DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf`
as artifact `cd39d504…` (v0, M3; the results below are its history). Since
2026-10-16 it serves as v1 `a4fb10cc…`, published by `llmp import` from the
staged, manifest-verified GGUF (24 minutes on `spark-b`), and admitted by its
own approval row (`deepseek-v4-flash-iq2xxs-w2q2k-chat-v2-imatrix-0731`:
contexts to 262,144 and four owners, from the M3 evidence below; DeepSeek's
mapping and policy treatment). The importer takes the file's IQ2_XXS, Q2_K
and F16 tensors, its MTP depth key (no MTP tensors are imported) and its
44-entry layer-type list. The file lists no shared-expert clamps
(`deepseek4.swiglu_clamp_shexp`), so the mapping clamps the shared expert as
the routed experts (10), as M3's profile served it; its stored spec is
byte-identical to the UD-Q2_K_XL target's. D-142 ABBA `n=4` (`spark`
`46d1fdac-ds4-iq2xxs-abba4-r2` vs `llama.cpp v1.0.0`, `--mode swap`,
`--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`): **QUALIFIED
(`7 faster, 1 parity`)** — `pf8k` `985.46` vs `460.30` (`2.1409×`), `dec8k`
`20.58` vs `18.35` (`1.1211×`), `c1` `20.20` vs `18.45` (`1.0949×`), `c2`
`32.82` vs `31.64` (`1.0375×`), `c4` `49.52` vs `48.69` (`1.0172×`, 1-sided
95% LB `0.9910×`, `parity`), walls `1.1491×–1.1721×`. The v1 artifact's own evidence is
one frozen-digest smoke test
(`Dsv4EngineTargetGpu.PublishedIq2xxsMatchesFrozenHeadsStateAndSpill`:
plain greedy on a 2,560-token prompt; heads, tokens, logit rows and state
after each turn and after a spill and restore). It was not compared with the
v0 artifact, ds4 or a speed gate, and no drafter approval names it (DSpark
pairs only with the UD-Q2_K_XL target in v1). Since D3a-h its Q8_0 attention
products (`attn_q_a`, `q_b`, `kv`, `output_a/b`) run the scoped I16 grant; their
decode-row NLL against llama.cpp v0.6.0 on this GGUF (4,096 targets, chunks 1
and 4) passes the pre-registered bounds, and its frozen pin was re-recorded
([D3a-h](experiments/m35-d3a-ggml-v090/README.md#d3a-h-role-scoped-evidence-and-i16-attention-2026-11-12)).
F11 (2026-11-13) moved it again (F16 cuBLAS products in F32): the same measure at 512-row
chunks passes against llama.cpp v0.6.0, and the pin was re-recorded
([F11](experiments/m35-f11-llama33-70b/README.md#8-the-f32-f16-cublas-change-on-served-models)).
M3.7–M5 kernel work moved it again (from 2026-12-04); M6 F62 (2026-12-18)
re-gated it against llama.cpp b13043 (2,047 targets, chunks 512 and 1: PPL
−0.01% and −0.69%, mean |ΔNLL| 0.108 and 0.109, no farther from the truth than
the 2026-11-30 tree) and re-recorded the pin
([F62](experiments/m6-f62-dsv4-pins/README.md)).

In M3, its IQ2_XXS gate/up, Q2_K down and F16 compressor APE tables retain
their original bytes and precision. Plain greedy runs
in the resident native harness through 128,817 prompt tokens, with F16
caches. On the recorded 8K trajectory all 32 argmaxes agree with ds4,
including its F32-cache control, and native forced repeats are bit
identical. A 32K own-plan PPL control is within the existing 3% gate.
On prefill chunks of 64 rows or more the fast plan's default D2R down
product changes its logits (heads move up to 3.87 on partial chunks); its
32K perplexity is within 0.04% of ds4's in 4,096-row chunks, and +0.53%
over the mechanisms-off control with unaligned partial chunks
([stage mechanisms](experiments/ds4-prefill-stages/README.md)).
ds4's default caches use FP8/FP4, so same weights alone do not establish
equivalent cache policies. This variant has no swap/restore or
seeded-sampling evidence in this study.

- **Template:** `87249207…` ("chat-v2", above), read from the artifact;
  its renderer differs from the 0731 template's where the templates do
  ([tokenizer.md](tokenizer.md#chat-templates)). The tokenizer the
  artifact keeps equals the 0731 GGUF's (`tokenizer_models_test`).
- **Through the runtime** (on `spark`, 2026-10-02): `[models.deepseek]`
  with this artifact, `speculation = false`, context 16,384, 2,048-row
  chunks, registers, and one greedy `/v1/chat/completions` turn on
  loopback (system "Be brief.", a question asking for a one-word answer)
  returned reasoning and the answer "Paris", ending at the stop token, 19
  prompt tokens.
  One turn only: no quality, continuation or swap claim.
- **Waves and the fused decode form:** its F16 HC mixing weights now take
  the fast plan's fused form (`llmp.dsv4.hc_mix` widens them to F32
  exactly), so it starts with its request slots (four by default) and decodes in waves
  (between `64faee6` and this fix the runtime refused to start it). Wave
  controls (`--check wave`, 2 and 4 slots, plain): 142/142 and 332/332
  rows byte-identical to each slot alone. Its single-request decode now
  takes the fused form as well; on the forced 8K ds4 trajectory all 32
  argmaxes still agree with ds4, the prefill row is unchanged, the decode
  rows move by at most 5.45 (RMS 0.29) from the unfused form's, and a
  forced repeat is byte-identical. Against ds4's own decode logits the
  fused form's mean RMS is 0.450 (unfused 0.444), its largest difference
  5.86 (unfused 7.35). Timing and HTTP cells:
  [deepseek-batching](experiments/deepseek-batching/README.md#community-artifact-in-waves).
- **DSpark** (2026-10-03): the 0731 drafter runs with this artifact. The
  verify's device lookup of the drafts' rows now takes its F16 token table
  and equals the host's for every token. Greedy speculation has no
  near-tie violations on the eight `--check greedy` prompts (acceptance
  0.48–0.82). Forced rejections leave 0 stale bytes, and DSpark waves at
  2 and 4 slots equal each slot alone. Through the runtime it leads plain
  decode alone (7K C1 +31%, 124-token +54%). At C4 DSpark waves trailed
  plain ones (−6% / −12%). Each wave now chooses DSpark or plain decode
  from counted acceptance against a measured per-width cost, which puts
  C4 1–4% under plain on both artifacts (2–4% once wave lanes sped
  plain waves up more than DSpark's)
  ([deepseek-batching](experiments/deepseek-batching/README.md#adaptive-dspark-and-plain-waves)).

## DSpark

- **Architecture:** `dflash` (`spec/mappings/dsv4.*`): 3 window-only DeepSeek
  V4 blocks, MXFP4 experts, a Markov head; drafts 3 tokens a step.
- **Checkpoint:** `dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf` in the same
  pinned repository and revision.
- **Artifact:** v0 `dd2d3f9c…`, its own artifact; it binds the target's
  token table and head at load (no composition document, D-089's note);
  historical v1 `6b1b9dca…` is bit-identical to v0 with its target
  ([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md)). Its current
  StoredSpec replacement `e14bf29f…` preserves every encoded part and records
  the source block contract. Its runtime/lifecycle control completes, with three
  frozen numerical differences reproduced exactly by the legacy-runtime control;
  numerical qualification remains open. The replacement is installed on both Sparks
  ([migration proof](experiments/m35-stored-drafter/RESULTS.md)).
- **Components:** drafter only; runs with DeepSeek V4 Flash 0731.
- **Template and tokenizer:** its target's.
- **Decoding:** as its target's speculative rows above.
- **Confidence head:** `conf_proj.weight` is bound to the Markov head and
  computed on the device, one probability a draft row; against the
  target's greedy verdicts it is calibrated (cumulative ECE 0.023–0.049,
  AUROC 0.85–0.88, `--check greedy` and agentic prompts, C1 and C4). No
  default policy uses it: the confidence budget measured slower
  ([screen](experiments/m35-dspark-confidence-budget/README.md)).
- **Block masks:** the shared noncausal GPU producer is an explicit checked
  opt-in; host masks remain selected. A short C2 factor preserves complete
  heads, proposals and settled state, but joined-call time is neutral and the
  whole diagnostic takes 0.224% more time (n=2). This is not a serving/reference
  qualification ([block screen](experiments/dspark-device-masks/README.md)).
- **Verified:** greedy speculation equal to plain greedy (bit for bit in
  exact mode; near-ties on the fast plan); forced rejections leave no
  stale state; rollback across a swap; sampled speculation within its
  total-variation bound ([dspark](experiments/dspark/README.md#correctness),
  [dsv4-decode](experiments/dsv4-decode/README.md#results)). Speed
  headline: 1.03× / 1.07–1.08× llama.cpp's DSpark decode on `prose` /
  `code`.
- **Known divergences:** step 93 (above). A new weight type needs its row
  kernel before exact-mode speculation runs on it (D-092).

## Qwen3.8 Flash Next

Ordinary runners now build dense causal masks on the GPU, including each
headed native MTP pass; existing device QSA selection remains separate.
[Transfer controls](experiments/qwen-device-masks/README.md) preserve complete
heads and initialized state, joined replay and spill/restore.
The fresh bounded C1 reference comparison takes 7.067% less time than TensorFold
for target-only generation and 3.237% more time for ordinary lean speculative
generation with the BF16 drafter (n=2, disclosed FP8/state/draft-head policies).
The [optional same-ID Q4_1 draft head](experiments/qwen38-quantized-draft-head/README.md)
takes 1.999% less C1 generation time than fresh public TensorFold, but its
same-native C2 format factor takes 1.482% more time than BF16. BF16 stays the
ordinary configuration. Same-conditioned
Teacher32 agrees 31/32; one reference margin 1.5625 exceeds the unchanged 1.0
bound and remains an open M3.5 quality lead. Same-format GGUF generation takes
5.719% less time than llama.cpp v0.6.0; its single common-history teacher agrees
30/32 with both disagreements inside 1.0. These are short generated-history
controls, not a held-out PPL, all-context or HTTP parity qualification.

- **Architecture:** `qwen4exp` (`spec/mappings/qwen38.*`): hyper-connections, the
  n-gram (PLE) layer, Gated DeltaNet, QSA attention with its indexer, 512
  routed experts top-10 plus a shared expert.
- **Checkpoint:** `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` (ModelOpt
  NVFP4 experts, MXFP8 linears; [pins.json](experiments/fast-swap/pins.json)).
- **Artifact:** v1 `eee2c08a…` (F7c re-import, 2026-11-16: its declared experts record
  `fp4_inputs`; payload and spec as `64c47e5e…`, the SelfArt re-import, 2026-11-16, which keeps the
  checkpoint's tokenizer, template, generation and processor configs, and
  its dense MXFP8 linears take U7d's import-time scale atoms; every other
  tensor byte-identical to the earlier `02354af1…`). `02354af1…` was `llmp
  import`'s; its routed experts relaid out into scale atoms, its norms and A folded, approved with its drafter
  `2cb4cdb8…`: bit for bit as the v0 pair, the speed gate passed against the
  frozen baseline, [qwen-modelopt-v1](experiments/m36-numerical-audit/qwen-modelopt-v1.md)),
  re-imported from v0 `c4fb47a9…`, routed experts in the CUTLASS layout
  (the earlier GGML-layout v0 `67617f87…` has no v1 import; it is no
  longer served or used by any test)
  ([qwen38-native](experiments/qwen38-native/README.md#what-runs)). The
  28.8 GB n-gram table is read by rows from the SSD (D-035).
- **Components:** the target; optionally [its MTP drafter](#qwen38-mtp).
- **Template:** `c3cf9e34…` (above). The artifact keeps neither template
  nor tokenizer, so the configuration names the checkpoint's
  `chat_template.jinja` and `tokenizer.json`.
- **Tokenizer:** byte-level BPE from `tokenizer.json` (NFC, the `qwen35`
  pre-tokenizer).
- **Decoding:**

  | Mode | Where |
  | --- | --- |
  | Greedy, plain | runtime (`--plain`) |
  | Greedy, speculative with MTP (adaptive depth 2–3; fallback cap 65,536, selected artifacts capped at their physical rows) | runtime (the default with a drafter) |
  | Seeded sampling, plain and speculative | the runtime's chat/literal routes; shared sampler and branch/key/resume mapping reviewed ([mapping](experiments/qwen38-concurrent-oracle/README.md#sampling-evidence-applicability)); no new HTTP histogram measurement |

- **Context:** exercised to 8,704 (8,192-token prefill and the swap
  table's 8K conversation); since the long-context baseline, through the
  runtime to its configured maximum, 262,144 (a 258,633-token prompt,
  prefilled in 2,040-row chunks: RE-037), and against Mia's vLLM at 32K
  and 128K ([long-context](experiments/long-context/README.md): greedy
  within the near-tie bound, perplexity −2.1% / −1.4%, retrieval at every
  rung to 256K). Since long context's phase 2 its per-token cost is flat
  with depth to within the indexer's scoring and selection (block keys
  cached, the selection on the device at any depth, attention over the
  2,051 kept cells alone): through the runtime prefill 2,314 / 2,359 /
  2,178 tok/s and plain decode 26.8 / 26.0 / 24.4 tok/s at 8K / 64K / 256K,
  1.2–1.4× and 1.03–1.08× Mia's vLLM from 32K on; bit-for-bit repeatable at
  64K and 128K; speculation with its MTP drafter to the configured
  262,144 ([long-context](experiments/long-context/README.md#phase-2-qwen38-flash-next-flat-with-depth)).
  The default and trained ceiling are both 262,144; registration refuses a
  higher value before model allocation. The minimum, 512, starts and serves
  (checked on `spark`, with MTP: 510 tokens usable), its prefill chunk
  504 rows; the default chunk is 4,096 rows at every context
  ([prefill chunks](runtime-serving.md#prefill-chunks-and-cancellation)).
- **Verified:**
  - Current four-slot NVFP4/MXFP8 waves on one frozen 32K oracle history:
    all eight 512-row cells pass the unchanged near-tie rule (477 agreements,
    35 near-ties, zero outside). Complete rows and initialized target/MTP
    state match across slots and repeats; actual selected head 47,172 rows,
    shared draft depth two and 12-row verifies plus a four-row tail
    ([concurrent control](experiments/qwen38-concurrent-oracle/README.md)).
    This forced-conditioning check supplies no natural acceptance trajectory
    or unrestricted quality claim for other histories/widths.
  - Against Mia's vLLM (the same checkpoint, deterministic mode, MTP
    off): greedy equal except near-ties on 191 of 192 steps, perplexity
    −0.8 to −1.2%; state spill and restore bit-identical
    ([qwen38-native](experiments/qwen38-native/README.md#results-second-pass)).
  - Paged (n-gram rows from the SSD), swapped and restored bit-identical;
    decode graphs replayed across swaps
    ([swap](experiments/fast-swap/swap.md#qwen38-flash-next-on-the-paged-node),
    [qwen38-mtp](experiments/qwen38-mtp/README.md#correctness)).
  - Native tokenizer and renderer: token for token with Hugging Face
    tokenizers ([tokenizer.md](tokenizer.md#agreement-with-the-references)).
  - Through the runtime: greedy tokens equal the harnesses', speculative
    and plain ([swap](experiments/fast-swap/swap.md#through-llmp-runtime-d-096)).
  - Through the loopback chat route, streamed after a swap: the greedy
    reply equals `llmp-runtime chat`'s on the same prompt (D-097,
    [runtime-serving.md](runtime-serving.md#the-chat-route)).
  - Speed headline: prefill 1.38–1.41× Mia's vLLM at 8K; plain decode
    1.01–1.03× with speculation off on both sides, then 5.4–8.1% faster
    with TensorFold's techniques (against llmpalooza's previous build, same
    session; [tensorfold-techniques](experiments/tensorfold-techniques/README.md#adopted)).
- **Known divergences:**
  - `french` step 3: one greedy step of 192 outside the near-tie bound
    (oracle margin 2.0, bound 1.0) on the default fast form; accepted by
    the owner (2026-09-28) as a known divergence
    ([qwen38-native](experiments/qwen38-native/README.md#results-second-pass)).
  - The near-tie bound was set after the first comparison with the
    oracle, not pre-registered.
  - The retired harness reference and unfused modes' QSA top-k was not
    repeatable past 2,051 attended cells (RE-031), and their chunks stayed
    bounded by RE-037; the runtime's default fast form breaks ties by cell
    and repeats at any depth.
  - The NVFP4 `tokenizer.json` normalizes to NFC, llama.cpp's Qwen3.8 GGUF
    does not (6 corpus items differ); llmpalooza follows the NVFP4 file, as
    vLLM does.
  - The CUTLASS grouped GEMM and MXFP8 GEMM are built for `sm_121a` only:
    elsewhere this artifact's prefill is refused.

## Qwen3.8 Flash Next GGUF

Ordinary runners use the shared F16/F32 causal GPU-mask contract. Target-only
off/on execution preserves every complete head and initialized state; F32
fallback uses checked planned source contracts plus the executed shared F32
primitive ([controls](experiments/qwen-device-masks/README.md)).

- **Architecture:** `qwen4exp` (`spec/mappings/qwen38.*`, its GGUF form),
  the same model as [above](#qwen38-flash-next) from a GGUF checkpoint.
- **Checkpoint:** `unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee`, UD-IQ3_XXS
  (pins.json id `qwen3.8-flash-next-gguf-ud-iq3xxs`): IQ2_S gate/up
  experts (IQ3_S on one layer), IQ4_NL down experts and n-gram table,
  Q6_K and Q8_0 matrices, BF16 indexer projections, F32 norms and routers.
- **Artifact:** v0 `5356b5b0…`, imported verbatim by `import_m3.py build`
  ([artifact-format](artifact-format.md#qwen38-flash-next-gguf)); v1
  historical `f60d801a…` by `llmp import`, with v0 tensor-byte equivalence
  ([proof](experiments/m36-numerical-audit/v1-equivalence.md)). Current v1
  `b31c469e…` records all three source folds and sampling defaults
  ([publication proof](experiments/m35-source-fold/RESULTS.md)); complete index
  and tensor bytes are unchanged. Structural parameters and fold provenance
  come from the stored spec/manifest; kept GGUF bytes retain source provenance.
- **F32 products (G1c, G5):** G1c made the F32 routers, `ssm_alpha`/`ssm_beta`
  and `hc_*_inject` products exact F32 (3.5–4.2% of prefill;
  [G1c](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)).
  G5 measured each under TF32 against the exact forward within its own
  chunk-to-chunk spread and found all three neutral, so on GB10 they run
  cuBLAS's TF32 math by evidence (D-135,
  [G5](experiments/m35-g5-tf32/README.md)); 1–3-row steps stay exact on MMVF.
- **Context and slots:** at the approval's 262,144 context, a 230,000-ID
  prompt speculates to completion (11 of 12 drafts accepted), and 12 slots
  at C12 complete with output equal to plain or parted at near ties; a
  plain 230K control and 12 long prompts at once are not run.
- **Other quantizations:** the binding takes any GGML type; the graph
  refuses one this build's products do not take. Matrix products cover
  Q8_0, Q4_0, Q2_0, the K-quants Q2_K–Q6_K, IQ1_S, IQ2_XXS/XS/S,
  IQ3_XXS/S, IQ4_NL/XS, MXFP4 and NVFP4 (MMVQ and MMQ); the n-gram table
  Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 or IQ4_NL. Only UD-IQ3_XXS is served.
  UD-Q3_K_XL (archived for D3a-h; Q8_0 `attn_q/k/v/output` from this variant
  up) imports (slice store `8454818f…`, not published) and scores 4,096
  teacher-forced targets within 0.3% of llama.cpp v0.6.0's perplexity on the
  same GGUF; it was run only as D3a-h's `attention.qsa` I16 quality measure
  ([D3a-h](experiments/m35-d3a-ggml-v090/README.md#d3a-h-role-scoped-evidence-and-i16-attention-2026-11-12)),
  not approved or speed-checked.
  IQ1_M (in unsloth's UD-IQ1 builds) has no MMQ tile kernel upstream.
  The U7d packed-decoder spike adds a native F32 operator path; its
  [passing operator checks](experiments/m35-u7d-onebit/README.md) do not
  qualify an IQ1_M checkpoint or its speed. ISTA-DASLab's GSQ-RCO Q2_0
  builds are untested.
- **Components:** the target alone; speculation (its MTP GGUF) is not
  built.
- **Template and tokenizer:** the configuration names the NVFP4
  checkpoint's `tokenizer.json` and `chat_template.jinja` (the same
  vocabulary; the GGUF's own template is not registered).
- **Decoding:** plain only; greedy checked (the runtime's sampler is the
  NVFP4 model's, not checked on this artifact).
- **Verified** (on `spark-b`,
  [qwen38-gguf](experiments/qwen38-gguf/README.md)): against llama.cpp
  b11254 on the same GGUF, teacher-forced greedy 188 of 192 steps equal
  and the rest near-ties, perplexity −0.23% from the unfused arm's, the
  resident expert layout bit for bit; served through `llmp-runtime`
  (n-gram rows from the SSD).
- **Speed headline** (C1, through the runtime and `llama-server`, the same
  requests): 8K prefill 1,118 tok/s against 676 (1.65×; `llama-bench`
  768), decode 33.8 against 31.2 tok/s (1.08×); first token after start
  6.3 s against 68.7 s; peak memory 56.9 against 80.1 GiB.

## Qwen3.8 MTP

- **Architecture:** `qwen4exp-mtp`: the checkpoint's one hybrid
  full-attention MTP layer.
- **Checkpoint:** the same pinned checkpoint (its last shard and
  `config.json`).
- **Artifact:** v0 `056a750e…`, its own artifact; binds the target's token
  table and head at load. An optional imported selected head stores BF16 or
  separately prepared Q4_1 `draft_output.weight` and strictly ascending original token IDs in
  `draft_output.ids`; neither changes the target artifact. No vocabulary
  list ships with llmpalooza. See the [draft-head study](experiments/qwen38-draft-head/README.md).
  The native importer publishes it as a v1 artifact,
  `llmp import SOURCE --store DIRECTORY --target TARGET_ID --component mtp [--draft-head IDS]`, from the
  checkpoint's configuration documents and last shard (and with a head,
  `lm_head.weight`'s shard and the list): BF16 linears, its norms' 1 + w
  folded into F32, the routed experts relaid out into the scale-atom layout
  (recorded fold and relayout), with its own stored execution spec validated
  against the stored target selected by `--target`. Generic composition/admission
  uses that structure and its complete tensor roles; mapping preferences remain
  optional ([artifact format](artifact-format.md#native-writer)).
  With Mia's list the historical artifact `2cb4cdb8…` has every tensor equal to
  `8600a998…`'s byte for byte. Its experts take the W4A4 grouped GEMM
  although the checkpoint quantized them W4A16: verification bounds a
  drafter's quality, and W4A4 measured faster at equal acceptance. With the
  native target `02354af1…` (now `64c47e5e…`) the v1 pair served bit for bit as the v0 pair,
  scores its NLL exactly and passes the speed gate against the frozen
  baseline (1.7 to 4.6% faster decode)
  ([qwen-modelopt-v1](experiments/m36-numerical-audit/qwen-modelopt-v1.md)).
  The current StoredSpec replacement `bb49b7da…` preserves every encoded part
  and all six original source receipts, with four additional metadata files
  authenticated against the same archive revision. Integrated full-logit,
  token-schedule, composition and approval controls pass. It is installed on both
  Sparks ([migration proof](experiments/m35-stored-drafter/RESULTS.md)).
- **Depth:** greedy chooses between two and three passes from observed
  acceptance and a calibrated step-cost ratio, with bounded exploration.
  The policy is conversation state: restore preserves its schedule, and
  wall time never affects it. Seeded sampling retains depth two. A
  three-row prefill chunk retains the earlier depth-two path.
- **Components:** drafter only; runs with Qwen3.8 Flash Next.
- **Template and tokenizer:** its target's.
- **Verified:** greedy speculation equal to plain greedy except near-ties
  (0 violations); forced rejections at depths 2 and 3 equal to their
  control state for state; rollback across a swap; sampled speculation
  within its bound ([qwen38-mtp](experiments/qwen38-mtp/README.md#correctness)).
  Speed headline: 1.12× / 1.03× Mia's MTP-3 decode on `prose` / `code`;
  with TensorFold's techniques the rate moved with acceptance (`prose`
  −2.5%, `code` +6%, [tensorfold-techniques](experiments/tensorfold-techniques/README.md#speculation-the-adaptive-window)).
- **Context:** to its target's configured maximum, 262,144 (registered and
  run with 128K and 256K prompts; forced rejections and rollback across a
  swap checked at 64K). Until long context's phase 2 it was refused above
  32,768 (its selection)
  ([long-context](experiments/long-context/README.md#phase-2-qwen38-flash-next-flat-with-depth)).
- **Known divergences:** the verify is batched, not row-invariant, so
  speculation has no bit-exact mode; its own noise (p99 up to 2.37 on the
  forced run, 4.28 after TensorFold's techniques, whose plain decode and
  verify take their hyper-connection products from different kernels) was
  measured after the comparison, and the rows it moves by more than 2 are
  not diagnosed.

## Qwen4-35B-A3B

- **Architecture:** `qwen4_moe` / `qwen4_moe_text` mapped onto the shared
  `qwen4exp` canonical architecture (`spec/mappings/qwen38.*`, D-107): 40L 3:1
  GDN:QSA, `hidden=2048`, 256 routed experts top-8 (`moe_inter=512`) + shared
  expert, `hc_count=4` / `hc_lowrank=256`, 128-part split 3-gram PLE
  (`ple_layer_ids: [2]` → 0-based `layers.1.ple.*`, `~20.5B` params running
  with `0 B` VRAM via SSD/page-cache host cache or resident), 1-layer hybrid
  full-attention `1207` MTP (`qwen4exp-mtp`), external DFlash2
  (`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55`, `block_size=8`), and ViT vision
  tower (`qwen4_moe_vision` / `qwen3vl_merger`, `depth=27, hidden=1152,
  out=2048`).
- **Serving & D-142 Status (`2026-12-09`, `HEAD 52d11ae8`, Wave 5):** Brought up,
  benchmarked, and **jointly `nsys` roofline-signed-off** across all 6 formats on
  both Sparks (`0` `*Synchronize`, `0` `cudaFuncSetAttribute`, `0`
  `RouteDescriptorsOnlyKernel`, `0` `op_silu`, `0`
  `exl3_mgemm<8>`/`exl3_gemm<8>` on decode; plus cross-GPU `wsl` RTX 4080 Super
  `sm_89`) via D-119 **structural** 100% lossless zero-override serving (FP16 KV;
  native `tiktoken.model` / `tokenizer-compat/` / GGUF `"qwen4"` pre-tokenizer
  with `10/10` bit-exact parity vs `llama.cpp b13043` & HF `transformers 5.27.0`,
  all 3 archived chat template hashes registered). Both **`ggml-org` GGUF
  `Q4_K_M`** (`n = 3` interleaved ABBA, `tools/parity_gate.py --equiv-bound
  0.01`, `rc = 0` vs `llama.cpp b13043`) and **`EXL3 4.17 bpw`** (`n = 3`
  interleaved ABBA, `tools/parity_gate.py --equiv-bound 0.01`, `rc = 0` vs
  `ExLlamaV3 v1.7.1`: `prefill_8k_warm` `1.0359×`, `decode_c1_vs_ctx0`
  `1.0250×`, `decode_c1_vs_ctx256` `1.0238×` at `b4f21648`; lifted in `c9f674a7`
  to `63.17 tok/s` C1 ABBA [`+1.30%`] and `172.92 tok/s` C4 Agg ABBA [`176.17`
  decode-only]) are formally D-142 **`QUALIFIED`**. **`0` approval rows are
  pinned in `src/runtime/approvals.cc` yet** pending standing v1 store
  publication (`selfart-v1-artifacts` / `v1-ids.json`) and formal `n >= 3` ABBA
  reports for the remaining formats.
- **Archived Checkpoint Matrix & Measured GB10 Status** (full Wave 5 roofline,
  cross-GPU `sm_89` validation, joint `nsys` sign-off, and matched-reference
  table in
  [optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8)):

| Checkpoint Pin (Apache-2.0) | Format / Features | GB10 Status (`cb3a5e64`..`52d11ae8`) | Measured GB10 Numbers (100% lossless defaults, FP16 KV, zero overrides) |
| --- | --- | --- | --- |
| `Qwen/Qwen4-35B-A3B@e45bb952` | BF16 truth + ViT + `1207` MTP | Mapping/tokenizer/ViT CPU-verified; full-model GB10 run pending | — |
| `Qwen/Qwen4-35B-A3B-FP8@aeea6b31` | Official block-FP8 + scalar-FP8 PLE + `1207` MTP + ViT | Brought up, ViT GPU-verified, benchmarked (`structural`, ABBA pending); `52d11ae8` `nsys` signed off | Plain: `4,866` cold / `5,262` warm 8K pf (beats Mia lossy `5,198`), `39.5` C1 (`92.1%` BW), `107.2–108.7` C4 Agg (matches Mia `100.3–109.2`); `+MTP`: `64.4` prose (beats Mia `48.1–54.2`) / `66.0` code; `+DFlash2`: `51.0` prose / `62.4` code |
| `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` | ModelOpt NVFP4 + scalar-FP8 PLE + `1207` MTP | Brought up & benchmarked (`structural`, ABBA pending); `52d11ae8` `nsys` signed off | Plain: `5,187` cold / `5,772` warm 8K pf (`1.45×` Ferrite v6), `41.7` C1 (`89.7%` BW), `114.6` C4 Agg; `+MTP`: `65.0` prose / `66.9` code / `123.3` C4 Agg |
| `kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn@629eca16` | `compressed-tensors` NVFP4 experts + block-FP8 dense/attn | Brought up & benchmarked (`structural`, ABBA pending; pre-draft `VerifyWidthSelector` + `plain_ms` in `43c47ef6`); `52d11ae8` `nsys` signed off | Plain: `5,541` cold / `6,148` warm 8K pf (`1.54×` Ferrite v6 `3,982`), `56.5` C1 (`88.8%` BW), `131.2` C4 Agg; `+DFlash2` adaptive: `64.8` prose / `81.9` code / **`130.46` C4 Agg** (`99.4%` of plain `131.2`) |
| `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` | GGUF `Q4_K_M`, `Q8_0`, standalone `mtp-*.gguf`, `mmproj` | **`Q4_K_M` formally D-142 `QUALIFIED`** (`n=3` ABBA `rc=0` vs `llama.cpp b13043`; `approvals.cc` pending); ViT GPU-verified; `Q8_0` benchmarked; W5 L2-tiled HC corridor (`52d11ae8`) + `nsys` signed off | `Q4_K_M`: **`4,203.1`** warm 8K pf (`7,903–7,904`-tok ABBA vs `3,761.8`, **`1.117×`** / **`+11.7%`**, `-221 ms` TTFT; **`4,336.7`** on final `52d11ae8` warm 8K run vs `3,912.3` at `603c9c27`, `+10.8%`), `62.8` C1 (`1.13×`), `168.9` C4 Agg, `+MTP` code `104.7`; `Q8_0`: `3,435` cold / `3,737` warm 8K pf (`ba7746a5`, `+1.69%` in `c1dfea09`), `55.7` C1 (`89.6%` BW), `110.1–113.5` C4 Agg |
| `unsloth/Qwen4-35B-A3B-GGUF@252c8a4e` | GGUF `UD-Q4_K_XL` (incl. `blk.40` NextN) + `mmproj` | Brought up & benchmarked (`structural`, ABBA pending; `Q5_K` `bf16_moe_down` + `40/40` fused GLU in `2a74b3cc`; W5 L2-tiled HC corridor `52d11ae8` + `nsys` signed off) | Plain: **`3,864.5`** warm 8K pf (`7,903–7,904`-tok ABBA vs `3,163.6`, **`1.222×`** / **`+22.2%`**, `-453 ms` TTFT; **`4,039.3`** on final `52d11ae8` warm 8K run vs `3,293.9` at `603c9c27`, `+22.6%`; `HcMixVec+HcNormBf16In` `275.4 → 2.15 ms`), `61.2` C1, `152.4–152.9` C4 Agg |
| `turboderp/Qwen4-35B-A3B-exl3` (`@e13beea6` `4.17` / `@dde56d75` `2.65` / `@93fb81c5` `6.08` bpw) | EXL3 + `exl3_ngram_trellis` 128-shard PLE (`Exl3RingRowsKernel`) + `mtp{2,4,6}` + ViT | All 3 normalize cleanly; **`4.17 bpw` formally D-142 `QUALIFIED`** (`n=3` ABBA `rc=0` vs `ExLlamaV3 v1.7.1`; `approvals.cc` pending); W5 partial-K slice rotation (`c9f674a7`, `190/190` 8-bit projs at `M=4` on `exl3_gemv_128_pdl`, `0` `exl3_mgemm<8>`/`exl3_gemm<8>`) + `52d11ae8` `nsys` signed off; ViT GPU-verified; `2.65 bpw` verified on `sm_89` 16 GB (`budget_gib=0`, all chunks `4096/2048/1024`) | `4.17 bpw` (`chunk=4096`, `c9f674a7` / `b4f21648`): `3,844–3,882` warm 8K pf (`1.0359×` vs `3,683–3,754`), **`63.17` C1 ABBA** (`+1.30%` vs `62.36`, `62.68` single-run; `1.0250×` ctx0 / `1.0238×` ctx256 at `b4f21648`), **`172.92` C4 Agg ABBA** (`+1.79%` vs `169.88`, wall `+2.19%`, **`176.17`** decode-only); `2.65 bpw` on `wsl` RTX 4080 Super (`sm_89`, `0 B` VRAM PLE): `5,486.2` 4K pf (`+35.9%`), `96.6–98.0` C1 (`+8.7–10.2%`), `ModelRunner::Setup()` passes at `4096/2048/1024` (`max_slots=4`, `3781a01b`) |
| `unsloth/Qwen4-35B-A3B-MLX-4bit@ee9d2107` | MLX mixed 4/5/8-bit affine + 128-shard affine PLE + `model-mtp` + ViT | Brought up & benchmarked (`structural`, ABBA pending; W4 8-bit `M=2..8` + 5-bit `kWidth=8` `ba8b9dae`; W5 L2-tiled HC corridor `52d11ae8` + `nsys` signed off) | Plain: **`4,278.7`** warm 8K pf (`7,904`-tok ABBA vs `4,213.9`, **`+1.5%`**; **`4,451.4`** median on `8,108`-tok bench prompt; `HcMixBf16` `158` calls `106.8 ms` → `4` calls `1.21 ms`), **`58.98` C1** (`+31.1%` vs `45.0`, `77.7–79.0%` BW overall / `~92–94%` on 8-bit dense), **`135.9` cold / `144.41` warm C4 Agg** (`+39.0%` vs `103.9`); `+MTP`: **`75.21` code** (`+19.4%` vs `63.0`), `66.33` prose, `83.38` 8K decode |

- **NVFP4 Decode Footprint Provenance (`RadixArk` vs Ferrite-Qwen4 v6):** `RadixArk`'s `41.7 tok/s` (`89.7%` BW) reflects lossless D-108 BF16 dense weights (`+1.35 GB/tok`), while `Kenwaylabs NVFP4+FP8-Attn` matches Ferrite's load-time FP8-transcoded byte footprint and beats Ferrite (`56.5` vs `54.9 tok/s`).

- **Drafters & Vision:**
  - **Native `1207` MTP & External DFlash2 (`162f0a55`):** Both run end-to-end on GB10 with power-of-2 QSA indexer ring alignment (`53ecb2e5`), `TapPoint::kLayerMixed` (`e71a56ac`), and `VerifyWidthSelector` (`ecf2f050`). Note: D-092 `exact_verify=true` mode remains gated to Gemma 3/4 GGUF; under `exact_verify=false`, plain `M=1` vs speculative `M>1` can diverge on near-tie logits.
  - **ViT Vision Tower (`4228be55`, `d334f38e`):** Wired across Safetensors, GGUF `mmproj`, MLX, and EXL3 (`14/14` `vision_mapping_test`, `32/32` `vision_blocks_test` on CPU). End-to-end GB10 GPU multimodal parity verified against `llmp-llamacpp-reference:20261207` golden reference (`shapes-a.png` + `photo-a.png`) across **GGUF (`mmproj`), Official FP8, and EXL3 Trellis** (`side.ngram` media rows + multi-part typed encoders + F16 `conv.spatial`).

## Qwen-Image-2.1

- **Architecture:** composition `QwenImage21Pipeline` of a `qwen3_vl`
  text encoder (text path only), the `QwenImage21Transformer2DModel` DiT
  and the `AutoencoderKLQwenImage21` VAE decoder; a 40-step flow-matching
  Euler loop. The family is data: its image mapping
  (`spec/mappings/qwen_image.cc`) and the family spec the composition
  stores ([engine-components](engine-components.md#image-pipelines)).
- **Checkpoint:** `Qwen/Qwen-Image-2.1@790c9263`, BF16
  ([pins.json](experiments/fast-swap/pins.json)).
- **Artifacts:** v1 composition `62497918…` (D-089, D-113, `llmp import`
  of the pipeline) naming text encoder `32fa6658…` (spec `b815577c…`),
  denoiser `1bf5d143…` (spec `3adbff4e…`) and VAE `c0447188…` (spec
  `acadec6d…`), each the tensors text to image runs; its approval
  pins the family spec `ef266ac1…`. The 2026-10-22 U8 re-import adds stored
  geometry bindings while retaining the original source, index and payload
  receipts; explicit validated reuse keeps the text component unchanged.
  The v0 composition `eca21baa…`
  ([qwen-image-native](experiments/qwen-image-native/README.md#what-runs))
  is no longer served.
- **Template:** none; the fixed prompt string (above).
- **Tokenizer:** byte-level BPE from the composition's `tokenizer.json`
  (the processor's, Qwen3-VL-8B; NFC, the `qwen2` pre-tokenizer).
- **Generation:** text to image only; no guidance, no condition images.
  The initial latents come from a file (diffusers' for its seed); there is
  no native seeded generator yet. The runtime serves one prompt a
  process, fixed at setup. (Stale since the serving path: requests carry
  their own prompt, size, steps and seed; see C8-N.) Since slice IMGB
  concurrent requests and an `n`-image request denoise as one wave, each
  image within its solo image's bound (43.9-51.5 dB); a wave runs only
  where the node's measured costs show a 1.05× win (on the GB10, 1024²
  single-prompt waves 1.06×; elsewhere 0.81-1.03×, so in turn), and 512²
  decodes with the tiled convolution (0.229 images/s on the F32-norm artifacts, 1.30× diffusers BF16; 0.256 on the earlier BF16-norm ones;
  [IMGB](experiments/m35-image-batching/README.md)).
- **U8 evidence (2026-10-23):** the pinned BF16 composition completed the
  full 1024×1024, 40-step frozen-pixel comparison on Spark A; an imported
  Q4_K_M composition completed the registered 512×512, two-step request twice
  on Spark B with matching repeat digests. A focused shared-GPU repair review
  also passed its catalog, strided-convolution and validator controls. Final
  integrated U8 validation passed: 3,751 unchanged shared tests plus three
  repaired fixtures across the two complete Spark splits, 111 focused tests,
  and 26 affected model checks, all without skips. The complete suite was not
  rerun once against a single final snapshot. These results do not establish
  Q4 reference parity, quality or speed. Receipt-backed scope and source
  provenance are in the
  [M3.5 image pipeline data report](experiments/m35-image-pipeline-data/RESULTS.md).
- **Historical verification:** one prompt, 1024², 40 steps, seed 42, against diffusers
  `8b3c707e` BF16: tokens exact, every component and the image within its
  pre-registered bounds; the paged node's and the runtime's pixels equal
  the harness's, before and after swaps
  ([qwen-image-native](experiments/qwen-image-native/README.md#results-spark-2026-09-28),
  [swap](experiments/fast-swap/swap.md#qwen-image-21-on-the-paged-node));
  since the speed slice (same BF16 numerics; image 41.77 dB PSNR, SSIM
  0.996, pixels `3b7770ca…`) also its pixels, repeatable run to run
  ([speed](experiments/qwen-image-native/README.md#speed)). On the
  shared engine (M3.6) the pixel pin was `93356574…` (41.26 dB PSNR, SSIM
  0.99419). G1's F32 products instead of TF32 moved it to `a050b87a…`
  (37.12 dB PSNR, SSIM 0.98872;
  [G1](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)).
  With GGML v0.9.0 the pin was `80774112…`, re-qualified at
  39.46 dB PSNR, SSIM 0.99408 against the same retained diffusers reference
  under unchanged floors 32 dB / 0.98 (diffusers' own BF16 run is 38.77 dB,
  0.99222 from its FP32-DiT control). Two separate ordinary-server exports
  are byte-identical; the original v1 composition frozen test also passes
  ([requalification](experiments/m35-d3a-ggml-v090/image-requalification-20261109.md)).
  The current pin is `5b50e57c…`, set 2026-12-17 (M6 F42, RE-124) with the
  same comparator and floors against the restored reference: 38.91 dB,
  0.99452 against the diffusers BF16 output, and 42.80 dB, 0.99674 against
  its FP32-DiT control. The frozen test and the ordinary-server export agree
  (`tests/unit/data/v1_frozen/qwen_image.json`).
  Speed headline: full generation 0.64× diffusers' time, weights
  resident. Other sizes, step counts, prompts and seeds: not verified; the
  products' pinned algorithms are the GB10's at this prompt's shapes.
- **Known divergences:** Llmpalooza rounds differently from diffusers'
  BF16 (bounded, above). The operations run through step plans bound against
  the implementation registry (D-053, D-107, `engine/staged_execution.h` and
  `runtime/engine_image.h`).

## Ming-Image-0.1-Design — Approved & D-142 Qualified (`ming-image-0.1-design`)

- **Checkpoint:** `inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82` (companion repo `inclusionAI/Ming-Image@3515cd7b1e3049fc517eed7d35020251cd06519a`).
- **5-component composition (`MingImagePipeline`, `be69bc1c…`, approved in `ImageApprovals()` with `PerformanceStatus::kQualified`):**
  - `connector` (`qwen2`, 28-layer bidirectional): `8b525246…`
  - `mllm` (`bailingmm_moe_v2_lite`, 20-layer / 256-expert dual-router MoE, video RoPE, hidden taps `[5, 12, 20]`): `7a11abd2…`
  - `mlp` (`MingConditionMlp`): `31d086ea…`
  - `transformer` (6B 30-layer + 2-refiner DiT, 3-axis RoPE `32/48/48`): `f55f7122…`
  - `vae` (`AutoencoderKLQwenImage`, 4-channel RGBA): `6d177d7b…`
- **Verified (GB10, against upstream PyTorch/diffusers in `llmp-hf-reference:20261103`):**
  - **Initial bring-up ([P7b-Ming report](experiments/m35-p7b-ming/README.md), 2026-11-23):** exact noise-injected bring-up (`p7b-ming-qgate15`, 12 steps, CFG 1.0, `"A small red cube on a white table"`) before numerical-evidence fast paths were qualified (`6.213–6.240 s` at `512²`, `24.551–24.567 s` at `1024²`, `46.82 GiB` resident).
  - **Track C (`C8` Image) fast-path qualification & batching (`c8c-ming-qgate1`, `c8c-ming-review-fix`):** after numerical qualification eliminated the 28 fallback ops, `1024×1024` RGBA quality improved to `30.13 dB` PSNR / `0.9993` cosine vs upstream PyTorch/diffusers; true same-prompt (`n=2/4`, `42.98 dB` vs solo) and cross-bucket mixed-prompt (`n=2`, `42.76 dB` vs solo) batching landed on `/v1/images/generations` (`NodeBackend::GenerateImages`), while unsupported edits and non-divisible dimensions return HTTP `400`.
  - **D-142 interleaved ABBA qualification (`spark-b`, `review-ming-abba-r2`, 2026-11-30, [report](experiments/m35-perf-audit/ming-image-abba-qualify.md)):** dual-resident `n=4` interleaved ABBA (`A/B, B/A, A/B, B/A`, `--equiv-bound 0.01`, 12 steps, CFG 1.0, RGBA PNG `b64_json` over loopback HTTP) vs `llmp-hf-reference:20261103` (`inclusionAI/Ming-Image@3515cd7b` BF16): **`QUALIFIED`** (`3/3 faster`, `0 slower`, `ranges_overlap: false`):
    - `c1_512_12step_s`: **`1.1112×`** (`[1.0786, 1.1447]`, `4.546–4.763 s` vs `5.149–5.326 s`)
    - `c1_1024_12step_s`: **`1.1151×`** (`[1.0795, 1.1518]`, `17.872–18.667 s` vs `20.195–20.338 s`)
    - `c4_512_12step_s`: **`1.1597×`** (`[1.1542, 1.1652]`, `18.437–18.499 s` = `4.609–4.625 s/img` vs `21.325–21.546 s` = `5.331–5.387 s/img`)
    - Strict cross-check (`llmp` full HTTP wall incl. PNG+base64 vs `ref` pure GPU `gen_s` excl. PIL PNG encode): `1.0939×` / `1.1015×` / `1.1422×` (`3/3 faster`).

## FLUX.2-klein-9B

- **Architecture:** composition `Flux2KleinPipeline` of a `qwen3` text
  encoder (27 active layers tapping `[9, 18, 27]` concatenated to width
  `12,288`), the `Flux2Transformer2DModel` DiT (8 double-stream + 24
  single-stream blocks, 32 heads × 128 dim, 4-axis RoPE `(32,32,32,32)` base
  `2000`), and the `AutoencoderKLFlux2` VAE decoder (32-ch latent, 2×2 patch,
  batch-norm denormalization); 4-step distilled flow-matching Euler loop with
  empirical mu scheduling. Declarative mappings in
  `src/spec/mappings/flux2_klein.cc` and `src/spec/mappings/flux2_vae.cc`.
- **Checkpoint:** `black-forest-labs/FLUX.2-klein-9B@92196c8e11f7b6cf2b7493e037d8c5345c559216`,
  BF16 (component shards complete in the NAS archive; unreferenced root-level
  single-file mirror absent).
- **Artifacts:** v1 composition `c7d8739ee6bb0c354ab41ab6fc9f92e1f4eddc4ef88f3e30717c99b52347d441`
  (family spec `d669a2b7…`), naming text encoder `9256caf6…` (`qwen3`, 11 GB),
  denoiser `f7b6c603…` (`Flux2Transformer2DModel`, 17 GB), and VAE `ab5d6fac…`
  (`AutoencoderKLFlux2`, 95 MB).
- **Verification (2026-11-23 / 2026-11-25, GB10 `spark`, [bring-up](experiments/m35-img2-flux/README.md), [Track 2 speed](experiments/m35-perf-audit/track2-flux-speed.md), [Track 2 qualify](experiments/m35-perf-audit/track2-flux-qualify.md)):**
  - Matched-noise `1024×1024`, 4 steps against upstream `diffusers 0.42.1`
    (`llmp-hf-reference:20261103`): `26.21 dB` PSNR / `5.894` MAE / `219` max /
    `0.997172` cosine (`flux2-opt9-qgate`, ticket `4571`, byte-identical SHA
    `856afa46…` to `opt5`; baseline `25.90 dB` / `6.002` / `0.996964`).
  - `/v1/images/generations` (`NodeBackend::GenerateImages`): byte-identical
    repeat PNG on `seed = 42` (`warm1 = 6.035s`, `warm2 = 6.036s`); `1025×1024`
    refused cleanly (`400`).
  - Exclusive `--gpu` interleaved ABBA × 3 (`flux2-opt9-abba`, ticket `4572`,
    `1024×1024`, 4 steps, 1 warmup + 3 warm runs per arm, `llmp-drop-caches`
    before every arm): `llmp` block medians `6.037s / 6.039s / 6.040s`
    (`31.12 GiB` resident, **5.31×** faster than bring-up `32.063s`) vs
    `diffusers 0.42.1` BF16 `6.183s / 6.246s / 6.178s` (`35.58 GiB` peak alloc)
    — `parity_gate.py` geomean **`1.0271×` `[1.0117, 1.0427]`** (`faster`,
    **`QUALIFIED`** under D-142).

## Ming-Image-0.1-Design — import evidence only

This pinned checkpoint has bounded native component-import evidence, not a
served image pipeline. The transformer mapping published 519 BF16 source
weights in 35 groups (component `1d3baa79…`); the first-frame RGBA VAE mapping
published 104 of 194 BF16 tensors in five groups (component `6c5b1603…`). The
remaining VAE tensors are explicitly classified as encoder, quant-convolution
or inactive time-convolution omissions. The VAE retains the original causal
3-D kernel bytes and validates their raw axes while storing rank-four physical
weights. Both imports use checkpoint
`inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`;
the companion implementation is separately pinned at
`3515cd7b1e3049fc517eed7d35020251cd06519a`. There is no combined pipeline
artifact or model-execution, numerical-quality, padding, or performance claim.
The declarative Ming mappings use shared importer, graph compiler, and
runtime primitives; this is bounded native component import and stored-topology
evidence only, not a composed pipeline or serving qualification. See the
[U8 evidence report](experiments/m35-image-pipeline-data/RESULTS.md) for
configuration, artifact, source and validation details. Final integrated U8
checks passed, with the coverage accounting described there.

## Qwen3.8-27B MTP drafter (Q4_0)

- **Architecture:** `qwen35-mtp` (`spec/mappings/qwen35.cc`), llama.cpp's
  `graph_mtp` for `qwen35`: `embedding.mtp` in its joined single-stream
  form (`eh_proj` over the RMS-normed token row and the target's final-norm
  output), one gated full-attention block (`attention.dense`, `ffn.glu`, the
  target's full-attention form), `shared_head_norm` (`norm.rms`, its output
  the next pass's feature) and the drafter file's own head. The target
  writes the feature of every row from its final norm.
- **Checkpoint:** `ggml-org/Qwen3.8-27B-GGUF@71bc7b62`, `mtp-Qwen3.8-27B-Q4_0.gguf`
  (1,680,271,776 bytes, SHA-256 `c5be331f82fb61f5304adfa00ccd60c6743c8ce52255d66fa863446231d49ba4`),
  the quantization llama.cpp pairs with a 4-bit target. Its NextN block is
  `blk.64` after the trunk's 64 layers (`Mapping::source_layers_key`); its
  copy of the target's `output_norm` is not read.
- **Artifact:** v1 `da0579beafa3b52d7d03ea744f875c4cc1c800f6ea471806ea4a3f8bbd739616`
  (`qwen38-27b-mtp-q4_0`; first `249435ec…`, re-imported onto its re-imported target in slice P3b-1a) by `llmp import --component mtp --target d8810caf…`,
  pinned in `runtime/approvals.cc` (`mtp-qwen3.8-27b-q4_0`, target
  `qwen3.8-27b-q4_k_m`); the pair is `qwen38-27b+mtp` in `v1-ids.json`.
- **Decoding:** greedy speculative, `draft_rows` 3 with adaptive depth (two
  or three drafts), C1 to C4 batched; the default whenever the drafter is
  configured.
- **Verified (spark-b, 2026-11-04, against llama.cpp v0.6.0 `d8123504`
  `--spec-type draft-mtp`, [report](experiments/m35-qwen38-27b-mtp/README.md)):**
  teacher-forced draft logits on each engine's own target hidden states,
  full vocabulary, at 1K and 8K (9,214 targets): PPL −0.07% / +0.009%, mean
  |ΔNLL| 0.042 / 0.051, 0 / 1 hard mismatches, inside bounds written from
  the reference's own variance before the native run. Speculative output
  equals plain greedy or parts at a near tie (≤ 0.087 nats) on 36/36
  requests, corpus and agentic prompts, C1/C2/C4. Acceptance at depths 1 and
  2: 0.78 / 0.55 against llama.cpp's 0.76 / 0.53; at a fixed depth of 3,
  0.78 / 0.54 / 0.36 against 0.76 / 0.53 / 0.37. Decode 22.5 / 39.1 /
  52.5 tok/s at C1 / C2 / C4: 1.96× / 1.91× / 1.39× plain on the same
  binary, and −6.6% / +21.7% / −8.1% against llama.cpp's speculation.
  `Qwen35MtpGoldenGpu` (gpu, models) holds the draft logits to a committed
  llama.cpp golden.
- **Other quantizations:** the revision's `mtp-Qwen3.8-27B-Q8_0.gguf` (v1
  `0a701d8c…`) and `-BF16.gguf` (v1 `156ef13a…`) import onto the same
  target and pass the short teacher-forced gate (mean |ΔNLL| 0.042 / 0.035,
  0 hard); C1 decode 21.4 / 19.4 tok/s, −0.9% / +3.6% against llama.cpp
  with the same file. Not approved or published; their 8K gate, greedy
  equality and C2/C4 are not run.
- **Status:** served with its target (component engine); **performance-qualified**
  (`kQualified`, D-142, `spark`, 2026-11-28, `qual-4ff064b8-qwen-spec-abba3`,
  `4ff064b8`, `n=4` interleaved ABBA vs `llama.cpp v1.0.0`,
  [report](experiments/m35-perf-audit/track2ap-mtp-qwen38-27b-qualify.md)):
  `c1_decode` `26.06` vs `25.35` (`1.0282×`, faster), `c2_decode` `46.08` vs
  `38.67` (`1.2190×`, 1-sided 95% LB `1.0437×`, parity), `c4_decode` `70.21` vs
  `64.11` (`1.0957×`, faster), walls `1.0990×` / `1.2602×` / `1.1971×` (all
  faster), `greedy_ok=true`, `cache_n_violations=0`.

## Qwen3.5 Dense and MoE MLX — `qwen3.8-27b-mlx` approved and D-142 performance-qualified; `Qwen3.6-35B-A3B MLX` open

These checkpoints have bounded native import and normalization evidence across
GGUF, HuggingFace safetensors, and MLX (`mlx-lm` affine split-part and `SwitchGLU` expert)
containers (`spec/mappings/qwen35.cc`, Spike 42,
[m35-qwen35-mlx-and-moe-mapping](experiments/m35-qwen35-mlx-and-moe-mapping/README.md)).

- **Architectures:** `qwen35moe`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`.
- **Supported Checkpoints:**
  - `Qwen3.8-27B-MLX-4bit` (`TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac`, artifact `7a8d3e67…`): dense FFN with MLX 4-bit affine split parts (`kCodes`, `kBlockScales`, `kBiases`).
  - `Qwen3.6-35B-A3B-MLX-4bit-MTP` (`TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b`, artifact `27d99644…`): MoE with 3D stacked `SwitchGLU` expert projections (`switch_mlp.{gate,up,down}_proj`), 8-bit affine router and shared-expert gate, 4-bit affine shared-expert projections, and excluded auxiliary MTP drafter weights (`mtp.`, `language_model.mtp.`).
- **Fold Semantics:** Zero-centered RMSNorm scale `norm.plus_one` is recorded in effective stage folds without double-folding at import (`mlx-lm` already folds `+1.0` into weights), while `gdn.value_heads_tiled` and `ssm.a_neg_exp` are folded at import time.
- **Status:**
  - `Qwen3.8-27B-MLX-4bit` (`7a8d3e67…`): **approved for serving and D-142 performance-qualified** in `approvals.cc` (`qwen3.8-27b-mlx`, envelope 40,960 context, 4 slots; synced to both Sparks). Passed 8/8 Q-gate against TensorFold `cb2ebf05` (0 hard mismatches on short and depth) and BF16 truth, and passed 4-slot contamination (`0.0`). Official `n=4` `--mode dual` ABBA vs `TensorFold (llmp-tensorfold:cb2ebf0-m35-reference)` on `spark` (`22187d14-q27b-mlx-abba4-r4` @ `22187d14`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`): **QUALIFIED (8/8 cells strictly `faster`)** — `prefill_8k 1.0095×` (`1447.04` vs `1433.44`, CI `[1.0046, 1.0144]`), `decode_8k 1.0200×` (`14.42` vs `14.14`), `c1_decode 1.0207×` (`14.81` vs `14.51`), `c2_decode 1.0183×` (`28.28` vs `27.78`), `c4_decode 1.0540×` (`54.48` vs `51.69`), walls `1.0206×`/`1.0217×`/`1.0535×`.
  - `Qwen3.6-35B-A3B-MLX-4bit-MTP` (`27d99644…`): **unapproved / open** (and **NOT performance-qualified**). Re-timed in `APPR-MLX-QWEN` on `spark-b` (`appr-mlx-q36sp`, `9022e208` + `6f5a27bb`) vs TensorFold `cb2ebf05`: 8K prefill `6,074.49` vs `7,621.91` (`0.797x`), 8K decode `75.62` vs `80.42` (`0.940x`), 1K C1 `81.24` vs `84.18` (`0.965x`), 1K C2 `121.49` vs `85.71` (`1.417x`), 1K C4 `171.50` vs `183.90` (`0.933x`; `greedy_ok: true` on all 9 native runs; Round 3 reference timed out at 1200s); depth hard mismatches (`1,212` vs TensorFold `1,190`) also remain open.

## Gemma 2 2B

- **Architecture:** Gemma 2 (`spec/mappings/gemma2.*`); its approval row pins
  all 288 actual tensors' inventory ([gemma2.md](gemma2.md) records the M3
  profile and binding, retired in slice 4b).
  Served by the shared engine (D-107): the spec the `gemma2` mapping makes
  of the artifact, its components and the mapping's policy over GGML's
  kernels, step for step bit-identical to the M3 runner it replaced (now
  deleted) and at the 1% speed gate against it
  ([engine.md](engine.md#the-serving-adapter)); kept conversations in
  record version 2.
- **Checkpoint:** `bartowski/gemma-2-2b-it-GGUF@855f67ca`,
  `gemma-2-2b-it-Q8_0.gguf`, 2,784,495,456 bytes.
- **Artifact:** v0 `eb18d30d…`, deep-verified
  ([gemma2-execution](experiments/gemma2-execution/README.md)); v1 `92bbb574…`
  by `llmp import`, with v0 tensor-byte equivalence
  ([proof](experiments/m36-numerical-audit/v1-equivalence.md)). Current v1
  `151bedf7…` records the source norm fold with unchanged spec, index and all
  listed files ([publication proof](experiments/m35-source-fold/RESULTS.md)).
- **Template:** `ecd6ae51…` (above), through the interpreter; it refuses a
  system message.
- **Tokenizer:** classic SentencePiece from the GGUF (256,000 tokens);
  184 of 184 corpus encodings equal pinned llama.cpp's
  ([tokenizer.md](tokenizer.md)).
- **Decoding:** greedy (device greedy), plain; chat and literal completions
  and target likelihoods. Drafters, speculation, generated tools and thinking
  are refused. Seeded sampling: not verified for this model.
- **Envelope:** context at most 8,192, prompt chunks of at most 128 rows per
  owner, one or two slots (default 8,192/128/1), with a separately funded
  256-row joined prefill wave
  ([gemma2-serving](experiments/gemma2-serving/README.md)).
- **Verified:** all 33 stock full heads byte for byte in a representative C1
  control; 76/76 exact stock full heads on the first 256/768-prefix serving
  screen; five HTTP cases (scoring and repeats, chat/SSE/stops, refusal
  recovery, departed-peer progress, two kept conversations replayed exactly
  after restart); a near-8K model-switch control (8,063 saved tokens, exact
  initialized state and 64 continuation tokens after returns from Qwen3.8;
  [near-8K swaps](experiments/gemma-near8k-swaps/README.md)). Broader context,
  memory/swap and sustained qualification: not verified.
- **Known divergences:** D-142 qualified (`8/8 faster`, `greedy_ok=true`, `cache_n_violations=0`) vs `llama.cpp v1.0.0` in 7 paired ABBA blocks (`track1-q8-qual3` on `spark-b`, [report](experiments/m35-perf-audit/track1-q8-post81b12a79.md)): `prefill_7936` `1.3050×`, `decode_7936` `1.0474×`, C1/C2/C4 decode `1.0965×`/`1.2476×`/`1.2914×`, wall `1.1109×`/`1.2328×`/`1.3002×`. Earlier M3 speed against stock `llama.cpp` is recorded in [gemma2.md](gemma2.md).

## Gemma 3 4B QAT

- **Architecture:** Gemma 3 (`spec/mappings/gemma3.*`); its approval row pins
  its tensor inventory ([gemma3.md](gemma3.md) records the M3 profile and
  binding, retired in slice 4b). Served by the shared engine (D-107):
  the spec the `gemma3` mapping makes of the artifact, its components and
  the mapping's policy over GGML's kernels, step for step bit-identical to
  the M3 runner it replaced (now deleted) and at the 1% speed gate against
  it ([engine.md](engine.md#the-serving-adapter)); kept conversations in
  record version 2.
- **Checkpoint:** `ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0`,
  `gemma-3-4b-it-qat-Q4_0.gguf`, 2,526,080,992 bytes.
- **Artifact:** v0 `8c710341…`, deep-verified; v1 `5d4674ce…` by `llmp import`,
  bit-identical to v0 ([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md))
  ([gemma3-execution](experiments/gemma3-execution/README.md)). Current v1
  `e6174d3a…` records the source norm fold with unchanged spec, index and all
  listed files ([publication proof](experiments/m35-source-fold/RESULTS.md)).
- **Template:** `7de1c58e…` (above), native.
- **Tokenizer:** classic SentencePiece from the GGUF (262,208 tokens);
  184 of 184 corpus encodings equal pinned llama.cpp's.
- **Decoding:** greedy (device greedy), plain or, by default since slice
  S3g, drafterless history-copy speculation for greedy requests
  (`history_rows = 7`, 2.29 times plain decode at C1/C2/C4; qualified on
  quality against llama.cpp,
  [S3 section 10](experiments/m35-history-copy-drafts/README.md#10-the-gemmas-gated-on-quality-slice-s3g-2026-11-05);
  `history_rows = 0` turns it off); chat and literal completions, scoring.
  Seeded sampling: not verified for this model.
- **Envelope:** prompt chunks of at most 128 rows, one or two slots at
  context at most 4,096 (default 4,096/128/1), or one slot at an explicit
  context up to 8,448; larger contexts and more slots refuse
  ([runtime-serving](runtime-serving.md)).
- **Verified:** with checked norm chains, all 33 bounded stock heads exactly;
  HTTP lifecycle, kept conversations across restart and a public scalar 8K
  gate with one Gemma3/Qwen model-switch pair (8,192 saved tokens, 64
  continuation tokens) pass
  ([gemma3-execution](experiments/gemma3-execution/README.md#public-scalar-8k-and-one-model-switch-pair-2026-10-07)).
  Corpus/retrieval quality, maximum context, broader cohorts and sustained
  memory/swap: not verified.
- **Known divergences:** a short matched C2 cycle 1.49% above stock
  ([gemma3.md](gemma3.md)); no parity claim.
- **Images (slice P3a-2, D-129):** with `encoder =` the SigLIP tower
  (`mmproj-model-f16-4B.gguf`, SHA-256 `c5271cab…`, artifact `f8a1a48e…`)
  the model takes chat images (PNG, JPEG; 256 rows an image; OpenAI and
  Anthropic routes). Verified against llama.cpp mtmd v0.6.0: the tower's
  rows (P3a) and a two-image prompt parsed by each route's parser,
  rendered, fitted, encoded and injected by the serving code (its cohort
  copy checked by exact self-consistency): tokens equal mtmd's, and
  teacher-forced scores within the v2 bounds from mtmd's spread (mean
  |Δnll| 0.122, 2 hard of 62); exact batching, follow-up reuse, swap,
  cancellation and hang recovery; the OpenAI SDK unmodified
  ([report](experiments/m35-p3a-vision/README.md#p3a-2-served-through-the-chat-route-d-129)).
  Speed of image prompts: not measured.

## Gemma 2 27B-it BF16

- **Architecture:** Gemma 2 (`spec/mappings/gemma2.*`); its approval row (`gemma-2-27b-it-bf16`,
  `APPR-F9d-GEMMA27B`) pins all 508 tensors' inventory (`a3145e2a…`) and the `norm.plus_one` fold
  (185 tensors, `f6971f97…`).
- **Checkpoint:** `google/gemma-2-27b-it@aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0` (BF16
  safetensors, 12 shards).
- **Artifact:** v1 `06a4ca767e9fc547dfed0ac5e28e987ee0ea87d32265a116b276489be06da15d` (spec
  `f697b5ae…`).
- **Envelope:** context 8,192, 4 slots, engine-default prefill chunks (4,096 rows).
- **Verified ([report](experiments/m35-f9d/README.md)):** 4-slot contamination `0.0` mean/max
  NLL diff (`4/4` identical); speed against `vLLM v0.33.0` BF16 passes every D-085 cell
  (8K prefill `1,341.64` vs `1,382.04` tok/s = `0.971×`, 1K C1 prefill `1,278.63` vs `1,344.35` =
  `0.951×`, 8K decode `1.230×`, C1/C2/C4 `1.229×`/`0.998×`/`0.990×`); Q-gate vs `transformers`
  BF16 `sdpa` records mean `|ΔNLL|` `0.04852` / `0` hard (short) and `0.05577` / `3` hard (depth).

## Gemma 3 27B-it BF16

- **Architecture:** Gemma 3 (`spec/mappings/gemma3.*`, text-only mapping excluding `vision_tower.`
  and `multi_modal_projector.`); its approval row (`gemma-3-27b-it-bf16`, `APPR-F9d-GEMMA27B`) pins
  all 808 tensors' inventory (`c668e8ab…`) and the `norm.plus_one` fold (373 tensors, `43e121aa…`).
- **Checkpoint:** `google/gemma-3-27b-it@005ad3404e59d6023443cb575daa05336842228a` (BF16
  safetensors, 12 shards).
- **Artifact:** v1 `208ef050a837b131a56973265828beb62f7f4b175028fdc58f6e6d2539730c7f` (spec
  `0c306d8b…`).
- **Envelope:** context 16,384, 4 slots, engine-default prefill chunks (4,096 rows, 2,048 at
  `>= 32K`).
- **Verified ([F9d](experiments/m35-f9d/README.md), [D-142 qualification](experiments/m35-perf-audit/track2-decode-attn-lmhead.md)):**
  short Q-gate vs `transformers` BF16 `sdpa` PASS (mean `|ΔNLL|` `0.02801 ≤ 0.035`, `0` hard, PPL
  `−0.1255%`), depth mean `|ΔNLL|` `0.02743` / `0` hard; 4-slot contamination `0.0` mean/max NLL
  diff (`4/4` identical); D-142 **qualified** (`9/9 faster`, `0 slower`, `0 unresolved`,
  `greedy_ok=true`) against `vLLM v0.33.0` BF16 in 3 paired ABBA blocks on `spark`: 8K prefill
  `1.0261×`, 8K decode `1.0413×`, 1K C1 prefill `1.0280×`, C1/C2/C4 decode
  `1.0429×`/`1.0452×`/`1.0301×`, C1/C2/C4 wall `1.0425×`/`1.0330×`/`1.0277×`.

## Gemma 4 26B-A4B and 31B

- **Architecture:** Gemma 4 (`spec/mappings/gemma4.*`): 26B-A4B mixture of
  experts and 31B dense, each pinned by its approval row (the M3 profiles and
  bindings, retired in slice 4b, are recorded in [gemma4.md](gemma4.md)).
- **F32 router (G1c):** 26B-A4B's F32 `ffn_gate_inp` product runs in F32
  instead of TF32. Its frozen pins and its assistant's were re-recorded on
  its bounded 1,070-target scored control (9.9206 → 9.8496 nats); there is
  no independent reference ([G1c](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)).
- **Checkpoints:** `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48`
  `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`; `unsloth/gemma-4-31B-it-GGUF@c1ac76e9`
  `gemma-4-31B-it-UD-Q4_K_XL.gguf`. The dense transformers release
  (`google/gemma-4-31B-it@842da379`, BF16 safetensors, which states
  `text_config.num_experts: null`) imports since 2026-10-26 (v1
  `38f44321…` on `spark`, a scratch store; the nulls are read as absent);
  not served or verified.
- **Artifacts:** v0 `4ddb360c…` (26B-A4B) and `32c92e07…` (31B)
  ([gemma31-serving](experiments/gemma31-serving/README.md#identities-and-memory));
  v1 `23f6b7c1…` (26B-A4B) and `91580585…` (31B) by `llmp import`, each
  bit-identical to v0, and the assistants' v1 `2e376795…` (26B-A4B) and
  `f931e7a0…` (31B) bit-identical to their v0 with the targets
  ([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md)).
  Current StoredSpec assistant replacements `1dfcaca9…` and `d9eee1ae…`
  preserve every encoded part and store the anchored protocol. Both runtime and
  lifecycle controls complete; 15 Gemma26 and six Gemma31 frozen differences
  reproduce the exact legacy-runtime observations. These are negative numerical
  results, with no golden or qualification change. Both replacements are installed
  on both Sparks
  ([migration proof](experiments/m35-stored-drafter/RESULTS.md)).
- **Template:** `845f1ee4…` (above), native by probe; plain chat disables
  thinking.
- **Tokenizer:** Gemma 4 raw UTF-8 BPE from the GGUF (262,144 tokens in
  both profiles); on the 26B-A4B's metadata, 184 of 184 corpus encodings
  equal pinned llama.cpp's.
- **Decoding:** greedy (device greedy) and seeded sampling, plain or, with
  a `drafter` (the profile's assistant, `gemma4-assistant`: `1040a029…` for
  26B-A4B, `447a5c20…` for 31B), speculative (three drafts a unit, each pass
  reading the target's cache and final-norm features, one verify; greedy
  agreement or seeded speculative sampling); without a drafter, by default
  since slice S3g, drafterless history-copy speculation for greedy requests
  (`history_rows = 7`: 1.46 times plain decode on 26B-A4B and 1.76 times on
  31B at C1/C2/C4; qualified on quality against llama.cpp,
  [S3 section 10](experiments/m35-history-copy-drafts/README.md#10-the-gemmas-gated-on-quality-slice-s3g-2026-11-05);
  `history_rows = 0` turns it off; ignored beside the assistant); chat and
  literal completions and target likelihoods. Generated thought and tool
  calls are refused.
- **Engine:** served by the shared engine (D-107) since M3.6's migration
  (slice G2c): the spec the `gemma4` mapping makes of the artifact (composed
  with the `gemma4-assistant` mapping's drafter stage when it speculates),
  its components and the mapping's recipe for the serving envelope over
  GGML's kernels, step for step bit-identical to the M3 runner and
  assistant ([engine.md](engine.md#the-serving-adapter)); kept
  conversations in record version 2. The M3 runner, plans, graph builders,
  assistant and serving class, with their internal diagnostics, are
  deleted (slice G2d).
- **Envelope:** at context at most 8,192 and at most four slots, each
  profile selects its checked optimized recipe (joined serving, norm chains
  and owner attention; 26B-A4B adds MoE route/reduce and 1,024-row prefill);
  larger configurations take the same rule text with 128-row chunks, up to
  twelve owners, and since slice J3 their owners join too (prompt chunks
  and decode steps): joined prompts' quality against llama.cpp's own batch
  spread at context 32,768 with up to eight owners (reads to 1,152),
  joined decodes of eight owners at reads to 20K, and speed against owners
  alone
  ([J3](experiments/m35-j3-gemma4-wide/README.md),
  [dense31 bridge](experiments/gemma31-serving-bridge/README.md),
  [Gemma26 recipe](experiments/gemma26-production/README.md)). Each
  approval admits both domains at M3's bounded admission: twelve owners;
  context to the trained 262,144, long-context quality not verified past
  J3's reads (memory bounding it below). A configuration that names no
  context takes the bounded recipes' 8,192.
- **Verified:** seeded histories and own frontier rows agree across solo and
  1–12 scalar owners as M3 served them (owners alone; since J3 the 1–12
  owner cohorts join and each composition replays its own tokens bit for
  bit, the joined quality gated in J3), with rollback, spill, kept restart and cross-profile
  switch controls ([gemma31-serving](experiments/gemma31-serving/README.md));
  31B's C1/C4 8K continuations have zero predicted-ID differences and its
  1,024-row corpus complete head parity; 26B-A4B reproduces stock's exact
  tokens and byte-identical 1,024-row corpus heads; near-8K model-switch
  controls pass for both
  ([near-8K swaps](experiments/gemma-near8k-swaps/README.md)). On the
  shared engine: the quality control's scores and replies, the near-8K
  switch rows and the served controls above unchanged, the 1% gate passed
  against the M3 build, and the 31B assistant's greedy screen
  byte-exact and 4.41% faster
  ([results](experiments/m36-baselines/README.md#gemma-4-26b-a4b-and-31b-on-the-shared-engine-slice-g2c)).
  Sustained performance, broad semantic quality, served assistant speed
  and long context: not verified.
- **Vision (slice P3a-3, in review; not qualified):** each model's gemma4v
  tower (every archived mmproj: unsloth's, the QAT release's and Google's,
  all BF16) served as one model with it (`encoder =`); images at their own
  fitted sizes, their rows bidirectional on the sliding layers only. The
  three-image chat prompt scores within its pre-registered bounds against
  llama.cpp mtmd on both routes, and so does an answer teacher-forced
  through decode steps beside a decoding peer (under its answer rows' own
  bounds, mtmd's spread on those rows); the encoder rows of all six
  towers meet the re-registered (v2) bound against transformers' F32 tower
  fed the same pixels (its own BF16 spread; wide on the two largest
  images); v1's mtmd-based bound failed by mtmd's GELU-quick activation
  (the checkpoint states GELU-tanh)
  ([report](experiments/m35-p3a-vision/README.md#p3a-3b-the-large-images-diagnosed-the-encoder-gate-on-quality-v2-the-cohort-re-gated)).
  *Video (slices P5, P5b):* served on 26B-A4B with gemma26-vision (gated
  on the UD-Q4_K_M LLM), whose
  reply-score gate (G4) passes on two clips whose answers depend on frame
  order and count, against its own HF F32 truth within twice the HF
  BF16-vs-F32 spread, the dropped-frames, reversed-frames and grey
  controls outside
  ([report](experiments/m35-p5-video/README.md#p5b)). 31B's video is
  refused (`400`): against its own HF F32 truth its real arm passes, but
  on the count clip the grey and dropped-frames controls fall inside the
  gate, so the gate is blind there. The drafter beside
  images is refused.
  *Large images qualified on the serving decode path (P3a-3c):* serving
  decodes JPEGs with libjpeg-turbo as transformers' Pillow does and turns
  them upright by their EXIF orientation as its `load_image` does (on every
  committed and EXIF-rotated fixture, the decoded and fitted pixels equal
  the reference's byte for byte, on aarch64 and x86-64), so images fitted to roughly
  900 to 1,120 rows (a 1080p screenshot's 920, a phone photo's 1,064) meet
  the v2 encoder bound through the server's own decode (`large.jpg` 0.042 /
  0.040 relative RMS, bound 0.171 / 0.182), and a large image's teacher-
  forced answer scores within bounds registered from mtmd's own spread
  ([report](experiments/m35-p3a-vision/README.md#p3a-3c-server-side-image-fitting-and-libjpeg-turbo-decode)).
  Oversize images are fitted (aspect kept); `detail: "low"` fits to the
  processor's least budget of 70 cells (`min_pixels`), which mtmd's
  rounding can leave below 70 (`large.jpg`: 63 rows) or above it (a
  100 x 100 image: 81); new images are scaled down to fit the remaining
  context, refused only below that least size, and an image keeps the fit
  its conversation's first turn gave it. Reduced-scale JPEG decode is
  Pillow's draft path byte for byte but failed its quality gate: the
  per-alias `image_reduced_decode`, off by default. Not covered: a PNG's
  XMP or text-chunk EXIF orientation, and malformed EXIF (read as upright,
  where Pillow may raise).
  *Prompts join in prefill (slice J2):* inside the 4K/2-slot and 8K/4-slot
  envelopes, image prompts, like text ones, join other prompts' prefill
  waves. A joined image prompt scores within mtmd's bounds, and its rows do
  not depend on its peers' content
  ([J2](experiments/m35-j2-gemma4-joined/README.md)).
- **Known divergences:** 31B's whole serving cycles 0.73%/1.36% (C1/C4) slower
  than the reference after [gap closing](experiments/gemma-gap-closing/README.md);
  26B-A4B's C1/C4 within 0.6% of stock. Earlier scalar screens' quality
  failures stay recorded in [gemma4.md](gemma4.md). Speculative output with
  the assistant equals plain only up to the model's measured batch
  sensitivity, as llama.cpp's does: a verify's rows differ from the decodes
  they stand for exactly as llama.cpp's ubatch-4 rows differ from its
  ubatch-1 rows, which on these GGUFs includes argmax changes at margins of
  several nats (26B-A4B 100, 31B 21 of 1,200 teacher-forced rows above 0.5
  nats), so greedy speculative and plain replies part
  ([VQ](experiments/m35-vq-verify-equivalence/README.md)). The opt-in
  `exact_verify` setting removes this per owner. Every verify row then
  equals its one-row decode bit for bit, at a measured cost
  ([exact verify](experiments/m35-vq-verify-equivalence/README.md#exact-verify-slice-vq-2026-11-14)).
  The same setting is qualified for Gemma 3 4B.

- **GGML v0.9.0 (D3a, 2026-11-07):** against a llama.cpp v0.9.0 reference
  the likelihood rows, two-row check and verify parity pass after dropping
  the scalar-norm patch. The 26B-A4B components decode passes, but its prompt
  failed on the earlier fixed-v0.9.0 tree (max 11.21 against 9.01; mean
  1.862 against 1.842). The later provisional Q8 candidate passes both
  component phases; final family qualification and its Gemma26 speed gate
  remain open (+3.66%/+2.91% C1/C4 decode time in the ordinary two-block
  comparison against v0.6.0, formal INCOMPLETE). The 31B and its
  assistant's frozen digests are re-recorded; 26B-A4B digests remain open ([D3a](experiments/m35-d3a-ggml-v090/README.md#the-re-gate-continuation-2026-11-07)).
- **EXL3 (D2f-2a, D2f-2):** `turboderp/gemma-4-26B-A4B-it-exl3` at 2.54 bpw (`5b468457`) and 4.10 bpw (`71026023`), mcg, serve on the shared engine: each expert's trellis, `suh` and `svh` sit side by side in multi-part expert slabs read through `kMatMulId`, and a routed launch takes up to 16,777,215 pairs. Quality against transformers BF16 (the model both rates were quantized from), scored in Gemma 4's own model turn on five texts (5,115 rows): every native arm (512, 64, 8 and 1-row chunks, fused and per projection) sits inside the truth-spread bounds (4.10 bpw 0.1855-0.1877 against 0.194; 2.54 bpw 0.4785-0.4803 against 0.485), no farther from the truth than ExLlamaV3's worst geometry. The matched check against ExLlamaV3 failed in all 16 cells and is recorded as such; the orchestrator ruled it an agreement check under AGENTS.md rule 11 ([ruling](experiments/m35-d2f2-moe-experts/README.md#orchestrator-ruling-2026-11-15)). Speed: decode runs the experts as one fused routed node at 1 to 8 rows (D2f-2: 1.29-2.40x over per projection, C1/C2/C4 at 512 to 8,192 deep) at 0.85-0.94x of ExLlamaV3 v1.6.6, then 0.96-1.04x at C1/C2/C4 after 1,024 tokens and 1.01-1.02x at C1 after 8,192 once D2f-2c captured the step in graphs ([report](experiments/m35-d2f2c/README.md)); prefill groups the routed pairs by expert from 4 pairs an expert (D2f-2b: each expert reconstructed once a step and multiplied with all its rows by CUTLASS's grouped GEMM), 2.84-2.98x over the per-pair product at the default chunk; quality inside the same truth-spread bounds at 512, 1,024 and 4,096-row chunks (4.10 bpw 0.1856-0.1869, 2.54 bpw 0.4804-0.4806). Past the qualified envelope (context above 8,192) the 128-row fallback chunk keeps prefill near 290 tokens/s, 0.12-0.46x of ExLlamaV3; at 2,048-row chunks 1.32x (512 tokens), 0.79-0.84x (2,048) and 1.37x (8,192) (D2f-2d, an open speed item). D2f-2e: experts routed more than 256 rows of a prompt step leave the fused MoE kernel for a heavy-expert tier (rotated-basis reconstruction to F16 and grouped GEMMs, as ExLlamaV3 does above its `fused_rows`): prefill 1.16-1.27x over main from 2,048 tokens and 1.04-1.05x at 512 (both rates, decode unchanged, +0.25 GiB peak), quality inside the truth-spread and long-cell bounds, 1.18x of ExLlamaV3 v1.6.6 at 2,048 tokens and 1.39-1.97x at 8,192-16,384 ([report](experiments/m35-d2f2e/README.md)). Not verified: batching beyond the measured C1/C2/C4, context beyond 8,192, speculative decoding, a v1 swap table; C2/C4 at 8K depth and 1,024-row-chunk prefill not compared against ExLlamaV3 after the heavy-expert tier; quality checked to 4,608 tokens; no batched EXL3 contamination check recorded. Approved in `runtime/approvals.cc` (APPR, 2026-11-20) as `gemma-4-26b-a4b-it-exl3-2.54bpw` (artifact `ccb6dc65…`) and `-4.10bpw` (`02f3dbc7…`), envelope 8,192 context and four owners; the evidence is D2f-2/2c/2e's quality against transformers BF16 and speed against ExLlamaV3 v1.6.6 above. Post-`caac385e` D-142 ABBA (`spark-b`, `track1-exl3-postcaac-7`, `n=3`, [report](experiments/m35-perf-audit/track1-exl3-postcaac385e.md)): 2.54 bpw stays `kSlower` (`7/9 faster`, `1k_c4_decode` `0.9696×` `[0.9604, 0.9789]` `slower`, `1k_c2_decode` `0.9924×` `unresolved`, `greedy_ok=false` at C2/C4); 4.10 bpw moves to `kUnresolved` (`7/9 faster`, `0 slower`, `1k_c2_decode` `1.0058×` & `1k_c4_decode` `0.9896×` `[0.9745, 1.0050]` `unresolved`, `greedy_ok=false` at C2/C4); at `n=5` on `94e7f12d`/`6dc2dc93` (`spark`, `track1-g4-exl3-sweep3`, [report](experiments/m35-perf-audit/track1-gemma4-exl3-muse-sweep.md)), 4.10 bpw moves to `kSlower` (`8/9 faster`, `1k_c4_decode` `0.9850×` `[0.9762, 0.9938]` `slower`, `greedy_ok=false` at C2/C4).
- **NVFP4 26B-A4B (G4-NV-26B / G4-NV-26B-PF2, `APPR-G4-NV-26B`, 2026-11-22):** `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` (ModelOpt NVFP4 group size 16 on routed experts `experts.{0..127}.{gate,up,down}_proj`, attention/dense MLP/router/`lm_head` in BF16, text-only) is approved in `runtime/approvals.cc` as `gemma-4-26b-a4b-nvfp4` (artifact `de8e5b24…`, envelope 8,192 context and four owners). Quality (5,115 turn rows, [report](experiments/m35-g4nv26/README.md)): all three chunk sizes (`n512`, `n8`, `n1`) pass pre-registered truth-spread bounds against `transformers` BF16 `sdpa` (`0.2159–0.2817` mean \|dNLL\|, `108–205` hard, `+0.3352%..+1.1325%` PPL) and `vLLM v0.33.0` (`b2560`/`b3072`/`b4096`); 4-slot contamination (`--slots 4 --context 16384`) `0.0` `max_abs_nll_diff`. Speed vs `vLLM v0.33.0` (`g4nv26-pf2-spd6`, `spark`): 8K prefill `7,574.0 tok/s` (`0.912×`), 8K decode `36.76 tok/s` (`1.283×`), C1 `37.96 tok/s` (`1.308×`), C2 `62.43 tok/s` (`0.985×`), C4 `103.38 tok/s` (`0.943×`) — all pass D-085.
- **EXL3 31B (G4-31, 2026-11-20, main `4fdb2bc7`):** `turboderp/gemma-4-31b-it-exl3` (dense, mul1 2.00 `37c1d76c`, 2.50 `d72250d4`, 3.00 `5b465217`, 4.00 `13e18523`; mcg 3.00 `d27c062b`) imports (stable IDs; 3.5 and 6.0 bpw are not archived) and runs on the shared engine under the generic EXL3 plans. Gate: mean |dNLL|, hard mismatches and PPL change against transformers BF16 sdpa (`google/gemma-4-31B-it@842da379`) in Gemma 4's own turn, 5,115 rows, bounds from ExLlamaV3's spread and the truth's eager-against-sdpa variance, written before the dumps ([report](experiments/m35-g4-31/README.md)). **4.00, 3.00 and 2.00 bpw (mul1) pass at 512-, 8- and 1-row chunks** (4.00: 0.2036-0.2038 / 57-59 / +0.53..+0.56% against 0.205 / 61 / 0.651%, ExLlamaV3 0.2038-0.2040; 3.00: 0.3960-0.3961 / 311-314 against 0.398 / 318; 2.00: 1.0152-1.0153 / 1,251-1,253 against 1.018 / 1,259). **2.50 mul1 and 3.00 mcg miss only the hard-mismatch count** (2.50: 890-892 against 888, mean |dNLL| 0.8112-0.8113 against 0.813; mcg 3.00: 320 against 319 at 8 and 1 rows, 318 at 512 rows passes): rows at the 0.5-nat near-tie threshold; not approved; a fresh-row re-gate ([report](experiments/m35-g4-31/README.md)) passes 2.50 mul1 and misses 3.00 mcg by 2 rows, and the 4.00 control's n512 PPL miss (-0.204% against 0.1802%) is one document's FA2 prefill one-off at row ~506 (FA2 matches an FP32 recomputation to F16 rounding), the size of the truth's own eager-against-sdpa spread; ruled not a native defect, results stand (2026-11-21). **Large-corpus re-gate (2026-11-21, main `a402bbb2`, 20 documents, 20,460 rows, the truth's eager-against-sdpa spread added to the PPL and hard-row bounds, written before any dump): 2.50 mul1 (0.7877 / 3,698-3,704 / +10.47..+10.50% against 0.789 / 3,713 / 10.8128%) and 3.00 mcg (0.4126-0.4128 / 1,239-1,243 / -0.92..-0.94% against 0.414 / 1,254 / 1.098%) pass every statistic at 512-, 8- and 1-row chunks and are approved** (`gemma-4-31b-it-exl3-2.50bpw`, `gemma-4-31b-it-exl3-3.00bpw-mcg`, artifacts `2aab99de...` and `08e9bc6d...`, envelope 8,192 context and four owners). Speed against ExLlamaV3 v1.6.6, same session (4.00 / 3.00 mul1): 8,192-token prefill 2.26x / 2.29x; decode after 8K 0.984x / 1.153x, C1 / C2 / C4 after 1K 0.983 / 0.981 / 0.954x and 1.168 / 1.107 / 0.965x (all inside D-085's 0.909). 2.00 mul1 decode 0.986-1.044x, 8K prefill 2.29x; 2.50 mul1 1.002-1.081x, 2.27x; mcg 3.00 0.963-0.990x, 2.31x (all inside D-085). **Approved** in `runtime/approvals.cc` (G4-31, 2026-11-21) as `gemma-4-31b-it-exl3-4.00bpw` (artifact `1ec9e596...`), `-3.00bpw` (`bd9085cb...`) and `-2.00bpw` (`d1d8b9d5...`), envelope 8,192 context and four owners; the 2.50 mul1 C4 request 1 departs from its solo greedy run at token 97 (agreement, not an invariant). Near-qualify D-142 ABBA sweep on `main` `6dc2dc93` (`spark-b`, `track1-near-qualify-3`, `greedy_ok=true`, [report](experiments/m35-perf-audit/track1-near-qualify-sweep.md)): **4.00 bpw (`n=7`) and 3.00 bpw (`n=6` completed blocks) are `QUALIFIED`** (`9/9 faster`, `0 slower`; 4.00 bpw `1.0073–2.4720×`, 3.00 bpw `1.0096–2.5045×`).
- **NVFP4 31B (G4-31B-NVFP4, `APPR-G4-31B-NVFP4`, 2026-11-23, main `47f82899`, [report](experiments/m35-g4-31b-nvfp4/README.md)):** `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a` (ModelOpt 0.37.0, NVFP4 group 16 on dense MLPs across all 60 layers, BF16 attention/`lm_head`/`embed_tokens`, text-only mapping with generic dense/attention/`lm_head` `.input_scale` ignored patterns in `src/spec/mappings/gemma4.cc`) is approved in `runtime/approvals.cc` as `gemma-4-31b-it-nvfp4` (artifact `52782f78…`, 30 GiB, envelope 8,192 context and four owners) and serves coherent greedy chat (`"The capital of France is Paris."`). Pre-registered Q-gate against transformers BF16 `sdpa` (`google/gemma-4-31B-it@842da379`, 5,115 turn rows, bounds `0.451 / 341 / 11.089%` from `vLLM v0.33.0` `b2560`/`b3072`/`b4096` + eager/sdpa truth spread): **PASS** at all three chunks (`n512`: `0.3824 / 256 / +5.1219%`, `n8`: `0.3838 / 243 / +6.7639%`, `n1`: `0.2868 / 135 / +1.3267%`, all closer to BF16 truth than vLLM's `0.4228–0.4368 / 283–312 / +6.61..+8.85%` and also within bounds directly against all three vLLM geometries). 4-slot contamination (`contamination.py`, 4 slots, context 4,096): **PASS** (4/4 arrival-order identical, 4/4 same-prompt identical, `0.0` mean/max `|dNLL|` solo vs batched). Folded ABBA `--gpu` speed gate vs `vLLM v0.33.0` on `spark` (context 16,384): **passes every D-085 cell** (`8K prefill` 1,559.5 vs 1,674.8 tok/s = `0.931x`; `8K decode` 6.793 vs 6.725 = `1.010x`; `C1` 6.982 vs 6.815 = `1.024x`, wall `1.018x`; `C2` 13.290 vs 13.569 = `0.979x`, wall `0.964x`; `C4` 24.518 vs 26.377 = `0.930x`, wall `0.911x`; peak `MemAvailable` drop 35.9–47.8 GiB vs vLLM 84.0–84.4 GiB).

## Gemma 4 12B

- **Architecture:** the `gemma4` mapping (`spec/mappings/gemma4.cc`), 48 dense
  layers (`lllllg` x 8, `embedding_length = 3840`, `feed_forward_length = 15360`,
  16 query heads, 8 sliding KV heads `head_dim = 256` with `sliding_window = 1024`,
  1 global KV head `head_dim = 512` with `kv_tie = true`, `shared_kv_layers = 0`,
  `embedding_length_per_layer_input = 0`, `final_logit_softcapping = 30.0`, tied
  output).
- **Checkpoints & approvals (`APPR-G412`, 2026-11-22,
  [report](experiments/m35-g4-12/README.md)):**
  - `unsloth/gemma-4-12b-it-GGUF@fc034cff` `gemma-4-12b-it-Q8_0.gguf`:
    approved as `gemma-4-12b-it-q8_0` (artifact `d4d7660f…`, content
    `598f0ab1…`, 667 tensors, envelope 8,192 context and four owners).
  - `unsloth/gemma-4-12b-it-GGUF@fc034cff` `gemma-4-12b-it-Q4_K_M.gguf`:
    approved as `gemma-4-12b-it-q4_k_m` (artifact `af98d2eb…`, content
    `e77cdf9b…`, 667 tensors, envelope 8,192 context and four owners).
- **Quality & contamination:** against `llama.cpp v0.9.0` (`cd959bae`, b12110)
  under pre-registered 5-geometry self-variance bounds on Gemma 4 corpus IDs:
  - *Short (1,023 targets):* Q8_0 passes all 5 reference geometries (mean |ΔNLL|
    0.58383–0.73450 ≤ 1.113, hard mismatches 113–139 ≤ 543, ΔPPL
    −5.79%..+21.36% ≤ 57.64%); Q4_K_M passes against 512 FA on (0.50307 / 90 /
    +4.88%). Both Q8_0 and Q4_K_M produce the exact same 55-token greedy reply.
  - *Depth (9,215 targets):* Q8_0 passes all 5 geometries (mean |ΔNLL|
    0.50573–0.55784 ≤ 0.772, hard mismatches 981–1,149 ≤ 4,323, ΔPPL
    −13.11%..+2.24% ≤ 35.32%); Q4_K_M passes against 512 FA on (0.58798 / 1,196 /
    +4.98%).
  - *4-slot contamination (`--slots 4 --context 4096 --chunk 4096`):*
    `same_prompt_identical` true for all 4 slots and `teacher_forced_solo_vs_batched`
    0.0 mean and max |ΔNLL| on both Q8_0 and Q4_K_M.
  - *Turn-format BF16 truth check (informational, `google/gemma-4-12B-it@707f0a3b`):*
    Q8_0 mean |ΔNLL| 0.39284 (55 hard, 90.33% top-1) against `llama.cpp` Q8_0's
    0.35715 (58 hard, 90.53% top-1); Q4_K_M 0.85317 (174 hard, 80.18% top-1)
    against `llama.cpp` Q4_K_M's 0.85088 (169 hard, 80.47% top-1).
- **Speed (`Q4_K_M`, exclusive `--gpu` on `spark-b`):** against `llama-server v0.9.0`:
  8K prefill 1,936.1 tok/s warm (0.989× warm / 0.904× mean of 1,957.6); 8K decode
  47.62–71.81 tok/s (1.81×–2.74× of 26.24); C1 50.59 tok/s (1.850×, wall 1.790×);
  C2 70.62 tok/s (1.581×, wall 1.486×); C4 79.22 tok/s (0.993×, wall 1.077×).

## Gemma 4 E4B and E2B

- **Architecture:** the `gemma4` mapping (`spec/mappings/gemma4.cc`) with two
  generic additions (slice F16e,
  [report](experiments/m35-f16-gemma4-e4b/README.md)):
  - per-layer inputs: the `side.per_layer` side input (its table paged by rows
    through `engine/ple_rows.h`) and each layer's `residual.per_layer` block;
  - KV-shared layers: `attention.dense` with `kv_layer`, the state contract's
    `shared_in_stage`; the last `num_kv_shared_layers` layers read their
    type's last owning layer's K and V.
- **Checkpoints and gates** (short phase; Q8_0 also depth). Every gate re-ran after X3's GGML
  patch 0017, on the rebased build that carries the approvals (main `e20f7968` plus X3, runtime `afc46088…`, job
  `x3f-regate3`, spark), on 666-tensor imports, and reproduced the numbers below to the printed digits:
  | Source | Artifact | Gate |
  | --- | --- | --- |
  | `unsloth/gemma-4-E4B-it-GGUF@bfc15c38` Q8_0 | `b1d9b230…` (666 tensors; gated first on `724d98e3…`, 720) | vs llama.cpp, five geometries: 10 of 10 pass; reproduced on `b1d9b230…` |
  | same, BF16 | `f8ea4fc9…` | vs llama.cpp 0.040; vs transformers F32 0.027 |
  | same, Q4_K_M | `36c97e34…` | agreement fails (0.280 > 0.22); quality vs transformers BF16 passes (0.7998 ≤ 0.801) |
  | `unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4f` UD-Q4_K_XL | `248bf443…` | vs llama.cpp 0.125 |
  | `google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d` | `683d6200…` | vs llama.cpp 0.079 |
  | `google/gemma-4-E4B-it@ee0ef602` BF16 safetensors | `79665e8b…` | vs transformers 0.094 (BF16) / 0.029 (F32), after F16's RoPE-fusion fix |
  | `unsloth/gemma-4-E2B-it-GGUF@0314792d` Q8_0 | `69a38355…` (shared K/V not imported) | agreement gate failed its PPL bound (+4.0–5.8% against 3.911%) with F16-accumulating flash attention; re-gated on quality in the model's turn against transformers BF16 (F16f-q, 2026-11-15): 0.0913 / 1 hard / −1.87% inside bounds 0.100 / 5 / 3.45% from llama.cpp's own spread; **quality passes**; approved as `gemma-4-e2b-it-q8_0` (F16f-a, 2026-11-15; artifact `300bca1b…`, 541 tensors, same quality re-confirmed; envelope C4 at 8K; [section 10](experiments/m35-f16-gemma4-e4b/README.md#10-f16f-a-e2b-q8_0-approved-2026-11-15)) |
- **qat UD-Q2_K_XL** (F16e-rest, 2026-11-14,
  [section 8](experiments/m35-f16-gemma4-e4b/README.md#8-f16e-rest-qat-ud-q2_k_xl-2026-11-14)):
  `unsloth/gemma-4-E4B-it-qat-GGUF@8c5a9e4f`, artifact `493ff8dd…`.
  Against llama.cpp, 0.022 / 0 hard / −0.16% PPL, within its own spread's bounds
  at all five geometries. Speed against llama-server on the same Spark: 8K/32K
  prefill +77%/+83%, decode +63%/+49%, C1/C2/C4 +45%/+26%/+13%.
- **Images, and images beside audio (slice AUDIO-3, 2026-11-21,
  [report](experiments/m35-audio3/README.md)):** the mmproj's vision tower
  (`unsloth/gemma-4-E4B-it-GGUF@bfc15c38` `mmproj-BF16.gguf`, `--component vision`:
  gemma4v with clipped linears and no standardization, artifact `dce0f365…`,
  approved as `gemma-4-e4b-it-vision-bf16`) is within transformers' own BF16-vs-F32
  spread on all seven images (rel RMS 0.0031–0.0073 against bounds 0.012–0.042).
  `encoder = ["<vision>", "<audio>"]` serves both towers in one model: ten
  image+clip turns (either order) teacher-forced on the BF16 decoder score mean
  |dnll| 0.0003–0.0088 against the pooled bound 0.0371, top-1 agreement above every
  bound, renderings token-identical to transformers'; each part's rows are
  byte-identical beside another peer and a repeat is byte-identical. Its image rows
  attend causally (mtmd's rule for the 1536/2560-wide LLMs). Speed is not gated
  (the towers run as their single-encoder stages do).
- **Quality-gated, speed open (F16e-E4B-CT / F16e-E4B-CT-SPEED2, 2026-11-23):** E4B qat w4a16
  compressed-tensors (`google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa`, re-imported without synthesized
  zeros as `0cf9d0bd…`, symmetric 4-bit `g32`) passes quality against `vLLM v0.33.0` (`0` hard
  mismatches, mean |dNLL| `0.04066–0.04072`, PPL `+0.041%` to `+0.067%` across `n512`/`n8`/`n1`,
  5,115 turn rows; `f16e-ct-sp2-qgate2`/`qgate3`) and exact-weights `transformers` FP32 on the same
  checkpoint (`0` hard mismatches), and passes 4-slot contamination (`--slots 4 --context 8192`:
  4/4 `order`, `same_prompt_identical=true`, 4/4 `max_abs_nll_diff=0.0`). Folded interleaved ABBA
  speed vs `vLLM v0.33.0` on `spark-b` (`f16e-ct-sp2-abba2`, ticket 4106) beats vLLM on 8K prefill
  (`5,988.1` vs `5,848.3` = `1.024×`) and 8K decode (`47.82` vs `47.39` = `1.009×`), and improved
  C1 (`49.65` vs `50.45` = `0.984×`, `+7.8%`), C2 (`96.08` vs `109.44` = `0.878×`, `+34.8%`), and
  C4 (`169.51` vs `209.24` = `0.810×`, `+66.7%`) via symmetric midpoint zeros, Stream-K
  with `CodePairScaledF16`, pipelined group-4 split-K FlashDecoding, `llmp.norm_add_norm_f32`, and
  resident PLE placement; remains **open / not approved** in `approvals.cc` under the `>= 1.000×`
  policy pending Marlin-style 16×64 tile-packed 4-bit layout and fused QKV projection
  ([report](experiments/m35-f16e-e4b-ct/README.md)).
- **Not gated:** E2B w4a16 compressed-tensors and the other archived E2B and E4B formats
  normalize (`Gemma4SmallModelsTest`) but are not gated.
- X3's re-gate imported Q4_K_M as `9ec0a562…`, BF16 as `f55c162d…` and the BF16
  safetensors as `78fff840…` (666 tensors; QAT UD-Q4_K_XL and google q4_0 were 666 already).
- **Approvals (X3; qat UD-Q2_K_XL F16e-rest):** E4B Q8_0, Q4_K_M (on its quality gate), BF16, qat
  UD-Q4_K_XL, qat UD-Q2_K_XL and google qat q4_0 GGUFs, envelope C4 at 8K (`runtime/approvals.cc`; inventories
  and spec pinned by `Gemma4SmallModelsTest`). E2B: Q8_0 only (F16f-a). The policy for
  per-layer-input targets takes 512-row prompt chunks.
- **Q8_0 outside the GB10 I16 grant (D3a-f, 2026-11-11):** the prepared-I16
  Q8 products are granted only on the GB10 (sm_121) at 1–15 rows; elsewhere
  Q8_0 runs GGML v0.9.0's own Q8_1 arithmetic. On the RTX 3080 Ti (sm_86),
  main's runtime passes E4B Q8_0's X3 verify gate (k4 and k8, unchanged bounds;
  k8 across-window mean KL 1.398e-3 against its 1.404e-3 bound) and its
  whole-model short/depth gate against all five llama.cpp geometries (10 of
  10). On the GB10, the whole-model gate, whose 512-row prefill chunks take
  the non-I16 path, passes 10 of 10 on main. No grant extension was needed
  ([record](experiments/m35-d3a-ggml-v090/README.md#d3a-f-review-follow-up-2026-11-11)).
- **Decoding:** greedy and seeded sampling. History-copy speculation is off by
  default for any target with per-layer inputs or KV-shared layers (E2B and
  E4B): their multi-row verify is not qualified. E4B's history-copy verify
  parted from single-row decode at 4.3–5.2 nats because GGML's vector flash
  attention read its first query column before the kernel writing the queries
  had finished, under PDL (X3, [RE-069](rough-edges.md); GGML patch 0017). Since the fix,
  E4B's teacher-forced 4- and 8-row verify rows match llama.cpp's own
  ubatch-4/8 against ubatch-1 statistics (mean KL 1.6e-3 / 1.5e-3, no
  argmax change above 0.5 nats, against llama.cpp's 1.9e-3 / 1.5e-3 and
  none). No S3g-style gate (free generations, speed) has qualified a default yet.
- **Speed:** measured on E4B Q8_0 only, against llama-server on the GB10, without
  speculation:
  - 8K prefill −4%;
  - C1/C2/C4 decode +11/+2/**−9.98%** (C4 is at the D-085 line);
  - Before K2: 32K prefill −29%, decode −50%; E4B's attention groups four
    query heads a KV head, which no grouped tile took, so it decomposed.
  - **Since K2** (4-head tiles, 2026-11-14, against main's own arm): 8K/32K
    prefill 6,592/6,132 tok/s (1.67x/2.35x), 32K decode 35.5 tok/s (2.83x),
    C1/C2/C4 unchanged (38.5/64.8/104.0); against llama.cpp's recorded
    numbers +60%/+67% prefill, +15% 32K decode, C4 −8.9%
    ([K2 report](experiments/m35-k2-group4-attention/README.md)); quality
    re-gated against llama.cpp (short and depth pass).
  - No speed evidence for the other approved formats.
  - **E2B Q8_0** (F16f-a, against llama-server b11429, same Spark, arms alternated):
    8K/32K prefill +146%/+163% (19.0K/16.3K tok/s), decode +34%/+27% (76.7/68.8
    tok/s), C1/C2/C4 aggregate decode 79.2/103.2/150.3 against 59.7/85.9/126.7
    (+33%/+20%/+19%). Greedy rule at C4: request 2 parts at its first token at a
    0.509-nat solo margin (0.009 over the 0.5 rule; teacher-forced solo and
    batched rows are exactly equal) (section 10).
- **Not covered:** the E4B assistant, the image and audio towers (P4), and
  media prompts with per-layer inputs (refused).

## Llama 3.2 1B Instruct

- **Architecture:** `llama` (`spec/mappings/dense.*`, shared pre-norm dense
  decoder mapping for `qwen2`, `llama` and `mistral`. Served and verified here
  only from GGUF (this model) and, for `qwen2`, GGUF `FP16` and EXL3; the
  safetensors and EXL3 forms of `llama`, and every `mistral` source, are
  covered by synthetic-source normalization and admission tests only and are
  not a supported model; `embedding.token`, `norm.rms`,
  `attention.dense` with normal or NeoX RoPE and optional per-dimension
  `rope_freqs.weight`, `ffn.glu` (`silu`), and tied or untied `head.linear`).
  No new component or kernel was written: serves through `Llm` under
  `kDefaultServingRecipe` (`spec/mapping.h`: `prefill_rows = 4096`) and
  `kDensePolicies` (`max_decode_rows 16`, `vector_rows 16`,
  `product dense_pair`).
- **Checkpoints:** `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c`:
  - `Llama-3.2-1B-Instruct-Q8_0.gguf` (1,321,079,200 bytes, SHA-256
    `d6ac9be1a1da4cd9ffbe2de7efca4efe8fd8dcceacdc9bd1faabdcfe3dc49fb8`)
  - `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (807,694,464 bytes, SHA-256
    `6d5b20d1bb2fbbe0fb392bf2377d70194b457ef9544bb5a076251dbcd59fb1ff`)
- **Artifacts:** v1 `e2eec20839477a4b808710adb1994728a88002c0221ca816de8243a3f9e89626`
  (`llama32-1b-q8_0`) and `48b0b695ec200a48f3f58bd035c6cc279e0749d9c2f324fc2302ed85e2d92976`
  (`llama32-1b-q4_k_m`) by `llmp import`, pinned in `runtime/approvals.cc`
  (spec digest `cbf7950a9a03027877b4ff8fe5d60d0abb2ada79a3dd397b710a5b405ebc6357`).
- **Template:** `a1a2df5d…`, through the Jinja-subset interpreter (`<|eot_id|>`
  stop token `128009`).
- **Tokenizer:** byte-level BPE from the GGUF (128,256 tokens, `llama-bpe`
  pre-tokenizer).
- **Decoding:** greedy, plain; chat and literal completions and target
  likelihoods; joined decode waves up to 16 rows.
- **Verified (spark-b, GB10 `sm_121`, 2026-10-20 against `llama.cpp` v0.6.0 `d8123504`):**
  - **Quality (924-token corpus passage, 923 scored targets):**
    - `Q8_0`: `llmp` NLL `4.260130` (PPL `70.8192`) vs `llama.cpp` NLL `4.258337`
      (PPL `70.6923`), `|ΔNLL| = 0.00179` (`+0.18%` PPL). Greedy 128-token match:
      `128/128` on prompt 0, `128/128` on prompt 2, `5/128` on prompt 1.
    - `Q4_K_M`: `llmp` NLL `4.292454` (PPL `73.1458`) vs `llama.cpp` NLL `4.294595`
      (PPL `73.3026`), `|ΔNLL| = 0.00214` (`-0.21%` PPL). Greedy 128-token match:
      `42/128` on prompt 0, `127/128` on prompt 1, `8/128` on prompt 2.
  - **Speed (3,880-token uncached prompts, 128 generated tokens):**
    - `Q8_0`: C1 decode **150.0 tok/s** vs `llama.cpp` **144.6 tok/s** (**+3.8% faster**);
      C4 decode **448.2 tok/s** vs `llama.cpp` **413.7 tok/s** (**+8.3% faster**);
      C1 prefill **13,415 tok/s** (`0.289 s` over HTTP SSE) vs `llama.cpp` **16,865 tok/s**
      (`0.228 s` in-process `llama_decode`); C4 prefill **12,888 tok/s** (`1.204 s`,
      including D-105 slot checkpointing) vs `llama.cpp` **16,908 tok/s** (`0.910 s`);
      C1 cycle **1.138 s** vs **1.106 s**; C4 cycle **2.322 s** vs **2.138 s**.
    - `Q8_0` D-142 (`81b12a79` + `Q8BlockRowKernel`, 5 paired ABBA blocks vs `llama.cpp v1.0.0`, `track1-q8-qual3` on `spark-b`, [report](experiments/m35-perf-audit/track1-q8-post81b12a79.md)): **`QUALIFIED`** (`8/8 faster`, `greedy_ok=true`, `cache_n_violations=0`): `prefill_8k` **20,773.0 tok/s** (`1.0896×`), `decode_8k` **256.9 tok/s** (`2.1105×`), C1/C2/C4 decode **334.2/351.5/507.1 tok/s** (`2.3847×/1.4094×/1.2091×`), wall `2.2230×/1.3590×/1.1731×`.
    - `Q4_K_M`: C1 decode **212.7 tok/s** vs `llama.cpp` **198.4 tok/s** (**+7.2% faster**);
      C4 decode **589.9 tok/s** vs `llama.cpp` **518.1 tok/s** (**+13.9% faster**);
      C1 prefill **13,156 tok/s** (`0.295 s` over HTTP SSE) vs `llama.cpp` **16,295 tok/s**
      (`0.236 s`); C4 prefill **12,890 tok/s** (`1.204 s`) vs `llama.cpp` **16,286 tok/s**
      (`0.945 s`); C1 cycle **0.894 s** vs **0.877 s**; C4 cycle **2.034 s** vs **1.925 s**.
    - `Q4_K_M` D-142 (`24cc4c27`, 5 paired ABBA blocks vs `llama.cpp v1.0.0`, `track1-sgguf-swp3` on `spark-b`, [report](experiments/m35-perf-audit/track1-small-gguf-sweep.md)): **`NOT_QUALIFIED`** (`7/8 faster`, `0 slower`, `prefill_8k` **19,880.6 tok/s** `0.9975×` `[0.9697, 1.0262]` `unresolved`; `decode_8k` **347.9 tok/s** `2.0176×`, C1/C2/C4 decode **315.9/477.5/618.6 tok/s** `1.6607×/1.3883×/1.1338×`, wall `1.5860×/1.3195×/1.0969×`; `greedy_ok=true`, `cache_n_violations=0`).
  - **Serving controls (`dense_decoder_serving_gpu_test`):** two-slot prompt
    prefill, multi-row prompt scoring, joined decode waves, idle state spill,
    zero-step restore with bit-identical state image, and continuation pass.
    Since D3a (GGML v0.9.0) Q4_K_M's joined wave is no longer bit-equal to
    each owner's solo run (the generic dense mapping is not a row-invariant
    plan); it is gated on quality instead, within twice llama.cpp v0.9.0's
    own two-row/four-row spread on the GGUF, and passes (a fourth token
    parts at a 0.006 near tie; [D3a](experiments/m35-d3a-ggml-v090/README.md#the-re-gate-continuation-2026-11-07)).

## Phi-3.5-mini-instruct

- **Architecture:** `phi3` (`spec/mappings/dense.*`: fused QKV projection,
  LongRoPE with separate short and long factor tables and dynamic scaling factor,
  and fused gate-up SwiGLU).
- **Checkpoint:** `bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17`,
  `Phi-3.5-mini-instruct-Q8_0.gguf` (4,061,222,688 bytes).
- **Tokenizer:** Llama 2 32K SentencePiece from GGUF.
- **Status (served, F9a 2026-11-17; approved in `approvals.cc`):** artifact `7e707eef...8032e6`. Short (1,023 targets, context 4,096, short table) vs llama.cpp's five geometries: mean |dNLL| 0.0231-0.0250 (bound 0.033), hard 0, PPL change -0.43..-0.13%. Depth (9,215 targets, context 10,240, long table): 0.0299-0.0308 (bound 0.038), hard 0-1 (bound 1), PPL change -0.08..+0.01%. Speed vs llama.cpp v0.6.0 on the same GGUF (spark, 8K prefill, decode slope, C1/C2/C4; two arm orders, 3 repeats): prefill 2,910 tok/s vs 2,620-2,820 (1.06x; 64-row attention tiles, section 6 of the report), decode 29.7 vs 27.7 tok/s (1.07x), batch 49.9/87.3/137.4 vs 48.9/81.9/127.6 tok/s at C1/C2/C4 (1.02/1.07/1.08x); greedy rule held, C4 contamination clean. [Details](experiments/m35-f9a-phi35-commandr/README.md).

## Command-R 7B

- **Architecture:** `cohere2` / `command-r` (`spec/mappings/dense.*`: centered
  LayerNorm without bias, parallel attention + FFN block structure, output logit
  scale, and sliding-window RoPE with global NoPE layers).
- **Checkpoint:** `bartowski/c4ai-command-r7b-12-2024-GGUF@bfc7a934`,
  `c4ai-command-r7b-12-2024-Q8_0.gguf` (8,541,100,160 bytes).
- **Tokenizer:** Cohere2 BPE (256,000 vocab).
- **Status (served, F9a 2026-11-17; approved in `approvals.cc`):** artifact `901e8734...71454a` (v1 `05a9ea5c…`). Short (1,023 targets) vs llama.cpp's five geometries: mean |dNLL| 0.0159-0.0174 (bound 0.021), hard 0. Depth (8,190 targets, past the 4,096 window): 0.0161-0.0165 (bound 0.021), hard 0. Speed vs llama.cpp v0.6.0 on the same GGUF (7,168-deep prefill, decode slope, C1/C2/C4): prefill 3,370 vs 2,420 tok/s (1.39x), decode 22.56 vs 23.3-23.5 tok/s (0.96-0.97x, above D-085's 0.909), batch 26.4/49.7/92.2 vs 24.8/45.3/81.8 tok/s (1.06/1.10/1.13x); greedy rule held, C4 contamination clean. [Details](experiments/m35-f9a-phi35-commandr/README.md). Post-`81b12a79` D-142 (`track1-q8-qual3` on `spark-b`, 5 paired ABBA blocks vs `llama.cpp v1.0.0`, [report](experiments/m35-perf-audit/track1-q8-post81b12a79.md)): `NOT_QUALIFIED` (`7/8 faster`, `0 slower`, `decode_7936` `1.0055×` `[0.9987, 1.0122]` `unresolved`; `greedy_ok=true`, `cache_n_violations=0`). Follow-up `n=9` D-142 (`24cc4c27`, `track1-sgguf-swp3` on `spark-b`, [report](experiments/m35-perf-audit/track1-small-gguf-sweep.md)): `NOT_QUALIFIED` (`7/8 faster`, `0 slower`, `decode_7936` `1.0029×` `[0.9947, 1.0113]` `unresolved`; `prefill_7936` `1.3471×`, C1/C2/C4 decode `1.0248×/1.0357×/1.0464×`, wall `1.0368×/1.0526×/1.0706×`; `greedy_ok=true`, `cache_n_violations=0`). Post-`15b34eb1` `n=9` D-142 (`d947a6cf`, `track1-small-near-qual1` on `spark`, [report](experiments/m35-perf-audit/track1-small-near-qualify.md)): **`QUALIFIED`** (`8/8 faster`, `0 slower`, `0 unresolved`; `prefill_7936` `1.3509×`, `decode_7936` `1.0372×` `[1.0308, 1.0437]`, C1/C2/C4 decode `1.0428×/1.0399×/1.0534×`, wall `1.0536×/1.0532×/1.0733×`; `greedy_ok=true`, `cache_n_violations=0`).

## Bonsai-27B and Ternary-Bonsai-27B

- **Architecture:** `qwen35` (`spec/mappings/qwen35.*`: hybrid linear attention
  and full attention with `full_attention_interval: 4` (`"lllf"` schedule),
  `rope.dimension_sections` over 64 dims, and `blk.{layer}.post_attention_norm.weight`).
- **Checkpoints:**
  - `prism-ml/Bonsai-27B-gguf@f10afb35`, `Bonsai-27B-Q1_0.gguf` (1-bit `Q1_0`,
    128 values per 18-byte block) and drafter `Bonsai-27B-dspark-Q4_1.gguf` (`dspark`).
  - `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34`, `Ternary-Bonsai-27B-Q2_0.gguf` (the file's type-42 tensors hold PQ2_0 blocks, not ggml's Q2_0 layout, and the importer reads them as `kPq2_0`; no archived file holds a real ggml Q2_0 tensor) and `Ternary-Bonsai-27B-PQ2_0.gguf` (type 142 `kPq2_0`, unrotated, no `prism.hadamard.*` metadata)
    (2-bit `kPq2_0`, 128 values per 34-byte block: 2 bytes leading FP16 scale + 32 bytes
    sequential 2-bit codes `(q - 1) * d`) and drafter `Ternary-Bonsai-27B-dspark-Q4_1.gguf` (`dspark`).
- **Status (Served, `APPR-F9b-BONSAI`, 2026-11-23; `bonsai-27b-q1_0` and `ternary-bonsai-27b-pq2_0` approved in `approvals.cc`):**
  - `Bonsai-27B-Q1_0` (artifact `230937be…a5b0`): passes all 10 Q-gate comparisons against PrismML's `llama.cpp` fork (`prism-b12128-d7b2896`, `llmp-prism-cuda-reference:20261122`): short (1,023 targets) mean `|dNLL|` 0.01321–0.01379 (bound 0.021), hard 0; depth (9,215 targets) mean `|dNLL|` 0.01528–0.01562 (bound 0.024), hard 0–2 (bound 3); 4-slot C4 contamination 0.0 diff; greedy rule held at C1/C2/C4. In D-142 ABBA × 4 (`track2-q1-abba4`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/track2-bonsai-q1-decode-qualify.md)): **`QUALIFIED`** — 8/8 `faster` (`8K_prefill` `1.0685×` `[1.0574, 1.0797]`, `8K_decode` `1.0339×` `[1.0180, 1.0500]`, `1K_C1_decode/wall` `1.0519×`/`1.0516×`, `1K_C2_decode/wall` `1.0345×`/`1.0578×`, `1K_C4_decode/wall` `1.1668×`/`1.1532×`); prior Track 1 baseline in [track1-bonsai-post4cfcd6aa](experiments/m35-perf-audit/track1-bonsai-post4cfcd6aa.md) and D-085 baseline in [F9b-SPEED report](experiments/m35-f9b-speed/README.md).
  - `Ternary-Bonsai-27B-PQ2_0` (artifact `3fc02885…e63f`, approved) and `Ternary-Bonsai-27B-Q2_0` (artifact `37f1a896…0e67`, byte-identical shard & spec): pass all 10 Q-gate comparisons against PrismML's `llama.cpp` fork: short mean `|dNLL|` 0.01348–0.01486 (bound 0.022), hard 0; depth mean `|dNLL|` 0.01534–0.01626 (bound 0.024), hard 0; 4-slot C4 contamination 0.0 diff; greedy rule held at C1/C2/C4. In D-142 ABBA × 3 (`3774e76d`, `d142-bonsai-abba-2`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/track1-bonsai-post4cfcd6aa.md)): `8K_prefill` `1.0173×` & `1K_C2_decode` `1.0382×` `faster`, `8K_decode` `0.9495×` & `1K_C1_decode/wall` `0.9431×`/`0.9446×` `slower`, `1K_C2_wall` `0.9965×` & `1K_C4_decode/wall` `1.0460×`/`1.0131×` `unresolved`; prior D-085 baseline in [F9b-SPEED report](experiments/m35-f9b-speed/README.md).
  - `qwen35` DSpark Q4_1 drafter composition remains open ([F9b report](experiments/m35-f9b/README.md); prior import qualification [report](experiments/m35-legacy-and-bonsai-qualification/README.md)).
- **Refused Rotated Variants:** Rotated Hadamard Bonsai-2 checkpoints carrying `prism.hadamard.*`
  metadata (`Ternary-Bonsai-2-27B-PQ2_0.gguf`, `Ternary-Bonsai-2-27B-PTQ1_0.gguf`) require
  PrismML's specialized Hadamard transform and produce silent garbage when loaded as unrotated
  weights; they are explicitly refused with `Rule::kUnsupported` ("rotated Hadamard Bonsai weights
  are unsupported").

## M2 fixtures (served on the shared engine)

Small dense models from the backend proof, now served through `rt::Server`
(`Llm`) under `kDefaultServingRecipe` (`spec/mapping.h`,
`dense_decoder_serving_gpu_test`). All three
use shared components, planning and operation dispatch on fixed teacher IDs.
FP16 has original-model scoring and checkpoint/spill/repeated-execution controls
([FP16 evidence](experiments/m36-qwen2/README.md)); both EXL3 fixtures execute G
and O profiles with original-model scoring, checkpoint/spill, kept-file adoption
into a fresh owner and weight backing reload
([EXL3 evidence](experiments/m36-exl3-selected/README.md)). Fresh-owner adoption is in one
process, and backing reload preserves virtual addresses. The backend-proof comparisons
in the table below describe the historical implementations.

| | Qwen2.5-0.5B-Instruct FP16 | Qwen2.5-0.5B-Instruct EXL3 4.0 / 4.5 bpw |
| --- | --- | --- |
| Architecture | `qwen2` (`spec/mappings/dense.*`), GGML FP16 | `qwen2` with EXL3 linears (same mapping) |
| Checkpoint | `Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db` `qwen2.5-0.5b-instruct-fp16.gguf` ([pins](experiments/first-slice/pins.json)) | `blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334d` and `-4.5bpw@030d3a41` ([pins](experiments/exl3-reference/pins.json)) |
| Artifact | v0 `b93cdc32…`; v1 `864ec30c…` | v0 `6e96e499…` / `00d77caf…` ([artifact-layout](experiments/artifact-layout/README.md)); v1 `e931b03c…` / `d772b542…` ([sampling refresh](experiments/m35-generic-import/exl3-sampling-refresh.md)) |
| v0 against v1 | bit-identical ([v1 equivalence](experiments/m36-numerical-audit/v1-equivalence.md)) | bit-identical (same) |
| Template | `d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4`, the GGUF's `tokenizer.chat_template` ([first-slice](first-slice.md)), through the interpreter | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`, `tokenizer_config.json`'s `chat_template`, both rates ([runtime.json](experiments/exl3-reference/runtime.json)), through the interpreter |
| Tokenizer | the GGUF's Qwen2 BPE | `tokenizer.json` |
| Decoding | greedy, plain; chat and literal completions and target likelihoods (`Llm`) | greedy, plain; chat and literal completions and target likelihoods (`Llm`) |
| Context | the GGUF declares 8,192 | the config declares 32,768 |
| Verified | since G1c (F32 products in F32), against transformers' exact FP32 forward of the same GGUF: mean absolute ΔNLL 0.0085–0.0154 against the frozen FP16 bridge's 0.0087–0.0185 on the control and heldout rows, within the bridge's own fused/unfused spread ([G1c](experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)); before G1c bit-identical to the FP16 bridge (llama.cpp's GGML rebuilt with llmpalooza's SDK) on all four arms, resident and paged, evicted, restored and relocated ([P2](experiments/backend-proof-p2/README.md), [aggregate](experiments/backend-proof/README.md)); served through `rt::Server` (`dense_decoder_serving_gpu_test`: multi-row prompt scoring, greedy decode, idle state spill, zero-step restore, bit-identical state image and continuation) | every linear byte-equal to ExLlamaV3 `6b84a21b` at a forced plan; end to end within Tier C's bounds; paged and restored bit-identical ([P3](experiments/backend-proof-p3/README.md)); served through `rt::Server` (`dense_decoder_serving_gpu_test`: multi-row prompt scoring, greedy decode, idle state spill, zero-step restore, bit-identical state image and continuation) |
| Known divergences | the GGUF's template differs from the base checkpoint's, and its context from the base's 32,768 | ExLlamaV3's autotuner is part of its numerical plan; the oracle runs a frozen tuning cache ([P0](experiments/backend-proof-p0/README.md)) |

**Concurrent batching (U7e, 2026-10-30):** all three formats use the shared
dense policy and qualify up to four owners within the existing 8,192-token
approval. C1/C2/C4 controls check distinct ragged histories, solo greedy agreement,
actual joined execution, spill/restore and continuation. A held-out 802-target
likelihood pair per format passes the declared numerical bounds; refreshed EXL3
lifecycle pins retain exact same-plan state/continuation checks. This is bounded
short-context evidence, not full-context quality qualification.

The [same-format C1/C2/C4 screen](experiments/m35-u7e-qwen2/README.md) measures
real production batching and preserves C1 decode speed against the current
single-owner baseline. Competitive end-to-end performance remains open: FP16
C2/C4 wall throughput is 15.0%/22.7% below llama.cpp on the short workload;
EXL3's resident-ID ExLlamaV3 comparator is substantially faster, with the
HTTP/tokenization boundary difference and explicit no-prefix-reuse reference
policy recorded. No broad speed parity claim follows from the batching gain.

**ExLlamaV3 v1.6.6 (D2, 2026-11-07):** both EXL3 fixtures (MCG, 4.0 and
4.5 bpw) re-gated on the v1.6.6 kernels: products of 17 to 144 rows now take
the 32/48/64-row tiles. Held-out likelihood at 128-row chunks against
ExLlamaV3 v1.6.6's own scores is within the registered bound (paired mean
|Δ| 0.0046/0.0048 against the previous build's 0.0042/0.0042). The 3inst,
mul1 and half-bit mul1 codebooks have kernel-level F64 evidence only
(exl3_trellis_test), no model-level gate. C1/C2/C4 against the previous
build: no cell fails, five are not proven within 1% (means −0.9% to +1.2%);
the v1.6.6 reference is still 2.5× to 5.5× faster in wall throughput at its
own boundary ([D2](experiments/m35-d2-exllamav3/README.md)).

**D-142 ABBA qualification (`src/runtime/approvals.cc`):**
- `qwen2.5-0.5b-instruct-fp16`: **`kQualified`** post-Track 2-Small-Prefill (`track1-qkg-abba` on `spark-b`, `n=9` ABBA vs `llama.cpp v1.0.0`, `greedy_ok=true`, `cache_n_violations=0`, [report](experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md)): `8/8 faster` (`prefill_7936 1.0595×`, `decode_7936 2.8294×`, C1/C2/C4 dec `1.9334×/1.5232×/1.2040×`, wall `1.8548×/1.4711×/1.1795×`).
- `qwen2.5-0.5b-instruct-exl3-4.5bpw`: **`kQualified`** post-Track 2AG (`t1-q25-exl3-c36d65ef` @ `c36d65ef` on `spark`, `n=4` interleaved ABBA vs ExLlamaV3 `v1.6.6`, `--equiv-bound 0.01`, `greedy_ok=true`, [report](experiments/m35-perf-audit/track2ag-qwen25-05b-exl3-45-qualify.md)): `8 faster`, `1 parity`, `0 slower` (`8k_c1_prefill 1.0422×`, `8k_c1_decode 1.1615×`, `1k_c1/c2/c4_decode 1.2967×/1.1047×/1.0057×` [1sLB `0.9959×` `parity`], walls `1.0354–1.2242×`).
- `qwen2.5-0.5b-instruct-exl3-4.0bpw`: **`kQualified`** in M3.7 W6 (`@ 5d7df2d1`, `n=3` interleaved ABBA vs ExLlamaV3 `v1.6.6`, `--equiv-bound 0.01`, `greedy_ok=true`, [report](experiments/m37-roofline/qwen25-05b-exl3-abba-qualify.md)): `7 faster`, `1 parity`, `1 non-blocking unresolved` wall cross-check, `0 failing` (`8k_c1_prefill 1.0848×`, `8k_c1_decode 1.1223×`, `1k_c1/c2/c4_decode 1.3037×/1.1162×/1.0262×` [1sLB `0.9933×` `parity`], `8k_c1`/`1k_c1`/`1k_c2` walls `1.1100×`/`1.2280×`/`1.0688×`, `1k_c4_wall 0.9743×` `[0.9257, 1.0254]` non-blocking `unresolved`).

## Qwen3.8 Flash Next MLX 4-bit and Selected Q4_1 MTP Drafter

- **Architecture:** `qwen38` (`spec/mappings/qwen38.*`: G3 hybrid architecture with
  hybrid cross-attention, gated delta net linear recurrence, and SwiGLU MoE).
- **Checkpoints:**
  - Target: `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` (v1 artifact ID
    `a1cfd64e148e3c0b3a29e50f47ee47eeeaf086759f54f94b362d3b98ad3ef08b`, SelfArt's
    re-import that keeps the tokenizer, template and processor configs; its
    payload is byte-identical to the earlier `9d322a6d…`).
  - Drafter: Optional 47,172-ID `Q4_1` selected MTP drafter artifact
    `6d3985eea2efb9436169ccb6eb206fb2905e39cb138aaf3998b012a872ba3b52`.
- **Target Verification (`spark-b`, GB10 `sm_121a`):**
  - Admitted and verified against TensorFold MLX 4-bit (`ed78d6fc`)
    ([quality report](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md)).
  - After correcting the double-folded `norm.plus_one` RMSNorm weights (`--mode mlx_norm_fix`),
    native achieves **100% (32/32) Teacher32 argmax agreement** with TensorFold MLX 4-bit
    at both `chunk = 512` (mean NLL 0.8286 vs 0.7995) and `chunk = 16` (mean NLL 0.7866 vs 0.7995),
    matching TensorFold MLX 4-bit's frontier argmax token (`93788`, margin 2.3237 vs 2.3125).
- **Drafter Verification (`spark-b`, GB10 `sm_121a`):**
  - Evaluated across C1, C2, and C4 cohorts on the shared component engine
    ([remeasurement report](experiments/m35-qwen38-selected-draft-head-remeasure/README.md)).
  - Saves 166.0 MB (68.75%) of draft-head weight memory (75.5 MB vs 241.5 MB).
  - In realistic long-prompt speculative serving, Q4_1 is faster than BF16 across all cohorts:
    C1 generation −1.17%, C2 generation −0.78%, C4 generation −1.47%. Total C1 generation
    time (1.7932 s) matches the TensorFold C1 reference (1.7912 s) to within +0.11% (+1.97 ms).
    Tokens and state hashes are bit-exact between BF16 and Q4_1.

## Qwen3.8-27B GGUF Q4_K_M

- **Architecture:** `qwen35` (`spec/mappings/qwen35.*`), dense hybrid: 48
  `attention.gdn` layers (SiLU output gate) and 16 gated `attention.dense`
  layers (`lllf`, also read from the GGUF's `attention.recurrent_layers`
  and checked against `full_attention_interval`), `ffn.glu` every layer,
  untied Q6_K head. No component or kernel was written for it.
- **Image rows (M-RoPE; slice P3b-1a, landed 4251451f):** its full-attention
  layers carry `rope_sections` [11, 11, 10, 0] from this slice's qwen35
  mapping (the published artifact, re-imported in this slice), so injected image rows are placed by their grid and later rows by
  the shifted positions. With llama.cpp mtmd's own encoder rows for two
  images (the BF16 mmproj, `qwen3vl_merger`), the 47 teacher-forced rows
  after them are within bounds from mtmd's own spread, alone and joined,
  at default and 64-row prompt chunks
  ([report](experiments/m35-p3b1-mrope/README.md)). Its tower
  (P3b-1b, landed 3e539765): the BF16 mmproj imported by the clip mapping
  (`qwen38-vision`, `b397dd9e…`, approval `qwen3.8-27b-vision-bf16`); a
  model entry with `encoder =` takes images on the chat routes, without a
  drafter, up to 2,304 cells an image. The tower's rows are within twice
  mtmd's encoder spread; the chat route's teacher-forced scores pass every
  bound with the top-32 statistic floored at −20 nats (amended after the
  first result: disclosed), so image serving is qualified on Q4_K_M with
  the BF16 mmproj (the Q8_0 mmproj is not gated)
  ([report](experiments/m35-p3b1-tower/README.md)).
- **Checkpoint:** `ggml-org/Qwen3.8-27B-GGUF@71bc7b62`, `Qwen3.8-27B-Q4_K_M.gguf`
  (18,973,870,528 bytes, SHA-256 `c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747`).
- **Artifact:** v1 `d8810caf0a9bdb2156cae2a94b20842545c1099098b8a1e978225ea400cba29c` (first `9bdf990c…`; re-imported in slice P3b-1a, its spec gaining `rope_sections`)
  (`qwen38-27b-q4_k_m`) by `llmp import`, pinned in `runtime/approvals.cc`
  (`qwen3.8-27b-q4_k_m`: context 262,144, 12 slots).
- **Tokenizer:** byte-level BPE from the GGUF (248,320 tokens, `qwen35`
  pre-tokenizer); llama.cpp's tokenization of the corpus begins with the same
  ID (6164) as the HF tokenizer's in the MLX screen.
- **Template:** the GGUF's `tokenizer.chat_template`, SHA-256 `c3cf9e34…`,
  byte-identical to Qwen3.8 Flash Next's. It is rendered by the native
  `qwen3.8-flash-next` renderer, chosen by that hash; `Qwen38DenseGgufModelsTest`
  checks the hash and the choice. On the 18 non-error cases of the Qwen3.8
  fixture (tools and thinking among them), llama-server's `/apply-template`
  equals transformers' text on 14. The 4 that differ are llama.cpp's own
  behavior: it drops the trailing end-of-turn of a final assistant message
  (2 cases), it trims only ASCII whitespace (1), and its tokenizer differs on
  un-normalized text (1). The native renderer equals transformers on all
  cases (`chat_test`). The runtime's GGUF tokenizer gives transformers' IDs
  on 17 of 18; the exception is a non-NFC input, which the GGUF tokenizer
  does not normalize ([report](experiments/m35-qwen38-27b/README.md#7-chat-template)).
- **Decoding:** greedy; literal completions and target likelihoods;
  batched decode across up to 12 requests; prompt chunks of concurrent requests join, at
  most 2,048 rows a joined step (slice J1c,
  [report](experiments/m35-j1c-qwen35-joined-adopt/README.md): waves of 8 × 64-ID
  prompts reach first token in 0.57 of the alone time, 1,024-ID waves within 3%, chat
  decode unchanged); speculative with its
  [MTP drafter](#qwen38-27b-mtp-drafter-q4_0) when the configuration names
  it (slice P2a), or with its [DFlash2 drafter](#drafter-pipeline-families)
  (slice P2b, seven drafts a block by default), which the D-gate adopted as
  the pair's default drafter within its approved envelope (262,144 context,
  twelve slots: quality against llama.cpp passes to 192K, and at 262K against
  its F32-K/V non-flash-attention truth).
- **Verified (spark-b, 2026-11-03, against llama.cpp v0.6.0 `d8123504`,
  [report](experiments/m35-qwen38-27b/README.md)):** teacher-forced
  full-vocabulary scores with R0's `logits.py` at 1K and 8K (all 9,215
  targets): PPL −0.38% and +0.05%, mean |ΔNLL| 0.032 and 0.042; **at 8K two
  greedy mismatches are hard under the two-way 0.5-nat near-tie rule, failing
  its pre-registered bound of 0** (short: none). An earlier first pass with
  the slice's own helper failed depth's mean |ΔNLL| (0.0506 over the last
  1,024 targets, bound 0.05). Prefill +14.6% / +13.1% and decode +2.6% / +0.4% against llama.cpp
  at 8K / 32K; aggregate decode C1–C12 +4% to +42% against llama-server
  batched, every request equal to solo or parted at a near-tie; A→B→A with
  Gemma 3 4B exact on return (12/12 rows); 262,080 prompt tokens plus 16
  generated in 551 s on one Spark (llama.cpp did not finish that prompt
  within a 600 s job). Peak memory at 32K 23.4 GiB in shared mode against
  llama.cpp's 22.1 GiB (dedicated mode's pool fills headroom by design). The
  two hard mismatches sit inside both engines' own variance across batch and
  chunk geometries (no defect found).
- **Status:** served (component engine). The Q-gate's correctness step
  failed its v1 depth bound (2 hard mismatches, bound 0; within both
  engines' own variance) and passes the v2 bounds derived from the
  reference's self-variance (closing run `f1-final`). The EXL3, FP8 and MLX forms of
  this model were gated in slice F17
  ([report](experiments/m35-f17-qwen35/README.md)): EXL3 4.0/3.0 (`c2c5ed94…`, `611e9e54…`),
  FP8 (`ecc27125…`) and NVFP4 (`e9664050…`) pass quality against ExLlamaV3 / vLLM; the MLX
  4-bit (`8fe905b0…`) fails its truth re-gate narrowly; every one missed D-085 at C4 and all
  but EXL3 at 8K prefill, so none is approved (open in plan.md, F10a/F11c). Slice Q35-C6's
  same-day C4 gate on main `14845ebd` (2026-11-18,
  [report](experiments/m35-q35c6/README.md)): FP8 0.918 of vLLM (meets the C4 line), NVFP4
  0.820, EXL3 4.0 0.901 of ExLlamaV3. Slice FP8P (2026-11-18,
  [report](experiments/m35-fp8p/README.md)): the FP8 form re-imports with `fp8_inputs`
  (re-imported untagged under the same ID `d79f7cff…`, one copy; content `440d1d7b…` since NORMW-Q27 (2026-11-20): its 48 `ssm_norm` and 48 `ssm_dt.bias` widen to F32 at import, logits byte-identical, 8K prefill and C1/C2/C4 0.995-1.003x, [report](experiments/m35-normw-q27/README.md); the owner made the declared W8A8 the default 2026-11-18, and
  `fp8_activation_encoding = "bf16"` keeps W8A16) and prefills on the W8A8 FP8 GEMM: 8K prefill 1,494 tok/s,
  0.682 of vLLM (was 0.14), C4 0.920; quality passes F17's vLLM bounds. Not approved: prefill
  misses D-085. Slice F10a/F11c (2026-11-21, [report](experiments/m35-f10a/README.md)) re-gated all five forms against
  pre-registered truth-spread bounds and 3-round same-day speed on main `f5849342`; none is approved: EXL3 4.0 and 3.0 pass
  every speed cell (8K prefill 1.10x/1.32x ExLlamaV3, C4 0.919/0.909) and miss only the PPL change at 512-row chunks (+0.0015
  to +0.013 points over the bound); FP8 misses 8K prefill (0.883 of vLLM); NVFP4 misses PPL at 512-row chunks, 8K prefill (0.599)
  and C4 (0.876); MLX misses hard rows and PPL against TensorFold's own distance and every speed cell.
  **EXL3 4.0 and 3.0 bpw approved (slice REGATE-2, 2026-11-21, [report](experiments/m35-regate2/README.md), main `f189cab3`):** the
  re-gate on 20 fresh documents (`<|endoftext|>` + 1,023 corpus IDs, 20,460 rows, disjoint from F17/F10a's; bounds with the
  truth's eager-against-sdpa spread added to the hard-row and PPL bounds, written before any dump) passes every statistic at
  512-, 64- and 1-row chunks: 4.0 0.1570-0.1572 / 323-326 / +2.46..+2.51% against 0.160 / 350 / 2.8983% (ExLlamaV3
  0.1568-0.1581 / 323-336 / +2.37..+2.53%), 3.0 0.3071 / 1,811-1,818 / +2.93..+2.95% against 0.308 / 1,830 / 3.397% (ExLlamaV3
  0.3064-0.3067 / 1,815-1,822 / +3.03..+3.11%). With F10a's speed (8K prefill 1.10x/1.32x, C1/C2/C4 0.919-1.105x, 3.0 C4 0.9093)
  they are approved in `runtime/approvals.cc` as `qwen3.8-27b-exl3-4.0bpw` (artifact `132ed6a0...`) and `-3.0bpw` (`1eb70d53...`),
  envelope 8,192 context and four owners. Re-timed in **F10a-SPEED** (2026-11-23, `main` `7e98acf0`, `spark`, exclusive `--gpu` job
  `f10a-sp-probe`, ticket 3891) against ExLlamaV3 v1.6.6: both now pass every D-085 cell with clear C4 headroom and `greedy_ok: true`
  at C1/C2/C4 (`4.0 bpw`: 8K prefill `1,148.47/988.17 = 1.162x`, 8K decode `15.01/15.66 = 0.958x`, C1/C2/C4 `0.967x`/`0.973x`/`0.953x`;
  `3.0 bpw`: 8K prefill `1,137.02/836.34 = 1.360x`, 8K decode `18.62/17.32 = 1.075x`, C1/C2/C4 `1.084x`/`1.045x`/`0.928x`). D-142 interleaved ABBA on `spark-b` (`track2-exl3-c4-abba2`, `n=4` blocks, `greedy_ok=true` on all blocks, [report](experiments/m35-perf-audit/track2-exl3-c4-decode-qualify.md)) against ExLlamaV3 v1.6.6 after fused decode `GdnGateProductsVecKernel`, D=256 GQA=6 Split-K FA, and GB10 `mul1` decode tuning: `4.0 bpw` `NOT_QUALIFIED` (`7/9 faster`, `1k_c1_decode` flipped `unresolved -> faster` `1.0030×`, `1k_c2_decode` `1.0073×`, `8k_c1_decode` `0.9902×` & `1k_c4_decode` `0.9640×` `slower`, all wall cells `1.033–1.305×`); `3.0 bpw` `NOT_QUALIFIED` (`8/9 faster`: 8K pf `1.1907×`, 8K dec `1.1188×`, C1/C2 `1.1413×`/`1.0924×`, all wall cells `1.155–1.514×`; `1k_c4_decode` `0.9473×` `slower`, blocked by `+3.50 ms/step` F32 vs FP16 GDN recurrent state DRAM bandwidth while EXL3 GEMM is `2.25 ms/step` faster than ExLlamaV3). Post-`70084ce6` (`Track2A-GDN-Q16_0`) D-142 interleaved ABBA on `spark-b` (`t2a-qwen38-exl3-abba`, `n=4`, `greedy_ok=true`, `--equiv-bound 0.01`, [report](experiments/m35-perf-audit/track2a-qwen38-exl3-q16-qualify.md)): **`4.0 bpw` `QUALIFIED`** (`7/9 faster` `1.0160–1.1908×`, `8k_c1_decode` `0.9989×` `parity`, `1k_c4_decode` `0.9971×` `parity`, `0 slower`). Post-`937a0e15` (`Track2I` coalesced `GdnBlockQ16_0` SMEM staging) D-142 interleaved ABBA on `spark-b` (`t1-exl30-937a0e15`, `n=4`, `greedy_ok=true`, `--equiv-bound 0.01`, [report](experiments/m35-perf-audit/track2ij-qwen38-fp8-exl30-qualify.md)): **`3.0 bpw` `QUALIFIED`** (`8/9 faster` `1.1228–1.1962×`, `1k_c4_decode` `0.9958×` `[0.9901, 1.0015]` `parity`, `0 slower`). **FP8 approved & D-142 qualified (NV4-REGATE + FP8-PREFILL + Track 2I/2J, 2026-11-27,
  [NV4-REGATE](experiments/m35-nv4regate/README.md), [FP8-PREFILL](experiments/m35-fp8pf2/README.md), [Track 2I/2J qualify](experiments/m35-perf-audit/track2ij-qwen38-fp8-exl30-qualify.md)):**
  `Qwen/Qwen3.8-27B-FP8@017b9c7a` (`d79f7cff...`, content `440d1d7b...`) passes the 20-document multi-geometry
  quality gate against transformers BF16 sdpa and vLLM v0.33.0 (mean |dNLL| 0.1163 against 0.1617, hard rows
  172.7 against 209, |PPL %| 0.295 against 1.933) and is approved in `runtime/approvals.cc` as `qwen3.8-27b-fp8`,
  envelope 8,192 context and four owners. Post-`937a0e15` (Track 2I coalesced `GdnBlockQ16_0` + Track 2J FP8 prefill)
  D-142 dual ABBA vs `vLLM v0.33.0` (`spark-b`, `t1-fp8-exl30-937a0e15`, `n=4` blocks, `--equiv-bound 0.01`, `greedy_ok=true`,
  `cache_n_violations=0`, [report](experiments/m35-perf-audit/track2ij-qwen38-fp8-exl30-qualify.md)): **`QUALIFIED` (`8/8 faster`, `0 slower`)** — `prefill_8k` `1.0060×`, `decode_8k` `1.0696×`, `c1/c2/c4_decode` `1.0706×`/`1.0277×`/`1.0196×`, `c1/c2/c4_wall` `1.0695×`/`1.0230×`/`1.0114×`. **NVFP4 approved (NV4-REGATE +
  Q27-NV4-BF16, 2026-11-22, [NV4-REGATE](experiments/m35-nv4regate/README.md),
  [Q27-NV4-BF16](experiments/m35-q27-nv4-bf16/README.md)):** `nvidia/Qwen3.8-27B-NVFP4@482ca0f3` (`16271518...`, content
  `2fb02f64...`) passes the 20-document multi-geometry quality gate against transformers BF16 sdpa and vLLM v0.33.0
  (mean |dNLL| 0.2656 against 0.3307, hard rows 1,434.5 against 1,729, |PPL %| 2.605 against 4.309), passes the short
  (1,023 targets: PPL −0.147% vs vLLM, mean |dNLL| 0.1697 ≤ 0.200, hard 31 ≤ 84) and depth (9,215 targets: PPL −0.135%
  vs vLLM, mean |dNLL| 0.1927 ≤ 0.253, hard 429 ≤ 1,194) gates against vLLM v0.33.0, and passes every D-085 speed cell
  against vLLM v0.33.0 (8K prefill 3,078.40 tok/s / 0.965x, C1 11.92 tok/s / 0.976x, C2 22.80 tok/s / 0.969x, C4 41.28
  tok/s / 0.920x, `greedy_ok: true`); approved in `runtime/approvals.cc` as `qwen3.8-27b-nvfp4`, envelope 8,192 context
  and four owners. Re-timed in **F11c-SPEED** (2026-11-23, `main` `2605504b`, `spark`, exclusive `--gpu` job
  `f11c-sp-probe`, ticket 3909) against vLLM v0.33.0: all 5 D-085 cells pass with wide headroom and `greedy_ok: true` at
  C1/C2/C4 (8K prefill `3,069.51/3,125.26 = 0.982x`, 8K decode `12.07/12.14 = 0.995x`, C1/C2/C4
  `1.002x`/`0.981x`/`0.940x`). Post-`67c38871` (Tracks 2BZ + 2CL + 2CT) D-142 swap ABBA vs `vLLM v0.33.0` (`spark-b`, `67c38871-q38nv-abba4`, `n=4` blocks, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`): **`QUALIFIED` (`6 faster`, `2 parity`, `0 slower`, `0 unresolved`)** — `prefill_8k` `1.1527×` (`3198.76` vs `2775.96`), `decode_8k` `1.0095×`, `c1/c2/c4_decode` `1.0098×`/`1.0285×`/`1.0103×`, `c1/c2/c4_wall` `1.0055×`/`1.0190×`/`1.0019×`. MLX stays open as above.

## Ornith 1.5 35B-A3B

- **Architecture:** `qwen35moe` (`Qwen35MoeGgufMapping`, `spec/mappings/qwen35.cc`): 30 `attention.gdn` and 10 gated `attention.dense` layers (`lllf`) over `ffn.moe` (256 experts, 8 used, gated shared expert); the GGUF's trailing MTP block is not imported.
- **Checkpoints:** `ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612` Q4_K_M (artifact `e3a2c507559de5cc90e276d98b85f4a70545e6f8efe0cfcd0e61a6d0884b074e`, first `4eb3be32…`, re-imported in slice P3b-1a for `rope_sections`; `approvals.cc` `ornith-1.5-35b-a3b-q4_k_m`: context 262,144, 12 slots); `ornith-ai/Ornith-1.5-35B-A3B@10fbf86f` BF16 (`8f60f8fc…`); `-NVFP4@94e431d9` ModelOpt mixed FP8/NVFP4 (artifact `e50b5176…`, re-imported 2026-11-20 in slice NV4P-ORN with W8A8 declared and F32 norm scales; the earlier `24c01b82…` is gone). The last two are imported and gated but not approved.
- **Template:** the GGUF's `tokenizer.chat_template` `f55f5293…` (not the checkpoint's `182e77dd…`), rendered by the Jinja interpreter; equals transformers' on 17 fixture cases.
- **Verified (spark, 2026-11-04, [report](experiments/m35-ornith-35b/README.md)):** Q4_K_M against llama.cpp v0.6.0: scores within bounds derived from the reference's geometry variance (10 of 10), prefill +96%/+89% and decode +6%/+8% at 8K/32K, C1-C12 aggregate +3% to +12%, swap with Gemma 3 4B 12/12 exact, 262,080-token prompt in 147.5 s with output equal to llama.cpp's, memory 1.06x in shared mode. **Greedy rule not met** at one C12 request. BF16 against transformers: short gate passes; NVFP4 against the BF16 truth (F2q, README section 10): short gate **passes** (PPL +2.78%, mean 0.311, 90 hard within 151 / 0.529 / 4.77%, bounds from vLLM NVFP4's own distance to the truth plus its self-variance); the earlier agreement gate against vLLM fails by 5-20 hard mismatches because vLLM applies the checkpoint's W8A8 FP8 activations (native W8A16). Depth set not run. **NV4P-ORN re-import (spark-b, 2026-11-20, [report](experiments/m35-nv4p-orn/README.md)):** the NVFP4 now runs the FP8 projections W8A8 as the checkpoint declares; against the BF16 truth it passes the F2q bounds again (PPL +3.26%, mean 0.330, 98 hard; the same checkpoint at W8A16 on the same prompts +1.65%, 0.301, 81, so W8A8 sits at vLLM's own distance to the truth, 99 hard / 3.45%); 8K prefill 7,019 tok/s, 1.39x the W8A16 import and 1.07x slower than vLLM (7,507 measured the same day, inside D-085's 1.10 band; it was 1.61x slower); decode at 8K 77.7 against vLLM's 75.3, and the C1/C2/C4 cells, 0.89x/0.84x/0.72x of vLLM's then, are 1.05x/1.04x/0.94x since ORN-DEC (spark, 2026-11-20: 81.7/122.1/167.4 against 77.8/116.9/178.6 tok/s; a 12-slot server had lost its owner-scoped numerical grants, [report](experiments/m35-orn-dec/README.md)). The BF16 checkpoint's recorded 36% prefill gap to vLLM (F2 README section 9) was not re-measured. Against vLLM's NVFP4 dumps regenerated for this slice the new import has 71/79/84 hard mismatches (bound 65; old W8A16 57/76/71): W8A8 does not explain the agreement gap, and W8A16 (`fp8_activation_encoding = "bf16"`) is the closer-to-truth mode.
- **Divergences from the checkpoints (recorded, not refused):**
  - The NVFP4 checkpoint declares static FP8 activation scaling (W8A8: `input_scale` on its 130 FP8 attention and linear-attention projections). The importer keeps the weights in their FP8 encoding and ignores `input_scale`, so native runs those projections W8A16. A W8A8 FP8 mode that consumes `input_scale` stays a possible per-alias speed lever (owed, not built; no BACKLOG file exists in the tree, so it is recorded here and in the F2 report).
  - The same checkpoint declares an FP8 KV cache (`kv_cache_quant_algo FP8`, with no scale tensors); native keeps F16 K/V, and the vLLM reference is run with `--kv-cache-dtype auto` to match.
  - The Q4_K_M GGUF carries the checkpoint's MTP head as a trailing block; it is not imported (slice P2d).
  - The served chat template is the GGUF publisher's (`f55f5293…`); it differs from the checkpoint's `182e77dd…` only in merging two leading system messages.
- **Accepted exception (orchestrator, 2026-11-04):** the Q-gate's greedy rule fails at C12 (request 6, step 33, solo margin 0.871 against the pre-registered 0.783, deterministic across seven runs); C1-C8 pass and the same-prompt and slot-order contamination checks are clean. Accepted as batch-shape numerics; `max_slots` stays 12.
- **Status:** Q4_K_M served (component engine), pending review; BF16 passes its short gate; NVFP4 correctness is qualified on quality (short set against the BF16 truth, F2q); W8A8 default accepted by the owner (2026-11-20); its agreement with vLLM (71/79/84 hard against 65 at W8A8, NV4P-ORN; 85/73/70 recorded for W8A16 earlier) fails and is not explained by W8A8 versus W8A16; BF16 is recorded slower than vLLM at 8K prefill (F2, not re-measured) and neither is approved in `approvals.cc` (APPR, 2026-11-20). **What each needs (rule 11):** BF16: a recorded speed measurement against transformers or vLLM (none exists) and the depth set; NVFP4: the depth set and C1-C12 (C1/C2/C4 decode and 8K prefill are within D-085 of vLLM since ORN-DEC and NV4P-ORN); both: C1-C12 (plan.md Ornith/F2).

## Qwen3.5 Dense and MoE

- **Architecture:** `qwen35` / `qwen3_5_moe` (`spec/mappings/qwen35.*`): hybrid linear attention
  (`attention.gdn`) and gated full attention every fourth layer (`lllf`), dense GLU or routed
  MoE with a gated shared expert; Qwen3.8-27B, Ornith, Clef and Bonsai share it.
- **Gated (slice F17, 2026-11-17, [report](experiments/m35-f17-qwen35/README.md)):**
  - `FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9e` (GGML NVFP4, artifact `4efc3adb…`): quality
    passes on the BF16 truth (`Qwen/Qwen3.5-4B@851bf6e8`, transformers), closer than llama.cpp
    v0.6.0 on mean |ΔNLL|, hard mismatches and PPL at 1K and 9K; speed against llama-server:
    8K prefill 0.73, C1/C2 1.01/1.04, C4 0.83 (D-085 not met). Q35-C9 (2026-11-20): C1/C2/C4 1.09/1.12/1.04 of llama-server (C4 met), 8K prefill 0.79.
  - `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b` (MLX affine MoE, `b12c5b6e…`; its MTP
    block is not imported): against the BF16 truth (`Qwen/Qwen3.6-35B-A3B@345d467b`) closer than
    TensorFold on mean and PPL, short passes, depth fails by hard mismatches (1,206 against
    1,190; TensorFold's self-variance is 0); speed against TensorFold (no drafts): 8K prefill
    0.34, C1 0.75, C2 1.05, C4 0.70. Q35PF (2026-11-21): 8K prefill 0.48 of TensorFold (1.336x
    main, grouped pipe tiles on the GB10; dumps unchanged), C1/C2/C4 0.77/1.08/0.72. The 4B's
    GGML NVFP4 dequant GEMM failed Q35PF's narrow quality bound, then passed Q35-DQ's re-gate on
    main's own spread (fresh rows, BF16 truth) and is on: 4B 8K prefill 1.327x main, 1.048 of
    llama-server (D-085 met); C1/C2/C4 1.09/1.13/1.04 of llama-server. Q35FUSE (2026-11-21): the fused grouped
    gate+up SwiGLU, 35B 8K prefill 0.513 of TensorFold (1.071x main; dumps unchanged).
- **Not archived:** Qwen3.5-9B and Qwen3.6-27B base weights (their archived finetunes, Clef-Flash
  and Bonsai, have their own rows); Qwen3.5-27B and Qwen3.5-35B-A3B are not in the catalog.
- **Status:** `qwen3.5-4b-nvfp4-gguf` is **approved for serving** and **D-142 performance-qualified** (`kQualified`, `8/8 faster` `1.022–1.093×` vs `llama.cpp v1.0.0`, `n=9` ABBA `track2-nvfp4-abba6`, [track2-qwen35-4b-nvfp4-qualify](experiments/m35-perf-audit/track2-qwen35-4b-nvfp4-qualify.md)) in `approvals.cc`; `Qwen3.6-35B-A3B MLX` is imported and quality-gated as above, **not approved** (speed and the 35B depth bound open; plan.md Q35). MLX import detail: [MLX report](experiments/m35-qwen35-mlx-and-moe-mapping/README.md).

## Nemotron-H and Nemotron 3.5

- **Architecture:** `nemotron_h` (`spec/mappings/nemotron_h.*`: hybrid Mamba2 SSD mixer
  `attention.mamba2`, NoPE attention `attention.dense`, squared-ReLU MoE `ffn.moe` with
  `activation = "relu2"` and `ungated = true`, and LatentMoE projection `latent_dim = 1024`).
- **Checkpoints:** `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54` (artifact
  `ba2b9951…`, 88 layers: 40 Mamba2, 8 NoPE Attention, 40 LatentMoE with 512 NVFP4 experts, 22
  active), `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8f` (artifact `34b5d1ed…`, 88
  layers: 40 Mamba2 `W4A16_NVFP4`, 8 NoPE Attention `Q8_0`, 40 heterogeneous Puzzle LatentMoE with
  240–496 `IQ2_XXS` experts, 9 active, `expert_hidden` 1536–2560),
  `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650` (vision artifact
  `2ef2a940…`, `radio_vision` C-RADIOv4-H 32L + pixel-shuffle v2 + `mlp1` ReLU² projector;
  88-layer `modelopt_mixed` text backbone normalized),
  `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee75962` (artifact `e8ffa1da…`,
  52 layers: 23 Mamba2, 6 NoPE Attention, 23 MoE with 128 weight-only NVFP4 experts, 6 active,
  NVFP4 `lm_head`), and
  `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` across GGUF, MLX 4-bit (`8bbcb5b6...`), and EXL3
  formats.
- **Status (`Nemotron 3 Super 120B NVFP4`: served, `APPR-F11-NEMOTRON`, context 8,192, 4 slots; `Bolt-74B-A9B-24GB`: served, `APPR-NB-BOLT`, context 8,192, 4 slots; `Lightning 30B NVFP4`: served, `NB-Lightning-Truth`, context 8,192, 4 slots; `Super VL 120B NVFP4`: vision tower GPU-verified on real weights, text normalized, VLM composition/serving open; others `Spec & Importer Only`):**
  - `F11-Nemotron` + `F11-NEMOTRON-SPEED` ([report](experiments/m35-f11-nemotron/README.md)): real-weight
    Q-gate against vLLM v0.33.0 (`b512`/`b1024`/`b2048`) passes short 3/3 (`mean |dNLL| 0.151-0.158 <= 0.229`,
    `hard 15-24 <= 33`, `PPL -1.73% to +0.31%`) and depth 2/3 (`b1024`/`b2048` PASS; `b512`
    `PPL -1.4027%` lower/better than vLLM against the `1.0%` floor, with `mean |dNLL| 0.205-0.207`
    and `hard 338-359` strictly below vLLM's own cross-geometry spread). 4-slot contamination
    passes (`greedy_ok: true` on C1/C2/C4).
  - Speed vs vLLM v0.33.0 on `spark` (`f11-nem-speed-final`, `F11-NEMOTRON-SPEED`): all 8 D-085 cells
    PASS — 8K prefill `2,319.5 vs 2,293.4 tok/s` (`1.011x`), 8K decode `16.46 vs 15.85` (`1.038x`),
    1K C1/C2/C4 decode `16.58/26.18/39.53` vs `15.76/27.01/42.34` (`1.052x`/`0.969x`/`0.934x`),
    1K C1/C2/C4 wall `8.349/10.811/14.854` s vs `8.666/10.291/14.090` s (`1.038x`/`0.952x`/`0.949x`),
    peak memory `75.26 GiB` vs `108.60 GiB`. Approved in `approvals.cc` as `nemotron-3-super-120b-a12b-nvfp4`
    (`ba2b9951…`, `APPR-F11-NEMOTRON`).
  - `F13-Nemotron-VL` ([report](experiments/m35-f13-nemotron-vl/README.md)): declarative
    `radio_vision` stage mapping (`spec/mappings/vision_radio.*`) + `nemotron_h_omni` text
    mapping + ModelOpt 0.37 `modelopt_mixed` importer support. Vision artifact `2ef2a940…`
    (1.68 GB, 392 tensors) passes real-weight GB10 GPU comparison against independent PyTorch
    BF16 eager and SDPA references across 5 images (`shapes` 512×512, `photo` 640×480, `tall`
    384×768, `wide` 768×448, `small` 512×512): `rel_rms 0.0153–0.0380` vs eager (`0.0169–0.0369`
    vs SDPA), `min_cos >= 0.9942`, `mean_cos >= 0.99984` (matching PyTorch's own
    `0.0133–0.0380` BF16 SDPA-vs-eager self-variance; `f13vl-ref`, `f13vl-import2`,
    `f13vl-gpu-test2`). Full 73 GB text backbone import, VLM composition/serving, and speed
    gate remain open.
  - `NB-Bolt-74B` + `NB-Bolt-74B-SPEED` ([report](experiments/m35-nb-bolt/README.md)): real-weight
    Q-gate against vLLM v0.33.0 (`b512`/`b1024`/`b2048`) passes **6/6** (re-verified in
    `nb-bolt-sp-qg1`: short 3/3 `mean |dNLL| 0.0644–0.0675 <= 0.087`, `hard 0–1 <= 1`,
    `PPL +0.26% to +0.77%`; depth 3/3 `mean |dNLL| 0.0702–0.0710 <= 0.097`, `hard 4–13 <= 17`,
    `PPL -0.17% to -0.04%`). 4-slot contamination passes (`greedy_ok: true` on C1/C2/C4).
    Speed vs vLLM v0.33.0 on `spark-b` (`nb-bolt-sp-speed3` vs `nb-bolt-speed3`, with
    `F11-NEMOTRON-SPEED` + `Nvfp4Split` `kDequantGemm` + `llmp.relu2`): all **8/8 D-085 cells
    PASS** — 8K prefill `1,861.31 vs 2,003.06 tok/s` (`0.929x`), 8K decode `39.49 vs 34.87`
    (`1.132x`), 1K C1/C2/C4 decode `40.46/69.65/101.76` vs `35.60/64.40/107.65`
    (`1.137x`/`1.082x`/`0.945x`), 1K C1/C2/C4 wall `3.838/4.931/7.396 s` vs
    `4.118/4.962/6.739 s` (`1.073x`/`1.006x`/`0.911x`), peak memory `24.73/25.62 GiB` vs
    `107.05/103.77 GiB`. Approved in `approvals.cc` as `nemotron-3.5-bolt-74b-a9b-24gb`
    (`34b5d1ed…`, `APPR-NB-BOLT`).
  - `NB-Lightning` + `NB-Lightning-SPEED` + `NB-Lightning-Truth` ([report](experiments/m35-nb-lightning/README.md)):
    `Nemotron-3.5-Lightning-30B-A3B-NVFP4` imports cleanly (`e8ffa1da…`, 18 GiB, 0 primitive
    fallbacks), passes smoke, 4-slot contamination (`bench.py batch` C1/C2/C4 `greedy_ok: true`),
    and **all 5 D-085 speed cells** vs vLLM v0.33.0 on `spark` (`nb-light-sp-speed-final` vs
    `nb-light-speed3`): 8K prefill `6,191.4 vs 6,783.5 tok/s` (`0.913x`), 8K decode `80.20 vs 79.20`
    (`1.013x`), 1K C1/C2/C4 decode `82.47/120.29/166.05` vs `78.47/125.18/178.88`
    (`1.051x`/`0.961x`/`0.928x`), peak memory `20.51/21.58 GiB` vs `107.09/106.58 GiB`.
    Independent PyTorch/HF BF16-dequant truth (`nb-truth-hf2`, `NemotronHForCausalLM`, `truth_ppl
    13.9365`) resolves the matched-KV vLLM discrepancy: native beats vLLM v0.33.0
    (`--kv-cache-dtype bfloat16`, `b512`/`b1024`/`b2048`) on every metric (`PPL 13.7724`,
    `-1.1777%` vs `+1.4953%..+2.4200%`; `mean |dNLL| 0.28829` vs `0.32960–0.34602`; `hard 75` vs
    `99–112`; `max |dNLL| 3.2399` vs `7.0191–7.1497` at `pos=21`, where native matches truth's top-3
    while vLLM diverges; `top1 0.8729` vs `0.8397–0.8475`), passing 5/5 truth-referenced bounds
    (`bounds-short-truth.json`). Approved in `approvals.cc` as
    `nemotron-3.5-lightning-30b-a3b-nvfp4` (`e8ffa1da…`, `NB-Lightning-Truth`).
  - D-142 ABBA status (`src/runtime/approvals.cc`, [initial sweep](experiments/m35-perf-audit/track1-nemotron-nvfp4-sweep.md), [Bolt-74B qualification](experiments/m35-perf-audit/nemotron-bolt-74b-abba-qualify.md), [M3.7 Nemotron requal](experiments/m37-roofline/nemotron-nvfp4-requal.md)):
    `nemotron-3.5-bolt-74b-a9b-24gb` (`992159a7-bolt74b-abba5`, `n=5` swap ABBA: `prefill_8k 1.0900×`, `decode_8k 1.2023×`, `c1/c2/c4 decode 1.1948×/1.1314×/1.0057×` [LB `0.9901×` parity], walls `1.1206×/1.0596×/1.0031×`) and
    `nemotron-3-super-120b-a12b-nvfp4` (post-`d26015f3` `m37-nem-super-qual2`/`-r`, `n=3` swap ABBA: `6 faster`, `2 parity`, `0 failing`, `prefill_8k 1.0689×`, `decode_8k 1.0977×`, `c1/c2/c4 decode 1.1025×/1.0704×/1.0399×` [1sLB `1.0241×`], walls `1.0867×/1.0460×/1.0319×`) are **`PerformanceStatus::kQualified`**,
    while `nemotron-3.5-lightning-30b-a3b-nvfp4` (post-`d26015f3`, `n=3` dual ABBA: all 5 prefill/decode phase cells pass — `prefill_8k 1.0498×`, `decode_8k 1.0603×`, `c1/c2/c4 decode 1.0757×/1.0113×/1.0016×` `parity`, `c1_wall 1.0311×` — only `c2_wall_tok_s 0.9823×` and `c4_wall_tok_s 0.9924×` remain `slower`) stays `PerformanceStatus::kSlower` for M3.7 W1/W3 follow-up.
  - Pre-M4 Streams A3–A5 (`nemotron_h` 52-layer models vs `vLLM 0.35.0rc1`, `16,384` context, `4` slots, `f16` KV, `--equiv-bound 0.01`, `cache_n_violations=0`, [A3 report](experiments/prem4-nemotron-a3/README.md), [A4 report](experiments/prem4-nemotron-a4/README.md)):
    - `nemotron-labs-cascade-3-30b-a3b` (BF16, `882f1e1e…`, A3 `n=3` swap: **`PerformanceStatus::kQualified`**, `8/8 faster`, `prefill_8k 1.2150×`, `decode_8k 1.8662×`, `c1/c2/c4_decode 1.8293×/1.1856×/1.0689×`, walls `1.6180×/1.1109×/1.0516×`).
    - `nvidia-nemotron-3-nano-30b-a3b-bf16` (`e7c1a3f1…`, A4 `a4-abba-b8`, `unique_prompts=true`, `n=5` swap, `greedy_ok=true`: **`PerformanceStatus::kQualified`**, `prefill_8k 1.2194×`, `decode_8k 1.1573×`, `c1_decode 1.3160×`, `c2_decode 1.0363×` `parity`, `c4_decode 1.0317×`, walls `1.2369×/0.9920×/1.0203×`).
    - `nvidia-nemotron-3-nano-30b-a3b-fp8` (`1df1fe70…`, [A5](experiments/prem4-nemotron-a5/README.md), `a5-joined`, unique prompts, five swap blocks, `greedy_ok=true`) **`PerformanceStatus::kQualified`** with 5 faster, C4 decode 1.0190× [1.0009, 1.0374], C4 wall 1.0089× parity.
    - `nvidia-nemotron-3-nano-30b-a3b-nvfp4` (`45c5d5ba…`, [A5](experiments/prem4-nemotron-a5/README.md), `a5-joined`, unique prompts, five swap blocks, `greedy_ok=false`, two solo differences) **`PerformanceStatus::kQualified`** with 5 faster, C4 decode 1.0142× [1.0032, 1.0252], C4 wall 0.9964× parity.
  - Mapping/component history:
    ([Mamba2 report](experiments/m35-mla-kda-and-mamba2-components/README.md),
    [Nemotron-H report](experiments/m35-nemotron-h-mapping/README.md),
    [MLX report](experiments/m35-mlx-affine-and-tool-calls-qualification/README.md)).

## Mistral Small 4 119B

- **Architecture:** `mistral4` (`spec/mappings/mla.cc` `Mistral4Mapping`; GGUF, transformers-form
  safetensors and EXL3 dialects): 36 layers of `attention.mla` (q-LoRA 1,024, latent 256 + rotary
  64, 32 heads, value 128) with the Llama 4 query scale (`attn_temp_scale`/`attn_temp_length`) and
  the author's plain softmax scale (`plain_softmax`), over `ffn.moe` (128 experts, softmax top-4,
  one shared expert); YaRN factor 128 over 8,192. The Pixtral tower is excluded (P3b-2).
- **Checkpoints:** `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721` MXFP4_MOE and UD-Q4_K_XL;
  `turboderp/Mistral-Small-4-119B-2603-exl3` 2.03 (`@2a11afcd`), 3.03 (`@0c2fc726`) and 4.03
  (`@1aabb209`) bpw.
- **Artifacts (stable IDs):** MXFP4_MOE `017caadc…` and UD-Q4_K_XL `95ca772e…`, approved in
  `runtime/approvals.cc` and named in `v1-ids.json`, 4 owners as gated; EXL3 2.03 `c6936380…`
  (KVB-split copy verified in `spark`'s default store; `spark-b` holds the pre-KVB copy), 3.03
  `40f14dee…` and 4.03 `b322f515…` (KVB-split copies verified in `spark-b`'s default store; not
  copied to `spark` while `spark` `/` has <150 GB free), all three approved in
  `runtime/approvals.cc` (`mistral-small-4-119b-exl3-{2.03,3.03,4.03}bpw`, `APPR-MISTRAL4-EXL3`,
  context 1,048,576, 4 owners) and named in `v1-ids.json`.
- **Context:** the published GGUFs do not state the Llama 4 query scale (llama.cpp's converter drops
  it; docs/upstream/ggml.md), so their stage context is the scale's length, 8,192. Longer requests
  are refused with that cause rather than computed without the scale. EXL3 configs state it
  (`llama_4_scaling_beta` 0.1) and serve the full 1,048,576 (started at 64K and 1M). **Open:**
  serving GGUFs past 8,192 needs the scale stated in the checkpoint (an upstream converter fix or a
  re-converted GGUF).
- **EXL3:** ExLlamaV3's exports pre-scale routed up projections by 1/128; the `mlp.None` [128]
  tensor maps to `ffn.moe` `expert_scale`, and the EXL3 dialect requires it.
- **Attention:** the absorbed MLA at K 320 / V 256 runs the fused MMA path (slice MLA320).
- **EXL3 `kv_b`:** the exports store one merged dense F16 `kv_b` per layer; the importer splits it
  into `k_b` (each head's K block transposed) and `v_b`, recorded as the `mla.kv_b_split` fold, so
  the artifacts carry `k_b`/`v_b` and the spec has `split_kv_b` true (slice KVB, [report](experiments/m35-kvb/README.md);
  decode 1.02-1.03x at C1/C2/C4). Artifact IDs are unchanged (D-138); the content digest changed.
- **History-copy verify (M6 F56, [report](experiments/m6-f56-mistral4-verify/README.md)):**
  drafterless `history_rows` is on by default (15, M3.9's generic qualification). On MXFP4_MOE a
  verify of 5 or more rows computes the Q8_0 products over Q8_1 activations where decode keeps F32,
  so its rows are not decode's bits (no exact verify is claimed); decode and verify at 4, 5, 8 and
  16 rows score within llama.cpp v0.6.0's own 8/16/512-row spread against its one-row truth
  (corpus: mean |dNLL| 0.09-0.10 against 0.09-0.15). On raw text such as S3's prompt the model sits
  at an end-of-sequence near tie at most positions, so greedy output follows the verify's width and
  repeats of a request (which draft from the previous one's continuation) differ; llama.cpp's own
  geometries differ as much there. Test `Mistral4VerifyQualityGpu` (label `models`).
  **Other formats (M6 F66, [report](experiments/m6-f66-mistral4-formats/README.md)):** the test
  runs each format against its own reference truth (llama.cpp's one row a decode for UD-Q4_K_XL,
  ExLlamaV3's one token a forward for EXL3, vLLM's one row a step for NVFP4). EXL3 2.03 and 3.03
  and NVFP4 pass decode and verify 8/16. UD-Q4_K_XL verify 16 (0.1170 mean |dNLL| against 0.1163)
  and EXL3 4.03 decode (0.0664 against 0.0658) miss that agreement bound and pass the
  pre-registered quality re-gate: mean NLL of the text within the reference's own geometries and no
  significant excess over its one-row truth (Mistral4VerifyQualityGpu, report section 5).
  EAGLE acceptance is 0.71-0.79 on all six formats (NVFP4 highest). EXL3 3.03 with the drafter
  refused about one start in four until selected products stopped comparing a one-element axis's
  stride (RE-147).
- **Evidence ([F8](experiments/m35-f8-mistral-small-4/README.md) sections 3-4,
  [F8-EXL3-SPEED](experiments/m35-f8-exl3-speed/README.md)):** teacher-forced scores pass bounds
  from each reference's own spread: llama.cpp v0.6.0 on Mistral's arithmetic arm, five geometries,
  short and depth, for both GGUFs; ExLlamaV3 v1.6.6 stock, four geometries, short, depth and long,
  for EXL3 2.03, 3.03 and 4.03 (plus 8/8 `chunk = 0` re-gate on 2.03 exercising the 8,192 expanded
  MLA prefill band). C4 contamination is clean. Speed at depth 7,680 against llama.cpp v1.0.0
  (v0.6.0 decodes this architecture at 1.7 tok/s, an engine defect): MXFP4 prefill 1,626 vs 899 and
  decode 40.2 vs 36.6 tok/s, UD-Q4_K_XL 1,580 vs 798 and 39.1 vs 36.8; C1/C2/C4 batch faster.
  EXL3 speed against ExLlamaV3 v1.6.6 passes every D-085 cell across all three bit rates;
  following the earlier post-`caac385e` sweep ([report](experiments/m35-perf-audit/track1-mistral4-exl3-postcaac385e.md)),
  post-`c4662f74` (4096-row joined prefill) D-142 `n=5` ABBA ([track2d-mistral4-exl3-qualify](experiments/m35-perf-audit/track2d-mistral4-exl3-qualify.md))
  **QUALIFIED all three EXL3 rates** (`kQualified` in `approvals.cc`, `greedy_ok=true`, `0 slower`):
  `2.03 bpw` (`7 faster`, `8k_c1_prefill 1.0034×` & `1k_c2_wall 1.0035×` `parity`, `1k_c4_wall 1.0368×` `faster`),
  `3.03 bpw` (`8 faster`, `1k_c4_decode 1.0064×` `parity`, `1k_c4_wall 1.0319×` `faster`), and
  `4.03 bpw` (`8 faster`, `8k_c1_prefill 1.0053×` `parity`, `1k_c4_wall 1.0505×` `faster`). **Open:** EAGLE on MLA (after P2c/EAGLE3-f) and Pixtral vision
  tower (P3b-2).

## Kimi Linear, GLM-4.7 and Mistral Small 4

- **Architectures:** `kimi-linear` (`kimi_linear`), `deepseek2` (GLM-4.7-Flash / GLM-5.1), and `mistral4`
  (Mistral-Small-4-119B-2603).
- **Checkpoints:** `moonshotai/Kimi-Linear-48B-A3B-Instruct-Q8_0` (now served and approved; see
  [Kimi-Linear-48B-A3B-Instruct Q8_0 GGUF](#kimi-linear-48b-a3b-instruct-q8_0-gguf)),
  `THUDM/GLM-4.7-Flash-Q8_0` (served; see [GLM-4.7-Flash Q8_0 GGUF](#glm-47-flash-q8_0-gguf)),
  `THUDM/GLM-4.7-EXL3`, and `mistralai/Mistral-Small-4-119B-2603-UD-Q4_K_XL` (served; see
  [Mistral Small 4 119B](#mistral-small-4-119b)).
- **Status (`Spec & Importer Only` for remaining unserved variants):** Tested through native
  component reference execution, graph decomposition, and declarative mapping synthesis; real-weight
  reference output comparisons remain open for `THUDM/GLM-4.7-EXL3` and other unserved quants
  ([KDA/MLA report](experiments/m35-mla-kda-and-mamba2-components/README.md),
  [mappings report](experiments/m35-kimi-linear-and-glm-mla-mappings/README.md)).
  Supports Kimi Delta Attention (`attention.kda`), split `k_b`/`v_b` MLA projections
  (`attention.mla`), and unweighted QK-norm with YaRN RoPE scaling.

## Kimi-Linear-48B-A3B-Instruct Q8_0 GGUF

- **Architecture:** `kimi-linear` (`spec/mappings/mla.cc` `KimiLinearMapping`): 27 layers (20
  `attention.kda` layers + 7 `attention.mla` NoPE split-`k_b`/`v_b` layers), layer 0 dense SwiGLU,
  layers 1–26 256-expert top-8 sigmoid MoE + 1 shared expert; trained context 1,048,576.
- **Checkpoint:** `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47`,
  `moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf` (39,761,166,432 bytes, SHA-256
  `8b9902c6072803a56f89ab515c363d433117b2ba601989565a3aa9c0836771bc`) and
  `moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00002-of-00002.gguf` (12,487,220,000 bytes, SHA-256
  `999d77a85f36d296c557e26a4a0ced2c628c6f1faed79ca3550442d7c02a45c5`).
- **Artifact:** v1 `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07`
  (content `faad113f5a7a201e4531407930b25874a559db1b5f04ef99d2f2a359772dcaee`, 532 tensors, 78 expert
  arrays, fold `ssm.a_neg_exp`) by `llmp import`, pinned in `runtime/approvals.cc`
  (`kimi-linear-48b-a3b-instruct-q8_0`: context 8,192, 4 slots).
- **Evidence ([bring-up](experiments/m35-f6-kimi/README.md), [speed](experiments/m35-f6-kimi/speed-opt.md)):**
  teacher-forced scores against `llama.cpp` v0.9.0 (`cd959bae b12110`) pass all 5 pre-registered
  self-variance geometries on both `short` (1,023 targets: worst PPL +1.2172% ≤ 2.6685%, mean |ΔNLL|
  0.08061 ≤ 0.108, hard 5 ≤ 15) and `depth` (9,215 targets: worst PPL +0.2136% ≤ 2.0000%, mean
  0.07031 ≤ 0.090, hard 15 ≤ 39); 4-slot contamination (`--slots 4 --context 4096 --chunk 4096`)
  passes (4/4 identical across arrival orders and 4× same-prompt batch, `0.0` mean/max |ΔNLL| solo
  vs batched). Speed against `llama-server` v0.9.0 (folded ABBA `--gpu` job with page cache dropped,
  medians of 3) passes every cell: 8K prefill 2,650.4 vs 1,464.7 tok/s (1.809×), 8K-depth decode
  56.59 vs 52.88 tok/s (1.070×), C1 57.48 vs 55.62 tok/s (1.033×, wall 1.089×), C2 74.91 vs 71.71
  tok/s (1.045×, wall 1.118×), C4 90.97 vs 84.88 tok/s (1.072×, wall 1.144×), with `greedy_ok: true`
  on all batch cells.

## GLM-4.7-Flash Q8_0 GGUF

- **Architecture:** `deepseek2` (`spec/mappings/mla.cc` `DeepSeek2Mapping`): 47 layers of
  `attention.mla` (split `k_b`/`v_b`, 20 heads, q-LoRA 768, latent 512 + rotary 64) over
  one dense SwiGLU layer and 46 `ffn.moe` (64 experts, 4 used, sigmoid routing with bias, route
  scale 1.8, one shared expert); no rope scaling, trained context 202,752.
- **Checkpoint:** `unsloth/GLM-4.7-Flash-GGUF@0d32489e`, `GLM-4.7-Flash-Q8_0.gguf`
  (31,842,799,968 bytes, SHA-256 `8c0922b03326932a40315ce92bbee01cc836ad18664268019143c898bdd7dd0b`).
  The remaining 25 unarchived GGUF quantizations are **not archived and not run** (`zai-org/GLM-4.7-Flash@7dd20894` BF16 is archived as the quality-gate truth checkpoint).
  The file carries no NextN (MTP) block, so GLM's drafter has no source here; a GGUF that
  keeps one would import its trunk without it (`nextn_predict_layers`, the block holding a
  `nextn.*` tensor; slice fill1). `kv_cache_encoding = "q8_0"` serves (slice GLM-F5, per-alias
  opt-in, 612 against 1,152 bytes a token a layer): Q8_0 latent cells decode to F16 beside the MLA
  tensor-core kernel; against llama.cpp's F16-KV truth it passes bounds from llama.cpp's own q8_0-KV cost
  in both phases ([report](experiments/m35-glm-f5/README.md)); q8_0 against F16 KV costs decode 0.90x/0.73x at 8K/32K and prefill 0.84x/0.97x;
  202K-context and llama.cpp's q8_0 decode are open.
- **Other quantizations (same `@0d32489e`; approved, APPR-GLM-MX, 2026-11-22,
  [GLM-F5](experiments/m35-glm-f5/README.md), [GLM-MX](experiments/m35-glm-mx/README.md),
  [GLM32K](experiments/m35-glm32k/README.md), [GLM-MX-QGATE](experiments/m35-glm-mx-qgate/README.md)):**
  `MXFP4_MOE` (`7553a485…`, content `6a4e16d7…`, 16,968,499,296 bytes) and `Q4_K_M` (`9e694681…`,
  content `04486f49…`, 18,312,339,808 bytes) are archived, imported, and pass both the 5-geometry
  teacher-forced gate against `llama.cpp` v0.6.0 (10 of 10 each, GLM-F5/GLM32K) and the
  pre-registered BF16 truth quality gate against `transformers==5.22.1` `bfloat16` `sdpa` on
  `zai-org/GLM-4.7-Flash@7dd20894` (`short` 1,023 targets at `n512`/`n8`/`n1`, GLM-MX-QGATE):
  `MXFP4_MOE` mean |ΔNLL| `0.3091`/`0.3083`/`0.3106` ≤ `0.511`, hard `79`/`85`/`77` ≤ `207`,
  PPL `+5.56%`/`+5.92%`/`+6.27%` ≤ `14.76%`; `Q4_K_M` mean |ΔNLL| `0.2049`/`0.2013`/`0.2005` ≤ `0.216`,
  hard `47`/`45`/`43` ≤ `72`, PPL `+2.55%`/`+2.67%`/`+2.29%` ≤ `3.72%`; 4-slot contamination passes
  for both (4/4 identical across order permutations and 4× same-prompt batch, `0.0` mean/max |ΔNLL|
  solo vs batched). Speed against `llama.cpp` v0.6.0 (GLM32K, medians of three): 8K/32K prefill
  `1.476x`/`1.491x` (`MXFP4_MOE`) and `1.662x`/`1.587x` (`Q4_K_M`), 8K/32K decode `1.02x`/`0.98x`
  (`MXFP4_MOE`) and `1.04x`/`1.01x` (`Q4_K_M`), `MXFP4_MOE` C1/C2/C4 `1.09x`/`1.03x`/`0.98x`;
  approved in `runtime/approvals.cc` as `glm-4.7-flash-mxfp4_moe` and `glm-4.7-flash-q4_k_m`,
  envelope 32,768 context and four owners.
- **Artifact:** v1 `47f677bbed711a27ca1aea91f7879ee30392dfb3bdef7fbb130f93afe070f829` by
  `llmp import`, pinned in `runtime/approvals.cc` (`glm-4.7-flash-q8_0`: context 202,752, 12 slots).
- **Chat template:** `d63ad536…`, equal to `zai-org/GLM-4.7-Flash@7dd20894`'s (no divergence);
  interpreted, stops `<|endoftext|>`, `<|user|>`, `<|observation|>`, tool calls `GlmToolCalls`;
  renders as transformers does on 19 of 19 conversations and tokenizes as llama.cpp does on 19 of 19.
  The chat route answers a plain turn, a tool call and a tool result, and returns the model's
  thinking in the response's `reasoning` field (streamed and not: the template opens `<think>` and
  the route's `<think>`/`</think>` token pair splits it from `content`); the interpreter's split is
  held to the template golden (`GlmChat.ThinkingSplitsIntoReasoningAndAnswerAsTheTemplateOpensIt`).
- **Evidence ([report](experiments/m35-glm-4-7-flash/README.md)):** teacher-forced scores against
  llama.cpp v0.6.0 pass bounds written from its own variance (short mean |ΔNLL| 0.063–0.068 ≤ 0.086, depth
  0.067–0.070 ≤ 0.088; 10 of 10). Speed: prefill +21.8%/+18.8% at 8K/32K, decode +3.3%/+2.8%
  (medians of five, engines alternated); C1–C12 +5.9%, +6.1%, +11.3%, +2.2%, −5.0%; swap exact
  (slowest row 2.93 s); 202,000 tokens in 827 s against llama.cpp's 881 s; shared-mode memory 1.05x.
  **Recorded failure:** the C12 greedy rule (llama.cpp's own breaks it in four of five runs).
  Absorbed MLA attention runs GGML's D576/512 tensor-core kernel (`ggml.flash_attn_ext.mma_mla`).
  D-142 ABBA × 3 vs `llama.cpp v1.0.0` (`track1-qkg-abba`, [report](experiments/m35-perf-audit/track1-kimi-glm-q8-qualify.md)): **`QUALIFIED`** (`8/8 faster`, `prefill_8k` `1.8305×`, `decode_8k` `1.0169×`, C1/C2/C4 dec `1.0639×`/`1.0756×`/`1.0693×`, wall `1.0824×`/`1.0955×`/`1.0950×`, `greedy_ok=true`, `cache_n_violations=0`).

## DeepSeek-V4.1-Flash-1214 import checks

The Unsloth GGUF archive (`d84dcdef`) maps the `deepseek41` target,
`dspark_v41` Q8_0 component and `clip` projector. The target splits the
concatenated IQ4_NL table into disjoint row ranges for layers 1 and 14 and
uses the exporter’s folded Engram gate. The Mia EXL3 archive (`deadcf39`)
has a separate `vision` component and embedded `dspark` stage. Its index
omits the external Engram tables, so the CPU composition fixture supplies
the upstream shard descriptors via the TensorFold manifest. Reading the
Mia directory alone does not supply those tables. The learned start,
newline and end rows count toward the 1,024-row image budget.

These checks establish header normalization and component binding. They
do not qualify GGUF Engram lookup, drafting or vision output for serving.

## GLM-5.3-Flash EXL3 2.5 bpw and DFlash2 Drafter

The NVIDIA NVFP4 (`da920bb0`) and CSF-QAD (`dec48abd`) headers also map
a 45-layer target and an optional one-layer `mtp` stage at source layer 45.
The shared vision recipe describes both towers and the Mia EXL3 v2 4 bpw
tower. Video sampling targets 2 fps and labels each temporal pair with its
first frame’s timestamp. These are import and preprocessing checks only.
Video serving still requires qualification. Vision setup refuses a composed
drafter because the draft path cannot consume the injected image embeddings.
Use separate vision and speculative text configurations. The runtime does
not pause and resume speculation across vision prefill.

- **Architecture:** `glm5_next` (`spec/mappings/glm5.cc`): 45 layers (34 `attention.kda` + 11 NoPE `attention.mla` with lightning indexer, 3 dense `ffn.glu` + 42 routed `ffn.moe` with shared expert, 4-stream `hc.mix` Sinkhorn Hyper-Connections, `154,880` vocabulary) paired with `dflash2` (`spec/mappings/drafters.cc`, 5-layer block drafter with dynamic conv and rank-256 candidate selector).
- **Checkpoints:**
  - Target: `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw@f286c77acef9b5bfe7db601b137a4c496afd6bd8` (EXL3 Trellis, 22 kept source files, fold `ssm.a_neg_exp` on 34 tensors, `2,391` canonical tensors / `504` expert arrays).
  - Drafter: `incoai/GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a` (BF16 safetensors, 2 kept source files, `81` canonical tensors).
- **Approvals (`src/runtime/approvals.cc`):** `glm-5.3-flash-exl3-2.5bpw` (spec `2f8d7e1b…`, inventory `ef00a884…`, envelope `32,768` context and `4` owners) and `dflash2-glm-5.3-flash` (composed spec `e902dfe3…`, inventory `87cb16e7…`).
- **D-126 Numerical Quality Gates (against `llmp-mia-glm53-reference:20261212` and FP64):**
  - **W4B BF16 SwiGLU intermediates ([report](experiments/glm53-w4b-bf16-swiglu-qgate.md)):** PASS (`NMSE = 1.361e-5 <= 1.0e-4`, `cos = 0.99999319 >= 0.9999` on DFlash2 `rows = 32` FFN).
  - **W7.5 EXL3 Dense MXFP8 + PromptMoE FP8 prefill ([report](experiments/glm53-w75-exl3-fp8-prefill-qgate.md)):** PASS (`132` sites / `300` candidates: `8K_natural` `ΔPPL = -0.393%`, `90.53%` argmax matching Mia's `90.93%`; `long_2560` `ΔPPL = +0.081%`, `99.18%` argmax).
  - **W10 Sinkhorn HC BF16 residual carry + F16 router TF32 ([report](experiments/glm53-w10-bf16-corridor-tf32-router-qgate.md)):** PASS (`130` sites: `8K_natural` `ΔPPL = +0.253%`, `90.19%` argmax; `long_2560` `ΔPPL = -0.301%`, `99.18%` argmax).
- **D-142 Performance Qualification (`spark-b`, `glm53-w151-abba2` @ `bc76bbbb`, `n = 3` interleaved `A B B A A B`, `--equiv-bound 0.01`, [report](experiments/glm53-d142-abba-20261214.md)):** **`NOT_QUALIFIED`** (open D-142 gap; kept `PerformanceStatus::kUnmeasured` in `approvals.cc`) vs `llmp-mia-glm53-reference:20261212` (`tensorfold-native 1.3.0`) at `ctx=32768`, `max_slots=4`, `kv=fp8`, `enable_thinking: false` <-> `--no-thinking`, Selective `Q4_K` DFlash2 (`902e0427`), zero diagnostic env:
  - `prefill_8k` (`8,192` tok): **`0.9881×`** (`95% CI [0.9336, 1.0457]`, `r1` beat Mia in **3/3 blocks**: `4.459 vs 4.482 s`, `4.479 vs 4.509 s`, `4.483 vs 4.515 s`; `unresolved`)
  - `decode_c1` (`256` tok): **`0.7350×`** (`95% CI [0.4465, 1.2098]`, `42.90 / 34.19 / 31.10` vs Mia `46.85 / 48.74 / 50.31 tok/s`; `unresolved`)
  - `decode_c2` (`256 × 2`): **`0.8048×`** (`95% CI [0.6574, 0.9852]`, `52.09 / 49.42 / 48.77` vs Mia `62.93 / 67.30 / 56.86 tok/s`; `slower`)
  - `decode_c4` (`256 × 4`): **`0.7625×`** (`95% CI [0.4992, 1.1647]`, `64.46 / 62.56 / 73.51` vs Mia `90.88 / 92.72 / 79.34 tok/s`, **4/4 unserialized TTFTs `1.65–1.67 s`** vs Mia serialized; `unresolved`)
  - `decode_8k_c1` (`8,192 + 256`): **`0.8312×`** (`95% CI [0.7073, 0.9769]`, `30.20 / 30.62 / 28.12` vs Mia `33.73 / 38.58 / 34.80 tok/s`, **TTFT `4.492–4.514 s` beat Mia in 3/3 blocks**; `slower`)
  - Health & quality: `8K_natural` PPL `14.270` (`< 14.271` F16 `< 14.414` Mia), `0/0` missing D-126 qualifications, `0` HTTP 500s, `conversation_state_room = 6.07–6.08 GiB`, `prewarmed 240 hot plans / 226 graphs (0 skipped) in 11.6 s` (vs Mia `55–94 s`), **`captured = 0` on all 3 blocks**, `unsteady = 0`. Plain Arm A, 8K prefill, and DFlash2 kernels sit at `85–95%` of GB10's `242 GB/s` LPDDR5X roofline; the remaining speculative decode gap reflects Mia's `DFlash2 + copies` higher acceptance (`72–93%` vs `64–67%`) and serialized C4 TTFTs.
- **Wave 16 Follow-Up (`f8889a67`, `glm53-w16-abba2`, `Q4_1` DFlash2 `bb8cf288`, [report](experiments/glm53-d142-abba-20261214.md)):** Tightened `prefill_8k` to **`0.9919×`** (`[0.9664, 1.0181]`, spread `0.0187`), lifted `decode_c4` to **`0.7952×`** (`67.83 / 64.61 / 74.43 tok/s`, beating W15.1 in 3/3 blocks), and cut plain C1 wave to **`47.61 ms`** (`21.00 tok/s`) via wider L2PF (`W16B`), EXL3 `M=2..8` 4-CTA / inline `x_is_f32` / MoE coop rot split (`W16C`), and cross-model direct-MXFP8 & FP4/FP8 `kSwiGluSoftcap` (`W16D`); `Q4_1` drafter had `5` missing `kFinalProduct` D-126 quals (`decode_c1/c2/8k_c1`: `0.725×/0.761×/0.801×`), so selective `Q4_K` remains preferred until `kQ4_1` is qualified.

## gpt-oss-120b GGUF MXFP4

- **Architecture:** `gpt-oss` (`spec/mappings/frontier.cc`): 36 layers,
  `attention.dense` (QKV and output biases, a sink a head, sliding window
  128 on even layers, YaRN ×32 with the unrounded correction range) and
  `ffn.moe` (128 experts, 4 used, softmax top-k with router bias, clamped
  SwiGLU `swiglu_oai` at 7, expert biases).
- **Checkpoint:** `ggml-org/gpt-oss-120b-GGUF@238abdd2`, `gpt-oss-120b-MXFP4.gguf`
  (63,387,346,208 bytes, SHA-256 `582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d`).
- **Artifact:** v1 `46ce308d643a3e368ca26bdbf2d247c46298f794d901f63330d36879eb85eb7c`
  by `llmp import`, pinned in `runtime/approvals.cc` (`gpt-oss-120b-mxfp4`:
  context 131,072, 12 slots; D-102: no count cap from a speed cell. Failed
  cells accepted by the orchestrator, 2026-11-04: C12 decode −11.5%, median
  of five with an ~8% run-to-run spread, earlier rounds −4.2%/−5.7%, and the
  C12 greedy rule).
- **Chat template:** harmony (`a4c9919c…`), no native renderer: the
  interpreter renders it equal to transformers on 57 cases, with harmony's
  pinned stops `<|return|>`, `<|call|>`, `<|endoftext|>`; the chat route
  streams the `analysis` channel as `reasoning_content`, `final` as content.
- **Evidence ([report](experiments/m35-gpt-oss-120b/README.md)):** teacher-forced
  scores against llama.cpp v0.6.0 pass the bounds pre-registered from its
  self-variance. Since G1 (F32 router products, section 4b) and with FP4
  activations, the depth
  phase at the production chunk of 4,096 scores mean |ΔNLL| 0.538 ≤ 0.563,
  and at chunks 2,048, 512 and 128 it scores 0.477, 0.558 and 0.559. The
  gate partly measures agreement: llama.cpp also runs TF32 on F32 products
  and FP4 activations on Blackwell, and its chunk-to-chunk noise (about
  0.08) is as large as the margin. The governing quality measure is an
  exact forward on the GGUF's own weights (`--gguf`). With FP4
  activations the GGUF fails it at every chunk (mean 0.353–0.395 against
  the 0.250 bound, hard 932–1,079 against 1,068), as llama.cpp does
  (0.483). Slice G2 showed that the failure follows the FP4 activations
  of the MXFP4 products and, by the owner's decision (2026-11-06, D-130), made Q8_1
  activations the default: at chunk 4,096 the GGUF passes, mean 0.207,
  hard 380, PPL +6.53%, and the llama.cpp depth gate scores 0.522
  ([G2](experiments/m35-g2-activation-precision/README.md)). The cost is
  prefill: 2,027 / 1,834 tok/s at 8K/32K, 19.3% / 18.0% below FP4
  activations, which `fp4_activation_encoding = "fp4"` still selects per
  alias; follow-up G6 owns the speed. An exact FP32 forward
  through transformers' own gpt-oss modules
  (`tools/reference/gpt_oss_forward.py`, TF32 off) is the same-weights
  reference: the safetensors artifact passes bounds from its own precision
  spread in both phases (short −0.48% PPL, mean 0.089; depth +0.56%, 0.142),
  vLLM sits −4.4% to −4.8% from it, and the GGUF's Q8_0 attention,
  embedding and head alone move its PPL −17.4%. Speed with Q8_1
  activations: prefill +44% / +44% against llama.cpp at 8K/32K. Measured
  before G2 with FP4 activations and not remeasured: prefill +81%/+78%,
  decode −1.7%/−6.8%; 131K in 89.4 s against 145.1 s; medians C2
  −8.8%, C4 −8.2%, C8 −5.2%, **C12 −11.5% (failed, open)**; greedy rule through
  C8; no cross-request contamination; swap exact.
- **Safetensors (BF16 attention, MXFP4 experts):** `openai/gpt-oss-120b@b5c939de`
  imports (artifact `cf7e13df…`, not approved; its BF16 biases and sinks
  widened to F32 at import by role) and serves. **Correctness qualified**
  against the exact forward. **Speed open (CP-a):** prefill 58–62% and decode
  11–13% slower than vLLM, its MXFP4 experts on the decode kernels.

## gpt-oss-120b EXL3

- **Architecture:** `gpt-oss` (`spec/mappings/frontier.cc`): 36 layers,
  `attention.dense` (QKV and output biases, a sink a head, sliding window
  128 on even layers, YaRN ×32 with the unrounded correction range) and
  `ffn.moe` (128 experts, 4 used, softmax top-k with router bias, clamped
  SwiGLU `swiglu_oai` at 7, expert biases). Logical width and intermediate
  `2,880` padded to `2,944 = ceil(2880/128)*128` in EXL3 trellises; companion
  F16 biases trimmed to logical width at import (`TrimPaddedExl3Parameters`),
  and fused EXL3 MoE (`exl3.device.moe.coop`, `exl3.device.moe.fused`) handles
  `swiglu_oai`, expert biases, and 128-padded trellises directly.
- **Checkpoint:** `turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515`
  (4.02 bpw EXL3, `mul1` codebook; 8 safetensors shards + metadata/tokenizer).
- **Artifact:** v1 `9395a08403fe34837c6775c9920989fdfa676ed28d5171cf24887c2621607f9f`
  (content `3a363363d1ad4b8451a45ebacca4f887faa54e841bb81d803b0f02fc96a17bcd`,
  1,014 tensors, 432 expert arrays) by `llmp import`, pinned in
  `runtime/approvals.cc` (`gpt-oss-120b-exl3`: context 8,192, 4 slots).
- **Evidence ([GO-EXL3](experiments/m35-go-exl3/README.md),
  [GO-EXL3-SPEED](experiments/m35-go-exl3-speed/README.md)):** teacher-forced
  scores against ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`,
  4,092 targets) pass all 9 comparisons (`native-c512`/`c8`/`c1` against
  governing `exl3-c512` and cross-geometries `exl3-c0`, `exl3-c8`) under
  pre-registered self-variance bounds (`bounds.json` sha256 `766c0c78…`:
  worst PPL delta −1.3270% to +1.7107% within ±4.6401%, mean |ΔNLL|
  0.08204–0.10015 ≤ 0.121, hard 27–48 ≤ 123). Exclusive speed against
  ExLlamaV3 v1.6.6 (page cache dropped before each server start, medians of 3
  repeats after warmup) passes every D-085 cell (`0.958×–1.607×`): 8K prefill
  2,390.3 vs 1,487.8 tok/s (1.607×), 8K decode 51.65 vs 53.90 tok/s (0.958×),
  1K C1 (`speed`) 56.30 vs 56.76 tok/s (0.992×; prefill 2.090×), 1K C1
  (`batch`, `logprobs=True`) whole-run wall 3.320 vs 3.463 s (1.042×), 1K C2
  75.72 vs 77.65 tok/s (0.975×), 1K C4 97.29 vs 101.37 tok/s (0.960×), with
  `greedy_ok: true` at C1/C2/C4 and CUDA graph capture active at decode (`1`
  graph / `187` replays on 8K; `6` graphs / `877` replays on C1/C2/C4; `0`
  refused). Following the earlier post-`caac385e` sweep
  ([audit](experiments/m35-perf-audit/track1-exl3-moe-post-caac385e.md)), Track 2S
  D-142 interleaved ABBA × 4 (`spark`, `t1-gptoss-exl3-89225654-2` @ `89225654`,
  `greedy_ok: true`, [qualify report](experiments/m35-perf-audit/track2s-gptoss-exl3-qualify.md))
  **QUALIFIED** (`kQualified` in `approvals.cc`, `9/9 faster`: `8k_c1_prefill 1.5427×`,
  `8k_c1_decode 1.0651×`, `1k_c1_decode 1.0830×`, `1k_c2_decode 1.0686×`,
  `1k_c4_decode 1.0536×` `[1.0406, 1.0669]`, walls `1.2948–1.3569×`).

## gpt-oss-20b GGUF MXFP4

- **Architecture:** `gpt-oss` (`spec/mappings/frontier.cc`): 24 layers, 32
  experts (4 used), same attention/MoE structure as `gpt-oss-120b`.
- **Checkpoint:** `ggml-org/gpt-oss-20b-GGUF@ef9b12f2ff56c69cf32153a02784e7a3c88bf524`,
  `gpt-oss-20b-MXFP4.gguf` (12,109,566,624 bytes, SHA-256
  `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`).
- **Artifact:** v1 `c6e2d930fe69a23fc0e8d53f7c9be98a7924c7380c1ddf280f06b6f71c964465`
  (content `657d934f…`, 387 tensors) by `llmp import`, pinned in
  `runtime/approvals.cc` (`gpt-oss-20b-mxfp4`: context 8,192, 4 slots).
- **Evidence ([report](experiments/m35-go20b/README.md)):** teacher-forced
  scores against `llama.cpp` v0.6.0 (`d8123504`) pass the pre-registered
  5-geometry self-variance bounds on both `short` (1,023 targets: PPL +12.02%
  ≤ 52.20%, mean |ΔNLL| 0.43629 ≤ 0.584, hard 150 ≤ 390) and `depth` (9,215
  targets: PPL +35.40% ≤ 59.75%, mean 0.56260 ≤ 0.661, hard 2,073 ≤ 5,559).
  Speed against `llama-server` b11429 (folded `--gpu` job with page cache
  dropped, medians of 3) passes every cell: 8K prefill 5,032.26 vs 4,345.54
  tok/s (1.158×), 8K decode 77.36 vs 70.35 tok/s (1.100×), C1 82.70 vs 71.75
  tok/s (1.153×), C2 115.61 vs 95.04 tok/s (1.216×), C4 154.67 vs 122.44 tok/s
  (1.263×). C1 greedy check passes 3/3 on both; C2 and C4 show the same
  solo/batched drift on both native and `llama-server` (0/3 vs 0/3 and 0/3 vs
  1/3).

## Muse Glimmer 30B GGUF Q4_K_M

- **Architecture:** `muse-glimmer` (`spec/mappings/frontier.cc`): 52 dense layers
  in the `sssg` schedule (39 sliding-window layers of 2,048 cells with RoPE
  and 13 global layers without positions), 32 query heads over 2 KV heads at
  head size 128 with a separate attention output gate, sandwich norms (post-norm
  epsilon 1e-8 against 1e-5), an unweighted RMS norm of each embedding row,
  logit scale 0.1961 and softcap 20, 202,048-token vocabulary.
- **Checkpoint:** `meta-models/Muse-Glimmer-30B-GGUF@70bf1b61`,
  `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` (16,756,683,904 bytes, SHA-256
  `4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e`).
- **Artifact:** v1 `322a1546bc814479d2bc870773964c2b773c0154f27ce1c6cbac152be8bc94c5`
  by `llmp import`, pinned in `runtime/approvals.cc`
  (`muse-glimmer-30b-q4_k_m`: context 131,072, 12 slots).
- **Chat templates:** the checkpoint's (`114f55eb…`) and the GGUF's
  (`cfc67e5f…`) both through the interpreter, each equal to transformers on 21
  cases; they differ from each other on a system prompt that already carries a
  reasoning directive. Their `reasoning_strength` (default `high`),
  `knowledge_cutoff`, `current_date` and `tool_namespace_descriptions` variables
  are set by the chat route's `chat_template_kwargs` or the model's
  `chat_template_kwargs` setting (slice CTK, equal to transformers' text and
  token IDs on 80 cases each, [golden](experiments/m35-ctk/golden/)).
- **Evidence ([report](experiments/m35-muse-glimmer-30b/README.md)):**
  teacher-forced scores against llama.cpp pass bounds pre-registered from its
  own five-geometry spread (short hard ≤ 9, mean ≤ 0.070; depth hard ≤ 18,
  mean ≤ 0.074; PPL ≤ 2%) in all 10 comparisons (largest depth hard count 6,
  mean 0.057). Speed against llama-server (medians of five, Muse's default
  chunk of 1,024): 8K prefill +10.1% and decode +2.7%, 32K +9.1% and +3.6%;
  C1 +1.6%, C2 +0.4%, C4 −1.2%, C8 −1.1%, C12 −8.4% (−13.8% before the D128
  head-group tile reached the owner roots; −6.0% to −6.2% in two earlier
  medians); greedy rule: no breaks; contamination clean; shared-mode memory
  1.096× (1.175× at the old 4,096-row chunk); 131K in 150.5 s against 162.8 s;
  swap exact.
- **Other quants (rule 11):** ModelOpt NVFP4
  (`nvidia/Muse-Glimmer-30B-NVFP4@47818374`; artifact `8d9bd2ca…`, content `29bbaa7c…` since
  NV4P-GLIM's W8A8 re-import, 8K prefill 1.30x the W8A16 import, [report](experiments/m35-nv4p-glim/README.md); not approved)
  passes its short gate against vLLM's own spread (1 hard mismatch in three
  geometries, the bound file's floor of 1; the prose rule gives 0) and decodes within 5.4% at 8K, **prefill −65.7%
  (failed; its 386 projections run the decode-matrix kernels at 4,096 rows)**; the ExLlamaV3 4.0 bpw checkpoint
  (`turboderp/Muse-Glimmer-30B-exl3@cbe266d6`; artifact `8188cca2…`, not approved)
  passes its short gate against ExLlamaV3 (0 hard, mean |ΔNLL| 0.0067) with
  **prefill −76.7% and decode −20.1% at 8K (failed; after D2f-1's reconstruct-into-cuBLAS prefill, prefill passes at 1.05-1.39x of ExLlamaV3 at 512/2K/8K; after D2f-1c's decode tile rule and D2f-1d's attention skip, decode 0.93x of ExLlamaV3 at 8K and 0.93-0.95x at C1/C2/C4 after 1K, same session; passes D-085)**. Both import after the
  importer's all-or-none norm fold and (EXL3) the GEMV selection fix.
  The transformers dialect carries zero-centred block norms and an ordinary
  final norm, so those norms run as `1 + w` at run time. Since slice fill1 it
  reads the config's `layer_types` as the schedule and holds `layer_rope_theta`
  to it (the archived two state `sssg`); the two artifact IDs above predate
  that and change on re-import (not re-imported yet).
  **Not approved (APPR, 2026-11-20), and what each needs (rule 11):** NVFP4: prefill within D-085 of vLLM (failed at -65.7%; the 386 projections run the decode-matrix kernels at 4,096 rows), the depth set and a re-import after fill1. EXL3: its quality gate is the short set only (no depth set) and its speed numbers predate fill1's re-import; it needs the re-import, the depth gate against ExLlamaV3 and a speed re-check of the re-imported artifact, then its entry (plan.md Muse/F3 leftovers).

## Muse Glimmer 1.5 30B

- **Architecture:** `muse-glimmer` (`spec/mappings/frontier.cc`) 30B dense hybrid
  SWA/global decoder (`width = 6656`, `ffn = 19968`, `heads = 32`, `kv_heads = 2`,
  `D = 128`, gated attention + SwiGLU), paired with a 5-layer `dflash2` parallel
  drafter (`spec/mappings/drafters.cc`, 16 draft tokens per verify step) and a
  37-window + global `ViT-G/14` vision tower (`window.spatial` TF32 FlashAttention,
  `swap_hw = true`, `order = "unfold"`), using the ATEM 1.5 chat/reasoning/tool-call
  template (`ea996e9c…`).
- **Checkpoints & Imported v1 Artifacts (12 artifacts across 4 formats):**
  - **GGUF `Q4_K` (`meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6`, approved & qualified):**
    target `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15,686,273,440` B, v1
    `f8df3b379d0a8530a9c5b2570f31144852550b215c721b823209448d10c1a2f4`, pinned as
    `muse-glimmer-1.5-30b-q4_k`: context `16,384`, `4` slots) + DFlash-2 drafter
    `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1,883,980,192` B, v1
    `247b4e4991f3fec8b2c329fffcadcc0404f7d1774af1a227872e3b857029b80b`, pinned as
    `dflash2-muse-glimmer-1.5-30b-q4_k`) + `mmproj` vision `c8850626…`.
  - **QAD NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`, assistant `@29586efd`):**
    target `3b2d9871…`, DFlash-2 `7de75ab4…`, ViT-G/14 `048883da…`.
  - **Packed INT4 `fractional_q4` (`Muse-Glimmer-1.5-30B-INT4@a40eef96`, assistant `@1966a87a`):**
    target `75ca9eef…` (`group = 256`, `fractional_offset = true`, `i8_inputs = true` W4A8),
    DFlash-2 `965a1ece…` (`i8_inputs = false` W4A16), ViT-G/14 `ea1c0e94…`.
  - **BF16 (`Muse-Glimmer-1.5-30B@4bc2b405`, assistant `@f8417c12`):**
    target `cf64a5cf…`, DFlash-2 `a133a9f9…`, ViT-G/14 `2a3de10b…`.
- **Evidence ([B4 report](experiments/prem4-muse15-b4/README.md),
  [B5 report](experiments/prem4-muse15-b5/README.md)):**
  - **Chat, reasoning, & tool calls:** `16/16` ATEM 1.5 cases (`basic`,
    `reasoning_low`, `tool_single`, `tool_parallel`) pass across all 4 formats
    with `max_primitive_fallbacks: 0` (`70.15 / 63.05 tok/s` on GGUF,
    `51.46 / 57.61 tok/s` on NVFP4, `48.83 / 46.05 tok/s` on INT4,
    `25.86 / 26.70 tok/s` on BF16). Opt-in 4-bit global KV (`q4_1`, `nvfp4`)
    passes `20/20` needle recall through `1M` context (`212,445` tokens).
  - **GGUF `Q4_K` + DFlash-2 D-142 qualification:** dual-resident interleaved
    ABBA on `spark-b` vs `llmp-llamacpp-reference:20261207` (`--spec-type draft-dflash
    --spec-draft-n-max 16`, `--equiv-bound 0.01`, `greedy_ok = true`,
    `cache_n_violations = 0`, `129/129` generated tokens verified under
    `ignore_eos = true`). Initial `N = 3` (`b5_d142_gguf.json`) returned
    `NOT_QUALIFIED` (`15 faster`, `1 parity`, `2 unresolved` on `c2_1k_decode` &
    `c2_1k_wall`); extending C2/C4 by `+2` disjoint blocks (`b5_d142_gguf_n5.json`,
    `N = 3` C1 / `N = 5` C2&C4) **`QUALIFIED` (`18/18 faster`)**:
    `c1_1k` `1.4531× / 1.4160× / 1.4209×` (`pf / dec / wall`),
    `c1_8k` `1.3629× / 3.0500× / 1.7302×`,
    `c2_1k` `1.4854× / 1.7433× / 1.6887×`,
    `c2_8k` `1.3726× / 1.8504× / 1.5228×`,
    `c4_1k` `1.3590× / 1.6201× / 1.5311×`,
    `c4_8k` `1.3800× / 1.7980× / 1.4723×`.
- **Other quants (rule 11, not approved in `approvals.cc`, D-128):**
  - **Packed INT4 `fractional_q4` + DFlash-2:** vectorized multi-row W4A8/W4A16
    kernels (`decode_affine.cu`, `93.84 TFLOPS` on GB10) cut GB10 `decode_c1` GPU
    time `4.32×` and `decode_c2_c4` `3.00×`, beating `main` in `n = 3` ABBA
    (`b5_abba_int4_vs_base.json`: `17/18 faster`, `1/18 parity`, `1.19–1.37×`
    prefill, `1.72–3.17×` decode). Held out of `approvals.cc` because no external
    reference (`sglang`, `vllm`, `llama.cpp`) loads `fractional_q4`, and formal
    reference-spread D-151 bounds remain open.
  - **QAD NVFP4 + DFlash-2:** runs at `~2,600 tok/s` 8K prefill and `51–67 tok/s`
    C1–C4 decode on GB10 (`b5_abba_nvfp4_vs_base_reverted.json`); held out of
    `approvals.cc` because both `llmp-sglang-reference:20261207` and
    `llmp-vllm-reference:20261207` fail loading packed FP4 `embed_tokens`
    (`RuntimeError: size of tensor a (6656) must match size of tensor b (3328)`).
  - **BF16 + DFlash-2:** in Pre-M4 B6 (`bf16-v3.json`, `n = 5` swap ABBA vs
    `llmp-sglang-reference:20261207`, `gen_tokens = 256`,
    [B6](experiments/prem4-muse15-b6/README.md)), joined `4,096`-row prefill
    (`2,048`-row chunk scoped to `<= 16,384` context / `<= 4` slots), retiled
    BF16 compact MMA + sibling projections, multi-row grouped owner attention,
    fused unweighted Norm+RoPE, two-stage small TopK, and 1-pass softcap closed
    all slower cells (`4 faster, 2 parity, 6 unresolved, 0 slower`:
    `c4_1k_prefill 1.0343×`, `c4_8k_decode 1.0327×`, `c1_1k_decode 1.1392×`,
    `c2/c4` decode `1.0095–1.0580×`, `64/64` 1K greedy / `60/64` near-tie 8K,
    `cache_n_violations = 0`); remains `NOT_QUALIFIED` in `approvals.cc`
    pending tighter decode CIs; vision tower qualification (`2/24` vs strict
    `0.995` cosine threshold in B4) also remains open.

## MiMo-V2.6-Flash-RL EXL3

- **Architecture:** `mimo2` (`spec/mappings/frontier.cc`): 48 layers (9 global
  attention with `D_K=192, D_V=128`, GQA 64/4=16; 39 SWA-128 with sinks, GQA
  64/8=8; partial RoPE `rope_dims = 64`), layer 0 dense + 47 `ffn.moe` layers
  (256 experts, 8 used, sigmoid/noaux_tc routing; `Mimo2Dialect` for `exl3`:
  `attention.value_scale = 1.0`, `moe.route_scale = 128.0` at layer 47).
- **Checkpoint:** `benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5`
  (2.27 bpw EXL3, `mul1` codebook with mixed 2.0/2.5/3.0/4.0/6.0 bpw; 12
  safetensors shards + metadata/tokenizer).
- **Artifact:** v1 `24ee7041f575e0625118c39a40e9bd58a35746974209add1ade316474dda79a5`
  (content `73790337bf8fef78d46332f360e01ebcf5068a4c660b8610d8b9f72730b2d6fe`,
  1,579 tensors, 564 expert arrays) by `llmp import`, pinned in
  `runtime/approvals.cc` (`mimo-v2.6-flash-rl-exl3`: context 8,192, 4 slots).
- **Evidence ([MIMO-EXL3](experiments/m35-mimo-exl3/README.md),
  [MIMO-EXL3-SPEED](experiments/m35-mimo-exl3-speed/README.md)):**
  teacher-forced scores against ExLlamaV3 v1.6.6 (`llmp-exl3-reference:20261103@31246ea7c9a8`)
  pass all 15 comparisons on `short` (1,023 targets, 9/9 PASS under
  `bounds-short.json` `58249655…`) and `depth` (9,215 targets, 6/6 PASS under
  `bounds-depth.json` `3debf8c0…`), and 4-slot contamination passes (`greedy_ok: true`
  at C1/C2/C4). Exclusive speed against ExLlamaV3 v1.6.6 (page cache dropped
  before each server start, medians of 3 repeats after warmup) passes every
  D-085 cell and beats ExLlamaV3 on whole-run wall time: 8K prefill 1,024.1 vs
  890.8 tok/s (1.150×), 8K decode 28.72 vs 30.19 tok/s (0.951×), 8K wall 10.185
  vs 11.286 s (1.108×), 1K prefill 786.4 vs 604.9 tok/s (1.300×), 1K C1 (`speed`)
  29.76 vs 30.99 tok/s (0.960× decode / 1.039× wall), 1K C1 (`batch`) 29.81 tok/s
  (1.034× wall), 1K C2 39.12 vs 42.73 tok/s (0.915× decode / 1.023× wall), 1K C4
  53.26 vs 58.82 tok/s (0.906× decode / 1.027× wall), with `greedy_ok: true` at
  C1/C2/C4 and CUDA graph capture active (`1` graph / `187` replays on 8K; `6`
  graphs / `877` replays on C1/C2/C4; `0` refused). Following the earlier
  post-`caac385e` sweep
  ([audit](experiments/m35-perf-audit/track1-exl3-moe-post-caac385e.md)), Track 2O
  D-142 interleaved ABBA × 4 (`spark`, `t1-moe-exl3-c6502f19-2` @ `c6502f19`,
  `greedy_ok: true`, [qualify report](experiments/m35-perf-audit/track2o-mimo-exl3-qualify.md))
  **QUALIFIED** (`kQualified` in `approvals.cc`, `9/9 faster`, `0 slower`:
  `8k_c1_prefill 1.2004×`, `8k_c1_decode 1.0456×`,
  `1k_c1/c2/c4_decode 1.0504×/1.0595×/1.0226×`, walls `1.1083–1.1473×`).

## Frontier Architectures (GPT-OSS, MiMo-2, Llama 4 Scout, Muse Glimmer)

- **Architectures:** `gpt_oss` (20B/120B MXFP4), `mimo2` (MiMo-V2.6-Flash), `llama4`
  (Llama 4 Scout 17B-16E), `muse_glimmer` (Muse Glimmer 30B), `qwen3next` (80B-A3B),
  `lfm2` (24B-A2B), `minimax_m2` (MiniMax-M2.7), and `cohere2` (Tiny-Aya).
- **Checkpoints:** Pinned GGUF, MXFP4, safetensors, and EXL3 fixtures on `/mnt/llm` (`turboderp/gpt-oss-120b-exl3` and `benthecarman/MiMo-V2.6-Flash-RL-exl3` are now served and approved; see [gpt-oss-120b EXL3](#gpt-oss-120b-exl3) and [MiMo-V2.6-Flash-RL EXL3](#mimo-v26-flash-rl-exl3) above).
- **Status (`Spec & Importer Only`, except gpt-oss-120b, gpt-oss-20b, MiMo-V2.6-Flash-RL EXL3 and Muse Glimmer 30B, which are served: see their sections above):** Tested across synthesis, layout, step graphs, and checkpoint headers;
  real-weight reference output comparisons remain open
  ([frontier report](experiments/m35-gpt-oss-mimo-scout-muse-mappings/README.md),
  [format qualification report](experiments/m35-kernels-and-format-matrix-qualification/README.md)).
  Supports clamped SwiGLU (`swiglu_oai`), separate output gate (`attention.dense`), expert bias
  and router bias on `softmax_topk`, and unweighted QK-norm.
- **Llama 4 Scout 17B-16E (F7a, 2026-11-15; text decoder, served from the `UD-Q4_K_XL` GGUF):** it
  imports and runs on the existing mapping (chunked window-8,192 attention, NoPE layers with
  temperature tuning, top-1 sigmoid routing, shared expert). Quality passes against llama.cpp v0.6.0 on
  the same file: ten comparisons (short and past-the-chunk depth, five reference geometries) inside bounds
  taken from llama.cpp's own spread, re-run on the final tree. Speed against llama.cpp on the same Spark
  is better or within D-085 in every cell: 8K/32K prefill +40%/+27%, 8K/32K decode +14%/+11%, C1-C12
  between +4% and -3%. Two fixes made that possible: the chunked layers read only their own chunk, and
  the decode kernel rule was corrected for a GQA ratio of 5. One C4 request parts from its solo run at a
  1.6-nat margin (batch-size arithmetic, I2; the contamination check passes). The NVFP4 (ModelOpt) checkpoint imports and passes quality by truth
  (F7b: native's mean |dNLL| against a float32 forward of its dequantized weights is 0.015, vLLM's
  W4A4 0.28-0.30), but it is **not served**: every speed cell fails D-085 against vLLM (8K prefill
  -83%, decode -27%, C4 -48%; the fused NVFP4 grouped MoE path does not form: the importer splits gate_up and the shared expert is ungated).
  F7c (2026-11-16) forms it (stacked gate_up, input-scaled routing, ungated shared expert on the
  grouped W4A4 GEMM) and runs the declared dense linears on the dense W4A4 GEMM; re-gated by truth
  (native 0.18/0.20 mean |dNLL|, vLLM 0.28-0.30). Speed on spark-b against vLLM v0.33.0 (vLLM's
  C1/C2/C4 re-run that day 17.7-18.3/30.1-30.2/46.3-46.4, 8K prefill and decode F7b's
  2960-3035 and 18.49-18.81): 8K prefill 1722-1742 tok/s (-42%), 8K decode 18.13-18.34 (pass),
  C1 18.58 (pass), C2 26.86 (-11%), C4 31.34 (-32%); still **not served** (C2, C4 and prefill fail
  D-085), against F7b's native 502 / 13.59 / 13.9 / 19.7 / 24.7. F7d (2026-11-17, spark, vLLM
  same day): C4 36.9-37.5 (vLLM 46.2-46.6, fail), C2 27.7-28.4 (29.6-30.5, at the line), C1 and
  8K decode pass, 8K prefill 1745-1761 (2894-3064, fail): still open
  ([F7d report](experiments/m35-f7d-llama4-nvfp4-batched/README.md)). F7e (2026-11-18, spark-b,
  vLLM same day): C4 39.4-40.2 (vLLM 46.5-46.8, fail at 0.94 of the line), C2 28.4-28.8 (29.7-30.7,
  pass), 8K prefill 1758-1779 (2938-3110, fail): still open
  ([F7e report](experiments/m35-f7e-llama4-nvfp4-small-m/README.md)). Vision tower:
  P3b-2. [F7a report](experiments/m35-f7-llama4-scout/README.md),
  [F7b report](experiments/m35-f7b-llama4-nvfp4/README.md).
  The GGUF is approved in `runtime/approvals.cc` (APPR, 2026-11-20: `llama-4-scout-17b-16e-instruct-ud-q4_k_xl`, artifact `9f2cbb61…`, envelope 32,768 context and twelve owners as the speed cells measured; quality was checked to about 10K tokens (the depth set), 32K on speed only; the one C4 greedy parting is an accepted tie-break, not a quality failure). Re-gated on that artifact: the short set passes in all five llama.cpp geometries, 8K prefill +66-70% and decode +15-17% over llama.cpp (README section 6).

## AWQ, GPTQ and compressed-tensors Models

- **Formats:** 4-bit and 8-bit groupwise asymmetric and symmetric pack-quantized checkpoints,
  with static `g_idx` order (`split`) or act-order `g_idx` (GPTQ `desc_act`, compressed-tensors
  `actorder: group`; `permuted_split`, D-133).
- **Checkpoints:** AWQ (`quant_method: "awq"`, `version: "gemm"`), GPTQ (`quant_method: "gptq"`,
  `bits: 4 | 8`), and `compressed-tensors` (`nvfp4-pack-quantized`, `pack-quantized` with
  symmetric midpoint zeros synthesis).
- **Model-level (F11 part 1, 2026-11-13):** Llama 3.3 70B in the three formats runs on the dense
  decoder; quality and speed against vLLM and an FP32 truth are in the
  [F11 report](experiments/m35-f11-llama33-70b/README.md). **Served since F11-4 (2026-11-18):**
  approved in `approvals.cc` (`llama-3.3-70b-instruct-awq`, `-gptq`, `-w4a16`: source receipts,
  inventories and spec digests of artifacts `951cb3a2…`, `b1e4f095…`, `3b4e4a8a…`; envelope the
  gates', 10,240 context and four owners; GPTQ and compressed-tensors re-imported with one stored
  input order for gate and up, C4 0.943/0.941 of vLLM; [F11-4 report](experiments/m35-f11-4/README.md)). GPTQ and
  compressed-tensors, and since F11-2a AWQ, are quality-qualified; since F11-3 (2026-11-17) they
  are speed-qualified too: C4 0.939/0.921/0.923 of vLLM (AWQ/GPTQ/compressed-tensors), C1, C2
  and 8K decode 0.93 to 0.95, prefill 1.04 to 1.06 ([F11-3 report](experiments/m35-f11-3/README.md);
  C1/C2 since [F11-2d](experiments/m35-f11-2d/README.md), prefill since F11-2a's
  `llmp.decode.dequant_gemm.affine.*`, [report](experiments/m35-f11-2a/README.md)). **D-142
  performance-qualified (AWQ, 2026-11-25):** `llama-3.3-70b-instruct-awq` (`kQualified`) passes
  all 8/8 cells (`faster`, `1.0052×–1.0428×`, `greedy_ok=true`, `cache_n_violations=0`) against
  `vLLM v0.33.0` in `n=4` interleaved ABBA `affine-wave-abba1` ([Track 2 AWQ qualification
  report](experiments/m35-perf-audit/track2-affine-wave-qualify.md)).
  **D-142 performance-qualified (W4A16, 2026-11-28):** `llama-3.3-70b-instruct-w4a16` (`kQualified`,
  Track 2AY `PermuteBf16InputKernel` + BF16 I/O + balanced `8×1024` `DequantGemmSlice`) passes all
  **8/8 cells reproducibly `faster`** (`prefill_8k 1.2024×`, `decode_8k 1.0185×`, `c1/c2/c4_decode
  1.0167×/1.0160×/1.0130×`, `c1/c2/c4_wall 1.0062×/1.0169×/1.0582×`, `greedy_ok=true`,
  `cache_n_violations=0`, `91.8–94.0%` sustained GB10 LPDDR5X BW) against `vLLM 0.1.dev20073` in
  `n=4` swap ABBA `cb8f45b3-abba-llama70b` on `spark-b`
  ([Track 2AY W4A16 qualification report](experiments/m35-perf-audit/track2ay-llama70b-w4a16-qualify.md)).
  **D-142 performance-qualified (GPTQ, 2026-11-28):** `llama-3.3-70b-instruct-gptq` (`kQualified`,
  Track 2AY `PermuteBf16InputKernel` + BF16 I/O + balanced `8×1024` `DequantGemmSlice`) passes all
  **8/8 cells reproducibly `faster`** (`prefill_8k 1.1997×`, `decode_8k 1.0231×`, `c1/c2/c4_decode
  1.0175×/1.0152×/1.0109×`, `c1/c2/c4_wall 1.0083×/1.0168×/1.0563×`, `greedy_ok=true`,
  `cache_n_violations=0`, `91.6–94.1%` sustained GB10 LPDDR5X BW) against `vLLM 0.1.dev20073` in
  `n=4` swap ABBA `cb8f45b3-abba-gptq` on `spark`
  ([Track 2AY GPTQ qualification report](experiments/m35-perf-audit/track2ay-llama70b-gptq-qualify.md)).
  NORMW-2 (2026-11-20): the three artifacts re-imported under the same IDs with their 161 norms widened to F32
  (contents `7f235cdb…` compressed-tensors, `d173eebd…` AWQ, `7107b5f8…` GPTQ; spec digests unchanged, so the pins above hold),
  dumps byte-identical to the earlier imports, AWQ 8K prefill and C1/C2/C4 0.997-1.001x
  ([report](experiments/m35-normw-2/README.md)).
- **Status (Llama 3.3 70B in the three formats served; other checkpoints `Spec & Importer Only`):** Importer unpacks codes, scales, and zero points into canonical `Encoding::kAffine`
  `Layout::kSplit` bytes and executes via `llmp.decode.matrix.affine.split` (from 512 rows `llmp.decode.dequant_gemm.affine.split`, F11-2a). Act-order weights
  import as `Layout::kPermutedSplit` (K sorted by group at import, plus an `input_order` part)
  and decode on the CPU bit-equal to GPTQModel
  ([act-order report](experiments/m35-f11b-actorder-decode/README.md)); the device decoder
  `affine.permuted_split` gathers the input by the order, then runs `affine.split`; on the GPU its row gather of the
  archived act-order modules is bit-equal to GPTQModel (products checked against same-author F64
  sums only, F11b-2); model-level serving against vLLM is F11's
  ([importer report](experiments/m35-awq-gptq-compressed-tensors-import/README.md),
  [symmetric report](experiments/m35-symmetric-pack-and-safe-pickle-import/README.md),
  [format qualification report](experiments/m35-kernels-and-format-matrix-qualification/README.md)).

## Drafter Pipeline Families

- **Families:** `EAGLE-3` (`kEagle3`, `kMistralEagle`, `kCohereEagle`), `kGemma4Assistant`,
  `DFlash` / `DFlash2` (`kDFlash`, `kDFlash2`, `kDFlashLaguna`), `LiLiCorr`, `kMuseGlimmerAssistant`.
- **Checkpoints:** All 15 archived drafter checkpoints on `/mnt/llm`.
- **Status (`DFlash2 for Qwen3.8-27B: served, D-gate passed. EAGLE-3: drafter mapping that composes onto its target; not yet served or qualified. LiLiCorr: refused, math not implemented`):**
  - **DFlash2** (`Dflash2GgufMapping`, `Dflash2HfMapping`, `src/spec/mappings/drafters.cc`; [D-gate](experiments/m35-qwen38-27b-dflash2/README.md)):
    - Checkpoints: `ggml-org/Qwen3.8-27B-GGUF@71bc7b62`'s `dflash-Qwen3.8-27B-{Q4_0,Q8_0,BF16}.gguf` (v1 `da314b5c…`, `42afd34c…`, `64cef49e…`) and `z-lab/Qwen3.8-27B-DFlash2@50307d4c` (v1 `bcf803f3…`), imported with `llmp import --component dflash2 --target` onto the Q4_K_M target `9bdf990c…`. The Q4_0 is approved (`dflash2-qwen3.8-27b-q4_0`, 262,144 context and twelve slots: draft quality passes against llama.cpp at 32K, 128K and 192K; at 262K the agreement gate and a symmetric quality re-gate failed with native's draft perplexity lower than llama.cpp's, and a one-sided gate against llama.cpp's F32-K/V non-flash-attention truth passes; greedy equality passes at C8 and C12) and published as the pair `qwen38-27b+dflash2`. It is the pair's default drafter within that envelope (C1 1.10× / 1.06× / 1.11× / 1.15× MTP at 32K / 128K / 192K / 262K, C8 1.25× and C12 1.45× at 16K). Long context with more than one slot is unmeasured.
    - Components: `embedding.inject` (the target's streams entering layers 6, 20, 34, 48, 62, `fc`, `enc.output_norm`), five layers of `attention.dense` with an injected cache (a 2,304-cell position ring, window 2,048, non-causal block rows) and `ffn.glu`, both wrapped in conv.dynamic (`components/dynamic_conv.{h,cc}`), the target's head with `head.linear`'s candidate selector (16 candidates, rank 256). A block of 8 rows: the anchor and seven mask rows (`BlockDraft::anchor_row`).
    - Verified against llama.cpp v0.6.0's `draft-dflash` on real target features, teacher-forced: Q4_0 1K PPL −0.46%, mean |ΔNLL| 0.092, 9 hard; Q4_0 8K −0.13%, 0.098, 6 hard; Q8_0 1K −0.35%, 0.057, 4 hard; BF16 1K −0.32%, 0.053, 3 hard; selector walks within the reference's own parting counts; all inside bounds from the reference's own variance. Speculative greedy output equals plain or parts at near ties (36/36). D-142 ABBA `n=4` (`spark` `56f9b8ef-dflash2-abba4-r2` vs `llama.cpp v1.0.0`, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`): **QUALIFIED (`6/6 faster`)** — C1 `28.64–28.72` vs `28.16–28.49` (`1.0118×`, CI `[1.0055, 1.0181]`, 1-sided 95% LB `1.0072×`; wall `1.0816×`), C2 `44.80–44.98` vs `36.07–37.59` (`1.2220×`, wall `1.2601×`), C4 `75.39–75.55` vs `48.53–54.35` (`1.4881×`, wall `1.4196×`).
    - Known divergences: acceptance per depth matches llama.cpp's at depth 1 (0.71) and runs 3–5 points below it at depths 2–4 on these prompts, whose texts part early between the engines; the gap is content, not serving (the three requests with identical text have identical per-request acceptance counts on both engines), and teacher-forced walks accept the corpus tokens equally (1.214 against 1.213). Sampled requests draft the greedy walk as point masses (llama.cpp's DFlash2 behaviour, exact by the q = δ rule); vLLM samples the walk at T > 0 and verifies against its realized-score distributions, so llmpalooza's sampled acceptance is expected below vLLM's (unmeasured). Not run: the transformers checkpoint's draft-logit gate against vLLM (no transformers BF16 target is archived), 8K and serving runs of the Q8_0 and BF16 files, long context with more than one slot, a higher-precision truth at 262K.
  - **EAGLE-3** (`Eagle3Mapping`, `src/spec/mappings/drafters.cc`):
    - It is a drafter-role mapping (stage `eagle3`, MTP draft shape, three target taps from `eagle_aux_hidden_state_layer_ids`, entering streams as vLLM's `_maybe_add_hidden_state(.., i + 1, ..)`) that `ComposeDrafter` composes onto a gpt-oss target.
    - Importing it without `--target` refuses (`Rule::kUnsupported`, "drafter import requires --target"). With a target, the import stops at the component contract ("stage eagle3 drafting protocol disagrees with its state/taps/injection"): `embedding.eagle3` declares no target-written feature input yet, so no EAGLE-3 artifact is produced.
    - Its token embedding is the target's, bound by stage. `embed_tokens.weight` in a drafter checkpoint (MiniMax-M2.7 EAGLE-3) is refused until a MiniMax target mapping exists; it is never replaced by the target's.
    - YaRN `rope_scaling` maps through the shared RoPE parameters. `rope_scaling.truncate: false` is still refused by this mapping; since F4 the shared RoPE has an unrounded form (`yarn_truncate`) it could carry. The archived gpt-oss Eagle3-v3 states `truncate: false`, so it does not import until that is built (`tests/unit/drafter_pipeline_test.cc` `ArchivedEagle3ComposesOntoAGptOssTargetAndStopsAtTheEngineContract`).
    - What remains: the engine's multi-tap feature input for `embedding.eagle3`, the draft runner and an approval. There is no reference comparison of its numerics yet (D-gate in the blueprint).
  - **LiLiCorr** has no mapping, component or runner. The earlier `conv.dynamic`, `head.lilicorr` and DFlash2 candidate-selector components and the `src/model/drafter_pipeline.*` builders computed formulas that are not upstream's and were removed in 0c; P2b rebuilt conv.dynamic and the selector from vLLM's `qwen3_dflash2.py` and llama.cpp's `dflash.cpp`. The LiLiCorr checkpoint (`model_type` `qwen3`) is refused at import (`Rule::kUnsupported`, "no complete normalization table for this source").
  - `tests/support/drafter_pipeline.*` keeps only config and safetensors-header inspection and plain CPU helpers; none is a reference for a served model.
  - MTP and DSpark/block drafters run in production `Llm` cascades (`src/runtime/llm_execution.cc`).

## Multimodal Vision and Audio Encoders

- **Encoders:** `Qwen3-VL`, `Gemma 4 Vision & Audio Conformer` (`Gemma 4 E4B-it` audio
  carrier at 16 kHz / 128 mels / 30 s windows, `/v1/audio/transcriptions`), `SigLIP`,
  `Llama 4 Tiles`, `Pixtral`, `DeepSeek V4 Vision-Exp` (N-layout), `Qwen3-Omni`, and
  `EmbeddingGemma-2` (`google/embeddinggemma-2`).
- **Gemma 4 E4B audio (slice P4, first part, in review):** the conformer tower (gemma4a) of
  `unsloth/gemma-4-E4B-it-GGUF@bfc15c38…` `mmproj-BF16.gguf` imports with `--component audio`
  (`spec/mappings/audio_conformer.cc`) and runs as an encoder stage, within transformers'
  BF16-vs-F32 spread on every 30 s window of four clips and their concatenation (rel RMS 0.0019–0.0053 against bounds
  0.0079–0.033), the host's WAV decode and log-mel features of 16 kHz clips included; audio at
  other rates goes through the resampler, whose tower-row gate is separate and provisional (v2,
  [report](experiments/m35-p4-audio/README.md)). **Served (slice P4b), with one accepted
  exception:** chat `input_audio` and `/v1/audio/transcriptions` with E4B's approved decoder
  (F16e, X3) and its tower, gated against transformers and llama.cpp mtmd on main with X3's
  fix. Every WER gate passes (`bounds-p4b.json`, `bounds-p4b2.json`: 16 kHz and 24/44.1/48 kHz
  input, regenerated, batched, follow-up, the 41.5 s clip), as do the 16 kHz scores, restored and
  continued turns and the resampled-score re-gate (`bounds-p4b3.json`): the resampler's quality
  12 of 12, the model path 11 of 12. **Accepted exception** (orchestrator, 2026-11-07): the
  card prompt's teacher-forced score on library at 44.1 kHz fails its pre-registered bound
  (0.00488 against 0.00253). That bound is one BF16 run's spread, an outlier beside its sibling
  rates (0.0107, 0.0132); the input passes the short prompt and bounds-p4b2's soxr HQ truth,
  and every WER gate and resampler check passes. It is recorded as failed, not re-gated
  ([report](experiments/m35-p4-audio/README.md#p4b-the-e4b-decoder-with-its-audio-tower)).
- **Gemma 4 E4B image + audio (slice AUDIO-3):** the mmproj's vision tower beside its audio
  tower in one model (`encoder` an array; one encoder a media kind), gated against
  transformers on ten image+clip turns ([Gemma 4 E4B](#gemma-4-e4b-and-e2b),
  [report](experiments/m35-audio3/README.md)).
- **Status of the others (`not implemented`; scheduled, P3b-2/P5/AudioG/embeddings item):** no other encoder or embedding component,
  mapping or runner exists besides the vision towers (P3a; E4B's, AUDIO-3) and E4B's audio tower. Slice 0g removed the earlier fragment graphs (one Gemma 4 vision layer without its 2D RoPE
  or pooler, and the EmbeddingGemma-2 pooling head), whose expected values had no generator. The
  earlier rounds' audio host preprocessing (WAV windowing, log-mel) is test support
  (`tests/support/audio_pipeline.{h,cc}`) and is not checked against HF's feature extractor.
  Chat media intake is wired on `/v1/chat/completions`; media parts are served for the models with a
  tower (P3a, P3b-1b, P1c images, P4b audio, P5b video) and refused with `400` for the rest
  ([vision report](experiments/m35-vision-towers-and-multimodal-encoders/README.md),
  [audio report](experiments/m35-audio-intake-and-windowing/README.md),
  [EmbeddingGemma report](experiments/m35-embeddinggemma2-assessment/README.md)).

## Decision Models over Jev /v1/systemone

- **Models:** `Cloudflare/clef`, `Cloudflare/clef-flash`, `Cloudflare/clef-omni`.
- **Images (slice P1c, in review):** with `encoder =` the repository's BF16 mmproj
  (`clef-vision` `810bbcce…`, `clef-flash-vision` `c85750c2…`), records take `images`
  placed as upstream's `encode_record` does (records equal upstream's on every arm). Per
  [P1c](experiments/m35-p1c-clef-images/README.md): every image case of all six arms passes
  against upstream and llama.cpp, solo and batched. Clef BF16's truth is upstream with a
  float32 tower and TF32 off; the native tower equals transformers' float32 tower stage by
  stage. Owed to P1: the text-only record on Clef-Flash Q8_0 (main's Q8_0 text path, 0.0094
  from upstream against llama.cpp's 0.0023) and the TF32-off re-gate of the fp32 truths. The fit is llama.cpp mtmd's (8 to 2,304 cells, letterboxed),
  not upstream's processor (64 to 16,384 cells, stretched): equal only for 32-aligned images
  of 64 to 2,304 cells. Clef-Flash's image records take 1.3 to 1.6 times the references'
  time (D-085 failed; open item P1c). The re-imported backbones (`rope_sections`): Clef-Flash BF16
  `70ed76f2…`, Q4_K_M `bbe14d4d…`, Q8_0 `02a18a51…`; Clef BF16 `10f14b5a…`, Q4_K_M
  `ee2e70af…`, Q8_0 `ef71cc10…`.
- **Status (Clef-Flash and Clef served; Clef-Omni not served):** `POST /v1/systemone`
  answers through `EngineDecision` (slice P1): the head is decision-head components
  (`src/components/decision_head.cc`) composed by `src/spec/mappings/clef.cc` over the
  qwen35/qwen38 backbone, imported with `llmp import <release> --decision-backbone ID` (the
  BF16 release's `joint_head.safetensors`, or the GGUF's own `decision.*` tensors).
  Measured on the final tree (jobs `p1-r2-gpu`, `p1-r2-http`,
  `tests/unit/decision_serving_gpu_test.cc`,
  [P1 report](experiments/m35-p1-clef-decision/README.md)): the native record equals
  upstream `encode_record` on 6 Jev requests; per-option probabilities, worst against the
  bound from the reference's own variance: Clef-Flash BF16 0.0042 (0.0092, upstream over
  transformers float32), Q4_K_M 0.0193 and Q8_0 0.0058 (bounds-v4: per request, twice llama.cpp's own spread over five of its runs, CPU vs CUDA included, floor 1e-3; registered after v2's 0.0054 failed Q8_0, an accepted exception, and after v3's pooled result) against
  llama.cpp v0.6.0's own `/v1/systemone` on the 5 requests it renders as upstream does;
  Clef BF16 0.0074 (0.0137, upstream over transformers BF16; float32 does not fit a
  Spark), Q4_K_M 0.0052 (0.0141) and Q8_0 0.0026 (0.0157) against llama.cpp. Ragged
  batches of 2 and 4 keep every member within its bound against the reference. A
  request is bit-equal beside a peer of other content at the same lengths, and no state
  outlives a request. Concurrent HTTP requests to one model run as one batch, and each
  member's record is prepared and refused alone.
  - **Joined prompt chunks** (slice J1c, [report](experiments/m35-j1c-qwen35-joined-adopt/README.md)):
    the backbone's prompt chunks join, at most 2,048 rows a joined step. A batch of 4
    takes 0.69 to 0.85 of the time of its records in turn: Flash BF16 0.405 against
    0.573 s, Clef BF16 1.231 against 1.788 s (medians of five, alternated).
  - **Three accepted exceptions (2026-11-05):**
    - Clef-Flash Q4_K_M request 2 joined is 0.00215 from llama.cpp, against 0.00205
      alone (owner).
    - A request beside peers of other lengths is no longer required bit-equal: a
      product's numerics follow the step's rows (owner).
    - `|batched − solo|` is printed, not gated (orchestrator). Joined, Clef Q4_K_M
      request 4 is 0.0327 from its solo answer, against the old 0.0141; it is 0.0284
      from upstream, within its 0.0425 bound.

  **Approvals (APPR, 2026-11-20):** no Clef or Clef-Flash backbone has an `approvals.cc` entry (only their vision
  towers do); they serve through D-119's direct structural admission. An entry needs a recorded speed measurement
  against the named comparator that passes D-085: Clef BF16 and Clef Q4_K_M/Q8_0 are within 7% of their references,
  Clef-Flash BF16 within 2%, but **Clef-Flash's Q4_K_M and Q8_0 are 11-16% slower than llama.cpp at 142-258-token records**
  (open, plan.md P1), so those two cannot be approved yet; the other four need only their entries (decision backbones
  take `--decision-backbone` imports; the entries pin the re-imported backbone artifacts) and are scheduled under APPR.
  TypeSafe's Python 0.7.2 and JS 0.6.0 SDKs work
  unmodified. A decision model's context defaults to twice its record's `max_length`
  (32,768 for Clef/Clef-Flash; capped to trained 65,536 for Clef-Omni); an explicit 262,144
  refuses at setup in the D256 vector attention. **Clef-Omni** (`Cloudflare/clef-omni@0db1cd26`,
  [P1b report](experiments/m35-p1b-clef-omni/README.md)): its `qwen3_omni_moe` text thinker
  backbone (`adf42f4c…`), joint head (`b5473a25…`), and `clef_omni_decision` composition
  (`c8b33a3c…`) import and run end-to-end on GB10 (`p1b-clef-gpu3`, `--gpu` exclusive),
  matching upstream `encode_record` token-for-token, top-1 decisions on all 6 Jev requests
  (12 questions), bit-equal repeatability across 8 ragged batch compositions, zero cross-owner
  leak, zero retained live state, and 1.90× joined batching speedup (0.875 s vs 1.664 s alone,
  1.55× faster than upstream's unbatched 1.353 s sum). **Open (not yet served/approved):**
  cases 1, 3, and 4 exceed the pre-registered `0.015` bound (`0.0192`, `0.0609`, `0.0286` vs
  upstream BF16; 128-expert top-8 MoE BF16 sensitivity, upstream BF16 variance basis not yet
  measured), solo prefill is 1.19–1.82× slower than upstream PyTorch BF16 (0.364–0.982 s vs
  0.306–0.540 s), and its DeepStack vision and audio encoders are not yet wired (`/v1/systemone`
  refuses `images`, `audio`, and `videos` with `400`). The head
  oracle remains test support (`tests/support/clef_head_oracle.{h,cc}`) and the
  components also match its golden on the three real heads
  (`DecisionHeadTest.RealCheckpointMatchesUpstreamJointSchemaHead`)
  ([clef head report](experiments/m35-clef-decision-head-and-execution/README.md),
  [I2 hidden export](experiments/m35-i2-hidden-export/README.md),
  [Jev API report](experiments/m35-jev-systemone-api/README.md)).

### Nemotron-3.5-Decision-8B (M3.11 step 0, `kQualified` in `src/runtime/approvals.cc`)

| Checkpoint | Approval Name | Host / Run | `c1_distinct` | `c2_distinct` | `c4_distinct` | `c4_shared` | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcf` | `nemotron-3.5-decision-8b-bf16` | `spark-b` `m311-b3b-abba2` | `1.136×` | `1.222×` | `1.270×` | `2.507×` | `/v1/systemone` `n=3` ABBA vs fastest PyTorch BF16 (`flex_attention`/`flash_attention_2`/`sdpa`): 11/11 `faster` (`1.1355–5.8725×` e2e, `1.1038–5.7907×` `model_ms`), 0/69 flips (`worst |dp|=0.0143`), `max_context=25,344` (`prefill_chunk=32,768`), [report](experiments/m311-0-nemotron-decision/README.md) |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d` | `nemotron-3.5-decision-8b-nvfp4` | `spark-b` `m311-b3b-abba2` | `2.410×` | `2.455×` | `2.502×` | `4.483×` | `/v1/systemone` `n=3` ABBA vs fastest PyTorch BF16: 11/11 `faster` (`1.6282–10.6890×` e2e, `1.6218–10.5401×` `model_ms`), 11/11 `faster` vs `llmp` BF16 (`1.4310–2.1222×`); GB10 `W4A4+W8A8` (`0` `noul`/`choice` flips, `1` `score` flip on bimodal `q09_financial_risk`), `sm_89` `W4A16+W8A8` & `sm_86` `W4A16+W8A16` NVFP4-only (`0` `noul`/`choice` flips, `69/69` & `63/63`), `max_context=25,344` (`prefill_chunk=32,768`), [report](experiments/m311-0-nemotron-decision/README.md) |

## Media Generation and Speech Models

- **Pipelines:**
  - `Qwen-Image-2.1` & `Ming-Image-0.1-Design`: `Qwen-Image-2.1` generation (`n` images, seeds base + i)
    runs end-to-end through `NodeBackend::GenerateImages`, `/v1/images/generations`,
    `/sdapi/v1/txt2img`, and chat `message.images` (while `/v1/images/edits` and `/sdapi/v1/img2img`
    are parsed at the HTTP layer and explicitly refused by
    `NodeBackend::GenerateImages` until edit diffusion execution is wired).
    `Ming-Image-0.1-Design` (`ming-image-0.1-design`, `be69bc1c…`, 5-component RGBA pipeline,
    [P7b-Ming](experiments/m35-p7b-ming/README.md)) is approved and D-142 **`kQualified`** in
    `ImageApprovals()`: `1024²` RGBA PSNR `30.13 dB` / cos `0.9993` vs PyTorch/diffusers
    (`c8c-ming-qgate1`), solo warm `1.121×` faster at `512²` (`4.489 s` vs `5.033 s`) and `1.155×`
    faster at `1024²` (`17.137 s` vs `19.799 s`), true same-prompt (`n=2/4`, `42.98 dB`) and
    cross-bucket mixed-prompt (`n=2`, `42.76 dB`) batching `1.092×–1.116×` faster/img.
  - `LTX-2.5` & `MiniMax-H3` (served on `/v1/videos`; not yet in `approvals.cc`):
    both video diffusion pipelines are implemented and served end-to-end on `/v1/videos`
    (async `VideoJobStore` with `RequestMemory` MP4 accounting and `499 → kCancelled` lifecycle):
    - `LTX-2.5` (`9d0e3a36…`, GB10 `c8g-ltx25-i2v-gb10`): T2V (`20.35 dB` PSNR / `0.9519` SSIM / `2.74 s`),
      VAE encoder (`cos 0.999965`), and raw-image I2V (Frame-0 `45.57 dB`, 9-frame mean `30.54 dB` PSNR /
      `0.9846` SSIM, `257 KB` MP4 in `3.06 s`). Full joint audio+video branches, audio-to-video
      cross-attention, and audio vocoder are carried to M3.8.
    - `MiniMax-H3` (`4650d632…`, GB10 `p8-minimax-gpu11` & `c8h-vae-enc-gb10-final`): 22-frame T2V
      (`24.53 dB` PSNR / `0.9664` SSIM / `0.9962` cos) and 118-tensor `MiniMaxH3VideoEncoder3d`
      (`cos 1.0` / `rms 0.00075` single & tiled) wired into FL2VA DiT conditioning for raw-image I2V.
    - Both output RGB-only MP4s (`EncodeMp4Rgb8WithPcm16` standalone ISO-BMFF audio muxer is
      implemented and unit-tested, awaiting audio VAE wiring; MiniMax-H3 eager eviction and audio
      latents are carried to M3.7).
  - Text-to-Speech & Transcriptions (all 8 models approved in `SpeechApprovals()`):
    - `Qwen3-TTS` 12 Hz (`llmp import <checkpoint> --speech-codec <checkpoint>/speech_tokenizer`
      publishes talker, code predictor, and codec as one speech composition; `/v1/audio/speech`
      batches requests): all 5 variants are served and approved — `qwen3-tts-12hz-0.6b-customvoice`
      (`kQualified`, 7/7 `faster` `1.67–1.97×`), `qwen3-tts-12hz-0.6b-base` (`kQualified`, 6/6 `faster`
      `1.11–2.06×`), `qwen3-tts-12hz-1.7b-customvoice` (`kQualified`, `1.14–2.07×`),
      `qwen3-tts-12hz-1.7b-voicedesign` (`kQualified`, 6/6 `faster` `1.29–2.18×`), and
      `qwen3-tts-12hz-1.7b-base` (`kQualified` post-`d2a3e3c2` speech HTTP micro-batch coalesce:
      6/6 `faster`, `c1/c2/c4_inv_rtf` `1.9151×`/`1.5591×`/`1.5307×`, `c2_wall_s` `0.9425×` → `1.4624×`,
      [report](experiments/m37-roofline/qwen3-tts-17b-abba-qualify.md)).
      Reference-audio voice cloning is supported on the Base models (`0.6b-base` and `1.7b-base`)
      via their bound speaker encoder ([m35-p6a-qwen3-tts](experiments/m35-p6a-qwen3-tts/README.md)).
    - `Breeze-TTS-2` (`breeze-tts-2`, `kQualified`, 6/6 `faster` `1.528–2.772×`, ABBA × 4 @ `9159009e`,
      0.0% WER, 0 runaways across 192 utterances).
    - `Kokoro-82M` (`kokoro-82m`, `kQualified`, 6/6 `faster` `1.027–1.349×`, ABBA × 3, `0.98366`
      log-STFT cos vs `kokoro 0.9.4`, [report](experiments/m35-perf-audit/track2-kokoro-breeze.md)).
    - `Whisper-large-v3-turbo` (`whisper-large-v3-turbo`, `kQualified` on `/v1/audio/transcriptions`,
      0.0000 WER vs HF across all 6 clips + C2, 7/7 `faster` C1 `1.256–2.091×`, C2 `1.035×`,
      [report](experiments/m35-perf-audit/track2-whisper-c2.md)).
  - MCP Media Server: `llmp mcp-media` exposes image, speech, transcription, and video tools over
    stdio JSON-RPC 2.0, backed by the live `/v1/images/generations`, `/v1/audio/speech`,
    `/v1/audio/transcriptions`, and `/v1/videos` routes (image edits remain refused)
    ([MCP report](experiments/m35-mcp-media-server/README.md)).

## M3.10 Text LLM & Drafter Fleet Qualification Summary (2026-12-12)

M3.10 brought up, paired, optimized (Waves 4A–4H + closeout roofline sweep, `14075e61..fdb5da83`), and ran interleaved D-142 ABBA qualification (`>= 1.000×` prefill and decode separately, `--equiv-bound 0.01`) across the project-validated text LLM & drafter fleet on GB10 (`spark`, `spark-b`), with cross-GPU roofline verification on `sm_86` (RTX 3080 Ti) and `sm_89` (RTX 4080 Super). All 33 newly qualified checkpoints/drafters plus `mtp-gemma-4-26b-a4b-it` (`kUnresolved -> kQualified`) are registered in `src/runtime/approvals.cc` as `kQualified`, and `dspark-nemotron-3.5-lightning-30b-a3b-nvfp4` is registered honestly as `kSlower` on `c4_decode` (`0.940×`; Rule 11).

### Formally D-142 `QUALIFIED` (registered in `src/runtime/approvals.cc`)

| Family / Checkpoint | Approval Name | Host / Wave | pf8k | dec8k | C1 dec | C2 dec | C4 dec | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831` (`Q8_0`) | `lfm2.5-8b-a1b-q8_0` | `spark` W4A | `1.871×` | `1.334×` | `1.786×` | `1.451×` | `1.229×` | `sm_86` plain: `325.8` C1 / `693.5` C4 (`79.6%` BW) |
| `LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF@7ba04ee5` (`F16`) | `dspark-lfm2.5-8b-a1b-f16` | `spark` W1 | `1.990×` | `1.834×` | `1.516×` | `1.520×` | `1.445×` | `sm_86` `+DSpark`: `442.0` C1 / `891.9` C4 (`102.4%` eff. BW) |
| `openbmb/MiniCPM5-2B-GGUF@8ad02b78` (`Q8_0`) | `minicpm5-2b-q8_0` | `spark` W1 | `1.252×` | `4.927×` | `4.144×` | `4.066×` | `1.646×` | `sm_86` plain: `221.8` C1 / `674.0` C4 |
| `magnitudedev/MiniCPM5-2B-DSpark-GGUF@fbc306af` | `dspark-minicpm5-2b` | `spark` W0R | `1.409×` | `2.873×` | `2.800×` | `2.479×` | `2.293×` | `sm_86` `+DSpark`: `517.2` C1 / `1,151.2` C4 |
| `openbmb/MiniCPM5-15B-A2.5B-GGUF@9f0e57b2` (`Q8_0`) | `minicpm5-15b-a2.5b-q8_0` | `spark` W4B | `2.215×` | `1.353×` | `1.847×` | `1.816×` | `1.243×` | New family |
| `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF@fbb7871f` | `dspark-minicpm5-15b-a2.5b` | `spark` W4A | `2.302×` | `1.953×` | `1.696×` | `2.190×` | `1.338×` | Paired with `minicpm5-15b-a2.5b-q8_0` |
| `ibm-granite/granite-4.2-8b-GGUF@40810e10` (`Q8_0`) | `granite-4.2-8b-q8_0` | `spark` W0R | `1.452×` | `1.238×` | `2.224×` | `1.867×` | `1.438×` | `sm_86`: `2,528.6` pf / `81.4` C1 (`85.5%` BW) / `264.9` C4 (`70.1%` BW) |
| `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00` | `gemma-4-26b-a4b-nvfp4` | `spark` W4E | `1.147×` | `2.621×` | `3.112×` | `2.350×` | `1.407×` | Already in `approvals.cc`; re-qualified in M3.10 |
| `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a` | `gemma-4-31b-it-nvfp4` | `spark` W4E | `1.308×` | `1.895×` | `2.532×` | `3.193×` | `2.245×` | Already in `approvals.cc`; re-qualified in M3.10 |
| `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48` (`Q8_0`) | `gemma-4-26b-a4b-it-q8_0` | `spark` W4A | `2.099×` | `1.997×` | `1.763×` | `1.778×` | `1.217×` | Gemma 4 fleet (13/13 `QUALIFIED`) |
| `google/gemma-4-26B-A4B-it-assistant@6e5aaaf4` | `mtp-gemma-4-26b-a4b-it` | `spark` `98cc8ae2` | `1.778×` | `1.067×` | `1.680×` | `1.564×` | `1.138×` | **Resolved M3.7 `kUnresolved -> kQualified`** (5/5 blocks, 8/8 `faster`) |
| `unsloth/gemma-4-31B-it-GGUF@c1ac76e9` (`Q8_0`) | `gemma-4-31b-it-q8_0` | `spark` W0 | `1.620×` | `2.300×` | `5.235×` | `5.274×` | `2.503×` | Gemma 4 fleet |
| `unsloth/gemma-4-31B-it-GGUF@c1ac76e9` (`MTP Q8_0`) | `mtp-gemma-4-31b-it-q8_0` | `spark` W4G | `1.611×` | `1.174×` | `1.797×` | `1.790×` | `1.144×` | Paired with `gemma-4-31b-it-q8_0` |
| `google/gemma-4-12B-it-qat-q4_0-gguf@29d09777` | `gemma-4-12b-it-qat-q4_0` | `spark` W0 | `1.107×` | `3.548×` | `3.040×` | `4.097×` | `2.174×` | Gemma 4 fleet |
| `unsloth/gemma-4-12b-it-GGUF@fc034cff` (`Q8_0` + `MTP`) | `gemma-4-12b-it-q8_0` / `mtp-gemma-4-12b-it-q8_0` | `spark` W4E/W4F | `1.416×` / `1.398×` | `2.140×` / `1.500×` | `1.661×` / `1.193×` | `2.365×` / `1.293×` | `1.664×` / `1.250×` | Target + MTP qualified |
| `unsloth/gemma-4-E4B-it-GGUF@bfc15c38` (`Q8_0` + `MTP`) | `gemma-4-e4b-it-q8_0` / `mtp-gemma-4-e4b-it-q8_0` | `spark` W4F/W4G | `1.314×` / `1.384×` | `2.934×` / `1.808×` | `5.807×` / `2.254×` | `5.196×` / `2.312×` | `2.025×` / `1.192×` | Target + MTP qualified |
| `unsloth/gemma-4-E2B-it-GGUF@0314792d` (`Q8_0` + `MTP`) | `gemma-4-e2b-it-q8_0` / `mtp-gemma-4-e2b-it-q8_0` | `spark` W4F | `1.190×` / `1.318×` | `2.337×` / `1.202×` | `8.337×` / `2.888×` | `5.043×` / `2.437×` | `1.458×` / `1.216×` | Target + MTP qualified |
| `ggml-org/Clef-Flash-GGUF@4a192915` (`Q8_0`) | `clef-flash-q8_0` | `spark-b` W4B | — | — | `1.179×` | `1.115×` | `1.083×` | `/v1/systemone` ABBA vs `llama.cpp b13043` |
| `ggml-org/Clef-GGUF@63840a1a` (`Q8_0`) | `clef-q8_0` | `spark-b` W4G | — | — | `1.025×` | `1.093×` | `1.086×` | `/v1/systemone` `n=5` ABBA (after RE-096 fix) |
| `Cloudflare/clef-2@0fe0dd34811ce7402715d7f37ea48ae3147394df` | `clef-2` | `spark` `clef2-sys1-verify6` | — | — | — | — | — | `/v1/systemone` `kQualified` by default: 6/6 canonical requests sane, `377.8 ms` mean, `69.70 GiB` resident (PyTorch reference OOM-kills on Spark) |
| `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34` (`Q2_0`) | `ternary-bonsai-27b-q2_0` | `spark-b` W0 | `1.191×` | `3.497×` | `7.019×` | `3.585×` | `1.887×` | `sm_86` `PQ2_0` plain: `1,073.0` pf / `78.8` C1 / `240.7` C4 |
| `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34` (`PQ2_0 + DSpark Q4_1`) | `dspark-ternary-bonsai-27b-q4_1` | `spark-b` W4A | `1.185×` | `4.197×` | `7.336×` | `4.875×` | `2.284×` | `sm_86` `+DSpark`: `158.2` C1 (`127.0%` eff. BW) |
| `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` (`Q8_0` `h=15`) | `qwen4-35b-a3b-q8_0` | `spark-b` W4H | `3.454×` | `1.093×` | `1.215×` | `1.377×` | `1.169×` | `h=15` default qualified |
| `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` (`Q8_0 + MTP`) | `mtp-qwen4-35b-a3b-q8_0` | `spark-b` W4H | `3.556×` | `1.320×` | `1.132×` | `1.535×` | `1.830×` | Paired with `qwen4-35b-a3b-q8_0` |
| `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` (`NVFP4` `h=0`) | `qwen4-35b-a3b-nvfp4` | `spark-b` W0 | `1.185×` | `1.246×` | `1.217×` | `1.071×` | `1.052×` | Plain `h=0` qualified (`h=15` C4 wall `0.984×`) |
| `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55` (`NVFP4 + DFlash2`) | `dflash2-qwen4-35b-a3b` | `spark-b` W4H | `1.133×` | `1.572×` | `1.622×` | `1.280×` | `1.088×` | Paired with `qwen4-35b-a3b-nvfp4` |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@5ad37d06` (`IQ3_XXS`) | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | `spark-b` `m310-abba-iq3xxs2` | `2.444×` | `1.518×` | `1.730×` | `1.937×` | `1.210×` | **8/8 `faster` vs `llama.cpp v1.0.0`**; also runs on 16 GB `sm_89` (`141.5` tok/s C1, `2,795` tok/s `pp1950`) via untied `embedding.token` `rows_on_demand` (`882c0771`) |
| `mistralai/Mistral-Small-4-119B-2603-NVFP4@084d6258` (`h=0`) | `mistral-small-4-119b-nvfp4` | `spark-b` `m310-abba-mistral4-h0-b5` | `1.190×` | `1.105×` | `1.109×` | `1.029×` | `1.002×` | 5/5 blocks, `greedy_ok=true`, C4 `222.7 GB/s`, C4 wall `1.003×`; `MXFP4_MOE` retains `kQualified` vs `llama.cpp v1.0.0` (RE-097) |
| `mistralai/Mistral-Small-4-119B-2603-NVFP4` + `eagle@9a8ea22d` | `eagle-mistral-small-4-119b` | `spark-b` W4C (`98cc8ae2`) | `1.145×` | `1.285×` | `1.400×` | `1.384×` | `1.176×` | **8/8 `faster`**, C4 wall `1.041×`; paired with `mistral-small-4-119b-nvfp4` |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` + `LiLiCorr` | `lilicorr-nemotron-3.5-bolt-74b-a9b-24gb` | `spark-b` `m310-abba-bolt-q8-b5` | `1.074×` | `2.797×` | `3.601×` | `1.576×` | `1.084×` | 5/5 blocks, `greedy_ok=true`, C4 wall `1.024×`; paired with `nemotron-3.5-bolt-74b-a9b-24gb` |
| `unsloth/Inkling-2-Mini-GGUF` (`@ea0c79b2`, `@8078d149`) + `DSpark` | `inkling-2-mini-gguf-ea0c79b2` / `dspark-…` & `-8078d149` / `dspark-…` | `spark` W4E | — | — | — | — | — | **`kQualified` by default (RE-097, owner 2026-12-11):** `llama-server b13043` fails with `sm_120a` `NO_DEVICE_CODE` at `mmq.cuh:1496`; GB10 verified `@ea0c79b2` plain `1,964.9` pf8k / `68.6` C4, `+DSpark` `1,935.5` pf8k / `55.5` C4 (`@8078d149 +DSpark` `1,938.9` pf8k / `54.5` C4) |
| `Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF` + `LiLiCorr-GGUF` | `nemotron-3.5-bolt-74b-a9b-24gb-gguf` / `lilicorr-…-gguf` | `spark-b` | — | — | — | — | — | **`kQualified` by default (RE-097, owner 2026-12-11):** `llama-server b13043` fails with `sm_120a` `NO_DEVICE_CODE` at `mmq.cuh:1496` |

### Tracked `kSlower` Entry, Roofline Checks & `ml-drift` Cross-GPU Sweep (Rule 11)

- **`kSlower` — `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` + `DSpark` (`dspark-nemotron-3.5-lightning-30b-a3b-nvfp4`, `spark-b m310-abba-lightning-q6-b5`, 5/5 blocks, `greedy_ok=true`):** `prefill_8k 1.066× faster`, `decode_8k 1.083× faster`, `c1 1.549× faster`, `c2 1.049× faster`, **`c4 0.940× slower`** due to `0.84 ms/step` `DSpark` target-feature tap injection on plain C4 waves. Plain `nemotron-3.5-lightning-30b-a3b-nvfp4` remains `kQualified`.
- **Roofline checks (`SCREEN_ONLY`, already approved targets):**
  - `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54` (`h=15`, `spark` W4F): `2,469.9` pf8k, `16.8` dec8k, `16.9` C1, `27.0` C2, `41.0` C4 (`35.7` C4 wall).
  - `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` (`h=15`, `spark` W4G): `3,524.2` pf8k, `28.5` dec8k, `30.0` C1, `46.5` C2, `71.2` C4 (`59.9` C4 wall).
- **6-model `ml-drift` roofline sweep (`sm_86`, `sm_89`, `sm_121a`; declarative dense `qwen3` mapping `bdb32d84`):**
  - `gemma3:270m`, `gemma3:1b`, `gemma4:12b` (`unsloth Q4_0`), `qwen3:0.6b`, `qwen3:1.7b`, and `qwen3:8b` swept across RTX 3080 Ti (`sm_86`), RTX 4080 Super (`sm_89`), and GB10 (`sm_121a`): `Q40Q51Int8MmaKernel` (`f0f23a0b`) delivers `1.84×–2.07×` vs `ml-drift` on `sm_86` and `113–117 TFLOPS` on `sm_89`; `kQ4_0` `kQ8VectorReduction` (`9c8f1519`) adds `+10.3%` on `qwen3-0.6b-q4_0` (`sm_86`) and `+6.5–7.8%` on GB10; capability-gated `PrefersVectorDecode128` + `FlashAttnVec256Selected` and SM-scaled `Float16Vec256` (`998c483a`) close small-model decode headroom across all 3 GPUs.

## In progress / unqualified (Pre-M4 Stream E6)

Live single-Spark GB10 import, `llmp verify`, and generation smoke pass with
`kUncountedMargin = 6.0 GiB` intact, but **no `PerformanceStatus::kQualified`
entry** exists yet in `src/runtime/approvals.cc`
([E6 report](experiments/prem4-dsv41-e6/README.md)):

| Model | Status | Notes |
| --- | --- | --- |
| `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784b` | Unqualified (live smoke OK) | `84.27 GiB` res / `22.3 GiB` KV / `17.57` d (41t), `17.03` d / `317.1` p (1131t); `.tffp6` added to `StableId` (re-import needed for distinct ID). `tensorfold-native 1.4.0` refuses `deepseek_v41` (no `tfq6`). |
| `TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.00bpw@0332ca7c` | Unqualified (live smoke OK) | `74.83 GiB` res / `31.5–31.8 GiB` KV / `17.76` d (41t), `17.27` d / `327.7` p (1131t); `.tffp6` added to `StableId` (re-import needed for distinct ID). `tensorfold-native 1.4.0` refuses `deepseek_v41` (no `tfq6`). |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c7` | Unqualified (live smoke OK) | `105.40 GiB` res / `0.86–0.93 GiB` KV / `22.04` d (41t, `history_rows=15`, `acc=0.000`), `19.84` d / `410.4` p (1131t, `acc=0.818`). `llmp-exl3-reference:20261207` lacks mixed-K2 fast path (`no_reconstruct=True` fallback coherent at `0.82 tok/s`). |

## Pinned, not run by llmpalooza

Comparators only, for speed and swap time
([baselines](experiments/fast-swap/baselines.md)): llama.cpp's
Qwen3.8 UD-IQ3_XXS GGUF (cross-quantization).
`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` was formerly an external
comparator, but was admitted, imported to v1 `9d322a6d…` (re-imported self-contained as `a1cfd64e…`), and verified on
`spark-b` against TensorFold in M3.5 ([quality](experiments/m35-qwen38-tensorfold-quality-and-mlx/README.md)).
