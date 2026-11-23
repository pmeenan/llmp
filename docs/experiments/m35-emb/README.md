<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice EMB — `google/embeddinggemma-2` & `/v1/embeddings` Verification

## Provenance

- **Host:** `spark` (NVIDIA DGX Spark, GB10, Ubuntu 24.04.5, NVIDIA 580.178.04, kernel 7.0.0-1025-nvidia)
- **Archived checkpoint:** `/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b`
- **Published llmpalooza artifact:** `8a0a721ff16faf3db28f7b723414d3aaddeeb8118a59dac9a8fa97e75652c1fb` (284 weight extents, 0.54 GB read per load; text-only encoder backbone imported from `safetensors`, vision/audio tower prefixes excluded)
- **Independent reference:** `transformers 5.22.1` (`EmbeddingGemma2Model` + SentenceTransformers `1_Pooling` mean + `2_Normalize` L2 with `eps = 1e-12`) in Docker image `llmp-hf-reference:20261103`
- **Reference job (`spark`):** `emb-hf-ref` (ticket 3359, `--gpu-functional --mem 16G`, `rc 0`)
- **CPU unit test jobs (`spark`):**
  - `emb-cpu-test3` (ticket 3428, `--shared --mem 8G`, `rc 0`): `ctest --no-tests=error -j8 -LE "gpu|models" -R "^unit\.(Embedding|ServerTest\.Embeddings|SpecTest|Reference)"` **34/34 passed** (`embedding_test` 7/7, `ServerTest.Embeddings*` 1/1, `SpecTest.*` 13/13, `Reference*` 13/13); standalone `embedding_test` **7/7 passed**; standalone `reference_exec_test` **54/54 passed**
  - `emb-cpu-test2` (ticket 3423, `--shared --mem 8G`): full `api_test` **235/239 passed, 4 skipped** (`the pdf module is not built`, 0 failed)
- **Real-weight GPU verification job (`spark`):** `emb-gpu14` (ticket 3420, `--gpu-functional --mem 24G`, `rc 0` — `embedding_gemma2_gpu_test` **1/1 passed** against `hf_ref_bf16.json` and **1/1 passed** against `hf_ref_f32.json`, including mixed-`dimensions` batched wave and empty/over-length `400` refusals)

## Model Architecture Summary

- `model_type: "embedding_gemma2"`, `text_config.model_type: "embedding_gemma2_text"`
- 24-layer bidirectional stateless encoder (`hidden_size = 512`, `intermediate_size = 2048`, `vocab_size = 262144`, `embedding_dim = 768`, `rms_norm_eps = 1e-6`, `gelu_pytorch_tanh`, `embed_scale = sqrt(512)`)
- 5:1 sliding/full attention schedule:
  - Sliding layers (20): `head_dim = 256`, 4 Q / 2 KV heads, `rope_theta = 10000.0`, bidirectional sliding window `|q - k| <= 512` (`MaskKind::kBidirectional`, `window = 513`)
  - Full layers (5, 11, 17, 23): `head_dim = 512`, 4 Q / 1 KV heads, `rope_theta = 1000000.0`, full bidirectional attention
- Attention uses `q_norm`, `k_norm`, unweighted `v_norm`, `scaling = 1.0`, NeoX RoPE, sandwich pre/post norms
- Projection-only per-layer embeddings (`side.per_layer` with `projection_only: true`): no token-identity lookup table; `per_layer_model_projection` (`[12288, 512]`) * `512^-0.5` + `per_layer_projection_norm` (`[512]`)
- Output head: `language_model.norm` (`[512]`) -> `language_model.embedding_projection` (`[768, 512]`), followed by mean pooling over all token rows, optional Matryoshka truncation (`dimensions`), and L2 normalization (`eps = 1e-12`)
- Tokenization adds both `<bos>` (`2`) and `<eos>` (`1`), matching `AutoTokenizer` defaults (`"Hello world"` -> `[2, 9259, 1902, 1]`)

## Numerical Verification (`emb-gpu14` vs `emb-hf-ref`)

Test prompts:
0. `"Hello world"`
1. `"task: search result | query: What is the capital of France?"`
2. `"title: France | text: Paris is the capital and most populous city of France."`
3. `"title: Cooking | text: Boil water with a pinch of salt before adding pasta."`

### Agreement vs `transformers 5.22.1` (768-d L2-normalized embeddings, 4-prompt batched wave)

| Prompt | vs HF FP32 Cosine | vs HF FP32 Max Abs Diff | vs HF BF16 Cosine | vs HF BF16 Max Abs Diff |
| --- | ---: | ---: | ---: | ---: |
| 0 (`Hello world`) | `0.999995` | `0.000406` | `0.999945` | `0.001667` |
| 1 (`Paris` query) | `0.999998` | `0.000214` | `0.999981` | `0.000811` |
| 2 (`France` doc) | `0.999996` | `0.000360` | `0.999954` | `0.001147` |
| 3 (`Cooking` doc) | `0.999994` | `0.000415` | `0.999910` | `0.001721` |

### Solo vs Batched Parity (4-sequence wave vs 4 solo steps)

| Prompt | Solo vs Batched Cosine | Solo vs Batched Max Abs Diff |
| --- | ---: | ---: |
| 0 | `0.999992` | `0.000437` |
| 1 | `0.999997` | `0.000255` |
| 2 | `0.999992` | `0.000468` |
| 3 | `0.999989` | `0.000691` |

### Semantic Similarity & Matryoshka Truncation

| Pair | llmpalooza (GPU) | `transformers 5.22.1` FP32 | `transformers 5.22.1` BF16 |
| --- | ---: | ---: | ---: |
| `sim(Paris query, France doc)` | `0.814997` | `0.814900` | `0.814603` |
| `sim(Paris query, Cooking doc)` | `0.507164` | `0.507340` | `0.507638` |

Matryoshka truncation (`dimensions` = `512`, `256`, `128`) and a mixed-`dimensions` batched wave (`{768, 512, 256, 128}` in a single `EmbedTokens` GPU wave) verified exact output dimensionality, unit L2 norm (`|norm - 1.0| < 1e-5`), and `cosine > 0.99999` vs full-width batched output on real weights in `emb-gpu14`. Empty (`""`) and over-length (`> max_input_tokens()`) inputs are refused with HTTP `400` (`invalid_input` / `context_length_exceeded`).

## Serving Surface (`/v1/embeddings`)

- Supports single string or array of strings (`input`), `encoding_format` `"float"` (default) and `"base64"` (little-endian IEEE 754 float32), and optional `dimensions` (Matryoshka truncation before L2 normalization).
- Batches both multi-input requests and concurrent HTTP requests onto the shared `ModelRunner` wave via `EmbedBatch` / `EmbeddingBatchCapacity`.
- Refuses non-embedding models on `/v1/embeddings` (`400 invalid_model_type`), refuses embedding models on chat routes (`400 model_not_supported`), and returns `404` for unknown models.

## Speed Gate vs HF `transformers` (`spark-b`, 2026-11-23)

- **Host & jobs (`spark-b`, GB10):**
  - Build: `emb-sp-build3` (ticket 3528, `--shared`, `rc 0`, `llmp` + `llmp-runtime` at `9461a2347209`)
  - Import: `emb-sp-import` (ticket 3538, `--shared`, `rc 0`, published `8a0a721ff16faf3db28f7b723414d3aaddeeb8118a59dac9a8fa97e75652c1fb` to `~/.local/share/llmp/artifacts/`)
  - Exclusive speed gate: `emb-sp-gate3` (ticket 3550, `--gpu`, `rc 0`)
- **Matched arms:**
  - **llmpalooza:** `llmp-runtime` serving `/v1/embeddings` over loopback HTTP (`context = 2048`, `max_slots = 16`, `0.54 GB` resident weights, `3.11 GiB` activation workspace), 3 warmup + 5 timed requests per batch size.
  - **HF `transformers` (`llmp-hf-reference:20261103`):** `AutoTokenizer` + `AutoModel` (`EmbeddingGemma2Model`, `torch.bfloat16` on CUDA) + masked mean pooling + L2 normalize (`eps = 1e-12`) + `.cpu()` with `torch.cuda.synchronize()`, 3 warmup + 5 timed calls per batch size on the same prompts.

| Batch | Tokens | `llmp-runtime` median (min–max) ms | `llmp-runtime` seq/s (tok/s) | `transformers` median (min–max) ms | `transformers` seq/s (tok/s) | Speed ratio (`hf / llmp`) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B=1` | 35 | `4.432` (`4.408–4.860`) | `225.61` (`7,896.5`) | `11.860` (`11.851–12.092`) | `84.32` (`2,951.1`) | **`2.68x`** | PASS |
| `B=8` | 253 | `11.820` (`11.468–12.956`) | `676.84` (`21,405.0`) | `14.887` (`14.507–17.527`) | `537.38` (`16,994.7`) | **`1.26x`** | PASS |
| `B=16` | 393 | `20.078` (`19.673–20.284`) | `796.88` (`19,573.4`) | `18.099` (`16.681–22.633`) | `884.01` (`21,713.5`) | **`0.901x`** | **MISS** |
| `B=32` | 812 | `41.242` (`40.959–46.966`) | `775.92` (`19,688.9`) | `25.512` (`24.533–25.984`) | `1,254.32` (`31,828.4`) | **`0.619x`** | **MISS** |

**Outcome:** Held out of `src/runtime/approvals.cc` per rule 11 (`B=16` at `0.901x` and `B=32` at `0.619x` miss the D-085 `0.909x` floor).

### Hotspot Diagnosis

1. **16-slot wave cap (`B=32`):** `engine::kMaxRequestSlots = 16` (`src/engine/request_cohort.h:50`) caps `EmbeddingModel::batch_capacity()` at 16 segments per `ModelRunner::RunStep` wave (`src/runtime/engine_embedding.cc:157-172`). `B=32` (812 tokens, fitting well inside `context = 2048`) is therefore split into two sequential 16-sequence waves (`20.08 ms -> 41.24 ms`), whereas `transformers` processes all 32 sequences in one batched forward pass (`25.51 ms`). Because embedding models are stateless (no KV cache), packing `> 16` sequences into a single wave does not require 32 KV slots.
2. **Per-wave scaling (`B=8 -> B=16`):** From `B=8` (253 tokens) to `B=16` (393 tokens, +140 tokens), `llmp-runtime` adds `+8.26 ms` (`59.0 us/tok`) while `transformers` adds `+3.21 ms` (`22.9 us/tok`). `llmp-runtime` logs `0 graphs` captured (prefill waves launch ungraphed) and `max_primitive_fallbacks: 384`, `max_available_fast_fallbacks: 384`, `max_missing_numerical_qualifications: 24`.

## Slice `EMB-SPEED` Verification (`spark-b`, 2026-11-23)

### Changes

1. **Fused packed variable-length stateless self-attention (`FusedKind::kStatelessAttention` / `llmp.attn.stateless`):** Generic warp-per-`(row, head)` online-softmax F32 CUDA kernel (`src/kernels/ggml/stateless_attn.cu`, plus direct CPU reference path in `src/kernels/reference/exec.cc`) operating on contiguous `[Kd, H, R]`, `[Kd, Hkv, R]`, `[Vd, Hkv, R]` and one shared per-step `I32 [2, R]` sequence-bounds input (`InputKind::kSequenceBounds`). Eliminates all per-segment host masks, all 384 `kAttention` primitive fallbacks, and all `JoinSegmentOutputs` `Concat` chains across all 24 layers (`max_primitive_fallbacks: 384 -> 0`, `max_available_fast_fallbacks: 384 -> 0`).
2. **Stateless packed waves (`Segment::packed` & `SegmentWork::packed_lengths`):** `EmbeddingModel::batch_capacity()` now returns `max_input_tokens()` (bounded by real context/row budget per D-102 instead of `kMaxRequestSlots = 16`), packing `> 16` stateless sequences into a single target prefill segment with per-sub-sequence RoPE position resets (`0..len-1`) and `[start, end)` attention bounds.

### Provenance & Jobs (`spark-b`, GB10)

- **Workstation CPU unit tests:** `embedding_test` **9/9 passed** (including `EmbeddingPackedWaveTest.PositionsAndBoundsPackMoreThanSixteenSequences` and `EmbeddingPackedWaveTest.StatelessAttentionZeroCrossSequenceContamination` over 20–24 packed sequences), `reference_exec_test` **55/55 passed**, `model_runner_test` **148/148 passed**, `tools/llmp_boundaries.py` **942 files, 0 problems**.
- **Spark build (`spark-b`):** `emb-speed-build3` (ticket 3597, `--shared --mem 20G`, `rc 0` — `llmp-runtime`, `embedding_gemma2_gpu_test`, `embedding_test` 9/9 passed).
- **Q-gate (`spark-b`):** `emb-speed-qgate` (ticket 3606, `--gpu-functional --mem 24G`, `rc 0` — `embedding_gemma2_gpu_test` **1/1 passed** vs `transformers 5.22.1` FP32 and **1/1 passed** vs BF16, including 20-sequence packed wave `cosine > 0.9999`):
  - vs HF FP32: cosine `0.999995`, `0.999998`, `0.999995`, `0.999990` (max abs diff `0.000238`–`0.000682`)
  - vs HF BF16: cosine `0.999965`, `0.999978`, `0.999958`, `0.999938` (max abs diff `0.000939`–`0.001469`)
  - Solo vs batched parity: cosine `0.999985`–`0.999996`; `sim(Paris, France) = 0.814806`, `sim(Paris, Cooking) = 0.507353`.
- **Folded exclusive speed gate (`spark-b`):** `emb-speed-gate3` (ticket 3616, `--gpu`, `rc 0`), artifact `8a0a721ff16faf3db28f7b723414d3aaddeeb8118a59dac9a8fa97e75652c1fb` (`context = 2048`, `max_slots = 16`, `max_primitive_fallbacks: 0`, `max_available_fast_fallbacks: 0`), 3 warmup + 5 timed requests per batch size against `transformers 5.22.1` (`torch.bfloat16`, CUDA) on the exact same prompts:

| Batch | Tokens | `llmp-runtime` median (min–max) ms | `llmp-runtime` seq/s (tok/s) | `transformers` median (min–max) ms | `transformers` seq/s (tok/s) | Speed ratio (`hf / llmp`) | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B=1` | 25 | `3.647` (`3.353–3.780`) | `274.20` (`6,854.9`) | `11.869` (`11.779–12.059`) | `84.25` (`2,106.3`) | **`3.25x`** | **PASS** |
| `B=8` | 225 | `6.024` (`5.783–6.483`) | `1,328.02` (`37,350.6`) | `15.946` (`15.719–17.506`) | `501.69` (`14,110.1`) | **`2.65x`** | **PASS** |
| `B=16` | 448 | `8.542` (`8.221–9.463`) | `1,873.10` (`52,446.7`) | `20.271` (`17.481–21.408`) | `789.30` (`22,100.5`) | **`2.37x`** | **PASS** |
| `B=32` | 896 | `16.805` (`16.283–17.842`) | `1,904.20` (`53,317.5`) | `30.536` (`28.761–31.934`) | `1,047.94` (`29,342.4`) | **`1.82x`** | **PASS** |

**Outcome:** All batch sizes `B=1/8/16/32` PASS D-085 (`1.82x`–`3.25x` faster than `transformers 5.22.1`) with cosine `>= 0.99999` vs HF FP32 and zero primitive fallbacks.
