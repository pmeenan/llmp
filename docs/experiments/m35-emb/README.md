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
