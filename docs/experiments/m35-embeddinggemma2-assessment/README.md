<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 EmbeddingGemma 2 Assessment, Task Prefix Resolution, Mean Pooling, Projection, and Matryoshka Normalization Report

> **Status (slice 0h, 2026-11-03):** Slice 0g deleted `embedding_pipeline` (the pooling head graph, task-prefix resolution and Matryoshka code) and `tests/unit/embedding_pipeline_test.cc`; their expected values had no committed generator. Only the checkpoint audit in this report stands. No EmbeddingGemma-2 component, mapping or runner exists; embeddings are not implemented (`C8`).

- **Archived Checkpoint:** `/mnt/llm/checkpoints/hf/google/embeddinggemma-2@914f7f89142e33e77833254d9c9b90c3cef7303b`

## 1. Checkpoint & License Verification

- **License:** Verified as `apache-2.0` (`README.md` and repository metadata). Permissive, fully compatible with llmpalooza core.
- **Architecture:** `EmbeddingGemma2Model` with multimodal encoder components:
  - Text: 24 layers, width 512, intermediate size 2048, vocabulary 262144, context length 262144.
  - Vision: 16 layers (`gemma4_vision`), width 768, patch size 16, pooling kernel size 3, default output length 280 tokens.
  - Audio: 12 layers (`gemma4_audio`), width 1024, output projection dims 1536, attention chunk size 12, context left 13, conv kernel 5.
  - Per-Layer Embedding (PLE): `language_model.ple.per_layer_model_projection.weight` `[12288, 512]` (`24 * 512 = 12288`), with per-layer input gate and projection (`[512, 512]`).
  - Output Projection: `language_model.embedding_projection.weight` `[768, 512]`.
  - Multimodal Projections: `embed_vision.embedding_projection.weight` `[512, 768]`, `embed_audio.embedding_projection.weight` `[512, 1536]`.

## 2. Sliding Window & Hybrid Attention Resolution

In `docs/m35-families.md` (lines 78–106), a potential discrepancy was flagged regarding `sliding_window`. Inspection of the published `config.json` confirms:
- `sliding_window = 512` across sliding-window layers.
- A 5:1 hybrid schedule across 24 layers:
  - 20 Sliding Attention Layers: `head_dim = 256`, `num_attention_heads = 4`, `num_key_value_heads = 2`, `rope_theta = 10000.0`.
  - 4 Full Attention Layers (layers `5, 11, 17, 23`): `head_dim = 512`, `num_attention_heads = 4`, `num_key_value_heads = 1`, `rope_theta = 1000000.0`.

## 3. SentenceTransformers Pipeline Architecture

The official embedding pipeline comprises 3 sequential modules (`modules.json`):
1. `0_Transformer` (`models.Transformer`): generates contextual hidden states of shape `[seq_len, 512]`.
2. `1_Pooling` (`models.Pooling`): performs mean pooling over all unmasked tokens (`pooling_mode_mean_tokens: true`, `include_prompt: true`) -> `[512]`.
3. Linear Projection & `2_Normalize` (`models.Normalize`):
   - Linear projection via `language_model.embedding_projection.weight` (`[768, 512]`) maps the pooled 512-d representation to 768-d.
   - Matryoshka truncation: optionally truncates the 768-d vector to supported dimensions `512`, `256`, or `128`.
   - L2 normalization: divides by $\max(\|v\|_2, \epsilon)$ where $\epsilon = 10^{-12}$.

### Task Prefix Resolution
`config_sentence_transformers.json` defines 20 task prompts. The adapter `ResolveEmbeddingTaskPrefix` resolves all of them:
- Search / Query (`Retrieval-query`, `query`, `SearchQuery`, `Retrieval`, `Reranking`, `BitextMining`): `"task: search result | query: "`
- Document (`Retrieval-document`, `Document`, `document`): `"title: <title> | text: "` (or `"title: none | text: "` when empty)
- Code Retrieval (`CodeRetrieval`, `InstructionRetrieval`): `"task: code retrieval | query: "`
- Classification (`Classification`, `MultilabelClassification`): `"task: classification | query: "`
- Clustering (`Clustering`): `"task: clustering | query: "`
- Fact Checking (`FactChecking`): `"task: fact checking | query: "`
- Question Answering (`QuestionAnswering`): `"task: question answering | query: "`
- Semantic Similarity (`STS`, `PairClassification`, `SentenceSimilarity`, `Summarization`): `"task: sentence similarity | query: "`

## 4. Multimodal Token Budget Table

| Modality | Encoder Component | Encoder Output Dim | Projection Tensor | Output Tokens / Dimension |
| --- | --- | --- | --- | --- |
| Text | `embedding_gemma2_text` | 512 | `language_model.embedding_projection.weight` (`[768, 512]`) | 1 pooled embedding (128, 256, 512, 768) |
| Vision | `gemma4_vision` (ViT 16L/768D) | 768 | `embed_vision.embedding_projection.weight` (`[512, 768]`) | 280 soft tokens per image |
| Audio | `gemma4_audio` (Conformer 12L/1024D) | 1536 | `embed_audio.embedding_projection.weight` (`[512, 1536]`) | Variable audio chunk tokens |
| PLE | Per-Layer Embedding | 512 | `language_model.ple.per_layer_model_projection.weight` (`[12288, 512]`) | 24 layers $\times$ 512-d inputs |

## 5. Verification

- `tests/unit/embedding_pipeline_test.cc`:
  - `ResolveEmbeddingTaskPrefixCoversAll20Tasks`: verifies all 20 task prompts and custom title formatting.
  - `MeanPoolHiddenStatesComputesUnmaskedAverage`: verifies masked and unmasked mean token pooling.
  - `ProjectMeanPooledEmbeddingAppliesLinearProjection`: verifies `[768, 512]` linear projection.
  - `TruncateAndNormalizeEmbeddingSupportsMatryoshkaDimensions`: verifies Matryoshka truncation across `768`, `512`, `256`, `128` with unit L2 norm.
  - `CosineSimilarityCalculatesExpectedMetric`: verifies self, orthogonal, and opposing vectors.
  - `InspectEmbeddingGemma2ConfigParsesRealArchivedCheckpoint`: verifies all parameters from the real archived `config.json`.
  - `InspectSafetensorsHeaderAssertsExactKeyShapes`: verifies tensor shapes directly in `model.safetensors` header.
- Static and boundary audits:
  - `python3 tools/llmp_headers.py`: PASSED (0 problems)
  - `python3 tools/llmp_boundaries.py`: PASSED (775 files, 0 problems)
  - `git diff --check`: PASSED (clean)
