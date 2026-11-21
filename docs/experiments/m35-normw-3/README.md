<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-3: head-permuted GDN `dt_bias` widens at import; the Qwen-Image gap is elsewhere

Follow-up of [NORMW-2](../m35-normw-2/README.md) (RE-088). Pre-registration, written before any new import
was scored or timed: [prereg.json](prereg.json). Scripts are NORMW-2's ([ident.sh](ident.sh), [speed.sh](speed.sh),
[index_diff.py](index_diff.py), [summarize.py](summarize.py)).

## What changed in the importer

1. `Widenable()` (`src/import/parameter_folds.cc`) accepts an output carrying a `HeadPermutationPlan` when it is a
   rank-1 vector of at most 8,192 elements, the bound of `PartRoutePlan::PermuteFold`, which already reorders the
   BF16 source and widens it in one route (the plan is built from the source format; `IndexedPartPlan::Make`
   checks it against the unfolded source encoding). Unit test: `ImportParameterFoldsTest.WidensAPermutedVectorUpToTheRouteBound`.
2. The NORMW-2 diagnosis of the plain-BF16 case was wrong, and no `normalize.cc` change was kept. Every safetensors
   and MLX source is `IndexedSource`, so those stages are always assembled and already widen. The Qwen-Image
   components never reach `normalize::Build`: `image_pipeline_detail::PlanComponent` plans them and publishes plain
   copy routes (`ComponentPlan::routes`), with no widening. A first attempt at the `normalize.cc` gate
   (run the block for any stage binding an `f32_read` role) only reached synthetic F16-norm GGUFs and left the
   `Bound()` reservation uncharged (adversarial review), so it was reverted. Open: RE-088.

## Re-import: Qwen3.8-27B NVFP4 (`nvidia/Qwen3.8-27B-NVFP4@482ca0f3`, stable ID `16271518...`)

Both arms ran one build (the worktree on main `81d810bd`, `spark-b`; `llmp import` and `llmp-runtime` from it).
Content `3d3b8a86...` -> `2fb02f64...`; [index_diff.py](index_diff.py): 1,445 resources each, 48 differ
(`blk.N.ssm_dt.bias` bf16 96 B -> f32 192 B); nothing else.

Quality: bit-identical. `ident.sh` (1,024 IDs, chunk 512, 1 slot, top-20, job `n3-id`, `--gpu-functional --mem 48G`):
old and new dumps 674,339 bytes, sha256 `6fc0f310...` both.

Speed (job `n3-speed`, `spark-b`, `--gpu`, 3 rounds alternated, cache dropped per arm; bound = old min less old range):

| Cell | old | new | new/old | bound |
| --- | --- | --- | --- | --- |
| 8K prefill tok/s | 1901.3 / 1891.4 / 1896.8 | 1893.0 / 1871.4 / 1886.5 | 0.995 | 1881.6 ok |
| C1 | 12.16 / 12.14 / 12.06 | 12.19 / 12.14 / 12.07 | 1.001 | 11.95 ok |
| C2 | 23.19 / 23.15 / 23.05 | 23.26 / 23.04 / 23.11 | 0.999 | 22.90 ok |
| C4 | 40.02 / 40.03 / 39.80 | 40.21 / 39.93 / 39.78 | 0.998 | 39.58 ok |

Neutral, as expected for 48 launches of a step. The new import replaced the old in `spark`'s shared store (the only
host holding it); `spark-b` held temporary copies, deleted.

## Not re-imported

Qwen-Image's text encoder `1e75f4c7` (144 norms) and DiT `4c08e5f9` (65) would re-import identically until the
image component planner widens (RE-088). The other plain-BF16 candidates of the scan (Gemma 4, Muse HF, Qwen2,
gpt-oss BF16, Llama 4 Scout, MLX and Flash Next variants) are LLM safetensors: the widening already applies to a
re-import, but none had a staged checkpoint on a free host in this slice; they stay on the plan's open list.
