<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MLA320: fused absorbed-MLA attention at K 320 / V 256 (M3.5, part of F8)

Mistral Small 4's absorbed MLA attention (a 256-wide latent plus a 64-wide rotary key, 32 query
heads over one latent KV head) had no fused implementation: `--debug-plans` showed the attention
op with `no_eligible_implementation` in all 36 layers, so it ran decomposed (a convert of the whole
latent cache, a product, softmax and a product at every step). Decode fell from about 36 tok/s at
short context to 19 tok/s at depth 7,680.

The fix is generic and keyed on shape. The recipe `ggml.flash_attn_ext.mma_mla`, which served only
576/512 (GLM-4.7-Flash), now also takes 320/256. It does what the pinned GGML's `fattn.cu`
`case 320` does: 32 query heads to a tile (`switch_ncols1<320, 256, 32>`, so 1 or 2 query columns
a tile), a GQA ratio that is a multiple of 32, and cells padded to 256. V is read through its own
strides, because `V_is_K_view` applies only at 576, so V need not be a view of K. Files:
`src/kernels/ggml/fattn_mma_mla.cu` (the `<320, 256, {1,2}, 32>` instances, `MIT AND Apache-2.0`
as a port), `validate_ext.cc` `CheckFlashAttnMmaMla`, `capabilities.cc` `AcceptsMlaAttention`,
`lower.cc` and `recipe_entries.inc`.

## Device test

`tests/unit/glm_mla_gpu_test.cc` `MlaAttention320MatchesTheReferenceOnTheDeviceAndDecomposed` runs
the planned kernel and the decomposed form against the reference executor. The bound is upstream's
test-backend-ops criterion, NMSE at most 5e-4. The test covers:

- 32 heads: 1, 2, 5, 64 rows; 1,104 rows over 2,048 cells (the mask pre-pass); 1 row over 7,936
  cells;
- 64 heads (two head tiles);
- V as its own tensor;
- unpadded cells, which keep the decomposed form.

Planned NMSE is at most 1.13e-7 on both the RTX 3080 Ti (sm_86, workstation) and GB10
(spark, job `mla320-gb10b`). The 576/512 test is unchanged and passes on both.

## Speed (spark-b, `--gpu` jobs `mla320-spd` and `mla320-spds`)

Both arms are spark-native builds of the same F8 tree (main d806e2c7 plus F8's uncommitted Mistral
Small 4 support). The base arm is F8's own build (`llmp-runtime` sha256 `06c7c9fa…`), and the new
arm adds this patch (`35e7442b…`). The model is Mistral Small 4 MXFP4_MOE GGUF (artifact
`017caadc…`), with stage context 8,192 and 512 generated tokens. The page cache for the artifact
was dropped before each server start. The arms ran in the order base, new, new, base, two repeats
each, so every cell has 4 runs an arm. Each cell gives the range in tok/s; the ratio is the new
arm's minimum over the base arm's maximum.

| Depth | Prefill base | Prefill new | Ratio | Decode base | Decode new | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 499.6-505.3 | 515.7-522.5 | 1.02 | 35.6-39.5 | 42.3-42.8 | 1.07 |
| 1,024 | 950.3-963.2 | 1,274.0-1,278.0 | 1.32 | 35.7-36.0 | 42.5-42.8 | 1.18 |
| 3,072 | 682.4-685.6 | 1,719.6-1,737.0 | 2.51 | 28.1-28.4 | 41.0-41.2 | 1.44 |
| 7,680 | 442.9-446.1 | 1,610.9-1,621.6 | 3.61 | 18.1-19.4 | 38.7-40.3 | 1.99 |

Every cell wins. One cell is below 1.05x: the 256-token prefill, where attention is a small part of
the step. It still has 4 runs an arm with disjoint ranges, which the speed rule (AGENTS.md rule 11)
accepts for a smaller gain. Raw results: `spd-*.json` (depth 7,680) and `spds-*.json`.

## Quality (spark-b, job `mla320-f8qual`)

F8's Q-gate ran on the new arm against llama.cpp v0.6.0 on the same GGUF, with the pinned
metadata arm `mistral` and F8's pre-registered bounds `bounds-{short,depth}-mistral.json`. All 10
comparisons pass, close to F8's own native run on the decomposed path. Columns:
PPL change, mean |dNLL|, hard mismatches.

| Phase | Reference | F8 decomposed | MLA320 |
| --- | --- | --- | --- |
| depth (8,191) | default, ub 512 | -0.27%, 0.1596, 176 | -0.09%, 0.1582, 165 |
| short (1,023) | default, ub 512 | +0.08%, 0.1900, 35 | +0.51%, 0.1846, 33 |

The other references (b8, b64, b2048, flash attention off) are in `compare-*-vs-*.json`; all pass.
