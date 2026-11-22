<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-MX-QGATE: GLM-4.7-Flash MXFP4_MOE and Q4_K_M BF16 truth quality gate (M3.5, 2026-11-22)

Slice **GLM-MX-QGATE** on `spark` (`spark-c4e2`, GB10), tree `cb12a1e3` (`main`, `llmp-runtime` `a4e43e39500cb0110c122227b33fc81802ee8fa5563c5680b9a2013a81c9bb25`).
[GLM-F5](../m35-glm-f5/README.md) and [GLM-MX](../m35-glm-mx/README.md) gated `GLM-4.7-Flash-MXFP4_MOE` and `Q4_K_M` only against `llama.cpp` v0.6.0, where `MXFP4_MOE` showed wide geometry spread (RE-093) and `zai-org/GLM-4.7-Flash` BF16 was not yet archived. This slice runs the pre-registered BF16 truth quality gate ([prereg.json](prereg.json)) and 4-slot contamination check against the newly archived `zai-org/GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67` and `llama.cpp` v0.6.0.

## 1. Provenance and pins

| Item | Identity / Hash |
| --- | --- |
| Tree / binary | `cb12a1e3` (`spark-native`, `llmp-runtime` `a4e43e39500cb0110c122227b33fc81802ee8fa5563c5680b9a2013a81c9bb25`) |
| BF16 truth checkpoint | `zai-org/GLM-4.7-Flash@7dd20894a642a0aa287e9827cb1a1f7f91386b67` (staged from `/mnt/llm/checkpoints/hf/` onto `spark`, job `glmmx-prep`) |
| Truth engine | `transformers==5.22.1` (`llmp-hf-reference:20261103`, `sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b`), `--dtype bfloat16`, `sdpa` (governing) and `eager` (self-variance) |
| Reference engine | `llama.cpp` v0.6.0 `d8123504` (`llmp-llamacpp-reference:20261103`, `sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b`), 5 geometries (`512`, `b8`, `b64`, `b2048`, `faoff`) from `m35-glmf5-*` |
| MXFP4_MOE checkpoint & artifact | `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-MXFP4_MOE.gguf` (16,968,499,296 B, artifact `7553a485a352007ae435fce22103aefef499f33e2653949811b38a9ece1f8d86`) |
| Q4_K_M checkpoint & artifact | `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf` (18,312,339,808 B, artifact `9e694681c83c3e3cf0e86f1c2d951a34362947f1c9b47119ec64ad3330fac5ba`) |
| Prompts | `prompts-short.json` (`f3b8564c50afa0fbe88a783bbfc01ae1750862229a8da48ba621093994a1cd15`, 1,024 IDs, 1,023 scored targets) |
| Truth dumps (`short`) | `truth-sdpa-short.jsonl` (`fdf660009d306aae8a404a68d1367eb1b7741f5ab66da739b3ec3d6065f3c1ba`, PPL 14.6229), `truth-eager-short.jsonl` (`ba6eb94023da177a33d8ef1d04537078423a9d0a9984d3a4cf8c291c7b15af23`) |
| Bounds (`short`) | [bounds-MXFP4_MOE-short.json](bounds-MXFP4_MOE-short.json) (`4b10443d6ddd8513195cb27c5334173dc22899001e71485b0a561087c57ecdc3`), [bounds-Q4_K_M-short.json](bounds-Q4_K_M-short.json) (`6688eb55bb4e1c0d21b5b25e43158bbdb47db98516c9b33d80d1b4d6d91cc4be`) |
| `spark-job` runs | `glmmx-prep` (stage BF16), `glmmx-build` (`llmp-runtime`), `glmmx-truth` (`--gpu-functional --mem 76G`), `glmmx-nat-q4` (`--gpu-functional --mem 32G`), `glmmx-nat-mx2` (`--gpu-functional --mem 48G`; `glmmx-nat-mx` failed on startup CUDA OOM while co-scheduled at 32G) |

Note on `depth` (9,216 IDs): `glmmx-truth` completed `truth-sdpa-depth.jsonl`, while `truth-eager-depth` hit `torch.AcceleratorError: CUDA error: out of memory` during `model.to(device)` inside the 76G job. Per [prereg.json](prereg.json), `short` is the governing phase (both `sdpa` and `eager` truth dumps completed).

## 2. Truth spread and pre-registered bounds (`short`)

Derived by `docs/experiments/m35-g4-31/truth_spread_bounds.py --truth-additive` before any native dump:
- `truth-eager-short` vs `truth-sdpa-short`: mean `|dNLL|` `0.1255`, hard mismatches `14`, PPL change `+0.061%`.

| Quant | `llama.cpp` 5 geometries vs `sdpa` truth (mean \|dNLL\| / hard / PPL %) | Pairwise max | Derived bound (`mean \|dNLL\|` / `hard` / `\|PPL\| %`) |
| --- | --- | --- | --- |
| `MXFP4_MOE` | `b8`: 0.3069 / 83 / +5.766%; `512`: 0.3843 / 133 / +7.664%; `b2048`: 0.3835 / 127 / +8.877%; `b64`: 0.3954 / 138 / +9.848%; `faoff`: 0.4088 / 123 / +10.232% | 0.3127 / 110 / 4.223% | **0.511 / 207 / 14.7596%** |
| `Q4_K_M` | `b8`: 0.2054 / 44 / +2.333%; `512`: 0.2022 / 42 / +2.166%; `b2048`: 0.2010 / 43 / +1.453%; `b64`: 0.2070 / 45 / +2.554%; `faoff`: 0.1990 / 50 / +2.468% | 0.0907 / 5 / 1.085% | **0.216 / 72 / 3.7163%** |

## 3. Native quality gate results (`short`, vs `truth-sdpa-short`)

Native `llmp-runtime` (1 slot, F16 K/V, context 10,240) at prefill chunks `512`, `8`, and `1`:

| Quant | Chunk | Native PPL (vs 14.6229) | Mean \|dNLL\| (bound) | Hard (bound) | Near ties | Top-1 / Top-K | Verdict | Native dump SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `MXFP4_MOE` | `512` | 15.4364 (**+5.5628%**) | 0.3091 (0.511) | 79 (207) | 78 | 0.8465 / 0.8257 | **PASS** | `28489bde...` |
| `MXFP4_MOE` | `8` | 15.4880 (**+5.9157%**) | 0.3083 (0.511) | 85 (207) | 70 | 0.8485 / 0.8242 | **PASS** | `8ec6bf8f...` |
| `MXFP4_MOE` | `1` | 15.5401 (**+6.2719%**) | 0.3106 (0.511) | 77 (207) | 77 | 0.8495 / 0.8262 | **PASS** | `f0a152ae...` |
| `Q4_K_M` | `512` | 14.9954 (**+2.5474%**) | 0.2049 (0.216) | 47 (72) | 83 | 0.8729 / 0.8801 | **PASS** | `120d168e...` |
| `Q4_K_M` | `8` | 15.0129 (**+2.6665%**) | 0.2013 (0.216) | 45 (72) | 81 | 0.8768 / 0.8801 | **PASS** | `c1cfa155...` |
| `Q4_K_M` | `1` | 14.9579 (**+2.2908%**) | 0.2005 (0.216) | 43 (72) | 77 | 0.8827 / 0.8804 | **PASS** | `acbb982b...` |

Diagnostic comparison (non-governing) against `llama.cpp` v0.6.0 512-row reference (`n512` / `n8` / `n1`):
- `MXFP4_MOE`: mean `|dNLL|` `0.24846` / `0.24709` / `0.24758`, hard `54` / `52` / `55`, PPL `-1.9517%` / `-1.6239%` / `-1.2930%`. Native sits closer to BF16 truth (`+5.56%..+6.27%`, `0.308–0.311`) than `llama.cpp` `512`/`b64`/`b2048`/`faoff` (`+7.66%..+10.23%`, `0.384–0.409`), matching `llama.cpp` `b8` (`+5.77%`, `0.307`).
- `Q4_K_M`: mean `|dNLL|` `0.07699` / `0.07791` / `0.07566`, hard `1` / `1` / `1`, PPL `+0.3729%` / `+0.4895%` / `+0.1217%`.

## 4. 4-slot contamination (`contamination.py`)

Run at 4 slots, context 4,096, chunk 4,096, F16 K/V, 4 × 1,024-ID prompts, 128 greedy tokens:

| Quant | Order permutation (4 prompts) | 4× same prompt identical | Teacher-forced solo vs batched (`mean \|dNLL\|` / `max \|dNLL\|`) |
| --- | --- | --- | --- |
| `MXFP4_MOE` | 4/4 `identical: true` | `true` (4/4 equal) | `0.0` / `0.0` (4/4 `identical: true`) |
| `Q4_K_M` | 4/4 `identical: true` | `true` (4/4 equal) | `0.0` / `0.0` (4/4 `identical: true`) |
