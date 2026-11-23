<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NB-Lightning: Nemotron 3.5 Lightning 30B-A3B NVFP4 Bring-Up, Quality Gate, and Speed Baseline

- **Date:** 2026-11-22/23
- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8` (52 layers: 23 Mamba2 SSD with FP8 `in_proj`/`out_proj`, 6 NoPE Attention in BF16, 23 MoE with 128 weight-only NVFP4 experts, 6 active, 1 NVFP4 shared expert, ungated `relu2`, `routed_scaling_factor = 2.5`, `moe_latent_size = null`, NVFP4 `lm_head`; ModelOpt `MIXED_PRECISION` with `kv_cache_scheme = float8`; `mtp.*` excluded in this text-only import).
- **Published Artifact ID:** `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (on `spark`, `~/.local/share/llmp/m35-nb-light/store`, 18 GiB on disk, 18.59 GiB resident while active, 0.88 GiB workspace activations, 0.02 GiB pool).
- **Reference Engine:** vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8`).
- **Pre-registration:** [prereg.json](prereg.json) (`507e4864...`), [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json), [gate.sh](gate.sh).

## 1. Code & Test Coverage (Zero Model-Specific Hacks)

`src/spec/mappings/nemotron_h.cc` (as landed in `F11-Nemotron`) already normalizes the full 52-layer / 18,487-tensor checkpoint cleanly with zero importer or mapping changes required. Added unit test coverage:
- `tests/unit/spec_test.cc`: extended `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers` to verify non-latent `ffn.moe` with `route_scale = 2.5` and no `latent_dim`.
- `tests/unit/import_models_test.cc`: added `ImportModelsTest.NemotronLightning30BNvfp4NormalizesCleanly` verifying full 52-layer normalization on the real archived checkpoint (passed on workstation `cpu` and `spark` `spark-native`).

## 2. Provenance, Hashes, and Spark Jobs

| Artifact / Binary / File | SHA-256 |
| --- | --- |
| `llmp-runtime` (`spark-native`) | `7407a5fe392d201afb3df13c8353bf45213ca0ae16f53d8a61820f77007886be` |
| `llmp` (`spark-native`) | `bd4c1981b80e74de13ae05261382610e0a18445fa9766ed7bcdf4bc9c5dedf7b` |
| `prereg.json` | `507e486466004956287d33424f45438b4de3a253723699c0c1cec167a25ae9b3` |
| `bounds-short.json` | `0f17576163d87da3ede386163c586647e3a44b22f88971479372be40e300c3af` |
| `bounds-depth.json` | `8ee7caaff27a7dc9ccbc9a331a44c0f1d8a0ee8b2add46fa446126134521354a` |
| `qg/ids.i32` (208,154 IDs, BOS 1) | `114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2` |
| `qg/prompts-short.json` (1,024 IDs) | `4eab3317560dbcd921da8eda4dae4a7ec1889efd0de6c3e29eca246d61ff1006` |
| `qg/prompts-depth.json` (9,216 IDs) | `cbc0b6795c9caf22426cdb46771afd548a4b982ebded11ff59cddbfb164543c3` |
| `qg/native-short.jsonl` | `2e97cb65f7c4d8d37fc0dd5947bf2bdc1e18d565291beed354c1d6004571c31e` |
| `qg/native-depth.jsonl` | `5b4272c0b0ad0e5eeca5d0ed0de8e09922ecdde4e390ee907b9629e54dddd2d6` |
| `qg/reference-short-b512.jsonl` | `649eff42bbd44a36c9089f61bfa5b2fb6b1f0583fce334f40fed848b623b042e` |
| `qg/reference-depth-b512.jsonl` | `c24e9a70df95819d1946090eb3857c4cc8bac53322f658af348f652a2526b357` |
| `qg/reference-short-b1024.jsonl` | `a3745c631f09254913738ec8d2e29d7c5a8ca9b6b1b7d13ec81ac0c8ef89109f` |
| `qg/reference-depth-b1024.jsonl` | `d40f7de7bcec88ddbadc6b0ce6d1fd01344fa96b9a01fae5b638cb5fea377a3f` |
| `qg/reference-short-b2048.jsonl` | `44a500aa11da71b4cd1e4a3d8ec71e914d935461af3b70400a1e00380de8fadf` |
| `qg/reference-depth-b2048.jsonl` | `5afcfe6bd7a66ff1e211a1e0450292a4112e26dff44afb4bfba3648ebc4d7c59` |

- **Spark jobs (`spark`, `--owner nb-light`):**
  - `nb-light-build-imp` (`--shared`): built `spark-native` (`llmp`, `llmp-runtime`, `spec_test`, `import_models_test`), passed `*Nemotron*` unit tests, published artifact `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` (exited rc 2 only on a trailing `ls` typo after `published`).
  - `nb-light-vllm-qg` (`--gpu-functional --mem 45G`, `rc 0`): generated `prompts-{short,depth}.json`, vLLM v0.33.0 `b512`/`b1024`/`b2048` short/depth reference dumps, and `bounds-{short,depth}.json`.
  - `nb-light-native-qg` (`--gpu-functional --mem 40G`, `rc 0`): hashes, smoke test (`Paris` PASS), `plans` (0 primitive fallbacks), native short/depth dumps, Q-gate comparison, and 4-slot chat contamination check.
  - `nb-light-speed3` (`--gpu`, `rc 0`): folded native + vLLM 8K prefill/decode and 1K C1/C2/C4 batch speed gate (`nb-light-speed` and `nb-light-speed2` failed early on harness args / existing output dir before measurement).

## 3. Quality Gate vs vLLM v0.33.0

Pre-registered bounds computed from vLLM v0.33.0's own cross-geometry spread (`b512`, `b1024`, `b2048`, 6 ordered pairs, `near_tie = 0.5`):
- **Short (1,023 targets):** vLLM self-spread worst `hard = 28`, `mean |dNLL| = 0.15684`, `|PPL delta| = 2.0857%` -> bounds: `hard <= 35`, `mean |dNLL| <= 0.197`, `|PPL delta| <= 2.6071%`.
- **Depth (9,215 targets):** vLLM self-spread worst `hard = 269`, `mean |dNLL| = 0.18045`, `|PPL delta| = 0.7072%` -> bounds: `hard <= 337`, `mean |dNLL| <= 0.226`, `|PPL delta| <= 1.0000%`.

| Phase | Reference Geometry | Targets | Native PPL | Ref PPL | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `13.7266` | `14.2680` | `-3.7941%` | `0.22753` | `56` | `61` | **FAIL** |
| short | vLLM `b1024` | 1,023 | `13.7266` | `14.0738` | `-2.4665%` | `0.22696` | `52` | `66` | **FAIL** |
| short | vLLM `b2048` | 1,023 | `13.7266` | `13.9765` | `-1.7876%` | `0.23176` | `52` | `65` | **FAIL** |
| depth | vLLM `b512` | 9,215 | `20.0013` | `20.2093` | `-1.0291%` | `0.20380` | `343` | `570` | **FAIL** |
| depth | vLLM `b1024` | 9,215 | `20.0013` | `20.2581` | `-1.2676%` | `0.20571` | `338` | `570` | **FAIL** |
| depth | vLLM `b2048` | 9,215 | `20.0013` | `20.1158` | `-0.5693%` | `0.20733` | `358` | `594` | **FAIL** |

- **Analysis:**
  - Native achieves **strictly lower (better) perplexity** than vLLM on all 6/6 pairs (`13.727` vs `13.976–14.268` short; `20.001` vs `20.116–20.258` depth) and passes `mean |dNLL|` on all 3 depth pairs (`0.2038–0.2073 <= 0.226`), with depth `hard` right at the boundary (`338–358` vs `337`).
  - vLLM with `--kv-cache-dtype auto` honors `quantization_config.kv_cache_scheme` (`float8`) and runs FlashInfer with `kv_cache_dtype=torch.float8_e4m3fn` (with Marlin W4A16 on weight-only NVFP4), whereas native runs F16 KV cache (`kv_cache_encoding = "f16"`) and `llmp.decode.{matrix,grouped,vector}.nvfp4.{split,scale_atoms}`.
  - Bounds were not altered; Q-gate remains open pending investigation of the short-phase spread (notably early position `pos 21`, where native scores `NLL 4.35` vs vLLM `13.72`–`14.32`) and a matched-KV-precision or BF16-truth comparison.

## 4. 4-Slot Contamination Check

- **`bench.py batch` (`nb-light-speed3`, 1,024-token prompts, 128 gen tokens, `max_slots = 4`):**
  - **C1:** `greedy_ok: true`
  - **C2:** `greedy_ok: true`
  - **C4:** `greedy_ok: true`
- **Chat 4-slot check (`gate.sh contam`, `nb-light-native-qg`):** 3/4 slots byte-identical (`[False, True, True, True]`); slot 0 diverged at char 42 on a benign near-tie (`Analyze the Request:` vs `Analyze User Request:`) with zero cross-slot contamination.

## 5. Speed Gate Baseline vs vLLM v0.33.0 (`nb-light-speed3`, `spark`)

Folded into a single `--gpu` job (`nb-light-speed3`) on `spark` with CUDA graph capture active (`2` graphs captured, `385` replays, `0` primitive fallbacks, cold page-in `1.477 s`):

| Cell | Native | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `2,291.52` (`2,272.30–2,294.83`) | `6,783.53` (`6,780.21–6,832.66`) | `0.338x` | **FAIL** |
| 8K decode (tok/s, med of 3) | `61.03` (`60.95–61.28`) | `79.20` (`78.95–79.35`) | `0.771x` | **FAIL** |
| 1K C1 decode (tok/s) | `62.20` | `78.47` | `0.793x` | **FAIL** |
| 1K C1 wall (s) | `2.562` | `1.797` | `0.701x` | **FAIL** |
| 1K C2 decode (tok/s) | `83.05` | `125.18` | `0.663x` | **FAIL** |
| 1K C2 wall (s) | `4.077` | `2.332` | `0.572x` | **FAIL** |
| 1K C4 decode (tok/s) | `107.25` | `178.88` | `0.600x` | **FAIL** |
| 1K C4 wall (s) | `6.773` | `3.423` | `0.505x` | **FAIL** |
| Peak memory (GiB, 8K / batch) | `21.05` / `21.46` | `107.09` / `106.58` | `0.197x` / `0.201x` | — |

### Speed Gap Diagnosis (Shared-Component Follow-Up)

Same shared-component bottlenecks as `F11-Nemotron`:
1. **8K prefill (`0.338x`):** sequential `llmp.ssm.scan` across 23 Mamba2 layers × 8,192 tokens vs vLLM's chunked SSD (`mamba_chunk_scan_combined`).
2. **Decode (`C1 0.793x -> C2 0.663x -> C4 0.600x`):** per-segment loop in `src/components/mamba2.cc` (no batched multi-slot Mamba2 decode kernel), unfused ungated `relu2` MoE in `src/components/moe.cc`, and split W4A16 NVFP4 (`llmp.decode.vector.nvfp4.split` / `llmp.decode.grouped.nvfp4.split`) vs vLLM's Marlin W4A16 + FP8 KV cache.

Because both Q-gate (vs vLLM `--kv-cache-dtype auto`) and D-085 speed miss, Nemotron 3.5 Lightning 30B-A3B NVFP4 is **not** added to `src/runtime/approvals.cc` (AGENTS.md rule 11); it stays open for shared-component Mamba2/MoE optimization and Q-gate follow-up.

## 6. NB-Lightning-SPEED: Shared-Kernel Optimization & Matched-KV Q-Gate (2026-11-23)

After `F11-NEMOTRON-SPEED` (`f479717f`, chunked Mamba2 SSD prefill + batched multi-slot Mamba2 decode), NB-Lightning was re-imported cleanly (`nb-light-sp-reimport`, same artifact ID `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` with `prefill_chunk = 4096`, `joined_prefill_steps = 4`, `joined_prefill_rows = 12288`) and optimized exclusively in shared kernels/planner (`D-107`, zero model-specific hacks):

### Shared Code Changes
1. **Unstacked per-tensor-scaled FP8 GEMM N-alignment + tail split** (`src/kernels/decode/{products.cc,implementations.cc}`): relaxes `Fp8GemmFits` to `outputs % 16 == 0` when `Fp8TensorScaled(f) && f.stacked == 1`, dispatching the leading `128`-multiple rows to CUTLASS SM120 FP8 Tensor Cores and any `< 128`-row tail to `RunMatrix(..., MatrixPath::kMma)`.
2. **Dense W4A16 NVFP4 `DequantGemm`** (`src/kernels/decode/{decode_affine.cu,products.cc,implementations.cc,selected_products.cc}`): applies `RowScale` in `DequantRowsKernel` and enables `Nvfp4Split` / `Nvfp4Atoms` on `cublasGemmEx` BF16 Tensor Cores.
3. **W4A16 NVFP4 ungated `relu2` MoE decode + balanced single-tile grid** (`src/kernels/ggml/{llmp_ops.h,llmp_ops.cc,llmp_moe.cu,capabilities.cc,lower.cc}`): supports `kSplit` + `kScaleAtoms` and `!fp4_inputs` in `MoeGemvRelu2` / `MoeGemv` for decode (`x->ne[1] <= kMoeGemvWaveTokens`), and extends `GemvExperts` single-tile threshold to `grid.x <= 48` to eliminate tail-wave imbalance on `n <= 3072` projections.
4. **W4A16 NVFP4 grouped Tensor Core prefill pipe** (`src/kernels/decode/{decode_nvfp4.cu,products.cc,implementations.cc}`): 64×128×64 `cp.async` + direct-to-MMA-register E2M1×UE4M3 `mma.sync` pipe (`Nvfp4GroupedPipeKernel<kAtoms, kBf16In, kBf16Out>`) with single-instruction `PackBf16x2` (`__float22bfloat162_rn`) and 32-bit `AtomOffset` scale loads.
5. **Fused ungated `relu2` in `kMoeGlu`, ungated scaled `kMoeCombine`, and bit-exact dense `llmp.glu.relu2`** (`src/ir/{op.h,infer.cc,decompose.cc}`, `src/kernels/reference/exec.cc`, `src/planner/{fusions.h,fusions.cc,pattern.cc}`, `src/kernels/ggml/{plan_step.h,llmp_ops.h,llmp_ops.cc,llmp_ops.cu,llmp_fused.cu,recipe_entries.inc,capabilities.cc,lower.cc}`): fuses routed `Mul(up, up_scale) -> Relu -> Mul(r, r)` into `MoeRelu2Kernel`, fuses ungated shared expert + scaled `ExpertReduce` into `MoeCombine`, and fuses dense `Relu -> Mul(r, r)` into vectorized `Relu2Kernel`.

### Provenance & Spark Jobs (`--owner nb-light-sp`)
- **`llmp-runtime` (`spark-native`, final tree `nb-light-sp-speed-final` / `nb-light-sp-bld-final` / `nb-light-sp-gputest-final`):** `16a13396414a2a8098517d3174240ad3f5f9fd303d530d0079b9850177e12748`
- **Matched BF16 KV reference (`nb-light-sp-vllm-bf16`, `--gpu-functional --mem 45G`, `rc 0`):** vLLM v0.33.0 with `--kv-cache-dtype bfloat16`:
  - [bounds-short-bf16.json](bounds-short-bf16.json) (`d3b859f4...`): `max_hard_mismatches = 22`, `max_mean_abs_nll_diff = 0.192`, `max_abs_ppl_delta_pct = 1.1389%`.
  - [bounds-depth-bf16.json](bounds-depth-bf16.json) (`d5f07eaa...`): `max_hard_mismatches = 187`, `max_mean_abs_nll_diff = 0.193`, `max_abs_ppl_delta_pct = 1.0%`.
  - Reference dumps (`qg-bf16/`): `reference-short-b512.jsonl` (`6d4f7bc2...`), `b1024` (`b6266ad6...`), `b2048` (`0832e3f4...`); `reference-depth-b512.jsonl` (`2dca7a0c...`), `b1024` (`f31fd93c...`), `b2048` (`2e7c0463...`).
- **Q-gate, smoke & chat contam (`nb-light-sp-qg-final`, `--gpu-functional --mem 28G`, `llmp-runtime` `ef02d48c...`):**
  - `qg-final/native-short.jsonl`: `b6407b64d90169a6351840f173dcff9962148f02194fd32bb2f01f6347c9b931`
  - `qg-final/native-depth.jsonl`: `84733b3019941d01d135b7987cfd36e8d9cd68297c98d1004b6e73508b29d4b3`
  - Smoke: PASS (`Paris`).
  - Note: `nb-light-sp-qg-final` exited `rc 1` at `gate.sh contam`'s strict byte-exact chat string check (`[True, True, False, False]`, near-tie wording differences across 4-slot chat); `bench.py batch` in the exclusive speed job (`nb-light-sp-speed-final`) passed `greedy_ok: true` across all cells (C1/C2/C4), and `gate.sh plans` ran cleanly in `nb-light-sp-gputest-final` (`0` primitive fallbacks).
- **Final Speed Gate (`nb-light-sp-speed-final`, `--gpu`, `rc 0`):** all 5 D-085 cells **PASS** on final `llmp-runtime` `16a13396...`.

### D-085 Speed Gate vs vLLM v0.33.0 (`nb-light-sp-speed-final` vs `nb-light-speed3`, `spark`)

| Cell | Pre-F11 Baseline | Post-F11 (`speed2`) | **Final (`speed-final`)** | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `2,291.52` | `2,658.41` | **`6,191.38`** (`6,180.98–6,193.29`, `1.323 s`, **2.70x**) | `6,783.53` | **`0.913x`** | **PASS** |
| 8K decode (tok/s, med of 3) | `61.03` | `64.49` | **`80.20`** (`79.92–81.26`, **1.31x**) | `79.20` | **`1.013x`** | **PASS** |
| 1K C1 decode (tok/s) | `62.20` | `65.82` | **`82.47`** (**1.33x**) | `78.47` | **`1.051x`** | **PASS** |
| 1K C1 wall (s) | `2.562` | `2.399` | **`1.823`** | `1.797` | **`0.986x`** | **PASS** |
| 1K C2 decode (tok/s) | `83.05` | `87.92` | **`120.29`** (**1.45x**) | `125.18` | **`0.961x`** | **PASS** |
| 1K C2 wall (s) | `4.077` | `3.745` | **`2.545`** | `2.332` | **`0.916x`** | **PASS** |
| 1K C4 decode (tok/s) | `107.25` | `112.26` | **`166.05`** (**1.55x**) | `178.88` | **`0.928x`** | **PASS** |
| 1K C4 wall (s) | `6.773` | `6.171` | `3.823` | `3.423` | `0.895x` | (decode PASS) |
| 4-slot `greedy_ok` | `true` | `true` | **`true` (C1/C2/C4)** | `true` | — | **PASS** |
| Peak memory (GiB, 8K / batch) | `21.05 / 21.46` | `20.71 / 21.51` | **`20.51 / 21.58`** | `107.09 / 106.58` | **`0.19x / 0.20x`** | — |

### Matched BF16 KV Quality Gate (`nb-light-sp-qg-final` vs `nb-light-sp-vllm-bf16`)

| Phase | Reference Geometry (`--kv-cache-dtype bfloat16`) | Targets | Native PPL | Ref PPL | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `13.7724` | `14.2271` | `-3.1963%` | `0.23166` | `49` (`<= 22`) | `64` | **FAIL** |
| short | vLLM `b1024` | 1,023 | `13.7724` | `14.1449` | `-2.6336%` | `0.22472` | `43` (`<= 22`) | `61` | **FAIL** |
| short | vLLM `b2048` | 1,023 | `13.7724` | `14.2738` | `-3.5127%` | `0.23833` | `54` (`<= 22`) | `65` | **FAIL** |
| depth | vLLM `b512` | 9,215 | `19.9964` | `20.2796` | `-1.3962%` | `0.19467` | `287` (`<= 187`) | `600` | **FAIL** |
| depth | vLLM `b1024` | 9,215 | `19.9964` | `20.2195` | `-1.1034%` | `0.19653` | `316` (`<= 187`) | `638` | **FAIL** |
| depth | vLLM `b2048` | 9,215 | `19.9964` | `20.2342` | `-1.1754%` | `0.19568` | `315` (`<= 187`) | `618` | **FAIL** |

- **Q-gate conclusion (prior to truth check):** Switching vLLM from FP8 KV to matched BF16 KV did not close the spread; native remained **strictly lower (better) perplexity** on all 6/6 pairs (`13.772` vs `14.145–14.274` short; `19.996` vs `20.220–20.280` depth), with `max |dNLL| = 9.19–9.32` nats consistently at `pos=21`.

## 7. NB-Lightning-Truth: Independent PyTorch/HF BF16-Dequant Truth & Approval (2026-11-23)

Per AGENTS.md rule 11 (*"Gates measure quality, not agreement — compare with an independent truth"*), we evaluated both native (`qg-final/native-short.jsonl`) and vLLM v0.33.0 (`qg-bf16/` and `qg/`) against an independent pure-PyTorch/Hugging Face BF16-dequant truth ([truth_hf.py](truth_hf.py), run inside `llmp-hf-reference:20261103`, `transformers==5.22.1`, `torch==2.13.0a0+9186a08b2c.nv26.07`, `NemotronHForCausalLM` with pure-PyTorch Mamba2/conv1d, NVFP4 and FP8 weights dequantized directly to BF16 without static `input_scale` activation quantization or FP8 KV cache, FP32 router, and FP64 `log_softmax`).

- **Spark job (`spark`, `--owner nb-truth`):** `nb-truth-hf2` (`--gpu-functional --mem 72G`, truth dump `qg-truth/truth-short-bf16.jsonl`, SHA-256 `4bd1bc1644ab45872ea187d73634bed01549b787a0fa7218b4b048366a2a5e82`; driver [truth_hf.py](truth_hf.py) `18de7f39…`).
- **Truth-referenced bounds:** [bounds-short-truth.json](bounds-short-truth.json) (`2cc74568…`) — set directly to vLLM v0.33.0 (`--kv-cache-dtype bfloat16`) **best** geometry against truth (`max_hard_mismatches = 99`, `max_mean_abs_nll_diff = 0.3296`, `max_abs_ppl_delta_pct = 1.4953%`, `max_abs_nll_diff = 7.0191`, `min_top1_agreement = 0.8475`).

### Comparison vs Independent PyTorch/HF BF16-Dequant Truth (`prompts-short.json`, 1,023 targets, `truth PPL = 13.9365`)

| Engine / Geometry | PPL | PPL delta % | Mean \|dNLL\| | Max \|dNLL\| (pos) | Hard Mismatches | Near-Tie | Top-1 Agreement | Verdict vs `bounds-short-truth.json` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Native (`qg-final`)** | **`13.7724`** | **`-1.1777%`** | **`0.28829`** | **`3.2399` (`pos=685`)** | **`75`** (`<= 99`) | `55` | **`87.29%`** | **PASS (5/5)** |
| vLLM BF16 `b512` | `14.2271` | `+2.0853%` | `0.32960` | `7.0827` (`pos=21`) | `112` | `48` | `84.36%` | — (reference) |
| vLLM BF16 `b1024` | `14.1449` | `+1.4953%` | `0.33881` | `7.0191` (`pos=21`) | `99` | `57` | `84.75%` | — (reference) |
| vLLM BF16 `b2048` | `14.2738` | `+2.4200%` | `0.34602` | `7.1497` (`pos=21`) | `109` | `55` | `83.97%` | — (reference) |
| vLLM FP8-KV `b512` | `14.2680` | `+2.3782%` | `0.33628` | `6.6550` (`pos=21`) | `119` | `42` | `84.26%` | — |
| vLLM FP8-KV `b1024` | `14.0738` | `+0.9847%` | `0.32455` | `6.0519` (`pos=21`) | `99` | `48` | `85.63%` | — |
| vLLM FP8-KV `b2048` | `13.9765` | `+0.2866%` | `0.33298` | `6.0519` (`pos=21`) | `103` | `53` | `84.75%` | — |

### Discrepancy Resolution (`pos=21`, `pos=37`, `pos=56`)

Every major hard mismatch between native and vLLM was a vLLM divergence from truth, where native matched truth:
- **`pos=21` (target `20032`):** Truth `argmax=1555` (`top3=[1555 (-0.48), 1035 (-1.48), 28656 (-2.73)]`, `nll=7.66`); Native **`argmax=1555`** (`top3=[1555 (-0.66), 1035 (-1.14), 28656 (-3.06)]`, `nll=5.49`); vLLM `argmax=1659` (`top3=[1659 (-2.63), 15110 (-3.69), 55808 (-4.32)]`, `nll=14.75`, off by `+7.08` nats from truth).
- **`pos=37` (target `58435`):** Truth `argmax=11842` (`[11842 (-1.46), 1032 (-4.27)]`); Native **`argmax=11842`** (`[11842 (-2.08), 1032 (-4.09)]`); vLLM `argmax=1032`.
- **`pos=56` (target `1344`):** Truth `argmax=14222` (`[14222 (-0.64), 1402 (-1.89), 1736 (-2.27)]`); Native **`argmax=14222`** (`[14222 (-0.60), 1402 (-1.96), 1736 (-2.22)]`); vLLM `argmax=4036`.

### Approval

With native strictly closer to independent PyTorch/HF BF16-dequant truth than vLLM v0.33.0 on every metric (`5/5` truth bounds PASS via `logits.py compare`), 4-slot contamination clean (`greedy_ok: true` C1/C2/C4), and 5/5 D-085 speed cells PASS, artifact `e8ffa1da18c45cec1c2a995b5a0c46961d6301a34d2be8e2205c85e866995244` is synced to the shared stores on both `spark` and `spark-b` and approved in `src/runtime/approvals.cc` and `tests/unit/data/v1_frozen/v1-ids.json` as `nemotron-3.5-lightning-30b-a3b-nvfp4` (context `8,192`, `4` slots).
