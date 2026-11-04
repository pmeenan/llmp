<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gpt-oss-120b MXFP4: the Q-gate (M3.5 slice F4, 2026-11-04)

OpenAI's gpt-oss-120b (36 layers alternating a 128-position sliding window
and full attention, 64 query heads over 8 KV heads of 64, a learned sink a
head, 128 experts with 4 used, clamped SwiGLU, YaRN ×32 over a 4,096-token
original context; 201,088-token o200k vocabulary; trained context 131,072)
served from ggml-org's MXFP4 GGUF on the shared components, against
llama.cpp on the same Spark. The family goes through "adding a family"
([engine.md](../../engine.md#how-to-add-a-model-of-a-known-shape)) with
F1's scripts ([../m35-qwen38-27b/](../m35-qwen38-27b/README.md)), which now
read `LLMP_QG_*` overrides ([env.sh](env.sh), [gate.sh](gate.sh)).

**Verdict (final runtime `00fabf94…`, unless named).**

*Pass:*
- Import.
- The governing correctness run against llama.cpp: both phases pass
  (`f4-final8`), within native's chunk-size noise of the depth bound
  (section 4).
- The same-weights gate against an exact FP32 forward through
  transformers' own modules: the BF16 (safetensors) artifact passes both
  phases (short −0.48% PPL, mean |ΔNLL| 0.089; depth +0.56%, 0.142).
  **BF16 correctness is qualified; its speed is owed.**
- Speed at 8K and 32K: prefill +78–81% against llama.cpp, decode −1.7% /
  −6.8%.
- The 131K context: 89.4 s against llama.cpp's 145.1 s.
- C1–C8 by medians (C4 −8.2%, C8 −5.2% of five).
- The greedy rule through C8.
- The swap (exact, `f4-swap7`).
- The chat template, with harmony's `analysis` channel as
  `reasoning_content` (harmony's alone).

*Recorded failures:*
- **C12 decode**, median of five −11.5% against llama-server (bound 10%;
  run-to-run spread about 8%, earlier rounds −4.2% and −5.7%), and the C12
  greedy rule (as llama.cpp's own fails at C8 and C12). Both accepted by
  the orchestrator (2026-11-04); the approval serves twelve owners (D-102:
  no count cap from a speed cell).
- **The re-gate against bounds from vLLM's own variance.**
  - The GGUF fails every bound.
  - On the same weights, PPL fails both phases: the exact forward puts
    vLLM, not native, 4.4–4.8% below the exact PPL.
- **The BF16 artifact's speed against vLLM.** Prefill is about −60%: its
  MXFP4 experts run the decode kernels. An import relayout is owed
  (BACKLOG, the carried-perf slice).

*Diagnostics:*
- The GGUF's Q8_0 attention, embedding and head alone lower the exact
  forward's short PPL by 17.4%. That is this model's sensitivity on raw
  text, not an engine.
- vLLM confirms the unrounded YaRN default.
- Cross-request contamination was ruled out; the batched parting is
  batch-shape numerics.
- The C4 nsys pair put the remaining per-step difference in owner attention
  without sinks (+2.2 ms) and host turnaround (+2–3 ms). The expert-bias
  adds it found are fused (`fused.add_id`).

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/gpt-oss-120b-GGUF@238abdd290bb874b90a5da1b4549881b7d05c091`, `gpt-oss-120b-MXFP4.gguf`, 63,387,346,208 bytes, SHA-256 `582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d` (archive manifest; staged to `spark-b` with `tools/stage-model`, job `f4-stage2`, hashed while copying, and rehashed by F1's `run.sh`). Converted by ggml-org from `openai/gpt-oss-120b@b5c939de` (the archive's `.src_sha`, `convert.log`) |
| Reference | llama.cpp v0.6.0 `d81235049384534c167caea52b85a694f6103d14`: R0's `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…f0044b`) for the logit dumps, and `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…07db` (b11429) for llama-server ([the current reference](../llama-reference-refresh/README.md)) |
| Corpus | `m3-reference-corpus.txt`, SHA-256 `55381941…8ceb` |
| IDs | The GGUF tokenizer's (F1's `collect_reference prepare`, binary `cf81a624…`, vocabulary only; job `f4-ids`): 195,742 corpus tokens, first ID 14752. The first 40,000 (`ids1/ids.i32`, SHA-256 `3512e3a3…bf95`) feed the score runs; all 195,742 (`ids2/ids.i32`, `9727bb91…ed1d`) the speed, concurrency and long-context runs |
| Prompts | `prompts-short.json` (1,024 IDs) `a8fc1e1b…a216`, `prompts-depth.json` (9,216 IDs) `1b465c07…5760` |
| Native | This slice's tree (`m35/f4` on main `fde94c69`, uncommitted), `spark-native` on `spark-b`: `llmp-runtime` `790d61ce80cf258e49bb84e827209dab53ac92b4ad65c3b9ac70abe89109f96c` (the final tree: the governing score run, speed, concurrency, swap and long context). Earlier binaries: `2ef23ab7…f9ecf4` (the first governing run, section 4, with the query/key rotation defect) and `22045dcf…0d56` (an intermediate fix, speed only, superseded) |
| Host | `spark-b` (`spark-56f5`), GB10, driver 580.178.04, every model run a `spark-job --gpu` job |

## 1. Import

`llmp import …/gpt-oss-120b-MXFP4.gguf --store …/m35-f4/store` (job
`f4-import1`) published **`46ce308d643a3e368ca26bdbf2d247c46298f794d901f63330d36879eb85eb7c`**:
687 tensors (MXFP4 experts, Q8_0 attention, embedding and head, F32 norms,
biases, router and sinks, all in their source encodings), 60 GB, stored
spec SHA-256 `67fa053cb264bbdabf2a73c4bab2b5a97855106f757ca716d19bd631667f4a78`, native inventory `4955ff3f…4012` (both pinned in `approvals.cc`, entry `gpt-oss-120b-mxfp4`); no folds. The writer's publication path
deep-validates (readback of every file and chunk, stored-spec equality,
`ValidateSpec`). `GptOssGgufModelsTest.ArchivedMxfp4NormalizesToItsApprovedSpec`
(`tests/unit/gpt_oss_models_test.cc`) normalizes the archived file and
checks every layer's parameters (the window on even layers, as llama.cpp's
`load_swa_pattern(ml, 2)`; sinks; YaRN; `swiglu_oai`; 128 experts, 4 used)
and the approval's inventory and spec.

The mapping (`src/spec/mappings/frontier.cc`, gpt-oss) changed:

- **YaRN is data, not a constant.** `yarn` comes from `rope.scaling.type`
  (`KeyEquals`; HF's `rope_scaling.rope_type` aliases it); the factor,
  original context and betas apply only under `yarn`, from the GGUF's
  keys (the betas were read from `rope.scaling.beta_*`, which llama.cpp's
  converter never writes: it writes `yarn_beta_*`; the defaults happened to
  equal the values); no type leaves the frequencies unscaled and a factor
  beside no type, or another type, is refused (`MappingTest.
  SynthesizeAndValidateGptOssMimo2Llama4AndMuseGlimmer`).
- **`rope_scaling.truncate` is honored, not dropped as auxiliary** (the
  0c review's P1). See section 2.

## 2. YaRN's correction range: unrounded, as gpt-oss defines it

Every `openai/gpt-oss-*` `config.json` states `rope_scaling.truncate:
false`: OpenAI's reference implementation and transformers keep YaRN's
correction range as computed. ggml-org's GGUF states nothing (llama.cpp's
`convert_hf_to_gguf.py` writes no truncation key) and llama.cpp rounds the
range outward for every model (`ggml_rope_yarn_corr_dims`'s `floorf`/`ceilf`;
`src/models/openai-moe.cpp` passes the betas straight to `ggml_rope_ext`).
For gpt-oss's head of 64, base 150,000, factor 32, context 4,096 and betas
32/1 the range is 8.09–17.40 unrounded and 8–18 rounded: 9 of the 32
rotary pairs (9–17) get another frequency, by 0.3% to 43%
([golden](golden/gpt_oss_yarn_golden.json)). The model is the same weights
whichever container carries it, so the mapping takes gpt-oss's own
definition (unrounded) where the source does not say, and an explicit
`truncate: true` where one does. llama.cpp's rounding is recorded as an
upstream limitation ([upstream/ggml.md](../../upstream/ggml.md)).

The unrounded range is a RoPE parameter of the shared rotation, not a
gpt-oss path:

| Where | What |
| --- | --- |
| `src/ir/op.h` `RopeParams::yarn_unrounded` (+ 3 reserved bytes, `kMaxParamBytes` 68 → 72, graph digest `llmp.ir.graph.v4`) | The kRope definition's lo and hi before the floor and ceil (clamped to [0, dims − 1] as HF clamps them) |
| `src/ir/infer.cc` `CheckRope` | Refuses it without YaRN (`ext_factor > 0`), with Llama 3 scaling, a table or a multi-section mode; reserved bytes must be zero |
| `src/components/attention.cc` `yarn_truncate` (default true), `attention_core.{h,cc}` `YarnParams::unrounded` | The component parameter, refused off YaRN or with a multi-axis rotation |
| `src/kernels/reference/exec.cc` `CorrDims`, `src/components/rotation_reference.cc` `YarnCorrDims` | The two references |
| `src/kernels/ggml/lower.cc` kRope | GGML rope op word 12 = 1 (words 11–14 are sections only in multi modes) |
| `src/kernels/ggml/rope_scaled.cuh`, `ops.cu`, `ops_ext.cu` | The owned launcher gains YaRN (rope.cu's `rope_yarn` over a host-computed range, unrounded for word 12). Every word-12 rotation runs `ops.cu`'s copy (`LaunchUnroundedYarnRope`, compiled without `-use_fast_math`): `Rope`, `RopeSetRows` (the keys' F16 rope-store) and `ops_ext.cu`'s `RopeExt` all call it, so queries and stored keys rotate a position alike (section 4's first run) |
| `validate.cc`, `validate_ext.cc`, `kv_quant.cc`, `norm_fused.cc`, `fusion.cc`, `capabilities.cc` | Word 12 accepted by `CheckRopeExt`; refused by the fused kernels that form YaRN themselves (Gemma norm-rope, the quantized rope-store, DeepSeek's Q head and output A), whose capabilities refuse `yarn_unrounded` so the planner keeps the separate rotation |

Evidence (transformers 5.22.1's own `ROPE_INIT_FUNCTIONS["yarn"]` on the
archived config, [tools/reference/gpt_oss_golden.py](../../../tools/reference/gpt_oss_golden.py),
both truncate settings; job `f4-golden`):
`GptOssRopeTest.ReferenceYarnMatchesTransformersRoundedAndUnrounded`
(reference executor) and `GptOssRopeGpuTest.YarnMatchesTransformersRoundedAndUnroundedOnTheDevice`
(planned, lowered and run on the GB10) hold each range to its HF
frequencies within 2e-3 at positions up to 4,095 and each output more than
0.1 from the other range's. Jobs `f4-cpu2` and `f4-gpu1` passed both.

The EAGLE-3 drafter mapping (`src/spec/mappings/drafters.cc`, slice P2c's)
still refuses `truncate: false`; it can now carry `yarn_truncate`.

## 3. Attention sinks at head 64

The first native start refused: "lowering onto GGML: a softmax with sinks"
(job `f4-smoke1`). GGML's head-64 flash-attention kernels take sinks
(upstream's `fattn-vec.cuh` reads `sinks[head]`; the tensor-core kernel a
group's from its first head), but llmpalooza's capabilities and checks
admitted sinks only at heads 256 and 512, so the planner fell back to the
decomposed attention, whose `soft_max` lowering refused them.

| Where | What |
| --- | --- |
| `src/kernels/ggml/capabilities.cc` `AttentionSinks` | `ggml.flash_attn_ext.vec` (D64), `.mma_common` and `.vec_common` take F32 sinks [heads]; the tensor-core one only for a whole multiple of 8 query heads per KV head (RE-030's bound; gpt-oss has 8) |
| `validate.cc` `CheckFlashAttnVecHead`, `validate_ext.cc` `CheckFlashAttnMmaCommon` | The same, with the sinks bound, current and disjoint from the output |
| `lower.cc` kSoftMax, `validate.cc` `CheckSoftMax` | The decomposed attention's `soft_max` carries sinks (`ggml_soft_max_add_sinks`; softmax.cu reads `sinks[i02]`) |

`GptOssAttentionGpuTest.SinksMatchTheReferenceOnTheDeviceAndDecomposed`
(`tests/unit/gpt_oss_gpu_test.cc`) runs gpt-oss's attention (head 64, 64
over 8 heads, sinks, window 128 or none, 1 and 64 rows) planned (a
flash-attention kernel) and decomposed (`ggml.soft_max`) against the
reference executor's kAttention, within 2e-3: passed in jobs `f4-gpu2`
and `f4-gpu3`. Served, the attention runs `ggml.flash_attn_ext.mma_common`
(prefill) and `.vec` (decode) (`--debug-plans`, job `f4-plans1`).

## 4. Correctness: teacher-forced full-vocabulary scores

R0's tooling (`tools/reference/logits.py`, `llamacpp_logits` in
`llmp-llamacpp-reference:20261103`) through F1's [qgate.sh](../m35-qwen38-27b/qgate.sh)
and [gate.sh](gate.sh). Both engines score the same IDs (the GGUF
tokenizer's), every position, one sequence, F16 K/V; the reference at
512-row batches with flash attention on, native at 512-row prefill chunks;
full-vocabulary log-softmax in float64. Short: 1,024 IDs (1,023 targets);
depth: 9,216 IDs (9,215 targets).

**Bounds from the reference's self-variance, before any native run.**
[prereg.json](prereg.json) fixed the rule first; llama.cpp then scored each
phase at five geometries (8-, 64-, 512- and 2,048-row batches, flash
attention on; 512 with it off; jobs `f4-ref-short`, `f4-ref-depth-*`;
the 512 run repeated byte for byte, `f4-ref-short-rep`). All 20 ordered
pairs (F1's [variance.py](../m35-qwen38-27b/variance.py) `--all-pairs`):

| Phase | Reference PPL by geometry (512 / 8 / 64 / 2048 / FA off) | Worst pair: mean \|ΔNLL\| | hard mismatches | \|PPL change\| |
| --- | --- | ---: | ---: | ---: |
| Short | 19.39 / 20.52 / 23.10 / 22.24 / 19.72 | 0.3593 | 111 | 19.12% |
| Depth | 63.68 / 69.94 / 79.37 / 66.70 / 67.07 | 0.4504 | 1,401 | 24.64% |

The bounds by the rule (max(1, 3 × hard), mean + 25%, max(2%, 2 × PPL)):
[bounds-short.json](bounds-short.json) (`d101dcb8…6379`: hard ≤ 333, mean
≤ 0.450, PPL ≤ 38.25%) and [bounds-depth.json](bounds-depth.json)
(`39d88bce…a861`: hard ≤ 4,203, mean ≤ 0.563, PPL ≤ 49.28%), near tie 0.5.
These are loose: gpt-oss on raw (non-harmony) text is high-entropy (PPL
20–80) and llama.cpp's own scores move a lot with the batch geometry. One
native start preceded the bounds: `f4-smoke1` (section 3), which refused at
startup and produced no scores.

**Governing run (job `f4-final3`).** Its first step printed both bounds'
hashes and then the runtime's (`790d61ce…`, the final tree);
`qgate.sh final` dumped both phases and compared them with R0's `compare`.

| Phase | Native PPL | Reference PPL | PPL change | Mean \|ΔNLL\| | Top-1 agreement | Near ties | Hard | Top-20 overlap | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 22.97 | 19.39 | +18.49% | 0.3826 | 82.8% | 71 | 105 | 0.826 | **PASS** |
| Depth | 88.80 | 63.68 | +39.44% | 0.5553 | 73.9% | 623 | 1,784 | 0.782 | **PASS** (mean 0.5553 ≤ 0.563) |

Reports `compare-{short,depth}-final.json` (`dc1f6664…`, `6b2829d8…`),
dumps `6519341e…`, `1e970f98…`.

**The first governing run failed (job `f4-final1`, runtime `2ef23ab7…`).**
Depth: PPL +44.98%, **mean |ΔNLL| 0.5821 > 0.563: FAIL**; short passed
(+26.60%, 0.4201, 129 hard). Looking into it found a real defect: the
queries' rotation ran `rope_scaled.cuh`'s copy in `ops_ext.cu` (built with
`-use_fast_math`: `__sinf`/`__cosf`, which lose the angle at long
positions) and the keys' rope-store ran `ops.cu`'s copy (precise math), so
a query and a key at the same position rotated differently. Fixed by
running every unrounded rotation through `ops.cu`'s copy
(`LaunchUnroundedYarnRope`); `KvQuantTest.UnroundedYarnRotatesQueriesAndStoredKeysAlike`
(`tests/unit/kv_quant_gpu_test.cc`, added after the failure) holds the two
paths bit-equal at positions up to 131,071 (job `f4-gpu4`, passed). The
bounds were not changed; `f4-final3` is the rerun on the fixed tree.

**Second round's governing run (job `f4-final6`).** Its first lines
printed both bounds' hashes (`d101dcb8…6379`, `39d88bce…a861`, unchanged)
and the runtime's (`e0a9e072…`: this round's tree merged with main
`6c68560f`, rebuilt clean), then fresh dumps (`9102289e…`, `6a353406…`):

| Phase | PPL change | Mean \|ΔNLL\| | Hard | Near ties | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Short | +8.75% | 0.3276 | 81 | 77 | **PASS** |
| Depth | +24.76% | 0.5067 | 1,590 | 625 | **PASS** |

The scores equal the re-gate's dump of runtime `fa659e80…` to the digit
(the merge changed nothing on gpt-oss's path), and the final runtime's
governing reruns (`f4-final7`, `87d2d16c…`, after the expert-bias fusion;
`f4-final8`, the final runtime `00fabf94…`, after main's I3, I4 and F2
merges and the import widening; bounds hashes first in each) give the same
table to the digit (`fused.add_id` adds as the chain did). Round one's dumps are kept as
`*-final3`, `f4-final6`'s as `*-final6`.

**What the pass does and does not show.** The fix is a fix (the test
above), but the fail-to-pass flip is not evidence that it caused the pass:
the change in the depth mean (0.5821 → 0.5553) is smaller than native's own
prefill-chunk jitter against the same reference dump. Native's depth mean
|ΔNLL| against llama.cpp's 512-row dump, by native's prefill chunk, on the
final binary (job `f4-nat-var4`):

| Native chunk | 64 | 256 | 512 (governing) | 1,024 | 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean \|ΔNLL\| vs llama.cpp 512 | 0.512 | **0.587** | 0.555 | **0.581** | 0.548 |

Two of the five chunk sizes would fail the 0.563 bound with the same
binary; vLLM's dump scores 0.578 against the same reference, and the first
(defective) binary 0.582. So the governing PASS is within the engine's
chunk-size noise of failing: against llama.cpp the depth phase sits on its
bound whichever way it lands, which is the definitional RoPE difference
(below), not a measurement of the fix. The re-gate against vLLM (below) is
the comparison that can resolve engine error.

**The weights are not the same across the two references (S4).** The GGUF
carries the attention, embedding and output head in Q8_0 (MXFP4 experts);
the safetensors that vLLM runs carry them in BF16 (the same MXFP4
experts). Native-vs-vLLM on the GGUF therefore includes the Q8_0
requantization; the same-weights comparison is native on the safetensors
(section 4, "Re-gate").

**Diagnostics (not governed).**

- *Native against every reference geometry* (depth, the final dump):
  mean |ΔNLL| 0.441 (64-row) to 0.555 (512-row), hard 1,364–1,784: closest
  to llama.cpp's 64-row batches.
- *Native's own variance* (512- against 64-, 256-, 1,024- and 2,048-row
  chunks, first binary, jobs `f4-nat-var`): mean |ΔNLL| 0.375–0.380, depth
  PPL 93.7–96.3: as geometry-sensitive as llama.cpp, with its PPL level
  shifted. On the final binary (job `f4-nat-var4`): mean |ΔNLL| 0.376–0.381, 1,017–1,115 hard, depth PPL 81.7–92.0.
- *The rounded range* (the same GGUF with a `rope.scaling.truncate = true`
  key added to a scratch copy of its header, imported as artifact
  `19c674d3…`, scored with the first binary, whose rounded path is
  upstream's kernel; jobs `f4-diag-import`, `f4-diag-score`): short PPL
  20.95, mean |ΔNLL| 0.299, 78 hard; depth PPL 73.17, mean 0.401, 1,164
  hard: inside llama.cpp's own spread on every measure. So with
  llama.cpp's rounding the engine reproduces llama.cpp as well as llama.cpp
  reproduces itself, and the depth excess of the served artifact comes
  from the unrounded range: 9 of 32 frequencies differ by up to 43%, a
  rotation difference that grows with position (the signed per-position
  NLL excess grows from ~0 below 256 to 0.3–0.47 beyond 512).
- *An independent unrounded engine: vLLM.* vLLM v0.33.0
  (`llmp-vllm-reference:20261103`, `sha256:f2720b38…b4b8`; its YaRN honors
  `rope_scaling.truncate`; FlashInfer attention, Marlin MXFP4 experts) on
  `openai/gpt-oss-120b@b5c939de`'s MXFP4 safetensors (the GGUF's source;
  staged with `tools/stage-model`, job `f4-stage-hf3`), scoring the same
  prompts through R0's `openai` driver (job `f4-vllm1`, `--enforce-eager`,
  dumps `92014d4d…`, `ead56a6e…`):

  | Against vLLM | Short mean \|ΔNLL\| / hard | Depth mean \|ΔNLL\| / hard |
  | --- | ---: | ---: |
  | **Native, unrounded (served, final)** | **0.275 / 63** | **0.374 / 974** |
  | Native, rounded (diagnostic) | 0.309 / 80 | 0.488 / 1,474 |
  | llama.cpp, five geometries | 0.249–0.380 / 59–95 | 0.425–0.578 / 1,191–1,808 |

  vLLM's PPL is 23.15 (short) and 90.78 (depth), native's 22.97 and 88.80.
  At depth the served artifact agrees with vLLM better than any llama.cpp
  run does, and better than the rounded diagnostic: the unrounded range is
  what the weights' own definition computes. llama.cpp scores this corpus
  lower with its rounding; the Q-gate's reference is that engine, so its
  PPL change is the definitional difference (and why the governing depth
  run sits near its mean-|ΔNLL| bound).

**Re-gate against vLLM (B1).** [prereg-vllm.json](prereg-vllm.json) fixed
the rule before any new native scoring: vLLM's own self-variance across
three geometries (default, `--max-num-batched-tokens 512` and 2048; jobs
`f4-vllm1`, `f4-vllm-b512`, `f4-vllm-b2048`, all six ordered pairs) sets
the bounds by the same rule as section 4's.

| Phase | vLLM pairs: mean \|ΔNLL\| | hard | \|PPL change\| | Bounds (sha256) |
| --- | --- | --- | --- | --- |
| Short | 0.094–0.137 | 5–23 | ≤ 0.53% | hard ≤ 69, mean ≤ 0.172, PPL ≤ 2.0% ([bounds-vllm-short.json](bounds-vllm-short.json), `306cb9b1…`) |
| Depth | 0.144–0.193 | 214–366 | ≤ 2.54% | hard ≤ 1,098, mean ≤ 0.242, PPL ≤ 5.08% ([bounds-vllm-depth.json](bounds-vllm-depth.json), `fd8fa187…`) |

vLLM is two to three times as stable across its batch geometries as
llama.cpp or native (both of which quantize activations to Q8_1 for their
MMQ/vector products, while vLLM keeps BF16 activations into Marlin), so
these bounds are tight.

*vLLM rounded* (job `f4-vllm-rounded2`: the same server with
`rope_parameters.truncate` overridden to true): its per-position-bin signed
NLL offset from vLLM unrounded is +0.001 / −0.012 / +0.013 / −0.111 /
−0.263 (bins 0–128, 128–256, 256–512, 512–2,048, 2,048+; mean |ΔNLL| 0.355),
the same direction and growth with position as rounded native's from native
unrounded (−0.029 / −0.056 / +0.005 / −0.133 / −0.327) and llama.cpp's from
vLLM (−0.045 / −0.195 / −0.19 / −0.349 / −0.437), while unrounded native's
offset from vLLM stays flat (−0.0 / +0.1 / +0.082 / −0.033 / −0.053). So
vLLM confirms that the rounding alone lowers depth NLL in the way llama.cpp
shows, and the unrounded default stays.

*The re-gate* (job `f4-regate1`; its first lines printed both bounds' hashes
and the runtime's, `fa659e80…`, this round's tree before the speed
reruns; native at 512-row chunks on the GGUF artifact against
`vllm-{short,depth}.jsonl`):

| Phase | PPL change | Mean \|ΔNLL\| | Hard | Near ties | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Short | −8.92% | 0.3251 | 90 | 70 | **FAIL** (all three bounds) |
| Depth | −12.48% | 0.3950 | 1,107 | 766 | **FAIL** (all three bounds) |

**Recorded as a failure.** The GGUF is not vLLM's weights (Q8_0
attention, embedding and head, S4), and native's own distance between two of
its binaries is as large: this dump against the first round's governing dump
(same weights, same chunk) is mean |ΔNLL| 0.395, as large as its distance
from vLLM, and its prefill-chunk variance in section 4 is 0.376–0.381.
gpt-oss's raw-text scores are very sensitive to small numeric
perturbations through GGML's Q8_1-activation products (likely through
router flips among 128 experts, not measured), so a tight vLLM-derived bound
cannot be met by a GGML engine on this artifact.

**Same weights: native on the safetensors against vLLM** ([prereg-vllm-hf.json](prereg-vllm-hf.json),
`gate.sh regate-hf`, job `f4-regate-hf2`; bounds hashes `306cb9b1…`,
`fd8fa187…`, unchanged, printed first; runtime `ff548bda…`). The safetensors
artifact (`581cf23c…`, job `f4-import-hf3`, after the writer fix below)
first refused to serve ("no implementation computes add f32[4096,512]
bf16[4096]", job `f4-regate-hf1`): its attention biases and sinks are BF16,
which the roles `q/k/v/output_bias` (F32 or F16) and `sinks` (F32) do not
declare. The second round converted them in the component at every step;
review round 2's S2 moved that to import: `WidenUndeclaredParameters`
(`src/import/parameter_folds.{h,cc}`, called by `Normalize`) widens to F32,
once and exactly (`ScalarFold::kIdentity`), every whole dense BF16 or F16
tensor of one plainly copied source whose bound roles all carry the explicit
marker `WeightRole::small_parameter` (attention q/k/v/output biases, sinks,
rotary frequencies, expert biases), do not declare its encoding and all take
F32, chosen by role and encoding alone (D-108's small folds; review round 3's
N1 replaced a size bound with the marker, and a spatial kernel never
carries it: `ImportParameterFoldsTest.WidensOnlyMarkedSmallParameters`; a
re-import under the marker publishes the same artifact `cf7e13df…`, job
`f4-import-hf6`). The attention biases, sinks
and `ffn_down_exps.bias` are F32 in the re-imported artifact `cf7e13df…`
(job `f4-import-hf5`); the norms and router bias (roles that take BF16) and
the deinterleaved gate/up expert biases stay BF16, the latter converted by
the MoE component as before; the per-step conversion and
`F32Parameters::Declared` are gone (nothing needs them: GGUF biases are
F32, and every artifact comes through the importer).
`ImportSafetensorsFilesTest.NormalizesGptOssMxfp4AndDeinterleavesGateUp`
checks which tensors widen. Then (the first, per-step artifact
`581cf23c…`):

| Phase | PPL change | Mean \|ΔNLL\| (bound) | Hard (bound) | Near ties | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Short | +4.50% (≤ 2.0%) | 0.1654 (≤ 0.172) | 34 (≤ 69) | 56 | **FAIL** (PPL only) |
| Depth | +5.14% (≤ 5.08%) | 0.1957 (≤ 0.242) | 362 (≤ 1,098) | 615 | **FAIL** (PPL only) |

**Recorded as a failure, on the PPL bound alone.** On the same weights
native sits inside vLLM's own geometry variance on mean |ΔNLL| and hard
mismatches in both phases (depth 0.196 against vLLM's own 0.144–0.193); its
PPL is 4.5–5.1% above vLLM's, against vLLM's own spread of at most 0.53%
(short) and 2.54% (depth). The exact forward below settles which side is
off: native is within 0.6% of its PPL in both phases, and vLLM is 4.4–4.8%
below it.

**The exact reference: transformers' own modules in FP32** (review round 2;
[prereg-forward.json](prereg-forward.json)). Review round 2's independent
PyTorch forward suggested vLLM, not native, sits off the exact computation.
It is now a committed generator,
[tools/reference/gpt_oss_forward.py](../../../tools/reference/gpt_oss_forward.py)
with [gpt_oss_forward.sh](../../../tools/reference/gpt_oss_forward.sh), in
`llmp-hf-reference:20261103`. It instantiates transformers 5.22.1's own
`GptOssDecoderLayer`, `GptOssRotaryEmbedding` and `GptOssRMSNorm` layer by
layer from the archived config. The MXFP4 experts are dequantized by
transformers' `convert_moe_packed_tensors`, which is exact. Attention is
`eager_attention_forward` over 1,024-row query chunks. The depth prompt ran
as six staged jobs (`--layers A:B`); every job ran under 600 s.

- **TF32.** The image's NGC base forces TF32 on for float32 matmuls
  (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, precision "high"). Every float32
  product therefore rounded its inputs to 10 mantissa bits: the review's
  forward (short PPL 23.87) and this generator's first run (24.58) were both
  TF32.
  - The wrapper now clears the override, and the driver refuses to run with
    it set.
  - Its dumps record `tf32: false` and matmul precision "highest".
  - TF32 alone moves the scores by mean |ΔNLL| 0.078 (short), about as far as
    native's distance from the exact forward.
  - The exact forward scores **short PPL 24.307, depth 94.91** (jobs
    `f4-ref2-short-{a,b,c}`, `f4-ref2-depth-*`).

*The committed generator is the one the evidence names* (review round 3,
S1). The governing reference dumps were written by `gpt_oss_forward.py`
`b6fef965…`; the committed file (`4454f8e2…`) adds only the `--gguf`
weights diagnostic. Rerun for the short fp32 variant (job `f4-ref-repro`),
it reproduces `short-fp32.jsonl` (`19ca2490…`) row for row: all 1,023 rows
identical, the header differing only in its `driver_sha256`
(dump `be84e251…`).

**Bounds, from the forward's own precision-class spread.** These are its
bf16 and q8 variants against its fp32 one, written before native was scored
(`gate.sh bounds-forward`):

| Phase | bf16 − fp32 (PPL, mean, hard) | q8 − fp32 | Bounds (sha256) |
| --- | --- | --- | --- |
| Short | −1.44%, 0.158, 26 | +1.03%, 0.114, 18 | PPL ≤ 2.88%, mean ≤ 0.198, hard ≤ 78 ([bounds-forward-short.json](bounds-forward-short.json), `7c08dd1a…`) |
| Depth | −3.77%, 0.199, 379 | +2.05%, 0.168, 283 | PPL ≤ 7.54%, mean ≤ 0.249, hard ≤ 1,137 ([bounds-forward-depth.json](bounds-forward-depth.json), `137b3b3e…`) |

**The governing same-weights gate.** Native on the safetensors artifact
(`cf7e13df…`, with import widening), 512-row chunks, against the fp32 dump.
Each job printed the bounds', runtime's and reference's hashes first.

| Phase | Job (runtime) | PPL change | Mean \|ΔNLL\| | Hard | Near ties | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Short | `f4-fwd-short-hf` (`e91aa40e…`); `f4-fwd-short-final` (`00fabf94…`) | −0.48% | 0.0888 | 12 | 36 | **PASS** |
| Depth | `f4-fwd-depth-hf` (`e91aa40e…`); `f4-fwd-depth-final` (`00fabf94…`) | +0.56% | 0.1417 | 196 | 499 | **PASS** |

(The final runtime's reruns give the same scores to the digit.)

**The BF16 (safetensors) artifact's correctness is qualified against the
exact forward; its speed is owed** (section 5). Against the same reference:

- **vLLM:** −4.76% PPL (mean 0.159) short and −4.36% (0.199) depth, against
  native's −0.48% and +0.56%. That is the review's finding, corrected for
  TF32.
- **The vLLM re-gate:** stays a recorded failure (bounds from vLLM's own
  variance), and it is now explained: vLLM is the engine about 4–5% below
  the exact PPL.

**The GGUF against the exact forward (diagnostic, not the same weights).**
- Its tensors match the safetensors after Q8_0 dequantization, within Q8_0's
  rounding (`gguf_vs_st` diagnostic, layer 3):
  - experts and their biases bit-identical;
  - F32 norms, biases, router and sinks bit-identical;
  - Q8_0 attention, embedding and head at relative error ≤ 0.39%.
- Yet the same exact forward with the GGUF's dequantized Q8_0 attention,
  embedding and head (`--gguf`, job `f4-ref-ggufw-short`) scores short
  **PPL 20.08: −17.4% from the BF16 weights' 24.31**, mean |ΔNLL| 0.310.
- On this raw-text corpus gpt-oss's scores are that sensitive to a 0.4%
  weight rounding, so the GGUF's lower PPL is its weights, not an engine.
- Against that GGUF-weights forward:
  - native on the GGUF: +4.99% PPL, mean 0.270, 66 hard;
  - llama.cpp: −3.46%, 0.273, 50 hard.
  These are outside the same-weights bounds above. They are reported, not
  governed; the GGUF's qualification stays the llama.cpp gate.

*The same dump against llama.cpp* (diagnostic, the section-4 bounds): short
+8.75% PPL, mean 0.3276, 81 hard; depth +24.76%, mean 0.5067, 1,590 hard:
pass, closer to llama.cpp than the first round's binary (the swiglu_oai and
GQA-8 attention changes of section 5 run GGML's own kernels for both).

*The importer fix found on the way:* the publication writer refused two
cursors interleaving over one source run when either "used the shared
workspace", which it assumed for every route but one (`writer.cc`), so the
gpt-oss gate/up deinterleave (two workspace-free halves of one tensor)
tripped its invariant ("only one publication cursor may borrow the shared
workspace", job `f4-import-hf2`). The check now asks the cursor
(`PartRouteExecution::borrows_workspace`); `import_test.cc`'s gpt-oss case
asserts both halves borrow none, and `SelectArchiveSource` now picks the one
variant whose weights sit directly in the selected directory (a revision's
top-level safetensors beside `original/`'s;
`ImportWriterTest.ArchivedDirectorySelectsTheVariantDirectlyInIt`), the
first refusal (`f4-import-hf`).

## 5. Speed

[gate.sh](gate.sh) `speed` (F1's [job.sh](../m35-qwen38-27b/job.sh) and
[bench.py](../m35-qwen38-27b/bench.py)): production defaults (native:
prefill chunk 4,096, one slot; llama-server `-ngl 999 -fa on -ctk f16
-ctv f16 -c 40960 -np 1`), exact-ID prompts, a different window each of
three repeats, medians. Jobs `f4-nat-speed7` (the final runtime
`00fabf94…`) and `f4-ref-speed1`.

| Measure | llmpalooza | llama.cpp | Native vs reference | First round (`f4-nat-speed4`) |
| --- | ---: | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 2,560.2 | 1,411.3 | +81.4% | 1,646.8 |
| Decode at 8K (tok/s) | 50.88 | 51.74 | −1.7% | 49.47 |
| Prefill 32K (tok/s) | 2,262.5 | 1,271.7 | +77.9% | 1,219.2 |
| Decode at 32K (tok/s) | 42.22 | 45.30 | −6.8% | 42.30 |

All pass D-085. Native's first 8K repeat paid its plans (prefill 981.6
tok/s, decode difference negative because the 1-token request it subtracts
paid them); the medians are of all three. TensorFold has no gpt-oss recipe.
(Earlier runtimes: `fa659e80…` 2,223.9 / 48.90 / 2,037.5 / 42.75,
`f4-nat-speed5`; `87d2d16c…` 2,548.8 / 50.28 / 2,259.6 / 42.43,
`f4-nat-speed6`.)

**The BF16 (safetensors) artifact against vLLM** (the same-weights cell;
`gate.sh speed native` over artifact `cf7e13df…`, job `f4-hf-speed2`, the
final runtime; vLLM v0.33.0 with its defaults for one sequence, CUDA
graphs on, prefix caching off, [vllm_speed.sh](vllm_speed.sh), job
`f4-vllm-speed1`):

| Measure | llmpalooza (BF16 artifact) | vLLM | Native vs vLLM |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 1,457.5 | 3,814.7 | **−61.8%: FAIL** |
| Decode at 8K (tok/s) | 28.35 | 32.58 | **−13.0%: FAIL** |
| Prefill 32K (tok/s) | 1,359.1 | 3,267.5 | **−58.4%: FAIL** |
| Decode at 32K (tok/s) | 25.57 | 28.73 | **−11.0%: FAIL** |

**Recorded as failures; the speed is owed** (BACKLOG, the carried-perf
slice). The first artifact `581cf23c…`, with the per-step widening, measured
1,352 / 28.98 / 1,272 / 25.75 (`f4-hf-speed1`). Localized from the plan
(`--debug-plans`, job `f4-plans-hf`), not timed: the safetensors MXFP4
experts are stored in their own layout (blocks and E8M0 scales apart),
which GGML's MMQ/MMVQ do not read, so every expert product runs
`llmp.decode.grouped.mxfp4.split` (108 a step, at 1 and at 1,024 rows)
where the GGUF's GGML-block MXFP4 takes MMQ at prefill; the BF16 attention
products run `llmp.gemm.bf16`. The fix this points at is an import-time
lossless relayout of safetensors MXFP4 into the block layout the fast
kernels take (rule 11's "platform-specific work at import"). The BF16 norms
and router bias, whose roles declare BF16, still convert to F32 each step.

**What changed the prefill (review item 3).**

- *Head-64 attention grouped by eight query heads.* The served plan's
  prefill attention ran `ggml.flash_attn_ext.mma_common` one query head
  a tile (`ncols2` 1), where upstream's `switch_ncols2` (fattn.cu) groups 8
  query heads of one KV head whenever the ratio is above 4 and the cells are
  256-padded: gpt-oss's 64 over 8 heads read each K/V tile once for eight
  heads instead of eight times. `fattn_mma_common.cu` now instantiates
  the D64 `ncols1` 8 × `ncols2` 8 case and `fattn_mma.cu`
  `PlanFlashAttnMmaCommon` takes it (`FlashAttnMmaPlan::group` 8) for
  D64 with a mask of one plane, no ALiBi, a ratio that is a multiple of 8,
  more than 4 rows and 16-byte strides, upstream's conditions.
  `GptOssAttentionGpuTest.SinksMatchTheReferenceOnTheDeviceAndDecomposed`
  holds it (sinks, window 128 or none, 8 and 16 query heads a KV head, 64
  rows, pinned to `.mma_common`) to the reference executor.
- *`swiglu_oai` as one GLU kind.* `ffn.moe`'s `swiglu_oai` was a chain
  of primitives (clamp, fill, scale, sigmoid, multiply, add) a layer; it is
  now `ir::GluKind::kSwiGluOai` (`kSwiGluOaiAlpha` 1.702, the limit a
  parameter) in the shared MoE component, lowered to GGML's
  `ggml_swiglu_oai` (`ggml.swiglu_oai`, `validate_ext.cc`
  `CheckSwiGluOai`), with the reference executor's formula;
  `GptOssSwiGluOaiGpuTest.OneGluNodeMatchesTheReferenceOnTheDevice` (1e-4).
  Kinds the native fused writers do not implement keep their refusals
  (`VecQGluKind`, the decode kernels' kind bound).
- *The expert bias adds as `fused.add_id`* (review item 3, from the C4
  nsys pair, section 6). Each of gate, up and down added its expert's bias
  as `GetRows` and `Add` over a `Cont` of the ids (three launches each);
  the shared MoE component now emits one `ir::FusedKind::kAddId` (a + b[:,
  ids], its decomposition the old chain), lowered to GGML's `ggml_add_id`
  (`add-id.cu`, now built; `validate_ext.cc` `CheckAddId`, `ops_ext.cu`
  `AddId`, capability `ggml.add_id`). The step's kernel time fell by 1.3 ms
  at C4. `GptOssAddIdGpuTest.ExpertBiasRowsMatchTheReferenceOnTheDevice`
  holds it to the reference executor (1e-6, written before the run). Only
  gpt-oss's mapping sets `expert_bias`. Upstream goes further and fuses the
  biases and the GLU into its MMVQ (two expert launches a layer against
  native's four); not done.

The prefill chunk: 131K at 2,048-row chunks took 103.3 s against 96.5 s at
4,096 (`f4-nat-long-c2048`, runtime `fa659e80…`), so the default stays.

Peak memory (node MemAvailable drop, 100 ms samples): llama.cpp 65.4 GiB;
native in dedicated mode (the GB10 default) 114.1 GiB, the pool's
pre-created empty handles as F1 found (D-124); in shared-machine mode
(`f4-mem-shr`, one 32K repeat) **61.7 GiB** (engine RSS 1.2 GiB): 0.94×
llama.cpp's.

## 6. Concurrency: C1–C12

[gate.sh](gate.sh) `batch` (jobs `f4-nat-batch7`, the final runtime
`00fabf94…`, and `f4-ref-batch2`, the same hour): twelve distinct 1,024-ID
prompts, each alone with its top-2 log probabilities, then released
together in cells of 1, 2, 4, 8 and 12, 128 tokens each, greedy. Single
runs:

| Cell | llmpalooza (tok/s) | llama.cpp batched (tok/s) | Native vs reference | Native greedy rule | llama.cpp greedy rule |
| ---: | ---: | ---: | ---: | --- | --- |
| C1 | 51.69 | 50.73 | +1.9% | pass | pass |
| C2 | 64.71 | 65.72 | −1.5% | pass | pass |
| C4 | 74.56 | 86.00 | −13.3% | pass | pass |
| C8 | 82.06 | 89.98 | −8.8% | pass | fail |
| C12 | 104.46 | 110.83 | −5.7% | fail | fail |

Single runs of native's cells vary by up to 9% (llama.cpp's by about 1–4%),
so the speed rule is read on medians (below). The greedy rule holds
through C8 natively (the first round's binary failed it from C4,
`f4-nat-batch4`).

**No cross-request contamination; the parting is batch-shape numerics.**
[contamination.py](contamination.py) (`gate.sh contamination`, job
`f4-contam2`, runtime `65c2c8c3…`, 4 slots): four distinct prompts
released together as C4 and again in the slot order 3, 1, 0, 2 give each
prompt the identical 128 greedy tokens in both orders; one prompt four times
at once gives four identical rows; and each prompt teacher-forced alone and
in a batch of four scores **bit-identically** (mean and max |ΔNLL| 0.0). So
a row's arithmetic does not depend on its neighbours' content or slot; what
the greedy rule sees (from C4 with that binary, at C12 with the final
one) is the row count changing the products'
kernels and reduction shapes, which the same row computes differently at
1 and at 4 rows. That is the engine-wide finding of slice I2 (its
hidden-state export: the GEMMs are not batch-invariant, solo rows stay
bit-equal under contamination and reordering, and results move at the row
counts where the cuBLAS/MMQ/vector kernels switch), not a gpt-oss defect;
llama.cpp's own batched serving parts from C8 (and at C12 in each of the
three repeats below), consistent with the same cause.

**Medians of five, alternating engines** (review round 2's item; runtime
`e91aa40e…`, this round's tree before main's F2 merge and the approval's
slot count; jobs `f4-c4812-nat{1..5}` and `f4-c4812-ref{1..5}`):

| Cell | Native runs (tok/s) | llama.cpp runs (tok/s) | Medians: native vs reference |
| ---: | --- | --- | ---: |
| C4 | 78.76 / 77.72 / 71.67 / 77.83 / 78.57 | 85.14 / 83.74 / 85.55 / 84.75 / 84.34 | 77.83 vs 84.75: −8.2% |
| C8 | 85.00 / 86.01 / 80.88 / 86.51 / 85.40 | 90.16 / 90.02 / 90.18 / 87.01 / 90.06 | 85.40 vs 90.06: −5.2% |
| C12 | 104.77 / 98.72 / 99.14 / 97.59 / 97.26 | 111.60 / 113.54 / 108.70 / 108.63 / 115.01 | 98.72 vs 111.60: **−11.5%: FAIL** |

(C2 by three on `87d2d16c…`: 61.44 vs 67.38, −8.8%; the round-two medians
of three were C4 −7.9%, C8 −10.6%, C12 −4.2%.) By these medians C1–C8 pass
speed and the greedy rule and C12 fails both (as llama.cpp's own greedy
rule fails at C8 and C12). **Recorded failed cells, accepted by the
orchestrator (2026-11-04):** C12 decode −11.5% (median of five, with a
run-to-run spread of about 8%; earlier rounds −4.2% and −5.7%) and the C12
greedy rule. Under D-102 a speed cell sets no count cap, so the approval
serves **twelve owners** (`approvals.cc` `max_slots` 12). C8's and C12's verdicts have each moved
across the 10% line between rounds: native's run-to-run spread at C8–C12
(up to 8%) is as large as the margin.

**The expert kernel at 1–8 rows matches upstream's** (`--debug-plans` at 8
slots, job `f4-plans8`): `llmp.vecq.experts` at 1–5 rows, then GGML's
`mul_mat_id.mmvq` at 6–8 rows (upstream's MMVQ up to its
`MMVQ_MAX_BATCH_SIZE` of 8); the dense products take `llmp.vecq.dense` at
1–4 and `llmp.mmvq.prepared` at 5–8, MMQ at prefill. No threshold differs
from llama.cpp's MMVQ choice, so no selection rule changed.

**The C4 nsys pair** ([nsys.sh](nsys.sh): one node-level capture of each
engine serving the C4 cell as `gate.sh batch` serves it, `nsys profile -t
cuda --cuda-graph-trace=node`, llama-server's own binary under the host's
nsys 2025.3.2 mounted into its image; jobs `f4-nsys-nat1` (runtime
`87d2d16c…`'s predecessor `ff548bda…`, before `add_id`), `f4-nsys-nat2`
(`87d2d16c…`) and `f4-nsys-ll1`; [tools/nsys_steps.py](../../../tools/nsys_steps.py)
over the last 100 decode steps of 20–120 ms):

| Per decode step | llama.cpp | native before `add_id` | native final |
| --- | ---: | ---: | ---: |
| Span (first kernel to last) | 45.97 ms | 46.62 ms | 46.40 ms |
| Idle gap after the step | 4.06 ms | 6.21 ms | 7.29 ms |
| Kernel time (overlaps twice) | 47.10 ms | 49.42 ms | 48.11 ms |
| Under nsys, C4 decode | 78.25 tok/s | 75.16 tok/s | 74.40 tok/s |

- *Expert products are at parity*: native's `VecQKernel` g1440 (144
  launches, gate, up and down apart) 34.86 ms against upstream's
  `mul_mat_vec_q_moe<MXFP4>` (72 launches, its gate/up/GLU and bias fusion)
  34.57 ms.
- *The expert biases* were `k_get_rows` (0.66 ms) plus `k_bin_bcast` adds
  (0.62 ms) and an ids copy; now one `add_id_kernel` (0.61 ms), the step's
  kernel time −1.3 ms (section 5).
- *Attention, +2.2 ms, not fixed*: native runs each owner's decode attention
  apart (`flash_attn_ext_vec` 144 launches, 2.76 ms, plus
  `flash_attn_combine_results` 0.81 ms) where llama.cpp runs one
  tensor-core launch over its unified cache (`flash_attn_ext_f16<64>`
  36 launches, 1.30 ms). Native's owner-attention kernels
  (`ggml.flash_attn_ext.owners*`) join up to four owners but refuse sinks,
  whose operand `fused.owner_attention` does not carry; adding it is an IR
  change to that kind, its decomposition and its lowerings, owed.
- *The host turnaround between steps*, +2–3 ms, is the largest single
  difference and not localized here (no device copies or memsets inside
  native's steps: the D2H traffic is four 804 KB logit rows a step for the
  requested log probabilities, against llama.cpp's one 3.2 MB copy).

The greedy rule holds at C4 in every final run and fails at C12 in all
three, as llama.cpp's does.

## 7. Swap

F1's [swap.sh](../m35-qwen38-27b/swap.sh) (`gate.sh swap`, job
`f4-swap7`, the final runtime `00fabf94…`; `f4-swap6` on `87d2d16c…`,
`f4-swap5` on `e0a9e072…`, round one `f4-swap3`): `llmp-runtime swap-table --pairs
gptoss:gemma3,gemma3:gptoss --context-tokens 8192 --continue 16` with M3's
Gemma 3 4B QAT, imported here to its pinned v1 ID `e6174d3a…`. All 12 rows
are exact (restored state hashes and 16-token continuation logits equal
the unswapped ones); `problems` is empty. Slowest row 5.241 s
(first use, 8K; `f4-swap6` 5.247 s, `f4-swap5` 5.948 s, round one
5.241 s); lowest MemAvailable 2.64 GiB.

## 8. Long context

`gate.sh long` (jobs `f4-nat-long6`, the final runtime `00fabf94…`, and
`f4-ref-long1`): one literal completion of 131,000 IDs (the corpus IDs
repeated) plus 16 tokens at the trained context of 131,072. Native
completed in **89.4 s** (1,466 tok/s over the prompt); llama-server in
145.1 s (907 tok/s): **native 38% less time** (round one's binary took
238.2 s, `f4-nat-long3`, the group-one attention tile of section 5;
`fa659e80…` 96.5 s, `f4-nat-long4`; `87d2d16c…` 89.1 s, `f4-nat-long5`). Both engines' first 6 generated tokens agree
(`[11, 425, 5079, 9, 382, 261]`), then part. The architectural floor is
the 18 full-attention layers' F16 K/V (36 KiB a token, 4.5 GiB at 131,072);
the 18 sliding layers hold 128 positions. Precise `sinf`/`cosf` take their
slow reduction past |θ| ≈ 105,615 in the unrounded rotation (review N1);
with the prompt now faster than llama.cpp's it is left as is.

## 9. Chat template: harmony

The GGUF's `tokenizer.chat_template` (16,714 bytes) is
`openai/gpt-oss-120b`'s `chat_template.jinja` byte for byte (SHA-256
`a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146`). No
native renderer is pinned to it, so serving renders it through the
template interpreter (`chat/jinja.h`). Harmony ends a turn in
`<|return|>` (an answer) or `<|call|>` (a tool call) and closes channels
inside a turn with `<|end|>`, which the interpreted path's end-of-turn
probe cannot read (docs/tokenizer.md); `src/chat/template.cc`
`kPinnedStops` now pins this template's stops to its hash:
`<|return|>`, `<|call|>` and `<|endoftext|>`, the three IDs of
`generation_config.json`'s `eos_token_id` (200002, 200012, 199999). Its
tool calls were already pinned (`HarmonyToolCalls`).

`GptOssChat.HarmonyRendersAsTransformersDoesThroughTheInterpreter`
(`tests/unit/gpt_oss_chat_test.cc`, job `f4-cpu3`, passed) loads the staged
GGUF's own template and tokenizer and checks: the choice (interpreted), the
stops and their IDs, the tool-call format, and each of 57 renderings (the
19 corpus conversations of `tests/unit/data/chat/corpus-conversations.json`,
each with `reasoning_effort` unset, `low` and `high`) equal to
transformers 5.22.1's `render_jinja_template` text, and the native
tokenizer's IDs of each equal to `tokenizers`' on the archived
`tokenizer.json` ([golden](golden/gpt_oss_harmony_golden.json), the same
generator).

**`analysis` is reasoning, `final` is the answer.** The chat route now
runs the tool-call interpreter for a harmony model even without tools
(`src/runtime/service_request.cc`: a reasoning-only request, tool choice
`none`, no sampling mask), keyed on an explicit format flag only
`HarmonyToolCalls` sets (`ToolCallFormat::channel_reasoning`,
`chat::NoToolsReasoningFormat`; review round 2's S1: the first condition,
reasoning markers without a `<think>` pair, also caught Gemma 4's thought
channel and Mistral's `[THINK]`, whose no-tools chats now keep the plain
path: `ToolCalls.OnlyHarmonyInterpretsAChatWithoutTools`). `HarmonyToolCalls` gains silent headers
(`src/chat/tool_calls.h` `ToolCallFormat::silent_headers`:
`<|start|>assistant` and `<|channel|>final<|message|>`), structure the
interpreter consumes outside a reasoning span or a call, so
`<|channel|>analysis<|message|>…<|end|>` streams as `reasoning_content`
and the final channel's text as `content`, without markup; `tool_sampling.cc`
`Preserves` keeps the headers' tokens. Tests:
`ToolCalls.HarmonyHeadersAreStructureAndReasoningIsTheAnalysisChannel`
(`tests/unit/tool_calls_test.cc`, every split point of the stream) and
`GptOssChat.AnalysisChannelIsReasoningAndFinalIsTheAnswer` (every
assistant `final` message of the transformers harmony golden behind an
analysis span: reasoning and content split exactly) (jobs `f4-cpu6`,
`f4-gpu10`).

## Files

- [env.sh](env.sh), [gate.sh](gate.sh): this family's inputs and the Q-gate's modes over F1's scripts.
- [prereg.json](prereg.json): the bound derivation and the speed/concurrency rules, written before any model run.
- [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json): written from the reference's self-variance before any native run.
- [prereg-vllm.json](prereg-vllm.json), [prereg-vllm-hf.json](prereg-vllm-hf.json), [bounds-vllm-short.json](bounds-vllm-short.json), [bounds-vllm-depth.json](bounds-vllm-depth.json): the vLLM re-gate's rule and its bounds, written from vLLM's self-variance before any new native scoring.
- [vllm.sh](vllm.sh): the vLLM v0.33.0 scorer (`--enforce-eager`, optional extra server arguments); [contamination.py](contamination.py): section 6's checks.
- [vllm_speed.sh](vllm_speed.sh): vLLM's speed cell for the BF16 artifact (section 5); [nsys.sh](nsys.sh): the C4 node-level capture of either engine (section 6).
- [prereg-forward.json](prereg-forward.json), [bounds-forward-short.json](bounds-forward-short.json), [bounds-forward-depth.json](bounds-forward-depth.json): the same-weights gate against the exact forward ([tools/reference/gpt_oss_forward.py](../../../tools/reference/gpt_oss_forward.py)) and its bounds, written from the forward's own precision variants before native was scored.
- [golden/](golden/): transformers' YaRN frequencies and harmony renderings ([tools/reference/gpt_oss_golden.py](../../../tools/reference/gpt_oss_golden.py), `gpt_oss_golden.sh`).

Tests: `tests/unit/gpt_oss_rope_test.cc` (reference executor vs transformers),
`gpt_oss_gpu_test.cc` (the rotation, sinks with the kernel pinned, `swiglu_oai` and
`add_id` on the GPU), `gpt_oss_chat_test.cc` (harmony, the analysis channel),
`gpt_oss_models_test.cc` (the archived GGUF's spec and approval),
`kv_quant_gpu_test.cc` `UnroundedYarnRotatesQueriesAndStoredKeysAlike`,
`components_test.cc` `BiasInAnUndeclaredEncodingIsWidenedByItsRole`,
`ggml_lower_test.cc` `UnroundedYarnKeepsTheOwnedRotationBeforeQuantizedStores`,
`tool_calls_test.cc`'s harmony case, `import_test.cc`/`import_writer_test.cc`'s
deinterleave and archive-variant cases, and `spec_test.cc`'s gpt-oss and dense
`truncate` cases.

**After the measurements** the approval's slot count went to twelve
(the orchestrator's D-102 decision), the importer's widening began keying
on an explicit role marker (`WeightRole::small_parameter`; the same tensors
widen), and docs changed. The final measured runtime `00fabf94…` is this
tree merged with main `1cfe37a2` (I3, I4, F2), with the approval at eight
slots. On it ran:
- the speed table, C1–C12 (one run each engine), 131K, the swap;
- the governing llama.cpp run;
- the exact-forward gate.

The medians of five ran on `e91aa40e…` (the same gpt-oss code, before F2's
merge and the slot count). One build directory on `spark-b` had a damaged
ninja dependency log from two test jobs building concurrently (job
`f4-cpu10`: 64 failures and segfaults from stale objects after a merge;
RE-066). It was rebuilt from scratch (`f4-rebuild1`), and every later job
built once before its tests.

Raw outputs stay on `spark-b` under `~/.local/share/llmp/m35-f4/` (`qg/`
for the dumps, variance and reports), outside Git.
