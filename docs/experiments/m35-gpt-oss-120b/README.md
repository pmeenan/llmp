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

## 4b. G1: the production chunk of 4,096 and cuBLAS's TF32 (2026-11-05)

**The failure.** At the production prefill chunk of 4,096 the GGUF failed
the depth gate above against llama.cpp. K1's job `k1-qg-gptoss-ab`
(runtime `9b6bfd89…`) scored PPL +58.8%, mean |ΔNLL| 0.652 > 0.563 and
2,128 hard mismatches. This tree before the fix reproduces it to the
digit (`g1-diag4`). The excess was already in positions 0–1,023 of the
first 4,096-row step.

**Localization.** All runs were on `spark`, on this tree, on the same
depth prompt.

- *The same weights are fine.* The BF16 artifact `cf7e13df…` against the
  exact FP32 forward passes [bounds-forward-depth.json](bounds-forward-depth.json)
  at every chunk (`g1-diag3`):

  | Chunk | Mean \|ΔNLL\| | PPL change |
  | --- | ---: | ---: |
  | 128 | 0.145 | −0.20% |
  | 512 | 0.142 | +0.56% |
  | 2,048 | 0.149 | −0.27% |
  | 4,096 | 0.162 | −3.14% |

- *Attention is not width-dependent.* `GptOssAttentionGpuTest.WideChunksMatchADirectEvaluation`
  holds gpt-oss's attention (sinks, window 128 or none, ring cells) to a
  direct double evaluation at 1,024 and 4,096 rows. It covers the vector
  and the tensor-core kernel (`g1-attn3`). At query scale 1 both kernels
  are within 2e-3. At scale 4 the tensor-core kernel shows its F16 P·V
  accumulation (RE-068, below).
- *The plans are the same.* The served 2,048- and 4,096-row plans select
  the same implementations (`--debug-plans`, `g1-plans`). Every expert
  product runs `ggml.mul_mat_id.mmq`. The router, an F32
  `ffn_gate_inp` 2,880 × 128 product, launches `ggml.mul_mat.cublas`. The
  BF16 artifact has no F32 cuBLAS product.
- *A quality truth for the GGUF's own weights* ([prereg-g1-ggufw.json](prereg-g1-ggufw.json),
  written first). The exact forward with `--gguf` scored the depth prompt
  in fp32, bf16 and q8 (`g1-ggufw`). Its bf16 and q8 variants set
  [bounds-forward-ggufw-depth.json](bounds-forward-ggufw-depth.json)
  (`e4ff683b…`: mean ≤ 0.250, hard ≤ 1,068, PPL ≤ 14.08%) by
  prereg-forward.json's rule.

**GGUF depth against that truth, by chunk.** One draw per cell. Runs
are deterministic at a fixed binary and chunk, so each cell is one draw
of a score that moves by about 0.37–0.40 mean |ΔNLL| between any two
native configurations (the review's pairwise comparison of the dumps).
TF32 is main's runtime (`82f00eb5`, `7715d3a0…`: `g1-diag4`, `g1-diag5`,
the review's `g1rev-draws`). Default math is this tree (`g1-final`,
`g1rev-draws`; the final binary `c3bc5325…` reproduces every `g1-final`
score to the digit, `g1b-j2`).

| Chunk | TF32 mean \|ΔNLL\| / PPL / hard | Default math mean / PPL / hard |
| ---: | --- | --- |
| 128 | 0.374 / +9.9% / 1,025 | 0.384 / +15.0% / 1,043 |
| 512 | 0.365 / +2.6% / 990 | 0.395 / +13.9% / 1,020 |
| 2,048 | 0.378 / +8.7% / 993 | 0.353 / −0.6% / 932 |
| 2,560 | 0.381 / +13.1% / 1,013 | 0.389 / +13.4% / 995 |
| 3,072 | 0.410 / +21.4% / 1,165 | 0.365 / +7.4% / 975 |
| 3,328 | 0.454 / +29.6% / 1,293 | 0.367 / +7.8% / 975 |
| 3,584 | 0.387 / +15.3% / 1,069 | 0.362 / +7.1% / 924 |
| 3,840 | 0.401 / +17.1% / 1,070 | 0.380 / +13.6% / 995 |
| 4,096 | 0.465 / +30.6% / 1,338 | 0.388 / +11.8% / 1,079 |
| 6,144 | runtime died (below; an OOM kill, fixed in section 4c) | 0.378 / +11.1% / 1,008 |

G1's table had a 4,095-row column (0.468, +30.0%). It is not a second
point: its dump equals the 4,096-row one at every target up to position
4,344. At 128 and 512 rows default math scores worse than TF32 (PPL
+9.9% → +15.0%, +2.6% → +13.9%). Nothing else changed between those
runs (`cublas.cc` was the only object rebuilt), so these are re-draws:
exact F32 is not systematically better at small widths. llama.cpp's own
512-row dump scores 0.483 (PPL −17.8%) against the same truth. Every
row fails the truth gate's 0.250 mean bound, llama.cpp's included.

**What the evidence shows.** The cuBLAS handle ran TF32 tensor-op math,
as upstream's does. cuBLAS then rounds both multiplicands of an
F32 × F32 product to 10-bit mantissas. In gpt-oss the only F32 product
that reaches cuBLAS at prefill is the router (the BF16 artifact has
none).

- *The router alone carries the TF32 effect.* A temporary diagnostic
  turned TF32 on for the router's cuBLAS call only, on an otherwise
  default-math binary (`g1b-j1b`). It scores 0.376 / +8.6% at 2,048 rows
  and 0.464 / +30.3% / 1,315 hard at 4,096, against main's all-TF32
  0.378 / +8.7% and 0.465 / +30.6%. The same binary in F32 scores
  0.353 and 0.388, equal to `g1-final`.
- *Expert selections* (S2, the same job). The diagnostic dumped the
  router's logits for positions 0–2,047 of the first prefill step (36
  layers), at chunks 2,048 and 4,096, in each mode. It also recomputed
  each run's logits in F64 from that run's own inputs. Top-4 selections
  with the router bias, counted over the 73,728 position × layer
  choices (scratch script `s2_flips.py`, job `g1b-j3b`):

  | Count | F32, c2048 | F32, c4096 | TF32, c2048 | TF32, c4096 |
  | --- | ---: | ---: | ---: | ---: |
  | Choices that differ from F64 on the run's own inputs | 2 | 0 | 32 | 40 |

  | Count, c2048 against c4096 | F32 | TF32 |
  | --- | ---: | ---: |
  | Choices that differ | 30,877 | 28,750 |
  | The same, from each run's F64 recomputation | 30,877 | 28,761 |
  | First layer with a difference | 1 | 1 |

  The two math modes choose alike at layer 0 (0 differences at either
  width). TF32 changes the router's own choice in 32–40 of 73,728
  (0.05%), about as often at 4,096 rows as at 2,048. So, for the same
  inputs, TF32 does not flip more experts at the wider step. Between
  the two widths about 40% of the choices differ from layer 1 on, and
  they differ just as much in F32 and in F64 recomputations of the same
  runs. That is, the router's inputs (the residual stream) differ with
  the step's width in both modes, and the router follows them. The
  sample covers the first 2,048 positions only; the rows that only the
  wide step computes (2,048–4,095) were not dumped.
- *Width.* Default math spans 0.353–0.395 over 11 draws from 128 to
  6,144 rows. TF32's wide draws (2,560–4,096) span 0.381–0.465, with PPL
  +13% to +31%. Default math wins all five matched pairs from 3,072 to 4,096
  rows. The TF32 score is not monotone in width (3,328 is worse than 3,584
  or 3,840), and this is one prompt and one document.
- *The product's own TF32 error does not depend on width on N(0,1) data.*
  A direct Sgemm at the router's shape (`g1-gpu4`) has mean absolute
  error 0.0126 at every width from 8 to 4,096 columns, against 1e-5 in
  F32. TF32's error depends on the inputs, so this does not test the
  router's real activations.
- *The plans select the same implementations at 2,048 and 4,096 rows*
  (`g1-plans`), but the arithmetic still changes with width elsewhere in
  the forward. TF32 runs at 2,048–4,096 rows are bit-identical for only
  their first 128 targets, and default-math pairs differ from position 1
  (MMQ tile and stream-k choices, the flash-attention split).

So TF32 on the router is associated with a positive score bias that
grows at wide steps on this prompt, and default math removes it at
4,096 rows. The mechanism, and why the bias grows with width, are not
established.

**The fix.** It is in the shared kernels, not in a model.
- *cuBLAS* (`src/kernels/ggml/cublas.cc`): the handle runs default math,
  so an F32 × F32 product computes in F32. F16 and BF16 products are
  unaffected. TF32 is a precision trade, and such trades are off by
  default (AGENTS.md rule 11).
- *Why not TF32 for bulk products* (G1c, the orchestrator's option (ii),
  2026-11-06). Option (ii) kept TF32 on the handle and ran exact F32
  per call where the weights are stored F32 or a node requests F32
  precision (`GGML_PREC_F32`, the IR's `Accumulate::kF32`, such as
  DeepSeek V4's `router_f32` on its F16 router). But the launcher
  reaches the F32 compute type, the only one the math mode touches, in
  exactly those two cases (`mul_mat_cublas.cu` `ComputeType` and
  `PlanMulMatCublasQ`). F16 and quantized weights compute in F16 and
  BF16 weights in BF16, since both supported devices (sm_121, sm_86)
  have fast F16 and BF16. So no product was left on TF32, and the
  per-call switch was dead code. It was removed, and the handle runs
  default math. Every product that cuBLAS computes in F32 does so
  because the graph or its stored weights declared F32. The speed
  cost is recorded below. Recovering it is follow-up G5: profile which
  `PREC_F32` roles carry the cost, measure quality under TF32 against
  truth for each role other than routers and gates, and, where it is
  neutral, declare a TF32-allowed precision in the component.
- *MMF* (G1b; `src/kernels/ggml/ops.cu` `SelectMulMat`,
  `mul_mat_cublas.cu` `UpstreamSelectsCublas`, `float_route.cc`): upstream
  sends F32 weights at 4–16 columns to MMF. There `mma.cuh` runs
  `mma.sync … .tf32` on the raw F32 bits. So with only the handle fixed,
  gpt-oss's router still ran TF32 at C4–C12 decode, at speculative
  verify and on short prefill tails. F32 weights now never take MMF: 1–3
  columns stay on MMVF (F32 FMA), and 4 or more columns go to cuBLAS in
  F32. No GGML patch is involved. This is the only GGML kernel that feeds
  F32 operands to TF32 MMA (`mma.cuh`'s only `.tf32` instruction; its
  callers are MMF's F32 tiles).

`GptOssRouterGpuTest.WideF32ProductRunsInF32` holds the router's product
at 4, 12, 16 and 4,096 columns to a double evaluation within 1e-3. It
asserts that each width launched `ggml.mul_mat.cublas` and not MMF, by
the lowered steps' concrete members. Then a test-only switch puts the
same operands in a direct `cublasSgemm` on the handle switched to TF32,
and at 4,096 columns the test requires the bound to fail (G1c: a direct
call, so the control does not depend on the launcher). TF32's worst there
is 0.08 against 1.3e-4 in F32 (`g1-gpu4`). The test passes on the final
tree (`g1c-jA2`).
`GgmlExtOpsTest.FloatExpansionPredicateMatchesPinnedPhysicalRoute` now
covers F32 weights, so the route's mirror matches the physical route.

**Governing run on the final tree** (`g1b-j2`: runtime `c3bc5325…`,
this tree on main `a97baea8`; bounds `d101dcb8…`, `39d88bce…`,
`137b3b3e…`, `e4ff683b…`, printed first). It reproduces `g1-final`'s
scores exactly.

| Gate | Chunk | PPL change | Mean \|ΔNLL\| (bound) | Hard (bound) | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| llama.cpp, short | 4,096 | +2.09% | 0.271 (0.450) | 64 (333) | PASS |
| llama.cpp, depth | 4,096 | +35.98% | 0.538 (0.563) | 1,638 (4,203) | PASS |
| llama.cpp, depth | 2,048 | +20.87% | 0.477 | 1,461 | PASS |
| llama.cpp, depth | 512 | +38.62% | 0.558 | 1,763 | PASS |
| llama.cpp, depth | 128 | +39.96% | 0.559 | 1,787 | PASS |
| Exact forward, BF16 artifact, depth | 4,096 | −3.14% | 0.162 (0.249) | 272 (1,137) | **PASS** |
| GGUF-weights forward, depth | 128–4,096 | above | 0.353–0.395 (0.250) | 932–1,079 (1,068) | **FAIL** (recorded) |

G1c re-ran these gates at chunk 4,096 after rebasing onto K1 (`g1c-jD`:
runtime `0267f36a…`, this tree on main `739c0530`, with the same bounds
hashes printed first). Every score reproduces G1b's to the digit: short
0.271 PASS, depth 0.538 PASS, BF16 depth against the exact forward 0.162
PASS, and GGUF-weights 0.388 FAIL (recorded).

**The llama.cpp gate partly measures agreement.** Upstream GGML sets TF32
on every cuBLAS handle (`common.cuh`). llama.cpp's router at 512 rows
takes cuBLAS Sgemm, so the reference itself routes with TF32. On
Blackwell it also packs the MXFP4 experts' activations to FP4
(`GGML_PREC_Q4`). So a PASS or a FAIL against it does not show quality.
At 512 and 128 rows the depth phase sits at 0.558 and 0.559 against
0.563. Under TF32 those cells were 0.507 and 0.535. The gate's
chunk-to-chunk noise is about 0.08 (section 4: 0.51–0.59), so it cannot
resolve this change, and the next re-draw may fail. The own-weights
truth gate governs quality, and the GGUF still fails it.

**Recorded failure: the GGUF against its own weights' exact forward.**
It fails at every chunk, before and after the fix: mean 0.353–0.395
against 0.250, hard 932–1,079 against 1,068. llama.cpp fails too
(0.483). By the pre-registration this is a defect to localize, and it is
not explained here. Both GGML engines quantize more activations than
the forward's q8 variant does: Q8_0 products' activations to Q8_1, and
on Blackwell the MXFP4 experts' prefill activations to FP4. That is a
hypothesis. Slice G2 (activation precision) owns the measurement. The
BF16 artifact, whose experts keep BF16 activations, passes its own
truth gate.

**Recorded finding: the tensor-core flash attention accumulates P·V in
F16** (RE-068, owner slice G4). The IR's attention node asks for
`Accumulate::kF32`, but `ggml.flash_attn_ext.mma_common` keeps P·V in
F16 (`fattn-mma-f16.cuh`, `mma_tile_sizes`: `T_C_VKQ` is
`tile<16, 8, half2>`). `GptOssAttentionGpuTest.WideChunksMatchADirectEvaluation`
now runs queries at scale 1 and 4. At scale 4 (a sharper softmax), full
attention, the kernel misses the exact evaluation by 7.4e-3 at 1,024
rows and 1.1e-2 at 4,096 (`g1b-j1b`). That is above the rule written
before that run: the 2e-3 bound, or twice the gap that F16 Q and P alone
open. By the orchestrator's ruling those cases are held to 2e-3 against
the same double evaluation with the kernel's declared arithmetic: P·V
accumulated and rescaled in F16 per 16-cell MMA step and 64-cell KV
tile. So a real bug still fails. The vector kernel and every scale-1 case
stay against the exact evaluation. At model level the BF16 artifact,
whose prefill takes this kernel, passes its truth gate at 4,096 rows
(0.162 against 0.249). G4 will measure F32 accumulators for speed, and
for quality at 32K–262K.

**Recorded pre-existing defect: a silent runtime death at chunk 6,144 on
main.** In `g1-diag5` (G1's TF32 tree) and in the review's `g1rev-draws`
(main `82f00eb5`'s runtime), the depth prompt at a 6,144-row prefill
chunk killed the runtime on its first step. The client saw
`RemoteDisconnected`, and the runtime log ends at the swap line with no
error (`~/.local/share/llmp/m35-g1/qg/native-depth-gguf-c6144-run/runtime.log`,
`~/.local/share/llmp/review-g1/draws/native-depth-tf32-c6144-run/runtime.log`
on `spark`; raw outputs, deleted after G1c). The same chunk completes on this tree's default-math
binary, for a reason not known. It is not investigated here; it is in
the orchestrator's backlog for another slice. A silent death at a legal
chunk is a defect whatever its cause. *Resolved by G3 (section 4c): the
kernel's OOM killer, after the dedicated node pool lagged behind a large
pinned allocation; a race, not a numeric effect of TF32.*

**Another affected model: GLM-4.7-Flash Q8_0** (job `g1-glm`). Its
depth prompt ran at its production chunk of 4,096, on main's runtime
(TF32) and on G1's tree. The two dumps differ (mean |ΔNLL| 0.067 between
them), so its products reach the changed path. Against llama.cpp's
512-row dump under F5's `bounds-depth.json`:
- TF32: mean 0.0697, PPL −0.19%, 4 hard;
- default math: mean 0.0704, PPL −0.25%, 4 hard.

Both pass, and its quality is neutral to the change. This is agreement
with llama.cpp; GLM has no own-weights truth run.

**DeepSeek V4 and the Qwen3.8 GGUF: speed** (G1c, `g1c-jC` on `spark`:
`tools/speed_gate.py`, two ABBA blocks per family, the tiered rule's
two-block confirmation; old = main `739c0530` (runtime `e1e57a83…`,
cuBLAS TF32, F32 weights on MMF), new = this tree on `739c0530`
(`0267f36a…`)). Slowdown of new against old, mean over the two blocks
(positive is slower):

| Family | Cell | Prefill | Decode | Wall tok/s |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4 | C1 | +1.99% | +0.43% | +1.53% |
| DeepSeek V4 | C2 | +2.24% | +0.26% | +1.54% |
| DeepSeek V4 | C4 | +2.46% | −0.84% | +1.87% |
| Qwen3.8 GGUF | C1 | +4.15% | +0.03% | +2.57% |
| Qwen3.8 GGUF | C2 | +3.52% | +0.50% | +2.54% |
| Qwen3.8 GGUF | C4 | +3.48% | +0.21% | +2.74% |

The gate's 1% margin does not pass at prefill. The per-block sd is
0.04–0.58%, so the 2–4% prefill cost is real. Decode is within noise. By
the orchestrator's decision (2026-11-06) the cost of honouring the
graph's declared F32 precision is accepted within D-085's coarse 10%
check. Recovering it is follow-up G5. The prefill cost is in F32
products only: in Qwen3.8 the F32 routers (2,560 × 512), `ssm_alpha`
and `ssm_beta` (2,560 × 48) and `hc_*_inject` (10,240 × 4), and in
DeepSeek V4 the F16 router under `router_f32`. This tree has since been
rebased onto main `84c6375e` (P3a-3, the Gemma 4 vision towers). P3a-3
does not touch cuBLAS or these families' products, so these numbers were
not re-measured.

**Quality of the same arms** (`g1c-jC`, `speed_gate.py quality`: the
fixed scored passage, mean NLL in nats over its targets, lower is better):

| Family | Targets | Main (TF32) | This tree (F32) |
| --- | ---: | ---: | ---: |
| DeepSeek V4 | 966 | 2.79371 | 2.78936 |
| Qwen3.8 GGUF | 996 | 2.84321 | 2.82131 |
| Gemma 4 26B-A4B | 1,070 | 9.92058 | 9.84957 |

Each family scores the real passage slightly better in F32. The fixed
greedy replies change, as the moved pins do.

**Pin census** (G1c, recorded on this tree rebased onto main `84c6375e`,
runtime `d0ccffc3…`; every pin passes unchanged on main `14047a67`,
runtime `2e1e61af…`, `g1c-jZ2`). Each frozen pin in `tests/unit/data/v1_frozen/`: whether F32
products moved it, and how a moved pin was re-qualified on quality against
truth before it was re-recorded. The old pins recorded TF32 behaviour, so
matching them measured agreement.

| Pin | Moved | Re-qualification | Re-recorded |
| --- | --- | --- | --- |
| `dsv4_target`, `dsv4_dspark`, `dsv4_iq2xxs` | yes: every key, the F16 router under `router_f32` among them | `Dsv4EngineTarget.FixedPromptHeadAndGreedyTokensMatchTheReferences` passes against llama.cpp v0.6.0's teacher-forced rows (below; `g1c-jA2`). The scored passage improves: 2.79371 → 2.78936 nats over 966 targets (`g1c-jC`) | `g1c-jG` |
| `qwen38_gguf` | yes: every key (F32 routers, `ssm_alpha`/`ssm_beta`, `hc_*_inject`) | the scored passage improves: 2.84321 → 2.82131 nats over 996 targets (`g1c-jC`). The test runs no same-weights independent reference | `g1c-jG` |
| `gemma_Gemma26`, `gemma_assistant_Gemma26` | yes: every key (the F32 `ffn_gate_inp` router) | Gemma 4 26B-A4B has no independent reference (model-support: bounded controls only). Its bounded 1,070-target scored control improves: 9.92058 → 9.84957 nats (`g1c-jC`) | `g1c-jI` |
| `qwen2_fp16` | yes: the four checkpoint-state keys (the attention scores, `Accumulate::kF32`) | the control is re-gated against transformers' FP32 forward (below; `g1c-jJ`) | `g1c-jJ` |
| `qwen_image` | in G1b (`a050b87a…`), not again in G1c | 37.12 dB PSNR, SSIM 0.98872 against diffusers (G1b, `g1b-j2b`) | G1b |
| `gemma_Gemma2`, `gemma_Gemma3`, `gemma_Gemma31`, `gemma_assistant_Gemma31`, `qwen2_exl3` | no (they pass unchanged: `g1c-jA2`, `g1c-jF`) | — | — |

**Gemma 3's image-plus-text cohort, re-gated on quality** ([prereg-g1c-gemma3-joined.json](prereg-g1c-gemma3-joined.json),
`e39fd30f…`; accepted re-registration, orchestrator 2026-11-06). On this
tree `VisionServingGpu.ImagePromptsBatchWithTextPromptsExactly` failed
(`g1c-jZ`) because the cohort's greedy image answer differed from the solo
answer. Both answers describe the image correctly. F32 math probably
shifted it: solo and batched decodes take different cuBLAS kernels by
column count. Requiring the solo answer measures agreement with
llmpalooza's own unbatched output, so the test now takes the redesign P3a-3b
gave Gemma 4's version. The solo and cohort answers are printed, not
gated, and the cohort run twice at one composition must answer
bit-equally. The new `VisionServingGpu.AJoinedImagePromptScoresWithinTheBounds`
teacher-forces mtmd's answer (golden positions 527–576, 50 rows) through
decode steps joined with a decoding text peer and scores it against mtmd's
golden. The bounds are `bounds-gemma3-v2.json`, the registered whole-prompt
bounds: Gemma 3 has no answer-only registration, so the gate is loose. It
passes (`g1c-jK`):

| Arm | Agree / hard of 50 | Mean / p99 \|ΔNLL\| (bound 0.473 / 3.053) | Mean / p99 top-32 (bound 1.492 / 4.091) |
| --- | --- | --- | --- |
| Decode alone | 46 / 4 | 0.131 / 0.965 | 0.624 / 2.871 |
| Decode joined | 48 / 2 | 0.138 / 0.835 | 0.681 / 3.997 |

The joined arm is bit-equal at one composition. Its worst logit
difference from the solo arm is 5.39, printed and not gated. The same
numbers hold on main `14047a67` (`g1c-jK4`).
**Why the first cohort answered differently** (diagnostics `g1c-jL`, `g1c-jM`). Two cohort runs
straight after the solo requests answered two ways, with every branch
cleared too (`g1c-jK`, `g1c-jK2`).
- *Not eager versus replay, and not plan selection.* In a fresh process,
  five cohorts all answer alike: the first eager, the later ones replayed,
  one right after `DropPlans()` (`g1c-jL`).
- *A shared-prefix checkpoint.* Before the first cohort,
  `Llm::shared_prefix_checkpoints_` holds one checkpoint. The earlier
  requests captured it under another batch composition. The first cohort
  restores it twice (`shared_prefix_reuses` 1 → 3), and cohorts after it
  reuse nothing (3 → 3). With the checkpoints dropped before each cohort,
  the first cohort answers like the later ones and like solo (`g1c-jM`).
- *What it is.* Both prompts' prefix boundary is 1, so the checkpoint is
  the BOS row they share. The restored row holds the same token, so no
  content leaks between requests. They carry the bits of the composition that
  computed them, so whether a prompt restores a prefix is part of its
  composition.
- *The test now.* The cohort is run first as the earlier requests leave
  it, and its answer and reuse count are printed. The repeat check then
  starts each run with the shared-prefix checkpoints dropped (the public
  `DropOldestSharedPrefixCheckpoint`) and the branches cleared, a fixed
  composition, with no warm-up. `AJoinedImagePromptScoresWithinTheBounds`
  adds a last arm: the joined decode after the prompt's rows up to its
  prefix boundary were restored from a checkpoint captured by a solo
  prefill. A restored prefix may change the bits, not the quality, so that
  arm must meet the same bounds. It does, and it scores better than the
  other arms: one restored row reused twice, 49 of 50 agree, 1 hard, mean
  |ΔNLL| 0.097, p99 0.518, top-32 mean 0.607 (`g1c-jK4`, on main
  `14047a67`). One restored row carrying another composition's bits is
  enough to change a greedy answer.
- *Backlog T5.* Why the checkpoint is not reused again after the first
  cohort, although it still exists, is not established
  (`ReusableSharedPrefix`, the peer-branch rule in `llm.cc`). A missed
  reuse is a possible performance bug.

Every product left on TF32 would need family coverage (the brief's
condition 2), but none is left: the handle runs default math.

**DeepSeek V4's near-tie rule, re-gated on quality** ([prereg-g1c-dsv4-neartie.json](prereg-g1c-dsv4-neartie.json),
`7fe2c3e6…`; accepted re-registration, orchestrator 2026-11-06). In row 2
llama.cpp ranks 509 over 818 by 0.69, and in its own fused arm by 0.06.
The old rule allowed a changed argmax only within 0.5, an agreement
margin from the M3 runner. The rule now takes the reference's own spread:
the largest fused-to-unfused difference over the 16 watched logits,
1.9295 (`m35-f12-frozen/reference-rows.json`), as `kNearTie = 1.93`. The
2.0 bound on every watched logit is unchanged. The test passes on this
tree (`g1c-jA2`, which printed the prereg's hash first).

**The Qwen2 FP16 control, re-gated on quality** ([prereg-g1c-qwen2-fp16-v2.json](prereg-g1c-qwen2-fp16-v2.json),
`9a30eb39…`; accepted re-registration, orchestrator 2026-11-06). The
control compared bit for bit with the frozen P0 bridge, upstream GGML on
the same fixture, which ran TF32 on F32 products: that is agreement. A
first re-gate ([prereg-g1c-qwen2-fp16.json](prereg-g1c-qwen2-fp16.json))
bounded the largest absolute logit difference from the bridge by the
bridge's own fused-to-unfused spread, 0.157 ([qwen2_oracle_spread.py](qwen2_oracle_spread.py), `g1c-jA2`).
It failed: 0.203 at control row 7 (`g1c-jE`), and it still measured
agreement with a TF32 run. It is superseded. The governing gate scores
the control against an independent exact truth: transformers FP32
(eager attention, float64 log-softmax) on the same F16 GGUF, in the
pinned `llmp-hf-reference:20261103` image ([qwen2_truth.sh](qwen2_truth.sh),
[qwen2_truth.py](qwen2_truth.py); `g1c-jH`; table
`tests/unit/data/qwen2_fp16_truth.txt`, `de842b4c…`). Metric: d(X), the
mean |NLL_X − NLL_truth| over the rows a case compares. Rule: d(native)
≤ d(bridge, the same fusion arm) + spread, where spread is the bridge's
mean |NLL_fused − NLL_unfused|. Every case passes (`g1c-jJ`):

| Document | d(native) | d(bridge) | Spread |
| --- | ---: | ---: | ---: |
| Control (75 targets) | 0.0106–0.0154 | 0.0121–0.0185 | 0.0016 |
| Heldout (576 targets) | 0.0085–0.0092 | 0.0087–0.0092 | 0.0090 |

Native is as close to the exact truth as the TF32 bridge, or closer. The
same-plan replay cases still compare bit for bit (an invariant of one
build). The test is renamed `FrozenFp16ControlMatchesTheBridge` (it was
`…IsBitExact`).

**Speed** (`g1-speed`: on `spark`, in one job, main's runtime `82f00eb5`
(TF32, `7715d3a0…`) alternating with G1's tree (`3af3e2f2…`), two rounds,
`gate.sh speed`). The baseline is main at `82f00eb5`, not this slice's
base: J1b, J1c and the later main commits do not touch gpt-oss's path.
Each run has three repeats. Repeat 0 is a warm-up (its 8K decode reads
negative and its prefill about 1,005 tok/s), so the medians below are
over repeats 1 and 2. G1b's MMF change cannot touch these widths (8K and
32K prefill, decode at one column on MMVF).

| Measure | TF32 (two runs) | Default math (two runs) | Change |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 2,540.4 / 2,529.9 | 2,506.8 / 2,503.0 | −1.2% |
| Decode at 8K | 50.55 / 50.74 | 50.70 / 50.39 | 0% |
| Prefill 32K | 2,250.2 / 2,254.3 | 2,235.9 / 2,235.8 | −0.7% |
| Decode at 32K | 42.25 / 42.09 | 42.35 / 42.11 | 0% |

**Batched decode, C4/C8/C12** (`g1b-j2b`, `gate.sh batch --cells
4,8,12`, the frozen binaries in the order main, G1, G1b, G1b, G1, main;
main `7715d3a0…` is TF32 everywhere, G1 `3af3e2f2…` is cuBLAS F32 with
MMF TF32, G1b `c3bc5325…` has no TF32). Decode tok/s, two runs each,
then the change of G1b's mean against main's:

| Cell | Main (TF32) | G1 | G1b (final) | G1b vs main |
| ---: | --- | --- | --- | ---: |
| C4 | 77.82 / 77.42 | 77.20 / 77.75 | 76.38 / 76.68 | −1.4% |
| C8 | 85.12 / 85.78 | 85.48 / 79.83 | 80.56 / 84.85 | −3.2% |
| C12 | 95.55 / 104.18 | 105.87 / 106.09 | 97.94 / 97.72 | −2.0% |

Single runs of these cells vary by up to 9% (section 6), and main's own
C12 runs differ by 9%. So all three cells are within the 10% check
against main. G1 and G1b differ only in the router's kernel at 4–16
columns: MMF's TF32 MMA against cuBLAS Sgemm in F32. On that axis C4 and
C8 are level (−1.2%, 0%). C12 reads −7.7% (105.98 against 97.83), but
it is the noisiest cell. The router must be F32 in every mode, so
TF32 MMF is not an option. If a repeat confirms the C12 cost, the remedy
is an F32 kernel at 4–16 columns, for example MMVF, which upstream already
lets take F32 up to 8 columns before Ampere. A per-role TF32 opt-in would
not be the remedy.

The greedy rule (batched tokens equal to solo, or parting at a near tie)
held at C4 for all three. At C8 it held for main and G1 and failed in
both G1b runs. C12 failed for all three, as recorded before. The rule
measures agreement with the solo run's kernel, MMVF at one column. C8's
router now computes on cuBLAS instead of MMF, and both differ from MMVF
in summation order. The rule is reported, but it does not qualify or
disqualify quality; that is the truth gate's job.

## 4c. G3: the silent death past chunk 4,096 was the node pool's lag (2026-11-06)

**Reproduced on main.** Main `f7e3f5d4` (G1's default math; runtime
`2ee9cb76…`), the gate's runtime launch (`qgate.sh native`, one slot,
context 10,240, F16 KV, the default dedicated memory mode) on the depth
prompt, `spark`, job `g3-repro1`, with `MemAvailable` sampled every 0.5 s:

| Chunk | Outcome | Least `MemAvailable` |
| ---: | --- | ---: |
| 6,144 | killed on its first step (exit −9, `RemoteDisconnected`) | 0.65 GiB |
| 8,192 | killed on its first step (exit −9) | 0.90 GiB |
| 5,120 | completed | 0.94 GiB |

The kernel log names it each time: `Out of memory: Killed process …
(llmp-runtime)`, after the OOM killer had first taken small user
processes. `spark`'s kernel log also holds two earlier OOM kills of
`llmp-runtime`, at 17:24:32 and 21:37:31 on 2026-11-05, the day of
`g1-diag5` and `g1rev-draws`. The runtime's own log ended at the swap
line because SIGKILL leaves a process no chance to write anything.

**The cause.** In dedicated mode (D-124 as amended) the node pool fills
the budget's headroom with empty 2 MiB handles. On a GB10 those handles
are host memory. After the load, about the guard's reserve stays free
(the 6 GiB uncounted margin and the startup terms), less what the CUDA
context and libraries take; with the fix the low point was 2.8–4.5 GiB.
A charge for memory outside the pool shrinks the headroom, and
the pool is meant to give back as much (invariant 5). Examples are pinned
staging and host payments for results, plans and requests. But the
scheduler shed the pool only at the end of its turn, and the backing
lane released the shed handles later still, on its own thread. The
charging caller allocated its memory at once, beside handles not yet
released. A teacher-forced scoring chunk's outputs are rows × 201,088
× 4 bytes. That is 4.9 GB at 6,144 rows, allocated twice: once as the
private batch's pinned outputs (they exceed the runner's output staging)
and once as the step's paid host outputs. With so little free,
the host ran out before the lane caught up. So the failure depended on
timing. 5,120 rows survived with under 1 GiB to spare, and so did G1's
6,144-row run. TF32 had no part in it.

*Confirmation.* The same binary in shared mode (`[memory] mode =
"shared"`, no pool; job `g3-diag1`) completes 6,144 and 8,192 rows.
`MemAvailable` never fell below 40.1 and 34.1 GiB.

**The fix.** A charge outside the pool now returns only after the
handles it displaced are released. Physical use (the occupancy plus the
pool) stays within the budget at each allocation, not only after a later
turn:

- `PagedNode::ChargeRuntime` (`src/engine/paged_node_accounting.cc:27`)
  serves host payments, token history and request memory. When a charge
  grows it rebalances the pool inside its catalog transaction (`:84`),
  then waits for the lane's releases before it returns (`:100`).
- `PagedNode::Pinned` (`src/engine/paged_node_regions.cc:791`) used to
  allocate first and catalog after. It now charges the staging first,
  rebalances (`:873`), waits (`:897`), and only then allocates. It forgets
  the charge if the allocation or the placement fails.
- Both wait through `PagedNode::SettleShed` (`paged_node_regions.cc:444`)
  on `BackingService::AwaitShed` (`src/scheduler/services.cc:1588`), which
  waits for the charge's own sheds without lowering the ceiling (G3b
  below). `Scheduler::RebalancePool` (`src/scheduler/scheduler.cc:1126`)
  is now public for the scheduler-thread callers.

A charge that crosses no extent boundary does not wait. Neither does a
charge that leaves the pool within its headroom.

**After the fix** (job `g3-fix1`, `spark`, runtime `a4223000…`, the same
launch). Scores are against llama.cpp's 512-row dump under
[bounds-depth.json](bounds-depth.json), for information:

| Chunk | Outcome | Least `MemAvailable` | Mean \|ΔNLL\| | PPL | Hard |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | completed | 2.78 GiB | 0.538 | +36.0% | 1,638 |
| 6,144 | completed | 4.52 GiB | 0.538 | +35.2% | 1,674 |
| 8,192 | completed | 3.36 GiB | 0.560 | +40.5% | 1,774 |

All three pass (bounds: 0.563, 49.28%, 4,203). The first pass's final tree (runtime
`404e6f88…`, `g3-fix2`) changes only a declaration since `g3-fix1`. It
repeats 6,144 and 8,192 rows with the same scores, and the least
`MemAvailable` was 4.22 and 2.96 GiB. 8,192 rows sit close to
the mean bound, and this is agreement with llama.cpp, not quality against
truth. The 6,144- and 8,192-row scores equal shared mode's to the digit,
because the memory mode moves no arithmetic. The 4,096-row score is G1's
0.538.

**Loud deaths.** A process killed by SIGKILL cannot log its own death.
The harnesses now record it for the runtime:
`speed_gate.Service.stop` (and `k1_quality`'s copy) reports a runtime
that ended before it was stopped. It records the signal or exit status
in its result (`exited`, `died`) and on stderr, and appends it to the
end of `runtime.log`. For SIGKILL it points at the kernel's OOM killer.
Before, the result read `{'signal': 'TERM', 'returncode': -9}`, as if the
harness had stopped the runtime itself. Under systemd, the journal already
records a unit's OOM kill.

**Tests.** `PagedNodePool.AChargeOutsideThePoolReleasesTheHandlesItDisplacesBeforeItReturns`
(`tests/unit/memory_modes_test.cc:888`, the fake provider, a running
lane) reads the provider's live backings as soon as each charge returns:
token, request, host and pinned. It requires the occupancy plus the
pooled backings to be within the budget at that moment, then checks a
refused pinned staging and the pool's lazy regrowth. With the two waits
removed it fails at every charge in three of three runs (`g3-negctl`).
On the first pass's tree, on `spark` (G3b's checks are below):

- the targeted CPU set passes 211/211 (`g3-cpu3`);
- the gpt-oss `gpu`/`models` tests pass 14/14 (`g3-gpu1`);
- the shared `-L gpu -LE 'models|timing'` set passes 559/559 (`g3-gpu2`).
  One disabled timing test was not run. A
GPU test at the failing width would need gpt-oss-120b in the published
v1 store (it lives only in F4's store on `spark`), so none was added.
The depth runs above are that check.

### G3b: the review's fixes (2026-11-06)

The adversarial review (B1, S1–S5, N1–N4) found the first fix's wait too
broad and its failures silent. This pass changes:

- **B1: a charge waits for its own sheds, never a regrowth.** The first
  wait was for `settling() == 0`, which also counts the pool's refill
  creates, so a charge made while the pool regrew after a swap or a
  scoring chunk blocked until the regrowth ended (≈50–76 µs a create,
  seconds for a large grant). `HandleReserve::Mark` (`src/scheduler/services.cc:845`)
  now records monotonic counts: every handle shed so far, plus a refill
  in flight only when it lands past the headroom. `Settled` (`:864`)
  waits for those alone. `EndRefill` (`:738`) sheds a create that lands
  past the latest Rebalance's headroom, not only past the ceiling, so a
  create in flight while the pool keeps nothing cannot be kept beside the
  charge. `BackingService::AwaitShed` (`:1588`) waits at most a patience
  interval at a time.
- **S2: a refused shed refuses the charge.** `HandleReserve::Fits` (`:871`)
  is false when the last Rebalance could not shed within the headroom
  (`unshed_`, `:781`: a refusal skipped the shed, or backing was lost) or
  a release since the mark was refused or its outcome unknown and the pool
  is past the headroom. `PagedNode::SettleShed`
  (`src/engine/paged_node_regions.cc:444`) then refuses: `ChargeRuntime`
  (`src/engine/paged_node_accounting.cc:100`) returns its catalog charge to
  what it was and reports the handles still held as its shortfall (so the
  reclaim order can still make room); `Pinned` (`paged_node_regions.cc:897`)
  forgets the charge, sets `over_budget` and allocates nothing. A forced
  charge stands. Each refusal is counted and logged on stderr.
- **N4: a hung lane no longer hangs the driver.** `SettleShed` waits
  under the node's patience (`Waiter`, as every driver wait does): a
  lane hung in a provider call is cancelled by the hang ladder's rung 1,
  the charge is refused and `TakeHangCancelled` reports it; the ladder's
  later rungs recover the model or restart the process, as for any hang.
- **N2: no forgotten charge stays booked.** When the transaction that
  forgets an unplaced staging's charge fails (the scheduler stopped or
  faulted), the extent is kept (`stale_charges_`, `:893`) and forgotten
  by the next charge's transaction (`ForgetStaleCharges`, `:438`, called
  at `:863` and `paged_node_accounting.cc:70`), with a line on stderr.
- **S1's counter.** `SchedulerStats::shed_waits` (`ShedWaitCounts`: charges
  marked, blocked, total and longest blocked time, refused), logged at
  teardown (`pool shed waits: …`, `src/runtime/serving.cc:1539`) and in
  the swap table's JSON (`shed_waits`).
- **S4/N3: a harness death fails the run.** `speed_gate.death` is appended
  to a speed run's `problems` (`tools/speed_gate.py:959`, which makes the
  family's verdict INVALID) and becomes a quality run's `error` (`:1132`,
  exit 1); `k1_quality` does the same for an arm (`tools/k1_quality.py:592`).
  A runtime that does not exit 0 on SIGTERM (it crashed, was killed while
  stopping, died just before the signal, or had to be killed after the
  timeout) is a death too (`stopped_abnormally`, `:599`).
- **S5, backlog T6** (not in this slice): a teacher-forced scoring chunk
  holds rows × vocabulary × 4 B twice (pinned private outputs and paid host
  outputs; 4.9 GB each at 6,144 rows), although `prompt_logprobs` needs
  only the target's logprob and top-k a row. A device-side log-softmax and
  gather would cut that to about rows × (k + 1) × 8 B, remove ~1 s of D2H
  and copying a chunk and most of the shed and regrowth around it, for
  every large-vocabulary model (Qwen ~152K, Gemma ~262K).

**G3b's checks** (`spark`; the old arm is main `f7e3f5d4`, runtime
`bcc8016e…`; the G3 runtime on that base is `efc9381b…`):

- *Depth runs, dedicated mode* (`g3b-prime2`): chunks 4,096, 6,144 and
  8,192 all complete with unchanged scores (0.538 / 0.538 / 0.560). Least
  `MemAvailable` was 2.36, 3.26 and 2.68 GiB. Each run's charges blocked
  9/6/6 times, for 177–189 ms in all (longest 47–94 ms: the scoring
  chunk's 4.9 GB), and no charge was refused.
- *N1, uncounted memory:* peak use (the drop in `MemAvailable` from
  before the start) minus the budget is +3.10, +2.28 and +2.77 GiB, within
  the 6 GiB margin. The largest uncounted memory measured is still the
  other models' 5.4 GiB (docs/experiments/long-context).
- *Harness:* the chat route takes no `logprobs` (`src/runtime/api_chat.cc:805`),
  so G3b's `--logprobs` could not run. `speed_gate.py --sample SEED`
  (`tools/speed_gate.py:211`, `:872`) replaces it. Every request samples
  at temperature 1 with the seed SEED plus its prompt's index, so each
  step returns its logits to the host and pays its host outputs. A
  sampled run keeps its family's constants, and every run of a comparison
  must share one seed (`validity`). gpt-oss's priming run (`g3c-prime`) reported no
  cached prompt tokens, so `GPTOSS_SYSTEM_TOKENS` is 0, as measured.
- *Speed, gate 1* (`g3c-gate`): two ABBA blocks, `--sample 1`, dedicated
  mode, tiered rule. These are two-block mean slowdowns, positive when G3
  is slower:

  | Family | C1 decode | C2 decode | C4 decode | C1 prefill | C2 prefill | C4 prefill |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | gpt-oss | −1.66% | | +0.84% | +0.27% | | −0.14% |
  | Qwen3.8 GGUF | −0.26% | +1.86% | +0.15% | −0.02% | +0.13% | +0.16% |

  Qwen3.8 C2 decode sat beyond noise (sd 0.63%; every G3 run was below
  every main run). Each run's charges blocked 380–713 times, for 98–222 ms
  in all, longest 1.4–3.8 ms. Those are a step's small host payments, each
  waiting for one or two handles' release. Peak memory is unchanged
  (−0.07 / −0.01 GiB).
- *Hysteresis, tried and not adopted.* [g3-shed-slack.md](g3-shed-slack.md)
  (sha256 `de913966…`, printed first in `g3c-gate2`) pre-registered a
  256 MiB slack. Within it, a charge would not wait for unreleased sheds.
  The adoption rule required every decode and prefill mean ≤ +1.0%.
  Gate 2 (`g3c-gate2`, runtime `1c9ede79…`) did cut the blocked waits to 0
  in every gate run, but decode did not recover:

  | Family | C1 decode | C2 decode | C4 decode | C1 prefill | C2 prefill | C4 prefill |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | gpt-oss | +0.84% | | +1.57% | −0.30% | | +0.05% |
  | Qwen3.8 GGUF | +0.23% | +2.47% | +0.70% | +0.16% | +0.02% | −0.08% |

  The rule failed, so the slack was reverted. **The decode cost is not the
  driver's wait.** It probably comes from the per-step shed-and-refill churn
  on the backing lane (a release, then a create, beside the decode's
  launches) or from the rebalance now inside each growing charge's
  transaction. Follow-up **G7** owns it: create and release counters on
  both arms, and refill hysteresis (regrow lazily or in batches rather
  than after every step's uncharge). G3 lands with that gap, accepted by
  the orchestrator: Qwen3.8 GGUF C2 decode about +2.5%, gpt-oss C4 decode
  about +1.6%, prefill unchanged (within D-085's coarse bound).
  Gate 2's depth runs (on `1c9ede79…`, so with the slack) also completed,
  with the same scores, and N1 at +3.12 / +2.75 / +1.99 GiB.
- *Swap* (`g3c-gate2`): F1's `swap.sh` (gpt-oss ↔ Gemma 3 4B QAT, 8K
  context, `--continue 16`, a scratch store hard-linking both
  artifacts) on main `bcc8016e…` and on `1c9ede79…`. All 12 rows are exact
  on both, with no problems. The first output after the swap is within
  noise in every row (for example 0.0793 / 0.0777 s and 0.0542 / 0.0533 s;
  the largest difference is 0.145 / 0.173 s, one sample). The slowest row
  is 5.074 / 5.070 s. The G3 run's charges marked 298 times and blocked once
  (8.5 ms).

- *Final tree.* The measurements above ran on the base `f7e3f5d4`.
  Gate 1's `efc9381b…` is the same G3 code as the final tree, without
  G2. The final tree was not re-timed, since its old arm would also need
  G2 (G7 re-times both). The final tree's checks (G3 rebased onto main
  `232dc51c`, the slack reverted,
  runtime `a6ed51b3…`, `spark`):
  - format clean, and the targeted CPU set passes 222/222
    (`g3c-final-cpu`), with memory_modes' 14 `PagedNodePool` and 13
    `BackingServicePool` tests among them; those cover G3b's new cases
    (an assertion at allocation, regrowth not waited for, a create past the
    headroom waited for, a refused shed refused, a forced charge, inline
    lanes, a hang cancelled);
  - the gpt-oss `gpu`/`models` tests pass 14/14;
  - the shared `-L gpu -LE 'models|timing'` set passes 559/559, with one
    disabled timing test not run (`g3c-final-gpu`);
  - the harness tests in `tools/tests` (`test_speed_gate` 78,
    `test_k1_quality` 13) pass on the workstation.

**Not done in G3:** G7 (the decode gap above) and backlog T6 (the
scoring outputs held twice, above).

### G7: the pool's refill gap ends the per-step churn (2026-11-06)

**Measured first.** New counters log the backing lane's pool work at
teardown: `pool churn: N refills (ms), N releases (ms), N sheds of N
handles` (`scheduler::PoolChurnCounts`, `BackingService::pool_churn`,
`src/scheduler/services.h:118`, `services.cc:1542`; logged at
`src/runtime/serving.cc:1548`). Job `g7-churn2` (`spark`) ran one sampled
run (`--sample 1`, dedicated mode) per arm and family. Both arms carry the
counters: pre-G3 is `418bd098^` (runtime `bde664f1…`) and main is
`57e71003` (`7a4a7892…`). Each run has about 768 decode steps.

| Family | Arm | Releases | Sheds | Handles a shed | Lane ms releasing | Blocked waits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 GGUF | pre-G3 | 851 | 291 | 2.9 | 373 | none (no wait) |
| Qwen3.8 GGUF | main | 1,228 | 412 | 3.0 | 72 | 411, 109 ms |
| gpt-oss | pre-G3 | 1,650 | 735 | 2.2 | 145 | none (no wait) |
| gpt-oss | main | 1,423 | 634 | 2.2 | 124 | 634, 251 ms |

So a step releases and later recreates 1.1–2.1 handles, on both arms: its
host payments cross a 2 MiB boundary and displace pool handles, since the
pool fills the headroom, and their return refills them. The churn was there
before G3. What G3 added is the step's wait for those releases. The 256 MiB
shed slack removed the waits but not the churn, and it did not recover
decode. Each run also counts about 24,000 refills (1.6–1.8 s of lane time
at about 70 µs a create) on both arms, once a run, as the pool regrows
after the load (pre-G3's arm spent 95 s of lane time in them, which this
run does not explain). That is not per-step work, and G7 leaves it.

**The fix.** A managed pool's refills now stop `refill_gap` handles short of
the headroom (`ReserveSettings::refill_gap`, `src/scheduler/services.h:194`;
the grant at `services.cc:793`). The runtime's dedicated pool uses
`engine::kPoolRefillGap`, 256 MiB (`src/engine/paged_node.h:239`,
`NodePool::refill_gap` at `:233`, passed at `src/engine/paged_node.cc:538`
and `src/runtime/serving.cc:963`). Sheds still follow the headroom itself:
invariant 5, G3's wait and its refusals are unchanged. The gap only makes
the pool hold less. A charge that grows the occupancy by no more than the
gap sheds nothing and so does not wait. When it is returned, nothing is
refilled. The value and the adoption rule were pre-registered in
[g7-refill-gap.md](g7-refill-gap.md) (sha256 `577b0414…`, printed first in
`g7-gate-qwen38-gguf`, `g7-gate-gptoss` and `g7-depth`). RebalancePool
stays inside the growing charge's transaction: with nothing to shed it
moves no handles and wakes no lane. The gate shows it costs nothing
measurable.

**Gate** (`g7-gate-qwen38-gguf`, `g7-gate-gptoss`, `spark`). The old arm is
main `57e71003` (runtime `3d29c9a2…`) and the new arm G7 (`42f1240a…`): two
ABBA blocks, `--sample 1`, dedicated mode, the tiered rule. These are
two-block mean slowdowns, positive when G7 is slower:

| Family | C1 decode | C2 decode | C4 decode | C1 prefill | C2 prefill | C4 prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 GGUF | −0.33% | −2.79% | −0.51% | −0.50% | −0.18% | +0.04% |
| gpt-oss | −4.34% | | +0.11% | +0.19% | | +0.04% |

Every metric is at most +0.5%, so the rule's tier 1 passes. Qwen3.8 C2
decode, G3's worst cell, recovers its 2.5%. Peak memory moved −0.11 and
−0.02 GiB. G7's runs released 276–309 handles in 17–39 sheds and blocked
15–45 ms in all. The counts are nearly the same in every run, so they are
not per step: they are charges larger than the gap, or the first charges
shedding the full pool down. Main's runs released about 1,200–1,400 handles
and blocked 338–743 times for 97–230 ms.

**Depth** (`g7-depth`, `spark`, runtime `42f1240a…`, dedicated mode, the
G3 launch with `MemAvailable` sampled every 0.5 s):

| Chunk | Outcome | Least `MemAvailable` | Peak use − budget | Mean \|ΔNLL\| | PPL | Hard |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | completed | 2.29 GiB | +3.26 GiB | 0.481 | +20.8% | 1,424 |
| 6,144 | completed | 2.80 GiB | +1.73 GiB | 0.508 | +28.5% | 1,536 |
| 8,192 | completed | 2.75 GiB | +2.36 GiB | 0.521 | +31.0% | 1,644 |

All three complete within the +3.35 GiB bound, and the scoring chunk's
charges still shed and wait (4–8 blocked, longest 48–94 ms). The scores
are against llama.cpp under [bounds-depth.json](bounds-depth.json), for
information, and all pass. They are lower than G3's 0.538/0.538/0.560
because main now carries G6a's MXFP8 activations. The refill gap moves
no arithmetic.

**Tests.** `PagedNodePool.TransientChargesWithinTheRefillGapCauseNoChurn`
(`tests/unit/memory_modes_test.cc:949`) runs four charge-and-return cycles
within a 4-handle gap. They must create, release and shed nothing. A
charge past the gap must shed at once and regrow only to the gap's edge.
With the gap set to 0 it fails at every churn check (`g7-negctl`).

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
- [prereg-g1-ggufw.json](prereg-g1-ggufw.json), [bounds-forward-ggufw-depth.json](bounds-forward-ggufw-depth.json): G1's gate against the exact forward on the GGUF's own weights (section 4b), written before native was scored under it.
- [prereg-g1c-dsv4-neartie.json](prereg-g1c-dsv4-neartie.json), [prereg-g1c-qwen2-fp16-v2.json](prereg-g1c-qwen2-fp16-v2.json): G1c's accepted re-registrations of DeepSeek V4's near-tie rule and the Qwen2 FP16 control (section 4b); [qwen2_truth.sh](qwen2_truth.sh), [qwen2_truth.py](qwen2_truth.py): the control's exact truth (`tests/unit/data/qwen2_fp16_truth.txt`). [prereg-g1c-qwen2-fp16.json](prereg-g1c-qwen2-fp16.json), [qwen2_oracle_spread.py](qwen2_oracle_spread.py): the superseded first re-gate, kept as the record of its failure.
- [g3-shed-slack.md](g3-shed-slack.md): G3c's pre-registered shed slack and its adoption rule (section 4c; not adopted).
- [g7-refill-gap.md](g7-refill-gap.md): G7's pre-registered refill gap and its adoption rule (section 4c; adopted).
- [golden/](golden/): transformers' YaRN frequencies and harmony renderings ([tools/reference/gpt_oss_golden.py](../../../tools/reference/gpt_oss_golden.py), `gpt_oss_golden.sh`).

Tests: `tests/unit/gpt_oss_rope_test.cc` (reference executor vs transformers),
`gpt_oss_gpu_test.cc` (the rotation, sinks with the kernel pinned, attention at
1,024 and 4,096 rows, the router's F32 product at 4,096 rows, `swiglu_oai` and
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
